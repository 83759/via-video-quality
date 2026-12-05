"""Compare t0 localization improvements on frozen DINOv2 sequences (validation only)."""

import csv
import shutil
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from experiments.common import (
    case_ids,
    create_run_dir,
    evaluate_run,
    evaluation_settings,
    load_dataset,
    save_settings,
    save_splits,
)
from experiments.thresholds import tune_thresholds
from experiments.video_tcn.diagnostics import save_loss_diagnostics
from experiments.video_tcn.training import (
    build_loss,
    configure_workers,
    split_development_videos,
)
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from methods.video_tcn.data import pad_videos
from methods.video_tcn.pipeline import VideoPipeline
from testing import evaluate


@dataclass(frozen=True)
class T0Candidate:
    width: int
    dropout: float
    learning_rate: float
    weight_decay: float
    kernel_size: int = 5
    past_steps: int = 2
    padding_mode: str = "zeros"
    use_temporal_diff: bool = False
    quality_weight: float = 1.0
    t0_weight: float = 0.3
    t0_l1_weight: float = 0.0
    t0_gaussian_sigma: float = 0.0
    t0_prediction: str = "argmax"
    shift_max: int = 0


CANDIDATES = (
    T0Candidate(
        width=64,
        dropout=0.3,
        learning_rate=1e-3,
        weight_decay=1e-4,
        quality_weight=0.0,
        t0_weight=1.0,
    ),
    T0Candidate(
        width=64,
        dropout=0.3,
        learning_rate=1e-3,
        weight_decay=1e-4,
        quality_weight=0.0,
        t0_weight=1.0,
        t0_l1_weight=0.5,
    ),
    T0Candidate(
        width=64,
        dropout=0.3,
        learning_rate=1e-3,
        weight_decay=1e-4,
        quality_weight=0.0,
        t0_weight=1.0,
        t0_l1_weight=1.0,
    ),
    T0Candidate(
        width=64,
        dropout=0.3,
        learning_rate=1e-3,
        weight_decay=1e-4,
        use_temporal_diff=True,
        quality_weight=0.0,
        t0_weight=1.0,
        t0_l1_weight=0.5,
    ),
    T0Candidate(
        width=64,
        dropout=0.3,
        learning_rate=1e-3,
        weight_decay=1e-4,
        use_temporal_diff=True,
        quality_weight=0.0,
        t0_weight=1.0,
        t0_l1_weight=1.0,
    ),
    T0Candidate(
        width=64,
        dropout=0.3,
        learning_rate=1e-3,
        weight_decay=1e-4,
        use_temporal_diff=True,
        quality_weight=0.15,
        t0_weight=1.0,
        t0_l1_weight=0.5,
    ),
    T0Candidate(
        width=64,
        dropout=0.3,
        learning_rate=1e-3,
        weight_decay=1e-4,
        quality_weight=0.25,
        t0_weight=1.0,
        t0_l1_weight=0.5,
    ),
    T0Candidate(
        width=64,
        dropout=0.4,
        learning_rate=5e-4,
        weight_decay=5e-4,
        use_temporal_diff=True,
        quality_weight=0.25,
        t0_weight=1.0,
        t0_l1_weight=1.0,
    ),
)

MAX_EPOCHS = 35
EARLY_STOPPING_PATIENCE = 8
VIDEO_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
CLASS_WEIGHT_POWER = 0.5
INITIAL_THRESHOLD = 0.5
TRAIN_RATIO = 0.8
SEED = 42
FEATURE_CACHE = Path("results/features/dinov2")
EXAMS_FILE = "annotations_exams.csv"


def shift_training_batch(videos: list[dict], *, shift_max: int) -> dict:
    """Prepend a random steady pre-start prefix so t0 is not tied to frame 1."""
    if shift_max <= 0:
        return pad_videos(videos)
    shifted = []
    for video in videos:
        features = video["features"]
        target = video["target"]
        t0 = int(video["t0"])
        if t0 >= 0:
            shift = int(torch.randint(0, shift_max + 1, (1,)).item())
            if shift > 0:
                if len(features) > 1:
                    step_std = (
                        (features[1:] - features[:-1]).std(dim=0, unbiased=False) * 0.25
                    )
                else:
                    step_std = features.new_zeros(features.shape[1])
                noise = torch.randn(shift, features.shape[1], dtype=features.dtype) * step_std
                features = torch.cat([features[:1].expand(shift, -1) + noise, features], dim=0)
                target = torch.cat([target[:1].expand(shift, -1), target], dim=0)
                t0 += shift
        shifted.append({**video, "features": features, "target": target, "t0": t0})
    return pad_videos(shifted)


def run(dataset_config: dict, *, final_test: bool = False):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    output_dir = create_run_dir("dinov2_t0_tune")
    _save_search_settings(output_dir, final_test=final_test)

    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    if not dataset.exams_file.is_file():
        raise FileNotFoundError(f"Exam annotations not found: {dataset.exams_file}")

    pipeline = VideoPipeline(
        _make_method(CANDIDATES[0], device),
        encoder=DINOv2Encoder(),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
    )
    features = pipeline.transform(dataset.train)
    train_set, validation_set = split_development_videos(
        features, train_ratio=TRAIN_RATIO, seed=SEED
    )
    validation_cases = set(case_ids(validation_set))
    validation_frames = Subset(
        dataset,
        [
            index
            for index in dataset.train.indices
            if dataset.samples[index].case_id in validation_cases
        ],
    )
    save_splits(
        output_dir / "splits.csv",
        train=train_set,
        validation=validation_set,
        test=dataset.test,
    )

    trials = []
    best_rank = (float("inf"), 0.0, float("inf"))
    for number, candidate in enumerate(CANDIDATES, start=1):
        print(f"Trial {number}/{len(CANDIDATES)}: {candidate}", flush=True)
        torch.manual_seed(SEED)
        pipeline.method = _make_method(candidate, device)
        criterion = build_loss(
            train_set,
            class_weight_power=CLASS_WEIGHT_POWER,
            t0_weight=candidate.t0_weight,
            quality_weight=candidate.quality_weight,
            t0_l1_weight=candidate.t0_l1_weight,
            t0_gaussian_sigma=candidate.t0_gaussian_sigma,
        )
        trial_dir = output_dir / "trials" / f"{number:02d}"
        trial_dir.mkdir(parents=True)
        shutil.copyfile(output_dir / "splits.csv", trial_dir / "splits.csv")
        row = _run_trial(
            pipeline,
            train_set,
            validation_set,
            validation_frames,
            candidate=candidate,
            criterion=criterion,
            output_dir=trial_dir,
        )
        row = {"trial": trial_dir.name, **row}
        trials.append(row)
        _save_trials(trials, output_dir / "trials.csv")
        rank = (
            row["validation_t0_mae_frames"],
            -row["validation_t0_exact_accuracy"],
            abs(row["validation_t0_signed_error_frames"]),
        )
        if rank < best_rank:
            best_rank = rank
            _select_trial(row, trial_dir, output_dir)

    pipeline.method = DINOv2TCNMethod.from_checkpoint(
        output_dir / "best_dinov2_tcn.pt", device=device
    )
    result = evaluate_run(
        pipeline,
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )
    return pipeline.method, trials, result


def _make_method(candidate: T0Candidate, device: torch.device) -> DINOv2TCNMethod:
    return DINOv2TCNMethod(
        width=candidate.width,
        dilations=DILATIONS,
        dropout=candidate.dropout,
        threshold=INITIAL_THRESHOLD,
        device=device,
        kernel_size=candidate.kernel_size,
        past_steps=candidate.past_steps,
        padding_mode=candidate.padding_mode,
        use_temporal_diff=candidate.use_temporal_diff,
        t0_prediction=candidate.t0_prediction,
    )


def _run_trial(
    pipeline: VideoPipeline,
    train_set,
    validation_set,
    validation_frames,
    *,
    candidate: T0Candidate,
    criterion,
    output_dir: Path,
) -> dict:
    save_settings(
        output_dir / "settings.json",
        {**asdict(candidate), **evaluation_settings(False)},
    )
    method = pipeline.method
    optimizer = torch.optim.Adam(
        method.model.parameters(),
        lr=candidate.learning_rate,
        weight_decay=candidate.weight_decay,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=VIDEO_BATCH_SIZE,
        shuffle=True,
        collate_fn=partial(shift_training_batch, shift_max=candidate.shift_max),
    )
    history = method.fit(
        train_loader,
        pipeline.loader(validation_set, batch_size=VIDEO_BATCH_SIZE),
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=MAX_EPOCHS,
        checkpoint_path=output_dir / "best_dinov2_tcn.pt",
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
    )
    save_loss_diagnostics(
        history,
        output_dir,
        t0_weight=candidate.t0_weight,
        quality_weight=candidate.quality_weight,
    )
    thresholds = tune_thresholds(method, validation_set, input_key="features")
    method.save(output_dir / "best_dinov2_tcn.pt")
    save_settings(output_dir / "thresholds.json", thresholds)
    validation = evaluate(
        pipeline,
        validation_frames,
        output_dir=output_dir / "validation",
        split_name="development/fitted validation",
        make_plots=False,
    )
    best_index = history["best_epoch"] - 1
    return {
        **asdict(candidate),
        "best_epoch": history["best_epoch"],
        "epochs_run": len(history["train_loss"]),
        "validation_loss": history["validation_loss"][best_index],
        "validation_quality_loss": history["validation_quality_loss"][best_index],
        "validation_t0_loss": history["validation_t0_loss"][best_index],
        "validation_macro_f1": float(
            np.mean([row["f1_score"] for row in validation.metrics])
        ),
        "validation_macro_ap": float(
            np.nanmean([row["average_precision"] for row in validation.metrics])
        ),
        "validation_t0_mae_frames": validation.t0_metrics["mae_frames"],
        "validation_t0_signed_error_frames": validation.t0_metrics[
            "mean_signed_error_frames"
        ],
        "validation_t0_rmse_frames": validation.t0_metrics["rmse_frames"],
        "validation_t0_exact_accuracy": validation.t0_metrics["exact_accuracy"],
        "validation_t0_within_5_frames": validation.t0_metrics["within_5_frames"],
        "validation_t0_early_rate": validation.t0_metrics["early_rate"],
        "validation_t0_late_rate": validation.t0_metrics["late_rate"],
    }


def _save_trials(trials: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)


def _select_trial(row: dict, trial_dir: Path, output_dir: Path) -> None:
    for filename in (
        "best_dinov2_tcn.pt",
        "history.json",
        "loss_curves.png",
        "thresholds.json",
    ):
        shutil.copyfile(trial_dir / filename, output_dir / filename)
    save_settings(
        output_dir / "selection.json",
        {"criterion": "minimum validation t0 MAE (frames)", **row},
    )
    print(
        f"Selected trial {row['trial']}, epoch {row['best_epoch']}, "
        f"t0 MAE {row['validation_t0_mae_frames']:.4f}",
        flush=True,
    )


def _save_search_settings(output_dir: Path, *, final_test: bool) -> None:
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            "method": "DINOv2TCNMethod",
            "encoder": "vit_small_patch14_dinov2.lvd142m",
            "encoder_frozen": True,
            "candidates": [asdict(candidate) for candidate in CANDIDATES],
            "selection": "minimum validation t0 MAE (frames)",
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "optimizer": "Adam",
            "video_batch_size": VIDEO_BATCH_SIZE,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "dilations": DILATIONS,
            "class_weight_power": CLASS_WEIGHT_POWER,
            "t0_units": "1-based extracted frame number",
            "initial_threshold": INITIAL_THRESHOLD,
            "threshold_selection": "per_label_validation_f1",
            "train_ratio": TRAIN_RATIO,
            "seed": SEED,
        },
    )
