"""Compare temporal CNN settings on validation data, then test the selected model."""

import csv
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision.models import ResNet18_Weights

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
from methods.video_tcn import ResNet18Encoder, VideoTCNMethod
from methods.video_tcn.pipeline import VideoPipeline
from testing import evaluate


@dataclass(frozen=True)
class Candidate:
    width: int
    dropout: float
    learning_rate: float
    weight_decay: float


# Include the existing recipe as a reference, followed by smaller or more
# regularized alternatives. Loss weights stay fixed so validation losses compare.
CANDIDATES = (
    Candidate(width=64, dropout=0.3, learning_rate=1e-3, weight_decay=1e-4),
    Candidate(width=32, dropout=0.3, learning_rate=1e-3, weight_decay=1e-4),
    Candidate(width=32, dropout=0.5, learning_rate=1e-3, weight_decay=1e-3),
    Candidate(width=32, dropout=0.5, learning_rate=3e-4, weight_decay=1e-3),
    Candidate(width=32, dropout=0.5, learning_rate=3e-4, weight_decay=1e-2),
    Candidate(width=64, dropout=0.5, learning_rate=3e-4, weight_decay=1e-3),
    Candidate(width=64, dropout=0.5, learning_rate=3e-4, weight_decay=1e-2),
    Candidate(width=32, dropout=0.7, learning_rate=3e-4, weight_decay=1e-2),
)
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 4
VIDEO_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 4
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
CLASS_WEIGHT_POWER = 0.5
T0_LOSS_WEIGHT = 1.0
INITIAL_THRESHOLD = 0.5
TRAIN_RATIO = 0.8
SEED = 42
FEATURE_CACHE = Path("results/features/resnet18")
EXAMS_FILE = "annotations_exams.csv"


def run(dataset_config: dict, *, final_test: bool = False):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    output_dir = create_run_dir("video_tcn_tune")
    _save_search_settings(output_dir, final_test=final_test)

    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    if not dataset.exams_file.is_file():
        raise FileNotFoundError(f"Exam annotations not found: {dataset.exams_file}")
    pipeline = VideoPipeline(
        _make_method(CANDIDATES[0], device),
        encoder=ResNet18Encoder(ResNet18_Weights.IMAGENET1K_V1),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
    )
    # Cache only development features during search. Test inputs are first
    # prepared by the common test pipeline after model selection.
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
    criterion = build_loss(
        train_set,
        class_weight_power=CLASS_WEIGHT_POWER,
        t0_weight=T0_LOSS_WEIGHT,
    )

    trials = []
    best_loss = float("inf")
    for number, candidate in enumerate(CANDIDATES, start=1):
        print(f"Trial {number}/{len(CANDIDATES)}: {candidate}", flush=True)
        torch.manual_seed(SEED)
        pipeline.method = _make_method(candidate, device)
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
        if row["validation_loss"] < best_loss:
            best_loss = row["validation_loss"]
            _select_trial(row, trial_dir, output_dir)

    pipeline.method = VideoTCNMethod.from_checkpoint(
        output_dir / "best_video_tcn.pt", device=device
    )
    result = evaluate_run(
        pipeline,
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )
    return pipeline.method, trials, result


def _make_method(candidate: Candidate, device: torch.device) -> VideoTCNMethod:
    return VideoTCNMethod(
        width=candidate.width,
        dilations=DILATIONS,
        dropout=candidate.dropout,
        threshold=INITIAL_THRESHOLD,
        device=device,
    )


def _run_trial(
    pipeline,
    train_set,
    validation_set,
    validation_frames,
    *,
    candidate: Candidate,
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
    history = method.fit(
        pipeline.loader(train_set, batch_size=VIDEO_BATCH_SIZE, shuffle=True),
        pipeline.loader(validation_set, batch_size=VIDEO_BATCH_SIZE),
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=MAX_EPOCHS,
        checkpoint_path=output_dir / "best_video_tcn.pt",
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
    )
    save_loss_diagnostics(history, output_dir, t0_weight=T0_LOSS_WEIGHT)
    thresholds = tune_thresholds(method, validation_set, input_key="features")
    method.save(output_dir / "best_video_tcn.pt")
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
    }


def _save_trials(trials: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)


def _select_trial(row: dict, trial_dir: Path, output_dir: Path) -> None:
    for filename in (
        "best_video_tcn.pt",
        "history.json",
        "loss_curves.png",
        "thresholds.json",
    ):
        shutil.copyfile(trial_dir / filename, output_dir / filename)
    save_settings(
        output_dir / "selection.json",
        {"criterion": "minimum combined validation loss", **row},
    )
    print(
        f"Selected trial {row['trial']}, epoch {row['best_epoch']}, "
        f"validation loss {row['validation_loss']:.4f}",
        flush=True,
    )


def _save_search_settings(output_dir: Path, *, final_test: bool) -> None:
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            "method": "VideoTCNMethod",
            "encoder": "ResNet18_Weights.IMAGENET1K_V1",
            "encoder_frozen": True,
            "candidates": [asdict(candidate) for candidate in CANDIDATES],
            "selection": "minimum combined validation loss",
            "max_epochs": MAX_EPOCHS,
            "early_stopping_patience": EARLY_STOPPING_PATIENCE,
            "optimizer": "Adam",
            "video_batch_size": VIDEO_BATCH_SIZE,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "dilations": DILATIONS,
            "class_weight_power": CLASS_WEIGHT_POWER,
            "t0_loss_weight": T0_LOSS_WEIGHT,
            "t0_units": "1-based extracted frame number",
            "initial_threshold": INITIAL_THRESHOLD,
            "threshold_selection": "per_label_validation_f1",
            "train_ratio": TRAIN_RATIO,
            "seed": SEED,
        },
    )
