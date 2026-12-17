"""Compare t0 localization improvements on frozen DINOv2 sequences (validation only)."""

from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.common import (
    create_run_dir,
    evaluation_settings,
    load_video_dataset,
    save_settings,
)
from experiments.video_tcn.augmentation import shift_event
from experiments.video_tcn.diagnostics import save_loss_diagnostics
from experiments.video_tcn.search import run_search, validation_metrics
from experiments.video_tcn.training import (
    build_loss,
    calibrate_checkpoint,
    configure_workers,
    fit_temporal,
    prepare_development_split,
)
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from methods.video_tcn.data import pad_videos
from methods.video_tcn.pipeline import VideoPipeline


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


# The order is recorded as trial numbers in the run directory.
BASELINE = T0Candidate(
    width=64,
    dropout=0.3,
    learning_rate=1e-3,
    weight_decay=1e-4,
    quality_weight=0.0,
    t0_weight=1.0,
)
WITH_DIFFERENCES = replace(BASELINE, use_temporal_diff=True)
CANDIDATES = (
    BASELINE,
    replace(BASELINE, t0_l1_weight=0.5),
    replace(BASELINE, t0_l1_weight=1.0),
    replace(WITH_DIFFERENCES, t0_l1_weight=0.5),
    replace(WITH_DIFFERENCES, t0_l1_weight=1.0),
    replace(WITH_DIFFERENCES, quality_weight=0.15, t0_l1_weight=0.5),
    replace(BASELINE, quality_weight=0.25, t0_l1_weight=0.5),
    replace(
        WITH_DIFFERENCES,
        dropout=0.4,
        learning_rate=5e-4,
        weight_decay=5e-4,
        quality_weight=0.25,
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
CHECKPOINT_NAME = "best_dinov2_tcn.pt"
EXAMS_FILE = "annotations_exams.csv"


def shift_training_batch(videos: list[dict], *, shift_max: int) -> dict:
    """Prepend a random steady pre-start prefix so t0 is not tied to frame 1."""
    if shift_max <= 0:
        return pad_videos(videos)
    return pad_videos([shift_event(video, shift_max=shift_max) for video in videos])


def run(dataset_config: dict, *, final_test: bool = False):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    output_dir = create_run_dir("dinov2_t0_tune")
    _save_search_settings(output_dir, final_test=final_test)

    dataset = load_video_dataset(dataset_config, exams_file=EXAMS_FILE)

    pipeline = VideoPipeline(
        _make_method(CANDIDATES[0], device),
        encoder=DINOv2Encoder(),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
    )
    train_set, validation_set, validation_frames = prepare_development_split(
        pipeline, dataset, output_dir, train_ratio=TRAIN_RATIO, seed=SEED
    )
    return run_search(
        pipeline,
        dataset,
        train_set,
        validation_set,
        validation_frames,
        candidates=CANDIDATES,
        run_trial=_run_trial,
        seed=SEED,
        checkpoint_name=CHECKPOINT_NAME,
        output_dir=output_dir,
        final_test=final_test,
        rank_by_t0=True,
    )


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
    output_dir: Path,
) -> dict:
    method = _make_method(candidate, pipeline.method.device)
    pipeline.method = method
    criterion = build_loss(
        train_set,
        class_weight_power=CLASS_WEIGHT_POWER,
        t0_weight=candidate.t0_weight,
        quality_weight=candidate.quality_weight,
        t0_l1_weight=candidate.t0_l1_weight,
        t0_gaussian_sigma=candidate.t0_gaussian_sigma,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=VIDEO_BATCH_SIZE,
        shuffle=True,
        collate_fn=partial(shift_training_batch, shift_max=candidate.shift_max),
    )
    history = fit_temporal(
        method,
        train_loader,
        pipeline.loader(validation_set, batch_size=VIDEO_BATCH_SIZE),
        criterion=criterion,
        learning_rate=candidate.learning_rate,
        weight_decay=candidate.weight_decay,
        num_epochs=MAX_EPOCHS,
        checkpoint_path=output_dir / CHECKPOINT_NAME,
        patience=EARLY_STOPPING_PATIENCE,
    )
    save_loss_diagnostics(
        history,
        output_dir,
        t0_weight=candidate.t0_weight,
        quality_weight=candidate.quality_weight,
    )
    calibrate_checkpoint(method, validation_set, output_dir / CHECKPOINT_NAME)
    return validation_metrics(
        pipeline,
        validation_frames,
        history,
        output_dir,
        event_metrics=(
            "mae_frames",
            "mean_signed_error_frames",
            "rmse_frames",
            "exact_accuracy",
            "within_5_frames",
            "early_rate",
            "late_rate",
        ),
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
