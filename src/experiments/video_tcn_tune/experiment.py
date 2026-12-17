"""Compare temporal CNN settings on validation data, then test the selected model."""

from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

import torch
from torchvision.models import ResNet18_Weights

from experiments.common import (
    create_run_dir,
    evaluation_settings,
    load_video_dataset,
    save_settings,
)
from experiments.video_tcn.diagnostics import save_loss_diagnostics
from experiments.video_tcn.search import run_search, validation_metrics
from experiments.video_tcn.training import (
    build_loss,
    calibrate_checkpoint,
    configure_workers,
    fit_temporal,
    prepare_development_split,
)
from methods.video_tcn import ResNet18Encoder, VideoTCNMethod
from methods.video_tcn.pipeline import VideoPipeline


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
CHECKPOINT_NAME = "best_video_tcn.pt"
EXAMS_FILE = "annotations_exams.csv"


def run(dataset_config: dict, *, final_test: bool = False):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    output_dir = create_run_dir("video_tcn_tune")
    _save_search_settings(output_dir, final_test=final_test)

    dataset = load_video_dataset(dataset_config, exams_file=EXAMS_FILE)
    pipeline = VideoPipeline(
        _make_method(CANDIDATES[0], device),
        encoder=ResNet18Encoder(ResNet18_Weights.IMAGENET1K_V1),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
    )
    # Cache only development features during search. Test inputs are first
    # prepared by the common test pipeline after model selection.
    train_set, validation_set, validation_frames = prepare_development_split(
        pipeline, dataset, output_dir, train_ratio=TRAIN_RATIO, seed=SEED
    )
    criterion = build_loss(
        train_set,
        class_weight_power=CLASS_WEIGHT_POWER,
        t0_weight=T0_LOSS_WEIGHT,
    )
    return run_search(
        pipeline,
        dataset,
        train_set,
        validation_set,
        validation_frames,
        candidates=CANDIDATES,
        run_trial=partial(_run_trial, criterion=criterion),
        seed=SEED,
        checkpoint_name=CHECKPOINT_NAME,
        output_dir=output_dir,
        final_test=final_test,
    )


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
    method = _make_method(candidate, pipeline.method.device)
    pipeline.method = method
    train_loader = pipeline.loader(train_set, batch_size=VIDEO_BATCH_SIZE, shuffle=True)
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
    save_loss_diagnostics(history, output_dir, t0_weight=T0_LOSS_WEIGHT)
    calibrate_checkpoint(method, validation_set, output_dir / CHECKPOINT_NAME)
    return validation_metrics(
        pipeline,
        validation_frames,
        history,
        output_dir,
        event_metrics=("mae_frames",),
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
