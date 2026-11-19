"""Frozen ResNet-18 plus a temporal CNN for quality labels and t0 localization."""

import os
from pathlib import Path

import torch
from torchvision.models import ResNet18_Weights

from experiments.common import (
    create_run_dir,
    load_dataset,
    save_settings,
    save_splits,
    split_cases,
)
from experiments.thresholds import tune_thresholds
from experiments.video_tcn.loss import VideoLoss
from methods.video_tcn import ResNet18Encoder, VideoTCNMethod
from methods.video_tcn.pipeline import VideoPipeline
from testing import test


NUM_EPOCHS = 20
VIDEO_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 4
HIDDEN_WIDTH = 64
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CLASS_WEIGHT_POWER = 0.5
T0_LOSS_WEIGHT = 1.0
INITIAL_THRESHOLD = 0.5
TRAIN_RATIO = 0.8
SEED = 42
FEATURE_CACHE = Path("results/features/resnet18")
EXAMS_FILE = "annotations_exams.csv"


def run(dataset_config: dict):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = _configure_workers(device)

    output_dir = create_run_dir("video_tcn")
    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    if not dataset.exams_file.is_file():
        raise FileNotFoundError(f"Exam annotations not found: {dataset.exams_file}")
    method = VideoTCNMethod(
        width=HIDDEN_WIDTH,
        dilations=DILATIONS,
        dropout=DROPOUT,
        threshold=INITIAL_THRESHOLD,
        device=device,
    )
    pipeline = VideoPipeline(
        method,
        encoder=ResNet18Encoder(ResNet18_Weights.IMAGENET1K_V1),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
    )
    features = pipeline.transform(dataset)
    train_set, validation_set = _split_development_videos(features)
    save_splits(
        output_dir / "splits.csv",
        train=train_set,
        validation=validation_set,
        test=dataset.test,
    )

    _save_experiment_settings(output_dir, method)
    history = _train(pipeline, train_set, validation_set, output_dir)
    threshold_selection = tune_thresholds(
        method,
        validation_set,
        input_key="features",
    )
    method.save(output_dir / "best_video_tcn.pt")
    save_settings(output_dir / "thresholds.json", threshold_selection)
    save_settings(output_dir / "history.json", history)

    result = test(
        pipeline,
        dataset,
        output_dir=output_dir / "test",
    )
    return method, history, result


def _configure_workers(device: torch.device) -> int:
    available_cpus = os.cpu_count() or 4
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", available_cpus))
    num_workers = min(MAX_DATA_WORKERS, allocated_cpus // 2)
    torch.set_num_threads(max(allocated_cpus - num_workers, 1))

    print(f"Device: {device}; feature workers: {num_workers}", flush=True)
    return num_workers


def _split_development_videos(dataset):
    train_set, validation_set = split_cases(
        dataset.train,
        train_ratio=TRAIN_RATIO,
        seed=SEED,
    )
    for name, videos in (("Training", train_set), ("Validation", validation_set)):
        if not any(video["t0"] >= 0 for video in videos):
            raise ValueError(f"{name} videos contain no visible t0 annotations")
    return train_set, validation_set


def _train(
    pipeline: VideoPipeline, train_set, validation_set, output_dir: Path
) -> dict:
    method = pipeline.method
    criterion = _build_loss(train_set)
    optimizer = torch.optim.Adam(
        method.model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    train_loader = pipeline.loader(
        train_set,
        batch_size=VIDEO_BATCH_SIZE,
        shuffle=True,
    )
    validation_loader = pipeline.loader(
        validation_set,
        batch_size=VIDEO_BATCH_SIZE,
        shuffle=False,
    )
    return method.fit(
        train_loader,
        validation_loader,
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=NUM_EPOCHS,
        checkpoint_path=output_dir / "best_video_tcn.pt",
    )


def _build_loss(train_set) -> VideoLoss:
    train_targets = torch.cat([video["target"] for video in train_set])
    positive_counts = train_targets.sum(dim=0)
    negative_counts = len(train_targets) - positive_counts
    positive_weights = (
        negative_counts.clamp(min=1) / positive_counts.clamp(min=1)
    ).pow(CLASS_WEIGHT_POWER)

    return VideoLoss(
        positive_weights=positive_weights,
        t0_weight=T0_LOSS_WEIGHT,
    )


def _save_experiment_settings(output_dir: Path, method: VideoTCNMethod) -> None:
    save_settings(
        output_dir / "settings.json",
        {
            "method": type(method).__name__,
            "encoder": "ResNet18_Weights.IMAGENET1K_V1",
            "encoder_frozen": True,
            "architecture": method.architecture,
            "num_epochs": NUM_EPOCHS,
            "video_batch_size": VIDEO_BATCH_SIZE,
            "feature_batch_size": FEATURE_BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "class_weight_power": CLASS_WEIGHT_POWER,
            "t0_loss_weight": T0_LOSS_WEIGHT,
            "t0_units": "1-based extracted frame number",
            "missing_t0": "excluded from event loss and metrics",
            "initial_threshold": INITIAL_THRESHOLD,
            "threshold_selection": "per_label_validation_f1",
            "train_ratio": TRAIN_RATIO,
            "seed": SEED,
        },
    )
