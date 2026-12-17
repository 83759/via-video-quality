"""Shared video experiment mechanics; callers supply all parameter choices."""

import os
from pathlib import Path

import torch

from experiments.common import (
    case_ids,
    development_frames,
    evaluate_run,
    evaluation_settings,
    positive_weights,
    save_settings,
    save_splits,
    split_cases,
)
from experiments.thresholds import tune_thresholds
from experiments.video_tcn.diagnostics import save_loss_diagnostics
from experiments.video_tcn.loss import VideoLoss


def configure_workers(device: torch.device, *, max_workers: int) -> int:
    available_cpus = os.cpu_count() or 4
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", available_cpus))
    num_workers = min(max_workers, allocated_cpus // 2)
    torch.set_num_threads(max(allocated_cpus - num_workers, 1))

    print(f"Device: {device}; feature workers: {num_workers}", flush=True)
    return num_workers


def split_development_videos(dataset, *, train_ratio: float, seed: int):
    train_set, validation_set = split_cases(
        dataset.train,
        train_ratio=train_ratio,
        seed=seed,
    )
    for name, videos in (("Training", train_set), ("Validation", validation_set)):
        if not any(video["t0"] >= 0 for video in videos):
            raise ValueError(f"{name} videos contain no visible t0 annotations")
    return train_set, validation_set


def build_loss(
    train_set,
    *,
    class_weight_power: float,
    t0_weight: float,
    quality_weight: float = 1.0,
    t0_l1_weight: float = 0.0,
    t0_gaussian_sigma: float = 0.0,
) -> VideoLoss:
    train_targets = torch.cat([video["target"] for video in train_set])
    return VideoLoss(
        positive_weights=positive_weights(train_targets, power=class_weight_power),
        t0_weight=t0_weight,
        quality_weight=quality_weight,
        t0_l1_weight=t0_l1_weight,
        t0_gaussian_sigma=t0_gaussian_sigma,
    )


def prepare_development_split(
    pipeline, dataset, output_dir: Path, *, train_ratio: float, seed: int
):
    """Cache development features and keep validation videos aligned with their frames."""
    features = pipeline.transform(dataset.train)
    train, validation = split_development_videos(
        features, train_ratio=train_ratio, seed=seed
    )
    frames = development_frames(dataset, set(case_ids(validation)))
    save_splits(
        output_dir / "splits.csv", train=train, validation=validation, test=dataset.test
    )
    return train, validation, frames


def fit_temporal(
    method,
    train_loader,
    validation_loader,
    *,
    criterion,
    learning_rate: float,
    weight_decay: float,
    num_epochs: int,
    checkpoint_path: Path,
    patience: int | None = None,
) -> dict:
    """Train the temporal head with Adam and restore the best validation epoch."""
    optimizer = torch.optim.Adam(
        method.model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    return method.fit(
        train_loader,
        validation_loader,
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=num_epochs,
        checkpoint_path=checkpoint_path,
        early_stopping_patience=patience,
    )


def calibrate_checkpoint(method, validation, checkpoint: Path) -> None:
    """Persist the restored weights with the thresholds fitted on validation videos."""
    thresholds = tune_thresholds(method, validation, input_key="features")
    method.save(checkpoint)
    save_settings(checkpoint.parent / "thresholds.json", thresholds)


def train_baseline(
    pipeline,
    dataset,
    *,
    checkpoint: Path,
    encoder_name: str,
    train_ratio: float,
    seed: int,
    video_batch_size: int,
    num_epochs: int,
    learning_rate: float,
    weight_decay: float,
    class_weight_power: float,
    t0_weight: float,
    final_test: bool,
):
    """Fit one temporal model and record the same diagnostics for either encoder."""
    method = pipeline.method
    output_dir = checkpoint.parent
    train, validation, frames = prepare_development_split(
        pipeline, dataset, output_dir, train_ratio=train_ratio, seed=seed
    )
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            "method": type(method).__name__,
            "encoder": encoder_name,
            "encoder_frozen": True,
            "architecture": method.architecture,
            "num_epochs": num_epochs,
            "video_batch_size": video_batch_size,
            "feature_batch_size": pipeline.batch_size,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "class_weight_power": class_weight_power,
            "t0_loss_weight": t0_weight,
            "t0_units": "1-based extracted frame number",
            "missing_t0": "excluded from event loss and metrics",
            "initial_threshold": method.threshold,
            "threshold_selection": "per_label_validation_f1",
            "train_ratio": train_ratio,
            "seed": seed,
        },
    )

    history = fit_temporal(
        method,
        pipeline.loader(train, batch_size=video_batch_size, shuffle=True),
        pipeline.loader(validation, batch_size=video_batch_size),
        criterion=build_loss(
            train, class_weight_power=class_weight_power, t0_weight=t0_weight
        ),
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_epochs=num_epochs,
        checkpoint_path=checkpoint,
    )
    save_loss_diagnostics(history, output_dir, t0_weight=t0_weight)
    calibrate_checkpoint(method, validation, checkpoint)
    result = evaluate_run(
        pipeline, dataset, frames, output_dir=output_dir, final_test=final_test
    )
    return method, history, result
