"""Shared CNN training and fitted validation diagnostics, with optional testing."""

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from experiments.common import (
    create_run_dir,
    evaluate_run,
    evaluation_settings,
    load_dataset,
    save_settings,
    save_splits,
    split_cases,
    targets,
)
from experiments.thresholds import tune_thresholds
from methods.frame_pipeline import FramePipeline


@dataclass(frozen=True)
class TrainingSettings:
    batch_size: int
    max_data_workers: int
    num_epochs: int
    learning_rate: float
    weight_decay: float
    class_weight_power: float
    dropout: float
    train_ratio: float
    seed: int


def run_training(
    dataset_config: dict,
    *,
    method_factory,
    experiment_name: str,
    settings: TrainingSettings,
    final_test: bool = False,
):
    torch.manual_seed(settings.seed)
    method = method_factory()
    num_workers = _configure_workers(method.device, settings.max_data_workers)

    dataset = load_dataset(dataset_config)
    train_set, validation_set = split_cases(
        dataset.train,
        train_ratio=settings.train_ratio,
        seed=settings.seed,
    )

    output_dir = create_run_dir(experiment_name)
    _save_run_settings(output_dir, method, settings, final_test=final_test)
    save_splits(
        output_dir / "splits.csv",
        train=train_set,
        validation=validation_set,
        test=dataset.test,
    )

    # This helper owns the loaders and releases their workers before testing.
    history = _fit_and_tune(
        method,
        train_set,
        validation_set,
        settings=settings,
        num_workers=num_workers,
        output_dir=output_dir,
    )

    result = evaluate_run(
        FramePipeline(method, batch_size=settings.batch_size, num_workers=num_workers),
        dataset,
        validation_set,
        output_dir=output_dir,
        final_test=final_test,
    )
    return method, history, result


def _configure_workers(device: torch.device, max_workers: int) -> int:
    available_cpus = os.cpu_count() or 4
    allocated_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", available_cpus))

    if device.type == "cuda":
        num_workers = min(allocated_cpus, max_workers)
    else:
        num_workers = min(max(allocated_cpus // 2, 1), max_workers)
        training_threads = max(allocated_cpus - num_workers, 1)
        torch.set_num_threads(training_threads)

    print(f"Device: {device}; data workers: {num_workers}", flush=True)
    return num_workers


def _save_run_settings(
    output_dir: Path, method, settings: TrainingSettings, *, final_test: bool
) -> None:
    parameter_count = sum(parameter.numel() for parameter in method.model.parameters())
    record = {
        **asdict(settings),
        **evaluation_settings(final_test),
        "method": type(method).__name__,
        "parameter_count": parameter_count,
        "image_size": method.image_size,
        "initial_threshold": method.threshold,
        "threshold_selection": "per_label_validation_f1",
    }
    save_settings(output_dir / "settings.json", record)


def _weighted_bce(train_set, class_weight_power: float) -> nn.BCEWithLogitsLoss:
    train_targets = targets(train_set)
    positive_counts = train_targets.sum(dim=0)
    negative_counts = len(train_targets) - positive_counts

    positive_counts = positive_counts.clamp(min=1)
    negative_counts = negative_counts.clamp(min=1)
    positive_weights = (negative_counts / positive_counts).pow(class_weight_power)

    return nn.BCEWithLogitsLoss(pos_weight=positive_weights)


def _fit_and_tune(
    method,
    train_set,
    validation_set,
    *,
    settings: TrainingSettings,
    num_workers: int,
    output_dir: Path,
) -> dict:
    criterion = _weighted_bce(train_set, settings.class_weight_power)
    optimizer = torch.optim.Adam(
        method.model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )

    pipeline = FramePipeline(
        method,
        batch_size=settings.batch_size,
        num_workers=num_workers,
    )
    train_loader = pipeline.loader(train_set, shuffle=True, persistent_workers=True)
    validation_loader = pipeline.loader(validation_set, persistent_workers=True)

    checkpoint_path = output_dir / "best_cnn.pt"
    history = method.fit(
        train_loader,
        validation_loader,
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=settings.num_epochs,
        checkpoint_path=checkpoint_path,
    )
    del train_loader

    # fit restores the best validation-loss checkpoint before threshold selection.
    threshold_selection = tune_thresholds(method, validation_loader)
    del validation_loader

    method.save(checkpoint_path)
    save_settings(output_dir / "thresholds.json", threshold_selection)
    save_settings(output_dir / "history.json", history)
    return history
