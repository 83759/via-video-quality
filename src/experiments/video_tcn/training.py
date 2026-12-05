"""Shared video experiment mechanics; callers supply all parameter choices."""

import os

import torch

from experiments.common import split_cases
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
    positive_counts = train_targets.sum(dim=0)
    negative_counts = len(train_targets) - positive_counts
    positive_weights = (
        negative_counts.clamp(min=1) / positive_counts.clamp(min=1)
    ).pow(class_weight_power)

    return VideoLoss(
        positive_weights=positive_weights,
        t0_weight=t0_weight,
        quality_weight=quality_weight,
        t0_l1_weight=t0_l1_weight,
        t0_gaussian_sigma=t0_gaussian_sigma,
    )
