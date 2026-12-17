"""Fit one candidate per call, either within a CV fold or for the final model.

Each branch writes its original checkpoint and one-row trial report. Cross-validation
uses a separate directory for each candidate so its predictions can be scored later.
"""

from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.common import positive_weights, save_rows
from experiments.dinov2_final import settings, sources
from experiments.dinov2_final.augmentation import (
    build_roi_augmentation,
    sequence_collate_fn,
)
from experiments.dinov2_final.loss import T0EventLoss
from experiments.dinov2_final.settings import (
    QualityCandidate,
    ROICandidate,
    T0Candidate,
    T0LocCandidate,
)
from experiments.roi_training import roi_loss, roi_optimizer, tune_roi_threshold
from experiments.thresholds import select_thresholds, tune_thresholds
from experiments.video_tcn.training import build_loss, fit_temporal
from methods.dinov2_final import T0EventMethod
from methods.dinov2_roi import ROIMethod
from methods.dinov2_tcn import DINOv2TCNMethod


def _fit_sequence(
    method, train, validation, *, candidate, criterion, checkpoint, **augmentation
):
    """Augment training sequences only. Validation always sees the original frames."""
    return fit_temporal(
        method,
        DataLoader(
            train,
            batch_size=settings.VIDEO_BATCH_SIZE,
            shuffle=True,
            collate_fn=sequence_collate_fn(**augmentation),
        ),
        DataLoader(
            validation,
            batch_size=settings.VIDEO_BATCH_SIZE,
            collate_fn=sequence_collate_fn(),
        ),
        criterion=criterion,
        learning_rate=candidate.lr,
        weight_decay=settings.TEMPORAL_WEIGHT_DECAY,
        num_epochs=settings.MAX_TEMPORAL_EPOCHS,
        checkpoint_path=checkpoint,
        patience=settings.EARLY_STOPPING_PATIENCE,
    )


def train_quality(
    train, validation, *, candidate: QualityCandidate, device, output_dir: Path
):
    """Train the quality TCN with auxiliary t0 supervision."""
    criterion = build_loss(
        train,
        class_weight_power=settings.CLASS_WEIGHT_POWER,
        t0_weight=settings.T0_BASELINE_WEIGHT,
    )
    torch.manual_seed(settings.SEED)
    method = DINOv2TCNMethod(
        width=candidate.width,
        dilations=settings.DILATIONS,
        dropout=candidate.dropout,
        kernel_size=candidate.kernel_size,
        threshold=settings.INITIAL_THRESHOLD,
        device=device,
    )
    history = _fit_sequence(
        method,
        train,
        validation,
        candidate=candidate,
        criterion=criterion,
        checkpoint=output_dir / "trials/quality_tcn/trial_01.pt",
        noise_std=candidate.noise_std,
        frame_dropout=candidate.frame_dropout,
    )
    epoch = history["best_epoch"]
    row = {
        **asdict(candidate),
        "best_epoch": epoch,
        "validation_loss": history["validation_loss"][epoch - 1],
        "val_quality_loss": history["validation_quality_loss"][epoch - 1],
    }
    save_rows(output_dir / "trials_quality.csv", [row])
    tune_thresholds(method, validation, input_key="features")
    return method


def train_roi(
    features,
    *,
    train_cases,
    validation_cases,
    candidate: ROICandidate,
    encoder,
    device,
    num_workers: int,
    output_dir: Path,
) -> ROIMethod:
    """Use the video records to index letterboxed frames for the ROI-only branch."""
    torch.manual_seed(settings.SEED)
    method = ROIMethod(
        trainable_blocks=candidate.trainable_blocks,
        threshold=settings.INITIAL_THRESHOLD,
        device=device,
        augmentation=build_roi_augmentation(candidate.preset),
    )
    pipeline = sources.branch_pipeline(
        "roi_branch", method, encoder=encoder, num_workers=num_workers
    )
    # Building an uncached frame loader consumes a CPU seed. Keep the shuffle and
    # augmentation sequence identical for cold and warm feature caches.
    with torch.random.fork_rng(devices=[]):
        train_loader = pipeline.frame_loader(
            features, train_cases, batch_size=settings.FRAME_BATCH_SIZE, shuffle=True
        )
        validation_loader = pipeline.frame_loader(
            features, validation_cases, batch_size=settings.FRAME_BATCH_SIZE
        )
    filename = f"{candidate.preset}_b{candidate.trainable_blocks}.pt"
    history = method.fit(
        train_loader,
        validation_loader,
        optimizer=roi_optimizer(
            method,
            head_lr=settings.ROI_HEAD_LR,
            backbone_lr=settings.ROI_BACKBONE_LR,
            weight_decay=settings.ROI_WEIGHT_DECAY,
        ),
        criterion=roi_loss(train_loader, power=settings.CLASS_WEIGHT_POWER),
        num_epochs=settings.MAX_ROI_EPOCHS,
        checkpoint_path=output_dir / "trials/roi_branch" / filename,
        early_stopping_patience=settings.ROI_EARLY_STOPPING_PATIENCE,
    )
    epoch = history["best_epoch"]
    row = {
        **asdict(candidate),
        "best_epoch": epoch,
        "validation_loss": history["validation_loss"][epoch - 1],
    }
    save_rows(output_dir / "trials_roi.csv", [row])
    tune_roi_threshold(method, pipeline.video_loader(features, validation_cases))
    return method


def train_t0_loc(
    train, validation, *, candidate: T0LocCandidate, device, output_dir: Path
):
    """Fit the location head and measure frame errors on visible events only."""
    torch.manual_seed(settings.SEED)
    method = DINOv2TCNMethod(
        width=candidate.width,
        dilations=settings.DILATIONS,
        dropout=candidate.dropout,
        kernel_size=candidate.kernel_size,
        past_steps=candidate.past_steps,
        t0_prediction="argmax",
        threshold=settings.INITIAL_THRESHOLD,
        device=device,
    )
    criterion = build_loss(
        train,
        class_weight_power=settings.CLASS_WEIGHT_POWER,
        t0_weight=candidate.t0_weight,
        quality_weight=candidate.quality_weight,
        t0_l1_weight=candidate.t0_l1_weight,
    )
    history = _fit_sequence(
        method,
        train,
        validation,
        candidate=candidate,
        criterion=criterion,
        checkpoint=output_dir / "trials/t0_loc/t0_loc_01.pt",
    )
    errors = []
    for video in validation:
        target = int(video["t0"])
        if target >= 0:
            prediction = method.predict(video["features"])
            errors.append(abs(int(prediction.t0_scores.argmax()) - target))
    row = {
        **asdict(candidate),
        "best_epoch": history["best_epoch"],
        "validation_t0_mae": float(np.mean(errors)) if errors else float("inf"),
        "validation_t0_exact": float(np.mean(np.equal(errors, 0))) if errors else 0.0,
    }
    save_rows(output_dir / "trials_t0_loc.csv", [row])
    tune_thresholds(method, validation, input_key="features")
    return method


def train_t0_event(
    train, validation, *, candidate: T0Candidate, device, output_dir: Path
):
    """Learn whether t0 is visible using all videos, including those without an event."""
    targets = torch.cat([video["target"] for video in train])
    visible = sum(1 for video in train if video["t0"] >= 0)
    hidden = len(train) - visible
    presence_weight = (max(hidden, 1) / max(visible, 1)) ** settings.CLASS_WEIGHT_POWER

    torch.manual_seed(settings.SEED)
    method = T0EventMethod(
        width=candidate.width,
        dilations=settings.DILATIONS,
        dropout=candidate.dropout,
        kernel_size=candidate.kernel_size,
        past_steps=candidate.past_steps,
        threshold=settings.INITIAL_THRESHOLD,
        device=device,
    )
    criterion = T0EventLoss(
        positive_weights=positive_weights(targets, power=settings.CLASS_WEIGHT_POWER),
        quality_weight=candidate.quality_weight,
        t0_weight=candidate.t0_weight,
        t0_l1_weight=candidate.t0_l1_weight,
        t0_presence_weight=candidate.t0_presence_weight,
        presence_pos_weight=presence_weight,
    )
    history = _fit_sequence(
        method,
        train,
        validation,
        candidate=candidate,
        criterion=criterion,
        checkpoint=output_dir / "trials/t0_event/t0_01.pt",
        shift_max=candidate.shift_max,
    )
    epoch = history["best_epoch"]
    row = {
        **asdict(candidate),
        "best_epoch": epoch,
        "validation_t0_mae": history.get(
            "validation_t0_mae", history["validation_loss"]
        )[epoch - 1],
        "validation_t0_presence_acc": history["validation_t0_presence_acc"][epoch - 1],
    }
    save_rows(output_dir / "trials_t0.csv", [row])
    tune_thresholds(method, validation, input_key="features")
    _tune_presence_threshold(method, validation)
    return method


def _tune_presence_threshold(method, validation) -> None:
    targets = np.array([[video["t0"] >= 0] for video in validation], dtype=np.int64)
    scores = np.array(
        [[method.predict(video["features"]).t0_present_score] for video in validation],
        dtype=np.float64,
    )
    method.t0_presence_threshold = select_thresholds(
        targets, scores, [settings.INITIAL_THRESHOLD]
    )[0]
    print(f"t0_presence: threshold={method.t0_presence_threshold:.4f}", flush=True)
