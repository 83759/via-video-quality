"""DINOv2 ViT-S features plus a temporal CNN for quality labels and t0 localization.

Follows the exact feature caching and sequence modeling design as video_tcn,
replacing the frozen ResNet-18 encoder with a DINOv2 ViT-Small backbone.
Features (384-D) are extracted once in inference mode and cached on disk.
Only the temporal model trains on the cached sequences; image encoding is a
separate inference step and still requires memory for its frame batches.
"""

import os
from pathlib import Path

import torch

from experiments.common import (
    create_run_dir,
    evaluate_run,
    evaluation_settings,
    load_dataset,
    load_split,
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
from methods.video_tcn.pipeline import VideoPipeline


NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "20"))
VIDEO_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
HIDDEN_WIDTH = 128
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
KERNEL_SIZE = 3
PAST_STEPS = 1
DROPOUT = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CLASS_WEIGHT_POWER = 0.5
T0_LOSS_WEIGHT = 0.3
INITIAL_THRESHOLD = 0.5
TRAIN_RATIO = 0.8
SEED = 42
FEATURE_CACHE = Path("results/features/dinov2")
EXAMS_FILE = "annotations_exams.csv"


def run(dataset_config: dict, *, final_test: bool = False):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)

    output_dir = create_run_dir("dinov2_tcn")
    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    if not dataset.exams_file.is_file():
        raise FileNotFoundError(f"Exam annotations not found: {dataset.exams_file}")

    method = DINOv2TCNMethod(
        width=HIDDEN_WIDTH,
        dilations=DILATIONS,
        dropout=DROPOUT,
        threshold=INITIAL_THRESHOLD,
        device=device,
        kernel_size=KERNEL_SIZE,
        past_steps=PAST_STEPS,
    )
    pipeline = VideoPipeline(
        method,
        encoder=DINOv2Encoder(),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
    )

    features = pipeline.transform(dataset.train)
    train_set, validation_set = split_development_videos(
        features, train_ratio=TRAIN_RATIO, seed=SEED
    )
    save_splits(
        output_dir / "splits.csv",
        train=train_set,
        validation=validation_set,
        test=dataset.test,
    )

    validation_frames = load_split(dataset, output_dir / "splits.csv", "validation")
    _save_experiment_settings(output_dir, method, final_test=final_test)
    history = _train(pipeline, train_set, validation_set, output_dir)
    save_loss_diagnostics(history, output_dir, t0_weight=T0_LOSS_WEIGHT)
    threshold_selection = tune_thresholds(
        method,
        validation_set,
        input_key="features",
    )
    method.save(output_dir / "best_dinov2_tcn.pt")
    save_settings(output_dir / "thresholds.json", threshold_selection)

    result = evaluate_run(
        pipeline,
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )
    return method, history, result


def _train(
    pipeline: VideoPipeline, train_set, validation_set, output_dir: Path
) -> dict:
    method = pipeline.method
    criterion = build_loss(
        train_set,
        class_weight_power=CLASS_WEIGHT_POWER,
        t0_weight=T0_LOSS_WEIGHT,
    )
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
        checkpoint_path=output_dir / "best_dinov2_tcn.pt",
    )


def _save_experiment_settings(
    output_dir: Path, method: DINOv2TCNMethod, *, final_test: bool
) -> None:
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            "method": type(method).__name__,
            "encoder": "vit_small_patch14_dinov2.lvd142m",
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
