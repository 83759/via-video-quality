"""Frozen ResNet-18 plus a temporal CNN for quality labels and t0 localization."""

from pathlib import Path

import torch
from torchvision.models import ResNet18_Weights

from experiments.common import create_run_dir, load_video_dataset
from experiments.video_tcn.training import configure_workers, train_baseline
from methods.video_tcn import ResNet18Encoder, VideoTCNMethod
from methods.video_tcn.pipeline import VideoPipeline

NUM_EPOCHS = 20
VIDEO_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 4
HIDDEN_WIDTH = 64
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
KERNEL_SIZE = 3
PAST_STEPS = 1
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


def run(dataset_config: dict, *, final_test: bool = False):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)

    output_dir = create_run_dir("video_tcn")
    dataset = load_video_dataset(dataset_config, exams_file=EXAMS_FILE)
    method = VideoTCNMethod(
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
        encoder=ResNet18Encoder(ResNet18_Weights.IMAGENET1K_V1),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
    )
    return train_baseline(
        pipeline,
        dataset,
        checkpoint=output_dir / "best_video_tcn.pt",
        encoder_name="ResNet18_Weights.IMAGENET1K_V1",
        train_ratio=TRAIN_RATIO,
        seed=SEED,
        video_batch_size=VIDEO_BATCH_SIZE,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        class_weight_power=CLASS_WEIGHT_POWER,
        t0_weight=T0_LOSS_WEIGHT,
        final_test=final_test,
    )
