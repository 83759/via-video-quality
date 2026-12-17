"""Evaluate a fitted video model using its saved architecture and thresholds."""

from pathlib import Path

import torch
from torchvision.models import ResNet18_Weights

from experiments.common import (
    check_checkpoint_split,
    create_run_dir,
    load_dataset,
    require_final_test,
    save_settings,
)
from methods.video_tcn import ResNet18Encoder, VideoTCNMethod
from methods.video_tcn.pipeline import VideoPipeline
from testing import test

CHECKPOINT = Path("best_video_tcn.pt")
FEATURE_CACHE = Path("results/features/resnet18")
FEATURE_BATCH_SIZE = 32
EXAMS_FILE = "annotations_exams.csv"


def run(
    dataset_config: dict,
    checkpoint_path: Path = CHECKPOINT,
    *,
    final_test: bool = False,
):
    require_final_test(final_test)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    method = VideoTCNMethod.from_checkpoint(checkpoint_path, device=device)
    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    check_checkpoint_split(dataset, Path(checkpoint_path))
    pipeline = VideoPipeline(
        method,
        encoder=ResNet18Encoder(ResNet18_Weights.IMAGENET1K_V1),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=0,
    )
    output_dir = create_run_dir("video_tcn_evaluate")
    save_settings(
        output_dir / "settings.json",
        {"checkpoint": checkpoint_path, "final_test": final_test},
    )
    return test(
        pipeline,
        dataset,
        output_dir=output_dir / "test",
    )
