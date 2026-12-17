"""Evaluate a fitted DINOv2 video model using its saved architecture and thresholds."""

from pathlib import Path

import torch

from experiments.common import (
    check_checkpoint_split,
    create_run_dir,
    load_dataset,
    require_final_test,
    save_settings,
)
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from methods.video_tcn.pipeline import VideoPipeline
from testing import test

CHECKPOINT = Path("best_dinov2_tcn.pt")
FEATURE_CACHE = Path("results/features/dinov2")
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
    method = DINOv2TCNMethod.from_checkpoint(checkpoint_path, device=device)
    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    check_checkpoint_split(dataset, Path(checkpoint_path))
    pipeline = VideoPipeline(
        method,
        encoder=DINOv2Encoder(),
        cache_dir=FEATURE_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=0,
    )
    output_dir = create_run_dir("dinov2_tcn_evaluate")
    save_settings(
        output_dir / "settings.json",
        {"checkpoint": checkpoint_path, "final_test": final_test},
    )
    return test(
        pipeline,
        dataset,
        output_dir=output_dir / "test",
    )
