"""Evaluate a fitted dinov2_tcn_roi run with its saved models and thresholds.

--checkpoint names the run's best_roi.pt; the frozen temporal model is read
from best_dinov2_tcn.pt in the same run directory.
"""

from pathlib import Path

import torch

from experiments.common import (
    check_checkpoint_split,
    create_run_dir,
    load_dataset,
    require_final_test,
    save_settings,
)
from experiments.video_tcn.training import configure_workers
from methods.dinov2_roi import DINOv2ROIPipeline, ROIMethod
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from testing import test

CHECKPOINT = Path("best_roi.pt")
FEATURE_CACHE = Path("results/features/dinov2")
IMAGE_CACHE = Path("results/features/letterbox_frames")
CACHE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
EXAMS_FILE = "annotations_exams.csv"


def run(
    dataset_config: dict,
    checkpoint_path: Path = CHECKPOINT,
    *,
    final_test: bool = False,
):
    require_final_test(final_test)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    checkpoint_path = Path(checkpoint_path)
    temporal_checkpoint = checkpoint_path.parent / "best_dinov2_tcn.pt"

    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    check_checkpoint_split(dataset, checkpoint_path)
    roi_method = ROIMethod(device=device)
    roi_method.load(checkpoint_path)
    pipeline = DINOv2ROIPipeline(
        DINOv2TCNMethod.from_checkpoint(temporal_checkpoint, device=device),
        roi_method,
        encoder=DINOv2Encoder(),
        feature_cache_dir=FEATURE_CACHE,
        image_cache_dir=IMAGE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )

    output_dir = create_run_dir("dinov2_tcn_roi_evaluate")
    save_settings(
        output_dir / "settings.json",
        {"checkpoint": checkpoint_path, "final_test": final_test},
    )
    return test(pipeline, dataset, output_dir=output_dir / "test")
