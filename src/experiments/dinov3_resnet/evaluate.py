"""Evaluate a fitted dinov3_resnet run using its saved branches and thresholds.

--checkpoint names the run's best_temporal.pt; best_frame_resnet.pt is read
from the same run directory.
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
from methods.dinov3_resnet import (
    DINOv3Encoder,
    DINOv3ResNetPipeline,
    FrameROIT0Method,
    TemporalQualityMethod,
)
from testing import test

CHECKPOINT = Path("best_temporal.pt")
FEATURE_CACHE = Path("results/features/dinov3")
IMAGE_CACHE = Path("results/features/resnet18_frames")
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
    frame_checkpoint = checkpoint_path.parent / "best_frame_resnet.pt"

    temporal_method = TemporalQualityMethod.from_checkpoint(
        checkpoint_path, device=device
    )
    frame_method = FrameROIT0Method(pretrained=False, threshold=0.5, device=device)
    frame_method.load(frame_checkpoint)

    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    check_checkpoint_split(dataset, checkpoint_path)
    pipeline = DINOv3ResNetPipeline(
        temporal_method,
        frame_method,
        encoder=DINOv3Encoder(),
        feature_cache_dir=FEATURE_CACHE,
        image_cache_dir=IMAGE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )

    output_dir = create_run_dir("dinov3_resnet_evaluate")
    save_settings(
        output_dir / "settings.json",
        {
            "checkpoint": checkpoint_path,
            "frame_checkpoint": frame_checkpoint,
            "final_test": final_test,
        },
    )
    return test(pipeline, dataset, output_dir=output_dir / "test")
