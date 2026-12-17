"""Assemble the same three candidate pipelines during training and restoration."""

from pathlib import Path

from methods.dinov2_cervix import CervixDINOv2Encoder
from methods.dinov2_cervix.model import mask_statistics_of
from methods.dinov2_roi import DINOv2ROIPipeline
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from methods.video_tcn.pipeline import VideoPipeline

SEGMENTATION_WEIGHTS = Path(
    "results/models/cervix_segmentation/resnet34_best_model.pth"
)
CACHE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
TCN_FEATURE_CACHE = Path("results/features/dinov2")
CERVIX_FEATURE_CACHE = Path("results/features/dinov2_cervix")
IMAGE_CACHE = Path("results/features/letterbox_frames")
EXAMS_FILE = "annotations_exams.csv"


def build_sources(cervix_method, roi_method, *, tcn_checkpoint, device, num_workers):
    """Return the candidate pipelines; the ROI branch reuses the cervix features."""
    cervix_encoder = CervixDINOv2Encoder(SEGMENTATION_WEIGHTS)
    return {
        "dinov2_tcn": VideoPipeline(
            DINOv2TCNMethod.from_checkpoint(tcn_checkpoint, device=device),
            encoder=DINOv2Encoder(),
            cache_dir=TCN_FEATURE_CACHE,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
        ),
        "dinov2_cervix": VideoPipeline(
            cervix_method,
            encoder=cervix_encoder,
            cache_dir=CERVIX_FEATURE_CACHE,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
        ),
        # Predicts with the cervix model, then replaces its ROI column.
        "roi_branch": DINOv2ROIPipeline(
            cervix_method,
            roi_method,
            encoder=cervix_encoder,
            feature_cache_dir=CERVIX_FEATURE_CACHE,
            image_cache_dir=IMAGE_CACHE,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
            extra_inputs=mask_statistics_of,
        ),
    }
