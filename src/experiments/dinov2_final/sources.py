"""Fixed output routing, checkpoint restoration and timing for the final model."""

import tempfile
from pathlib import Path

from experiments.common import save_settings
from experiments.dinov2_final import settings
from methods.dinov2_final import (
    SequentialQualityMethod,
    SequentialQualityPipeline,
    T0EventPipeline,
    benchmark_single_video_inference,
)
from methods.dinov2_roi import DINOv2ROIPipeline, ROIMethod
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from methods.per_label import PerLabelPipeline
from methods.video_tcn.pipeline import VideoPipeline, video_features

# The final model's source for each output. Every candidate is still scored on
# validation, but only as a diagnostic; it does not change these sources.
FINAL_LABEL_SOURCES = {
    "blurry": "quality_tcn",
    "roi": "roi_branch",
    "reflections": "quality_tcn",
    "blood": "quality_tcn",
    "occlusion": "quality_tcn",
}
FINAL_T0_SOURCE = "t0_loc"
FINAL_T0_PRESENCE_SOURCE = "t0_event"


def final_selection(selection: dict) -> dict:
    """A run's selection with the final model's fixed sources."""
    return {
        **selection,
        "labels": dict(FINAL_LABEL_SOURCES),
        "t0": FINAL_T0_SOURCE,
        "t0_presence": FINAL_T0_PRESENCE_SOURCE,
    }


def require_no_segmentation(used_segmentation: bool) -> None:
    """Reject runs fitted when the ROI branch also read cervix U-Net masks."""
    if used_segmentation:
        raise ValueError(
            "This dinov2_final run was fitted with the cervix segmentation, "
            "which dinov2_final no longer uses; fit a new run"
        )


def load_quality_methods(run_dir: Path, *, device) -> dict:
    """Restore both quality branches and any sequential heads saved by older runs."""
    quality = DINOv2TCNMethod.from_checkpoint(
        run_dir / "best_quality_tcn.pt", device=device
    )
    roi = ROIMethod(device=device)
    roi.load(run_dir / "best_roi.pt")
    methods = {"quality_tcn": quality, "roi_branch": roi}
    for name in ("quality_seq", "quality_seq_gated"):
        path = run_dir / f"best_{name}.pt"
        if path.is_file():
            methods[name] = SequentialQualityMethod.from_checkpoint(path, device=device)
    return methods


def branch_pipeline(
    name,
    method,
    *,
    encoder,
    num_workers,
    feature_cache=settings.FEATURE_CACHE,
    image_cache=settings.IMAGE_CACHE,
):
    """Use the same input processing for CV candidates and fitted branches."""
    if name == "roi_branch":
        return DINOv2ROIPipeline(
            None,
            method,
            encoder=encoder,
            feature_cache_dir=feature_cache,
            image_cache_dir=image_cache,
            batch_size=settings.CACHE_BATCH_SIZE,
            num_workers=num_workers,
        )
    pipeline = T0EventPipeline if name == "t0_event" else VideoPipeline
    return pipeline(
        method,
        encoder=encoder,
        cache_dir=feature_cache,
        batch_size=settings.CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )


def development_features(dataset, *, encoder, device, num_workers):
    """Cache development videos only, before any branch is fitted."""
    return video_features(
        dataset.train,
        encoder=encoder,
        device=device,
        cache_dir=settings.FEATURE_CACHE,
        batch_size=settings.CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )


def build_sources(
    methods,
    *,
    encoder,
    num_workers,
    feature_cache=settings.FEATURE_CACHE,
    image_cache=settings.IMAGE_CACHE,
) -> dict:
    sources = {}
    # Legacy sequential heads need both the quality and ROI pipelines.
    for name in (
        "quality_tcn",
        "roi_branch",
        "t0_event",
        "quality_seq",
        "quality_seq_gated",
        "t0_loc",
    ):
        if name not in methods:
            continue
        method = methods[name]
        if name in ("quality_seq", "quality_seq_gated"):
            sources[name] = SequentialQualityPipeline(
                method, sources["roi_branch"], feature_pipeline=sources["quality_tcn"]
            )
        else:
            sources[name] = branch_pipeline(
                name,
                method,
                encoder=encoder,
                num_workers=num_workers,
                feature_cache=feature_cache,
                image_cache=image_cache,
            )
    return sources


def final_pipeline(sources, selection) -> PerLabelPipeline:
    return PerLabelPipeline(
        sources,
        selection["labels"],
        selection["t0"],
        t0_presence_source=selection["t0_presence"],
    )


def save_timing(pipeline, split, *, selection, methods, num_workers, output_dir):
    """Time the warm cache and repeat on a few videos with an empty feature cache."""
    warm = benchmark_single_video_inference(pipeline, split)
    with tempfile.TemporaryDirectory() as tmp:
        sources = build_sources(
            methods,
            encoder=DINOv2Encoder(),
            num_workers=num_workers,
            feature_cache=Path(tmp) / "features",
            image_cache=Path(tmp) / "letterbox",
        )
        cold = benchmark_single_video_inference(
            final_pipeline(sources, selection),
            split,
            max_videos=settings.TIMING_COLD_VIDEOS,
        )
    timing = {"warm_cached": warm, "cold_end_to_end": cold}
    save_settings(output_dir / "timing.json", timing)
    print(f"Single-video latency benchmark: {timing}", flush=True)
