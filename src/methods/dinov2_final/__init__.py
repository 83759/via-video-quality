"""Unified multi-branch DINOv2 architectures: sequential quality and t0 event+presence."""

from .method import EventVideoPredictions, SequentialQualityMethod, T0EventMethod
from .model import (
    QUALITY_ONLY_TARGETS,
    EventVideoLogits,
    SequentialQualityCNN,
    T0EventTCN,
)
from .pipeline import (
    SequentialQualityPipeline,
    T0EventPipeline,
    benchmark_single_video_inference,
)

__all__ = [
    "EventVideoLogits",
    "EventVideoPredictions",
    "QUALITY_ONLY_TARGETS",
    "SequentialQualityCNN",
    "SequentialQualityMethod",
    "SequentialQualityPipeline",
    "T0EventMethod",
    "T0EventPipeline",
    "T0EventTCN",
    "benchmark_single_video_inference",
]
