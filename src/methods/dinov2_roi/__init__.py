"""ROI-only DINOv2 branch combined with a fitted DINOv2 temporal model."""

from .method import ROIMethod
from .pipeline import DINOv2ROIPipeline

__all__ = ["DINOv2ROIPipeline", "ROIMethod"]
