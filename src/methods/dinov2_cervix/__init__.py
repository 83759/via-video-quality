"""DINOv2 temporal model with cervix-segmentation features."""

from .method import DINOv2CervixMethod
from .model import CervixDINOv2Encoder

__all__ = ["CervixDINOv2Encoder", "DINOv2CervixMethod"]
