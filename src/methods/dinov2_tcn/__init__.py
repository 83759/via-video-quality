"""Video classification with a finetunable DINOv2 encoder and a temporal CNN."""

from .method import DINOv2TCNMethod
from .model import DINOv2Encoder

__all__ = ["DINOv2TCNMethod", "DINOv2Encoder"]
