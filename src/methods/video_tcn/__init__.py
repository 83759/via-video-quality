"""Video classification with frozen ResNet-18 features and a temporal CNN."""

from .method import VideoTCNMethod
from .model import ResNet18Encoder

__all__ = ["VideoTCNMethod", "ResNet18Encoder"]
