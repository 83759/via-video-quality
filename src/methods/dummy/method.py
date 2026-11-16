"""Small trainable network for exercising experiments and testing."""

from torch import nn

from data import TARGET_NAMES
from methods.torch_method import TorchMethod


class DummyMethod(TorchMethod):
    def __init__(self, *, image_size, threshold, device):
        model = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, len(TARGET_NAMES)),
        )
        super().__init__(
            model,
            target_names=TARGET_NAMES,
            image_size=image_size,
            threshold=threshold,
            device=device,
        )
