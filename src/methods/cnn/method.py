"""Trainable CNN method with reusable preprocessing and prediction."""

from data import TARGET_NAMES
from methods.cnn.model import SimpleCNN
from methods.torch_method import TorchMethod


class CNNMethod(TorchMethod):
    def __init__(self, *, image_size, threshold, dropout, device):
        super().__init__(
            SimpleCNN(num_classes=len(TARGET_NAMES), dropout=dropout),
            target_names=TARGET_NAMES,
            image_size=image_size,
            threshold=threshold,
            device=device,
        )
