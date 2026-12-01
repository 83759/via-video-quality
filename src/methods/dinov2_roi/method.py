"""Train and predict the ROI-only branch on cached uint8 frames."""

from typing import Callable, Optional

import torch

from methods.base import Predictions
from methods.dinov2_roi.model import IMAGE_SIZE, ROIViT, dinov2_backbone
from methods.torch_method import TorchMethod


class ROIMethod(TorchMethod):
    """trainable_blocks only sets which weights train, so any value loads any checkpoint."""

    def __init__(
        self,
        *,
        trainable_blocks: int = 0,
        threshold=0.5,
        device: torch.device,
        augmentation: Optional[Callable] = None,
    ):
        super().__init__(
            ROIViT(dinov2_backbone(), trainable_blocks=trainable_blocks),
            target_names=("roi",),
            image_size=(IMAGE_SIZE, IMAGE_SIZE),
            threshold=threshold,
            device=device,
        )
        self.augmentation = augmentation

    def predict(self, images: torch.Tensor) -> Predictions:
        """Average the scores of each frame and its horizontal mirror image."""
        scores = (
            super().predict(images).scores + super().predict(images.flip(-1)).scores
        ) / 2
        return Predictions(scores, (scores >= self.threshold).astype(int))

    def _batch_loss(self, batch, criterion):
        images, targets = (tensor.to(self.device) for tensor in batch)
        if self.model.training and self.augmentation is not None:
            images = torch.stack([self.augmentation(image) for image in images])
        return {"loss": criterion(self.model(images), targets)}, len(images)
