"""Train and predict the ROI-only branch on cached uint8 frames."""

from typing import Callable, Optional

import numpy as np
import torch

from methods.base import Predictions
from methods.dinov2_roi.model import IMAGE_SIZE, ROIViT, dinov2_backbone
from methods.torch_method import TorchMethod


class ROIMethod(TorchMethod):
    """trainable_blocks only sets which weights train, so any value loads any checkpoint.

    extra_features is the number of precomputed values given with each frame.
    """

    def __init__(
        self,
        *,
        trainable_blocks: int = 0,
        extra_features: int = 0,
        threshold=0.5,
        device: torch.device,
        augmentation: Optional[Callable] = None,
    ):
        super().__init__(
            ROIViT(
                dinov2_backbone(),
                trainable_blocks=trainable_blocks,
                extra_features=extra_features,
            ),
            target_names=("roi",),
            image_size=(IMAGE_SIZE, IMAGE_SIZE),
            threshold=threshold,
            device=device,
        )
        self.extra_features = extra_features
        self.augmentation = augmentation

    @torch.inference_mode()
    def predict(
        self, images: torch.Tensor, extra: Optional[torch.Tensor] = None
    ) -> Predictions:
        """Average the scores of each frame and its horizontal mirror image."""
        self.model.eval()
        images = images.to(self.device)
        extra = self._extra(extra, len(images))
        scores = (
            self.model(images, extra).sigmoid()
            + self.model(images.flip(-1), extra).sigmoid()
        ) / 2
        scores = scores.cpu().numpy()
        return Predictions(scores, (scores >= self.threshold).astype(np.int64))

    def _batch_loss(self, batch, criterion):
        images, extra, targets = (tensor.to(self.device) for tensor in batch)
        if self.model.training and self.augmentation is not None:
            if getattr(self.augmentation, "supports_batch", False):
                images = self.augmentation(images)
            else:
                images = torch.stack([self.augmentation(image) for image in images])
        return {"loss": criterion(self.model(images, extra), targets)}, len(images)

    def _extra(self, extra, frames: int) -> torch.Tensor:
        if extra is None:
            extra = torch.zeros(frames, self.extra_features)
        if extra.shape != (frames, self.extra_features):
            raise ValueError(f"Expected {self.extra_features} extra values per frame")
        return extra.float().to(self.device)
