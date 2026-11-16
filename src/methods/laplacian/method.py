"""Laplacian variance scoring and blurry-only prediction, without training."""

import math

import numpy as np
import torch
from PIL import Image

from methods.base import Predictions


class LaplacianMethod:
    target_names = ("blurry",)

    def __init__(self, *, image_size: tuple[int, int], threshold: float):
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Laplacian threshold must be finite and non-negative")
        if len(image_size) != 2 or min(image_size) < 3:
            raise ValueError("Laplacian images must be at least 3 x 3 pixels")
        self.image_size = image_size
        self.threshold = threshold

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        grayscale = image.convert("L").resize(
            self.image_size, Image.Resampling.BILINEAR
        )
        return torch.from_numpy(np.array(grayscale, dtype=np.float64, copy=True))

    def predict(self, images: torch.Tensor) -> Predictions:
        pixels = images.cpu().numpy()
        # Exclude the border so padding cannot introduce artificial edges.
        laplacian = (
            pixels[:, :-2, 1:-1]
            + pixels[:, 2:, 1:-1]
            + pixels[:, 1:-1, :-2]
            + pixels[:, 1:-1, 2:]
            - 4 * pixels[:, 1:-1, 1:-1]
        )
        variance = laplacian.var(axis=(1, 2)).reshape(-1, 1)
        # Negation gives all methods the same score direction for ROC/PR metrics.
        return Predictions(-variance, (variance < self.threshold).astype(np.int64))
