"""Prediction interface shared by learned and algorithmic methods."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch
from PIL import Image


@dataclass
class Predictions:
    """One column per method target; larger scores indicate a positive label.

    Scores need not be probabilities. Labels contain the method's final binary
    decisions, so testing never chooses or changes a decision threshold.
    """

    scores: np.ndarray
    labels: np.ndarray


class Method(Protocol):
    target_names: tuple[str, ...]

    def preprocess(self, image: Image.Image) -> torch.Tensor: ...

    def predict(self, images: torch.Tensor) -> Predictions: ...
