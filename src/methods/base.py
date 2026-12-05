"""Common prediction contracts for tensor methods and dataset pipelines."""

from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np
import torch
from PIL import Image


@dataclass
class Predictions:
    """Scores and final binary decisions, one column per method target."""

    scores: np.ndarray
    labels: np.ndarray


@dataclass
class DatasetPredictions(Predictions):
    """Predictions identified by case and frame, with optional t0 localization.

    Rows in all arrays follow identifiers. t0 maps each case to the method's
    chosen frame number; t0_scores contains one event score per identified frame.
    Methods choose binary decisions and event locations. Testing never tunes them.
    """

    target_names: tuple[str, ...]
    identifiers: list[tuple[str, int]]
    t0: dict[str, int] = field(default_factory=dict)
    t0_scores: Optional[np.ndarray] = None
    t0_present: Optional[dict[str, bool]] = None
    t0_present_scores: Optional[dict[str, float]] = None


class Method(Protocol):
    target_names: tuple[str, ...]

    def preprocess(self, image: Image.Image) -> torch.Tensor: ...

    def predict(self, images: torch.Tensor) -> Predictions: ...


class PredictionPipeline(Protocol):
    def predict(self, dataset) -> DatasetPredictions: ...
