"""Train and predict frame quality and event position using DINOv2 features."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data import TARGET_NAMES
from methods.base import Predictions
from methods.torch_method import TorchMethod
from methods.dinov2_tcn.model import DINOv2TemporalCNN, DINOV2_FEATURE_SIZE


@dataclass
class VideoPredictions(Predictions):
    t0_scores: np.ndarray


class DINOv2TCNMethod(TorchMethod):
    # Subclasses may swap the temporal model for one with other frame features.
    model_class = DINOv2TemporalCNN
    feature_size = DINOV2_FEATURE_SIZE

    def __init__(
        self,
        *,
        width: int,
        dilations: tuple[int, ...],
        dropout: float,
        threshold,
        device: torch.device,
    ):
        self.architecture = {
            "feature_size": self.feature_size,
            "width": width,
            "dilations": tuple(dilations),
            "dropout": dropout,
            "num_labels": len(TARGET_NAMES),
        }
        super().__init__(
            self.model_class(**self.architecture),
            target_names=TARGET_NAMES,
            image_size=(224, 224),
            threshold=threshold,
            device=device,
        )

    @torch.inference_mode()
    def predict(self, features: torch.Tensor) -> VideoPredictions:
        """Predict a complete unpadded video, with one row per input frame."""
        self.model.eval()
        batched_features = features.unsqueeze(0).to(self.device)
        mask = torch.ones(
            batched_features.shape[:2],
            dtype=torch.bool,
            device=self.device,
        )
        logits = self.model(batched_features, mask)
        scores = logits.quality[0].sigmoid().cpu().numpy()
        t0_scores = logits.t0[0].softmax(dim=0).cpu().numpy()
        return VideoPredictions(
            scores=scores,
            labels=(scores >= self.threshold).astype(np.int64),
            t0_scores=t0_scores,
        )

    def _batch_loss(self, batch, criterion):
        features = batch["features"].to(self.device)
        mask = batch["mask"].to(self.device)
        targets = batch["target"].to(self.device)
        t0 = batch["t0"].to(self.device)

        logits = self.model(features, mask)
        losses = criterion.components(logits, targets, t0, mask)
        return losses, len(features)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "architecture": self.architecture,
                "state_dict": self.model.state_dict(),
                "threshold": self.threshold,
                "target_names": self.target_names,
                "encoder": "dinov2_vits14",
            },
            path,
        )

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self._restore_checkpoint(checkpoint)

    def _restore_checkpoint(self, checkpoint: dict) -> None:
        if checkpoint["architecture"] != self.architecture:
            raise ValueError(
                "Checkpoint temporal architecture does not match the method"
            )
        if tuple(checkpoint["target_names"]) != self.target_names:
            raise ValueError("Checkpoint target order does not match the method")
        self.model.load_state_dict(checkpoint["state_dict"])
        self.threshold = checkpoint["threshold"]
        self.model.eval()

    @classmethod
    def from_checkpoint(cls, path: Path, *, device: torch.device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        architecture = checkpoint["architecture"]
        method = cls(
            width=architecture["width"],
            dilations=architecture["dilations"],
            dropout=architecture["dropout"],
            threshold=checkpoint["threshold"],
            device=device,
        )
        method._restore_checkpoint(checkpoint)
        return method
