"""Train and predict frame quality and event position using DINOv2 features."""

from pathlib import Path
from typing import Optional

import numpy as np
import torch

from data import TARGET_NAMES
from methods.dinov2_tcn.model import DINOv2TemporalCNN, DINOV2_FEATURE_SIZE
from methods.torch_method import TorchMethod
from methods.video_tcn.method import (
    VideoPredictions,
    normalize_temporal_architecture,
    validate_t0_prediction_mode,
    video_epoch_step,
)


class DINOv2TCNMethod(TorchMethod):
    # Subclasses may swap the temporal model for one with other frame features.
    model_class = DINOv2TemporalCNN
    feature_size = DINOV2_FEATURE_SIZE
    use_cudnn = False

    def __init__(
        self,
        *,
        width: int,
        dilations: tuple[int, ...],
        dropout: float,
        threshold,
        device: torch.device,
        kernel_size: int = 3,
        past_steps: Optional[int] = None,
        padding_mode: str = "zeros",
        use_temporal_diff: bool = False,
        t0_prediction: str = "argmax",
    ):
        self.t0_prediction = validate_t0_prediction_mode(t0_prediction)
        self.architecture = normalize_temporal_architecture(
            {
                "feature_size": self.feature_size,
                "width": width,
                "dilations": tuple(dilations),
                "dropout": dropout,
                "num_labels": len(TARGET_NAMES),
                "kernel_size": kernel_size,
                "past_steps": past_steps,
                "padding_mode": padding_mode,
                "use_temporal_diff": use_temporal_diff,
            }
        )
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
        with torch.backends.cudnn.flags(enabled=self.use_cudnn):
            logits = self.model(batched_features, mask)
        scores = logits.quality[0].sigmoid().cpu().numpy()
        t0_scores = logits.t0[0].softmax(dim=0).cpu().numpy()
        return VideoPredictions(
            scores=scores,
            labels=(scores >= self.threshold).astype(np.int64),
            t0_scores=t0_scores,
        )

    def _epoch_step(self, batch, criterion):
        return video_epoch_step(
            self.model,
            batch,
            criterion,
            self.device,
            t0_prediction=self.t0_prediction,
        )

    def _batch_loss(self, batch, criterion):
        losses, counts = self._epoch_step(batch, criterion)
        return losses, counts["loss"]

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
                "t0_prediction": self.t0_prediction,
            },
            path,
        )

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self._restore_checkpoint(checkpoint)

    def _restore_checkpoint(self, checkpoint: dict) -> None:
        if normalize_temporal_architecture(checkpoint["architecture"]) != self.architecture:
            raise ValueError(
                "Checkpoint temporal architecture does not match the method"
            )
        if tuple(checkpoint["target_names"]) != self.target_names:
            raise ValueError("Checkpoint target order does not match the method")
        self.model.load_state_dict(checkpoint["state_dict"])
        self.threshold = checkpoint["threshold"]
        self.t0_prediction = validate_t0_prediction_mode(
            checkpoint.get("t0_prediction", "argmax")
        )
        self.model.eval()

    @classmethod
    def from_checkpoint(cls, path: Path, *, device: torch.device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        architecture = normalize_temporal_architecture(checkpoint["architecture"])
        method = cls(
            width=architecture["width"],
            dilations=architecture["dilations"],
            dropout=architecture["dropout"],
            threshold=checkpoint["threshold"],
            device=device,
            kernel_size=architecture["kernel_size"],
            past_steps=architecture["past_steps"],
            padding_mode=architecture["padding_mode"],
            use_temporal_diff=architecture["use_temporal_diff"],
            t0_prediction=checkpoint.get("t0_prediction", "argmax"),
        )
        method._restore_checkpoint(checkpoint)
        return method
