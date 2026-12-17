"""Train and predict t0 event presence/localization and sequential ROI-masked quality."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data import TARGET_NAMES
from methods.base import Predictions
from methods.dinov2_final.model import (
    QUALITY_ONLY_TARGETS,
    SequentialQualityCNN,
    T0EventTCN,
)
from methods.dinov2_tcn.model import DINOV2_FEATURE_SIZE
from methods.torch_method import TorchMethod
from methods.video_tcn.method import (
    VideoPredictions,
    normalize_temporal_architecture,
    select_t0_positions,
    validate_t0_prediction_mode,
)


@dataclass
class EventVideoPredictions(VideoPredictions):
    t0_present: bool
    t0_present_score: float


def validate_probability(value: float, name: str) -> float:
    threshold = float(value)
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return threshold


class T0EventMethod(TorchMethod):
    """Temporal CNN predicting frame quality, t0 frame position, and t0 presence."""

    use_cudnn = False

    def __init__(
        self,
        *,
        feature_size: int = DINOV2_FEATURE_SIZE,
        width: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
        dropout: float = 0.3,
        threshold=0.5,
        device: torch.device,
        kernel_size: int = 5,
        past_steps: int | None = 2,
        padding_mode: str = "zeros",
        use_temporal_diff: bool = False,
        t0_prediction: str = "argmax",
        t0_presence_threshold: float = 0.5,
    ):
        self.t0_prediction = validate_t0_prediction_mode(t0_prediction)
        self.t0_presence_threshold = validate_probability(
            t0_presence_threshold, "t0_presence_threshold"
        )
        self.architecture = normalize_temporal_architecture(
            {
                "feature_size": feature_size,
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
            T0EventTCN(**self.architecture),
            target_names=TARGET_NAMES,
            image_size=(224, 224),
            threshold=threshold,
            device=device,
        )

    @torch.inference_mode()
    def predict(self, features: torch.Tensor) -> EventVideoPredictions:
        """Predict frame quality, t0 distribution, and video-level t0 visibility."""
        self.model.eval()
        batched = features.unsqueeze(0).to(self.device)
        mask = torch.ones(batched.shape[:2], dtype=torch.bool, device=self.device)
        with torch.backends.cudnn.flags(enabled=self.use_cudnn):
            logits = self.model(batched, mask)
        scores = logits.quality[0].sigmoid().cpu().numpy()
        t0_scores = logits.t0[0].softmax(dim=0).cpu().numpy()
        present_score = float(logits.t0_presence[0].sigmoid().item())
        return EventVideoPredictions(
            scores=scores,
            labels=(scores >= self.threshold).astype(np.int64),
            t0_scores=t0_scores,
            t0_present=present_score >= self.t0_presence_threshold,
            t0_present_score=present_score,
        )

    def _epoch_step(self, batch, criterion):
        features = batch["features"].to(self.device)
        mask = batch["mask"].to(self.device)
        targets = batch["target"].to(self.device)
        t0 = batch["t0"].to(self.device)

        logits = self.model(features, mask)
        losses = criterion.components(logits, targets, t0, mask)
        counts = {name: len(features) for name in losses}

        annotated = t0 >= 0
        annotated_count = int(annotated.sum().item())
        if annotated_count > 0:
            probs = logits.t0[annotated].softmax(dim=1)
            predicted = select_t0_positions(probs, mode=self.t0_prediction)
            signed_error = (predicted - t0[annotated]).detach().float()
            losses["t0_mae"] = signed_error.abs().mean().item()
            losses["t0_bias"] = signed_error.mean().item()
            counts["t0_mae"] = annotated_count
            counts["t0_bias"] = annotated_count

        present_pred = logits.t0_presence.sigmoid() >= self.t0_presence_threshold
        present_acc = (present_pred == annotated).float().mean().item()
        losses["t0_presence_acc"] = present_acc
        counts["t0_presence_acc"] = len(features)
        return losses, counts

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
                "t0_prediction": self.t0_prediction,
                "t0_presence_threshold": self.t0_presence_threshold,
            },
            path,
        )

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self._restore_checkpoint(checkpoint)

    def _restore_checkpoint(self, checkpoint: dict) -> None:
        if (
            normalize_temporal_architecture(checkpoint["architecture"])
            != self.architecture
        ):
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
        self.t0_presence_threshold = validate_probability(
            checkpoint.get("t0_presence_threshold", 0.5),
            "t0_presence_threshold",
        )
        self.model.eval()

    @classmethod
    def from_checkpoint(cls, path: Path, *, device: torch.device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        architecture = normalize_temporal_architecture(checkpoint["architecture"])
        method = cls(
            feature_size=architecture["feature_size"],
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
            t0_presence_threshold=checkpoint.get("t0_presence_threshold", 0.5),
        )
        method._restore_checkpoint(checkpoint)
        return method


class SequentialQualityMethod(TorchMethod):
    """Non-ROI temporal quality classifier conditioned on predicted ROI visibility."""

    use_cudnn = False

    def __init__(
        self,
        *,
        feature_size: int = DINOV2_FEATURE_SIZE,
        width: int = 64,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64),
        dropout: float = 0.3,
        threshold=0.5,
        device: torch.device,
        kernel_size: int = 3,
        past_steps: int | None = None,
        padding_mode: str = "zeros",
        use_temporal_diff: bool = False,
        mask_roi_context: bool = True,
        gate_by_roi: bool = False,
    ):
        self.mask_roi_context = bool(mask_roi_context)
        self.gate_by_roi = bool(gate_by_roi)
        self.architecture = normalize_temporal_architecture(
            {
                "feature_size": feature_size,
                "width": width,
                "dilations": tuple(dilations),
                "dropout": dropout,
                "num_labels": len(QUALITY_ONLY_TARGETS),
                "kernel_size": kernel_size,
                "past_steps": past_steps,
                "padding_mode": padding_mode,
                "use_temporal_diff": use_temporal_diff,
            }
        )
        super().__init__(
            SequentialQualityCNN(
                **self.architecture,
                mask_roi_context=self.mask_roi_context,
            ),
            target_names=QUALITY_ONLY_TARGETS,
            image_size=(224, 224),
            threshold=threshold,
            device=device,
        )

    @torch.inference_mode()
    def predict(
        self,
        features: torch.Tensor,
        roi_visible_mask: torch.Tensor | None = None,
    ):
        """Predict non-ROI quality labels for one complete video."""
        self.model.eval()
        batched = features.unsqueeze(0).to(self.device)
        mask = torch.ones(batched.shape[:2], dtype=torch.bool, device=self.device)
        visible = (
            roi_visible_mask.unsqueeze(0).to(self.device)
            if roi_visible_mask is not None
            else None
        )
        with torch.backends.cudnn.flags(enabled=self.use_cudnn):
            scores = self.model(batched, mask, visible).quality[0].sigmoid()
        if self.gate_by_roi and visible is not None:
            scores = scores * visible[0].unsqueeze(1).to(scores.dtype)
        scores_np = scores.cpu().numpy()
        labels_np = (scores_np >= self.threshold).astype(np.int64)
        return Predictions(scores=scores_np, labels=labels_np)

    def _batch_loss(self, batch, criterion):
        features = batch["features"].to(self.device)
        mask = batch["mask"].to(self.device)
        targets = batch["target"][:, :, self.target_indices].to(self.device)
        visible = batch["roi_visible_mask"].to(self.device)
        logits = self.model(features, mask, visible)
        valid_mask = mask & visible
        return criterion.components(logits.quality, targets, valid_mask), len(features)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "architecture": self.architecture,
                "state_dict": self.model.state_dict(),
                "threshold": self.threshold,
                "target_names": self.target_names,
                "mask_roi_context": self.mask_roi_context,
                "gate_by_roi": self.gate_by_roi,
            },
            path,
        )

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self._restore_checkpoint(checkpoint)

    def _restore_checkpoint(self, checkpoint: dict) -> None:
        if (
            normalize_temporal_architecture(checkpoint["architecture"])
            != self.architecture
        ):
            raise ValueError(
                "Checkpoint sequential architecture does not match the method"
            )
        if tuple(checkpoint["target_names"]) != self.target_names:
            raise ValueError("Checkpoint target order does not match the method")
        self.model.load_state_dict(checkpoint["state_dict"])
        self.threshold = checkpoint["threshold"]
        self.mask_roi_context = bool(checkpoint.get("mask_roi_context", True))
        self.gate_by_roi = bool(checkpoint.get("gate_by_roi", False))
        self.model.mask_roi_context = self.mask_roi_context
        self.model.eval()

    @classmethod
    def from_checkpoint(cls, path: Path, *, device: torch.device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        architecture = normalize_temporal_architecture(checkpoint["architecture"])
        method = cls(
            feature_size=architecture["feature_size"],
            width=architecture["width"],
            dilations=architecture["dilations"],
            dropout=architecture["dropout"],
            threshold=checkpoint["threshold"],
            device=device,
            kernel_size=architecture["kernel_size"],
            past_steps=architecture["past_steps"],
            padding_mode=architecture["padding_mode"],
            use_temporal_diff=architecture["use_temporal_diff"],
            mask_roi_context=checkpoint.get("mask_roi_context", True),
            gate_by_roi=checkpoint.get("gate_by_roi", False),
        )
        method._restore_checkpoint(checkpoint)
        return method
