"""Train and predict frame quality and event position using video features."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from data import TARGET_NAMES
from methods.base import Predictions
from methods.torch_method import TorchMethod
from methods.video_tcn.model import PADDING_MODES, TemporalCNN, resolve_past_steps

T0_PREDICTION_MODES = ("argmax", "expected")


def validate_t0_prediction_mode(mode: str) -> str:
    if mode not in T0_PREDICTION_MODES:
        raise ValueError(f"Unsupported t0_prediction mode: {mode!r}")
    return mode


def select_t0_positions(t0_scores: torch.Tensor, mode: str = "argmax") -> torch.Tensor:
    """Select predicted 0-based frame indices from normalized t0 probabilities."""
    validate_t0_prediction_mode(mode)
    if mode == "argmax":
        return t0_scores.argmax(dim=1)
    positions = torch.arange(
        t0_scores.shape[1], device=t0_scores.device, dtype=t0_scores.dtype
    )
    expected = (t0_scores * positions.unsqueeze(0)).sum(dim=1)
    return expected.round().long().clamp(0, t0_scores.shape[1] - 1)


def normalize_temporal_architecture(architecture: dict) -> dict:
    """Fill default kernel and padding settings so legacy checkpoints load cleanly."""
    kernel_size = architecture.get("kernel_size", 3)
    past_steps = resolve_past_steps(kernel_size, architecture.get("past_steps"))
    padding_mode = architecture.get("padding_mode", "zeros")
    if padding_mode not in PADDING_MODES:
        raise ValueError(f"Unsupported padding_mode: {padding_mode!r}")
    return {
        "feature_size": architecture["feature_size"],
        "width": architecture["width"],
        "dilations": tuple(architecture["dilations"]),
        "dropout": architecture["dropout"],
        "num_labels": architecture["num_labels"],
        "kernel_size": kernel_size,
        "past_steps": past_steps,
        "padding_mode": padding_mode,
        "use_temporal_diff": bool(architecture.get("use_temporal_diff", False)),
    }


def video_epoch_step(
    model,
    batch: dict,
    criterion,
    device: torch.device,
    *,
    t0_prediction: str = "argmax",
) -> tuple[dict, dict[str, int]]:
    """Compute video losses plus t0 error diagnostics over annotated t0 videos."""
    features = batch["features"].to(device)
    mask = batch["mask"].to(device)
    targets = batch["target"].to(device)
    t0 = batch["t0"].to(device)

    logits = model(features, mask)
    losses = criterion.components(logits, targets, t0, mask)
    counts = {name: len(features) for name in losses}

    annotated = t0 >= 0
    annotated_count = int(annotated.sum().item())
    if annotated_count > 0:
        probs = logits.t0[annotated].softmax(dim=1)
        predicted = select_t0_positions(probs, mode=t0_prediction)
        signed_error = (predicted - t0[annotated]).detach().float()
        losses["t0_mae"] = signed_error.abs().mean().item()
        losses["t0_bias"] = signed_error.mean().item()
        counts["t0_mae"] = annotated_count
        counts["t0_bias"] = annotated_count

    return losses, counts


@dataclass
class VideoPredictions(Predictions):
    t0_scores: np.ndarray


class VideoTCNMethod(TorchMethod):
    """Fit a temporal CNN to cached features and restore its complete inference state."""

    model_class = TemporalCNN
    feature_size = 512
    encoder_name = "ResNet18_Weights.IMAGENET1K_V1"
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
        past_steps: int | None = None,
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
                "encoder": self.encoder_name,
                "t0_prediction": self.t0_prediction,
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
