"""Train and predict each branch: temporal quality labels, and frame ROI with t0."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from methods.base import Predictions
from methods.dinov3_resnet.model import (
    DINOV3_FEATURE_SIZE,
    ROI_COLUMN,
    T0_COLUMN,
    FrameROIT0Net,
    TemporalQualityCNN,
)
from methods.torch_method import TorchMethod


TEMPORAL_TARGETS = ("blurry", "reflections", "blood", "occlusion")
FRAME_TARGETS = ("roi",)


@dataclass
class FramePredictions(Predictions):
    t0_scores: np.ndarray


class TemporalQualityMethod(TorchMethod):
    def __init__(
        self,
        *,
        width: int,
        kernel_size: int,
        dilations: tuple[int, ...],
        dropout: float,
        threshold,
        device: torch.device,
    ):
        self.architecture = {
            "feature_size": DINOV3_FEATURE_SIZE,
            "width": width,
            "kernel_size": kernel_size,
            "dilations": tuple(dilations),
            "dropout": dropout,
            "num_labels": len(TEMPORAL_TARGETS),
        }
        super().__init__(
            TemporalQualityCNN(**self.architecture),
            target_names=TEMPORAL_TARGETS,
            image_size=(256, 256),
            threshold=threshold,
            device=device,
        )

    @torch.inference_mode()
    def predict(self, features: torch.Tensor) -> Predictions:
        """Predict a complete unpadded video, with one row per input frame."""
        self.model.eval()
        batched_features = features.unsqueeze(0).to(self.device)
        mask = torch.ones(
            batched_features.shape[:2],
            dtype=torch.bool,
            device=self.device,
        )
        scores = self.model(batched_features, mask)[0].sigmoid().cpu().numpy()
        return Predictions(scores, (scores >= self.threshold).astype(np.int64))

    def _batch_loss(self, batch, criterion):
        features = batch["features"].to(self.device)
        mask = batch["mask"].to(self.device)
        targets = batch["target"][..., self.target_indices].to(self.device)

        logits = self.model(features, mask)
        return {"loss": criterion(logits, targets, mask)}, len(features)

    def save(self, path: Path) -> None:
        _save_checkpoint(self, path)

    def load(self, path: Path) -> None:
        _load_checkpoint(self, path)

    @classmethod
    def from_checkpoint(cls, path: Path, *, device: torch.device):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        architecture = checkpoint["architecture"]
        method = cls(
            width=architecture["width"],
            kernel_size=architecture["kernel_size"],
            dilations=architecture["dilations"],
            dropout=architecture["dropout"],
            threshold=checkpoint["threshold"],
            device=device,
        )
        method.load(path)
        return method


class FrameROIT0Method(TorchMethod):
    def __init__(
        self,
        *,
        pretrained: bool,
        threshold,
        device: torch.device,
        augment: bool = False,
    ):
        self.architecture = {"backbone": "resnet18", "outputs": ["roi", "t0"]}
        super().__init__(
            FrameROIT0Net(pretrained=pretrained),
            target_names=FRAME_TARGETS,
            image_size=(224, 224),
            threshold=threshold,
            device=device,
        )
        self.augment = augment

    @torch.inference_mode()
    def predict(self, images: torch.Tensor) -> FramePredictions:
        """Score every frame of one video; t0 scores sum to one over the video."""
        self.model.eval()
        logits = self.model(images.to(self.device))
        scores = logits[:, [ROI_COLUMN]].sigmoid().cpu().numpy()
        t0_scores = logits[:, T0_COLUMN].softmax(dim=0).cpu().numpy()
        return FramePredictions(
            scores=scores,
            labels=(scores >= self.threshold).astype(np.int64),
            t0_scores=t0_scores,
        )

    def _batch_loss(self, batch, criterion):
        """Compute the loss of complete videos whose frames are concatenated."""
        images = batch["images"].to(self.device)
        targets = batch["target"][:, self.target_indices].to(self.device)
        t0 = batch["t0"].to(self.device)
        if self.model.training and self.augment:
            images = _random_flips(images)

        logits = self.model(images)
        return criterion(logits, targets, t0, batch["lengths"]), len(t0)

    def save(self, path: Path) -> None:
        _save_checkpoint(self, path)

    def load(self, path: Path) -> None:
        _load_checkpoint(self, path)


def _random_flips(images: torch.Tensor) -> torch.Tensor:
    """Flip each frame horizontally and vertically, each with probability 0.5."""
    for dimension in (-1, -2):
        flipped = torch.rand(len(images), device=images.device) < 0.5
        images = torch.where(
            flipped.view(-1, 1, 1, 1),
            images.flip(dimension),
            images,
        )
    return images


def _save_checkpoint(method: TorchMethod, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": method.architecture,
            "state_dict": method.model.state_dict(),
            "threshold": method.threshold,
            "target_names": method.target_names,
        },
        path,
    )


def _load_checkpoint(method: TorchMethod, path: Path) -> None:
    checkpoint = torch.load(path, map_location=method.device, weights_only=True)
    if checkpoint["architecture"] != method.architecture:
        raise ValueError("Checkpoint architecture does not match the method")
    if tuple(checkpoint["target_names"]) != method.target_names:
        raise ValueError("Checkpoint target order does not match the method")
    method.model.load_state_dict(checkpoint["state_dict"])
    method.threshold = checkpoint["threshold"]
    method.model.eval()
