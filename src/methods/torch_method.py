"""Reusable training and prediction for image classifiers implemented in PyTorch."""

import sys
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import TARGET_NAMES
from methods.base import Predictions


def preprocess_rgb(image: Image.Image, *, image_size) -> torch.Tensor:
    image = image.convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
    pixels = np.array(image, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1)


class TorchMethod:
    # Dilated 1D convolutions can hit PyTorch cuDNN v8 engine-lookup failures.
    use_cudnn: bool = True

    def __init__(
        self,
        model: nn.Module,
        *,
        target_names: tuple[str, ...],
        image_size: tuple[int, int],
        threshold: float,
        device: torch.device,
    ) -> None:
        if not target_names or len(set(target_names)) != len(target_names):
            raise ValueError("Method targets must be non-empty and unique")
        self.target_indices = [TARGET_NAMES.index(name) for name in target_names]
        self.target_names = target_names
        self.image_size = image_size
        # DataLoader workers need only this transform, not a copy of the model.
        self.preprocess = partial(preprocess_rgb, image_size=image_size)
        self.threshold = threshold
        self.device = device
        self.model = model.to(device)

    @property
    def threshold(self):
        return self._threshold

    @threshold.setter
    def threshold(self, value):
        thresholds = np.asarray(value, dtype=float)
        if thresholds.shape not in ((), (len(self.target_names),)):
            raise ValueError("Provide one threshold or one per method target")
        if (
            not np.isfinite(thresholds).all()
            or ((thresholds < 0) | (thresholds > 1)).any()
        ):
            raise ValueError("Probability thresholds must be between 0 and 1")
        self._threshold = thresholds.tolist()

    @torch.inference_mode()
    def predict(self, images: torch.Tensor) -> Predictions:
        self.model.eval()
        with torch.backends.cudnn.flags(enabled=self.use_cudnn):
            logits = self.model(images.to(self.device))
        scores = torch.sigmoid(logits).cpu().numpy()
        return Predictions(scores, (scores >= self.threshold).astype(np.int64))

    def _epoch(self, loader, criterion, optimizer=None) -> dict[str, float]:
        training = optimizer is not None
        self.model.train(training)
        totals = {}
        counts = {}

        with (
            torch.backends.cudnn.flags(enabled=self.use_cudnn),
            torch.set_grad_enabled(training),
            tqdm(
                loader,
                desc="Training" if training else "Validation",
                unit="batch",
                file=sys.stdout,
                mininterval=0.5,
                miniters=1,
                ncols=100,
                disable=False,
            ) as progress,
        ):
            for batch in progress:
                if training:
                    optimizer.zero_grad()

                metrics, metric_counts = self._epoch_step(batch, criterion)
                if training:
                    metrics["loss"].backward()
                    optimizer.step()

                for name, value in metrics.items():
                    weight = metric_counts[name]
                    if weight <= 0:
                        continue
                    scalar = value.item() if torch.is_tensor(value) else float(value)
                    totals[name] = totals.get(name, 0.0) + scalar * weight
                    counts[name] = counts.get(name, 0) + weight
                progress.set_postfix(
                    {
                        name: f"{totals[name] / counts[name]:.4f}"
                        for name in totals
                    },
                    refresh=False,
                )

        if not counts:
            raise ValueError("Training and validation loaders must not be empty")
        return {name: totals[name] / counts[name] for name in totals}

    def _epoch_step(self, batch, criterion) -> tuple[dict, dict[str, int]]:
        """Return scalar metrics/losses and their averaging sample counts."""
        losses, batch_size = self._batch_loss(batch, criterion)
        return losses, {name: batch_size for name in losses}

    def _batch_loss(self, batch, criterion):
        """Return the optimization loss and optional scalar diagnostics with batch size."""
        images = batch["image"].to(self.device)
        targets = batch["target"][:, self.target_indices].to(self.device)
        logits = self.model(images)
        return {"loss": criterion(logits, targets)}, len(images)

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        *,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        num_epochs: int,
        checkpoint_path: Path,
        early_stopping_patience: Optional[int] = None,
    ) -> dict:
        """Train using supplied choices, then restore the best validation epoch."""
        if num_epochs < 1:
            raise ValueError("num_epochs must be positive")
        if early_stopping_patience is not None and early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        if not len(train_loader) or not len(validation_loader):
            raise ValueError("Training and validation loaders must not be empty")
        criterion = criterion.to(self.device)
        history = {"train_loss": [], "validation_loss": []}
        best_loss = float("inf")

        for epoch in range(1, num_epochs + 1):
            print(f"Epoch {epoch:02d}/{num_epochs:02d}", flush=True)
            train_losses = self._epoch(train_loader, criterion, optimizer)
            validation_losses = self._epoch(validation_loader, criterion)
            summaries = []
            for phase, losses in (
                ("train", train_losses),
                ("validation", validation_losses),
            ):
                for name, value in losses.items():
                    if not np.isfinite(value):
                        raise ValueError(f"{phase} {name} is not finite")
                    history.setdefault(f"{phase}_{name}", []).append(value)
                summary = ", ".join(
                    f"{name}={value:.4f}" for name, value in losses.items()
                )
                summaries.append(f"{phase.capitalize()}: {summary}")
            print(
                f"Epoch {epoch:02d}/{num_epochs:02d} | " + " | ".join(summaries),
                flush=True,
            )
            validation_loss = validation_losses["loss"]
            if validation_loss < best_loss:
                best_loss = validation_loss
                self.save(checkpoint_path)
                history["best_epoch"] = epoch

            if (
                early_stopping_patience is not None
                and epoch - history["best_epoch"] >= early_stopping_patience
            ):
                print(
                    f"Early stopping after {epoch} epochs; "
                    f"restoring epoch {history['best_epoch']}.",
                    flush=True,
                )
                break

        self.load(checkpoint_path)
        return history

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "target_names": self.target_names,
                "image_size": self.image_size,
                "threshold": self.threshold,
            },
            path,
        )

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if "state_dict" in checkpoint:
            if tuple(checkpoint["target_names"]) != self.target_names:
                raise ValueError("Checkpoint target order does not match the method")
            self.image_size = tuple(checkpoint["image_size"])
            self.preprocess = partial(preprocess_rgb, image_size=self.image_size)
            self.threshold = checkpoint["threshold"]
            checkpoint = checkpoint["state_dict"]
        # Existing best_cnn.pt files contain only a state dictionary.
        self.model.load_state_dict(checkpoint)
        self.model.eval()
