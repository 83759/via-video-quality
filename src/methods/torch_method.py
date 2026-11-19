"""Reusable training and prediction for image classifiers implemented in PyTorch."""

import sys
from functools import partial
from pathlib import Path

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
        logits = self.model(images.to(self.device))
        scores = torch.sigmoid(logits).cpu().numpy()
        return Predictions(scores, (scores >= self.threshold).astype(np.int64))

    def _epoch(self, loader, criterion, optimizer=None) -> float:
        training = optimizer is not None
        self.model.train(training)
        total_loss = 0.0
        total_samples = 0

        with torch.set_grad_enabled(training), tqdm(
            loader,
            desc="Training" if training else "Validation",
            unit="batch",
            file=sys.stdout,
            mininterval=0.5,
            miniters=1,
            ncols=100,
            disable=False,
        ) as progress:
            for batch in progress:
                if training:
                    optimizer.zero_grad()

                loss, batch_size = self._batch_loss(batch, criterion)
                if training:
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item() * batch_size
                total_samples += batch_size
                progress.set_postfix(
                    loss=f"{total_loss / total_samples:.4f}",
                    refresh=False,
                )

        if total_samples == 0:
            raise ValueError("Training and validation loaders must not be empty")
        return total_loss / total_samples

    def _batch_loss(self, batch, criterion):
        images = batch["image"].to(self.device)
        targets = batch["target"][:, self.target_indices].to(self.device)
        logits = self.model(images)
        return criterion(logits, targets), len(images)

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        *,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        num_epochs: int,
        checkpoint_path: Path,
    ) -> dict:
        """Train using supplied choices, then restore the best validation epoch."""
        if num_epochs < 1:
            raise ValueError("num_epochs must be positive")
        if not len(train_loader) or not len(validation_loader):
            raise ValueError("Training and validation loaders must not be empty")
        criterion = criterion.to(self.device)
        history = {"train_loss": [], "validation_loss": []}
        best_loss = float("inf")

        for epoch in range(1, num_epochs + 1):
            print(f"Epoch {epoch:02d}/{num_epochs:02d}", flush=True)
            train_loss = self._epoch(train_loader, criterion, optimizer)
            validation_loss = self._epoch(validation_loader, criterion)
            if not np.isfinite(train_loss) or not np.isfinite(validation_loss):
                raise ValueError("Training or validation loss is not finite")
            history["train_loss"].append(train_loss)
            history["validation_loss"].append(validation_loss)
            print(
                f"Epoch {epoch:02d}/{num_epochs:02d} | "
                f"Train loss: {train_loss:.4f} | "
                f"Validation loss: {validation_loss:.4f}",
                flush=True,
            )
            if validation_loss < best_loss:
                best_loss = validation_loss
                self.save(checkpoint_path)
                history["best_epoch"] = epoch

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
