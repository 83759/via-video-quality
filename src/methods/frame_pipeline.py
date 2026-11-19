"""Method-owned frame preprocessing, loading, and dataset inference."""

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data import dataset_records
from methods.base import DatasetPredictions, Method


class FrameInputs(Dataset):
    def __init__(self, dataset, transform):
        _, self.samples = dataset_records(dataset)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        frame = self.samples[index]
        with Image.open(frame.image_path) as image:
            pixels = self.transform(image.convert("RGB"))
        return {
            "image": pixels,
            "target": torch.tensor(frame.targets, dtype=torch.float32),
            "case_id": frame.case_id,
            "frame_index": frame.frame_index,
            "image_path": str(frame.image_path),
        }


class FramePipeline:
    def __init__(
        self,
        method: Method,
        *,
        batch_size: int,
        num_workers: int,
        progress_interval=100,
    ):
        self.method = method
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.progress_interval = progress_interval
        if progress_interval < 1:
            raise ValueError("progress_interval must be positive")

    def loader(self, dataset, *, shuffle=False, persistent_workers=False):
        device = getattr(self.method, "device", None)
        return DataLoader(
            FrameInputs(dataset, self.method.preprocess),
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
            persistent_workers=persistent_workers and self.num_workers > 0,
            pin_memory=device is not None and device.type == "cuda",
        )

    def predict(self, dataset) -> DatasetPredictions:
        loader = self.loader(dataset)
        scores = []
        labels = []
        identifiers = []
        processed = 0
        print(f"Prediction: processed 0/{len(dataset)} frames (0.0%)", flush=True)

        for batch in loader:
            prediction = self.method.predict(batch["image"])
            expected_shape = (len(batch["image"]), len(self.method.target_names))
            if (
                prediction.scores.shape != expected_shape
                or prediction.labels.shape != expected_shape
            ):
                raise ValueError(
                    "Method prediction shape does not match its target labels"
                )
            scores.append(prediction.scores)
            labels.append(prediction.labels)
            identifiers.extend(zip(batch["case_id"], batch["frame_index"].tolist()))

            previous = processed
            processed += len(batch["image"])
            if (
                processed == len(dataset)
                or processed // self.progress_interval
                > previous // self.progress_interval
            ):
                print(
                    f"Prediction: processed {processed}/{len(dataset)} frames ({processed / len(dataset):.1%})",
                    flush=True,
                )

        return DatasetPredictions(
            scores=np.concatenate(scores),
            labels=np.concatenate(labels),
            target_names=tuple(self.method.target_names),
            identifiers=identifiers,
        )
