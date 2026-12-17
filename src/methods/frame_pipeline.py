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


class ResizedFrames(torch.nn.Module):
    """Frames resized like preprocess_rgb but kept as uint8, for caching.

    Decoding full-resolution frames dominates CNN training, so cached runs
    decode each frame once. The identity forward lets the shared feature
    cache store these images.
    """

    def __init__(self, image_size: tuple[int, int]):
        super().__init__()
        self.image_size = tuple(image_size)
        self.cache_key = f"frames:uint8:resize{self.image_size[0]}x{self.image_size[1]}"

    def preprocess(self, image: Image.Image) -> torch.Tensor:
        image = image.convert("RGB").resize(self.image_size, Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(
            2, 0, 1
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images


class CachedFrameInputs(Dataset):
    """Frames of a dataset from cached uint8 images, scaled to 0-1 like preprocess_rgb."""

    def __init__(self, dataset, images: dict):
        _, self.samples = dataset_records(dataset)
        self.images = images
        # Cached images follow each video's frame order.
        self.positions = {}
        source, _ = dataset_records(dataset)
        for video in source.videos:
            for position, index in enumerate(video.indices):
                frame = source.samples[index]
                self.positions[(frame.case_id, frame.frame_index)] = position

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        frame = self.samples[index]
        position = self.positions[(frame.case_id, frame.frame_index)]
        return {
            "image": self.images[frame.case_id][position].float() / 255.0,
            "target": torch.tensor(frame.targets, dtype=torch.float32),
            "case_id": frame.case_id,
            "frame_index": frame.frame_index,
        }


class CachedFramePipeline(FramePipeline):
    """FramePipeline reading cached images instead of decoding frames."""

    def __init__(
        self, method: Method, images: dict, *, batch_size: int, num_workers: int = 0
    ):
        super().__init__(method, batch_size=batch_size, num_workers=num_workers)
        self.images = images

    def loader(self, dataset, *, shuffle=False, persistent_workers=False):
        device = getattr(self.method, "device", None)
        return DataLoader(
            CachedFrameInputs(dataset, self.images),
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=shuffle,
            pin_memory=device is not None and device.type == "cuda",
        )
