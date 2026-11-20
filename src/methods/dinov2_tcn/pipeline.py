"""End-to-end pipeline for DINOv2 + temporal CNN over complete videos.

Unlike the frozen-encoder video_tcn pipeline, the DINOv2 encoder is
finetunable, so features cannot be cached across epochs.  During training the
encoder and the temporal model run together in a single forward pass.  At
inference time (after training) the encoder is called once per video and the
temporal model predicts from those features, mirroring the video_tcn predict
path for a consistent interface.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data import CervixQualityDataset, video_records
from methods.base import DatasetPredictions
from methods.dinov2_tcn.model import DINOv2Encoder


class VideoFrameDataset(Dataset):
    """Loads raw frames for a list of videos, with per-frame targets and t0."""

    def __init__(self, dataset: CervixQualityDataset, videos, transform):
        self.dataset = dataset
        self.samples = list(videos)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        video = self.samples[index]
        images = []
        for frame_index in video.indices:
            frame = self.dataset.samples[frame_index]
            with Image.open(frame.image_path) as image:
                images.append(self.transform(image.convert("RGB")))

        frame_numbers = [
            self.dataset.samples[frame_index].frame_index
            for frame_index in video.indices
        ]
        return {
            "case_id": video.case_id,
            "images": torch.stack(images),
            "target": self.dataset.targets[list(video.indices)],
            "frame_index": torch.tensor(frame_numbers),
            "t0": video.t0_index,
        }


def _collate_videos(videos: list[dict]) -> dict:
    """Pad a batch of variable-length videos."""
    images = [v["images"] for v in videos]
    targets = [v["target"] for v in videos]
    t0_positions = [v["t0"] for v in videos]
    lengths = torch.tensor([len(seq) for seq in images])
    positions = torch.arange(lengths.max()).unsqueeze(0)

    return {
        "images": pad_sequence(images, batch_first=True),
        "target": pad_sequence(targets, batch_first=True),
        "mask": positions < lengths.unsqueeze(1),
        "t0": torch.tensor(t0_positions),
    }


class DINOv2VideoPipeline:
    """Wraps DINOv2Encoder + DINOv2TCNMethod for end-to-end video training."""

    def __init__(
        self,
        method,
        encoder: DINOv2Encoder,
        *,
        batch_size: int,
        num_workers: int,
    ):
        self.method = method
        self.encoder = encoder
        self.batch_size = batch_size
        self.num_workers = num_workers

    def loader(self, video_features, *, shuffle=False) -> DataLoader:
        """Return a DataLoader over raw-image video batches."""
        device = self.method.device
        return DataLoader(
            video_features,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=device.type == "cuda",
            collate_fn=_collate_videos,
        )

    def make_dataset(self, dataset: CervixQualityDataset, videos) -> VideoFrameDataset:
        return VideoFrameDataset(dataset, videos, self.encoder.preprocess)

    def predict(self, dataset: CervixQualityDataset) -> DatasetPredictions:
        """Run full inference: encode each video then apply the temporal model."""
        source, videos = video_records(dataset)
        self.encoder.eval()
        self.method.model.eval()
        device = self.method.device

        scores_list = []
        labels_list = []
        identifiers = []
        t0_dict = {}
        t0_scores_list = []

        with torch.inference_mode():
            for video in tqdm(
                videos, desc="DINOv2 prediction", file=sys.stdout, mininterval=0.5
            ):
                frame_images = []
                for frame_index in video.indices:
                    frame = source.samples[frame_index]
                    with Image.open(frame.image_path) as image:
                        frame_images.append(
                            self.encoder.preprocess(image.convert("RGB"))
                        )

                images = torch.stack(frame_images)
                # Chunk frames to prevent VRAM spikes during full-video inference.
                chunk_size = 32
                chunks = [
                    self.encoder(images[i : i + chunk_size].to(device))
                    for i in range(0, len(images), chunk_size)
                ]
                features = torch.cat(chunks, dim=0).unsqueeze(0)
                mask = torch.ones(
                    features.shape[:2], dtype=torch.bool, device=device
                )
                logits = self.method.model(features, mask)
                scores = logits.quality[0].sigmoid().cpu().numpy()
                t0_probs = logits.t0[0].softmax(dim=0).cpu().numpy()

                frame_numbers = [
                    source.samples[fi].frame_index for fi in video.indices
                ]
                scores_list.append(scores)
                labels_list.append(
                    (scores >= self.method.threshold).astype(np.int64)
                )
                identifiers.extend((video.case_id, f) for f in frame_numbers)
                t0_dict[video.case_id] = frame_numbers[int(t0_probs.argmax())]
                t0_scores_list.append(t0_probs)

        return DatasetPredictions(
            scores=np.concatenate(scores_list),
            labels=np.concatenate(labels_list),
            target_names=tuple(self.method.target_names),
            identifiers=identifiers,
            t0=t0_dict,
            t0_scores=np.concatenate(t0_scores_list),
        )
