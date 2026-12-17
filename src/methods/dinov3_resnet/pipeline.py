"""Complete-video inputs and inference for the temporal and frame branches."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data import TARGET_NAMES
from methods.base import DatasetPredictions
from methods.dinov3_resnet.model import FrameImages
from methods.frame_pipeline import FrameInputs
from methods.video_tcn.features import extract_video_features
from methods.video_tcn.pipeline import VideoPipeline


class DINOv3ResNetPipeline:
    def __init__(
        self,
        temporal_method,
        frame_method,
        *,
        encoder,
        feature_cache_dir: Path,
        image_cache_dir: Path,
        batch_size: int,
        num_workers: int,
    ):
        self.temporal_method = temporal_method
        self.frame_method = frame_method
        self.image_cache_dir = image_cache_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        # Extracts and caches DINOv3 features, and pads them into batches.
        self.features = VideoPipeline(
            temporal_method,
            encoder=encoder,
            cache_dir=feature_cache_dir,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        self._images = {}

    def image_loader(
        self, video_features, cases=None, *, batch_size=None, shuffle=False
    ):
        """Yield cached frames of complete videos.

        Without batch_size, each item is one video. With batch_size, the frames
        of that many videos are concatenated for training.
        """
        source = video_features.dataset
        videos = [
            video
            for video in video_features.samples
            if cases is None or video.case_id in cases
        ]
        self._cache_images(source, videos)
        items = [
            {
                "case_id": video.case_id,
                "images": self._images[video.case_id],
                "target": source.targets[list(video.indices)],
                "frame_index": [source.samples[i].frame_index for i in video.indices],
                "t0": video.t0_index,
            }
            for video in videos
        ]
        return DataLoader(
            items,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=None if batch_size is None else concatenate_videos,
        )

    def _cache_images(self, source, videos) -> None:
        # Decoding the full-resolution frames dominates training time, so each
        # frame is resized once and kept in memory and on disk.
        missing = [video for video in videos if video.case_id not in self._images]
        if not missing:
            return
        frame_images = FrameImages()
        indices = [index for video in missing for index in video.indices]
        self._images.update(
            extract_video_features(
                frame_images,
                FrameInputs(Subset(source, indices), frame_images.preprocess),
                cache_dir=self.image_cache_dir,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                device=self.frame_method.device,
            )
        )

    def predict(self, dataset) -> DatasetPredictions:
        video_features = self.features.transform(dataset)
        features = {video["case_id"]: video["features"] for video in video_features}
        temporal_columns = _columns(self.temporal_method.target_names)
        frame_columns = _columns(self.frame_method.target_names)

        scores = []
        labels = []
        identifiers = []
        t0 = {}
        t0_scores = []
        for video in tqdm(
            self.image_loader(video_features),
            desc="Video prediction",
            file=sys.stdout,
            mininterval=0.5,
        ):
            frames = video["frame_index"]
            temporal = self.temporal_method.predict(features[video["case_id"]])
            frame = self.frame_method.predict(video["images"])

            shape = (len(frames), len(TARGET_NAMES))
            video_scores = np.empty(shape)
            video_labels = np.empty(shape, dtype=np.int64)
            video_scores[:, temporal_columns] = temporal.scores
            video_labels[:, temporal_columns] = temporal.labels
            video_scores[:, frame_columns] = frame.scores
            video_labels[:, frame_columns] = frame.labels

            scores.append(video_scores)
            labels.append(video_labels)
            identifiers.extend((video["case_id"], number) for number in frames)
            t0_scores.append(frame.t0_scores)
            t0[video["case_id"]] = frames[int(frame.t0_scores.argmax())]

        return DatasetPredictions(
            scores=np.concatenate(scores),
            labels=np.concatenate(labels),
            target_names=TARGET_NAMES,
            identifiers=identifiers,
            t0=t0,
            t0_scores=np.concatenate(t0_scores),
        )


def concatenate_videos(videos: list[dict]) -> dict:
    """Join frames of whole videos; lengths separate them for per-video t0."""
    return {
        "images": torch.cat([video["images"] for video in videos]),
        "target": torch.cat([video["target"] for video in videos]),
        "t0": torch.tensor([video["t0"] for video in videos]),
        "lengths": [len(video["images"]) for video in videos],
    }


def _columns(target_names) -> list[int]:
    return [TARGET_NAMES.index(name) for name in target_names]
