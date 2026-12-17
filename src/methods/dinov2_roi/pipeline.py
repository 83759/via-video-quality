"""The ROI-only frame branch, alone or replacing the ROI column of a fitted temporal model."""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from data import TARGET_NAMES
from methods.base import DatasetPredictions
from methods.dinov2_roi.model import LetterboxFrames
from methods.frame_pipeline import FrameInputs
from methods.video_tcn.features import extract_video_features
from methods.video_tcn.method import VideoTCNMethod
from methods.video_tcn.pipeline import VideoPipeline

ROI_INDEX = TARGET_NAMES.index("roi")


class ROIFrames(Dataset):
    """Individual cached frames of the given videos with extra values and ROI targets."""

    def __init__(self, images: dict, extra: dict, videos, targets):
        self.images = images
        self.extra = extra
        self.targets = targets
        self.frames = [
            (video.case_id, position, frame_index)
            for video in videos
            for position, frame_index in enumerate(video.indices)
        ]

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int):
        case_id, position, frame_index = self.frames[index]
        return (
            self.images[case_id][position],
            self.extra[case_id][position],
            self.targets[frame_index, ROI_INDEX : ROI_INDEX + 1],
        )


class DINOv2ROIPipeline:
    def __init__(
        self,
        temporal_method: VideoTCNMethod | None,
        roi_method,
        *,
        encoder,
        feature_cache_dir: Path,
        image_cache_dir: Path,
        batch_size: int,
        num_workers: int,
        extra_inputs: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        """extra_inputs maps a video's temporal features to the ROI branch's extra values.

        Without a temporal_method, predictions contain the ROI column only and
        the encoder's features serve only as the ROI branch's extra values.
        """
        self.temporal_method = temporal_method
        self.roi_method = roi_method
        self.extra_inputs = extra_inputs
        self.image_cache_dir = image_cache_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        # Caches the encoder's features; with a temporal model it also predicts
        # every label and t0 from them. Feature extraction only reads the
        # method's device, so the ROI model stands in when there is none.
        self.features = VideoPipeline(
            temporal_method if temporal_method is not None else roi_method,
            encoder=encoder,
            cache_dir=feature_cache_dir,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        self._images = {}

    def frame_loader(self, video_features, cases, *, batch_size: int, shuffle=False):
        """Yield shuffled frames from many videos for training the ROI branch."""
        videos = self._videos(video_features, cases)
        extra = {video.case_id: self._extra(video_features, video) for video in videos}
        frames = ROIFrames(self._images, extra, videos, video_features.dataset.targets)
        return DataLoader(frames, batch_size=batch_size, shuffle=shuffle)

    def video_loader(self, video_features, cases=None):
        """Yield all cached frames of one video at a time."""
        source = video_features.dataset
        return [
            {
                "case_id": video.case_id,
                "images": self._images[video.case_id],
                "extra": self._extra(video_features, video),
                "target": source.targets[list(video.indices)],
                "frame_index": [source.samples[i].frame_index for i in video.indices],
            }
            for video in self._videos(video_features, cases)
        ]

    def predict(self, dataset) -> DatasetPredictions:
        """Predict ROI per frame, replacing the temporal model's ROI column when there is one."""
        if self.temporal_method is None:
            return self._predict_roi(dataset)
        predictions = self.features.predict(dataset)
        rows = {
            identifier: row for row, identifier in enumerate(predictions.identifiers)
        }

        video_features = self.features.transform(dataset)
        for video in tqdm(
            self.video_loader(video_features),
            desc="ROI prediction",
            file=sys.stdout,
            mininterval=0.5,
        ):
            roi = self.roi_method.predict(video["images"], video["extra"])
            indices = [
                rows[(video["case_id"], frame)] for frame in video["frame_index"]
            ]
            predictions.scores[indices, ROI_INDEX] = roi.scores[:, 0]
            predictions.labels[indices, ROI_INDEX] = roi.labels[:, 0]
        return predictions

    def _predict_roi(self, dataset) -> DatasetPredictions:
        scores, labels, identifiers = [], [], []
        for video in tqdm(
            self.video_loader(self.features.transform(dataset)),
            desc="ROI prediction",
            file=sys.stdout,
            mininterval=0.5,
        ):
            roi = self.roi_method.predict(video["images"], video["extra"])
            scores.append(roi.scores)
            labels.append(roi.labels)
            identifiers.extend(
                (video["case_id"], frame) for frame in video["frame_index"]
            )
        return DatasetPredictions(
            scores=np.concatenate(scores),
            labels=np.concatenate(labels),
            target_names=("roi",),
            identifiers=identifiers,
        )

    def _extra(self, video_features, video) -> torch.Tensor:
        if self.extra_inputs is None:
            return torch.zeros(len(video.indices), 0)
        return self.extra_inputs(video_features.features[video.case_id])

    def _videos(self, video_features, cases):
        videos = [
            video
            for video in video_features.samples
            if cases is None or video.case_id in cases
        ]
        self._cache_images(video_features.dataset, videos)
        return videos

    def _cache_images(self, source, videos) -> None:
        # Decoding full-resolution frames dominates training time, so each
        # frame is letterboxed once and kept in memory and on disk.
        missing = [video for video in videos if video.case_id not in self._images]
        if not missing:
            return
        frames = LetterboxFrames()
        indices = [index for video in missing for index in video.indices]
        self._images.update(
            extract_video_features(
                frames,
                FrameInputs(Subset(source, indices), frames.preprocess),
                cache_dir=self.image_cache_dir,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                device=self.roi_method.device,
            )
        )
