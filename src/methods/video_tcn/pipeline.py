"""Method-owned feature preparation and complete-video dataset inference."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data import video_records
from methods.base import DatasetPredictions
from methods.frame_pipeline import FrameInputs
from methods.video_tcn.data import VideoFeatures, pad_videos
from methods.video_tcn.features import extract_video_features
from methods.video_tcn.method import select_t0_positions


def video_features(
    dataset,
    *,
    encoder,
    device,
    cache_dir,
    batch_size,
    num_workers,
    previous: VideoFeatures | None = None,
) -> VideoFeatures:
    """Encode only missing videos from the supplied partition, in canonical order."""
    source, videos = video_records(dataset)
    features = (
        previous.features if previous is not None and previous.dataset is source else {}
    )
    missing = [video for video in videos if video.case_id not in features]
    if missing:
        indices = [index for video in missing for index in video.indices]
        inputs = FrameInputs(Subset(source, indices), encoder.preprocess)
        extracted = extract_video_features(
            encoder,
            inputs,
            cache_dir=cache_dir,
            batch_size=batch_size,
            num_workers=num_workers,
            device=device,
        )
        features.update(extracted)
    return VideoFeatures(source, features, videos=videos)


class VideoPipeline:
    def __init__(
        self, method, *, encoder, cache_dir: Path, batch_size: int, num_workers: int
    ):
        self.method = method
        self.encoder = encoder
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self._cached: VideoFeatures | None = None

    def transform(self, dataset) -> VideoFeatures:
        self._cached = video_features(
            dataset,
            encoder=self.encoder,
            device=self.method.device,
            cache_dir=self.cache_dir,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            previous=self._cached,
        )
        return self._cached

    def predict(self, dataset) -> DatasetPredictions:
        videos = self.transform(dataset)
        scores = []
        labels = []
        identifiers = []
        t0 = {}
        t0_scores = []
        for video in tqdm(
            videos, desc="Video prediction", file=sys.stdout, mininterval=0.5
        ):
            prediction = self.method.predict(video["features"])
            frames = video["frame_index"].tolist()
            expected_shape = (len(frames), len(self.method.target_names))
            if (
                prediction.scores.shape != expected_shape
                or prediction.labels.shape != expected_shape
                or prediction.t0_scores.shape != (len(frames),)
            ):
                raise ValueError("Video prediction shape does not match its inputs")
            scores.append(prediction.scores)
            labels.append(prediction.labels)
            identifiers.extend((video["case_id"], frame) for frame in frames)
            t0_scores.append(prediction.t0_scores)
            t0_mode = getattr(self.method, "t0_prediction", "argmax")
            predicted_pos = int(
                select_t0_positions(
                    torch.from_numpy(prediction.t0_scores).unsqueeze(0),
                    mode=t0_mode,
                ).item()
            )
            t0[video["case_id"]] = frames[predicted_pos]

        return DatasetPredictions(
            scores=np.concatenate(scores),
            labels=np.concatenate(labels),
            target_names=tuple(self.method.target_names),
            identifiers=identifiers,
            t0=t0,
            t0_scores=np.concatenate(t0_scores),
        )

    def loader(self, videos, *, batch_size: int, shuffle=False):
        return DataLoader(
            videos,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=pad_videos,
        )
