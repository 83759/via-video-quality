"""Pipelines and inference latency benchmarking for dinov2_final branches."""

import statistics
import time
from typing import Optional

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Subset

from data import TARGET_NAMES, video_records
from methods.base import DatasetPredictions, Predictions
from methods.dinov2_final.model import QUALITY_ONLY_TARGETS
from methods.video_tcn.data import VideoFeatures, pad_videos
from methods.video_tcn.method import select_t0_positions
from methods.video_tcn.pipeline import VideoPipeline


ROI_TARGET_INDEX = TARGET_NAMES.index("roi")


def pad_sequential_videos(videos: list[dict]) -> dict:
    """Pad variable-length videos together with predicted ROI-visible masks."""
    batch = pad_videos(videos)
    roi_masks = [video["roi_visible_mask"] for video in videos]
    batch["roi_visible_mask"] = pad_sequence(roi_masks, batch_first=True)
    return batch


class SequentialVideoDataset(Dataset):
    """Attach precomputed ROI-visible frame masks to cached video features."""

    def __init__(self, video_features: VideoFeatures, roi_visible_masks: dict[str, torch.Tensor]):
        self.video_features = video_features
        self.samples = video_features.samples
        self.roi_visible_masks = roi_visible_masks

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        item = self.video_features[index]
        mask = self.roi_visible_masks[item["case_id"]]
        if len(mask) != len(item["features"]):
            raise ValueError(f"ROI mask length mismatch for {item['case_id']}")
        return {**item, "roi_visible_mask": mask}


def roi_masks_from_pipeline(roi_pipeline, dataset) -> dict[str, torch.Tensor]:
    """Run roi_pipeline once and map each case_id to a boolean roi==0 frame mask."""
    source, videos = video_records(dataset)
    predictions = roi_pipeline.predict(dataset)
    if "roi" not in predictions.target_names:
        raise ValueError("ROI pipeline must predict 'roi'")
    roi_col = predictions.target_names.index("roi")
    row_by_id = {identifier: row for row, identifier in enumerate(predictions.identifiers)}

    masks = {}
    for video in videos:
        visible = []
        for frame_idx in (source.samples[i].frame_index for i in video.indices):
            row = row_by_id[(video.case_id, frame_idx)]
            visible.append(int(predictions.labels[row, roi_col]) == 0)
        masks[video.case_id] = torch.tensor(visible, dtype=torch.bool)
    return masks


class SequentialQualityPipeline:
    """Predict non-ROI quality labels conditioned on an upstream ROI pipeline."""

    def __init__(
        self,
        method,
        roi_pipeline,
        *,
        feature_pipeline: VideoPipeline,
    ):
        self.method = method
        self.roi_pipeline = roi_pipeline
        self.feature_pipeline = feature_pipeline

    def transform(self, dataset) -> VideoFeatures:
        return self.feature_pipeline.transform(dataset)

    def dataset_with_masks(
        self,
        video_features: VideoFeatures,
        roi_masks: dict[str, torch.Tensor],
        cases: Optional[set[str]] = None,
    ) -> Dataset:
        selected = (
            video_features
            if cases is None
            else Subset(
                video_features,
                [
                    i
                    for i, video in enumerate(video_features.samples)
                    if video.case_id in cases
                ],
            )
        )
        if cases is not None:
            return SequentialSubset(video_features, selected.indices, roi_masks)
        return SequentialVideoDataset(video_features, roi_masks)

    def loader(self, dataset, *, batch_size: int, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=pad_sequential_videos,
        )

    def predict(
        self,
        dataset,
        *,
        roi_masks: Optional[dict[str, torch.Tensor]] = None,
    ) -> DatasetPredictions:
        masks = (
            roi_masks
            if roi_masks is not None
            else roi_masks_from_pipeline(self.roi_pipeline, dataset)
        )
        videos = self.transform(dataset)
        scores, labels, identifiers = [], [], []
        for video in videos:
            case_id = video["case_id"]
            frames = video["frame_index"].tolist()
            prediction = self.method.predict(video["features"], masks[case_id])
            scores.append(prediction.scores)
            labels.append(prediction.labels)
            identifiers.extend((case_id, frame) for frame in frames)

        return DatasetPredictions(
            scores=np.concatenate(scores),
            labels=np.concatenate(labels),
            target_names=QUALITY_ONLY_TARGETS,
            identifiers=identifiers,
        )


class SequentialSubset(Dataset):
    def __init__(
        self,
        video_features: VideoFeatures,
        indices: list[int],
        roi_masks: dict[str, torch.Tensor],
    ):
        self.video_features = video_features
        self.indices = list(indices)
        self.roi_masks = roi_masks

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, pos: int) -> dict:
        item = self.video_features[self.indices[pos]]
        return {**item, "roi_visible_mask": self.roi_masks[item["case_id"]]}


class T0EventPipeline(VideoPipeline):
    """VideoPipeline extended with video-level t0 visibility scores and decisions."""

    def predict(self, dataset) -> DatasetPredictions:
        videos = self.transform(dataset)
        scores, labels, identifiers = [], [], []
        t0, t0_scores = {}, []
        t0_present, t0_present_scores = {}, {}
        t0_mode = getattr(self.method, "t0_prediction", "argmax")

        for video in videos:
            prediction = self.method.predict(video["features"])
            frames = video["frame_index"].tolist()
            case_id = video["case_id"]
            scores.append(prediction.scores)
            labels.append(prediction.labels)
            identifiers.extend((case_id, frame) for frame in frames)
            t0_scores.append(prediction.t0_scores)
            predicted_pos = int(
                select_t0_positions(
                    torch.from_numpy(prediction.t0_scores).unsqueeze(0),
                    mode=t0_mode,
                ).item()
            )
            t0[case_id] = frames[predicted_pos]
            t0_present[case_id] = bool(prediction.t0_present)
            t0_present_scores[case_id] = float(prediction.t0_present_score)

        return DatasetPredictions(
            scores=np.concatenate(scores),
            labels=np.concatenate(labels),
            target_names=tuple(self.method.target_names),
            identifiers=identifiers,
            t0=t0,
            t0_scores=np.concatenate(t0_scores),
            t0_present=t0_present,
            t0_present_scores=t0_present_scores,
        )


def benchmark_single_video_inference(
    pipeline,
    dataset,
    *,
    max_videos: Optional[int] = None,
) -> dict:
    """Measure per-video inference time over canonical Subset(dataset) videos."""
    source, videos = video_records(dataset)
    if max_videos is not None:
        videos = videos[:max_videos]

    latencies_ms = []
    frame_counts = []
    use_cuda = torch.cuda.is_available()
    for video in videos:
        single = Subset(source, list(video.indices))
        if use_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        pipeline.predict(single)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)
        frame_counts.append(len(video.indices))

    return {
        "videos_timed": len(latencies_ms),
        "frames_total": int(sum(frame_counts)),
        "mean_frames_per_video": float(statistics.mean(frame_counts)),
        "mean_ms_per_video": float(statistics.mean(latencies_ms)),
        "median_ms_per_video": float(statistics.median(latencies_ms)),
        "max_ms_per_video": float(max(latencies_ms)),
        "mean_ms_per_frame": float(sum(latencies_ms) / max(sum(frame_counts), 1)),
    }
