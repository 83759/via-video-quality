"""Adapt canonical video records to cached features and padded tensor batches."""

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Subset

from data import CervixQualityDataset


class VideoFeatures(Dataset):
    """A feature view of the shared dataset, with its existing video partitions."""

    def __init__(self, dataset: CervixQualityDataset, features: dict, *, videos=None):
        self.dataset = dataset
        self.features = features
        self.samples = dataset.videos if videos is None else videos
        self.target_names = dataset.target_names
        for sample in self.samples:
            features = self.features[sample.case_id]
            if features.ndim != 2 or len(features) != len(sample.indices):
                raise ValueError(f"Feature shape mismatch for {sample.case_id}")

        test_cases = {video.case_id for video in dataset.test_videos}
        self.train = Subset(
            self,
            [
                i
                for i, video in enumerate(self.samples)
                if video.case_id not in test_cases
            ],
        )
        self.test = Subset(
            self,
            [i for i, video in enumerate(self.samples) if video.case_id in test_cases],
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        frame_numbers = [
            self.dataset.samples[frame_index].frame_index
            for frame_index in sample.indices
        ]
        return {
            "case_id": sample.case_id,
            "features": self.features[sample.case_id],
            "target": self.dataset.targets[list(sample.indices)],
            "frame_index": torch.tensor(frame_numbers),
            "t0": sample.t0_index,
        }


def pad_videos(videos: list[dict]) -> dict:
    features = [video["features"] for video in videos]
    targets = [video["target"] for video in videos]
    t0_positions = [video["t0"] for video in videos]
    lengths = torch.tensor([len(sequence) for sequence in features])
    positions = torch.arange(lengths.max()).unsqueeze(0)

    return {
        "features": pad_sequence(features, batch_first=True),
        "target": pad_sequence(targets, batch_first=True),
        "mask": positions < lengths.unsqueeze(1),
        "t0": torch.tensor(t0_positions),
    }
