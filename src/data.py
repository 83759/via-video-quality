"""Frame-level, multi-label data loading for the SmartCervix quality dataset."""

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset


TARGET_NAMES = ("blurry", "roi", "reflections", "blood", "occlusion")
TEST_FRACTION = 0.15
TEST_SEED = 42
SPLIT_CANDIDATES = 1024


def select_test_cases(case_ids, frame_counts, positive_counts) -> set[str]:
    """Choose whole videos using annotation balance, never model predictions.

    Match frame prevalence and video presence for both classes of every label.
    Rare labels receive equal weight; prioritize keeping both classes in both
    partitions when they occur in at least two videos. Fixed candidates followed
    by improving video swaps make the result deterministic for these annotations.
    """
    order = np.argsort(case_ids)
    cases = np.asarray(case_ids)[order]
    frames = np.asarray(frame_counts)[order, None]
    positives = np.asarray(positive_counts)[order]
    if len(cases) < 2:
        raise ValueError("At least two videos are required for a train/test split")
    test_size = max(1, round(TEST_FRACTION * len(cases)))
    features = np.column_stack((frames, positives, positives > 0, positives < frames))
    totals = features.sum(axis=0)
    target = totals * TEST_FRACTION
    scale = np.maximum(target, 1)
    presence_start = 1 + positives.shape[1]
    presence_totals = totals[presence_start:]

    def imbalance(counts):
        error = np.square((counts - target) / scale).mean(axis=-1)
        presence = counts[..., presence_start:]
        missing = (presence == 0) | (presence == presence_totals)
        missing &= presence_totals >= 2
        return error + 1000 * missing.sum(axis=-1)

    rng = np.random.default_rng(TEST_SEED)
    candidates = np.array(
        [
            rng.choice(len(cases), test_size, replace=False)
            for _ in range(SPLIT_CANDIDATES)
        ]
    )
    scores = imbalance(features[candidates].sum(axis=1))
    selected = candidates[scores.argmin()].copy()

    while True:
        remaining = np.setdiff1d(np.arange(len(cases)), selected)
        counts = features[selected].sum(axis=0)
        swaps = counts - features[selected, None, :] + features[remaining]
        scores = imbalance(swaps)
        remove, add = np.unravel_index(scores.argmin(), scores.shape)
        if scores[remove, add] >= imbalance(counts) - 1e-12:
            break
        selected[remove] = remaining[add]

    return set(cases[selected])


@dataclass(frozen=True)
class FrameAnnotation:
    case_id: str
    frame_index: int
    image_path: Path
    targets: tuple[float, ...]


class CervixQualityDataset(Dataset):
    """Return an RGB image, five binary targets, and frame identifiers.

    Images are RGB PIL images at their original size. An optional transform
    adapts each image to the caller's model or preprocessing pipeline.
    The target order is TARGET_NAMES. In particular, roi=1 means ROI absent.
    Only frames listed in the annotation CSV are included.
    train and test contain disjoint videos: 85% for experiment development and
    15% for shared testing. Membership depends only on annotations and TEST_SEED.
    """

    target_names = TARGET_NAMES

    def __init__(
        self,
        root: Path,
        annotations_file: str = "annotations_frames.csv",
        transform: Optional[Callable[[Image.Image], object]] = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()

        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.root}")

        self.transform = transform
        self.annotations_file = Path(annotations_file).expanduser()

        if not self.annotations_file.is_absolute():
            self.annotations_file = self.root / self.annotations_file

        self.samples = self._read_annotations()
        self.targets = torch.tensor(
            [sample.targets for sample in self.samples],
            dtype=torch.float32,
        )
        cases, case_indices = np.unique(
            [sample.case_id for sample in self.samples], return_inverse=True
        )
        frame_counts = np.bincount(case_indices)
        positive_counts = np.zeros((len(cases), len(TARGET_NAMES)))
        np.add.at(positive_counts, case_indices, self.targets.numpy())
        test_cases = select_test_cases(cases, frame_counts, positive_counts)
        test_indices = [
            i for i, sample in enumerate(self.samples) if sample.case_id in test_cases
        ]
        train_indices = [
            i
            for i, sample in enumerate(self.samples)
            if sample.case_id not in test_cases
        ]
        self.train = Subset(self, train_indices)
        self.test = Subset(self, test_indices)

    def _read_annotations(self) -> list[FrameAnnotation]:
        samples = []
        seen = set()
        case_files = {}

        with self.annotations_file.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = reader.fieldnames or []
            missing = {"case", "frame", *TARGET_NAMES} - set(columns)

            if missing:
                raise ValueError(
                    f"Annotation CSV is missing columns: {sorted(missing)}"
                )

            if len(columns) != len(set(columns)):
                raise ValueError("Annotation CSV contains duplicate column names")

            for line_number, row in enumerate(reader, start=2):
                try:
                    case_id = row["case"].strip()
                    frame_index = int(row["frame"])
                    targets = tuple(float(row[name]) for name in TARGET_NAMES)
                except (AttributeError, TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid annotation at CSV line {line_number}"
                    ) from error

                if (
                    not case_id
                    or Path(case_id).name != case_id
                    or case_id in (".", "..")
                ):
                    raise ValueError(
                        f"Invalid case identifier at CSV line {line_number}"
                    )

                if frame_index < 1:
                    raise ValueError(
                        f"Frame indices must start at 1, CSV line {line_number}"
                    )

                if any(value not in (0.0, 1.0) for value in targets):
                    raise ValueError(f"Targets must be 0 or 1, CSV line {line_number}")

                key = (case_id, frame_index)

                if key in seen:
                    raise ValueError(
                        f"Duplicate annotation for {case_id}, frame {frame_index}"
                    )

                image_path = self.root / case_id / f"frame_{frame_index:03d}.jpg"

                if case_id not in case_files:
                    with os.scandir(self.root / case_id) as entries:
                        case_files[case_id] = {
                            entry.name for entry in entries if entry.is_file()
                        }

                if image_path.name not in case_files[case_id]:
                    raise FileNotFoundError(
                        f"Annotated frame does not exist: {image_path}"
                    )

                seen.add(key)
                samples.append(
                    FrameAnnotation(case_id, frame_index, image_path, targets)
                )

        if not samples:
            raise ValueError("Annotation CSV contains no frames")

        return sorted(samples, key=lambda sample: (sample.case_id, sample.frame_index))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]

        with Image.open(sample.image_path) as source:
            image = source.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return {
            "image": image,
            "target": self.targets[index].clone(),
            "case_id": sample.case_id,
            "frame_index": sample.frame_index,
            "image_path": str(sample.image_path),
        }
