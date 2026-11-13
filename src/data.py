"""Frame-level, multi-label data loading for the SmartCervix quality dataset."""

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch.utils.data import Dataset


TARGET_NAMES = ("blurry", "roi", "reflections", "blood", "occlusion")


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
