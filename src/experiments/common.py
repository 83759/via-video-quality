"""Optional experiment helpers; split policies remain choices of each experiment."""

import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from torch import Tensor
from torch.utils.data import Subset

from data import TARGET_NAMES, CervixQualityDataset
from testing import evaluate, test


def evaluation_settings(final_test: bool) -> dict:
    return {
        "final_test": final_test,
        "validation_metrics": "development_fitted",
        "validation_note": (
            "Validation is used for checkpoint, threshold, or candidate selection; "
            "these metrics are not an independent estimate of generalization."
        ),
    }


def require_final_test(final_test: bool) -> None:
    if not final_test:
        raise ValueError("Held-out test evaluation requires explicit --final-test")


def evaluate_run(pipeline, dataset, validation, *, output_dir, final_test=False):
    """Report fitted development diagnostics, then optionally the held-out test."""
    result = evaluate(
        pipeline,
        validation,
        output_dir=output_dir / "validation",
        split_name="development/fitted validation",
    )
    if final_test:
        print("Explicit final-test evaluation requested", flush=True)
        result = test(pipeline, dataset, output_dir=output_dir / "test")
    return result


def load_dataset(dataset_config, transform=None, *, exams_file="annotations_exams.csv"):
    return CervixQualityDataset(
        root=dataset_config["root"],
        annotations_file=dataset_config.get(
            "annotations_file", "annotations_frames.csv"
        ),
        transform=transform,
        exams_file=exams_file,
    )


def load_video_dataset(dataset_config, *, exams_file):
    """Training with t0 supervision requires the exam-level annotation export."""
    dataset = load_dataset(dataset_config, exams_file=exams_file)
    if not dataset.exams_file.is_file():
        raise FileNotFoundError(f"Exam annotations not found: {dataset.exams_file}")
    return dataset


def positive_weights(targets: Tensor, *, power: float) -> Tensor:
    """Weight each label by the training negative-to-positive ratio, guarding empty classes."""
    positives = targets.sum(dim=0)
    negatives = len(targets) - positives
    return (negatives.clamp(min=1) / positives.clamp(min=1)).pow(power)


def development_frames(dataset, cases: set[str]) -> Subset:
    """Select the canonical frames of development videos, preserving frame order."""
    indices = [
        index
        for index in dataset.train.indices
        if dataset.samples[index].case_id in cases
    ]
    return Subset(dataset, indices)


def case_ids(dataset) -> list[str]:
    if isinstance(dataset, Subset):
        parent_cases = case_ids(dataset.dataset)
        return [parent_cases[index] for index in dataset.indices]
    return [sample.case_id for sample in dataset.samples]


def targets(dataset):
    if isinstance(dataset, Subset):
        return targets(dataset.dataset)[dataset.indices]
    return dataset.targets


def split_cases(dataset, *, train_ratio: float, seed: int):
    """Split the supplied development data, keeping whole videos together."""
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    sample_cases = case_ids(dataset)
    cases = sorted(set(sample_cases))
    np.random.default_rng(seed).shuffle(cases)
    cutoff = int(train_ratio * len(cases))
    if not 0 < cutoff < len(cases):
        raise ValueError("The split must contain at least one case on each side")
    return split_by_cases(dataset, set(cases[cutoff:]))


def development_folds(dataset, *, n_folds: int, seed: int) -> list[set[str]]:
    """Assign the development videos to folds, keeping whole videos together.

    ROI-absent frames cluster in a few videos, so videos with any are dealt
    out first, most ROI-absent frames first; then videos with a visible t0;
    then the rest, in a seeded order. Dealing continues round robin across
    these groups, so the folds also have equal sizes.
    """
    roi = TARGET_NAMES.index("roi")
    videos = list(dataset.train_videos)
    roi_frames = {
        video.case_id: int(dataset.targets[list(video.indices), roi].sum())
        for video in videos
    }
    rng = np.random.default_rng(seed)
    with_roi = sorted(
        (video for video in videos if roi_frames[video.case_id]),
        key=lambda video: (-roi_frames[video.case_id], video.case_id),
    )
    rest = sorted(
        (video for video in videos if not roi_frames[video.case_id]),
        key=lambda video: video.case_id,
    )
    visible = [video for video in rest if video.t0_index >= 0]
    hidden = [video for video in rest if video.t0_index < 0]
    order = (
        with_roi
        + [visible[i] for i in rng.permutation(len(visible))]
        + [hidden[i] for i in rng.permutation(len(hidden))]
    )
    folds = [set() for _ in range(n_folds)]
    for position, video in enumerate(order):
        folds[position % n_folds].add(video.case_id)
    return folds


def development_validation_cases(
    dataset, split: str, *, train_ratio: float, seed: int, n_folds: int
) -> set[str]:
    """Validation videos of the shared split ("holdout") or of a fold ("fold1"...)."""
    if split == "holdout":
        _, validation = split_cases(dataset.train, train_ratio=train_ratio, seed=seed)
        return set(case_ids(validation))
    if (
        split.startswith("fold")
        and split[4:].isdigit()
        and 1 <= int(split[4:]) <= n_folds
    ):
        return development_folds(dataset, n_folds=n_folds, seed=seed)[
            int(split[4:]) - 1
        ]
    raise ValueError(f"Unknown development split: {split}")


def split_by_cases(dataset, validation_cases: set[str]):
    """Split data into training and validation parts by the validation videos."""
    sample_cases = case_ids(dataset)
    train = [i for i, case in enumerate(sample_cases) if case not in validation_cases]
    validation = [i for i, case in enumerate(sample_cases) if case in validation_cases]
    if not train or not validation:
        raise ValueError("Both parts of a split need at least one video")
    return Subset(dataset, train), Subset(dataset, validation)


def create_run_dir(experiment: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = Path("results") / "experiments" / experiment / timestamp
    run_dir.mkdir(parents=True, exist_ok=False)
    _register_job_run(run_dir)
    print(f"Experiment results: {run_dir}", flush=True)
    return run_dir


def _register_job_run(run_dir: Path) -> None:
    """Record a run before training so failed jobs retain their output mapping."""
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id:
        return
    if not job_id.isascii() or not job_id.isdigit() or int(job_id) < 1:
        raise ValueError("SLURM_JOB_ID must be a positive integer")

    manifest_path = Path("results") / "jobs" / f"{job_id}.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        manifest = {"job_id": job_id, "run_dirs": []}
    manifest["run_dirs"].append(run_dir.relative_to("results").as_posix())

    # Readers should see a complete manifest even if the job stops during writing.
    temporary_path = manifest_path.with_suffix(".tmp")
    temporary_path.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary_path.replace(manifest_path)


def load_split(dataset, path: Path, split_name: str):
    """Load an experiment's saved case assignments for checkpoint analysis."""
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    assignments = {row["case_id"]: row["split"] for row in rows}
    if len(assignments) != len(rows):
        raise ValueError("Split file contains duplicate case assignments")
    sample_cases = case_ids(dataset)
    if set(assignments) != set(sample_cases):
        raise ValueError("Split cases do not match the supplied dataset")
    indices = [
        i for i, case in enumerate(sample_cases) if assignments[case] == split_name
    ]
    if not indices:
        raise ValueError(f"Split {split_name} is empty or missing")
    return Subset(dataset, indices)


def check_checkpoint_split(dataset, checkpoint_path: Path) -> Path:
    """Reject old or incompatible checkpoints before reporting held-out results."""
    path = checkpoint_path.parent / "splits.csv"
    if not path.is_file():
        raise ValueError(
            "Checkpoint has no splits.csv; retrain with the shared test split"
        )
    saved_test = load_split(dataset, path, "test")
    if set(case_ids(saved_test)) != set(case_ids(dataset.test)):
        raise ValueError(
            "Checkpoint used a different test split; retrain on the current training set"
        )
    return path


def save_settings(path: Path, settings: dict) -> None:
    """Record choices made in Python; this file is an output, not configuration."""
    path.write_text(json.dumps(settings, indent=2, default=str) + "\n")


def save_rows(path: Path, rows: list[dict]) -> None:
    """Write results in insertion order, including columns specific to later rows."""
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_splits(path: Path, **datasets) -> None:
    assignments = {}
    for split, dataset in datasets.items():
        for case in set(case_ids(dataset)):
            if case in assignments:
                raise ValueError(f"Case {case} occurs in multiple splits")
            assignments[case] = split
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["case_id", "split"])
        writer.writerows(sorted(assignments.items()))
