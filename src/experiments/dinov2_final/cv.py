"""Score every candidate setting of each dinov2_final branch on one development split.

Run once for the shared validation split ("holdout") and once per fold
("fold1" to "fold5"). Each candidate is trained on the split's training videos
and saves its predictions on the split's validation videos; the comparison then
keeps, for each branch, the setting with the best mean over the five folds.
Only development videos are read.
"""

from dataclasses import asdict
from pathlib import Path

import torch

from experiments.common import (
    case_ids,
    create_run_dir,
    development_frames,
    development_validation_cases,
    load_dataset,
    save_settings,
    save_splits,
    split_by_cases,
)
from experiments.dinov2_final import settings, sources, training
from experiments.video_tcn.training import configure_workers
from testing import evaluate

N_FOLDS = 5
BRANCHES = ("quality_tcn", "t0_loc", "t0_event", "roi_branch")


def run(
    dataset_config: dict,
    *,
    split: str,
    candidate: str | None = None,
    final_test: bool = False,
):
    """Score candidates on one split; ``candidate`` ("BRANCH:INDEX") reruns only one."""
    if final_test:
        raise ValueError("Cross-validation uses development videos only")
    wanted = _parse_candidate(candidate)
    torch.manual_seed(settings.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=settings.MAX_DATA_WORKERS)
    output_dir = create_run_dir("dinov2_final_cv")

    dataset = load_dataset(dataset_config, exams_file=settings.EXAMS_FILE)
    validation_cases = development_validation_cases(
        dataset,
        split,
        train_ratio=settings.TRAIN_RATIO,
        seed=settings.SEED,
        n_folds=N_FOLDS,
    )
    encoder = sources.DINOv2Encoder()
    features = sources.development_features(
        dataset, encoder=encoder, device=device, num_workers=num_workers
    )
    train_set, validation_set = split_by_cases(features.train, validation_cases)
    validation_frames = development_frames(dataset, validation_cases)
    save_splits(output_dir / "splits.csv", train=train_set, validation=validation_set)
    save_settings(
        output_dir / "settings.json",
        {
            "split": split,
            "candidate": candidate,
            "n_folds": N_FOLDS,
            "seed": settings.SEED,
            "train_videos": len(train_set),
            "validation_videos": len(validation_set),
        },
    )
    print(
        f"{split}: {len(train_set)} training / {len(validation_set)} validation videos",
        flush=True,
    )

    def score(name, index, setting, method, directory):
        save_settings(directory / "candidate.json", asdict(setting))
        evaluate(
            sources.branch_pipeline(
                name, method, encoder=encoder, num_workers=num_workers
            ),
            validation_frames,
            output_dir=directory,
            split_name=f"{split} validation ({name}, candidate {index})",
            make_plots=False,
        )

    temporal_branches = (
        ("quality_tcn", settings.QUALITY_CANDIDATES, training.train_quality),
        ("t0_loc", settings.T0_LOC_CANDIDATES, training.train_t0_loc),
        ("t0_event", settings.T0_CANDIDATES, training.train_t0_event),
    )
    for name, candidates, fit in temporal_branches:
        for index, setting in _selected(name, candidates, wanted):
            directory = _candidate_dir(output_dir, name, index)
            method = fit(
                train_set,
                validation_set,
                device=device,
                output_dir=directory,
                candidate=setting,
            )
            score(name, index, setting, method, directory)

    for index, setting in _selected("roi_branch", settings.ROI_CANDIDATES, wanted):
        directory = _candidate_dir(output_dir, "roi_branch", index)
        method = training.train_roi(
            features,
            train_cases=set(case_ids(train_set)),
            validation_cases=validation_cases,
            encoder=encoder,
            device=device,
            num_workers=num_workers,
            output_dir=directory,
            candidate=setting,
        )
        score("roi_branch", index, setting, method, directory)


def _parse_candidate(candidate: str | None) -> tuple[str, int] | None:
    if candidate is None:
        return None
    branch, _, index = candidate.partition(":")
    if branch not in BRANCHES or not index.isdigit():
        raise ValueError(
            f"--candidate must be BRANCH:INDEX with BRANCH in {', '.join(BRANCHES)}"
        )
    return branch, int(index)


def _selected(branch: str, candidates, wanted):
    """The (index, setting) pairs of a branch to score: all, or only the wanted one."""
    pairs = list(enumerate(candidates, start=1))
    if wanted is None:
        return pairs
    if wanted[0] != branch:
        return []
    if not 1 <= wanted[1] <= len(pairs):
        raise ValueError(f"{branch} has {len(pairs)} candidates")
    return [pairs[wanted[1] - 1]]


def _candidate_dir(output_dir: Path, name: str, index: int) -> Path:
    directory = output_dir / name / f"candidate_{index}"
    directory.mkdir(parents=True, exist_ok=True)
    return directory
