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
from torch.utils.data import Subset

from experiments.common import (
    case_ids,
    create_run_dir,
    development_validation_cases,
    load_dataset,
    save_settings,
    save_splits,
    split_by_cases,
)
from experiments.dinov2_final.experiment import (
    CACHE_BATCH_SIZE,
    DILATIONS,
    EXAMS_FILE,
    FEATURE_CACHE,
    IMAGE_CACHE,
    INITIAL_THRESHOLD,
    MAX_DATA_WORKERS,
    QUALITY_CANDIDATES,
    ROI_CANDIDATES,
    SEED,
    T0_CANDIDATES,
    T0_LOC_CANDIDATES,
    TRAIN_RATIO,
    _train_quality,
    _train_roi,
    _train_t0_event,
    _train_t0_loc,
)
from experiments.video_tcn.training import configure_workers
from methods.dinov2_final import T0EventPipeline
from methods.dinov2_roi import DINOv2ROIPipeline
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from methods.video_tcn.pipeline import VideoPipeline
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
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    output_dir = create_run_dir("dinov2_final_cv")

    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    validation_cases = development_validation_cases(
        dataset, split, train_ratio=TRAIN_RATIO, seed=SEED, n_folds=N_FOLDS
    )
    encoder = DINOv2Encoder()
    features = VideoPipeline(
        DINOv2TCNMethod(width=64, dilations=DILATIONS, dropout=0.3, threshold=INITIAL_THRESHOLD, device=device),
        encoder=encoder,
        cache_dir=FEATURE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    ).transform(dataset.train)
    train_set, validation_set = split_by_cases(features.train, validation_cases)
    train_cases = set(case_ids(train_set))
    validation_frames = Subset(
        dataset,
        [i for i in dataset.train.indices if dataset.samples[i].case_id in validation_cases],
    )
    save_splits(output_dir / "splits.csv", train=train_set, validation=validation_set)
    save_settings(
        output_dir / "settings.json",
        {
            "split": split,
            "candidate": candidate,
            "n_folds": N_FOLDS,
            "seed": SEED,
            "train_videos": len(train_set),
            "validation_videos": len(validation_set),
        },
    )
    print(f"{split}: {len(train_set)} training / {len(validation_set)} validation videos", flush=True)

    def pipeline(method):
        return VideoPipeline(
            method,
            encoder=encoder,
            cache_dir=FEATURE_CACHE,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
        )

    def score(name: str, index: int, setting, source) -> None:
        directory = output_dir / name / f"candidate_{index}"
        save_settings(directory / "candidate.json", asdict(setting))
        evaluate(
            source,
            validation_frames,
            output_dir=directory,
            split_name=f"{split} validation ({name}, candidate {index})",
            make_plots=False,
        )

    for index, setting in _selected("quality_tcn", QUALITY_CANDIDATES, wanted):
        directory = _candidate_dir(output_dir, "quality_tcn", index)
        method = _train_quality(
            features, train_set, validation_set, device=device, output_dir=directory, candidates=(setting,)
        )
        score("quality_tcn", index, setting, pipeline(method))

    for index, setting in _selected("t0_loc", T0_LOC_CANDIDATES, wanted):
        directory = _candidate_dir(output_dir, "t0_loc", index)
        method = _train_t0_loc(
            features, train_set, validation_set, device=device, output_dir=directory, candidates=(setting,)
        )
        score("t0_loc", index, setting, pipeline(method))

    for index, setting in _selected("t0_event", T0_CANDIDATES, wanted):
        directory = _candidate_dir(output_dir, "t0_event", index)
        method = _train_t0_event(
            features, train_set, validation_set, device=device, output_dir=directory, candidates=(setting,)
        )
        score(
            "t0_event",
            index,
            setting,
            T0EventPipeline(
                method,
                encoder=encoder,
                cache_dir=FEATURE_CACHE,
                batch_size=CACHE_BATCH_SIZE,
                num_workers=num_workers,
            ),
        )

    for index, setting in _selected("roi_branch", ROI_CANDIDATES, wanted):
        directory = _candidate_dir(output_dir, "roi_branch", index)
        method = _train_roi(
            dataset,
            train_cases=train_cases,
            validation_cases=validation_cases,
            device=device,
            num_workers=num_workers,
            output_dir=directory,
            candidates=(setting,),
        )
        score(
            "roi_branch",
            index,
            setting,
            DINOv2ROIPipeline(
                None,
                method,
                encoder=encoder,
                feature_cache_dir=FEATURE_CACHE,
                image_cache_dir=IMAGE_CACHE,
                batch_size=CACHE_BATCH_SIZE,
                num_workers=num_workers,
            ),
        )
    return None


def _parse_candidate(candidate: str | None) -> tuple[str, int] | None:
    if candidate is None:
        return None
    branch, _, index = candidate.partition(":")
    if branch not in BRANCHES or not index.isdigit():
        raise ValueError(f"--candidate must be BRANCH:INDEX with BRANCH in {', '.join(BRANCHES)}")
    return branch, int(index)


def _selected(branch: str, settings, wanted):
    """The (index, setting) pairs of a branch to score: all, or only the wanted one."""
    pairs = list(enumerate(settings, start=1))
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
