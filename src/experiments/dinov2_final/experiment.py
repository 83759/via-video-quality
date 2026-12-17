"""Fit the four CV-selected DINOv2 branches, or resume after quality training."""

import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import Subset

from data import TARGET_NAMES
from experiments.common import (
    case_ids,
    check_checkpoint_split,
    create_run_dir,
    development_frames,
    evaluate_run,
    evaluation_settings,
    load_split,
    load_video_dataset,
    save_rows,
    save_settings,
    save_splits,
)
from experiments.dinov2_final import settings, sources, training
from experiments.dinov2_final.augmentation import ROI_AUGMENTATION_SPECS
from experiments.dinov2_final.sources import (
    FINAL_LABEL_SOURCES,
    FINAL_T0_PRESENCE_SOURCE,
    FINAL_T0_SOURCE,
    final_selection,
    require_no_segmentation,
)
from experiments.video_tcn.training import configure_workers, split_development_videos
from methods.dinov2_final import QUALITY_ONLY_TARGETS
from testing import evaluate

# The candidate of each branch with the best mean over the five
# cross-validation folds (dinov2_final_cv; report/scripts/cv_selection.json).
# run() trains only these; dinov2_final_cv compares all the candidates in settings.py.
CV_SELECTED = {
    "quality_tcn": settings.QUALITY_CANDIDATES[3],
    "roi_branch": settings.ROI_CANDIDATES[0],
    "t0_loc": settings.T0_LOC_CANDIDATES[0],
    "t0_event": settings.T0_CANDIDATES[0],
}

CANDIDATE_OUTPUTS = {
    "quality_tcn": QUALITY_ONLY_TARGETS,
    "roi_branch": ("roi",),
    "quality_seq": QUALITY_ONLY_TARGETS,
    "quality_seq_gated": QUALITY_ONLY_TARGETS,
    "t0_loc": ("t0",),
    "t0_event": ("t0",),
}


def run(
    dataset_config: dict,
    checkpoint_path: Path | None = None,
    *,
    final_test: bool = False,
):
    torch.manual_seed(settings.SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=settings.MAX_DATA_WORKERS)

    output_dir = create_run_dir("dinov2_final")
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            "resumed_from": checkpoint_path,
            "roi_augmentations": ROI_AUGMENTATION_SPECS,
            "cv_selected": {
                branch: asdict(setting) for branch, setting in CV_SELECTED.items()
            },
        },
    )

    dataset = load_video_dataset(dataset_config, exams_file=settings.EXAMS_FILE)
    t0_audit = _audit_development_t0(dataset)
    save_settings(output_dir / "t0_audit.json", t0_audit)
    print(f"Development t0 audit: {t0_audit}", flush=True)

    encoder = sources.DINOv2Encoder()
    features = sources.development_features(
        dataset, encoder=encoder, device=device, num_workers=num_workers
    )
    if checkpoint_path is None:
        train, validation, validation_frames, methods = _fit_quality_branches(
            dataset,
            features,
            encoder=encoder,
            device=device,
            num_workers=num_workers,
            output_dir=output_dir,
        )
    else:
        train, validation, validation_frames, methods = _resume_stages(
            Path(checkpoint_path),
            dataset=dataset,
            features=features,
            device=device,
            output_dir=output_dir,
        )

    location = training.train_t0_loc(
        train,
        validation,
        candidate=CV_SELECTED["t0_loc"],
        device=device,
        output_dir=output_dir,
    )
    location.save(output_dir / "best_t0_loc.pt")
    event = training.train_t0_event(
        train,
        validation,
        candidate=CV_SELECTED["t0_event"],
        device=device,
        output_dir=output_dir,
    )
    event.save(output_dir / "best_t0_event.pt")
    methods.update(t0_event=event, t0_loc=location)

    pipelines = sources.build_sources(methods, encoder=encoder, num_workers=num_workers)
    selection = _score_candidates(pipelines, validation_frames, output_dir=output_dir)
    save_settings(output_dir / "selection.json", selection)
    print(
        f"Selected sources: labels={selection['labels']}, t0={selection['t0']}",
        flush=True,
    )
    pipeline = sources.final_pipeline(pipelines, selection)
    result = evaluate_run(
        pipeline,
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )
    sources.save_timing(
        pipeline,
        dataset.test if final_test else validation_frames,
        selection=selection,
        methods=methods,
        num_workers=num_workers,
        output_dir=output_dir,
    )
    return result


def _fit_quality_branches(
    dataset, features, *, encoder, device, num_workers, output_dir
):
    train, validation = split_development_videos(
        features,
        train_ratio=settings.TRAIN_RATIO,
        seed=settings.SEED,
    )
    validation_cases = set(case_ids(validation))
    validation_frames = development_frames(dataset, validation_cases)
    save_splits(
        output_dir / "splits.csv",
        train=train,
        validation=validation,
        test=dataset.test,
    )

    quality = training.train_quality(
        train,
        validation,
        candidate=CV_SELECTED["quality_tcn"],
        device=device,
        output_dir=output_dir,
    )
    quality.save(output_dir / "best_quality_tcn.pt")
    roi = training.train_roi(
        features,
        train_cases=set(case_ids(train)),
        validation_cases=validation_cases,
        candidate=CV_SELECTED["roi_branch"],
        encoder=encoder,
        device=device,
        num_workers=num_workers,
        output_dir=output_dir,
    )
    roi.save(output_dir / "best_roi.pt")
    return (
        train,
        validation,
        validation_frames,
        {"quality_tcn": quality, "roi_branch": roi},
    )


def _resume_stages(
    checkpoint_path: Path,
    *,
    dataset,
    features,
    device: torch.device,
    output_dir: Path,
):
    """Reuse the quality branches and the original split before fitting both t0 heads."""

    run_dir = checkpoint_path.parent
    splits_path = check_checkpoint_split(dataset, checkpoint_path)
    validation_frames = load_split(dataset, splits_path, "validation")
    train_cases = set(case_ids(load_split(dataset, splits_path, "train")))
    validation_cases = set(case_ids(validation_frames))

    train_set = Subset(
        features,
        [i for i, v in enumerate(features.samples) if v.case_id in train_cases],
    )
    validation_set = Subset(
        features,
        [i for i, v in enumerate(features.samples) if v.case_id in validation_cases],
    )

    prior_settings_path = run_dir / "settings.json"
    prior_settings = (
        json.loads(prior_settings_path.read_text())
        if prior_settings_path.is_file()
        else {}
    )
    require_no_segmentation(prior_settings.get("use_cervix_segmentation", False))

    for filename in (
        "splits.csv",
        "best_quality_tcn.pt",
        "best_roi.pt",
        "best_quality_seq.pt",
        "best_quality_seq_gated.pt",
        "trials_quality.csv",
        "trials_roi.csv",
        "trials_sequential.csv",
    ):
        src = run_dir / filename
        if src.is_file():
            shutil.copyfile(src, output_dir / filename)

    methods = sources.load_quality_methods(output_dir, device=device)
    print(f"Resumed Stages 1-3 cleanly from {run_dir}", flush=True)
    return train_set, validation_set, validation_frames, methods


def _t0_category(value: str | None) -> str:
    raw = (value or "").strip().lower()
    if not raw:
        return "blank"
    if raw == "not visible":
        return "not_visible"
    try:
        frame = int(float(raw))
    except ValueError:
        return "other"
    if frame == 0:
        return "zero"
    return "numeric_ge_1" if frame >= 1 else "other"


def _audit_development_t0(dataset) -> dict:
    """Summarize raw t0 annotation categories on development cases only."""
    dev_cases = {video.case_id for video in dataset.train_videos}
    counts = {
        "development_cases": len(dev_cases),
        "numeric_ge_1": 0,
        "zero": 0,
        "not_visible": 0,
        "blank": 0,
        "other": 0,
        "missing_row": 0,
    }
    seen = set()
    with dataset.exams_file.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            case_id = (row.get("case") or "").strip()
            if case_id not in dev_cases:
                continue
            seen.add(case_id)
            counts[_t0_category(row.get("t0"))] += 1
    counts["missing_row"] = len(dev_cases - seen)
    return counts


def _score_candidates(
    pipelines: dict,
    validation_frames,
    *,
    output_dir: Path,
) -> dict:
    """Score every candidate on validation and return the final model's fixed sources."""
    validation_scores = {}
    rows = []
    for name, source in pipelines.items():
        outputs = CANDIDATE_OUTPUTS[name]
        result = evaluate(
            source,
            validation_frames,
            output_dir=output_dir / "candidates" / name,
            split_name=f"development/fitted validation ({name})",
            make_plots=False,
        )
        by_label = {row["defect"]: row for row in result.metrics}
        validation_scores[name] = {
            defect: row["f1_score"] for defect, row in by_label.items()
        }
        table_row = {"candidate": name}
        for label in TARGET_NAMES:
            table_row[f"{label}_f1"] = (
                by_label[label]["f1_score"] if label in by_label else None
            )
            table_row[f"{label}_acc"] = (
                by_label[label]["accuracy"] if label in by_label else None
            )
        if "t0" in outputs and result.t0_metrics is not None:
            validation_scores[name]["t0_mae"] = result.t0_metrics.get(
                "mae_frames", float("inf")
            )
            validation_scores[name]["has_presence"] = "presence_f1" in result.t0_metrics
            table_row.update(
                {
                    "t0_exact": result.t0_metrics.get("exact_accuracy"),
                    "t0_rmse": result.t0_metrics.get("rmse_frames"),
                    "t0_max_off": result.t0_metrics.get("max_error_frames"),
                    "t0_mae": result.t0_metrics.get("mae_frames"),
                    "t0_presence_acc": result.t0_metrics.get("presence_accuracy"),
                    "t0_presence_f1": result.t0_metrics.get("presence_f1"),
                }
            )
        rows.append(table_row)

    save_rows(output_dir / "candidates_validation.csv", rows)

    needed = set(FINAL_LABEL_SOURCES.values()) | {
        FINAL_T0_SOURCE,
        FINAL_T0_PRESENCE_SOURCE,
    }
    missing = needed - set(pipelines)
    if missing:
        raise ValueError(f"The final model needs the sources {sorted(missing)}")
    return final_selection({"validation": validation_scores})
