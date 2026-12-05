"""Unified final DINOv2 pipeline combining specialized quality, ROI, sequential, and t0 branches."""

import csv
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import TARGET_NAMES
from experiments.common import (
    case_ids,
    check_checkpoint_split,
    create_run_dir,
    evaluate_run,
    evaluation_settings,
    load_dataset,
    load_split,
    save_settings,
    save_splits,
)
from experiments.dinov2_final.augmentation import (
    ROI_AUGMENTATION_SPECS,
    build_roi_augmentation,
    sequence_collate_fn,
)
from experiments.dinov2_final.loss import T0EventLoss
from experiments.thresholds import (
    select_thresholds,
    set_validation_thresholds,
    tune_thresholds,
)
from experiments.video_tcn.training import (
    build_loss,
    configure_workers,
    split_development_videos,
)
from methods.dinov2_cervix import CervixDINOv2Encoder, DINOv2CervixMethod
from methods.dinov2_cervix.model import MASK_STATISTICS, mask_statistics_of
from methods.dinov2_final import (
    QUALITY_ONLY_TARGETS,
    SequentialQualityMethod,
    SequentialQualityPipeline,
    T0EventMethod,
    T0EventPipeline,
    benchmark_single_video_inference,
)
from methods.dinov2_roi import DINOv2ROIPipeline, ROIMethod
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from methods.per_label import PerLabelPipeline
from methods.video_tcn.pipeline import VideoPipeline
from testing import evaluate


@dataclass(frozen=True)
class QualityCandidate:
    width: int
    kernel_size: int
    lr: float
    dropout: float
    noise_std: float
    frame_dropout: float


@dataclass(frozen=True)
class ROICandidate:
    preset: str
    trainable_blocks: int


@dataclass(frozen=True)
class T0LocCandidate:
    width: int
    kernel_size: int
    past_steps: int
    lr: float
    dropout: float
    quality_weight: float
    t0_weight: float
    t0_l1_weight: float


@dataclass(frozen=True)
class T0Candidate:
    width: int
    kernel_size: int
    past_steps: int
    lr: float
    dropout: float
    quality_weight: float
    t0_weight: float
    t0_l1_weight: float
    t0_presence_weight: float
    shift_max: int


QUALITY_CANDIDATES = (
    QualityCandidate(64, 3, 1e-3, 0.3, 0.0, 0.0),
    QualityCandidate(64, 3, 1e-3, 0.3, 0.02, 0.05),
    QualityCandidate(64, 3, 5e-4, 0.5, 0.0, 0.0),
    QualityCandidate(64, 3, 5e-4, 0.5, 0.02, 0.05),
)

ROI_CANDIDATES = (
    ROICandidate("standard", 4),
    ROICandidate("rich", 4),
)

T0_LOC_CANDIDATES = (
    T0LocCandidate(64, 5, 2, 1e-3, 0.3, 0.25, 1.0, 0.5),
    T0LocCandidate(64, 5, 2, 1e-3, 0.3, 0.0, 1.0, 0.5),
)

T0_CANDIDATES = (
    T0Candidate(64, 5, 2, 1e-3, 0.3, 0.25, 1.0, 0.5, 0.5, 4),
    T0Candidate(64, 5, 2, 1e-3, 0.3, 0.25, 1.0, 0.5, 0.3, 4),
)

SEGMENTATION_WEIGHTS = Path(
    "results/models/cervix_segmentation/resnet34_best_model.pth"
)
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
TEMPORAL_WEIGHT_DECAY = 1e-4
VIDEO_BATCH_SIZE = 8
T0_BASELINE_WEIGHT = 0.3

ROI_BACKBONE_LR = 1e-5
ROI_HEAD_LR = 1e-3
ROI_WEIGHT_DECAY = 0.05
FRAME_BATCH_SIZE = 64

MAX_TEMPORAL_EPOCHS = 35
MAX_ROI_EPOCHS = 15
EARLY_STOPPING_PATIENCE = 8
ROI_EARLY_STOPPING_PATIENCE = 6
CLASS_WEIGHT_POWER = 0.5
INITIAL_THRESHOLD = 0.5
CACHE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
TRAIN_RATIO = 0.8
SEED = 42
TIMING_COLD_VIDEOS = 5

FEATURE_CACHE = Path("results/features/dinov2")
CERVIX_FEATURE_CACHE = Path("results/features/dinov2_cervix")
IMAGE_CACHE = Path("results/features/letterbox_frames")
EXAMS_FILE = "annotations_exams.csv"

CANDIDATE_OUTPUTS = {
    "quality_tcn": QUALITY_ONLY_TARGETS,
    "cervix_tcn": (*TARGET_NAMES, "t0"),
    "roi_branch": ("roi",),
    "quality_seq": QUALITY_ONLY_TARGETS,
    "quality_seq_gated": QUALITY_ONLY_TARGETS,
    "t0_loc": ("t0",),
    "t0_event": ("t0",),
}


def run(
    dataset_config: dict,
    checkpoint_path: Optional[Path] = None,
    *,
    final_test: bool = False,
):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)

    output_dir = create_run_dir("dinov2_final")
    use_cervix = SEGMENTATION_WEIGHTS.is_file()
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            "resumed_from": checkpoint_path,
            "use_cervix_segmentation": use_cervix,
            "roi_augmentations": ROI_AUGMENTATION_SPECS,
            "quality_candidates": [asdict(c) for c in QUALITY_CANDIDATES],
            "roi_candidates": [asdict(c) for c in ROI_CANDIDATES],
            "t0_loc_candidates": [asdict(c) for c in T0_LOC_CANDIDATES],
            "t0_candidates": [asdict(c) for c in T0_CANDIDATES],
        },
    )

    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    if not dataset.exams_file.is_file():
        raise FileNotFoundError(f"Exam annotations not found: {dataset.exams_file}")
    t0_audit = _audit_development_t0(dataset)
    save_settings(output_dir / "t0_audit.json", t0_audit)
    print(f"Development t0 audit: {t0_audit}", flush=True)

    probe_pipeline = VideoPipeline(
        DINOv2TCNMethod(
            width=64,
            dilations=DILATIONS,
            dropout=0.3,
            threshold=INITIAL_THRESHOLD,
            device=device,
        ),
        encoder=DINOv2Encoder(),
        cache_dir=FEATURE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )
    # Extract development videos only before explicit --final-test.
    features = probe_pipeline.transform(dataset.train)

    if checkpoint_path is not None:
        (
            train_set,
            validation_set,
            validation_frames,
            quality_method,
            cervix_method,
            roi_method,
            seq_method,
            seq_gated_method,
            use_cervix,
        ) = _resume_stages(
            Path(checkpoint_path),
            dataset=dataset,
            features=features,
            device=device,
            output_dir=output_dir,
        )
        sources = build_sources(
            quality_method=quality_method,
            roi_method=roi_method,
            seq_method=seq_method,
            seq_gated_method=seq_gated_method,
            t0_method=T0EventMethod(
                width=64,
                dilations=DILATIONS,
                dropout=0.3,
                threshold=INITIAL_THRESHOLD,
                device=device,
            ),
            cervix_method=cervix_method,
            use_cervix=use_cervix,
            device=device,
            num_workers=num_workers,
        )
    else:
        train_set, validation_set = split_development_videos(
            features,
            train_ratio=TRAIN_RATIO,
            seed=SEED,
        )
        validation_cases = set(case_ids(validation_set))
        train_cases = set(case_ids(train_set))
        validation_frames = Subset(
            dataset,
            [
                index
                for index in dataset.train.indices
                if dataset.samples[index].case_id in validation_cases
            ],
        )
        save_splits(
            output_dir / "splits.csv",
            train=train_set,
            validation=validation_set,
            test=dataset.test,
        )

        quality_method = _train_quality(
            features,
            train_set,
            validation_set,
            device=device,
            output_dir=output_dir,
        )
        quality_method.save(output_dir / "best_quality_tcn.pt")

        cervix_method = None
        if use_cervix:
            cervix_method = _train_cervix(
                dataset,
                train_cases=train_cases,
                validation_cases=validation_cases,
                device=device,
                num_workers=num_workers,
                output_dir=output_dir,
            )
            cervix_method.save(output_dir / "best_cervix_tcn.pt")

        roi_method = _train_roi(
            dataset,
            feature_encoder=(
                CervixDINOv2Encoder(SEGMENTATION_WEIGHTS)
                if use_cervix
                else DINOv2Encoder()
            ),
            feature_cache=CERVIX_FEATURE_CACHE if use_cervix else FEATURE_CACHE,
            extra_features=len(MASK_STATISTICS) if use_cervix else 0,
            extra_inputs=mask_statistics_of if use_cervix else None,
            train_cases=train_cases,
            validation_cases=validation_cases,
            device=device,
            num_workers=num_workers,
            output_dir=output_dir,
        )
        roi_method.save(output_dir / "best_roi.pt")

        seq_method = None
        seq_gated_method = None
        sources = build_sources(
            quality_method=quality_method,
            roi_method=roi_method,
            t0_method=T0EventMethod(
                width=64,
                dilations=DILATIONS,
                dropout=0.3,
                threshold=INITIAL_THRESHOLD,
                device=device,
            ),
            seq_method=seq_method,
            seq_gated_method=seq_gated_method,
            cervix_method=cervix_method,
            use_cervix=use_cervix,
            device=device,
            num_workers=num_workers,
        )

    t0_loc_method = _train_t0_loc(
        features,
        train_set,
        validation_set,
        device=device,
        output_dir=output_dir,
    )
    t0_loc_method.save(output_dir / "best_t0_loc.pt")
    sources["t0_loc"] = VideoPipeline(
        t0_loc_method,
        encoder=probe_pipeline.encoder,
        cache_dir=FEATURE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )

    t0_method = _train_t0_event(
        features,
        train_set,
        validation_set,
        device=device,
        output_dir=output_dir,
    )
    t0_method.save(output_dir / "best_t0_event.pt")
    sources["t0_event"].method = t0_method

    selection = _select_candidates(
        sources,
        validation_frames,
        output_dir=output_dir,
        use_cervix=use_cervix,
    )
    save_settings(output_dir / "selection.json", selection)
    print(
        f"Selected sources: labels={selection['labels']}, t0={selection['t0']}",
        flush=True,
    )

    final_pipeline = PerLabelPipeline(
        sources,
        selection["labels"],
        selection["t0"],
        t0_presence_source="t0_event",
    )
    result = evaluate_run(
        final_pipeline,
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )

    benchmark_split = dataset.test if final_test else validation_frames
    timing = _benchmark_pipeline(
        final_pipeline,
        selection=selection,
        methods={
            "quality_method": quality_method,
            "roi_method": roi_method,
            "seq_method": seq_method,
            "seq_gated_method": seq_gated_method,
            "t0_loc_method": t0_loc_method,
            "t0_method": t0_method,
            "cervix_method": cervix_method,
        },
        benchmark_split=benchmark_split,
        device=device,
        num_workers=num_workers,
    )
    save_settings(output_dir / "timing.json", timing)
    print(f"Single-video latency benchmark: {timing}", flush=True)
    return result


def build_sources(
    *,
    quality_method: DINOv2TCNMethod,
    roi_method: ROIMethod,
    t0_method: T0EventMethod,
    t0_loc_method: Optional[DINOv2TCNMethod] = None,
    seq_method: Optional[SequentialQualityMethod] = None,
    seq_gated_method: Optional[SequentialQualityMethod] = None,
    cervix_method: DINOv2CervixMethod = None,
    use_cervix: bool = False,
    device: torch.device,
    num_workers: int,
    feature_cache: Path = FEATURE_CACHE,
    cervix_cache: Path = CERVIX_FEATURE_CACHE,
    image_cache: Path = IMAGE_CACHE,
) -> dict:
    """Build all candidate pipelines sharing common frozen encoders cleanly."""
    dino_encoder = DINOv2Encoder()
    quality_pipeline = VideoPipeline(
        quality_method,
        encoder=dino_encoder,
        cache_dir=feature_cache,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )
    cervix_encoder = (
        CervixDINOv2Encoder(SEGMENTATION_WEIGHTS)
        if use_cervix and SEGMENTATION_WEIGHTS.is_file()
        else None
    )
    cervix_pipeline = (
        VideoPipeline(
            cervix_method,
            encoder=cervix_encoder,
            cache_dir=cervix_cache,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
        )
        if cervix_method is not None and cervix_encoder is not None
        else None
    )
    roi_feature_provider = cervix_pipeline if cervix_encoder is not None else quality_pipeline
    roi_branch = DINOv2ROIPipeline(
        roi_feature_provider.method,
        roi_method,
        encoder=roi_feature_provider.encoder,
        feature_cache_dir=cervix_cache if cervix_encoder is not None else feature_cache,
        image_cache_dir=image_cache,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
        extra_inputs=mask_statistics_of if cervix_encoder is not None else None,
    )
    sources = {
        "quality_tcn": quality_pipeline,
        "roi_branch": roi_branch,
        "t0_event": T0EventPipeline(
            t0_method,
            encoder=dino_encoder,
            cache_dir=feature_cache,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
        ),
    }
    if t0_loc_method is not None:
        sources["t0_loc"] = VideoPipeline(
            t0_loc_method,
            encoder=dino_encoder,
            cache_dir=feature_cache,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
        )
    if seq_method is not None:
        sources["quality_seq"] = SequentialQualityPipeline(
            seq_method,
            roi_branch,
            feature_pipeline=quality_pipeline,
        )
    if seq_gated_method is not None:
        sources["quality_seq_gated"] = SequentialQualityPipeline(
            seq_gated_method,
            roi_branch,
            feature_pipeline=quality_pipeline,
        )
    if cervix_pipeline is not None:
        sources["cervix_tcn"] = cervix_pipeline
    return sources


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
            raw = (row.get("t0") or "").strip().lower()
            if not raw:
                counts["blank"] += 1
            elif raw == "not visible":
                counts["not_visible"] += 1
            else:
                try:
                    value = int(float(raw))
                except ValueError:
                    counts["other"] += 1
                else:
                    if value == 0:
                        counts["zero"] += 1
                    elif value >= 1:
                        counts["numeric_ge_1"] += 1
                    else:
                        counts["other"] += 1
    counts["missing_row"] = len(dev_cases - seen)
    return counts


def _train_quality(features, train_set, validation_set, *, device, output_dir: Path):
    """Tune full-frame temporal quality DINOv2-TCN over architecture and sequence aug."""
    best_method = None
    best_loss = float("inf")
    trials = []
    criterion = build_loss(
        train_set,
        class_weight_power=CLASS_WEIGHT_POWER,
        t0_weight=T0_BASELINE_WEIGHT,
    )
    trials_dir = output_dir / "trials" / "quality_tcn"

    for index, candidate in enumerate(QUALITY_CANDIDATES, start=1):
        torch.manual_seed(SEED)
        method = DINOv2TCNMethod(
            width=candidate.width,
            dilations=DILATIONS,
            dropout=candidate.dropout,
            kernel_size=candidate.kernel_size,
            threshold=INITIAL_THRESHOLD,
            device=device,
        )
        train_loader = DataLoader(
            train_set,
            batch_size=VIDEO_BATCH_SIZE,
            shuffle=True,
            collate_fn=sequence_collate_fn(
                noise_std=candidate.noise_std,
                frame_dropout=candidate.frame_dropout,
            ),
        )
        val_loader = DataLoader(
            validation_set,
            batch_size=VIDEO_BATCH_SIZE,
            collate_fn=sequence_collate_fn(),
        )
        history = method.fit(
            train_loader,
            val_loader,
            optimizer=torch.optim.Adam(
                method.model.parameters(),
                lr=candidate.lr,
                weight_decay=TEMPORAL_WEIGHT_DECAY,
            ),
            criterion=criterion,
            num_epochs=MAX_TEMPORAL_EPOCHS,
            checkpoint_path=trials_dir / f"trial_{index:02d}.pt",
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
        )
        val_loss = history["validation_loss"][history["best_epoch"] - 1]
        trials.append(
            {
                **asdict(candidate),
                "best_epoch": history["best_epoch"],
                "validation_loss": val_loss,
                "val_quality_loss": history["validation_quality_loss"][
                    history["best_epoch"] - 1
                ],
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_method = method

    _save_csv(trials, output_dir / "trials_quality.csv")
    tune_thresholds(best_method, validation_set, input_key="features")
    return best_method


def _train_cervix(
    dataset,
    *,
    train_cases,
    validation_cases,
    device,
    num_workers: int,
    output_dir: Path,
) -> DINOv2CervixMethod:
    """Train cervix-focused DINOv2-TCN when segmentation weights exist."""
    method = DINOv2CervixMethod(
        width=64,
        dilations=DILATIONS,
        dropout=0.3,
        threshold=INITIAL_THRESHOLD,
        device=device,
    )
    pipeline = VideoPipeline(
        method,
        encoder=CervixDINOv2Encoder(SEGMENTATION_WEIGHTS),
        cache_dir=CERVIX_FEATURE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )
    features = pipeline.transform(dataset.train)
    train_set = Subset(
        features,
        [i for i, video in enumerate(features.samples) if video.case_id in train_cases],
    )
    validation_set = Subset(
        features,
        [
            i
            for i, video in enumerate(features.samples)
            if video.case_id in validation_cases
        ],
    )
    method.fit(
        pipeline.loader(train_set, batch_size=VIDEO_BATCH_SIZE, shuffle=True),
        pipeline.loader(validation_set, batch_size=VIDEO_BATCH_SIZE, shuffle=False),
        optimizer=torch.optim.Adam(
            method.model.parameters(),
            lr=1e-3,
            weight_decay=TEMPORAL_WEIGHT_DECAY,
        ),
        criterion=build_loss(
            train_set,
            class_weight_power=CLASS_WEIGHT_POWER,
            t0_weight=T0_BASELINE_WEIGHT,
        ),
        num_epochs=MAX_TEMPORAL_EPOCHS,
        checkpoint_path=output_dir / "best_cervix_tcn.pt",
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
    )
    tune_thresholds(method, validation_set, input_key="features")
    return method


def _train_roi(
    dataset,
    *,
    feature_encoder,
    feature_cache: Path,
    extra_features: int,
    extra_inputs,
    train_cases: set[str],
    validation_cases: set[str],
    device: torch.device,
    num_workers: int,
    output_dir: Path,
) -> ROIMethod:
    """Tune ROI branch across augmentation presets and trainable ViT block counts."""
    probe_temporal = DINOv2TCNMethod(
        width=8,
        dilations=(1, 2),
        dropout=0.0,
        threshold=INITIAL_THRESHOLD,
        device=device,
    )
    roi_pipeline = DINOv2ROIPipeline(
        probe_temporal,
        ROIMethod(extra_features=extra_features, device=device),
        encoder=feature_encoder,
        feature_cache_dir=feature_cache,
        image_cache_dir=IMAGE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
        extra_inputs=extra_inputs,
    )
    features = roi_pipeline.features.transform(dataset.train)
    train_loader = roi_pipeline.frame_loader(
        features, train_cases, batch_size=FRAME_BATCH_SIZE, shuffle=True
    )
    val_loader = roi_pipeline.frame_loader(
        features, validation_cases, batch_size=FRAME_BATCH_SIZE
    )

    targets = torch.cat([target for *_, target in train_loader.dataset])
    positives = targets.sum().clamp(min=1)
    negatives = (len(targets) - targets.sum()).clamp(min=1)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=(negatives / positives).pow(CLASS_WEIGHT_POWER).view(1)
    )

    best_method = None
    best_loss = float("inf")
    trials = []
    trials_dir = output_dir / "trials" / "roi_branch"

    for candidate in ROI_CANDIDATES:
        torch.manual_seed(SEED)
        method = ROIMethod(
            trainable_blocks=candidate.trainable_blocks,
            extra_features=extra_features,
            threshold=INITIAL_THRESHOLD,
            device=device,
            augmentation=build_roi_augmentation(candidate.preset),
        )
        backbone_params = [p for p in method.model.backbone.parameters() if p.requires_grad]
        groups = [{"params": method.model.head.parameters(), "lr": ROI_HEAD_LR}]
        if backbone_params:
            groups.append({"params": backbone_params, "lr": ROI_BACKBONE_LR})
        history = method.fit(
            train_loader,
            val_loader,
            optimizer=torch.optim.AdamW(groups, weight_decay=ROI_WEIGHT_DECAY),
            criterion=criterion,
            num_epochs=MAX_ROI_EPOCHS,
            checkpoint_path=trials_dir / f"{candidate.preset}_b{candidate.trainable_blocks}.pt",
            early_stopping_patience=ROI_EARLY_STOPPING_PATIENCE,
        )
        val_loss = history["validation_loss"][history["best_epoch"] - 1]
        trials.append(
            {
                **asdict(candidate),
                "best_epoch": history["best_epoch"],
                "validation_loss": val_loss,
            }
        )
        if val_loss < best_loss:
            best_loss = val_loss
            best_method = method

    _save_csv(trials, output_dir / "trials_roi.csv")
    roi_col = TARGET_NAMES.index("roi")
    val_videos = roi_pipeline.video_loader(features, validation_cases)
    set_validation_thresholds(
        best_method,
        np.concatenate([video["target"][:, roi_col : roi_col + 1] for video in val_videos]),
        np.concatenate(
            [best_method.predict(video["images"], video["extra"]).scores for video in val_videos]
        ),
    )
    return best_method


def _train_t0_loc(
    features,
    train_set,
    validation_set,
    *,
    device: torch.device,
    output_dir: Path,
) -> DINOv2TCNMethod:
    """Train pure k=5 t0 localization branch without presence interference."""
    best_method = None
    best_rank = (float("inf"), 0.0)
    trials = []
    trials_dir = output_dir / "trials" / "t0_loc"

    for index, candidate in enumerate(T0_LOC_CANDIDATES, start=1):
        torch.manual_seed(SEED)
        method = DINOv2TCNMethod(
            width=candidate.width,
            dilations=DILATIONS,
            dropout=candidate.dropout,
            kernel_size=candidate.kernel_size,
            past_steps=candidate.past_steps,
            t0_prediction="argmax",
            threshold=INITIAL_THRESHOLD,
            device=device,
        )
        criterion = build_loss(
            train_set,
            class_weight_power=CLASS_WEIGHT_POWER,
            t0_weight=candidate.t0_weight,
            quality_weight=candidate.quality_weight,
            t0_l1_weight=candidate.t0_l1_weight,
        )
        history = method.fit(
            DataLoader(
                train_set,
                batch_size=VIDEO_BATCH_SIZE,
                shuffle=True,
                collate_fn=sequence_collate_fn(),
            ),
            DataLoader(
                validation_set,
                batch_size=VIDEO_BATCH_SIZE,
                collate_fn=sequence_collate_fn(),
            ),
            optimizer=torch.optim.Adam(
                method.model.parameters(),
                lr=candidate.lr,
                weight_decay=TEMPORAL_WEIGHT_DECAY,
            ),
            criterion=criterion,
            num_epochs=MAX_TEMPORAL_EPOCHS,
            checkpoint_path=trials_dir / f"t0_loc_{index:02d}.pt",
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
        )
        errors = [
            abs(int(method.predict(video["features"]).t0_scores.argmax()) - int(video["t0"]))
            for video in validation_set
            if int(video["t0"]) >= 0
        ]
        val_mae = float(np.mean(errors)) if errors else float("inf")
        val_exact = float(np.mean([err == 0 for err in errors])) if errors else 0.0
        trials.append(
            {
                **asdict(candidate),
                "best_epoch": history["best_epoch"],
                "validation_t0_mae": val_mae,
                "validation_t0_exact": val_exact,
            }
        )
        rank = (val_mae, -val_exact)
        if rank < best_rank:
            best_rank = rank
            best_method = method

    _save_csv(trials, output_dir / "trials_t0_loc.csv")
    tune_thresholds(best_method, validation_set, input_key="features")
    return best_method


def _train_t0_event(
    features,
    train_set,
    validation_set,
    *,
    device: torch.device,
    output_dir: Path,
) -> T0EventMethod:
    """Train specialized k=5 ALL-video t0 presence head."""
    train_targets = torch.cat([video["target"] for video in train_set])
    pos = train_targets.sum(dim=0).clamp(min=1)
    neg = (len(train_targets) - train_targets.sum(dim=0)).clamp(min=1)
    quality_pos_weights = (neg / pos).pow(CLASS_WEIGHT_POWER)

    t0_pos = sum(1 for video in train_set if video["t0"] >= 0)
    t0_neg = len(train_set) - t0_pos
    presence_pos_weight = float((max(t0_neg, 1) / max(t0_pos, 1)) ** CLASS_WEIGHT_POWER)

    best_method = None
    best_rank = (float("inf"), 0.0)
    trials = []
    trials_dir = output_dir / "trials" / "t0_event"

    for index, candidate in enumerate(T0_CANDIDATES, start=1):
        torch.manual_seed(SEED)
        method = T0EventMethod(
            width=candidate.width,
            dilations=DILATIONS,
            dropout=candidate.dropout,
            kernel_size=candidate.kernel_size,
            past_steps=candidate.past_steps,
            threshold=INITIAL_THRESHOLD,
            device=device,
        )
        criterion = T0EventLoss(
            positive_weights=quality_pos_weights,
            quality_weight=candidate.quality_weight,
            t0_weight=candidate.t0_weight,
            t0_l1_weight=candidate.t0_l1_weight,
            t0_presence_weight=candidate.t0_presence_weight,
            presence_pos_weight=presence_pos_weight,
        )
        history = method.fit(
            DataLoader(
                train_set,
                batch_size=VIDEO_BATCH_SIZE,
                shuffle=True,
                collate_fn=sequence_collate_fn(shift_max=candidate.shift_max),
            ),
            DataLoader(
                validation_set,
                batch_size=VIDEO_BATCH_SIZE,
                collate_fn=sequence_collate_fn(),
            ),
            optimizer=torch.optim.Adam(
                method.model.parameters(),
                lr=candidate.lr,
                weight_decay=TEMPORAL_WEIGHT_DECAY,
            ),
            criterion=criterion,
            num_epochs=MAX_TEMPORAL_EPOCHS,
            checkpoint_path=trials_dir / f"t0_{index:02d}.pt",
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
        )
        best_epoch = history["best_epoch"]
        val_loss = history["validation_loss"][best_epoch - 1]
        val_mae = history.get("validation_t0_mae", [val_loss])[best_epoch - 1]
        val_pres_acc = history.get("validation_t0_presence_acc", [0.0])[best_epoch - 1]
        trials.append(
            {
                **asdict(candidate),
                "best_epoch": best_epoch,
                "validation_t0_mae": val_mae,
                "validation_t0_presence_acc": val_pres_acc,
            }
        )
        rank = (-val_pres_acc, val_loss)
        if rank < best_rank:
            best_rank = rank
            best_method = method

    _save_csv(trials, output_dir / "trials_t0.csv")
    tune_thresholds(best_method, validation_set, input_key="features")

    # Calibrate video-level t0 visibility threshold on validation videos.
    pres_targets = np.array(
        [[1 if video["t0"] >= 0 else 0] for video in validation_set], dtype=np.int64
    )
    pres_scores = np.array(
        [[best_method.predict(video["features"]).t0_present_score] for video in validation_set],
        dtype=np.float64,
    )
    best_method.t0_presence_threshold = select_thresholds(
        pres_targets,
        pres_scores,
        [INITIAL_THRESHOLD],
    )[0]
    print(
        f"t0_presence: threshold={best_method.t0_presence_threshold:.4f}",
        flush=True,
    )
    return best_method


def _select_candidates(
    sources: dict,
    validation_frames,
    *,
    output_dir: Path,
    use_cervix: bool,
) -> dict:
    """Evaluate every candidate on validation and select the best source per output."""
    validation_scores = {}
    rows = []
    for name, source in sources.items():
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
            validation_scores[name]["t0_mae"] = result.t0_metrics.get("mae_frames", float("inf"))
            validation_scores[name]["has_presence"] = (
                "presence_f1" in result.t0_metrics
            )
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

    _save_csv(rows, output_dir / "candidates_validation.csv")

    labels = {}
    for label in TARGET_NAMES:
        eligible = [
            name for name in sources if label in CANDIDATE_OUTPUTS[name]
        ]
        labels[label] = max(
            eligible,
            key=lambda name: validation_scores[name][label],
        )

    t0_eligible = [name for name in sources if "t0" in CANDIDATE_OUTPUTS[name]]
    t0_source = min(
        t0_eligible,
        key=lambda name: (
            validation_scores[name]["t0_mae"],
            -int(validation_scores[name].get("has_presence", False)),
        ),
    )
    return {
        "labels": labels,
        "t0": t0_source,
        "use_cervix": use_cervix,
        "validation": validation_scores,
    }


def _benchmark_pipeline(
    final_pipeline: PerLabelPipeline,
    *,
    selection: dict,
    methods: dict,
    benchmark_split,
    device: torch.device,
    num_workers: int,
) -> dict:
    """Measure warm cached latency over the split and cold end-to-end single-video latency."""
    warm = benchmark_single_video_inference(final_pipeline, benchmark_split)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cold_sources = build_sources(
            quality_method=methods["quality_method"],
            roi_method=methods["roi_method"],
            t0_loc_method=methods.get("t0_loc_method"),
            seq_method=methods["seq_method"],
            seq_gated_method=methods["seq_gated_method"],
            t0_method=methods["t0_method"],
            cervix_method=methods["cervix_method"],
            use_cervix=selection["use_cervix"],
            device=device,
            num_workers=num_workers,
            feature_cache=tmp_path / "features",
            cervix_cache=tmp_path / "cervix",
            image_cache=tmp_path / "letterbox",
        )
        cold_pipeline = PerLabelPipeline(
            cold_sources,
            selection["labels"],
            selection["t0"],
            t0_presence_source="t0_event",
        )
        cold = benchmark_single_video_inference(
            cold_pipeline,
            benchmark_split,
            max_videos=TIMING_COLD_VIDEOS,
        )
    return {"warm_cached": warm, "cold_end_to_end": cold}


def _save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _resume_stages(
    checkpoint_path: Path,
    *,
    dataset,
    features,
    device: torch.device,
    output_dir: Path,
):
    """Load already-trained Stage 1-3 checkpoints on the exact shared split."""
    import json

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
    use_cervix = bool(
        prior_settings.get("use_cervix_segmentation", False)
        and SEGMENTATION_WEIGHTS.is_file()
    )

    for filename in (
        "splits.csv",
        "best_quality_tcn.pt",
        "best_roi.pt",
        "best_quality_seq.pt",
        "best_quality_seq_gated.pt",
        "best_cervix_tcn.pt",
        "trials_quality.csv",
        "trials_roi.csv",
        "trials_sequential.csv",
    ):
        src = run_dir / filename
        if src.is_file():
            shutil.copyfile(src, output_dir / filename)

    quality_method = DINOv2TCNMethod.from_checkpoint(
        output_dir / "best_quality_tcn.pt", device=device
    )
    roi_method = ROIMethod(
        extra_features=len(MASK_STATISTICS) if use_cervix else 0,
        device=device,
    )
    roi_method.load(output_dir / "best_roi.pt")
    seq_path = output_dir / "best_quality_seq.pt"
    seq_gated_path = output_dir / "best_quality_seq_gated.pt"
    seq_method = (
        SequentialQualityMethod.from_checkpoint(seq_path, device=device)
        if seq_path.is_file()
        else None
    )
    seq_gated_method = (
        SequentialQualityMethod.from_checkpoint(seq_gated_path, device=device)
        if seq_gated_path.is_file()
        else None
    )
    cervix_path = output_dir / "best_cervix_tcn.pt"
    cervix_method = (
        DINOv2CervixMethod.from_checkpoint(cervix_path, device=device)
        if use_cervix and cervix_path.is_file()
        else None
    )
    print(f"Resumed Stages 1-3 cleanly from {run_dir}", flush=True)
    return (
        train_set,
        validation_set,
        validation_frames,
        quality_method,
        cervix_method,
        roi_method,
        seq_method,
        seq_gated_method,
        use_cervix,
    )
