"""Take each label and t0 from whichever DINOv2 model scores best on validation.

Candidates:
- dinov2_tcn: a fitted dinov2_tcn_tune checkpoint, kept frozen.
- dinov2_cervix: a temporal CNN over frozen DINOv2 features of whole frames,
  where patch tokens are also averaged over a frozen cervix segmentation, and a
  frame-wise ROI head reads the cervix mask statistics. Trained here.
- roi_branch (ROI only): a finetuned DINOv2 copy on letterboxed whole frames
  that also reads the mask statistics. Trained here.
All candidates use the dinov2_tcn checkpoint's development split; the test set
is read only with --final-test.
"""

import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Subset
from torchvision.transforms import v2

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
)
from experiments.thresholds import set_validation_thresholds, tune_thresholds
from experiments.video_tcn.training import build_loss, configure_workers
from methods.dinov2_cervix import CervixDINOv2Encoder, DINOv2CervixMethod
from methods.dinov2_cervix.model import MASK_STATISTICS, mask_statistics_of
from methods.dinov2_roi import DINOv2ROIPipeline, ROIMethod
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod
from methods.per_label import PerLabelPipeline
from methods.video_tcn.pipeline import VideoPipeline
from testing import evaluate


TCN_CHECKPOINT = Path(
    "results/experiments/dinov2_tcn_tune/20261130T050851901444Z/best_dinov2_tcn.pt"
)
SEGMENTATION_WEIGHTS = Path("results/models/cervix_segmentation/resnet34_best_model.pth")
# Cervix temporal model: the architecture dinov2_tcn_tune selected.
TEMPORAL_WIDTH = 64
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
DROPOUT = 0.3
TEMPORAL_LEARNING_RATE = 1e-3
TEMPORAL_WEIGHT_DECAY = 1e-4
VIDEO_BATCH_SIZE = 8
T0_LOSS_WEIGHT = 0.3
# ROI branch: dinov2_tcn_roi selected all 12 trainable blocks.
TRAINABLE_BLOCKS = 12
BACKBONE_LEARNING_RATE = 1e-5
HEAD_LEARNING_RATE = 1e-3
ROI_WEIGHT_DECAY = 0.05
FRAME_BATCH_SIZE = 64
MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 8
CLASS_WEIGHT_POWER = 0.5
INITIAL_THRESHOLD = 0.5
CACHE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
SEED = 42
TCN_FEATURE_CACHE = Path("results/features/dinov2")
CERVIX_FEATURE_CACHE = Path("results/features/dinov2_cervix")
IMAGE_CACHE = Path("results/features/letterbox_frames")
EXAMS_FILE = "annotations_exams.csv"
CANDIDATES = {
    "dinov2_tcn": (*TARGET_NAMES, "t0"),
    "dinov2_cervix": (*TARGET_NAMES, "t0"),
    "roi_branch": ("roi",),
}

AUGMENTATION = v2.Compose(
    [
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    ]
)


def run(dataset_config: dict, *, final_test: bool = False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    output_dir = create_run_dir("dinov2_best_per_label")
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            **{name.lower(): value for name, value in globals().items() if name.isupper()},
        },
    )
    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    splits_path = check_checkpoint_split(dataset, TCN_CHECKPOINT)
    for path in (splits_path, TCN_CHECKPOINT):
        shutil.copyfile(path, output_dir / path.name)
    train_cases = set(case_ids(load_split(dataset, splits_path, "train")))
    validation = load_split(dataset, splits_path, "validation")
    validation_cases = set(case_ids(validation))

    torch.manual_seed(SEED)
    cervix_method = DINOv2CervixMethod(
        width=TEMPORAL_WIDTH,
        dilations=DILATIONS,
        dropout=DROPOUT,
        threshold=INITIAL_THRESHOLD,
        device=device,
    )
    roi_method = ROIMethod(
        trainable_blocks=TRAINABLE_BLOCKS,
        extra_features=len(MASK_STATISTICS),
        threshold=INITIAL_THRESHOLD,
        device=device,
        augmentation=AUGMENTATION,
    )
    sources = build_sources(
        cervix_method,
        roi_method,
        tcn_checkpoint=TCN_CHECKPOINT,
        device=device,
        num_workers=num_workers,
    )
    # Only development videos are encoded before explicit final testing.
    _train_cervix(sources["dinov2_cervix"], dataset, train_cases, validation_cases, output_dir)
    torch.manual_seed(SEED)
    _train_roi(sources["roi_branch"], dataset, train_cases, validation_cases, output_dir)

    selection = _select(sources, validation, output_dir / "candidates")
    save_settings(output_dir / "selection.json", selection)
    print(f"Selected sources: {selection['labels']}, t0: {selection['t0']}", flush=True)
    return evaluate_run(
        PerLabelPipeline(sources, selection["labels"], selection["t0"]),
        dataset,
        validation,
        output_dir=output_dir,
        final_test=final_test,
    )


def build_sources(cervix_method, roi_method, *, tcn_checkpoint, device, num_workers):
    """Return the candidate pipelines; the ROI branch reuses the cervix features."""
    cervix_encoder = CervixDINOv2Encoder(SEGMENTATION_WEIGHTS)
    return {
        "dinov2_tcn": VideoPipeline(
            DINOv2TCNMethod.from_checkpoint(tcn_checkpoint, device=device),
            encoder=DINOv2Encoder(),
            cache_dir=TCN_FEATURE_CACHE,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
        ),
        "dinov2_cervix": VideoPipeline(
            cervix_method,
            encoder=cervix_encoder,
            cache_dir=CERVIX_FEATURE_CACHE,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
        ),
        # Predicts with the cervix model, then replaces its ROI column.
        "roi_branch": DINOv2ROIPipeline(
            cervix_method,
            roi_method,
            encoder=cervix_encoder,
            feature_cache_dir=CERVIX_FEATURE_CACHE,
            image_cache_dir=IMAGE_CACHE,
            batch_size=CACHE_BATCH_SIZE,
            num_workers=num_workers,
            extra_inputs=mask_statistics_of,
        ),
    }


def _train_cervix(pipeline, dataset, train_cases, validation_cases, output_dir: Path):
    method = pipeline.method
    features = pipeline.transform(dataset.train)

    def videos(cases):
        return Subset(
            features, [i for i, video in enumerate(features.samples) if video.case_id in cases]
        )

    train_set, validation_set = videos(train_cases), videos(validation_cases)
    method.fit(
        pipeline.loader(train_set, batch_size=VIDEO_BATCH_SIZE, shuffle=True),
        pipeline.loader(validation_set, batch_size=VIDEO_BATCH_SIZE, shuffle=False),
        optimizer=torch.optim.Adam(
            method.model.parameters(),
            lr=TEMPORAL_LEARNING_RATE,
            weight_decay=TEMPORAL_WEIGHT_DECAY,
        ),
        criterion=build_loss(
            train_set, class_weight_power=CLASS_WEIGHT_POWER, t0_weight=T0_LOSS_WEIGHT
        ),
        num_epochs=MAX_EPOCHS,
        checkpoint_path=output_dir / "best_dinov2_cervix.pt",
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
    )
    tune_thresholds(method, validation_set, input_key="features")
    method.save(output_dir / "best_dinov2_cervix.pt")


def _train_roi(pipeline, dataset, train_cases, validation_cases, output_dir: Path):
    method = pipeline.roi_method
    features = pipeline.features.transform(dataset.train)
    train_loader = pipeline.frame_loader(
        features, train_cases, batch_size=FRAME_BATCH_SIZE, shuffle=True
    )
    targets = torch.cat([target for *_, target in train_loader.dataset])
    positive_weight = (len(targets) - targets.sum()).clamp(min=1) / targets.sum().clamp(min=1)

    model = method.model
    method.fit(
        train_loader,
        pipeline.frame_loader(features, validation_cases, batch_size=FRAME_BATCH_SIZE),
        optimizer=torch.optim.AdamW(
            [
                {"params": model.head.parameters(), "lr": HEAD_LEARNING_RATE},
                {
                    "params": [p for p in model.backbone.parameters() if p.requires_grad],
                    "lr": BACKBONE_LEARNING_RATE,
                },
            ],
            weight_decay=ROI_WEIGHT_DECAY,
        ),
        criterion=nn.BCEWithLogitsLoss(
            pos_weight=positive_weight.pow(CLASS_WEIGHT_POWER).view(1)
        ),
        num_epochs=MAX_EPOCHS,
        checkpoint_path=output_dir / "best_roi.pt",
        early_stopping_patience=EARLY_STOPPING_PATIENCE,
    )

    roi = TARGET_NAMES.index("roi")
    videos = pipeline.video_loader(features, validation_cases)
    set_validation_thresholds(
        method,
        np.concatenate([video["target"][:, roi : roi + 1] for video in videos]),
        np.concatenate(
            [method.predict(video["images"], video["extra"]).scores for video in videos]
        ),
    )
    method.save(output_dir / "best_roi.pt")


def _select(sources: dict, validation, output_dir: Path) -> dict:
    """Pick each label's source by validation F1 and t0's by mean frame error."""
    scores = {}
    for name, outputs in CANDIDATES.items():
        result = evaluate(
            sources[name],
            validation,
            output_dir=output_dir / name,
            split_name=f"development/fitted validation ({name})",
        )
        scores[name] = {row["defect"]: row["f1_score"] for row in result.metrics}
        if "t0" in outputs:
            scores[name]["t0_error"] = result.t0_metrics["mae_frames"]

    def candidates(output):
        return [name for name, outputs in CANDIDATES.items() if output in outputs]

    labels = {
        label: max(candidates(label), key=lambda name: scores[name][label])
        for label in TARGET_NAMES
    }
    t0 = min(candidates("t0"), key=lambda name: scores[name]["t0_error"])
    return {"labels": labels, "t0": t0, "validation": scores}
