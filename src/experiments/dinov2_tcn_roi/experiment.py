"""Frozen dinov2_tcn for all other outputs, plus a trained ROI-only DINOv2 branch.

--checkpoint names a fitted dinov2_tcn or dinov2_tcn_tune checkpoint. It stays
frozen and supplies blurry, reflections, blood, occlusion, and t0. The ROI
branch is a DINOv2 ViT-S/14 copy finetuned on whole, letterboxed frames with
augmentation. The number of trainable final blocks is chosen by ROI validation
loss on the checkpoint run's own development split.
"""

import shutil
from pathlib import Path

import torch
from torchvision.transforms import v2

from experiments.common import (
    case_ids,
    check_checkpoint_split,
    create_run_dir,
    evaluate_run,
    evaluation_settings,
    load_split,
    load_video_dataset,
    save_rows,
    save_settings,
)
from experiments.roi_training import roi_loss, roi_optimizer
from experiments.thresholds import tune_thresholds
from experiments.video_tcn.training import configure_workers
from methods.dinov2_roi import DINOv2ROIPipeline, ROIMethod
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod

TRAINABLE_BLOCKS = (0, 2, 4, 12)
BACKBONE_LEARNING_RATE = 1e-5
HEAD_LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.05
FRAME_BATCH_SIZE = 64
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 8
CLASS_WEIGHT_POWER = 0.5
INITIAL_THRESHOLD = 0.5
CACHE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
SEED = 42
FEATURE_CACHE = Path("results/features/dinov2")
IMAGE_CACHE = Path("results/features/letterbox_frames")
EXAMS_FILE = "annotations_exams.csv"

# Applied to each training frame on the device. Mild geometry keeps the frame
# borders, which matter if ROI concerns what is in view.
AUGMENTATION = v2.Compose(
    [
        v2.RandomHorizontalFlip(),
        v2.RandomVerticalFlip(),
        v2.RandomAffine(degrees=15, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
    ]
)


def run(
    dataset_config: dict,
    checkpoint_path: Path | None = None,
    *,
    final_test: bool = False,
):
    if checkpoint_path is None:
        raise ValueError("dinov2_tcn_roi requires --checkpoint for a fitted dinov2_tcn")
    checkpoint_path = Path(checkpoint_path)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)

    output_dir = create_run_dir("dinov2_tcn_roi")
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            "temporal_checkpoint": checkpoint_path,
            **{
                name.lower(): value
                for name, value in globals().items()
                if name.isupper()
            },
        },
    )
    dataset = load_video_dataset(dataset_config, exams_file=EXAMS_FILE)

    # Reuse the temporal run's split so its validation videos stay unseen.
    splits_path = check_checkpoint_split(dataset, checkpoint_path)
    shutil.copyfile(splits_path, output_dir / "splits.csv")
    shutil.copyfile(checkpoint_path, output_dir / "best_dinov2_tcn.pt")
    train_cases = set(case_ids(load_split(dataset, splits_path, "train")))
    validation_frames = load_split(dataset, splits_path, "validation")
    validation_cases = set(case_ids(validation_frames))

    pipeline = DINOv2ROIPipeline(
        DINOv2TCNMethod.from_checkpoint(checkpoint_path, device=device),
        ROIMethod(device=device),
        encoder=DINOv2Encoder(),
        feature_cache_dir=FEATURE_CACHE,
        image_cache_dir=IMAGE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )
    # Only development videos are read before explicit final testing.
    features = pipeline.features.transform(dataset.train)
    train_loader = pipeline.frame_loader(
        features, train_cases, batch_size=FRAME_BATCH_SIZE, shuffle=True
    )
    validation_loader = pipeline.frame_loader(
        features, validation_cases, batch_size=FRAME_BATCH_SIZE
    )
    criterion = roi_loss(train_loader, power=CLASS_WEIGHT_POWER)

    trials = []
    methods = []
    for trainable_blocks in TRAINABLE_BLOCKS:
        print(
            f"Training ROI branch with {trainable_blocks} trainable blocks", flush=True
        )
        torch.manual_seed(SEED)
        method = ROIMethod(
            trainable_blocks=trainable_blocks,
            threshold=INITIAL_THRESHOLD,
            device=device,
            augmentation=AUGMENTATION,
        )
        history = method.fit(
            train_loader,
            validation_loader,
            optimizer=roi_optimizer(
                method,
                head_lr=HEAD_LEARNING_RATE,
                backbone_lr=BACKBONE_LEARNING_RATE,
                weight_decay=WEIGHT_DECAY,
            ),
            criterion=criterion,
            num_epochs=MAX_EPOCHS,
            checkpoint_path=output_dir / "trials" / f"blocks_{trainable_blocks}.pt",
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
        )
        best_epoch = history["best_epoch"]
        trials.append(
            {
                "trainable_blocks": trainable_blocks,
                "best_epoch": best_epoch,
                "epochs_run": len(history["train_loss"]),
                "validation_loss": history["validation_loss"][best_epoch - 1],
            }
        )
        methods.append(method)

    best = min(range(len(trials)), key=lambda i: trials[i]["validation_loss"])
    for index, trial in enumerate(trials):
        trial["selected"] = index == best
    save_rows(output_dir / "trials.csv", trials)
    print(f"Selected {TRAINABLE_BLOCKS[best]} trainable blocks", flush=True)

    pipeline.roi_method = methods[best]
    thresholds = tune_thresholds(
        pipeline.roi_method,
        pipeline.video_loader(features, validation_cases),
        input_key="images",
    )
    pipeline.roi_method.save(output_dir / "best_roi.pt")
    save_settings(output_dir / "thresholds.json", thresholds)

    return evaluate_run(
        pipeline,
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )
