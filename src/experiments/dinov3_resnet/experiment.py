"""DINOv3 temporal CNN for quality labels, and a finetuned ResNet for ROI and t0.

Blurry, reflections, blood, and occlusion come from a temporal CNN over frozen,
cached DINOv3 ViT-S/16 CLS features. ROI and t0 come from an ImageNet ResNet-18
finetuned on whole, uncropped frames, with t0 as a softmax over each video's
frames. The branches share no parameters; each searches one setting and keeps
the candidate with the lowest validation loss.
"""

import csv
from pathlib import Path

import torch

from experiments.common import (
    case_ids,
    create_run_dir,
    evaluate_run,
    evaluation_settings,
    load_dataset,
    load_split,
    save_settings,
    save_splits,
)
from experiments.dinov3_resnet.loss import (
    FrameROIT0Loss,
    MaskedQualityLoss,
    positive_weights,
    training_targets,
)
from experiments.thresholds import tune_thresholds
from experiments.video_tcn.training import configure_workers, split_development_videos
from methods.dinov3_resnet import (
    DINOv3Encoder,
    DINOv3ResNetPipeline,
    FrameROIT0Method,
    TemporalQualityMethod,
)


# Temporal branch: the kernel size is searched.
KERNEL_SIZES = (3, 5, 7, 9)
TEMPORAL_WIDTH = 128
TEMPORAL_DROPOUT = 0.5
TEMPORAL_LEARNING_RATE = 3e-4
TEMPORAL_WEIGHT_DECAY = 1e-2
DILATIONS = (1, 2, 4, 8, 16, 32, 64)
TEMPORAL_MAX_EPOCHS = 25
TEMPORAL_VIDEOS_PER_STEP = 8

# Frame branch: the pretrained layers' learning rate is searched.
BACKBONE_LEARNING_RATES = (1e-5, 3e-5, 1e-4)
HEAD_LEARNING_RATE = 1e-3
FRAME_WEIGHT_DECAY = 1e-4
FRAME_MAX_EPOCHS = 20
FRAME_VIDEOS_PER_STEP = 4
FRAME_AUGMENTATION = True
T0_LOSS_WEIGHT = 0.3

EARLY_STOPPING_PATIENCE = 5
CLASS_WEIGHT_POWER = 0.5
INITIAL_THRESHOLD = 0.5
CACHE_BATCH_SIZE = 32
MAX_DATA_WORKERS = 8
TRAIN_RATIO = 0.8
SEED = 42
FEATURE_CACHE = Path("results/features/dinov3")
IMAGE_CACHE = Path("results/features/resnet18_frames")
EXAMS_FILE = "annotations_exams.csv"


def run(dataset_config: dict, *, final_test: bool = False):
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)

    output_dir = create_run_dir("dinov3_resnet")
    save_settings(
        output_dir / "settings.json",
        {**evaluation_settings(final_test), **_constants()},
    )
    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    if not dataset.exams_file.is_file():
        raise FileNotFoundError(f"Exam annotations not found: {dataset.exams_file}")

    pipeline = DINOv3ResNetPipeline(
        _temporal_method(KERNEL_SIZES[0], device),
        _frame_method(device),
        encoder=DINOv3Encoder(),
        feature_cache_dir=FEATURE_CACHE,
        image_cache_dir=IMAGE_CACHE,
        batch_size=CACHE_BATCH_SIZE,
        num_workers=num_workers,
    )

    # Only development videos are encoded before explicit final testing.
    features = pipeline.features.transform(dataset.train)
    train_set, validation_set = split_development_videos(
        features, train_ratio=TRAIN_RATIO, seed=SEED
    )
    save_splits(
        output_dir / "splits.csv",
        train=train_set,
        validation=validation_set,
        test=dataset.test,
    )
    validation_frames = load_split(dataset, output_dir / "splits.csv", "validation")
    train_cases = set(case_ids(train_set))
    validation_cases = set(case_ids(validation_set))

    pipeline.frame_method = _select(
        "backbone_learning_rate",
        BACKBONE_LEARNING_RATES,
        make_method=lambda learning_rate: _frame_method(device),
        make_optimizer=_frame_optimizer,
        make_criterion=lambda method: FrameROIT0Loss(
            roi_positive_weight=_positive_weights(train_set, method),
            t0_weight=T0_LOSS_WEIGHT,
        ),
        loaders=(
            pipeline.image_loader(
                features, train_cases, batch_size=FRAME_VIDEOS_PER_STEP, shuffle=True
            ),
            pipeline.image_loader(
                features, validation_cases, batch_size=FRAME_VIDEOS_PER_STEP
            ),
        ),
        max_epochs=FRAME_MAX_EPOCHS,
        output_dir=output_dir / "frame_trials",
    )
    pipeline.temporal_method = _select(
        "kernel_size",
        KERNEL_SIZES,
        make_method=lambda kernel_size: _temporal_method(kernel_size, device),
        make_optimizer=lambda method, kernel_size: torch.optim.Adam(
            method.model.parameters(),
            lr=TEMPORAL_LEARNING_RATE,
            weight_decay=TEMPORAL_WEIGHT_DECAY,
        ),
        make_criterion=lambda method: MaskedQualityLoss(
            positive_weights=_positive_weights(train_set, method)
        ),
        loaders=(
            pipeline.features.loader(
                train_set, batch_size=TEMPORAL_VIDEOS_PER_STEP, shuffle=True
            ),
            pipeline.features.loader(
                validation_set, batch_size=TEMPORAL_VIDEOS_PER_STEP
            ),
        ),
        max_epochs=TEMPORAL_MAX_EPOCHS,
        output_dir=output_dir / "temporal_trials",
    )

    thresholds = {
        **tune_thresholds(
            pipeline.frame_method,
            pipeline.image_loader(features, validation_cases),
            input_key="images",
        ),
        **tune_thresholds(
            pipeline.temporal_method,
            validation_set,
            input_key="features",
        ),
    }
    pipeline.frame_method.save(output_dir / "best_frame_resnet.pt")
    pipeline.temporal_method.save(output_dir / "best_temporal.pt")
    save_settings(output_dir / "thresholds.json", thresholds)

    return evaluate_run(
        pipeline,
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )


def _select(
    name: str,
    candidates,
    *,
    make_method,
    make_optimizer,
    make_criterion,
    loaders,
    max_epochs: int,
    output_dir: Path,
):
    """Train each candidate and return the one with the lowest validation loss."""
    trials = []
    methods = []
    for candidate in candidates:
        print(f"Training {name}={candidate:g}", flush=True)
        torch.manual_seed(SEED)
        method = make_method(candidate)
        history = method.fit(
            *loaders,
            optimizer=make_optimizer(method, candidate),
            criterion=make_criterion(method),
            num_epochs=max_epochs,
            checkpoint_path=output_dir / f"{name}_{candidate:g}.pt",
            early_stopping_patience=EARLY_STOPPING_PATIENCE,
        )

        best_epoch = history["best_epoch"]
        validation_losses = {
            key: values[best_epoch - 1]
            for key, values in history.items()
            if key.startswith("validation_")
        }
        trials.append(
            {
                name: candidate,
                "best_epoch": best_epoch,
                "epochs_run": len(history["train_loss"]),
                **validation_losses,
            }
        )
        methods.append(method)

    best = min(range(len(trials)), key=lambda i: trials[i]["validation_loss"])
    for index, trial in enumerate(trials):
        trial["selected"] = index == best
    _save_trials(trials, output_dir / "trials.csv")
    print(f"Selected {name}={candidates[best]:g}", flush=True)
    return methods[best]


def _temporal_method(kernel_size: int, device: torch.device) -> TemporalQualityMethod:
    return TemporalQualityMethod(
        width=TEMPORAL_WIDTH,
        kernel_size=kernel_size,
        dilations=DILATIONS,
        dropout=TEMPORAL_DROPOUT,
        threshold=INITIAL_THRESHOLD,
        device=device,
    )


def _frame_method(device: torch.device) -> FrameROIT0Method:
    return FrameROIT0Method(
        pretrained=True,
        threshold=INITIAL_THRESHOLD,
        device=device,
        augment=FRAME_AUGMENTATION,
    )


def _frame_optimizer(method: FrameROIT0Method, backbone_learning_rate: float):
    """Train the new output layer faster than the pretrained layers."""
    head_parameters = list(method.model.backbone.fc.parameters())
    backbone_parameters = [
        parameter
        for parameter in method.model.parameters()
        if all(parameter is not head for head in head_parameters)
    ]
    return torch.optim.Adam(
        [
            {"params": backbone_parameters, "lr": backbone_learning_rate},
            {"params": head_parameters, "lr": HEAD_LEARNING_RATE},
        ],
        weight_decay=FRAME_WEIGHT_DECAY,
    )


def _positive_weights(train_set, method) -> torch.Tensor:
    targets = training_targets(train_set, method.target_indices)
    return positive_weights(targets, power=CLASS_WEIGHT_POWER)


def _save_trials(trials: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)


def _constants() -> dict:
    """Record this experiment's parameter values in the run settings."""
    return {name.lower(): value for name, value in globals().items() if name.isupper()}
