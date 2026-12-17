"""Train the baselines on one development split, for comparison with dinov2_final.

Run once for the shared validation split ("holdout") and once per fold
("fold1" to "fold5"), the same splits as dinov2_final_cv. Each baseline is
trained on the split's training videos and saves its predictions on the
split's validation videos:

- simple_cnn and branched_cnn: CNNs trained from scratch on single frames,
  with the settings of the cnn and branched_cnn experiments;
- resnet_tcn: frozen ImageNet ResNet-18 features with the same temporal CNN
  and training as dinov2_final's quality TCN.

The DINOv2 + TCN baseline is dinov2_final's quality TCN alone, scored by
dinov2_final_cv. Only development videos are read.
"""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import ResNet18_Weights

from experiments.common import (
    create_run_dir,
    development_validation_cases,
    load_dataset,
    positive_weights,
    save_settings,
    save_splits,
    split_by_cases,
    targets,
)
from experiments.thresholds import tune_thresholds
from experiments.video_tcn.training import build_loss, configure_workers
from methods.branched_cnn import BranchedCNNMethod
from methods.cnn import CNNMethod
from methods.frame_pipeline import CachedFramePipeline, FrameInputs, ResizedFrames
from methods.video_tcn import ResNet18Encoder, VideoTCNMethod
from methods.video_tcn.features import extract_video_features
from methods.video_tcn.pipeline import VideoPipeline
from testing import evaluate

N_FOLDS = 5
TRAIN_RATIO = 0.8
SEED = 42
EXAMS_FILE = "annotations_exams.csv"
MAX_DATA_WORKERS = 8
CLASS_WEIGHT_POWER = 0.5
INITIAL_THRESHOLD = 0.5

# CNN settings of the cnn and branched_cnn experiments.
CNN_IMAGE_SIZE = (224, 224)
CNN_BATCH_SIZE = 64
CNN_LEARNING_RATE = 1e-3
CNN_WEIGHT_DECAY = 1e-4
CNN_DROPOUT = 0.5
CNN_EPOCHS = {"simple_cnn": 5, "branched_cnn": 20}
FRAME_CACHE = Path("results/features/resized_frames")

# The temporal CNN and training of dinov2_final's selected quality TCN.
TCN_WIDTH = 64
TCN_KERNEL_SIZE = 3
TCN_DILATIONS = (1, 2, 4, 8, 16, 32, 64)
TCN_DROPOUT = 0.3
TCN_LEARNING_RATE = 1e-3
TCN_WEIGHT_DECAY = 1e-4
TCN_T0_WEIGHT = 0.3
TCN_EPOCHS = 35
TCN_PATIENCE = 8
VIDEO_BATCH_SIZE = 8
FEATURE_BATCH_SIZE = 32
RESNET_CACHE = Path("results/features/resnet18")


def run(dataset_config: dict, *, split: str, final_test: bool = False):
    if final_test:
        raise ValueError("The model comparison uses development videos only")
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    output_dir = create_run_dir("model_comparison")

    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    validation_cases = development_validation_cases(
        dataset, split, train_ratio=TRAIN_RATIO, seed=SEED, n_folds=N_FOLDS
    )
    train_frames, validation_frames = split_by_cases(dataset.train, validation_cases)
    save_splits(
        output_dir / "splits.csv", train=train_frames, validation=validation_frames
    )
    save_settings(
        output_dir / "settings.json",
        {"split": split, "n_folds": N_FOLDS, "seed": SEED, "cnn_epochs": CNN_EPOCHS},
    )

    _run_resnet_tcn(
        dataset,
        validation_cases,
        validation_frames,
        device=device,
        num_workers=num_workers,
        output_dir=output_dir / "resnet_tcn",
    )

    frames = ResizedFrames(CNN_IMAGE_SIZE)
    images = extract_video_features(
        frames,
        FrameInputs(dataset.train, frames.preprocess),
        cache_dir=FRAME_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
        device=device,
    )
    for name, method_class in (
        ("simple_cnn", CNNMethod),
        ("branched_cnn", BranchedCNNMethod),
    ):
        torch.manual_seed(SEED)
        method = method_class(
            image_size=CNN_IMAGE_SIZE,
            threshold=INITIAL_THRESHOLD,
            dropout=CNN_DROPOUT,
            device=device,
        )
        _run_cnn(
            name,
            method,
            images,
            train_frames,
            validation_frames,
            num_workers=num_workers,
            output_dir=output_dir / name,
        )


def _run_cnn(
    name,
    method,
    images,
    train_frames,
    validation_frames,
    *,
    num_workers,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = CachedFramePipeline(
        method, images, batch_size=CNN_BATCH_SIZE, num_workers=num_workers
    )
    weights = positive_weights(targets(train_frames), power=CLASS_WEIGHT_POWER)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    validation_loader = pipeline.loader(validation_frames)
    history = method.fit(
        pipeline.loader(train_frames, shuffle=True),
        validation_loader,
        optimizer=torch.optim.Adam(
            method.model.parameters(),
            lr=CNN_LEARNING_RATE,
            weight_decay=CNN_WEIGHT_DECAY,
        ),
        criterion=criterion,
        num_epochs=CNN_EPOCHS[name],
        checkpoint_path=output_dir / "best.pt",
    )
    save_settings(output_dir / "history.json", history)
    save_settings(
        output_dir / "thresholds.json", tune_thresholds(method, validation_loader)
    )
    evaluate(
        pipeline,
        validation_frames,
        output_dir=output_dir,
        split_name=name,
        make_plots=False,
    )


def _run_resnet_tcn(
    dataset,
    validation_cases,
    validation_frames,
    *,
    device,
    num_workers,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    method = VideoTCNMethod(
        width=TCN_WIDTH,
        dilations=TCN_DILATIONS,
        dropout=TCN_DROPOUT,
        kernel_size=TCN_KERNEL_SIZE,
        threshold=INITIAL_THRESHOLD,
        device=device,
    )
    pipeline = VideoPipeline(
        method,
        encoder=ResNet18Encoder(ResNet18_Weights.IMAGENET1K_V1),
        cache_dir=RESNET_CACHE,
        batch_size=FEATURE_BATCH_SIZE,
        num_workers=num_workers,
    )
    features = pipeline.transform(dataset.train)
    train_set, validation_set = split_by_cases(features.train, validation_cases)
    history = method.fit(
        pipeline.loader(train_set, batch_size=VIDEO_BATCH_SIZE, shuffle=True),
        pipeline.loader(validation_set, batch_size=VIDEO_BATCH_SIZE, shuffle=False),
        optimizer=torch.optim.Adam(
            method.model.parameters(),
            lr=TCN_LEARNING_RATE,
            weight_decay=TCN_WEIGHT_DECAY,
        ),
        criterion=build_loss(
            train_set, class_weight_power=CLASS_WEIGHT_POWER, t0_weight=TCN_T0_WEIGHT
        ),
        num_epochs=TCN_EPOCHS,
        checkpoint_path=output_dir / "best.pt",
        early_stopping_patience=TCN_PATIENCE,
    )
    save_settings(output_dir / "history.json", history)
    save_settings(
        output_dir / "thresholds.json",
        tune_thresholds(method, validation_set, input_key="features"),
    )
    evaluate(
        pipeline,
        validation_frames,
        output_dir=output_dir,
        split_name="resnet_tcn",
        make_plots=False,
    )
