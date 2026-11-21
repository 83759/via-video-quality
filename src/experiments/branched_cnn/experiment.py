"""Branched CNN experiment settings and architecture selection."""

import torch

from experiments.cnn_training import TrainingSettings, run_training
from methods.branched_cnn import BranchedCNNMethod


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 64
MAX_DATA_WORKERS = 8
NUM_EPOCHS = 20
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CLASS_WEIGHT_POWER = 0.5
DROPOUT = 0.5
PREDICTION_THRESHOLD = 0.5
TRAIN_RATIO = 0.8
SEED = 42


def build_method(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return BranchedCNNMethod(
        image_size=IMAGE_SIZE,
        threshold=PREDICTION_THRESHOLD,
        dropout=DROPOUT,
        device=device,
    )


def run(dataset_config: dict, *, final_test: bool = False):
    return run_training(
        dataset_config,
        method_factory=build_method,
        experiment_name="branched_cnn",
        final_test=final_test,
        settings=TrainingSettings(
            batch_size=BATCH_SIZE,
            max_data_workers=MAX_DATA_WORKERS,
            num_epochs=NUM_EPOCHS,
            learning_rate=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            class_weight_power=CLASS_WEIGHT_POWER,
            dropout=DROPOUT,
            train_ratio=TRAIN_RATIO,
            seed=SEED,
        ),
    )
