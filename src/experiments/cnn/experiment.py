"""CNN experiment settings and architecture selection."""

from experiments.cnn import architecture
from experiments.cnn_training import TrainingSettings, run_training

IMAGE_SIZE = architecture.IMAGE_SIZE
BATCH_SIZE = 64
MAX_DATA_WORKERS = 8
NUM_EPOCHS = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
CLASS_WEIGHT_POWER = 0.5
DROPOUT = architecture.DROPOUT
PREDICTION_THRESHOLD = architecture.PREDICTION_THRESHOLD
TRAIN_RATIO = 0.8
SEED = 42


def build_method(device=None):
    return architecture.build_method(
        device,
        image_size=IMAGE_SIZE,
        dropout=DROPOUT,
        threshold=PREDICTION_THRESHOLD,
    )


def run(dataset_config: dict, *, final_test: bool = False):
    return run_training(
        dataset_config,
        method_factory=build_method,
        experiment_name="cnn",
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
