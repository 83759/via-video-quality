"""CNN experiment with square-root class weights and L2 regularization."""

import os

import torch
from torch import nn
from torch.utils.data import DataLoader

from experiments.common import (
    create_run_dir,
    load_dataset,
    save_settings,
    save_splits,
    split_cases,
    targets,
)
from experiments.thresholds import tune_thresholds
from methods.cnn import CNNMethod
from testing import test


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 64
MAX_DATA_WORKERS = 8
NUM_EPOCHS = 5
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
    return CNNMethod(
        image_size=IMAGE_SIZE,
        threshold=PREDICTION_THRESHOLD,
        dropout=DROPOUT,
        device=device,
    )


def run(dataset_config: dict, *, method_factory=None, experiment_name="cnn"):
    torch.manual_seed(SEED)
    if method_factory is None:
        method_factory = build_method
    method = method_factory()
    device = method.device
    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    if device.type == "cuda":
        num_workers = min(cpus, MAX_DATA_WORKERS)
    else:
        num_workers = min(max(cpus // 2, 1), MAX_DATA_WORKERS)
        torch.set_num_threads(max(cpus - num_workers, 1))
    print(f"Device: {device}; data workers: {num_workers}", flush=True)

    dataset = load_dataset(dataset_config, method.preprocess)
    train_set, validation_set = split_cases(
        dataset.train, train_ratio=TRAIN_RATIO, seed=SEED
    )
    output_dir = create_run_dir(experiment_name)
    save_splits(
        output_dir / "splits.csv",
        train=train_set,
        validation=validation_set,
        test=dataset.test,
    )
    save_settings(
        output_dir / "settings.json",
        {
            "method": type(method).__name__,
            "parameter_count": sum(p.numel() for p in method.model.parameters()),
            "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE,
            "num_epochs": NUM_EPOCHS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "class_weight_power": CLASS_WEIGHT_POWER,
            "dropout": DROPOUT,
            "initial_threshold": PREDICTION_THRESHOLD,
            "threshold_selection": "per_label_validation_f1",
            "train_ratio": TRAIN_RATIO,
            "seed": SEED,
        },
    )

    train_targets = targets(train_set)
    positive = train_targets.sum(dim=0).clamp(min=1)
    negative = (len(train_targets) - train_targets.sum(dim=0)).clamp(min=1)
    weights = (negative / positive).pow(CLASS_WEIGHT_POWER)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    optimizer = torch.optim.Adam(
        method.model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    loader_options = {
        "batch_size": BATCH_SIZE,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_options)
    validation_loader = DataLoader(validation_set, shuffle=False, **loader_options)
    history = method.fit(
        train_loader,
        validation_loader,
        optimizer=optimizer,
        criterion=criterion,
        num_epochs=NUM_EPOCHS,
        checkpoint_path=output_dir / "best_cnn.pt",
    )
    del train_loader
    threshold_selection = tune_thresholds(method, validation_loader)
    # Release persistent workers before testing starts its own loader.
    del validation_loader
    method.save(output_dir / "best_cnn.pt")
    save_settings(output_dir / "thresholds.json", threshold_selection)
    save_settings(output_dir / "history.json", history)
    result = test(
        method,
        dataset,
        output_dir=output_dir / "test",
        batch_size=BATCH_SIZE,
        num_workers=num_workers,
    )
    return method, history, result
