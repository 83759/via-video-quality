"""Compare label-specific branches using the baseline CNN training recipe."""

import torch

from experiments.cnn import experiment as baseline
from methods.branched_cnn import BranchedCNNMethod


def build_method(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return BranchedCNNMethod(
        image_size=baseline.IMAGE_SIZE,
        threshold=baseline.PREDICTION_THRESHOLD,
        dropout=baseline.DROPOUT,
        device=device,
    )


def run(dataset_config: dict):
    # Keep splits and training settings identical so only the architecture changes.
    return baseline.run(
        dataset_config,
        method_factory=build_method,
        experiment_name="branched_cnn",
    )
