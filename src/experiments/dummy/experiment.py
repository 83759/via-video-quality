"""Untrained infrastructure smoke check using development cases only."""

import torch

from experiments.common import create_run_dir, load_dataset
from methods.dummy.method import DummyMethod
from methods.frame_pipeline import FramePipeline
from testing import evaluate


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
SEED = 42
PREDICTION_THRESHOLD = 0.5


def run(dataset_config: dict):
    torch.manual_seed(SEED)
    method = DummyMethod(
        image_size=IMAGE_SIZE,
        threshold=PREDICTION_THRESHOLD,
        device=torch.device("cpu"),
    )
    dataset = load_dataset(dataset_config)
    print("Dummy experiment: untrained model", flush=True)
    return evaluate(
        FramePipeline(method, batch_size=BATCH_SIZE, num_workers=0),
        dataset.train,
        output_dir=create_run_dir("dummy"),
        split_name="development smoke check",
    )
