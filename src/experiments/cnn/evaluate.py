"""Evaluate a CNN checkpoint on the dataset's shared test cases."""

from pathlib import Path

from experiments.cnn.experiment import build_method
from experiments.common import (
    check_checkpoint_split,
    create_run_dir,
    load_dataset,
    save_settings,
)
from methods.frame_pipeline import FramePipeline
from testing import test


CHECKPOINT = Path("best_cnn.pt")
BATCH_SIZE = 64
NUM_WORKERS = 0


def run(dataset_config: dict, checkpoint_path: Path = CHECKPOINT):
    method = build_method()
    method.load(checkpoint_path)
    dataset = load_dataset(dataset_config)
    check_checkpoint_split(dataset, checkpoint_path)
    output_dir = create_run_dir("cnn_evaluate")
    save_settings(output_dir / "settings.json", {"checkpoint": checkpoint_path})
    return test(
        FramePipeline(method, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS),
        dataset,
        output_dir=output_dir,
    )
