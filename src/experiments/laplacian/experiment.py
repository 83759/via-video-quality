"""Fixed-threshold Laplacian experiment on the shared test set."""

from experiments.common import (
    create_run_dir,
    load_dataset,
    require_final_test,
    save_settings,
)
from methods.laplacian.method import LaplacianMethod
from methods.frame_pipeline import FramePipeline
from testing import test


IMAGE_SIZE = (224, 224)
BLUR_THRESHOLD = 100.0
BATCH_SIZE = 64
NUM_WORKERS = 0
PROGRESS_INTERVAL = 100


def run(dataset_config: dict, *, final_test: bool = False):
    require_final_test(final_test)
    method = LaplacianMethod(image_size=IMAGE_SIZE, threshold=BLUR_THRESHOLD)
    print("Loading annotated frames...", flush=True)
    dataset = load_dataset(dataset_config)
    output_dir = create_run_dir("laplacian")
    save_settings(
        output_dir / "settings.json",
        {
            "image_size": IMAGE_SIZE,
            "threshold": BLUR_THRESHOLD,
            "final_test": final_test,
        },
    )
    return test(
        FramePipeline(
            method,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            progress_interval=PROGRESS_INTERVAL,
        ),
        dataset,
        output_dir=output_dir / "test",
    )
