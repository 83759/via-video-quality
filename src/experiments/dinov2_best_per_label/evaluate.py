"""Final-test a fitted dinov2_best_per_label run without retraining.

--checkpoint names the run's best_roi.pt; the other models, the split, and the
per-label selection are read from the same run directory.
"""

import json
from pathlib import Path

import torch

from experiments.common import (
    check_checkpoint_split,
    create_run_dir,
    load_dataset,
    require_final_test,
    save_settings,
)
from experiments.dinov2_best_per_label.sources import (
    EXAMS_FILE,
    MAX_DATA_WORKERS,
    build_sources,
)
from experiments.video_tcn.training import configure_workers
from methods.dinov2_cervix import DINOv2CervixMethod
from methods.dinov2_cervix.model import MASK_STATISTICS
from methods.dinov2_roi import ROIMethod
from methods.per_label import PerLabelPipeline
from testing import test


def run(dataset_config: dict, checkpoint_path: Path, *, final_test: bool = False):
    require_final_test(final_test)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=MAX_DATA_WORKERS)
    checkpoint_path = Path(checkpoint_path)
    run_dir = checkpoint_path.parent
    selection = json.loads((run_dir / "selection.json").read_text())

    dataset = load_dataset(dataset_config, exams_file=EXAMS_FILE)
    check_checkpoint_split(dataset, checkpoint_path)
    roi_method = ROIMethod(extra_features=len(MASK_STATISTICS), device=device)
    roi_method.load(checkpoint_path)
    sources = build_sources(
        DINOv2CervixMethod.from_checkpoint(
            run_dir / "best_dinov2_cervix.pt", device=device
        ),
        roi_method,
        device=device,
        num_workers=num_workers,
        tcn_checkpoint=run_dir / "best_dinov2_tcn.pt",
    )

    output_dir = create_run_dir("dinov2_best_per_label_evaluate")
    save_settings(
        output_dir / "settings.json",
        {
            "checkpoint": checkpoint_path,
            "final_test": final_test,
            "selection": selection,
        },
    )
    pipeline = PerLabelPipeline(sources, selection["labels"], selection["t0"])
    return test(pipeline, dataset, output_dir=output_dir / "test")
