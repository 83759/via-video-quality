"""Final-test a fitted dinov2_final run without retraining."""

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
from experiments.dinov2_final import settings, sources
from experiments.video_tcn.training import configure_workers
from methods.dinov2_final import T0EventMethod
from methods.dinov2_tcn import DINOv2TCNMethod
from testing import test


def run(dataset_config: dict, checkpoint_path: Path, *, final_test: bool = False):
    require_final_test(final_test)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = configure_workers(device, max_workers=settings.MAX_DATA_WORKERS)
    checkpoint_path = Path(checkpoint_path)
    run_dir = checkpoint_path.parent
    saved_selection = json.loads((run_dir / "selection.json").read_text())
    # Runs fitted before the sources were fixed saved a validation-chosen
    # selection; evaluate them as the final model.
    selection = sources.final_selection(saved_selection)

    dataset = load_dataset(dataset_config, exams_file=settings.EXAMS_FILE)
    check_checkpoint_split(dataset, checkpoint_path)

    sources.require_no_segmentation(selection.get("use_cervix", False))
    methods = sources.load_quality_methods(run_dir, device=device)
    location = run_dir / "best_t0_loc.pt"
    if location.is_file():
        methods["t0_loc"] = DINOv2TCNMethod.from_checkpoint(location, device=device)
    methods["t0_event"] = T0EventMethod.from_checkpoint(
        run_dir / "best_t0_event.pt", device=device
    )
    pipelines = sources.build_sources(
        methods, encoder=sources.DINOv2Encoder(), num_workers=num_workers
    )

    output_dir = create_run_dir("dinov2_final_evaluate")
    save_settings(
        output_dir / "settings.json",
        {
            "checkpoint": checkpoint_path,
            "final_test": final_test,
            "selection": selection,
            "saved_selection": saved_selection,
        },
    )
    pipeline = sources.final_pipeline(pipelines, selection)
    result = test(pipeline, dataset, output_dir=output_dir / "test")
    sources.save_timing(
        pipeline,
        dataset.test,
        selection=selection,
        methods=methods,
        num_workers=num_workers,
        output_dir=output_dir,
    )
    return result
