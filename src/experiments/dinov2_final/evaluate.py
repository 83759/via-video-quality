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
from experiments.dinov2_final.experiment import (
    EXAMS_FILE,
    MAX_DATA_WORKERS,
    _benchmark_pipeline,
    build_sources,
)
from experiments.video_tcn.training import configure_workers
from methods.dinov2_cervix import DINOv2CervixMethod
from methods.dinov2_cervix.model import MASK_STATISTICS
from methods.dinov2_final import SequentialQualityMethod, T0EventMethod
from methods.dinov2_roi import ROIMethod
from methods.dinov2_tcn import DINOv2TCNMethod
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

    use_cervix = bool(selection.get("use_cervix", False))
    quality_method = DINOv2TCNMethod.from_checkpoint(
        run_dir / "best_quality_tcn.pt", device=device
    )
    roi_method = ROIMethod(
        extra_features=len(MASK_STATISTICS) if use_cervix else 0,
        device=device,
    )
    roi_method.load(run_dir / "best_roi.pt")
    seq_path = run_dir / "best_quality_seq.pt"
    seq_gated_path = run_dir / "best_quality_seq_gated.pt"
    seq_method = (
        SequentialQualityMethod.from_checkpoint(seq_path, device=device)
        if seq_path.is_file()
        else None
    )
    seq_gated_method = (
        SequentialQualityMethod.from_checkpoint(seq_gated_path, device=device)
        if seq_gated_path.is_file()
        else None
    )
    t0_loc_path = run_dir / "best_t0_loc.pt"
    t0_loc_method = (
        DINOv2TCNMethod.from_checkpoint(t0_loc_path, device=device)
        if t0_loc_path.is_file()
        else None
    )
    t0_method = T0EventMethod.from_checkpoint(
        run_dir / "best_t0_event.pt", device=device
    )
    cervix_path = run_dir / "best_cervix_tcn.pt"
    cervix_method = (
        DINOv2CervixMethod.from_checkpoint(cervix_path, device=device)
        if use_cervix and cervix_path.is_file()
        else None
    )

    sources = build_sources(
        quality_method=quality_method,
        roi_method=roi_method,
        t0_loc_method=t0_loc_method,
        seq_method=seq_method,
        seq_gated_method=seq_gated_method,
        t0_method=t0_method,
        cervix_method=cervix_method,
        use_cervix=use_cervix,
        device=device,
        num_workers=num_workers,
    )

    output_dir = create_run_dir("dinov2_final_evaluate")
    save_settings(
        output_dir / "settings.json",
        {"checkpoint": checkpoint_path, "final_test": final_test, "selection": selection},
    )
    pipeline = PerLabelPipeline(
        sources,
        selection["labels"],
        selection["t0"],
        t0_presence_source="t0_event",
    )
    result = test(pipeline, dataset, output_dir=output_dir / "test")
    timing = _benchmark_pipeline(
        pipeline,
        selection=selection,
        methods={
            "quality_method": quality_method,
            "roi_method": roi_method,
            "t0_loc_method": t0_loc_method,
            "seq_method": seq_method,
            "seq_gated_method": seq_gated_method,
            "t0_method": t0_method,
            "cervix_method": cervix_method,
        },
        benchmark_split=dataset.test,
        device=device,
        num_workers=num_workers,
    )
    save_settings(output_dir / "timing.json", timing)
    print(f"Single-video latency benchmark: {timing}", flush=True)
    return result
