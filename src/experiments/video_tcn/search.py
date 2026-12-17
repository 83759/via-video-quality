"""Validation-only trial bookkeeping shared by the temporal CNN searches."""

import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from experiments.common import (
    evaluate_run,
    evaluation_settings,
    save_rows,
    save_settings,
)
from testing import evaluate


def run_search(
    pipeline,
    dataset,
    train_set,
    validation_set,
    validation_frames,
    *,
    candidates,
    run_trial,
    seed: int,
    checkpoint_name: str,
    output_dir: Path,
    final_test: bool,
    rank_by_t0: bool = False,
):
    """Use the same split and seed for every trial. Only the winner can reach test."""
    trials = []
    best_rank = (float("inf"), 0.0, float("inf")) if rank_by_t0 else (float("inf"),)
    for number, candidate in enumerate(candidates, start=1):
        print(f"Trial {number}/{len(candidates)}: {candidate}", flush=True)
        torch.manual_seed(seed)
        trial_dir = output_dir / "trials" / f"{number:02d}"
        trial_dir.mkdir(parents=True)
        shutil.copyfile(output_dir / "splits.csv", trial_dir / "splits.csv")
        save_settings(
            trial_dir / "settings.json",
            {**asdict(candidate), **evaluation_settings(False)},
        )
        metrics = run_trial(
            pipeline,
            train_set,
            validation_set,
            validation_frames,
            candidate=candidate,
            output_dir=trial_dir,
        )
        row = {"trial": trial_dir.name, **asdict(candidate), **metrics}
        trials.append(row)
        save_rows(output_dir / "trials.csv", trials)

        rank = _trial_rank(row, rank_by_t0)
        if rank < best_rank:
            best_rank = rank
            _select_trial(row, trial_dir, output_dir, checkpoint_name, rank_by_t0)

    method = pipeline.method
    pipeline.method = type(method).from_checkpoint(
        output_dir / checkpoint_name, device=method.device
    )
    result = evaluate_run(
        pipeline,
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )
    return pipeline.method, trials, result


def _trial_rank(row: dict, rank_by_t0: bool) -> tuple:
    if rank_by_t0:
        return (
            row["validation_t0_mae_frames"],
            -row["validation_t0_exact_accuracy"],
            abs(row["validation_t0_signed_error_frames"]),
        )
    return (row["validation_loss"],)


def _select_trial(row, trial_dir, output_dir, checkpoint_name, rank_by_t0):
    for filename in (
        checkpoint_name,
        "history.json",
        "loss_curves.png",
        "thresholds.json",
    ):
        shutil.copyfile(trial_dir / filename, output_dir / filename)

    if rank_by_t0:
        criterion = "minimum validation t0 MAE (frames)"
        score = f"t0 MAE {row['validation_t0_mae_frames']:.4f}"
    else:
        criterion = "minimum combined validation loss"
        score = f"validation loss {row['validation_loss']:.4f}"
    save_settings(output_dir / "selection.json", {"criterion": criterion, **row})
    print(
        f"Selected trial {row['trial']}, epoch {row['best_epoch']}, {score}", flush=True
    )


def validation_metrics(
    pipeline, validation_frames, history, output_dir: Path, *, event_metrics
) -> dict:
    """Report losses at the restored epoch and the experiment's t0 diagnostics."""
    validation = evaluate(
        pipeline,
        validation_frames,
        output_dir=output_dir / "validation",
        split_name="development/fitted validation",
        make_plots=False,
    )
    best_index = history["best_epoch"] - 1
    metrics = {
        "best_epoch": history["best_epoch"],
        "epochs_run": len(history["train_loss"]),
        "validation_loss": history["validation_loss"][best_index],
        "validation_quality_loss": history["validation_quality_loss"][best_index],
        "validation_t0_loss": history["validation_t0_loss"][best_index],
        "validation_macro_f1": float(
            np.mean([row["f1_score"] for row in validation.metrics])
        ),
        "validation_macro_ap": float(
            np.nanmean([row["average_precision"] for row in validation.metrics])
        ),
    }
    for key in event_metrics:
        name = "signed_error_frames" if key == "mean_signed_error_frames" else key
        metrics[f"validation_t0_{name}"] = validation.t0_metrics[key]
    return metrics
