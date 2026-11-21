"""Training curves for the joint quality and t0 experiment."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from experiments.common import save_settings


def save_loss_diagnostics(history: dict, output_dir: Path, *, t0_weight: float) -> None:
    save_settings(output_dir / "history.json", history)
    epochs = range(1, len(history["train_loss"]) + 1)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for axis, name, title in zip(
        axes,
        ("loss", "quality_loss", "t0_loss"),
        ("Combined loss", "Frame quality loss", "t0 loss"),
    ):
        axis.plot(epochs, history[f"train_{name}"], label="Training")
        axis.plot(epochs, history[f"validation_{name}"], label="Validation")
        axis.axvline(
            history["best_epoch"],
            color="gray",
            linestyle="--",
            label=f"Selected epoch {history['best_epoch']}",
        )
        axis.set(title=title, xlabel="Epoch", ylabel="Loss")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.2)
        axis.legend()

    figure.suptitle(
        f"Combined = quality + {t0_weight:g} × t0\n"
        "Task losses are averaged over all videos; missing t0 contributes zero."
    )
    figure.tight_layout()
    output_path = output_dir / "loss_curves.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    print(f"Saved training loss diagnostics to: {output_path}", flush=True)
