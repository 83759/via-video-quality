"""CNN saliency and fitted validation diagnostics, with optional final testing."""

import shutil
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from data import TARGET_NAMES
from experiments.cnn.experiment import build_method
from experiments.common import (
    check_checkpoint_split,
    create_run_dir,
    evaluate_run,
    evaluation_settings,
    load_dataset,
    load_split,
    save_settings,
)
from methods.frame_pipeline import FrameInputs, FramePipeline


CHECKPOINT = Path("best_cnn.pt")
DEFECTS_TO_ANALYZE = ("reflections", "blood", "blurry", "roi")
CANDIDATE_CONFIDENCE = 0.80
SALIENCY_PERCENTILE = 99.5
BATCH_SIZE = 64
NUM_WORKERS = 0


def compute_attribution(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    target_idx: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute input gradient saliency attribution map and model probabilities."""
    model.eval()
    x = image_tensor.unsqueeze(0).clone().detach()
    x.requires_grad = True

    logits = model(x)
    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

    gradient = torch.autograd.grad(logits[0, target_idx], x)[0]

    # Saliency: maximum absolute gradient across the 3 color channels
    grad = gradient.squeeze(0).abs().max(dim=0)[0].detach().cpu().numpy()
    # Robust percentile scaling to avoid outlier suppression
    vmax = np.percentile(grad, SALIENCY_PERCENTILE)
    vmin = grad.min()
    norm_attr = np.clip((grad - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)
    return norm_attr, probs, float(probs[target_idx])


def plot_attribution_panel(
    raw_image: Image.Image,
    attr_map: np.ndarray,
    target_name: str,
    target_gt: float,
    prob: float,
    all_probs: np.ndarray,
    case_id: str,
    frame_index: int,
    output_path: Path,
    threshold: float,
) -> None:
    """Render and save an attribution figure styled like Explainable AI benchmarks."""
    fig = plt.figure(figsize=(10, 6.5), facecolor="#1e1e1e")

    gt_label = "Positive" if target_gt == 1.0 else "Negative"
    pred_label = "Positive" if prob >= threshold else "Negative"
    if target_gt == 1.0:
        status_label = "TRUE POSITIVE" if prob >= threshold else "FALSE NEGATIVE"
    else:
        status_label = "FALSE POSITIVE" if prob >= threshold else "TRUE NEGATIVE"

    header_text = (
        f"Case: {case_id} | Frame: {frame_index:03d} | Defect: {target_name.upper()} [{status_label}]\n"
        f"Ground Truth: {gt_label} ({int(target_gt)}) | Predicted: {pred_label} (Prob: {prob:.2f})\n"
        f"Attribution: Input Gradient Saliency (0.0=Neutral, 1.0=Peak Attribution)"
    )
    fig.text(
        0.08,
        0.94,
        header_text,
        color="white",
        fontsize=10,
        fontfamily="monospace",
        va="top",
    )

    # Left: Original Image
    ax1 = fig.add_axes([0.08, 0.22, 0.40, 0.52])
    ax1.imshow(raw_image.resize((attr_map.shape[1], attr_map.shape[0])))
    ax1.set_title("Original Image", color="white", fontsize=12, pad=12)
    ax1.set_xticks([])
    ax1.set_yticks([])
    for spine in ax1.spines.values():
        spine.set_color("#444444")

    # Right: Attribution Magnitude (Reversed grayscale matching XAI benchmarks)
    ax2 = fig.add_axes([0.52, 0.22, 0.40, 0.52])
    im = ax2.imshow(attr_map, cmap="gray_r", vmin=0.0, vmax=1.0)
    ax2.set_title("Attribution Magnitude", color="white", fontsize=12, pad=12)
    ax2.set_xticks([])
    ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_color("#444444")

    # Horizontal Colorbar below Attribution
    cax = fig.add_axes([0.52, 0.16, 0.40, 0.025])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal")
    cbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar.ax.xaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, "xticklabels"), color="white", fontsize=9)
    cbar.outline.set_edgecolor("#444444")

    # Bottom summary: All 5 defect probabilities
    defect_summary = "All Defect Probabilities: " + " | ".join(
        f"{d}: {p:.2f}" for d, p in zip(TARGET_NAMES, all_probs)
    )
    fig.text(
        0.08,
        0.07,
        defect_summary,
        color="#cccccc",
        fontsize=9.5,
        fontfamily="monospace",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    print(f"Saved attribution figure to: {output_path.name}")


def run(
    dataset_config: dict, checkpoint_path: Path = CHECKPOINT, *, final_test: bool = False
):
    method = build_method(torch.device("cpu"))
    method.load(checkpoint_path)
    dataset = load_dataset(dataset_config)
    split_path = check_checkpoint_split(dataset, checkpoint_path)
    validation_frames = load_split(dataset, split_path, "validation")
    validation = FrameInputs(validation_frames, method.preprocess)
    output_dir = create_run_dir("cnn_explain")
    save_settings(
        output_dir / "settings.json",
        {
            **evaluation_settings(final_test),
            "checkpoint": checkpoint_path,
            "defects": DEFECTS_TO_ANALYZE,
            "candidate_confidence": CANDIDATE_CONFIDENCE,
            "saliency_percentile": SALIENCY_PERCENTILE,
        },
    )

    thresholds = np.broadcast_to(method.threshold, (len(method.target_names),))
    for name in DEFECTS_TO_ANALYZE:
        index = method.target_names.index(name)
        candidate = None
        best_score = -1.0
        for sample in validation:
            if sample["target"][index].item() != 1:
                continue
            score = method.predict(sample["image"].unsqueeze(0)).scores[0, index]
            if score > best_score:
                candidate = sample
                best_score = score
            if best_score >= CANDIDATE_CONFIDENCE:
                break
        if candidate is None:
            candidate = validation[0]

        attribution, probabilities, probability = compute_attribution(
            method.model, candidate["image"], index
        )
        with Image.open(candidate["image_path"]) as source:
            raw_image = source.convert("RGB")
        plot_attribution_panel(
            raw_image=raw_image,
            attr_map=attribution,
            target_name=name,
            target_gt=candidate["target"][index].item(),
            prob=probability,
            all_probs=probabilities,
            case_id=candidate["case_id"],
            frame_index=candidate["frame_index"],
            output_path=output_dir / f"attribution_{name}.png",
            threshold=float(thresholds[index]),
        )

    primary = output_dir / "attribution_reflections.png"
    if primary.is_file():
        shutil.copyfile(primary, output_dir / "attribution.png")
    return evaluate_run(
        FramePipeline(method, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS),
        dataset,
        validation_frames,
        output_dir=output_dir,
        final_test=final_test,
    )
