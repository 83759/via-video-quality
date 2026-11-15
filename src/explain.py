"""Generate feature attribution and saliency maps for cervix defect classification."""

import argparse
import json
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from data import CervixQualityDataset, TARGET_NAMES
from methods.cnn.method import SimpleCNN, preprocess, split_cases


def load_config(config_path: Path) -> dict:
    """Load and validate the dataset configuration."""
    with config_path.open(encoding="utf-8") as f:
        config = json.load(f)
    return config["dataset"]


def compute_attribution(
    model: SimpleCNN,
    image_tensor: torch.Tensor,
    target_idx: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute input gradient saliency attribution map and model probabilities."""
    model.eval()
    x = image_tensor.unsqueeze(0).clone().detach()
    x.requires_grad = True

    logits = model(x)
    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()

    model.zero_grad()
    logits[0, target_idx].backward()

    # Saliency: maximum absolute gradient across the 3 color channels
    grad = x.grad.squeeze(0).abs().max(dim=0)[0].detach().cpu().numpy()
    # Robust percentile scaling to avoid outlier suppression
    vmax = np.percentile(grad, 99.5)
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
) -> None:
    """Render and save an attribution figure styled like Explainable AI benchmarks."""
    fig = plt.figure(figsize=(10, 6.5), facecolor="#1e1e1e")

    gt_label = "Positive" if target_gt == 1.0 else "Negative"
    pred_label = "Positive" if prob >= 0.5 else "Negative"
    status_label = "TRUE POSITIVE" if (target_gt == 1.0 and prob >= 0.5) else ("FALSE NEGATIVE" if target_gt == 1.0 else "PREDICTION")

    header_text = (
        f"Case: {case_id} | Frame: {frame_index:03d} | Defect: {target_name.upper()} [{status_label}]\n"
        f"Ground Truth: {gt_label} ({int(target_gt)}) | Predicted: {pred_label} (Prob: {prob:.2f})\n"
        f"Attribution: Input Gradient Saliency (0.0=Neutral, 1.0=Peak Attribution)"
    )
    fig.text(0.08, 0.94, header_text, color="white", fontsize=10, fontfamily="monospace", va="top")

    # Left: Original Image
    ax1 = fig.add_axes([0.08, 0.22, 0.40, 0.52])
    ax1.imshow(raw_image.resize((224, 224)))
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
    fig.text(0.08, 0.07, defect_summary, color="#cccccc", fontsize=9.5, fontfamily="monospace")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    print(f"Saved attribution figure to: {output_path.name}")
    cbar.outline.set_edgecolor("#444444")

    # Bottom summary: All 5 defect probabilities
    defect_summary = "All Defect Probabilities: " + " | ".join(
        f"{d}: {p:.2f}" for d, p in zip(TARGET_NAMES, all_probs)
    )
    fig.text(0.08, 0.10, defect_summary, color="#cccccc", fontsize=9.5, fontfamily="monospace")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    print(f"Saved attribution figure to: {output_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Run configuration file (default: config.json)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("best_cnn.pt"),
        help="Path to trained model weights (default: best_cnn.pt)",
    )
    args = parser.parse_args()

    dataset_config = load_config(args.config)
    ann_file = dataset_config.get("annotations_file", "annotations_frames.csv")

    print("Loading dataset for attribution analysis...")
    dataset = CervixQualityDataset(root=dataset_config["root"], annotations_file=ann_file)
    _, val_set = split_cases(dataset)
    print(f"Validation set size: {len(val_set)} frames")

    # Load trained model
    checkpoint_path = args.checkpoint
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    model = SimpleCNN(num_classes=len(TARGET_NAMES))
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    print("Loaded model checkpoint:", checkpoint_path)

    # Defect targets to analyze
    defects_to_analyze = ["reflections", "blood", "blurry", "roi"]

    for defect_name in defects_to_analyze:
        defect_idx = TARGET_NAMES.index(defect_name)
        # Search for a high-confidence True Positive sample
        best_candidate = None
        best_prob = -1.0

        for sample in val_set:
            if sample["target"][defect_idx].item() == 1.0:
                raw = Image.open(sample["image_path"]).convert("RGB")
                tensor = preprocess(raw)
                with torch.no_grad():
                    p = float(torch.sigmoid(model(tensor.unsqueeze(0)))[0, defect_idx].item())
                if p > best_prob:
                    best_prob = p
                    best_candidate = sample
                if best_prob >= 0.80:
                    break

        candidate = best_candidate if best_candidate is not None else val_set[0]

        raw_image = Image.open(candidate["image_path"]).convert("RGB")
        processed_tensor = preprocess(raw_image)

        attr_map, all_probs, prob = compute_attribution(
            model=model,
            image_tensor=processed_tensor,
            target_idx=defect_idx,
        )

        output_name = f"attribution_{defect_name}.png"
        plot_attribution_panel(
            raw_image=raw_image,
            attr_map=attr_map,
            target_name=defect_name,
            target_gt=candidate["target"][defect_idx].item(),
            prob=prob,
            all_probs=all_probs,
            case_id=candidate["case_id"],
            frame_index=candidate["frame_index"],
            output_path=Path(output_name),
        )

    # Also save the primary one as attribution.png
    if Path("attribution_reflections.png").is_file():
        import shutil
        shutil.copyfile("attribution_reflections.png", "attribution.png")
        print("Default attribution.png created.")


if __name__ == "__main__":
    main()

