"""Export a fitted dinov2_final run to ONNX models for the phone web app.

The app reproduces the run's per-label selection (selection.json): each label
comes from its selected source with that source's validation-tuned threshold,
t0 from the selected t0 source, and whether t0 is in the recording from
t0_event. Writes to webapp/models/:

- dinov2.onnx: the frozen pretrained DINOv2 ViT-S/14, a 224 x 224 frame to its
  tokens. It encodes the centre square for the plain DINOv2 sources and the
  downsized portrait frame for the cervix features.
- segmenter.onnx: the frozen cervix U-Net, a 384 x 384 portrait frame to its
  cervix probabilities.
- cervix_features.onnx: DINOv2 tokens and cervix probabilities to the
  [class token | patch tokens averaged over the cervix | mask statistics]
  features of CervixDINOv2Encoder.
- roi.onnx, only when ROI comes from roi_branch: the finetuned ROI DINOv2, a
  letterboxed frame and its mask statistics to its ROI score, averaged with the
  score of its mirror image as in ROIMethod.predict.
- one temporal model per needed source (quality_tcn, cervix_tcn, t0_loc,
  t0_event): the features of a whole video to label scores and t0
  probabilities, and for t0_event also the probability that t0 is present.

Image inputs are float32 RGB values from 0 to 255 in NCHW order; the models
normalize them. Weights are stored as float16 and cast back to float32 when a
model loads, which halves the download; computation stays float32. The
exported chain is compared with PyTorch on one short video before the script
finishes.

Usage, from the repository root:
    python webapp/export_models.py --run results/.../dinov2_final/TIMESTAMP
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import torch
from onnx import helper, numpy_helper
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data import TARGET_NAMES  # noqa: E402
from methods.dinov2_cervix import DINOv2CervixMethod  # noqa: E402
from methods.dinov2_cervix.model import (  # noqa: E402
    BORDER_FRACTION,
    DINOV2_FEATURE_SIZE,
    MASK_STATISTICS,
    PATCH_GRID,
    SEGMENTATION_SIZE,
    CervixDINOv2Encoder,
)
from methods.dinov2_final import T0EventMethod  # noqa: E402
from methods.dinov2_roi import ROIMethod  # noqa: E402
from methods.dinov2_tcn import DINOv2Encoder, DINOv2TCNMethod  # noqa: E402
from methods.dinov2_tcn.model import DINOV2_IMAGE_SIZE, DINOV2_MEAN, DINOV2_STD  # noqa: E402


FRAMES = 120
OPSET = 17
# Initializers with fewer values stay float32; casting them saves little.
MIN_FLOAT16_SIZE = 1024
MAX_DIFFERENCE = 1e-2
CHECK_FRAMES = 12
OUTPUT_DIR = Path(__file__).resolve().parent / "models"
SEGMENTATION_WEIGHTS = Path("results/models/cervix_segmentation/resnet34_best_model.pth")

# Checkpoint and input features of each temporal source; "dinov2" is the
# class token of the centre square, "cervix" the CervixDINOv2Encoder features.
TEMPORAL_SOURCES = {
    "quality_tcn": ("best_quality_tcn.pt", DINOv2TCNMethod, "dinov2"),
    "cervix_tcn": ("best_cervix_tcn.pt", DINOv2CervixMethod, "cervix"),
    "t0_loc": ("best_t0_loc.pt", DINOv2TCNMethod, "dinov2"),
    "t0_event": ("best_t0_event.pt", T0EventMethod, "dinov2"),
}
ROI_SOURCE = "roi_branch"
PRESENCE_SOURCE = "t0_event"


class TokensExport(nn.Module):
    """DINOv2 tokens of a frame, normalizing 0-255 values itself."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("mean", torch.tensor(DINOV2_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(DINOV2_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.backbone.forward_features((images / 255 - self.mean) / self.std)


class SegmenterExport(nn.Module):
    def __init__(self, encoder: CervixDINOv2Encoder):
        super().__init__()
        self.segmenter = encoder.segmenter
        self.register_buffer("mean", encoder.mean.clone())
        self.register_buffer("std", encoder.std.clone())

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.segmenter((images / 255 - self.mean) / self.std).sigmoid()


class CervixFeaturesExport(nn.Module):
    """The end of CervixDINOv2Encoder.forward, from tokens and probabilities."""

    def __init__(self, num_prefix_tokens: int):
        super().__init__()
        self.num_prefix_tokens = num_prefix_tokens

    def forward(self, tokens: torch.Tensor, probability: torch.Tensor) -> torch.Tensor:
        class_token = tokens[:, 0]
        patches = tokens[:, self.num_prefix_tokens :]
        weights = F.adaptive_avg_pool2d(probability, PATCH_GRID).flatten(1)
        cervix = (weights.unsqueeze(-1) * patches).sum(dim=1) / weights.sum(
            dim=1, keepdim=True
        ).clamp(min=1e-6)
        return torch.cat([class_token, cervix, fixed_size_statistics(probability[:, 0])], dim=1)


def fixed_size_statistics(probability: torch.Tensor) -> torch.Tensor:
    """mask_statistics for SEGMENTATION_SIZE masks; tracing turns the mask size it
    reads from the tensor into a tensor, which its border band cannot round."""
    size = SEGMENTATION_SIZE
    band = max(1, round(BORDER_FRACTION * size))
    inside = probability > 0.5
    mass = probability.sum(dim=(1, 2)).clamp(min=1e-6)
    rows = torch.linspace(0, 1, size).view(1, -1, 1)
    columns = torch.linspace(0, 1, size).view(1, 1, -1)

    def weighted_mean(values):
        return (probability * values).sum(dim=(1, 2)) / mass

    centre_y = weighted_mean(rows)
    centre_x = weighted_mean(columns)
    border = torch.zeros(size, size, dtype=torch.bool)
    border[:band] = border[-band:] = True
    border[:, :band] = border[:, -band:] = True
    return torch.stack(
        [
            probability.mean(dim=(1, 2)),
            inside.float().mean(dim=(1, 2)),
            probability.amax(dim=(1, 2)),
            (probability * inside).sum(dim=(1, 2)) / inside.sum(dim=(1, 2)).clamp(min=1),
            centre_y,
            centre_x,
            weighted_mean((rows - centre_y.view(-1, 1, 1)) ** 2).sqrt(),
            weighted_mean((columns - centre_x.view(-1, 1, 1)) ** 2).sqrt(),
            weighted_mean(border.float()),
        ],
        dim=1,
    )


class ROIExport(nn.Module):
    """ROI probability of each frame, averaged with its horizontal mirror image."""

    def __init__(self, method: ROIMethod):
        super().__init__()
        self.model = method.model

    def forward(self, images: torch.Tensor, extra: torch.Tensor) -> torch.Tensor:
        scores = (
            self.model(images, extra).sigmoid() + self.model(images.flip(-1), extra).sigmoid()
        ) / 2
        return scores[:, 0]


class TemporalExport(nn.Module):
    def __init__(self, model: nn.Module, *, presence: bool):
        super().__init__()
        self.model = model
        self.presence = presence

    def forward(self, features: torch.Tensor):
        mask = torch.ones(features.shape[:2], dtype=torch.bool)
        logits = self.model(features, mask)
        outputs = (logits.quality[0].sigmoid(), logits.t0[0].softmax(dim=0))
        if self.presence:
            outputs += (logits.t0_presence[0].sigmoid(),)
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="dinov2_final run directory with selection.json and its checkpoints",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR,
        help=f"Directory for the exported models (default: {OUTPUT_DIR})",
    )
    args = parser.parse_args()

    selection = json.loads((args.run / "selection.json").read_text())
    if not selection.get("use_cervix"):
        raise ValueError("The app needs a run fitted with the cervix segmentation")
    label_sources = selection["labels"]
    needed = set(label_sources.values()) | {selection["t0"], PRESENCE_SOURCE}
    unsupported = needed - set(TEMPORAL_SOURCES) - {ROI_SOURCE}
    if unsupported:
        raise ValueError(f"The app does not support the sources {sorted(unsupported)}")
    if not SEGMENTATION_WEIGHTS.is_file():
        raise FileNotFoundError(f"Cervix U-Net weights not found: {SEGMENTATION_WEIGHTS}")

    args.output.mkdir(parents=True, exist_ok=True)
    for stale in args.output.glob("*.onnx"):
        stale.unlink()
    torch.manual_seed(0)
    device = torch.device("cpu")

    temporal = {}
    for name in sorted(needed & set(TEMPORAL_SOURCES)):
        filename, method_class, _ = TEMPORAL_SOURCES[name]
        temporal[name] = method_class.from_checkpoint(args.run / filename, device=device)
    roi = None
    if ROI_SOURCE in needed:
        roi = ROIMethod(extra_features=len(MASK_STATISTICS), device=device)
        roi.load(args.run / "best_roi.pt")
    plain_encoder = DINOv2Encoder()
    cervix_encoder = CervixDINOv2Encoder(SEGMENTATION_WEIGHTS)

    images = sample_images(1, DINOV2_IMAGE_SIZE)
    frames = {"images": {0: "frames"}}
    export_model(
        TokensExport(cervix_encoder.backbone),
        (images,),
        path=args.output / "dinov2.onnx",
        input_names=["images"],
        output_names=["tokens"],
        dynamic_axes={**frames, "tokens": {0: "frames"}},
    )
    export_model(
        SegmenterExport(cervix_encoder),
        (sample_images(1, SEGMENTATION_SIZE),),
        path=args.output / "segmenter.onnx",
        input_names=["images"],
        output_names=["probability"],
        dynamic_axes={**frames, "probability": {0: "frames"}},
    )
    tokens = cervix_encoder.backbone.forward_features(normalized(images))
    export_model(
        CervixFeaturesExport(cervix_encoder.backbone.num_prefix_tokens),
        (tokens, torch.rand(1, 1, SEGMENTATION_SIZE, SEGMENTATION_SIZE)),
        path=args.output / "cervix_features.onnx",
        input_names=["tokens", "probability"],
        output_names=["features"],
        dynamic_axes={
            "tokens": {0: "frames"},
            "probability": {0: "frames"},
            "features": {0: "frames"},
        },
    )
    if roi is not None:
        export_model(
            ROIExport(roi),
            (images, torch.rand(1, len(MASK_STATISTICS))),
            path=args.output / "roi.onnx",
            input_names=["images", "extra"],
            output_names=["roi_scores"],
            dynamic_axes={**frames, "extra": {0: "frames"}, "roi_scores": {0: "frames"}},
        )
    for name, method in temporal.items():
        presence = name == PRESENCE_SOURCE
        output_names = ["label_scores", "t0_scores"] + (["t0_present"] if presence else [])
        export_model(
            TemporalExport(method.model, presence=presence),
            (torch.randn(1, FRAMES, method.architecture["feature_size"]),),
            path=args.output / f"{name}.onnx",
            input_names=["features"],
            output_names=output_names,
            dynamic_axes={
                "features": {1: "frames"},
                "label_scores": {0: "frames"},
                "t0_scores": {0: "frames"},
            },
        )

    check_against_pytorch(args.output, plain_encoder, cervix_encoder, roi, temporal)

    model_names = sorted(path.stem for path in args.output.glob("*.onnx"))
    sources = {
        name: {
            "features": TEMPORAL_SOURCES[name][2],
            "target_names": list(method.target_names),
            "thresholds": np.asarray(method.threshold, dtype=float).reshape(-1).tolist(),
            "t0_prediction": method.t0_prediction,
        }
        for name, method in temporal.items()
    }
    if roi is not None:
        sources[ROI_SOURCE] = {
            "features": "roi",
            "target_names": ["roi"],
            "thresholds": np.asarray(roi.threshold, dtype=float).reshape(-1).tolist(),
        }
    settings = {
        "version": model_version(args.output, model_names),
        "source_run": str(args.run),
        "frames": FRAMES,
        "image_size": DINOV2_IMAGE_SIZE,
        "segmentation_size": SEGMENTATION_SIZE,
        "feature_size": DINOV2_FEATURE_SIZE,
        "statistics_start": 2 * DINOV2_FEATURE_SIZE,
        "statistics_size": len(MASK_STATISTICS),
        "target_names": list(TARGET_NAMES),
        "label_sources": label_sources,
        "t0_source": selection["t0"],
        "t0_presence_source": PRESENCE_SOURCE,
        "t0_presence_threshold": float(temporal[PRESENCE_SOURCE].t0_presence_threshold),
        "sources": sources,
        # Lets the app show one progress bar for all downloads.
        "model_bytes": {
            name: (args.output / f"{name}.onnx").stat().st_size for name in model_names
        },
    }
    (args.output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Wrote models and settings to {args.output}")


def model_version(model_dir: Path, model_names: list[str]) -> str:
    """Short hash of the exported models, so the app can tell when they change."""
    digest = hashlib.sha256()
    for name in model_names:
        digest.update((model_dir / f"{name}.onnx").read_bytes())
    return digest.hexdigest()[:12]


def sample_images(count: int, size: int) -> torch.Tensor:
    """Smooth random images, closer to camera frames than per-pixel noise."""
    coarse = torch.rand(count, 3, 14, 14) * 255
    return F.interpolate(coarse, size=(size, size), mode="bilinear", align_corners=False)


def normalized(images: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(DINOV2_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(DINOV2_STD).view(1, 3, 1, 1)
    return (images / 255 - mean) / std


def export_model(
    module: nn.Module,
    example: tuple,
    *,
    path: Path,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict,
) -> None:
    module.eval()
    with torch.inference_mode():
        torch.onnx.export(
            module,
            example,
            str(path),
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=OPSET,
            dynamo=False,
        )
    store_weights_as_float16(path)
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


@torch.inference_mode()
def check_against_pytorch(
    model_dir: Path,
    plain_encoder: DINOv2Encoder,
    cervix_encoder: CervixDINOv2Encoder,
    roi,
    temporal: dict,
) -> None:
    """Run one short video through the exported chain and through PyTorch.

    The chain is run as the app runs it: the portrait frame is downsized to
    DINOv2's size before normalization (the app resizes 0-255 values, which is
    the same linear map). Features are compared relative to their largest
    value; scores, which are probabilities, are compared directly.
    """
    sessions = {
        path.stem: onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for path in model_dir.glob("*.onnx")
    }

    def run(name, **inputs):
        return sessions[name].run(None, {key: value.numpy() for key, value in inputs.items()})

    squares = sample_images(CHECK_FRAMES, DINOV2_IMAGE_SIZE)
    portraits = sample_images(CHECK_FRAMES, SEGMENTATION_SIZE).round()
    letterboxed = sample_images(CHECK_FRAMES, DINOV2_IMAGE_SIZE).round()

    plain = torch.from_numpy(run("dinov2", images=squares)[0][:, 0])
    probability = torch.from_numpy(run("segmenter", images=portraits)[0])
    downsized = F.interpolate(
        portraits, size=DINOV2_IMAGE_SIZE, mode="bilinear", antialias=True
    )
    tokens = torch.from_numpy(run("dinov2", images=downsized)[0])
    cervix = torch.from_numpy(
        run("cervix_features", tokens=tokens, probability=probability)[0]
    )

    expected_plain = plain_encoder(normalized(squares))
    expected_cervix = cervix_encoder(portraits)
    differences = {
        "dinov2 features (relative)": relative(plain, expected_plain),
        "cervix features (relative)": relative(cervix, expected_cervix),
    }
    features = {"dinov2": expected_plain, "cervix": expected_cervix}
    exported = {"dinov2": plain, "cervix": cervix}
    for name, method in temporal.items():
        source_features = TEMPORAL_SOURCES[name][2]
        outputs = run(name, features=exported[source_features].unsqueeze(0))
        expected = method.predict(features[source_features])
        differences[f"{name} label_scores"] = np.abs(outputs[0] - expected.scores).max()
        differences[f"{name} t0_scores"] = np.abs(outputs[1] - expected.t0_scores).max()
        if name == PRESENCE_SOURCE:
            differences[f"{name} t0_present"] = abs(
                float(outputs[2]) - expected.t0_present_score
            )
    if roi is not None:
        statistics = cervix[:, 2 * DINOV2_FEATURE_SIZE :]
        scores = run("roi", images=letterboxed, extra=statistics)[0]
        expected_roi = roi.predict(letterboxed, statistics).scores[:, 0]
        differences["roi_scores"] = np.abs(scores - expected_roi).max()

    for name, difference in differences.items():
        print(f"{name}: max difference from PyTorch {difference:.2e}")
        if difference > MAX_DIFFERENCE:
            raise ValueError(f"Exported {name} differ from PyTorch by {difference}")


def relative(values: torch.Tensor, expected: torch.Tensor) -> float:
    return float((values - expected).abs().max() / expected.abs().max())


def store_weights_as_float16(path: Path) -> None:
    """Store large float32 weights as float16 and cast them back when loading."""
    model = onnx.load(str(path))
    graph = model.graph
    casts = []
    kept = []
    for initializer in graph.initializer:
        values = numpy_helper.to_array(initializer)
        if values.dtype != np.float32 or values.size < MIN_FLOAT16_SIZE:
            kept.append(initializer)
            continue

        stored_name = f"{initializer.name}_float16"
        kept.append(numpy_helper.from_array(values.astype(np.float16), stored_name))
        casts.append(
            helper.make_node(
                "Cast",
                [stored_name],
                [initializer.name],
                to=onnx.TensorProto.FLOAT,
            )
        )

    graph.ClearField("initializer")
    graph.initializer.extend(kept)
    nodes = casts + list(graph.node)
    graph.ClearField("node")
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


if __name__ == "__main__":
    main()
