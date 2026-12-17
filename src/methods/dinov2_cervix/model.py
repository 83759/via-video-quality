"""DINOv2 frame features focused by a cervix segmentation, and their temporal model.

Each frame becomes [global DINOv2 class token | DINOv2 patch tokens averaged
over the cervix | cervix mask statistics]. Blurry, reflections, blood,
occlusion, and t0 come from a temporal CNN over the first two parts. ROI comes
from a frame-wise head over the class token and the mask statistics, since it
concerns whether and where the cervix is in view.
"""

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.transforms.functional import pil_to_tensor

from data import TARGET_NAMES
from methods.dinov2_tcn.model import (
    DINOV2_FEATURE_SIZE,
    DINOV2_IMAGE_SIZE,
    DINOV2_MEAN,
    DINOV2_STD,
    DINOv2TemporalCNN,
    VideoLogits,
)

DINOV2_MODEL = "vit_small_patch14_dinov2.lvd142m"
SEGMENTATION_SIZE = 384
PATCH_GRID = DINOV2_IMAGE_SIZE // 14
BORDER_FRACTION = 0.05
MASK_STATISTICS = (
    "soft_area",
    "area",
    "max_probability",
    "confidence",
    "centre_y",
    "centre_x",
    "spread_y",
    "spread_x",
    "border_share",
)
FEATURE_SIZE = 2 * DINOV2_FEATURE_SIZE + len(MASK_STATISTICS)
ROI_INDEX = TARGET_NAMES.index("roi")


def portrait_frame(image: Image.Image) -> torch.Tensor:
    """Rotate landscape frames clockwise and resize the whole frame, as the segmenter was trained."""
    image = image.convert("RGB")
    if image.width > image.height:
        image = image.transpose(Image.Transpose.ROTATE_270)
    size = (SEGMENTATION_SIZE, SEGMENTATION_SIZE)
    return pil_to_tensor(image.resize(size, Image.Resampling.BILINEAR))


def mask_statistics(probability: torch.Tensor) -> torch.Tensor:
    """Summarize (B, H, W) cervix probabilities as (B, len(MASK_STATISTICS)) values in [0, 1]."""
    _, height, width = probability.shape
    inside = probability > 0.5
    mass = probability.sum(dim=(1, 2)).clamp(min=1e-6)
    rows = torch.linspace(0, 1, height, device=probability.device).view(1, -1, 1)
    columns = torch.linspace(0, 1, width, device=probability.device).view(1, 1, -1)

    def weighted_mean(values):
        return (probability * values).sum(dim=(1, 2)) / mass

    centre_y = weighted_mean(rows)
    centre_x = weighted_mean(columns)
    band = max(1, round(BORDER_FRACTION * min(height, width)))
    border = torch.zeros(height, width, dtype=torch.bool, device=probability.device)
    border[:band] = border[-band:] = True
    border[:, :band] = border[:, -band:] = True

    return torch.stack(
        [
            probability.mean(dim=(1, 2)),
            inside.float().mean(dim=(1, 2)),
            probability.amax(dim=(1, 2)),
            (probability * inside).sum(dim=(1, 2))
            / inside.sum(dim=(1, 2)).clamp(min=1),
            centre_y,
            centre_x,
            weighted_mean((rows - centre_y.view(-1, 1, 1)) ** 2).sqrt(),
            weighted_mean((columns - centre_x.view(-1, 1, 1)) ** 2).sqrt(),
            weighted_mean(border.float()),
        ],
        dim=1,
    )


class CervixDINOv2Encoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 and cervix U-Net producing FEATURE_SIZE values per frame."""

    feature_size = FEATURE_SIZE

    def __init__(self, segmentation_weights: Path):
        super().__init__()
        import segmentation_models_pytorch as smp
        import timm

        segmentation_weights = Path(segmentation_weights)
        self.backbone = timm.create_model(
            DINOV2_MODEL,
            pretrained=True,
            num_classes=0,
            img_size=DINOV2_IMAGE_SIZE,
        )
        self.segmenter = smp.Unet(
            encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1
        )
        self.segmenter.load_state_dict(
            torch.load(segmentation_weights, map_location="cpu", weights_only=True)
        )
        self.requires_grad_(False)
        self.eval()
        self.register_buffer("mean", torch.tensor(DINOV2_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(DINOV2_STD).view(1, 3, 1, 1))
        self.preprocess = portrait_frame
        # Changes whenever the preprocessing, the encoders, or the statistics change.
        self.cache_key = (
            f"dinov2_vits14+cervix_unet:{segmentation_weights.name}:"
            f"{segmentation_weights.stat().st_size}:portrait{SEGMENTATION_SIZE}:"
            f"dino{DINOV2_IMAGE_SIZE}:{','.join(MASK_STATISTICS)}"
        )

    @torch.inference_mode()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        self.eval()
        pixels = (images.float() / 255 - self.mean) / self.std
        probability = self.segmenter(pixels).sigmoid()

        dino_pixels = F.interpolate(
            pixels, size=DINOV2_IMAGE_SIZE, mode="bilinear", antialias=True
        )
        tokens = self.backbone.forward_features(dino_pixels)
        class_token = tokens[:, 0]
        patches = tokens[:, self.backbone.num_prefix_tokens :]
        weights = F.adaptive_avg_pool2d(probability, PATCH_GRID).flatten(1)
        cervix = (weights.unsqueeze(-1) * patches).sum(dim=1) / weights.sum(
            dim=1, keepdim=True
        ).clamp(min=1e-6)
        return torch.cat(
            [class_token, cervix, mask_statistics(probability[:, 0])], dim=1
        )


class CervixTemporalCNN(nn.Module):
    """Temporal CNN for every label except ROI, plus a frame-wise ROI head."""

    def __init__(
        self,
        *,
        feature_size: int,
        width: int,
        dilations: tuple[int, ...],
        dropout: float,
        num_labels: int,
        kernel_size: int = 3,
        past_steps: int | None = None,
        padding_mode: str = "zeros",
        use_temporal_diff: bool = False,
    ):
        super().__init__()
        if feature_size != FEATURE_SIZE:
            raise ValueError(f"Expected {FEATURE_SIZE} features per frame")
        self.temporal = DINOv2TemporalCNN(
            feature_size=2 * DINOV2_FEATURE_SIZE,
            width=width,
            dilations=dilations,
            dropout=dropout,
            num_labels=num_labels - 1,
            kernel_size=kernel_size,
            past_steps=past_steps,
            padding_mode=padding_mode,
            use_temporal_diff=use_temporal_diff,
        )
        self.roi_head = nn.Sequential(
            nn.Linear(DINOV2_FEATURE_SIZE + len(MASK_STATISTICS), 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> VideoLogits:
        class_token = features[..., :DINOV2_FEATURE_SIZE]
        statistics = features[..., 2 * DINOV2_FEATURE_SIZE :]
        logits = self.temporal(features[..., : 2 * DINOV2_FEATURE_SIZE], mask)
        roi = self.roi_head(torch.cat([class_token, statistics], dim=-1))
        quality = torch.cat(
            [logits.quality[..., :ROI_INDEX], roi, logits.quality[..., ROI_INDEX:]],
            dim=-1,
        )
        return VideoLogits(quality, logits.t0)


def mask_statistics_of(features: torch.Tensor) -> torch.Tensor:
    """Select the cervix mask statistics from encoded frame features."""
    return features[..., 2 * DINOV2_FEATURE_SIZE :]
