"""Neural architectures for sequential ROI-masked quality and t0 presence+localization."""

from typing import NamedTuple

import torch
from torch import nn

from data import TARGET_NAMES
from methods.dinov2_tcn.model import DINOV2_FEATURE_SIZE, DINOv2TemporalCNN
from methods.video_tcn.model import VideoLogits

QUALITY_ONLY_TARGETS = tuple(name for name in TARGET_NAMES if name != "roi")


class EventVideoLogits(NamedTuple):
    quality: torch.Tensor
    t0: torch.Tensor
    t0_presence: torch.Tensor


class T0EventTCN(DINOv2TemporalCNN):
    """Temporal CNN adding a video-level head predicting whether t0 is visible."""

    def __init__(
        self,
        *,
        feature_size: int = DINOV2_FEATURE_SIZE,
        width: int,
        dilations: tuple[int, ...],
        dropout: float,
        num_labels: int = len(TARGET_NAMES),
        kernel_size: int = 5,
        past_steps: int | None = 2,
        padding_mode: str = "zeros",
        use_temporal_diff: bool = False,
    ):
        super().__init__(
            feature_size=feature_size,
            width=width,
            dilations=dilations,
            dropout=dropout,
            num_labels=num_labels,
            kernel_size=kernel_size,
            past_steps=past_steps,
            padding_mode=padding_mode,
            use_temporal_diff=use_temporal_diff,
        )
        self.presence_head = nn.Sequential(
            nn.Linear(2 * width + 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> EventVideoLogits:
        hidden = self.encode_sequence(features, mask)
        quality = self.quality_head(hidden).transpose(1, 2)
        t0_raw = self.t0_head(hidden).squeeze(1)
        t0 = t0_raw.masked_fill(~mask, float("-inf"))
        presence = self._presence_logit(hidden, t0_raw, t0, mask)
        return EventVideoLogits(quality=quality, t0=t0, t0_presence=presence)

    def _presence_logit(
        self,
        hidden: torch.Tensor,
        t0_raw: torch.Tensor,
        t0_masked: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        temporal_mask = mask.unsqueeze(1)
        has_valid = temporal_mask.any(dim=2)
        lengths = temporal_mask.sum(dim=2).clamp(min=1).float()
        pooled_mean = (hidden * temporal_mask).sum(dim=2) / lengths
        pooled_max = torch.where(
            has_valid,
            hidden.masked_fill(~temporal_mask, float("-inf")).amax(dim=2),
            hidden.new_zeros(hidden.shape[:2]),
        )

        # Length-normalized localization peak and entropy summarize event sharpness.
        valid_frames = mask.sum(dim=1, keepdim=True).clamp(min=1).float()
        t0_mean = torch.where(mask, t0_raw, 0.0).sum(dim=1, keepdim=True) / valid_frames
        t0_peak = (
            t0_raw.masked_fill(~mask, float("-inf")).max(dim=1, keepdim=True).values
        )
        t0_peak_margin = torch.where(
            mask.any(dim=1, keepdim=True), t0_peak - t0_mean, 0.0
        )

        probs = t0_masked.softmax(dim=1)
        # Softmax is never infinite, only NaN when every frame is masked.
        # isfinite would export to ONNX with a cast to double, which ONNX
        # Runtime Web cannot run.
        probs = torch.where(torch.isnan(probs), 0.0, probs)
        entropy = -(probs * torch.log(probs.clamp(min=1e-8)) * mask.float()).sum(
            dim=1, keepdim=True
        ) / valid_frames.log().clamp(min=1.0)

        summary = torch.cat([pooled_mean, pooled_max, t0_peak_margin, entropy], dim=1)
        return self.presence_head(summary).squeeze(1)


class SequentialQualityCNN(nn.Module):
    """Temporal CNN for non-ROI quality labels with optional ROI context masking."""

    def __init__(
        self,
        *,
        feature_size: int = DINOV2_FEATURE_SIZE,
        width: int,
        dilations: tuple[int, ...],
        dropout: float,
        num_labels: int = len(QUALITY_ONLY_TARGETS),
        kernel_size: int = 3,
        past_steps: int | None = None,
        padding_mode: str = "zeros",
        use_temporal_diff: bool = False,
        mask_roi_context: bool = True,
    ):
        super().__init__()
        self.mask_roi_context = bool(mask_roi_context)
        self.temporal = DINOv2TemporalCNN(
            feature_size=feature_size,
            width=width,
            dilations=dilations,
            dropout=dropout,
            num_labels=num_labels,
            kernel_size=kernel_size,
            past_steps=past_steps,
            padding_mode=padding_mode,
            use_temporal_diff=use_temporal_diff,
        )

    def forward(
        self,
        features: torch.Tensor,
        mask: torch.Tensor,
        roi_visible_mask: torch.Tensor | None = None,
    ) -> VideoLogits:
        context_mask = (
            mask & roi_visible_mask
            if self.mask_roi_context and roi_visible_mask is not None
            else mask
        )
        hidden = self.temporal.encode_sequence(features, context_mask)
        quality = self.temporal.quality_head(hidden).transpose(1, 2)
        t0 = self.temporal.t0_head(hidden).squeeze(1).masked_fill(~mask, float("-inf"))
        return VideoLogits(quality, t0)
