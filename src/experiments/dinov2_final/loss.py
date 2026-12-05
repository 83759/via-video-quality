"""Losses for sequential ROI-masked quality and t0 presence + localization."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.video_tcn.loss import VideoLoss


class SequentialQualityLoss(nn.Module):
    """Weighted BCE for non-ROI defects, evaluated only where predicted ROI=0."""

    def __init__(self, *, positive_weights: torch.Tensor):
        super().__init__()
        self.quality_loss = nn.BCEWithLogitsLoss(
            pos_weight=positive_weights, reduction="none"
        )

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor
    ) -> torch.Tensor:
        return self.components(logits, targets, valid_mask)["loss"]

    def components(
        self, logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        frame_loss = self.quality_loss(logits, targets).mean(dim=-1)
        valid_counts = valid_mask.sum(dim=1)
        has_valid = valid_counts > 0
        if not has_valid.any():
            zero = logits.sum() * 0.0
            return {"loss": zero, "quality_loss": zero}
        per_video = (frame_loss * valid_mask).sum(dim=1) / valid_counts.clamp(min=1)
        quality_loss = per_video[has_valid].mean()
        return {"loss": quality_loss, "quality_loss": quality_loss}


class T0EventLoss(VideoLoss):
    """Extend VideoLoss with video-level t0 visibility supervision across all videos."""

    def __init__(
        self,
        *,
        positive_weights: torch.Tensor,
        quality_weight: float = 0.25,
        t0_weight: float = 1.0,
        t0_l1_weight: float = 0.5,
        t0_presence_weight: float = 0.5,
        presence_pos_weight: float = 1.0,
    ):
        super().__init__(
            positive_weights=positive_weights,
            t0_weight=t0_weight,
            quality_weight=quality_weight,
            t0_l1_weight=t0_l1_weight,
        )
        self.t0_presence_weight = float(t0_presence_weight)
        self.register_buffer(
            "presence_pos_weight", torch.tensor(float(presence_pos_weight))
        )

    def components(
        self, logits, targets: torch.Tensor, t0: torch.Tensor, mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        base = super().components(logits, targets, t0, mask)
        presence_loss = F.binary_cross_entropy_with_logits(
            logits.t0_presence,
            (t0 >= 0).float(),
            pos_weight=self.presence_pos_weight,
        )
        return {
            **base,
            "loss": base["loss"] + self.t0_presence_weight * presence_loss,
            "t0_presence_loss": presence_loss,
        }
