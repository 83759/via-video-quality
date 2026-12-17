"""Joint frame-quality and t0 loss, with no contribution from padded frames."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from methods.video_tcn.model import VideoLogits


class VideoLoss(nn.Module):
    def __init__(
        self,
        *,
        positive_weights: Tensor,
        t0_weight: float,
        quality_weight: float = 1.0,
        t0_l1_weight: float = 0.0,
        t0_gaussian_sigma: float = 0.0,
    ):
        super().__init__()
        self.quality_loss = nn.BCEWithLogitsLoss(
            pos_weight=positive_weights,
            reduction="none",
        )
        self.t0_weight = t0_weight
        self.quality_weight = quality_weight
        self.t0_l1_weight = t0_l1_weight
        self.t0_gaussian_sigma = t0_gaussian_sigma

    def forward(
        self,
        logits: VideoLogits,
        targets: Tensor,
        t0: Tensor,
        mask: Tensor,
    ) -> Tensor:
        return self.components(logits, targets, t0, mask)["loss"]

    def _t0_losses(
        self,
        t0_logits: Tensor,
        t0: Tensor,
        mask: Tensor,
    ) -> Tensor:
        event_loss = t0_logits.new_zeros(len(t0))
        annotated = t0 >= 0
        if not annotated.any():
            return event_loss

        masked_logits = t0_logits[annotated]
        valid_mask = mask[annotated]
        annotated_t0 = t0[annotated]
        if self.t0_gaussian_sigma > 0:
            positions = torch.arange(
                masked_logits.shape[1],
                device=masked_logits.device,
                dtype=masked_logits.dtype,
            ).unsqueeze(0)
            weights = (
                torch.exp(
                    -0.5
                    * ((positions - annotated_t0.unsqueeze(1)) / self.t0_gaussian_sigma)
                    ** 2
                )
                * valid_mask
            )
            target_distribution = weights / weights.sum(dim=1, keepdim=True).clamp(
                min=1e-8
            )
            log_probs = masked_logits.log_softmax(dim=1)
            safe_log_probs = torch.where(
                valid_mask, log_probs, torch.zeros_like(log_probs)
            )
            ce = -(target_distribution * safe_log_probs).sum(dim=1)
        else:
            ce = F.cross_entropy(
                t0_logits,
                t0,
                ignore_index=-1,
                reduction="none",
            )[annotated]

        if self.t0_l1_weight > 0:
            probs = masked_logits.softmax(dim=1)
            positions = torch.arange(
                masked_logits.shape[1],
                device=masked_logits.device,
                dtype=probs.dtype,
            ).unsqueeze(0)
            expected_position = (probs * positions).sum(dim=1)
            l1 = F.smooth_l1_loss(
                expected_position,
                annotated_t0.to(probs.dtype),
                beta=0.5,
                reduction="none",
            )
            ce = ce + self.t0_l1_weight * l1

        event_loss[annotated] = ce
        return event_loss

    def components(
        self,
        logits: VideoLogits,
        targets: Tensor,
        t0: Tensor,
        mask: Tensor,
    ) -> dict[str, Tensor]:
        """Return the combined loss and unweighted task losses, averaged per video."""
        frame_loss = self.quality_loss(logits.quality, targets).mean(dim=-1)
        quality_loss = (frame_loss * mask).sum(dim=1) / mask.sum(dim=1)

        # Missing t0 contributes zero; averaging over all videos makes the loss
        # independent of how labelled and unlabelled videos are batched.
        event_loss = self._t0_losses(logits.t0, t0, mask)
        return {
            "loss": (
                self.quality_weight * quality_loss + self.t0_weight * event_loss
            ).mean(),
            "quality_loss": quality_loss.mean(),
            "t0_loss": event_loss.mean(),
        }
