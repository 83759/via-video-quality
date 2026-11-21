"""Joint frame-quality and t0 loss, with no contribution from padded frames."""

from torch import Tensor
from torch import nn
from torch.nn import functional as F

from methods.video_tcn.model import VideoLogits


class VideoLoss(nn.Module):
    def __init__(self, *, positive_weights: Tensor, t0_weight: float):
        super().__init__()
        self.quality_loss = nn.BCEWithLogitsLoss(
            pos_weight=positive_weights,
            reduction="none",
        )
        self.t0_weight = t0_weight

    def forward(
        self,
        logits: VideoLogits,
        targets: Tensor,
        t0: Tensor,
        mask: Tensor,
    ) -> Tensor:
        return self.components(logits, targets, t0, mask)["loss"]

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
        event_loss = F.cross_entropy(
            logits.t0,
            t0,
            ignore_index=-1,
            reduction="none",
        )
        return {
            "loss": (quality_loss + self.t0_weight * event_loss).mean(),
            "quality_loss": quality_loss.mean(),
            "t0_loss": event_loss.mean(),
        }
