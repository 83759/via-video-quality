"""Loss choices for the temporal quality branch and the frame ROI/t0 branch."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from methods.dinov3_resnet.model import ROI_COLUMN, T0_COLUMN


def positive_weights(targets: Tensor, *, power: float) -> Tensor:
    """Return (negatives / positives) ** power for each label column."""
    positives = targets.sum(dim=0)
    negatives = len(targets) - positives
    return (negatives.clamp(min=1) / positives.clamp(min=1)).pow(power)


class MaskedQualityLoss(nn.Module):
    """Weighted BCE averaged over each video's real frames, then over videos."""

    def __init__(self, *, positive_weights: Tensor):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss(pos_weight=positive_weights, reduction="none")

    def forward(self, logits: Tensor, targets: Tensor, mask: Tensor) -> Tensor:
        frame_loss = self.loss(logits, targets).mean(dim=-1)
        video_loss = (frame_loss * mask).sum(dim=1) / mask.sum(dim=1)
        return video_loss.mean()


class FrameROIT0Loss(nn.Module):
    """Weighted ROI BCE over frames plus t0 cross-entropy over frame positions."""

    def __init__(self, *, roi_positive_weight: Tensor, t0_weight: float):
        super().__init__()
        self.register_buffer("roi_positive_weight", roi_positive_weight)
        self.t0_weight = t0_weight

    def forward(
        self, logits: Tensor, targets: Tensor, t0: Tensor, lengths: list[int]
    ) -> dict[str, Tensor]:
        roi_loss = F.binary_cross_entropy_with_logits(
            logits[:, [ROI_COLUMN]],
            targets,
            pos_weight=self.roi_positive_weight,
        )

        # t0 is a softmax over each video's frames. A missing t0 (-1)
        # contributes zero, and the mean is over all videos in the batch.
        video_logits = logits[:, T0_COLUMN].split(lengths)
        t0_losses = [
            F.cross_entropy(
                frames.unsqueeze(0),
                position.view(1),
                ignore_index=-1,
                reduction="sum",
            )
            for frames, position in zip(video_logits, t0)
        ]
        t0_loss = torch.stack(t0_losses).mean()
        return {
            "loss": roi_loss + self.t0_weight * t0_loss,
            "roi_loss": roi_loss,
            "t0_loss": t0_loss,
        }


def training_targets(videos, target_indices) -> Tensor:
    return torch.cat([video["target"][:, target_indices] for video in videos])
