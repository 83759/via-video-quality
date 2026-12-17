"""Shared training and validation operations for a whole-frame DINOv2 ROI head."""

import numpy as np
import torch
from torch import nn

from data import TARGET_NAMES
from experiments.common import positive_weights
from experiments.thresholds import set_validation_thresholds


def roi_loss(loader, *, power: float) -> nn.BCEWithLogitsLoss:
    targets = torch.cat([target for *_, target in loader.dataset])
    weights = positive_weights(targets, power=power).view(1)
    return nn.BCEWithLogitsLoss(pos_weight=weights)


def roi_optimizer(method, *, head_lr: float, backbone_lr: float, weight_decay: float):
    """Use a separate learning rate for the unfrozen backbone blocks."""
    model = method.model
    backbone = [
        parameter
        for parameter in model.backbone.parameters()
        if parameter.requires_grad
    ]
    groups = [{"params": model.head.parameters(), "lr": head_lr}]
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def tune_roi_threshold(method, videos) -> None:
    """Calibrate the ROI decision on the corresponding validation label column."""
    roi = TARGET_NAMES.index("roi")
    targets = np.concatenate([video["target"][:, roi : roi + 1] for video in videos])
    scores = np.concatenate(
        [method.predict(video["images"], video["extra"]).scores for video in videos]
    )
    set_validation_thresholds(method, targets, scores)
