"""Shared image features followed by a separate CNN branch for each label."""

import torch
from torch import nn


class BranchedCNN(nn.Module):
    def __init__(self, target_names: tuple[str, ...], dropout: float):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.branches = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Conv2d(32, 64, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2, 2),
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(),
                    nn.Dropout(dropout),
                    nn.Linear(64, 1),
                )
                for name in target_names
            }
        )

    def forward(self, images):
        features = self.shared(images)
        return torch.cat([branch(features) for branch in self.branches.values()], dim=1)
