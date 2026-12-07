"""Baseline 1: Standard MLP (fully connected network).

Input (14 chemical features) -> Linear -> ReLU -> Dropout, repeated for each hidden
layer -> Linear -> 5 class logits.
"""

from typing import Sequence

import torch
import torch.nn as nn


class MLP(nn.Module):
    """Plain feed-forward network: the simplest deep-learning baseline."""

    def __init__(
        self,
        in_features: int = 14,
        num_classes: int = 5,
        hidden: Sequence[int] = (128, 64, 32),
        dropout: Sequence[float] = (0.3, 0.3, 0.2),
    ):
        super().__init__()
        assert len(hidden) == len(dropout), "one dropout rate per hidden layer"
        layers = []
        prev = in_features
        for width, p in zip(hidden, dropout):
            layers += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(p)]
            prev = width
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch, num_classes)."""
        return self.net(x)
