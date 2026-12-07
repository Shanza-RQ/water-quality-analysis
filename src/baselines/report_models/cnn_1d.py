"""Baseline 3: 1D-CNN.

The 14 chemical features are treated as a 1-channel sequence of length 14, shape
(batch, 1, 14). Convolution filters slide over neighbouring features.

Note: the feature order in the CSV is arbitrary (it is not a real sequence), so the
"local pattern" assumption of a CNN is only loosely justified for tabular data.
This is discussed as a limitation in the report.
"""

from typing import Sequence

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    """Two Conv1d blocks (Conv -> BatchNorm -> ReLU -> MaxPool) and a dense classifier."""

    def __init__(
        self,
        in_features: int = 14,
        num_classes: int = 5,
        channels: Sequence[int] = (32, 64),
        kernel_size: int = 3,
        hidden: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        pad = kernel_size // 2  # keeps the length unchanged before pooling
        blocks = []
        prev_ch, length = 1, in_features
        for ch in channels:
            blocks += [
                nn.Conv1d(prev_ch, ch, kernel_size, padding=pad),
                nn.BatchNorm1d(ch),
                nn.ReLU(),
                nn.MaxPool1d(2),
            ]
            prev_ch, length = ch, length // 2
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(prev_ch * length, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 14) -> logits (batch, num_classes)."""
        return self.classifier(self.features(x.unsqueeze(1)))
