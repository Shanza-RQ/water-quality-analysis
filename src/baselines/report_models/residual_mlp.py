"""Baseline 2: Residual MLP (MLP with skip connections, ResNet style).

Each residual block computes  out = ReLU(x + F(x))  where F is
Linear -> LayerNorm -> ReLU -> Dropout -> Linear -> LayerNorm.
The skip connection lets gradients flow directly to earlier layers.

Design note: LayerNorm is used instead of BatchNorm. The scaled water-quality features
contain extreme outliers (up to ~78 standard deviations), and BatchNorm statistics
computed over a mini-batch made training unstable (validation loss jumped between
0.30 and 0.59 from epoch to epoch). LayerNorm normalizes each sample on its own, so
one outlier cannot disturb the rest of the batch.
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """Two linear layers plus an identity skip connection."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.body(x))  # skip connection


class ResidualMLP(nn.Module):
    """Input projection -> N residual blocks -> classifier head."""

    def __init__(
        self,
        in_features: int = 14,
        num_classes: int = 5,
        width: int = 64,
        n_blocks: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, width), nn.LayerNorm(width), nn.ReLU()
        )
        self.blocks = nn.Sequential(*[ResidualBlock(width, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (batch, num_classes)."""
        return self.head(self.blocks(self.input_proj(x)))
