"""
Baseline 2: Residual MLP
Owner: Sadia Akhtar (027)

Architecture:
    Linear(14,64) -> LayerNorm(64) -> ReLU            (input projection)
    2 x ResidualBlock(64):
        x -> Linear -> LayerNorm -> ReLU -> Dropout -> Linear -> LayerNorm
        out = ReLU(x + block(x))                      (skip connection)
    Linear(64,5) -> logits

Why LayerNorm and not BatchNorm?
    The scaled features contain extreme outliers (up to ~78 std). BatchNorm
    uses batch statistics, so a batch with an outlier made training unstable
    (val loss jumping 0.30 <-> 0.59). LayerNorm normalises each sample on its
    own, so it does not depend on the other samples in the batch.
"""

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))  # skip connection: input added to output


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int = 14, num_classes: int = 5,
                 hidden_dim: int = 64, num_blocks: int = 2, dropout: float = 0.2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 14) float32  ->  (batch, 5) logits
        return self.head(self.blocks(self.input_proj(x)))


def count_parameters(model: nn.Module) -> int:
    """Total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = ResidualMLP()
    x = torch.randn(8, 14)
    out = model(x)
    print(model)
    print("Output shape:", tuple(out.shape))        # (8, 5)
    print("Parameters  :", count_parameters(model))  # 18,565
