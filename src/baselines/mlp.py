"""
Baseline 1: Standard MLP (Multi-Layer Perceptron)
Owner: Sadia Akhtar (027)

Architecture (14 -> 128 -> 64 -> 32 -> 5):
    Linear(14,128) -> ReLU -> Dropout(0.3)
    Linear(128,64) -> ReLU -> Dropout(0.3)
    Linear(64,32)  -> ReLU -> Dropout(0.2)
    Linear(32,5)   -> logits

Output are raw logits (NOT softmax), because nn.CrossEntropyLoss applies
log-softmax internally. Use torch.softmax(logits, dim=1) only for probabilities
(e.g. ROC-AUC).
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim: int = 14, num_classes: int = 5,
                 hidden_dims=(128, 64, 32), dropouts=(0.3, 0.3, 0.2)):
        super().__init__()
        assert len(hidden_dims) == len(dropouts), "hidden_dims and dropouts must match"

        layers = []
        prev = input_dim
        for h, p in zip(hidden_dims, dropouts):
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(p)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))  # output layer (logits)

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, 14) float32  ->  (batch, 5) logits
        return self.net(x)


def count_parameters(model: nn.Module) -> int:
    """Total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = MLP()
    x = torch.randn(8, 14)
    out = model(x)
    print(model)
    print("Output shape:", tuple(out.shape))        # (8, 5)
    print("Parameters  :", count_parameters(model))  # 12,421
