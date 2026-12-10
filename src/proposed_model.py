"""Module 4: Proposed architecture - OSR-MLP (Outlier-robust SE-Residual MLP).

Built to fix the failure modes found in the Lab 3 gap analysis:

  Gap 3  heavy-tailed inputs (up to ~78 std) make training unstable
         -> (1) Dual-view robust stem: the network sees BOTH the standardised
            features x and their signed-log compression asinh(x) (concatenated,
            28 inputs). asinh tames the 20-78 std outliers, while raw x keeps the
            near-linear relation between chemistry and WQI (Lab 3 limitation:
            a linear regression recovers WQI with R2 = 1.0) intact.
  Gap 1  rare classes (Excellent, Good) are missed, plain MLP treats all
         features alike
         -> (2) Squeeze-and-Excitation (SE) recalibration inside each residual
            block: the network learns a per-sample gate (0..1) for each hidden
            channel, so it can emphasise the chemistry that matters for a sample
  Gap 4  depth alone did not help (and LayerNorm hurt the Residual MLP) -> small
         network, residual skip paths with a learnable ReZero gate, no LayerNorm
  Gap 2  errors are on neighbouring classes, but cross-entropy treats labels as
         unrelated
         -> (3) Optional ordinal-aware loss: class-weighted cross-entropy + expected
            rank-distance penalty. It was implemented and tested (lam = 0.25, 0.5,
            1.0) but did NOT improve validation macro-F1 (0.975-0.980 vs 0.981 for
            lam = 0), so the final model uses lam = 0. It stays in the code and in
            the ablation table as a documented negative result.
  Training: ReduceLROnPlateau (halve LR after 4 epochs without val improvement)
            lets the model converge finely on an exact-formula target.

Every component can be switched off with a flag so that src/ablation_study.py
can measure its individual contribution.

IMPORTANT label order: the label encoder is alphabetical, so the integer labels
are NOT in quality order. The true order (best -> worst) is
    Excellent(0) < Good(1) < Poor(2) < Very Poor yet Drinkable(4) < Unsuitable(3)
which is why LABEL_RANK below is [0, 1, 2, 4, 3] and not [0, 1, 2, 3, 4].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# rank of each integer label on the quality scale (see docstring)
LABEL_RANK = [0, 1, 2, 4, 3]


class SEBlock(nn.Module):
    """Squeeze-and-Excitation for vectors: width -> width/r -> width -> sigmoid gate."""

    def __init__(self, width: int, reduction: int = 4):
        super().__init__()
        hidden = max(width // reduction, 4)
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.fc2(F.relu(self.fc1(x))))
        return x * gate


class ResSEBlock(nn.Module):
    """ReZero-style residual block with SE gate and NO normalisation layer.

        out = x + alpha * SE( Linear-ReLU-Dropout-Linear (x) )      (alpha starts at 0)

    Why no LayerNorm? The WQI label is a weighted sum of concentration
    *magnitudes*; LayerNorm divides every sample by its own scale and so throws
    that magnitude away (Lab 3: LayerNorm Residual MLP 96.9% vs plain MLP 98.9%).
    The learnable scalar alpha (ReZero, Bachlechner et al. 2021) keeps deep
    residual stacks stable without any normalisation layer.
    """

    def __init__(self, width: int, dropout: float, use_se: bool, use_residual: bool):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, width))
        self.se = SEBlock(width) if use_se else nn.Identity()
        self.use_residual = use_residual
        self.alpha = nn.Parameter(torch.zeros(1)) if use_residual else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.se(self.body(x))
        return x + self.alpha * out if self.use_residual else F.relu(out)


class OSRMLP(nn.Module):
    """Proposed model. Input (batch, 14) standardised features -> (batch, 5) logits."""

    def __init__(self, in_features: int = 14, num_classes: int = 5, width: int = 64,
                 n_blocks: int = 2, dropout: float = 0.1, use_asinh: bool = True,
                 use_se: bool = True, use_residual: bool = True):
        super().__init__()
        self.use_asinh = use_asinh
        stem_in = in_features * 2 if use_asinh else in_features
        self.stem = nn.Sequential(nn.Linear(stem_in, width), nn.ReLU())
        self.blocks = nn.Sequential(
            *[ResSEBlock(width, dropout, use_se, use_residual) for _ in range(n_blocks)])
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_asinh:
            x = torch.cat([x, torch.asinh(x)], dim=1)   # raw view + outlier-robust view
        return self.head(self.blocks(self.stem(x)))


class OrdinalWeightedCE(nn.Module):
    """Class-weighted CE + lam * expected rank distance.

    expected distance = sum_k p_k * |rank(k) - rank(y)| / (n_classes - 1)
    A prediction two quality levels away costs twice as much as one level away.
    lam = 0 gives exactly the baseline loss (weighted cross-entropy).
    """

    def __init__(self, class_weights: torch.Tensor, lam: float = 0.5):
        super().__init__()
        self.register_buffer("w", class_weights.float())
        self.register_buffer("rank", torch.tensor(LABEL_RANK, dtype=torch.float32))
        self.lam = lam

    def forward(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, y, weight=self.w)
        if self.lam == 0:
            return ce
        p = F.softmax(logits, dim=1)
        dist = (self.rank.unsqueeze(0) - self.rank[y].unsqueeze(1)).abs() / (len(LABEL_RANK) - 1)
        wy = self.w[y]
        ordinal = ((p * dist).sum(dim=1) * wy).sum() / wy.sum()
        return ce + self.lam * ordinal


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = OSRMLP()
    x = torch.randn(8, 14)
    print("logits:", tuple(m(x).shape), "| params:", count_parameters(m))
    for flag in ("use_asinh", "use_se", "use_residual"):
        print(f"without {flag}:", count_parameters(OSRMLP(**{flag: False})))
