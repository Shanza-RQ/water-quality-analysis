"""Figures for the Lab 4 report: architecture diagram with tensor shapes, SHAP plots.

Global SHAP uses 150 random test samples (reporting only; inference.py itself never
touches the dataset).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.inference import EXAMPLE_SAMPLE, ModelPredictor  # noqa: E402

EXP = ROOT / "experiments"


def architecture_diagram(path):
    fig, ax = plt.subplots(figsize=(11, 3.7)); ax.axis("off"); ax.set_xlim(0, 22); ax.set_ylim(0, 7.4)
    def box(x, w, title, sub, color):
        ax.add_patch(FancyBboxPatch((x, 2.2), w, 2.6, boxstyle="round,pad=0.05", fc=color, ec="#333", lw=1))
        ax.text(x + w / 2, 4.15, title, ha="center", va="center", fontsize=8.2, fontweight="bold")
        ax.text(x + w / 2, 3.25, sub, ha="center", va="center", fontsize=7)
    def shape(x, t):
        ax.text(x, 1.55, t, ha="center", fontsize=7.5, color="#b03a2e", fontweight="bold")
    def arrow(x0, x1):
        ax.annotate("", xy=(x1, 3.5), xytext=(x0, 3.5), arrowprops=dict(arrowstyle="->", lw=1.2))
    box(0.2, 2.6, "Input", "standardised\nfeatures x", "#eaf2f8"); shape(1.5, "(B, 14)")
    arrow(2.8, 3.4)
    box(3.4, 3.3, "Dual-view stem", "[ x , asinh(x) ]\nLinear 28→64, ReLU", "#fdebd0"); shape(5.05, "(B, 28) → (B, 64)")
    arrow(6.7, 7.3)
    box(7.3, 4.6, "ReZero-SE block ×2", "h + α·SE( Lin64–ReLU–\nDrop0.1–Lin64 )\nSE: 64→16→64, sigmoid gate", "#d5f5e3")
    shape(9.6, "(B, 64) → (B, 64)")
    arrow(11.9, 12.5)
    box(12.5, 3.0, "Head", "Linear 64→5", "#e8daef"); shape(14.0, "(B, 5) logits")
    arrow(15.5, 16.1)
    box(16.1, 2.7, "Softmax", "5 class\nprobabilities", "#eaf2f8"); shape(17.45, "(B, 5)")
    ax.text(11, 6.75, "OSR-MLP: Outlier-robust SE-Residual MLP (23,079 parameters)", ha="center", fontsize=10.5, fontweight="bold")
    ax.text(11, 5.8, "α: learnable scalar per block, initialised at 0 (ReZero); skip path h → h + α·F(h); no LayerNorm", ha="center", fontsize=8)
    ax.text(19.7, 3.5, "B = batch\nsize", ha="center", fontsize=7.5, color="#555")
    plt.tight_layout(); plt.savefig(path, dpi=170); plt.close()


def shap_figures():
    pred = ModelPredictor()
    pred.plot_explanation(EXAMPLE_SAMPLE, EXP / "lab4_shap_example.png")
    cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
    df = pd.read_csv(ROOT / cfg["data"]["processed_path"] / "test.csv")
    Xs = df[pred.features].values
    idx = np.random.RandomState(0).choice(len(Xs), 150, replace=False)
    raw = Xs[idx] * pred.scaler.scale_ + pred.scaler.mean_
    imp = np.zeros(len(pred.features))
    for r in raw:
        sv = pred.explain(r)["shap_values"]
        imp += np.array([abs(sv[f]) for f in pred.features])
    imp /= len(raw)
    order = np.argsort(imp)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.barh(np.array(pred.features)[order], imp[order], color="#2e86c1")
    ax.set_xlabel("mean |SHAP| (probability of the predicted class), 150 test samples")
    ax.set_title("Global feature importance of the proposed model")
    plt.tight_layout(); plt.savefig(EXP / "lab4_shap_global.png", dpi=150); plt.close()
    pd.Series(imp, index=pred.features).sort_values(ascending=False).round(4).to_csv(EXP / "lab4_shap_global.csv")
    print(pd.Series(imp, index=pred.features).sort_values(ascending=False).round(3).to_dict())


def training_curve(path):
    import json
    h = json.load(open(EXP / "training_history" / "proposed.json"))
    ep = np.arange(1, len(h["val_loss"]) + 1)
    best = int(np.argmin(h["val_loss"])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    axes[0].plot(ep, h["train_loss"], label="train loss"); axes[0].plot(ep, h["val_loss"], label="validation loss (weighted CE)")
    axes[0].set(xlabel="epoch", ylabel="loss", title="Loss"); axes[0].set_yscale("log")
    axes[1].plot(ep, h["train_acc"], label="train accuracy"); axes[1].plot(ep, h["val_acc"], label="validation accuracy")
    axes[1].set(xlabel="epoch", ylabel="accuracy", title="Accuracy", ylim=(0.9, 1.0))
    for ax in axes:
        ax.axvline(best, color="gray", ls="--", lw=0.9, label=f"saved best epoch ({best})"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


if __name__ == "__main__":
    training_curve(EXP / "lab4_training_curve.png")
    architecture_diagram(EXP / "lab4_architecture.png")
    shap_figures()
