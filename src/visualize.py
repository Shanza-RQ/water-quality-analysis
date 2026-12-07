"""
AIC380 Lab Assignment 3 - Plots for the Technical Report

Run (repo root se):  python src/visualize.py   (evaluate_baselines.py ke BAAD)

Outputs (experiments/):
  baseline_comparison.png                 Figure 1: Macro-F1 / params / latency + per-class F1 heatmap
  confusion_matrices/<model>.png          Figure 2: har model ka confusion matrix (count + % of true class)
  confusion_matrices/all_models.png       Figure 2: 2x2 combined
  training_curves/<model>.png             Figure 3: train vs val loss, best epoch marked
  training_curves/all_models.png          Figure 3: 2x2 combined

Inputs:
  experiments/test_results.json           (evaluate_baselines.py banata hai)
  saved_models/preprocessors/class_map.json
  experiments/training_history/<model>.json   {"train_loss": [...], "val_loss": [...], "best_epoch": int}
     -> ye file train_baselines.py ko likhni chahiye. Na mile to Figure 3 us model ke liye skip.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # bina screen ke bhi plot save ho
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"
MODEL_ORDER = ["mlp", "residual_mlp", "cnn_1d", "tabnet"]
DISPLAY = {"mlp": "MLP", "residual_mlp": "Residual MLP", "cnn_1d": "1D-CNN", "tabnet": "TabNet"}
COLORS = ["#2a7de1", "#f5742f", "#6c4de6", "#0a8a1f"]
SHORT_CLASS = {"Unsuitable for Drinking": "Unsuitable", "Very Poor yet Drinkable": "Very Poor"}


def load_inputs():
    with open(EXP / "test_results.json") as f:
        results = json.load(f)
    with open(ROOT / "saved_models" / "preprocessors" / "class_map.json") as f:
        class_map = json.load(f)
    classes = [SHORT_CLASS.get(class_map[str(i)], class_map[str(i)]) for i in range(len(class_map))]
    return results, classes


def fig1_comparison(results, classes):
    """Figure 1: teen bar charts + per-class F1 heatmap."""
    names = [DISPLAY[m] for m in MODEL_ORDER]
    f1 = [results[m]["macro_f1"] for m in MODEL_ORDER]
    params_m = [results[m]["parameter_count"] / 1e6 for m in MODEL_ORDER]
    lat = [results[m]["latency_ms"] for m in MODEL_ORDER]

    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
    for i, (vals, title, fmt) in enumerate([
        (f1, "Macro-F1 (higher is better)", "{:.3f}"),
        (params_m, "Parameters (millions)", "{:.4f}"),
        (lat, "Latency (ms per sample, 1 CPU thread)", "{:.3f}"),
    ]):
        ax = fig.add_subplot(gs[0, i])
        bars = ax.bar(names, vals, color=COLORS, width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), fmt.format(v),
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        if i == 0:
            ax.set_ylim(0, 1.05)

    ax = fig.add_subplot(gs[1, :])
    per_class = np.array([results[m]["per_class_f1"] for m in MODEL_ORDER])
    sns.heatmap(per_class, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=classes, yticklabels=names, ax=ax, cbar=True)
    ax.set_title("Per-class F1 on the test set", fontsize=10)
    fig.suptitle("Baseline comparison on the held-out test set", fontweight="bold")
    fig.tight_layout()
    fig.savefig(EXP / "baseline_comparison.png", dpi=150)
    plt.close(fig)


def _draw_cm(ax, cm, classes, title):
    cm = np.array(cm)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    annot = np.array([[f"{cm[i, j]}\n{pct[i, j]:.0f}%" for j in range(cm.shape[1])]
                      for i in range(cm.shape[0])])
    sns.heatmap(pct, annot=annot, fmt="", cmap="Blues", vmin=0, vmax=100, cbar=False,
                xticklabels=classes, yticklabels=classes, ax=ax, annot_kws={"fontsize": 7})
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.tick_params(axis="y", rotation=0, labelsize=8)


def fig2_confusion(results, classes):
    """Figure 2: confusion matrices (cell = count + % of the true class)."""
    out = EXP / "confusion_matrices"
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, m in zip(axes.ravel(), MODEL_ORDER):
        _draw_cm(ax, results[m]["confusion_matrix"], classes, DISPLAY[m])
        single, sax = plt.subplots(figsize=(5.5, 4.5))
        _draw_cm(sax, results[m]["confusion_matrix"], classes, f"{DISPLAY[m]} - test set")
        single.tight_layout()
        single.savefig(out / f"{m}.png", dpi=150)
        plt.close(single)
    fig.suptitle("Confusion matrices on the test set (cell = count and % of the true class)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "all_models.png", dpi=150)
    plt.close(fig)


def fig3_training_curves():
    """Figure 3: train vs val loss. History files train_baselines.py se aati hain."""
    hist_dir = EXP / "training_history"
    out = EXP / "training_curves"
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    drawn = 0
    for ax, m in zip(axes.ravel(), MODEL_ORDER):
        path = hist_dir / f"{m}.json"
        if not path.exists():
            ax.set_title(f"{DISPLAY[m]} (history file missing)", fontsize=9)
            ax.axis("off")
            print(f"[WARN] {path} nahi mila - {DISPLAY[m]} ka training curve skip")
            continue
        h = json.load(open(path))
        epochs = np.arange(1, len(h["train_loss"]) + 1)
        for a in (ax, None):
            if a is None:
                single, a = plt.subplots(figsize=(5.5, 4))
            a.plot(epochs, h["train_loss"], "--", color="gray", label="Training loss")
            a.plot(epochs, h["val_loss"], color=COLORS[MODEL_ORDER.index(m)], label="Validation loss")
            if h.get("best_epoch"):
                a.axvline(h["best_epoch"], color="k", ls=":", lw=1, label=f"best epoch {h['best_epoch']}")
            a.set_yscale("log")
            a.set_xlabel("Epoch")
            a.set_ylabel("Cross-entropy loss (log scale)")
            a.set_title(DISPLAY[m], fontsize=10)
            a.legend(fontsize=7)
            a.grid(alpha=0.3)
            if a is not ax:
                single.tight_layout()
                single.savefig(out / f"{m}.png", dpi=150)
                plt.close(single)
        drawn += 1
    fig.suptitle("Training vs validation loss (evaluated after each epoch)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "all_models.png", dpi=150)
    plt.close(fig)
    return drawn


def main():
    results, classes = load_inputs()
    fig1_comparison(results, classes)
    print(f"[SAVED] {EXP / 'baseline_comparison.png'}")
    fig2_confusion(results, classes)
    print(f"[SAVED] {EXP / 'confusion_matrices'}/")
    n = fig3_training_curves()
    print(f"[SAVED] {EXP / 'training_curves'}/ ({n}/4 models ki history mili)")


if __name__ == "__main__":
    main()
