"""Module 5: ablation study of the proposed OSR-MLP.

Every variant uses the SAME data split, the SAME optimizer (Adam, lr 1e-3, batch 64,
early stopping patience 10) and the same 5 seeds (42-46); only ONE factor changes.

  A  Full proposed model
  B  w/o SE recalibration            (primary structural component)
  C  w/o dual-view asinh stem        (secondary structural component)
  D  w/o residual skip (ReZero) path (structural)
  E  w/o LR scheduler                (training enhancement)
  F  A + ordinal loss (lam 0.5)      (extra: tested during design, rejected on validation)

Reference: the Lab 3 MLP baseline re-trained with the same 5 seeds, so that the main
competitor also has a mean +/- std (Lab 3 reported a single seed).

Outputs: saved_models/ablations/*.pt (seed 42 of each variant),
         experiments/lab4_ablation_table.csv, experiments/lab4_ablation_runs.csv,
         experiments/lab4_ablation_delta.png
The test set is read here, once, after all design choices were fixed on validation.
"""

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("TORCH_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.metrics import evaluate_model  # noqa: E402
from src.proposed_model import LABEL_RANK, OSRMLP  # noqa: E402
from src.train_proposed import (CFG, DEFAULT_MODEL_ARGS, load_class_weights,  # noqa: E402
                                load_train_val, save_checkpoint, train_one)
from src.baselines.report_models.mlp import MLP  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
BASE = DEFAULT_MODEL_ARGS
VARIANTS = {
    # key: (label, model_args, lam, use_sched, model_cls)
    "A_full":        ("A  Full proposed model",              BASE, 0.0, True, OSRMLP),
    "B_no_se":       ("B  w/o SE recalibration",             dict(BASE, use_se=False), 0.0, True, OSRMLP),
    "C_no_dualview": ("C  w/o dual-view asinh stem",         dict(BASE, use_asinh=False), 0.0, True, OSRMLP),
    "D_no_residual": ("D  w/o residual (ReZero) skip",       dict(BASE, use_residual=False), 0.0, True, OSRMLP),
    "E_no_sched":    ("E  w/o LR scheduler",                 BASE, 0.0, False, OSRMLP),
    "F_ordinal":     ("F  A + ordinal loss (lam 0.5)",       BASE, 0.5, True, OSRMLP),
    "REF_mlp":       ("Ref: Lab 3 MLP, same protocol",       dict(in_features=14, num_classes=5), 0.0, False, MLP),
}
RANK = np.array(LABEL_RANK)


def load_test():
    df = pd.read_csv(ROOT / CFG["data"]["processed_path"] / "test.csv")
    t = CFG["data"]["target"]
    return df.drop(columns=[t]).values.astype(np.float32), df[t].values.astype(int)


def run_one(task):
    key, seed = task
    label, margs, lam, sched, cls = VARIANTS[key]
    state, info, _ = train_one(margs, lam, seed, use_sched=sched, model_cls=cls)
    model = cls(**margs); model.load_state_dict(state); model.eval()
    X, y = load_test()
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    res = evaluate_model(lambda a: probs, X, y, measure_latency=False)
    cm = np.array(res["confusion_matrix"])
    idx = np.arange(5)
    mean_rank_err = float((cm * np.abs(RANK[idx][:, None] - RANK[idx][None, :])).sum() / cm.sum())
    if seed == SEEDS[0] and key != "REF_mlp":
        save_checkpoint(ROOT / "saved_models" / "ablations" / f"{key}.pt", state, margs, info)
    return dict(variant=key, label=label, seed=seed, params=info["parameter_count"],
                best_epoch=info["best_epoch"], accuracy=res["accuracy"], macro_f1=res["macro_f1"],
                weighted_f1=res["weighted_f1"], macro_recall=res["macro_recall"],
                roc_auc=res["roc_auc_ovr"], recall_excellent=res["per_class_recall"][0],
                recall_good=res["per_class_recall"][1], mean_rank_error=mean_rank_err)


def main():
    tasks = [(k, s) for k in VARIANTS for s in SEEDS]
    with Pool(2) as pool:
        rows = pool.map(run_one, tasks, chunksize=1)
    exp = ROOT / CFG["paths"]["experiments"]
    runs = pd.DataFrame(rows)
    runs.to_csv(exp / "lab4_ablation_runs.csv", index=False)

    metrics = ["accuracy", "macro_f1", "weighted_f1", "macro_recall", "roc_auc",
               "recall_excellent", "recall_good", "mean_rank_error"]
    g = runs.groupby("variant", sort=False)
    mean, std = g[metrics].mean(), g[metrics].std(ddof=1)
    full = mean.loc["A_full"]
    table = pd.DataFrame({"Variant": g["label"].first(), "Params": g["params"].first()})
    for m in metrics:
        table[f"{m}_mean"] = mean[m].round(4)
        table[f"{m}_std"] = std[m].round(4)
    for m in ("accuracy", "macro_f1"):
        table[f"delta_{m}_vs_full"] = (mean[m] - full[m]).round(4)
    table.to_csv(exp / "lab4_ablation_table.csv")
    print(table[["Variant", "Params", "accuracy_mean", "accuracy_std", "macro_f1_mean",
                 "macro_f1_std", "delta_macro_f1_vs_full"]].to_string())
    plot_delta(table, exp / "lab4_ablation_delta.png")
    print(paired_tests(runs, exp / "lab4_ablation_paired_tests.csv").to_string(index=False))


def paired_tests(runs: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Paired t-test over the 5 shared seeds: full model (A) vs every other variant."""
    from scipy import stats
    A = runs[runs.variant == "A_full"].set_index("seed")
    out = []
    for v in runs.variant.unique():
        if v == "A_full":
            continue
        V = runs[runs.variant == v].set_index("seed")
        for m in ("accuracy", "macro_f1"):
            d = A[m] - V[m]
            out.append({"variant": v, "metric": m, "mean_diff_A_minus_variant": round(float(d.mean()), 4),
                        "seeds_A_wins": int((d > 0).sum()), "paired_t_p": round(float(stats.ttest_rel(A[m], V[m]).pvalue), 3)})
    df = pd.DataFrame(out); df.to_csv(path, index=False)
    return df


def plot_delta(table: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = table.drop(index="A_full")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, m, title in zip(axes, ("accuracy", "macro_f1"), ("Δ Accuracy vs full model", "Δ Macro-F1 vs full model")):
        vals = t[f"delta_{m}_vs_full"].values * 100
        errs = t[f"{m}_std"].values * 100
        colors = ["#c0392b" if v < 0 else "#2e86c1" for v in vals]
        ax.barh(t["Variant"].str.replace("  ", " "), vals, xerr=errs, color=colors, capsize=3)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("change in percentage points (5-seed mean; bar = std)")
        ax.set_title(title); ax.invert_yaxis()
    plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()


if __name__ == "__main__":
    if "--stats-only" in sys.argv:      # re-make plot + paired tests from saved runs (no training)
        runs = pd.read_csv(ROOT / CFG["paths"]["experiments"] / "lab4_ablation_runs.csv")
        print(paired_tests(runs, ROOT / CFG["paths"]["experiments"] / "lab4_ablation_paired_tests.csv"))
    else:
        main()
