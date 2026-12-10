"""
AIC380 Lab Assignment 4 - Evaluation: master comparison, curves, failure audit, paired t-tests

Run (repo root se):  python src/compare_models.py

Roman Urdu:
  Ye script 4 Lab 3 baselines + proposed OSR-MLP ko BILKUL ek hi test set aur ek hi
  src/metrics.py se evaluate karti hai (fair comparison). Test set sirf yahan "read" hota hai;
  model ke designs validation par pehle hi fix ho chuke the.

Outputs (experiments/):
  lab4_master_comparison.csv       Table 1: baselines + proposed
  lab4_confusion_matrix.png        proposed model ka confusion matrix
  lab4_roc_pr_curves.png           one-vs-rest ROC (zoomed) + precision-recall
  lab4_failure_audit.csv           5 confident-but-wrong cases + summary numbers printed
  lab4_ablation_paired_tests.csv   paired t-tests (agar per-seed ablation file maujood ho)
  lab4_ablation_delta.png          Figure 3: ablation delta plot

Dependencies (doosre teammates ke files):
  src/proposed_model.py            Sadia: class OSRMLP(**model_args)
  src/baselines/registry.py        load_model(name, ckpt_path)
  experiments/lab4_ablation_runs.csv   ablation_study.py se: har (variant, seed) ki ek row
        columns: variant, seed, accuracy, macro_f1   (variant: A_full, B_no_se, ..., REF_mlp)
        -> ye file na ho to sirf paired-test/delta-plot wala hissa skip hota hai.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluate_baselines import DISPLAY_NAMES, MODEL_ORDER, load_baseline, load_config, load_test_set  # noqa: E402
from src.metrics import (  # noqa: E402
    as_predict_proba, count_parameters, evaluate_model, file_size_mb, sha256_of, torch_predict_proba,
)
from src.visualize import _draw_cm  # noqa: E402

EXP = ROOT / "experiments"
# label (alphabetical encoding) -> quality rank. True order: Excellent < Good < Poor < Very Poor < Unsuitable
RANK = np.array([0, 1, 2, 4, 3])
WQI_THRESHOLDS = np.array([50.0, 100.0, 200.0, 300.0])
SHORT = {"Unsuitable for Drinking": "Unsuitable", "Very Poor yet Drinkable": "Very Poor"}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_proposed(manifest: dict):
    """Proposed model ko checkpoint se reload karta hai (SHA-256 verify ke baad)."""
    from src.proposed_model import OSRMLP  # Sadia ka file

    entry = manifest["proposed"]
    path = ROOT / "saved_models" / entry["filename"]
    assert sha256_of(path) == entry["sha256"], "proposed checkpoint ka SHA-256 manifest se match nahi karta"
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = OSRMLP(**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, path, entry


def table_row(category, name, res, params, ) -> dict:
    return {
        "Category": category, "Model": name,
        "Params_M": round(params / 1e6, 4),
        "Accuracy": round(res["accuracy"], 4),
        "Macro_Precision": round(res["macro_precision"], 4),
        "Macro_Recall": round(res["macro_recall"], 4),
        "Macro_F1": round(res["macro_f1"], 4),
        "ROC_AUC": round(res["roc_auc_ovr"], 4),
        "Recall_Excellent": round(res["per_class_recall"][0], 3),
        "Recall_Good": round(res["per_class_recall"][1], 3),
        "Latency_ms": round(res["latency_ms"], 3),
    }


# --------------------------------------------------------------------------
# 1. Master comparison
# --------------------------------------------------------------------------
def master_comparison(config, manifest, X, y):
    rows, probs = [], {}
    baselines_dir = ROOT / config["paths"]["baselines"]
    for i, name in enumerate(MODEL_ORDER, 1):
        entry = manifest[name]
        ckpt = baselines_dir / entry["filename"]
        assert sha256_of(ckpt) == entry["sha256"], f"{name}: SHA-256 mismatch"
        model = load_baseline(name, ckpt)
        pp = as_predict_proba(model)
        res = evaluate_model(pp, X, y)
        params = count_parameters(model) or entry["parameter_count"]
        rows.append(table_row(f"Baseline {i}", DISPLAY_NAMES[name], res, params))
        probs[name] = pp(X)
        print(f"[EVAL] {DISPLAY_NAMES[name]:13s} acc={res['accuracy']:.4f} macroF1={res['macro_f1']:.4f}")

    model, path, entry = load_proposed(manifest)
    pp = torch_predict_proba(model)
    res = evaluate_model(pp, X, y)
    rows.append(table_row("Proposed (Ours)", "Proposed OSR-MLP", res, count_parameters(model)))
    probs["proposed"] = pp(X)
    print(f"[EVAL] {'Proposed':13s} acc={res['accuracy']:.4f} macroF1={res['macro_f1']:.4f}")

    table = pd.DataFrame(rows)
    table.to_csv(EXP / "lab4_master_comparison.csv", index=False)
    print("\n" + table.to_string(index=False))
    return res, probs


# --------------------------------------------------------------------------
# 2. Confusion matrix + ROC / PR
# --------------------------------------------------------------------------
def plot_confusion(res, classes):
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    _draw_cm(ax, res["confusion_matrix"], classes,
             "Proposed OSR-MLP: test confusion matrix\n(count and % of true class)")
    fig.tight_layout()
    fig.savefig(EXP / "lab4_confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_roc_pr(p, y, classes):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for k, cname in enumerate(classes):
        yk = (y == k).astype(int)
        fpr, tpr, _ = roc_curve(yk, p[:, k])
        prec, rec, _ = precision_recall_curve(yk, p[:, k])
        a1.plot(fpr, tpr, label=f"{cname} (AUC {auc(fpr, tpr):.4f})")
        a2.plot(rec, prec, label=f"{cname} (AP {average_precision_score(yk, p[:, k]):.4f})")
    a1.set_xlim(0, 0.2); a1.set_ylim(0.8, 1.005)
    a1.set_xlabel("False positive rate (zoomed to 0-0.2)"); a1.set_ylabel("True positive rate")
    a1.set_title("Proposed: one-vs-rest ROC")
    a2.set_xlim(0, 1.01); a2.set_ylim(0.8, 1.005)
    a2.set_xlabel("Recall"); a2.set_ylabel("Precision")
    a2.set_title("Proposed: one-vs-rest precision-recall")
    for a in (a1, a2):
        a.legend(fontsize=7, loc="lower right"); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(EXP / "lab4_roc_pr_curves.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# 3. Five-case error audit
# --------------------------------------------------------------------------
def failure_audit(config, X, y, probs, class_map):
    prep = ROOT / config["paths"]["preprocessors"]
    test_idx = json.load(open(prep / "split_indices.json"))["test_indices"]
    raw = pd.read_csv(ROOT / config["data"]["raw_path"]).loc[test_idx].reset_index(drop=True)

    p = probs["proposed"]
    pred = p.argmax(1)
    wrong = np.flatnonzero(pred != y)
    right = np.flatnonzero(pred == y)
    dist = np.abs(raw["WQI"].to_numpy()[:, None] - WQI_THRESHOLDS[None, :]).min(1)

    neighbour = np.abs(RANK[y[wrong]] - RANK[pred[wrong]]) == 1
    extreme = (np.abs(X) > 10).any(1)
    print("\n[AUDIT] errors:", len(wrong), "of", len(y))
    print(f"[AUDIT] between neighbouring classes: {neighbour.mean() * 100:.0f}%")
    print(f"[AUDIT] median distance to nearest WQI threshold: errors {np.median(dist[wrong]):.1f} "
          f"vs correct {np.median(dist[right]):.1f}")
    print(f"[AUDIT] extreme inputs (>10 std): {extreme[wrong].mean() * 100:.1f}% of errors "
          f"({int(extreme[wrong].sum())} of {len(wrong)}) vs {extreme.mean() * 100:.1f}% of all test samples")

    # har distinct (true -> predicted) pair ki sab se confident ghalat prediction
    conf = p[np.arange(len(y)), pred]
    best = {}
    for i in wrong:
        key = (y[i], pred[i])
        if key not in best or conf[i] > conf[best[key]]:
            best[key] = i
    picks = sorted(best.values(), key=lambda i: -conf[i])[:5]

    mlp_right = probs["mlp"].argmax(1) == y
    rows = []
    for n, i in enumerate(picks, 1):
        cause = (f"WQI {raw['WQI'][i]:.1f} lies {dist[i]:.1f} from a class threshold: label flips across it, "
                 f"the model blurs the neighbouring classes.")
        if np.abs(X[i]).max() > 10:
            cause += f" Also one feature is {np.abs(X[i]).max():.0f} std from the mean (rare input)."
        rows.append({
            "#": n, "State": raw["State"][i], "Well_ID": raw["Well_ID"][i], "WQI": round(float(raw["WQI"][i]), 1),
            "True": SHORT.get(class_map[y[i]], class_map[y[i]]),
            "Predicted": SHORT.get(class_map[pred[i]], class_map[pred[i]]),
            "Confidence": round(float(conf[i]), 2), "Distance_to_threshold": round(float(dist[i]), 1),
            "Lab3_MLP_right": "yes" if mlp_right[i] else "no",
            "TDS": raw["TDS"][i], "TH": raw["TH"][i], "F": raw["F"][i], "Root_cause": cause,
        })
    audit = pd.DataFrame(rows)
    audit.to_csv(EXP / "lab4_failure_audit.csv", index=False)
    print("\n" + audit.drop(columns=["Root_cause"]).to_string(index=False))


# --------------------------------------------------------------------------
# 4. Paired t-tests + delta plot (per-seed ablation results chahiye)
# --------------------------------------------------------------------------
def paired_tests():
    path = EXP / "lab4_ablation_runs.csv"
    if not path.exists():
        print(f"\n[SKIP] {path.name} nahi mili -> paired t-tests aur delta plot skip. "
              "(ablation_study.py ko har (variant, seed) ki row save karni hai.)")
        return
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    full_key = [v for v in df["variant"].unique() if str(v).upper().startswith("A")][0]
    full = df[df["variant"] == full_key].set_index("seed").sort_index()

    rows = []
    for v in df["variant"].unique():
        if v == full_key:
            continue
        other = df[df["variant"] == v].set_index("seed").sort_index()
        seeds = full.index.intersection(other.index)
        a, b = full.loc[seeds], other.loc[seeds]
        d_acc = (b["accuracy"] - a["accuracy"]) * 100       # percentage points (variant - full)
        d_f1 = (b["macro_f1"] - a["macro_f1"]) * 100
        rows.append({
            "variant": v, "n_seeds": len(seeds),
            "acc_mean": round(b["accuracy"].mean(), 4), "acc_std": round(b["accuracy"].std(), 4),
            "f1_mean": round(b["macro_f1"].mean(), 4), "f1_std": round(b["macro_f1"].std(), 4),
            "delta_acc_pp": round(d_acc.mean(), 2), "delta_f1_pp": round(d_f1.mean(), 2),
            "delta_acc_std": round(d_acc.std(), 3), "delta_f1_std": round(d_f1.std(), 3),
            "full_wins_f1": f"{int((a['macro_f1'] > b['macro_f1']).sum())}/{len(seeds)}",
            "full_wins_acc": f"{int((a['accuracy'] > b['accuracy']).sum())}/{len(seeds)}",
            "paired_p_f1": round(float(stats.ttest_rel(a["macro_f1"], b["macro_f1"]).pvalue), 3),
            "paired_p_acc": round(float(stats.ttest_rel(a["accuracy"], b["accuracy"]).pvalue), 3),
        })
    out = pd.DataFrame(rows)
    out.to_csv(EXP / "lab4_ablation_paired_tests.csv", index=False)
    print("\n" + out.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, col, scol, title in [(axes[0], "delta_acc_pp", "delta_acc_std", "Δ Accuracy vs full model"),
                                 (axes[1], "delta_f1_pp", "delta_f1_std", "Δ Macro-F1 vs full model")]:
        ys = np.arange(len(out))[::-1]
        ax.barh(ys, out[col], xerr=out[scol], color="#c0392b", alpha=0.85, capsize=3)
        ax.set_yticks(ys); ax.set_yticklabels(out["variant"], fontsize=8)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("change in percentage points (5-seed mean; whisker = std)")
        ax.set_title(title, fontsize=10); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(EXP / "lab4_ablation_delta.png", dpi=150)
    plt.close(fig)


def main():
    EXP.mkdir(exist_ok=True)
    config = load_config()
    manifest = json.load(open(ROOT / "saved_models" / "weights_manifest.json"))
    class_map = {int(k): v for k, v in json.load(
        open(ROOT / config["paths"]["preprocessors"] / "class_map.json")).items()}
    classes = [SHORT.get(class_map[i], class_map[i]) for i in range(5)]

    X, y = load_test_set(config)
    res, probs = master_comparison(config, manifest, X, y)
    plot_confusion(res, classes)
    plot_roc_pr(probs["proposed"], y, classes)
    failure_audit(config, X, y, probs, class_map)
    paired_tests()
    print(f"\n[DONE] outputs: {EXP}")


if __name__ == "__main__":
    main()
