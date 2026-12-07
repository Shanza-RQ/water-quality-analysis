"""
AIC380 Lab Assignment 3 - 5-minute live verification demo

Run (repo root se):  python src/demo_reload.py [--sample N]

Instructor ko ye 5 cheezein dikhani hain (assignment deliverable C):
  1. Saved scaler reload hota hai
  2. Split indices -> test set locked hai (train/val se overlap nahi)
  3. Har baseline ka best checkpoint disk se cleanly reload hota hai (SHA-256 manifest se match)
  4. Ek RAW test sample par inference: raw values -> scaler -> model -> prediction
  5. Experiments table (saved metrics) display

Dependency: src/baselines/registry.py ka load_model(name, checkpoint_path).
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import as_predict_proba, sha256_of  # noqa: E402

MODEL_ORDER = ["mlp", "residual_mlp", "cnn_1d", "tabnet"]
DISPLAY = {"mlp": "MLP", "residual_mlp": "Residual MLP", "cnn_1d": "1D-CNN", "tabnet": "TabNet"}


def step(n, title):
    print(f"\n{'=' * 70}\nSTEP {n}: {title}\n{'=' * 70}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0,
                    help="test set ka kaunsa sample (0 se shuru) demo mein use ho")
    args = ap.parse_args()

    with open(ROOT / "configs" / "config.yaml") as f:
        config = yaml.safe_load(f)
    prep = ROOT / config["paths"]["preprocessors"]
    features = config["data"]["features"]
    target = config["data"]["target"]

    # ---- Step 1: scaler ----
    step(1, "Load saved scaler (fitted on TRAIN only)")
    scaler = joblib.load(prep / "scaler.pkl")
    print(f"Scaler: {type(scaler).__name__}, features: {scaler.n_features_in_}")
    print(f"Train means (first 3): {np.round(scaler.mean_[:3], 3)}")
    with open(prep / "class_map.json") as f:
        class_map = {int(k): v for k, v in json.load(f).items()}
    print(f"Class map: {class_map}")

    # ---- Step 2: locked test set ----
    step(2, "Split indices -> locked test set")
    with open(prep / "split_indices.json") as f:
        idx = json.load(f)
    tr, va, te = (set(idx[k]) for k in ("train_indices", "val_indices", "test_indices"))
    print(f"Train={len(tr)}  Val={len(va)}  Test={len(te)}  Total={len(tr | va | te)}")
    print(f"Overlap train&test={len(tr & te)}, val&test={len(va & te)}, train&val={len(tr & va)}")
    assert not (tr & te) and not (va & te) and not (tr & va), "Splits overlap!"
    print("OK: koi overlap nahi - Lab 4 isi test set par evaluate karega.")

    # ---- Step 3: reload checkpoints ----
    step(3, "Reload best checkpoint of each baseline")
    with open(ROOT / "saved_models" / "weights_manifest.json") as f:
        manifest = json.load(f)
    from src.baselines.registry import load_model

    predictors = {}
    for name in MODEL_ORDER:
        entry = manifest[name]
        ckpt = ROOT / config["paths"]["baselines"] / entry["filename"]
        if entry.get("sha256") not in (None, "PLACEHOLDER"):
            ok = sha256_of(ckpt) == entry["sha256"]
            sha_msg = "SHA-256 OK" if ok else "SHA-256 MISMATCH!"
        else:
            sha_msg = "no sha in manifest"
        predictors[name] = as_predict_proba(load_model(name, str(ckpt)))
        print(f"  {DISPLAY[name]:13s} <- {ckpt.name:24s} "
              f"{entry.get('file_size_mb', '?')} MB, epoch {entry.get('best_epoch', '?')}  [{sha_msg}]")

    # ---- Step 4: inference on one raw test sample ----
    step(4, f"Inference on raw test sample #{args.sample}")
    raw = pd.read_csv(ROOT / config["data"]["raw_path"])
    row_id = idx["test_indices"][args.sample]
    row = raw.loc[row_id]
    x_raw = row[features].to_numpy(dtype=float).reshape(1, -1)
    x_scaled = scaler.transform(pd.DataFrame(x_raw, columns=features)).astype(np.float32)
    print("Raw input:", {k: round(float(row[k]), 3) for k in features[:6]}, "...")
    print(f"True label: {row[target]}")
    for name in MODEL_ORDER:
        p = np.asarray(predictors[name](x_scaled))[0]
        k = int(p.argmax())
        print(f"  {DISPLAY[name]:13s} -> {class_map[k]:26s} (confidence {p[k]:.3f})")

    # ---- Step 5: saved metrics ----
    step(5, "Saved benchmark table (experiments/lab3_baselines_table.csv)")
    table = pd.read_csv(ROOT / config["paths"]["experiments"] / "lab3_baselines_table.csv")
    cols = ["Model", "Accuracy", "Macro_F1", "ROC_AUC_OvR_Macro", "Parameters_M", "Latency_ms_per_sample"]
    print(table[cols].to_string(index=False))
    print("\nDEMO COMPLETE.")


if __name__ == "__main__":
    main()

