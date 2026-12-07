"""
AIC380 Lab Assignment 3 - Evaluate all 4 saved baselines on the held-out TEST set

Run (repo root se):  python src/evaluate_baselines.py

Roman Urdu:
  - Test set SIRF yahan ek baar use hota hai (model selection val set par hui thi).
  - Models disk se reload hote hain (saved_models/baselines/) - training wale object nahi.
  - Output:
      experiments/lab3_baselines_table_rerun.csv      (comparison table)
      experiments/test_results.json             (confusion matrices, per-class F1, ...)

Dependency: Umme ka src/baselines/registry.py. Is file ko ye function chahiye:
      load_model(name: str, checkpoint_path: str) -> model
  jahan name in {"mlp", "residual_mlp", "cnn_1d", "tabnet"}, aur returned model ya to
  torch nn.Module ho, ya .predict_proba(np.ndarray) wala object (TabNet).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.metrics import (  # noqa: E402
    TABLE_COLUMNS, as_predict_proba, count_parameters, evaluate_model,
    file_size_mb, results_to_row, sha256_of,
)

MODEL_ORDER = ["mlp", "residual_mlp", "cnn_1d", "tabnet"]
DISPLAY_NAMES = {
    "mlp": "MLP",
    "residual_mlp": "Residual MLP",
    "cnn_1d": "1D-CNN",
    "tabnet": "TabNet",
}


def load_config(path: Path = ROOT / "configs" / "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_test_set(config: dict) -> tuple[np.ndarray, np.ndarray]:
    """data/processed/test.csv (already scaled, train-only scaler) load karta hai
    aur check karta hai ke split_indices.json ke test indices se size match karta hai."""
    test_df = pd.read_csv(ROOT / config["data"]["processed_path"] / "test.csv")
    features = config["data"]["features"]
    target = config["data"]["target"]

    with open(ROOT / config["paths"]["preprocessors"] / "split_indices.json") as f:
        idx = json.load(f)
    assert len(test_df) == len(idx["test_indices"]), (
        f"test.csv ({len(test_df)}) aur split_indices test ({len(idx['test_indices'])}) mein mismatch")
    # leakage check: test indices ka train/val se koi overlap nahi
    test_set = set(idx["test_indices"])
    assert not test_set & set(idx["train_indices"]), "test/train overlap!"
    assert not test_set & set(idx["val_indices"]), "test/val overlap!"

    X = test_df[features].to_numpy(dtype=np.float32)
    y = test_df[target].to_numpy(dtype=int)
    return X, y


def load_baseline(name: str, ckpt_path: Path):
    """Registry (Umme ka module) se model reload karo."""
    from src.baselines.registry import load_model
    return load_model(name, str(ckpt_path))


def main():
    config = load_config()
    baselines_dir = ROOT / config["paths"]["baselines"]
    exp_dir = ROOT / config["paths"]["experiments"]
    exp_dir.mkdir(parents=True, exist_ok=True)

    with open(ROOT / "saved_models" / "weights_manifest.json") as f:
        manifest = json.load(f)

    X_test, y_test = load_test_set(config)
    print(f"[DATA] Test set: {X_test.shape}, classes: {np.bincount(y_test).tolist()}")

    rows, all_results = [], {}
    for name in MODEL_ORDER:
        entry = manifest[name]
        ckpt = baselines_dir / entry["filename"]
        print(f"\n[EVAL] {DISPLAY_NAMES[name]}  <-  {ckpt.name}")

        # Integrity: checkpoint wahi hai jo manifest mein darj hai
        if "sha256" in entry and entry["sha256"] not in (None, "PLACEHOLDER"):
            assert sha256_of(ckpt) == entry["sha256"], f"{ckpt.name}: SHA-256 manifest se match nahi karta"

        model = load_baseline(name, ckpt)
        predict_proba = as_predict_proba(model)
        res = evaluate_model(predict_proba, X_test, y_test)

        params = count_parameters(model) or entry.get("parameter_count")
        size_mb = file_size_mb(ckpt)
        rows.append(results_to_row(DISPLAY_NAMES[name], res, params, size_mb, entry.get("best_epoch")))
        all_results[name] = {**res, "parameter_count": params, "file_size_mb": size_mb}

        print(f"   Acc={res['accuracy']:.4f}  Macro-F1={res['macro_f1']:.4f}  "
              f"ROC-AUC={res['roc_auc_ovr']:.4f}  Latency={res['latency_ms']:.3f} ms")

    table = pd.DataFrame(rows, columns=TABLE_COLUMNS)
    table.to_csv(exp_dir / "lab3_baselines_table_rerun.csv", index=False)
    with open(exp_dir / "test_results.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print("\n" + table.to_string(index=False))
    print(f"\n[SAVED] {exp_dir / 'lab3_baselines_table_rerun.csv'}")
    print(f"[SAVED] {exp_dir / 'test_results.json'}")


if __name__ == "__main__":
    main()
