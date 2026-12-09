"""Module 4: train the proposed OSR-MLP (and reusable trainer for the ablation study).

Same protocol as the Lab 3 baselines so the comparison is fair: identical stratified
split (processed CSVs), Adam lr 1e-3, batch 64, max 100 epochs, early stopping with
patience 10 on validation loss, best checkpoint kept. The checkpoint is chosen by the
*plain class-weighted cross-entropy on validation* (the baselines' criterion), not by
the new ordinal loss, so every variant is selected the same way.

The TEST set is never loaded in this file.

Usage:  python src/train_proposed.py            (seed 42, saves the final weights)
"""

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.proposed_model import OSRMLP, OrdinalWeightedCE, count_parameters  # noqa: E402

import os
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
CFG = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
BATCH_SIZE, MAX_EPOCHS, PATIENCE, LR = 64, 100, 10, 1e-3   # same as the Lab 3 report
DEFAULT_MODEL_ARGS = dict(in_features=14, num_classes=5, width=64, n_blocks=2, dropout=0.1)
DEFAULT_LAM = 0.0   # ordinal loss was tried (lam 0.25/0.5/1.0) and rejected on VALIDATION macro-F1


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_train_val():
    folder = ROOT / CFG["data"]["processed_path"]
    target = CFG["data"]["target"]
    out = {}
    for name in ("train", "val"):
        df = pd.read_csv(folder / f"{name}.csv")
        out[name] = (torch.tensor(df.drop(columns=[target]).values, dtype=torch.float32),
                     torch.tensor(df[target].values, dtype=torch.long))
    return out


def load_class_weights() -> torch.Tensor:
    w = json.load(open(ROOT / CFG["paths"]["preprocessors"] / "class_weights.json"))
    return torch.tensor([w[str(i)] for i in range(5)], dtype=torch.float32)


def train_one(model_args: dict, lam: float, seed: int, data=None, weights=None, verbose=False,
              use_sched: bool = True, model_cls=OSRMLP):
    """Train one model. Returns (best_state_dict, info, history).

    use_sched: halve the learning rate when validation loss has not improved for 4
    epochs (ReduceLROnPlateau). The target is an exact formula, so fine convergence
    matters; early stopping (patience 10) then only fires after two LR halvings.
    """
    data = data or load_train_val()
    weights = weights if weights is not None else load_class_weights()
    set_seed(seed)
    model = model_cls(**model_args)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4) if use_sched else None
    train_loss_fn = OrdinalWeightedCE(weights, lam=lam)

    Xtr, ytr = data["train"]; Xva, yva = data["val"]
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True, generator=gen)

    best = dict(val_loss=float("inf"), epoch=0, val_acc=0.0, state=None)
    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    wait, t0 = 0, time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        tl, correct, n = 0.0, 0, 0
        for xb, yb in loader:
            opt.zero_grad()
            out = model(xb)
            loss = train_loss_fn(out, yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(yb); correct += (out.argmax(1) == yb).sum().item(); n += len(yb)
        model.eval()
        with torch.no_grad():
            out = model(Xva)
            val_loss = F.cross_entropy(out, yva, weight=weights).item()   # selection criterion
            val_acc = (out.argmax(1) == yva).float().mean().item()
        if sched is not None:
            sched.step(val_loss)
        hist["train_loss"].append(tl / n); hist["train_acc"].append(correct / n)
        hist["val_loss"].append(val_loss); hist["val_acc"].append(val_acc)
        if verbose:
            print(f"epoch {epoch:3d} | train_loss {tl/n:.4f} | val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")
        if val_loss < best["val_loss"]:
            best.update(val_loss=val_loss, epoch=epoch, val_acc=val_acc,
                        state={k: v.clone() for k, v in model.state_dict().items()})
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    info = dict(best_epoch=best["epoch"], epochs_run=epoch, best_val_loss=best["val_loss"],
                best_val_accuracy=best["val_acc"], train_time_sec=round(time.time() - t0, 1),
                parameter_count=count_parameters(model), seed=seed)
    return best["state"], info, hist


def save_checkpoint(path: Path, state, model_args: dict, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_args": model_args, "state_dict": state, "best_epoch": info["best_epoch"],
                "seed": info["seed"]}, path)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def update_manifest(entry: dict) -> None:
    path = ROOT / "saved_models" / "weights_manifest.json"
    manifest = json.load(open(path)) if path.exists() else {}
    manifest["proposed"] = entry          # other models' entries are kept untouched
    json.dump(manifest, open(path, "w"), indent=2)


def main():
    seed = CFG["seed"]                     # 42, fixed in advance (no seed picking on test)
    state, info, hist = train_one(DEFAULT_MODEL_ARGS, DEFAULT_LAM, seed, verbose=True)
    out = ROOT / "saved_models" / "proposed" / "best_model.pt"
    save_checkpoint(out, state, DEFAULT_MODEL_ARGS, info)
    hdir = ROOT / CFG["paths"]["experiments"] / "training_history"
    hdir.mkdir(parents=True, exist_ok=True)
    json.dump(hist, open(hdir / "proposed.json", "w"))
    update_manifest({
        "display_name": "Proposed OSR-MLP", "filename": "proposed/best_model.pt",
        "framework": "pytorch", "file_size_mb": round(out.stat().st_size / 1048576, 4),
        "parameter_count": info["parameter_count"],
        "parameter_count_millions": round(info["parameter_count"] / 1e6, 6),
        "best_epoch": info["best_epoch"], "epochs_run": info["epochs_run"],
        "best_val_loss": round(info["best_val_loss"], 6),
        "best_val_accuracy": round(info["best_val_accuracy"], 6),
        "train_time_sec": info["train_time_sec"], "sha256": sha256_of(out),
    })
    print(f"\nsaved {out}\nbest epoch {info['best_epoch']} | val_acc {info['best_val_accuracy']:.4f} "
          f"| params {info['parameter_count']}")


if __name__ == "__main__":
    main()
