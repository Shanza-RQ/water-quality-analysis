import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines.registry import get_model  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
TRAIN_CFG = CFG["training"]
BASELINES_DIR = ROOT / CFG["paths"]["baselines"]
EXPERIMENTS_DIR = ROOT / CFG["paths"]["experiments"]
MANIFEST_PATH = ROOT / "saved_models" / "weights_manifest.json"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data():
    """Sirf train aur val load hote hain. Test set yahan use nahi hota."""
    folder = ROOT / CFG["data"]["processed_path"]
    target = CFG["data"]["target"]
    data = {}
    for name in ["train", "val"]:
        df = pd.read_csv(folder / f"{name}.csv")
        X = df.drop(columns=[target]).values.astype(np.float32)
        y = df[target].values.astype(np.int64)
        data[name] = (X, y)
    return data


def load_class_weights():
    path = ROOT / CFG["paths"]["preprocessors"] / "class_weights.json"
    w = json.load(open(path))
    return torch.tensor([w[str(i)] for i in range(5)], dtype=torch.float32)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def update_manifest(entry):
    """Purani entries mitaye baghair nayi entry add karta hai."""
    manifest = {}
    if MANIFEST_PATH.exists():
        manifest = json.load(open(MANIFEST_PATH))
    manifest[entry["model"]] = entry
    json.dump(manifest, open(MANIFEST_PATH, "w"), indent=2)


def save_history(name, history):
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(history, open(EXPERIMENTS_DIR / f"history_{name}.json", "w"), indent=2)


def train_cnn(data, weights):
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    model = get_model("cnn_1d")
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN_CFG["learning_rate"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=TRAIN_CFG["batch_size"],
        shuffle=True,
    )
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva)

    path = BASELINES_DIR / "cnn_1d_best.pt"
    best_loss, best_epoch, best_acc, wait = float("inf"), 0, 0.0, 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, TRAIN_CFG["max_epochs"] + 1):
        model.train()
        loss_sum, correct, n = 0.0, 0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)

        model.eval()
        with torch.no_grad():
            out = model(Xva_t)
            val_loss = loss_fn(out, yva_t).item()
            val_acc = (out.argmax(1) == yva_t).float().mean().item()

        history["train_loss"].append(loss_sum / n)
        history["train_acc"].append(correct / n)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        print(f"[cnn_1d] epoch {epoch:3d} | train_loss {loss_sum / n:.4f} | "
              f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}")

        if val_loss < best_loss:
            best_loss, best_epoch, best_acc, wait = val_loss, epoch, val_acc, 0
            torch.save(model.state_dict(), path)
        else:
            wait += 1
            if wait >= TRAIN_CFG["patience"]:
                print(f"[cnn_1d] early stopping at epoch {epoch}")
                break

    save_history("cnn_1d", history)
    return {
        "model": "cnn_1d",
        "filename": path.name,
        "framework": "pytorch",
        "parameters": sum(p.numel() for p in model.parameters()),
        "size_mb": round(path.stat().st_size / 1024 / 1024, 4),
        "best_epoch": best_epoch,
        "val_accuracy": round(best_acc, 4),
        "sha256": sha256_of(path),
    }


def train_tabnet(data, weights):
    Xtr, ytr = data["train"]
    Xva, yva = data["val"]
    clf = get_model("tabnet")
    clf.fit(
        Xtr, ytr,
        eval_set=[(Xtr, ytr), (Xva, yva)],
        eval_name=["train", "val"],
        eval_metric=["logloss"],
        loss_fn=nn.CrossEntropyLoss(weight=weights),
        max_epochs=TRAIN_CFG["max_epochs"],
        patience=TRAIN_CFG["patience"],
        batch_size=256,
        virtual_batch_size=128,
    )
    val_acc = float((clf.predict(Xva) == yva).mean())
    saved = Path(clf.save_model(str(BASELINES_DIR / "tabnet_best")))
    history = {k: [float(x) for x in v] for k, v in clf.history.history.items()}
    save_history("tabnet", history)
    print(f"[tabnet] best_epoch {clf.best_epoch} | val_acc {val_acc:.4f}")
    return {
        "model": "tabnet",
        "filename": saved.name,
        "framework": "pytorch-tabnet",
        "parameters": sum(p.numel() for p in clf.network.parameters()),
        "size_mb": round(saved.stat().st_size / 1024 / 1024, 4),
        "best_epoch": int(clf.best_epoch),
        "val_accuracy": round(val_acc, 4),
        "sha256": sha256_of(saved),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["cnn_1d", "tabnet"])
    args = parser.parse_args()

    set_seed(CFG["seed"])
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    weights = load_class_weights()

    trainers = {"cnn_1d": train_cnn, "tabnet": train_tabnet}
    for name in args.models:
        start = time.time()
        entry = trainers[name](data, weights)
        entry["train_time_sec"] = round(time.time() - start, 1)
        update_manifest(entry)
        print(f"[{name}] saved. manifest updated.\n")


if __name__ == "__main__":
    main()