

import hashlib
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

N_CLASSES = 5


# --------------------------------------------------------------------------
# Adapters: model object -> predict_proba function
# --------------------------------------------------------------------------
def torch_predict_proba(model, device: str = "cpu"):
    """
    Wraps a PyTorch nn.Module into a predict_proba function.

    The model outputs logits (5 numbers). We apply softmax to convert them to
    probabilities for ROC-AUC calculation. model.eval() is required to set
    dropout/batchnorm layers to inference mode.
    """
    import torch  # lazy import: allows the module to work even if torch is not installed

    model.eval()
    model.to(device)

    def _predict(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            xb = torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)
            logits = model(xb)
            return torch.softmax(logits, dim=1).cpu().numpy()

    return _predict


def as_predict_proba(obj):
    
    if hasattr(obj, "predict_proba"):
        return lambda X: np.asarray(obj.predict_proba(np.asarray(X, dtype=np.float32)))
    if hasattr(obj, "forward") and hasattr(obj, "parameters"):
        return torch_predict_proba(obj)
    if callable(obj):
        return obj
    raise TypeError(f"Unsupported model object: {type(obj)}")


# --------------------------------------------------------------------------
# Model-info helpers
# --------------------------------------------------------------------------
def count_parameters(model) -> int | None:
    """Count of trainable parameters (torch nn.Module). For TabNet,
    model.network is used. Returns None if not found (will be taken from manifest)."""
    net = getattr(model, "network", model)  # pytorch-tabnet: .network
    if hasattr(net, "parameters"):
        return int(sum(p.numel() for p in net.parameters() if p.requires_grad))
    return None


def file_size_mb(path) -> float:
    return Path(path).stat().st_size / (1024 * 1024)


def sha256_of(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# Latency
# --------------------------------------------------------------------------
def measure_latency_ms(predict_proba, X: np.ndarray, n_runs: int = 500,
                       n_warmup: int = 50) -> float:
    
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass

    x1 = np.asarray(X[:1], dtype=np.float32)
    for _ in range(n_warmup):
        predict_proba(x1)

    start = time.perf_counter()
    for _ in range(n_runs):
        predict_proba(x1)
    elapsed = time.perf_counter() - start
    return elapsed / n_runs * 1000.0


# --------------------------------------------------------------------------
# Main evaluation
# --------------------------------------------------------------------------
def evaluate_model(predict_proba, X: np.ndarray, y: np.ndarray,
                   n_classes: int = N_CLASSES, measure_latency: bool = True,
                   latency_runs: int = 500, latency_warmup: int = 50) -> dict:
   
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int)
    labels = list(range(n_classes))

    probs = np.asarray(predict_proba(X), dtype=np.float64)
    assert probs.shape == (len(y), n_classes), f"probs shape {probs.shape} unexpected"
    # roc_auc_score requires row sums of 1 - fix numerical drift
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_pred = probs.argmax(axis=1)

    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(
        y, y_pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(
        y, y_pred, labels=labels, average="weighted", zero_division=0)
    p_c, r_c, f_c, support = precision_recall_fscore_support(
        y, y_pred, labels=labels, average=None, zero_division=0)

    roc_auc = roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=labels)
    cm = confusion_matrix(y, y_pred, labels=labels)

    results = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_precision": float(p_macro),
        "macro_recall": float(r_macro),
        "macro_f1": float(f_macro),
        "weighted_precision": float(p_w),
        "weighted_recall": float(r_w),
        "weighted_f1": float(f_w),
        "roc_auc_ovr": float(roc_auc),
        "per_class_precision": [float(v) for v in p_c],
        "per_class_recall": [float(v) for v in r_c],
        "per_class_f1": [float(v) for v in f_c],
        "support": [int(v) for v in support],
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y)),
    }
    if measure_latency:
        results["latency_ms"] = float(
            measure_latency_ms(predict_proba, X, latency_runs, latency_warmup))
    return results


# --------------------------------------------------------------------------
# Table row (experiments/lab3_baselines_table.csv)
# --------------------------------------------------------------------------
TABLE_COLUMNS = [
    "Model", "Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1",
    "Weighted_Precision", "Weighted_Recall", "Weighted_F1", "ROC_AUC_OvR",
    "Parameters_M", "Inference_Latency_ms", "File_Size_MB", "Best_Epoch",
]


def results_to_row(display_name: str, res: dict, params: int | None,
                   size_mb: float | None, best_epoch: int | None) -> dict:
    return {
        "Model": display_name,
        "Accuracy": round(res["accuracy"], 4),
        "Macro_Precision": round(res["macro_precision"], 4),
        "Macro_Recall": round(res["macro_recall"], 4),
        "Macro_F1": round(res["macro_f1"], 4),
        "Weighted_Precision": round(res["weighted_precision"], 4),
        "Weighted_Recall": round(res["weighted_recall"], 4),
        "Weighted_F1": round(res["weighted_f1"], 4),
        "ROC_AUC_OvR": round(res["roc_auc_ovr"], 4),
        "Parameters_M": None if params is None else round(params / 1e6, 4),
        "Inference_Latency_ms": round(res.get("latency_ms", float("nan")), 3),
        "File_Size_MB": None if size_mb is None else round(size_mb, 3),
        "Best_Epoch": best_epoch,
    }
