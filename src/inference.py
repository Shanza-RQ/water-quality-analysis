"""
AIC380 Lab Assignment 4 - Standalone inference engine (+ SHAP explanation)

Roman Urdu:
  Ye file ALAG se chalne wala "deployment" hissa hai. Ye sirf teen cheezein load karti hai:
      saved_models/proposed/best_model.pt     (weights)
      saved_models/preprocessors/scaler.pkl   (train-only StandardScaler)
      saved_models/preprocessors/class_map.json
  Is mein koi training code nahi aur koi dataset (CSV) nahi parha jata. Is liye data/ aur
  experiments/ folders hata dene par bhi ye chalti hai (decoupling check).
  (Model ka architecture src/proposed_model.py se import hota hai - ye sirf class definition hai.)

Usage:
  python src/inference.py                   # built-in example well (Kerala) par prediction
  python src/inference.py --plot            # + SHAP bar chart (experiments/lab4_inference_shap.png)
  python src/inference.py --json '{"pH": 7.2, "EC": 550, ...14 features...}'
  python src/inference.py --json-file well.json --no-explain

Python se:
  from src.inference import ModelPredictor
  out = ModelPredictor().predict({"pH": 7.0, "EC": 550, ...})
  out -> {"prediction", "confidence", "probabilities", "latency_ms", "explanation"}
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FEATURES = ["pH", "EC", "CO3", "HCO3", "Cl", "SO4", "NO3", "TH", "Ca", "Mg", "Na", "K", "F", "TDS"]

# Ek unseen test well (Kerala) - raw, un-scaled values. WQI/location columns input nahi hote.
EXAMPLE_WELL = {
    "pH": 7.01, "EC": 550.0, "CO3": 0.0, "HCO3": 42.7, "Cl": 88.75, "SO4": 20.2, "NO3": 97.5,
    "TH": 100.0, "Ca": 22.044, "Mg": 10.944, "Na": 51.2, "K": 32.0, "F": 0.0, "TDS": 330.0,
}


class ModelPredictor:
    def __init__(self, model_path=None, scaler_path=None, class_map_path=None):
        model_path = Path(model_path or ROOT / "saved_models" / "proposed" / "best_model.pt")
        scaler_path = Path(scaler_path or ROOT / "saved_models" / "preprocessors" / "scaler.pkl")
        class_map_path = Path(class_map_path or ROOT / "saved_models" / "preprocessors" / "class_map.json")

        from src.proposed_model import OSRMLP  # sirf architecture definition

        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model = OSRMLP(**ckpt["model_args"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.scaler = joblib.load(scaler_path)
        self.features = list(getattr(self.scaler, "feature_names_in_", FEATURES))
        with open(class_map_path) as f:
            self.class_map = {int(k): v for k, v in json.load(f).items()}
        self._explainer = None
        self._proba(np.zeros((1, len(self.features)), dtype=np.float32))  # warm-up: pehli call ka lazy-init waqt latency mein na aaye

    # ---------------- helpers ----------------
    def _to_scaled(self, raw_input) -> np.ndarray:
        """dict / list / array (14 raw values) -> scaled (1, 14) float32."""
        if isinstance(raw_input, dict):
            missing = [f for f in self.features if f not in raw_input]
            if missing:
                raise ValueError(f"Missing input features: {missing}")
            values = [float(raw_input[f]) for f in self.features]
        else:
            values = [float(v) for v in np.asarray(raw_input).ravel()]
            if len(values) != len(self.features):
                raise ValueError(f"Expected {len(self.features)} values in order {self.features}, got {len(values)}")
        if not np.all(np.isfinite(values)):
            raise ValueError("Input contains NaN/inf")
        x = np.asarray([values], dtype=np.float64)
        if getattr(self.scaler, "with_mean", True) and getattr(self.scaler, "with_std", True) \
                and hasattr(self.scaler, "mean_"):
            # StandardScaler.transform ka seedha numpy formula: (x - mean) / scale  (tez, ~microseconds)
            x = (x - self.scaler.mean_) / self.scaler.scale_
        else:
            x = self.scaler.transform(pd.DataFrame(x, columns=self.features))
        return x.astype(np.float32)

    def _proba(self, x_scaled: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return torch.softmax(self.model(torch.as_tensor(x_scaled, dtype=torch.float32)), dim=1).numpy()

    def _background(self) -> np.ndarray:
        """SHAP background: scaled space mein mean (0 vector) aur har feature ke +-1 std steps.
        Dataset nahi parhte - sirf scaler ke statistics (training mean/std) use hote hain."""
        n = len(self.features)
        rows = [np.zeros(n)]
        for j in range(n):
            for s in (-1.0, 1.0):
                r = np.zeros(n); r[j] = s; rows.append(r)
        return np.array(rows, dtype=np.float32)

    # ---------------- public API ----------------
    def predict(self, raw_input, explain: bool = True, nsamples: int = 300) -> dict:
        t0 = time.perf_counter()
        x = self._to_scaled(raw_input)
        p = self._proba(x)[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0   # preprocessing + forward (SHAP shamil nahi)
        k = int(p.argmax())

        out = {
            "prediction": self.class_map[k],
            "confidence": float(p[k]),
            "probabilities": {self.class_map[i]: float(p[i]) for i in range(len(p))},
            "latency_ms": latency_ms,
            "explanation": None,
        }
        if explain:
            out["explanation"] = self.explain(x, k, nsamples)
        return out

    def explain(self, x_scaled: np.ndarray, class_idx: int, nsamples: int = 300) -> dict:
        """SHAP (KernelExplainer): har feature ne predicted class ki probability ko kitna badla.
        Returns {feature: shap_value} |value| ke hisab se descending."""
        import shap  # lazy import: bina explain ke inference ko shap ki zaroorat nahi

        def f(z):  # scaled features -> probability of the predicted class
            return self._proba(np.asarray(z, dtype=np.float32))[:, class_idx]

        explainer = shap.KernelExplainer(f, self._background())
        sv = np.asarray(explainer.shap_values(x_scaled, nsamples=nsamples, silent=True)).reshape(-1)
        order = np.argsort(-np.abs(sv))
        return {self.features[i]: float(sv[i]) for i in order}


def plot_explanation(result: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    exp = result["explanation"]
    names, vals = list(exp.keys())[::-1], list(exp.values())[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.barh(names, vals, color=["#2a7de1" if v >= 0 else "#d64541" for v in vals])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("SHAP value (change in probability of the predicted class)")
    ax.set_title(f"Why '{result['prediction']}'? (confidence {result['confidence']:.2f})")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Groundwater quality inference with SHAP explanation")
    ap.add_argument("--json", help='raw input as JSON string, e.g. \'{"pH": 7.2, "EC": 550, ...}\'')
    ap.add_argument("--json-file", help="path to a JSON file with the 14 raw features")
    ap.add_argument("--no-explain", action="store_true", help="SHAP explanation skip karo")
    ap.add_argument("--plot", action="store_true", help="SHAP bar chart save karo")
    ap.add_argument("--out", default=str(ROOT / "experiments" / "lab4_inference_shap.png"))
    args = ap.parse_args()

    if args.json:
        well = json.loads(args.json)
    elif args.json_file:
        well = json.load(open(args.json_file))
    else:
        well = EXAMPLE_WELL
        print("[INFO] no input given -> built-in example well")

    predictor = ModelPredictor()
    result = predictor.predict(well, explain=not args.no_explain)

    print(f"Prediction : {result['prediction']}")
    print(f"Confidence : {result['confidence']:.4f}")
    print(f"Latency    : {result['latency_ms']:.2f} ms (preprocess + forward)")
    print("Probabilities:")
    for k, v in result["probabilities"].items():
        print(f"   {k:26s} {v:.4f}")
    if result["explanation"]:
        print("Top SHAP features (change in P(predicted class)):")
        for f, v in list(result["explanation"].items())[:5]:
            print(f"   {f:5s} {v:+.4f}")
        if args.plot:
            plot_explanation(result, Path(args.out))
            print(f"[SAVED] {args.out}")


if __name__ == "__main__":
    main()
