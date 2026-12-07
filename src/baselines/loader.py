"""Model registry: build / load the four baselines behind one common interface.

Used by train_baselines.py, evaluate_baselines.py and demo_reload.py so that the
training, evaluation and live-demo code all load the saved weights the same way.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from src.baselines.report_models.cnn_1d import CNN1D
from src.baselines.report_models.mlp import MLP
from src.baselines.report_models.residual_mlp import ResidualMLP

MODEL_NAMES = ["mlp", "residual_mlp", "cnn_1d", "tabnet"]
DISPLAY_NAMES = {
    "mlp": "MLP",
    "residual_mlp": "Residual MLP",
    "cnn_1d": "1D-CNN",
    "tabnet": "TabNet",
}
TORCH_CLASSES = {"mlp": MLP, "residual_mlp": ResidualMLP, "cnn_1d": CNN1D}


def checkpoint_path(name: str, ckpt_dir) -> Path:
    """Where the best weights of a model are stored."""
    ext = ".zip" if name == "tabnet" else ".pt"
    p = Path(ckpt_dir)
    return p if p.suffix in (".pt", ".zip") else p / f"{name}_best{ext}"


def build_torch_model(name: str, model_cfg: dict, in_features: int, num_classes: int):
    """Create an untrained PyTorch baseline from the config."""
    return TORCH_CLASSES[name](in_features=in_features, num_classes=num_classes, **model_cfg)


@dataclass
class LoadedModel:
    """A trained model ready for inference, regardless of which library built it."""

    name: str
    file_path: Path
    n_params: int
    forward: Callable[[torch.Tensor], torch.Tensor]  # (batch, 14) -> logits
    best_epoch: int

    def predict_proba(self, X: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        """Class probabilities, shape (n_samples, n_classes)."""
        out = []
        with torch.inference_mode():
            for i in range(0, len(X), batch_size):
                xb = torch.as_tensor(X[i:i + batch_size], dtype=torch.float32)
                out.append(torch.softmax(self.forward(xb), dim=1).numpy())
        return np.concatenate(out)


def load_model(name: str, ckpt_dir) -> LoadedModel:
    """Reload a saved baseline from disk (this is what the live verification does)."""
    path = checkpoint_path(name, ckpt_dir)
    if name == "tabnet":
        from pytorch_tabnet.tab_model import TabNetClassifier

        clf = TabNetClassifier(device_name="cpu")
        clf.load_model(str(path))
        net = clf.network.eval()
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        # pytorch-tabnet does not store best_epoch inside its .zip; it is kept in
        # saved_models/weights_manifest.json (-1 here means "see the manifest").
        return LoadedModel(name, path, n_params, lambda x: net(x)[0], -1)

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = TORCH_CLASSES[name](**ckpt["model_args"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return LoadedModel(name, path, n_params, model, int(ckpt["best_epoch"]))

