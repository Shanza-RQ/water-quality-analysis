try:
    from src.baselines.cnn_1d import CNN1D
    from src.baselines.tabnet import build_tabnet
except ImportError:
    from cnn_1d import CNN1D
    from tabnet import build_tabnet

# Sadia ke models (mlp, residual_mlp) baad mein yahan add honge
MODELS = {
    "cnn_1d": CNN1D,
    "tabnet": build_tabnet,
}


def get_model(name):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}. Choose from {list(MODELS)}")
    return MODELS[name]()


if __name__ == "__main__":
    print("Available models:", list(MODELS))
    print("cnn_1d loaded:", type(get_model("cnn_1d")).__name__)
from src.baselines.loader import load_model, LoadedModel, checkpoint_path, build_torch_model, MODEL_NAMES, DISPLAY_NAMES  # noqa: E402,F401
