import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.baselines.cnn_1d import CNN1D  # noqa: E402
from src.baselines.tabnet import build_tabnet  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs" / "config.yaml"))
df = pd.read_csv(ROOT / cfg["data"]["processed_path"] / "val.csv")
target = cfg["data"]["target"]
X = df.drop(columns=[target]).values.astype(np.float32)
y = df[target].values

# 1D-CNN
cnn = CNN1D()
cnn.load_state_dict(torch.load(ROOT / "saved_models/baselines/cnn_1d_best.pt"))
cnn.eval()
with torch.no_grad():
    pred = cnn(torch.from_numpy(X)).argmax(1).numpy()
print("1D-CNN reloaded | val accuracy:", round(float((pred == y).mean()), 4))

# TabNet
tab = build_tabnet()
tab.load_model(str(ROOT / "saved_models/baselines/tabnet_best.zip"))
print("TabNet reloaded | val accuracy:", round(float((tab.predict(X) == y).mean()), 4))