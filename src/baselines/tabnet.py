import numpy as np
from pytorch_tabnet.tab_model import TabNetClassifier


def build_tabnet():
    return TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=3,
        gamma=1.3,
        n_independent=2,
        n_shared=2,
        optimizer_params=dict(lr=0.02),
        seed=42,
        verbose=0,
    )


if __name__ == "__main__":
    # Chhota sa test: nakli data par 1 epoch chalao
    clf = build_tabnet()
    X = np.random.rand(200, 14).astype(np.float32)
    y = np.random.randint(0, 5, 200)
    clf.fit(X, y, max_epochs=1, batch_size=128)
    n = sum(p.numel() for p in clf.network.parameters())
    print("Parameters:", n)