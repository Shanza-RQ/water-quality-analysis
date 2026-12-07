import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, input_dim=14, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 3, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        x = x.unsqueeze(1)
        return self.classifier(self.features(x))


if __name__ == "__main__":
    model = CNN1D()
    out = model(torch.randn(8, 14))
    print("Output shape:", out.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))