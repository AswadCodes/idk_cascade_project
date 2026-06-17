"""
Step 7: Train a lightweight "environment detector" that classifies an
incoming image as "clean" (daytime) or "degraded" (nighttime/fog).

This detector is the runtime trigger for switching between the
precomputed per-environment optimal cascades (Step 5 outputs).

Two options are implemented:
  1. (default) A simple, near-zero-cost heuristic based on mean image
     brightness -- no training needed, just a threshold. This is the most
     "real-time friendly" option and is what Step 8 uses by default.
  2. A tiny CNN classifier trained on the clean vs degraded images, for
     comparison / in case the heuristic is insufficient on real data.

Usage:
    python 07_env_detector.py            # computes brightness threshold + tiny CNN
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
import pandas as pd

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


# ---------------------------------------------------------------------------
# Option 1: brightness-threshold heuristic
# ---------------------------------------------------------------------------
def brightness_heuristic():
    print("=== Option 1: brightness-threshold heuristic ===")
    clean = torch.load(os.path.join(RESULTS_DIR, "env_clean.pt"))
    degraded = torch.load(os.path.join(RESULTS_DIR, "env_degraded.pt"))

    # NOTE: images are normalized (mean/std applied in Step 2), so we
    # compute relative brightness directly on the normalized tensors --
    # what matters is the separability, not the absolute scale.
    clean_brightness = clean["images"].mean(dim=(1, 2, 3))
    degraded_brightness = degraded["images"].mean(dim=(1, 2, 3))

    mean_clean = clean_brightness.mean().item()
    mean_degraded = degraded_brightness.mean().item()
    threshold = (mean_clean + mean_degraded) / 2.0

    # accuracy of this simple threshold rule
    n = clean_brightness.shape[0]
    correct_clean = (clean_brightness >= threshold).sum().item()
    correct_degraded = (degraded_brightness < threshold).sum().item()
    acc = (correct_clean + correct_degraded) / (2 * n)

    print(f"  mean brightness (clean)    = {mean_clean:.4f}")
    print(f"  mean brightness (degraded) = {mean_degraded:.4f}")
    print(f"  threshold                  = {threshold:.4f}")
    print(f"  detector accuracy          = {acc*100:.2f}%")

    with open(os.path.join(MODEL_DIR, "brightness_threshold.txt"), "w") as f:
        f.write(str(threshold))
    print(f"  saved threshold -> models/brightness_threshold.txt\n")
    return threshold, acc


# ---------------------------------------------------------------------------
# Option 2: tiny CNN environment classifier
# ---------------------------------------------------------------------------
class EnvDetectorCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 8 * 8, 32), nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.net(x)


def train_cnn_detector(epochs=5):
    print("=== Option 2: tiny CNN environment detector ===")
    clean = torch.load(os.path.join(RESULTS_DIR, "env_clean.pt"))
    degraded = torch.load(os.path.join(RESULTS_DIR, "env_degraded.pt"))

    images = torch.cat([clean["images"], degraded["images"]], dim=0)
    env_labels = torch.cat([
        torch.zeros(clean["images"].shape[0], dtype=torch.long),   # 0 = clean
        torch.ones(degraded["images"].shape[0], dtype=torch.long),  # 1 = degraded
    ])

    dataset = TensorDataset(images, env_labels)
    n_total = len(dataset)
    n_train = int(0.8 * n_total)
    n_val = n_total - n_train
    train_set, val_set = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=128, shuffle=False)

    model = EnvDetectorCNN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

        # validation accuracy
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        acc = 100.0 * correct / total
        print(f"  Epoch {epoch+1}/{epochs}  val_acc={acc:.2f}%")

    ckpt_path = os.path.join(MODEL_DIR, "env_detector.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"  saved -> {ckpt_path}\n")
    return acc


def main():
    print(f"Using device: {DEVICE}")
    threshold, brightness_acc = brightness_heuristic()
    cnn_acc = train_cnn_detector(epochs=5)

    summary = pd.DataFrame([
        {"detector": "brightness_threshold", "accuracy_pct": round(brightness_acc * 100, 2)},
        {"detector": "tiny_cnn", "accuracy_pct": round(cnn_acc, 2)},
    ])
    out_path = os.path.join(RESULTS_DIR, "env_detector_comparison.csv")
    summary.to_csv(out_path, index=False)
    print(f"Saved comparison -> {out_path}")


if __name__ == "__main__":
    main()
