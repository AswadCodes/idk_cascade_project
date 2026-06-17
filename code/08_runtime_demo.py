"""
Step 8: End-to-end runtime demo.

For each test image:
  1. Run the environment detector (brightness heuristic) to classify the
     image as "clean" or "degraded".
  2. Select the precomputed optimal IDK cascade for that environment
     (from Step 5's results/optimal_cascades_summary.csv).
  3. Run the selected cascade on the image: invoke classifiers in order
     until one returns a real class (confidence >= threshold) or the
     deterministic classifier is reached.
  4. Record total time taken and whether the classification was correct.

Compare this "adaptive" approach against:
  (a) Always using the cascade optimal for "clean"
  (b) Always using the cascade optimal for "degraded"

Report average time-to-classification and accuracy for all three strategies.
This is the final empirical comparison table for the paper.

Usage:
    python 08_runtime_demo.py --threshold 0.5 --n-images 2000
"""

import argparse
import os
import importlib.util
import torch
import torch.nn as nn
import pandas as pd
from torchvision.models import resnet18, resnet34, resnet50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")

NUM_CLASSES = 100


# ---------------------------------------------------------------------------
# Model definitions (must match Steps 1 and 3)
# ---------------------------------------------------------------------------
class TinyCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def adapt_resnet_for_cifar(model):
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def build_model(name):
    if name == "tinycnn":
        return TinyCNN(NUM_CLASSES)
    elif name == "resnet18":
        m = resnet18(weights=None)
    elif name == "resnet34":
        m = resnet34(weights=None)
    elif name == "resnet50":
        m = resnet50(weights=None)
    else:
        raise ValueError(name)
    m = adapt_resnet_for_cifar(m)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m


def load_model(name):
    model = build_model(name)
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, f"{name}.pt"), map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Cascade execution
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_cascade(image, label, cascade_names, models, c_times, threshold):
    """
    Run the cascade in order on a single image. Stop at the first classifier
    that returns confidence >= threshold (real class), or at the last
    classifier in the cascade (treated as deterministic / final fallback).

    Returns: (total_time_ms, correct: bool)
    """
    total_time = 0.0
    for idx, name in enumerate(cascade_names):
        model = models[name]
        total_time += c_times[name]

        logits = model(image)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)

        is_last = (idx == len(cascade_names) - 1)
        if conf.item() >= threshold or is_last:
            correct = (pred.item() == label)
            return total_time, correct
    # should not reach here
    return total_time, False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-images", type=int, default=2000,
                         help="number of images per environment to evaluate (subset for speed)")
    args = parser.parse_args()

    print(f"Using device: {DEVICE}")

    # Load cascade definitions from Step 5
    summary = pd.read_csv(os.path.join(RESULTS_DIR, "optimal_cascades_summary.csv"))
    cascade_clean = summary[summary.environment == "clean"]["cascade_no_deadline"].iloc[0].split(" -> ")
    cascade_degraded = summary[summary.environment == "degraded"]["cascade_no_deadline"].iloc[0].split(" -> ")
    print(f"Clean-optimal cascade:    {cascade_clean}")
    print(f"Degraded-optimal cascade: {cascade_degraded}")

    # Load brightness threshold from Step 7
    with open(os.path.join(MODEL_DIR, "brightness_threshold.txt")) as f:
        brightness_threshold = float(f.read().strip())
    print(f"Brightness threshold for env detection: {brightness_threshold:.4f}")

    # Load all four classifiers + their C_i for each environment (from profiles)
    model_names = ["tinycnn", "resnet18", "resnet34", "resnet50"]
    models = {name: load_model(name) for name in model_names}

    profile_clean = pd.read_csv(os.path.join(RESULTS_DIR, "profile_clean.csv")).set_index("classifier")
    profile_degraded = pd.read_csv(os.path.join(RESULTS_DIR, "profile_degraded.csv")).set_index("classifier")
    c_times_clean = {name: profile_clean.loc[name, "C_i_ms"] for name in model_names}
    c_times_degraded = {name: profile_degraded.loc[name, "C_i_ms"] for name in model_names}

    # Load test data for both environments
    clean_data = torch.load(os.path.join(RESULTS_DIR, "env_clean.pt"))
    degraded_data = torch.load(os.path.join(RESULTS_DIR, "env_degraded.pt"))

    n = min(args.n_images, clean_data["images"].shape[0])

    # Build a combined evaluation set: first half from clean, second half
    # from degraded, to simulate a stream with mixed conditions.
    images = torch.cat([clean_data["images"][:n], degraded_data["images"][:n]], dim=0)
    labels = torch.cat([clean_data["labels"][:n], degraded_data["labels"][:n]], dim=0)
    true_envs = ["clean"] * n + ["degraded"] * n

    strategies = {
        "always_clean_cascade": cascade_clean,
        "always_degraded_cascade": cascade_degraded,
        "adaptive": None,  # determined per-image
    }

    results = {name: {"total_time": 0.0, "correct": 0} for name in strategies}

    for i in range(images.shape[0]):
        img = images[i:i+1].to(DEVICE)
        label = labels[i].item()
        true_env = true_envs[i]
        c_times = c_times_clean if true_env == "clean" else c_times_degraded

        # detector: brightness heuristic
        brightness = img.mean().item()
        detected_env = "clean" if brightness >= brightness_threshold else "degraded"

        for strategy_name, fixed_cascade in strategies.items():
            if strategy_name == "adaptive":
                cascade = cascade_clean if detected_env == "clean" else cascade_degraded
            else:
                cascade = fixed_cascade

            t, correct = run_cascade(img, label, cascade, models, c_times, args.threshold)
            results[strategy_name]["total_time"] += t
            results[strategy_name]["correct"] += int(correct)

    n_total = images.shape[0]
    rows = []
    for name, r in results.items():
        rows.append({
            "strategy": name,
            "avg_time_ms": round(r["total_time"] / n_total, 4),
            "accuracy_pct": round(100.0 * r["correct"] / n_total, 2),
        })

    df = pd.DataFrame(rows)
    print("\n=== Final comparison (mixed clean+degraded stream) ===")
    print(df.to_string(index=False))

    out_path = os.path.join(RESULTS_DIR, "final_strategy_comparison.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
