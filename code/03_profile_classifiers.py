"""
Step 3: Profile each classifier under each environment.

For each classifier K_i and each environment (clean / degraded), measure:
  - C_i  : average inference time (ms) per image (batch=1, on GPU)
  - P_i  : success probability = fraction of inputs where the IDK-wrapped
           classifier returns a real class (top-1 confidence >= threshold)
           AND that class is correct (precision constraint folded in via
           threshold selection)
  - Pairwise dependence: for each pair (K_i, K_j), the joint success/failure
    table needed to compute conditional probabilities p(K_j | K_i fails),
    following the Venn-diagram / Prob-S / Prob-A approach.

Outputs:
  results/profile_<env>.csv         -- per-classifier (C_i, P_i)
  results/dependence_<env>.csv      -- pairwise joint success table
  results/raw_outputs_<env>.pt      -- raw per-image (correct, confidence) for reuse

Usage:
    python 03_profile_classifiers.py --threshold 0.5
"""

import argparse
import os
import time
import itertools
import torch
import torch.nn as nn
import pandas as pd
from torchvision.models import resnet18, resnet34, resnet50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

NUM_CLASSES = 100
MODEL_NAMES = ["tinycnn", "resnet18", "resnet34", "resnet50"]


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
    ckpt_path = os.path.join(MODEL_DIR, f"{name}.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


@torch.no_grad()
def measure_inference_time(model, sample_input, n_runs=200, warmup=20):
    """Average per-image inference time in ms, batch size = 1."""
    sample_input = sample_input.to(DEVICE)
    for _ in range(warmup):
        _ = model(sample_input)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    for _ in range(n_runs):
        _ = model(sample_input)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - start
    return (elapsed / n_runs) * 1000.0  # ms


@torch.no_grad()
def get_predictions(model, images, labels, batch_size=256):
    """Return per-image (correct: bool, confidence: float, predicted_class: int)."""
    n = images.shape[0]
    corrects = torch.zeros(n, dtype=torch.bool)
    confidences = torch.zeros(n, dtype=torch.float32)
    preds = torch.zeros(n, dtype=torch.long)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch = images[start:end].to(DEVICE)
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
        corrects[start:end] = (pred.cpu() == labels[start:end])
        confidences[start:end] = conf.cpu()
        preds[start:end] = pred.cpu()

    return corrects, confidences, preds


def profile_environment(env_name, threshold):
    print(f"\n=== Profiling environment: {env_name} (threshold={threshold}) ===")
    data = torch.load(os.path.join(RESULTS_DIR, f"env_{env_name}.pt"))
    images, labels = data["images"], data["labels"]
    n = images.shape[0]

    rows = []
    raw_outputs = {}

    for name in MODEL_NAMES:
        model = load_model(name)

        # Timing: measure on a single representative image
        sample = images[0:1]
        c_i_ms = measure_inference_time(model, sample)

        # Predictions over full test set
        corrects, confidences, preds = get_predictions(model, images, labels)

        # IDK behavior: classifier returns a real class iff confidence >= threshold
        idk_mask = confidences < threshold          # True -> classifier says "IDK"
        returns_class = ~idk_mask                    # True -> classifier returns a real class

        # Success = returns a real class AND that class is correct
        success = returns_class & corrects
        p_i = success.float().mean().item()

        # Also track "returns_class" rate and "accuracy given returns class"
        return_rate = returns_class.float().mean().item()
        precision_given_return = (success.sum() / returns_class.sum()).item() if returns_class.sum() > 0 else float("nan")

        rows.append({
            "classifier": name,
            "C_i_ms": round(c_i_ms, 4),
            "P_i": round(p_i, 5),
            "return_rate": round(return_rate, 5),
            "precision_given_return": round(precision_given_return, 5),
        })

        raw_outputs[name] = {
            "success": success,          # bool tensor, length n
            "returns_class": returns_class,
            "confidences": confidences,
        }

        print(f"  {name:10s} C_i={c_i_ms:8.4f} ms   P_i={p_i:.4f}   "
              f"return_rate={return_rate:.4f}  precision|return={precision_given_return:.4f}")

    # Save per-classifier profile
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, f"profile_{env_name}.csv"), index=False)
    print(f"  saved -> results/profile_{env_name}.csv")

    # Pairwise dependence table (Prob-S / joint success for all pairs)
    dep_rows = []
    for a, b in itertools.combinations(MODEL_NAMES, 2):
        succ_a = raw_outputs[a]["success"]
        succ_b = raw_outputs[b]["success"]
        p_a = succ_a.float().mean().item()
        p_b = succ_b.float().mean().item()
        p_both = (succ_a & succ_b).float().mean().item()
        # conditional: p(B succeeds | A fails)
        fail_a = ~succ_a
        if fail_a.sum() > 0:
            p_b_given_a_fails = (succ_b & fail_a).float().sum().item() / fail_a.float().sum().item()
        else:
            p_b_given_a_fails = float("nan")

        dep_rows.append({
            "classifier_A": a, "classifier_B": b,
            "P_A": round(p_a, 5), "P_B": round(p_b, 5),
            "P_both_succeed": round(p_both, 5),
            "P_B_given_A_fails": round(p_b_given_a_fails, 5),
        })

    dep_df = pd.DataFrame(dep_rows)
    dep_df.to_csv(os.path.join(RESULTS_DIR, f"dependence_{env_name}.csv"), index=False)
    print(f"  saved -> results/dependence_{env_name}.csv")

    # Save raw outputs for later steps (e.g., cascade simulation)
    torch.save(raw_outputs, os.path.join(RESULTS_DIR, f"raw_outputs_{env_name}.pt"))

    return df, dep_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.5,
                         help="confidence threshold for IDK decision")
    args = parser.parse_args()

    print(f"Using device: {DEVICE}")
    for env in ["clean", "degraded"]:
        profile_environment(env, args.threshold)

    print("\nDone. Profiles saved in results/profile_clean.csv and results/profile_degraded.csv")


if __name__ == "__main__":
    main()
