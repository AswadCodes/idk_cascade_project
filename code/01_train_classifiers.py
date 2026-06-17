"""
Step 1: Train / fine-tune four classifiers of increasing capacity on CIFAR-100.

These four models will serve as the members of the IDK cascade:
  K1: TinyCNN     (fastest, least accurate)
  K2: ResNet-18
  K3: ResNet-34
  K4: ResNet-50   (slowest, most accurate -> candidate "deterministic" classifier)

Usage:
    python 01_train_classifiers.py                 # full fine-tuning, ~30-60 min on RTX 3060
    python 01_train_classifiers.py --pretrained-only --epochs 3   # fast linear-probe mode
"""

import argparse
import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.models import resnet18, resnet34, resnet50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

NUM_CLASSES = 100  # CIFAR-100


class TinyCNN(nn.Module):
    """A very small CNN — fast but weak. Plays the role of K1 (cheapest classifier)."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32->16
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 16->8
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 8->4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def get_dataloaders(batch_size=128):
    # CIFAR-100 images are 32x32. ResNets expect larger input ideally, but
    # we keep 32x32 to keep training fast; torchvision ResNets handle it fine
    # (first conv/stride adjustments not strictly required for this experiment).
    mean = (0.5071, 0.4865, 0.4409)
    std = (0.2673, 0.2564, 0.2762)

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    test_tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    train_set = torchvision.datasets.CIFAR100(root=DATA_DIR, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR100(root=DATA_DIR, train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


def adapt_resnet_for_cifar(model):
    """Adapt a torchvision ResNet for 32x32 CIFAR input: smaller first conv, no maxpool."""
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def build_model(name):
    if name == "tinycnn":
        return TinyCNN(NUM_CLASSES)
    elif name == "resnet18":
        m = resnet18(weights=None)
        m = adapt_resnet_for_cifar(m)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
        return m
    elif name == "resnet34":
        m = resnet34(weights=None)
        m = adapt_resnet_for_cifar(m)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
        return m
    elif name == "resnet50":
        m = resnet50(weights=None)
        m = adapt_resnet_for_cifar(m)
        m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
        return m
    else:
        raise ValueError(name)


def train_one_model(name, train_loader, test_loader, epochs, lr=0.1):
    print(f"\n=== Training {name} ===")
    model = build_model(name).to(DEVICE)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE.type == "cuda"))

    for epoch in range(epochs):
        model.train()
        start = time.time()
        running_loss, correct, total = 0.0, 0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
        scheduler.step()

        train_acc = 100.0 * correct / total
        elapsed = time.time() - start
        print(f"  Epoch {epoch+1}/{epochs}  loss={running_loss/total:.4f}  "
              f"train_acc={train_acc:.2f}%  time={elapsed:.1f}s")

    # final test accuracy
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            correct += predicted.eq(targets).sum().item()
            total += targets.size(0)
    test_acc = 100.0 * correct / total
    print(f"  {name} final test accuracy: {test_acc:.2f}%")

    ckpt_path = os.path.join(MODEL_DIR, f"{name}.pt")
    torch.save(model.state_dict(), ckpt_path)
    print(f"  Saved -> {ckpt_path}")
    return test_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15,
                        help="epochs per model (default 15; reduce for speed)")
    parser.add_argument("--tiny-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    print(f"Using device: {DEVICE}")
    train_loader, test_loader = get_dataloaders(batch_size=args.batch_size)

    results = {}
    results["tinycnn"] = train_one_model("tinycnn", train_loader, test_loader, args.tiny_epochs, lr=0.05)
    results["resnet18"] = train_one_model("resnet18", train_loader, test_loader, args.epochs, lr=0.1)
    results["resnet34"] = train_one_model("resnet34", train_loader, test_loader, args.epochs, lr=0.1)
    results["resnet50"] = train_one_model("resnet50", train_loader, test_loader, args.epochs, lr=0.1)

    print("\n=== Summary ===")
    for k, v in results.items():
        print(f"{k:10s}: {v:.2f}% test accuracy")


if __name__ == "__main__":
    main()
