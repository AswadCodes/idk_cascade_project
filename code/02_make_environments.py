"""
Step 2: Create two "environment" versions of the CIFAR-100 test set:

  - clean    : normal test images (proxy for "daytime")
  - degraded : same images with reduced brightness, added noise, and slight
               blur (proxy for "nighttime / fog / poor sensor conditions")

Both versions are saved as tensors so later steps can load them directly.

Usage:
    python 02_make_environments.py
"""

import os
import torch
import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)


class DegradeTransform:
    """Simulate low-light / nighttime / foggy sensor conditions."""

    def __init__(self, brightness_factor=0.35, noise_std=0.06, blur_kernel=3):
        self.brightness_factor = brightness_factor
        self.noise_std = noise_std
        self.blur_kernel = blur_kernel

    def __call__(self, img_tensor):
        # img_tensor: [3, H, W] in [0,1]
        img = img_tensor * self.brightness_factor  # darken
        img = TF.gaussian_blur(img, kernel_size=self.blur_kernel)  # slight blur
        noise = torch.randn_like(img) * self.noise_std
        img = (img + noise).clamp(0.0, 1.0)
        return img


def build_dataset(degraded: bool):
    base_tf = T.Compose([T.ToTensor()])
    test_set = torchvision.datasets.CIFAR100(root=DATA_DIR, train=False, download=True, transform=base_tf)

    images = []
    labels = []
    degrade = DegradeTransform() if degraded else None
    normalize = T.Normalize(MEAN, STD)

    for img, label in test_set:
        if degrade is not None:
            img = degrade(img)
        img = normalize(img)
        images.append(img)
        labels.append(label)

    images = torch.stack(images)
    labels = torch.tensor(labels)
    return images, labels


def main():
    print("Building 'clean' (daytime) test set ...")
    clean_imgs, clean_labels = build_dataset(degraded=False)
    torch.save({"images": clean_imgs, "labels": clean_labels},
               os.path.join(RESULTS_DIR, "env_clean.pt"))
    print(f"  saved {clean_imgs.shape[0]} images -> results/env_clean.pt")

    print("Building 'degraded' (nighttime/fog) test set ...")
    degraded_imgs, degraded_labels = build_dataset(degraded=True)
    torch.save({"images": degraded_imgs, "labels": degraded_labels},
               os.path.join(RESULTS_DIR, "env_degraded.pt"))
    print(f"  saved {degraded_imgs.shape[0]} images -> results/env_degraded.pt")

    print("\nDone. Two environment test sets created:")
    print("  results/env_clean.pt     (proxy: daytime)")
    print("  results/env_degraded.pt  (proxy: nighttime / fog)")


if __name__ == "__main__":
    main()
