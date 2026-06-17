# Environment-Aware IDK Cascades — Experiment Package

This package implements the experiment plan: profile IDK classifiers under two
environmental conditions (clean / degraded "day vs night"), compute optimal
IDK cascade orderings per condition using the algorithms from Baruah et al.
(Real-Time Systems, 2023), show the ordering flips between conditions, and
build a runtime condition-detector + cascade-switcher.

## 0. Hardware / Software Requirements

- Windows 11, NVIDIA RTX 3060 (12GB or 8GB variant both fine)
- Python 3.10 or 3.11 (3.12 also works with recent PyTorch)
- ~10 GB free disk (CIFAR-100 + model checkpoints)

## 1. Install (PowerShell)

```powershell
# 1. Install Python from python.org if not already installed (check "Add to PATH")

# 2. Create a virtual environment
cd C:\Users\<you>\idk_cascade_project
python -m venv venv
.\venv\Scripts\activate

# 3. Install PyTorch with CUDA 12.1 support (matches RTX 3060 drivers)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 4. Install other dependencies
pip install numpy pandas matplotlib scikit-learn tqdm seaborn
```

Verify CUDA is detected:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected output: `True NVIDIA GeForce RTX 3060`

## 2. Project Structure

```
idk_cascade_project/
├── code/
│   ├── 01_train_classifiers.py     # Train/fine-tune 4 classifiers on CIFAR-100
│   ├── 02_make_environments.py     # Generate clean + degraded ("night") test sets
│   ├── 03_profile_classifiers.py   # Measure (C_i, P_i) and pairwise dependence per env
│   ├── 04_idk_cascade_algorithms.py# Algorithm 1 (independent) + DP deadline algorithm
│   ├── 05_compute_optimal_cascades.py # Run algorithms per environment, compare
│   ├── 06_perturbation_bound.py    # Theoretical ordering-flip bound + validation
│   ├── 07_env_detector.py          # Train lightweight day/night detector
│   └── 08_runtime_demo.py          # End-to-end: detect env -> switch cascade -> run
├── data/        (created automatically — CIFAR-100 downloads here)
├── models/      (trained classifier checkpoints saved here)
├── results/     (CSV tables, plots, JSON results)
└── README.md
```

## 3. Run Order (each step ~5-40 min on RTX 3060)

```powershell
cd code
python 01_train_classifiers.py        # ~30-60 min total for all 4 models (or use --pretrained for ResNets)
python 02_make_environments.py        # ~2 min
python 03_profile_classifiers.py      # ~10-15 min
python 04_idk_cascade_algorithms.py   # instant (library module, run as sanity test)
python 05_compute_optimal_cascades.py # instant, prints + saves results table
python 06_perturbation_bound.py       # instant, prints theorem validation
python 07_env_detector.py             # ~5 min
python 08_runtime_demo.py             # ~1 min, end-to-end demo
```

## 4. What Each Step Produces (for your paper)

- **Step 1**: 4 trained classifiers of increasing capacity (TinyCNN, ResNet-18,
  ResNet-34, ResNet-50) fine-tuned on CIFAR-100.
- **Step 2**: Two test sets — `clean` (normal CIFAR-100 test images) and
  `degraded` (same images with low-brightness/high-noise/blur transforms
  simulating night/fog/poor sensor conditions).
- **Step 3**: For each classifier and each environment, measures:
  - $C_i$: average execution (inference) time in ms
  - $P_i$: success probability (probability the IDK-wrapped classifier returns
    a real class rather than IDK, based on a confidence threshold)
  - Pairwise dependence table (Prob-S / Prob-A as in the arbitrary-dependence paper)
- **Step 4**: Reusable implementations of:
  - Algorithm 1 (OptOrderIndependent) — sort by $C_i/P_i$
  - Algorithm 4 (deadline-constrained DP for independent classifiers)
- **Step 5**: Computes optimal cascade for `clean` and `degraded` separately,
  reports expected duration, and checks whether the orderings differ →
  **this is your headline empirical result**.
- **Step 6**: Derives and checks the perturbation bound: how much can
  $(C_i, P_i)$ drift before two adjacent classifiers in the cascade swap order
  → **this is your theoretical contribution**.
- **Step 7**: Trains a tiny CNN (or even simpler: a brightness-histogram +
  logistic regression) to classify "clean vs degraded" — this is your
  runtime environment detector.
- **Step 8**: Puts it all together — detect environment, pick the
  corresponding precomputed optimal cascade, run it on a batch of test images,
  report timing + accuracy compared to using a single static cascade.

## 5. Notes on Compute Budget

- ResNet-50 fine-tuning on CIFAR-100 is feasible on RTX 3060 (8-12GB VRAM) with
  batch size 64-128 and mixed precision (`torch.cuda.amp`).
- If short on time, use `--pretrained-only` flag in step 1 to skip fine-tuning
  and use ImageNet-pretrained weights with a new final layer trained for a
  few epochs only (linear probing) — still gives meaningfully different
  $(C_i, P_i)$ profiles across model sizes.
- All scripts cache intermediate results (`results/*.json`, `results/*.csv`)
  so you can re-run later steps without redoing earlier ones.
