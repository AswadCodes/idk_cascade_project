# Adaptive IDK Cascade — Experiment Suite

Empirical study of an online, adaptive skip-threshold controller for a
3-stage IDK ("I Don't Know") classifier cascade (ResNet18 → ResNet34 →
ResNet152) under distribution shift, benchmarked against static baselines
from the IDK-cascade literature.

Builds on / positioned against:
- Baruah, Burns, Davis, Wu — *Optimally ordering IDK classifiers subject to
  deadlines*, Real-Time Systems (2023)
- Abdelzaher, Agrawal, Baruah, Burns, Davis, Guo, Hu — *Scheduling IDK
  classifiers with arbitrary dependences to minimize expected time to
  successful classification*, Real-Time Systems (2023)

Those papers solve the **offline** problem: given classifiers profiled once
under a fixed, stationary distribution, find the provably optimal static
cascade order/threshold. This code asks what happens when the deployment
distribution **drifts** after profiling (clean → mild → severe corruption,
in various patterns), and whether an online controller that updates the
skip threshold every N images can do better than a single fixed threshold
under that drift.

## Status (read this before trusting any number below)

- The **full 5-term adaptive controller loses** to a plain fixed threshold —
  slower *and* less accurate, in all 4 drift scenarios tested, at very high
  statistical confidence (Wilcoxon, p < 1e-6). See `stat_significance_all.csv`.
- Ablating the controller down to **4 terms (removing the latency-feedback
  term, `alpha_latency`)** flips this: the corrected controller beats fixed
  on accuracy in all 4 scenarios (+0.3–0.4pp, p < 1e-5) and on latency in
  2 of 4 (the other 2 are marginally slower, ~0.3% relative). See
  `fix_validation_no_alpha_vs_fixed_*.csv`.
- **Not yet verified**: whether the controller's threshold actually reacts
  correctly at the moment conditions change (a "post-switch recovery" check),
  and whether `update_every=25` / `window=100` are good choices — no ablation
  has been run on those two settings for the corrected controller.
- **Likely bug**: the skip-predictor model-selection picks by raw accuracy,
  which appears to reward degenerate near-"never try B" classifiers under
  class imbalance in `mild`/`severe` (recall as low as 0.10). Predictor
  results should be re-checked with AUC or balanced-accuracy selection
  before citing them.

The honest current claim this code supports is: **a naively-designed
multi-signal adaptive threshold controller backfires under distribution
shift; removing the self-defeating latency-feedback term recovers a small
but statistically consistent accuracy gain over a static threshold, at
roughly neutral latency cost.** That is narrower than "adaptive beats
static because it reacts to changing conditions" — that stronger claim is
not yet demonstrated.

## What the code does, section by section

| Section | Purpose |
|---|---|
| 1–2 | Imports, seeding, global config, a config hash (`CONFIG_TAG`) so cached profiles from different settings never collide |
| 3 | Downloads ImageNetV2 via Hugging Face, rebuilds it as an `ImageFolder`, with a label-index sanity check (aborts if class count isn't ~1000) |
| 4–5 | Loads ResNet18/34/152, applies synthetic corruption (brightness + noise + blur) per environment, profiles each model on each environment (confidence, entropy, margin, correctness, timing) |
| — | **Latency calibration**: measures true batch-size-1 inference time separately and rescales the batched `time_ms` values to match it — batched-forward-pass timing otherwise understates real sequential cascade latency |
| 6 | Cascade simulators: `static_abc` (always try B), `fixed` (skip threshold = 0.30), `oracle` (label-using upper bound), grid search over skip thresholds |
| 7 | Skip predictors: 5 classifier types (RF, tree, logreg, gboost, MLP) trained on A's confidence/entropy/margin, best picked per domain |
| 8 | **The adaptive controller** — an EMA-based online policy with 5 additive threshold terms (latency pressure, entropy, confidence drift, B-usage rate, accuracy proxy), updated every `update_every` images over a sliding `window` |
| 9–10 | Per-environment evaluation (clean/mild/severe) of all policies |
| 11 | 4 drift-stream scenarios (clean→mild→severe, clean→severe→clean, gradual, sudden switch), all policies compared |
| 12 | 30-repeat statistical testing: bootstrap 95% CIs + paired Wilcoxon tests, adaptive vs. each baseline |
| 12b | Ablation: zero out each of the 5 controller terms one at a time |
| 12c | **The test that actually matters**: the best ablated variant (`no_alpha_latency`) vs. the plain fixed baseline, properly paired and tested |
| 13–14 | Plots (threshold sweeps, Pareto latency/accuracy frontier, streaming rolling metrics, fix-validation bar chart, permutation feature importance) |
| 15–17 | Summary tables, results zipped, final file listing |

## Requirements

Google Colab with a GPU runtime (T4 or better). Installs its own
dependencies in cell 0 (`torch`, `torchvision`, `datasets`, `scikit-learn`,
`scipy`, `pandas`, `matplotlib`, `tqdm`).

## How to run

1. Open in Colab, set runtime to GPU.
2. Run top to bottom (or cell-by-cell using the `# %%` markers).
3. First run downloads ~3.7GB of ImageNetV2 data and takes a while; profiling
   results are cached per `CONFIG_TAG` under `/content/results_idk/`, so
   re-running with the same config is fast.
4. All outputs (CSVs, PNGs, JSON, a zip of everything) land in
   `/content/results_idk/` — download `adaptive_idk_results.zip` to keep them.

## Key config knobs (top of the script)

- `MAX_IMAGES_PER_ENV` — sample size per environment (3000 by default; set
  `None` for the full ~30k-image ImageNetV2 set once you're past debugging)
- `IDK_GATE` — cascade stopping confidence threshold (0.50)
- `FIXED_SKIP` — the static baseline's skip threshold (0.30)
- `N_STAT_REPEATS` — repeats per scenario for CIs/significance (30)
- `CONTROLLER_CFG` — the 5 adaptive-controller weights; set any to `0.0` to
  ablate that term
- `STREAM_SCENARIOS` — the 4 drift patterns tested

## Output files that matter most

- `summary_env_methods.csv` — all policies, per static environment
- `streaming_summary_all.csv` — all policies, per drift scenario
- `stat_significance_all.csv` — full adaptive vs. baselines (adaptive loses)
- `ablation_controller_terms_*.csv` — which of the 5 terms helps/hurts
- `fix_validation_no_alpha_vs_fixed_*.csv` — **the key result table**:
  corrected controller vs. fixed baseline, 30 repeats, paired Wilcoxon
- `predictor_validation.csv` — per-domain predictor metrics (check recall
  before trusting these — see caveat above)

## Recommended next steps before writing the paper

1. Re-select the "best" skip predictor by AUC or balanced accuracy instead
   of raw accuracy, and re-check whether it's actually learning a rule or
   collapsing to "never try B" under class imbalance.
2. Add a post-switch recovery analysis: accuracy/latency in the first N
   images after each environment transition, corrected-adaptive vs. fixed,
   to actually test "reacts better to changing conditions" rather than
   assume it.
3. Ablate `update_every` and `window` on the corrected (`no_alpha_latency`)
   controller specifically — the current ablation only varies the 5 weight
   terms, not the update cadence.
4. Add the predictor policy to the drift-stream comparison alongside the
   corrected adaptive controller — currently they're only compared
   per-static-environment, not under drift.
