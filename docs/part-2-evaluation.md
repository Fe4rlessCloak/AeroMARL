# Part 2 final held-out evaluation and comparison outputs

This document records the final held-out test evaluation protocol, the exact
reproduction command, the artifact layout, and the reported comparison results
for the baseline explorer and all selected learned checkpoints (GitHub issue
#19, part of #11). It uses the evaluation harness in
`src/aeromarl/evaluation.py` through the reproducible driver in
`src/aeromarl/final_evaluation.py` and `scripts/run_final_evaluation.py`.

## Protocol

- **Methods:** the Part 1 baseline explorer and every selected learned
  checkpoint from the #18 multi-seed training runs: one checkpoint per
  evaluation preset and training seed combination
  (`default`, `hard_medium`, `hard_large` × training seeds `0`, `1`, `2`, nine
  checkpoints total). Each checkpoint was selected by validation metrics from
  the validation split (seeds `5000–5029`) before this evaluation.
- **Held-out test scenarios:** the test split seeds `10000–10099` (never used
  for training, tuning, or checkpoint selection; previously evaluated
  historically for earlier policies, so not pristine/never-seen) — exactly
  100 test scenarios per preset per method. Baseline and learned
  methods run on the exact same test scenario seeds for each preset.
- **No test leakage:** no retraining, tuning, or checkpoint selection happens
  on test scenarios. Checkpoints are loaded with preset/config compatibility
  validation, and learned actions are greedy deterministic argmax actions.
- **Unchanged Part 1 metrics:** all five metric formulas and summaries come
  from `src/aeromarl/metrics.py`. The environment, runner, policy callable,
  and episode recording are unchanged.
- **Aggregation conventions:**
  - Baseline and per-training-seed rows report mean ± **population standard
    deviation across test episodes** for that method.
  - The pooled learned summary combines all `100 × number of training seeds`
    test episodes across the training seeds (300 episodes for the default
    three seeds), still using episode-level mean and population standard
    deviation.
  - The learned **training-seed aggregate** reports the mean ± **population
    standard deviation across the per-training-seed episode means**, i.e.
    variability across independent training seeds. For mission efficiency, a
    seed with no completed mission has no finite mean (`n/a`) and is omitted
    from that aggregate; `seed_variability.csv` records
    `finite_training_seed_count`.
  - Mission efficiency is averaged only over episodes that found every
    survivor. Excluded episode counts report how many episodes ended without
    finding all survivors and were therefore omitted from mission efficiency.

## Exact reproduction command

Run from the repository root (dependencies are managed with `uv`; see
`pyproject.toml` and `uv.lock`). Evaluation defaults to CPU, which is fast
enough for all 3 presets × 4 methods × 100 scenarios and is fully reproducible;
`--device cuda` or `--device mps` may also be passed to the same command, and
tests never require a GPU. The command reads the selected checkpoints from
`train_<preset>_seed_<seed>/checkpoint.pt` under the given base results
directory and writes all final artifacts under the requested output directory
(git-ignored `results/final_evaluation/`):

```bash
uv sync
uv run python scripts/run_final_evaluation.py \
  --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results" \
  --output-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/final_evaluation" \
  --device cpu \
  --scenario-count 100
```

`--scenario-count` defaults to `100` and accepts values from 1 to 100 for
smaller smoke runs; the reported comparison uses the default 100 scenarios
(seeds `10000–10099`). `--presets` defaults to all three presets and
`--training-seeds` defaults to `0 1 2`. For the reported run, the expected
checkpoint paths are:

```text
results/train_default_seed_0/checkpoint.pt
results/train_default_seed_1/checkpoint.pt
results/train_default_seed_2/checkpoint.pt
results/train_hard_medium_seed_0/checkpoint.pt
results/train_hard_medium_seed_1/checkpoint.pt
results/train_hard_medium_seed_2/checkpoint.pt
results/train_hard_large_seed_0/checkpoint.pt
results/train_hard_large_seed_1/checkpoint.pt
results/train_hard_large_seed_2/checkpoint.pt
```

The driver fails clearly if any expected checkpoint is missing or
incompatible. Given the same checkpoints and test seeds, the JSON, CSV,
Markdown, and PNG artifacts are deterministic and contain no absolute
output paths (covered by `tests/test_final_evaluation.py`). They are not
timestamp-free: JSON preserves checkpoint metadata verbatim, including any
timestamps embedded in the selected checkpoints, so identical checkpoints
regenerate identical artifacts. This driver only evaluates the test
split (seeds `10000–10099`; never used for training, tuning, or checkpoint
selection, but previously evaluated historically for earlier policies — so
not pristine/never-seen); there is no configurable split option.

## Artifact layout

All generated files live under the git-ignored
`results/final_evaluation/` directory and are not committed:

```text
results/final_evaluation/
├── final_evaluation_summary.json           # aggregate machine-readable summary
├── comparison_table.csv                    # wide per-preset comparison rows
├── comparison_table.md                     # report-ready Markdown tables
├── per_training_seed_summary.csv           # baseline + each training seed per preset
├── seed_variability.csv                    # per-seed means, aggregate across seeds, excluded counts
├── per_preset/
│   ├── <preset>_test_comparison.json       # full payload + all episodes (baseline + 3 learned seeds)
│   ├── <preset>_test_comparison_episodes.csv
│   └── <preset>_test_comparison_summary.csv
└── plots/
    ├── <preset>_comparison.png             # all five metrics + mission-efficiency exclusions
    ├── <preset>_seed_variability.png       # per-seed points ± episode std vs baseline and seed mean ± seed std
    └── overview_comparison.png             # all presets: baseline vs learned seed mean
```

The aggregate JSON contains, per preset, baseline, per-training-seed records
(with checkpoint metadata), the pooled learned episode summary, and the
training-seed variability summary (mean/std/min/max/count and per-seed means).
Tables include all five metrics as mean and population standard deviation,
excluded episode counts for mission efficiency, and training-seed variability.

## Reported final evaluation results

Evaluated with `--device cpu` on the nine selected checkpoints from training
code commit `2ac62f6408481c91c3f09dbfe17da2bb4ec30c83` (`2ac62f6`). Each
method row below uses 100 held-out test scenarios (baseline and each training
seed on identical seeds `10000–10099`); the learned aggregate row summarizes
the three per-training-seed means and reports its total excluded episode count
over the 300 training-seed episodes. Mission efficiency is `n/a` when no test
episode completed the mission (or, for the aggregate, when no seed has a
finite mission-efficiency mean).

### Preset `default` (16×16, wall density 0.15, 3 drones, 3 survivors, sensor radius 3, step limit 200)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 32/100 | 0.797 ± 0.340 | 0.797 ± 0.151 | 24.26 ± 12.54 | 0.938 ± 0.057 | 195.46 ± 258.64 |
| Learned seed 0 | 100 | 49/100 | 0.743 ± 0.316 | 0.790 ± 0.119 | 20.45 ± 14.53 | 0.945 ± 0.060 | 55.66 ± 118.58 |
| Learned seed 1 | 100 | 57/100 | 0.747 ± 0.254 | 0.801 ± 0.119 | 21.37 ± 15.22 | 0.952 ± 0.059 | 33.05 ± 72.93 |
| Learned seed 2 | 100 | 29/100 | 0.863 ± 0.236 | 0.807 ± 0.120 | 20.83 ± 13.24 | 0.925 ± 0.065 | 45.45 ± 110.54 |
| Learned (mean ± std across training seeds) | 300 | 135/300 | 0.784 ± 0.056 | 0.799 ± 0.007 | 20.88 ± 0.38 | 0.941 ± 0.011 | 44.72 ± 9.24 |

### Preset `hard_medium` (20×20, wall density 0.15, 4 drones, 5 survivors, sensor radius 2, step limit 100)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 44/100 | 0.772 ± 0.305 | 0.755 ± 0.180 | 59.86 ± 24.90 | 0.949 ± 0.037 | 175.48 ± 132.91 |
| Learned seed 0 | 100 | 97/100 | 0.384 ± 0.269 | 0.524 ± 0.145 | 24.00 ± 7.26 | 0.976 ± 0.016 | 70.11 ± 88.18 |
| Learned seed 1 | 100 | 85/100 | 0.562 ± 0.287 | 0.621 ± 0.163 | 34.93 ± 18.18 | 0.962 ± 0.041 | 22.68 ± 47.39 |
| Learned seed 2 | 100 | 85/100 | 0.582 ± 0.286 | 0.628 ± 0.142 | 28.80 ± 19.57 | 0.959 ± 0.041 | 30.46 ± 46.93 |
| Learned (mean ± std across training seeds) | 300 | 267/300 | 0.509 ± 0.089 | 0.591 ± 0.048 | 29.24 ± 4.47 | 0.966 ± 0.008 | 41.08 ± 20.77 |

### Preset `hard_large` (24×24, wall density 0.20, 4 drones, 6 survivors, sensor radius 2, step limit 150)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 47/100 | 0.792 ± 0.275 | 0.773 ± 0.190 | 98.66 ± 32.78 | 0.956 ± 0.029 | 283.01 ± 188.69 |
| Learned seed 0 | 100 | 100/100 | 0.288 ± 0.218 | 0.385 ± 0.113 | n/a | 0.986 ± 0.004 | 82.34 ± 112.22 |
| Learned seed 1 | 100 | 99/100 | 0.318 ± 0.240 | 0.411 ± 0.129 | 10.00 ± 0.00 | 0.983 ± 0.019 | 27.66 ± 59.28 |
| Learned seed 2 | 100 | 98/100 | 0.435 ± 0.264 | 0.520 ± 0.138 | 67.50 ± 0.50 | 0.979 ± 0.008 | 93.39 ± 107.30 |
| Learned (mean ± std across training seeds) | 300 | 297/300 | 0.347 ± 0.063 | 0.439 ± 0.058 | 38.75 ± 28.75 | 0.982 ± 0.003 | 67.80 ± 28.74 |

For `hard_large` mission efficiency, seed 0 has no completed test episode
(`100/100` excluded, so its per-seed mean is `n/a`) and seed 1 has one completed
episode (`99/100` excluded), so the seed aggregate uses the finite seed means
from seeds 1 and 2 only. The authoritative generated tables with full
precision, per-episode records, and plots are under
`results/final_evaluation/`.

## Verification

```bash
uv run pytest tests/test_final_evaluation.py
uv run pytest
```

The final evaluation test module covers per-preset and aggregate JSON/CSV
schema, identical scenario seeds for baseline and learned methods, excluded
episode counts, finite/expected metric fields, deterministic byte-identical
artifacts for repeated runs with the same inputs, required PNG plots, missing
checkpoint/input validation, and the CLI path.
