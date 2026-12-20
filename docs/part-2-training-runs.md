# Part 2 full multi-seed training runs

This document records the GPU throughput benchmark, the chosen environment-step
budget, the training configuration, and the exact reproduction commands for the
reported full multi-seed MAPPO training runs (GitHub issue #18, part of #11).

## Hardware requirement

Full multi-seed training requires a **CUDA GPU with at least 16 GB VRAM** (for
example an NVIDIA GeForce RTX 4060 Ti 16 GB). CPU and MPS are only for smoke
tests and CI. Every benchmark and training command below passes
`--device cuda`; `scripts/train.py` fails fast if CUDA is unavailable instead
of silently falling back to CPU. Do not start full multi-seed training on
CPU/MPS.

Benchmark and training host: NVIDIA GeForce RTX 4060 Ti (16 GB VRAM, 15.6 GiB
reported by PyTorch), `torch 2.16.0+cu132` (CUDA 13.2).

## Throughput benchmark and budget choice

The benchmark command is:

```bash
uv run python scripts/benchmark_training.py \
  --device cuda \
  --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results"
```

`scripts/benchmark_training.py` measures, for each evaluation preset, 51,200
environment steps of pure training (rollouts, PPO updates, environment
stepping, and observation encoding, excluding greedy validation), followed by
one timed greedy validation check on the 30 validation-split scenarios
(seeds 5000–5029). It projects wall-clock time for candidate budgets using the
configured 20,000-step validation cadence. The machine-readable result is
written to the git-ignored `results/training_benchmark.json`.

Recorded benchmark results on the RTX 4060 Ti:

| Preset | Benchmark steps | Train wall clock | Train throughput | Validation (30 scenarios) | Projected 300k run |
|---|---:|---:|---:|---:|---:|
| `default` | 51,200 | 33.82 s | 1513.9 steps/s | 4.18 s | 198 s + 16 × 4.18 s ≈ 4.4 min |
| `hard_medium` | 51,200 | 31.22 s | 1639.9 steps/s | 2.15 s | 183 s + 16 × 2.15 s ≈ 3.6 min |
| `hard_large` | 51,200 | 31.78 s | 1611.1 steps/s | 3.40 s | 186 s + 16 × 3.40 s ≈ 4.0 min |

Projections printed by the benchmark for all candidate budgets (train plus
validation checks at the 20,000-step cadence):

| Preset | 100,000 steps | 200,000 steps | 300,000 steps | 400,000 steps |
|---|---:|---:|---:|---:|
| `default` | 1.5 min | 3.0 min | 4.4 min | 5.9 min |
| `hard_medium` | 1.2 min | 2.4 min | 3.6 min | 4.8 min |
| `hard_large` | 1.4 min | 2.7 min | 4.0 min | 5.3 min |

### Chosen budget and rationale

- **Budget:** `total_environment_steps: 300000` per training seed, with
  `validation_interval_steps: 20000` and `validation_scenario_count: 30`
  (including a validation check at step 0).
- **Rationale:** The measured throughput puts 300,000 steps at roughly
  3.6–4.4 minutes per seed on the target GPU, comfortably inside the expected
  minutes-to-about-1-hour-per-seed range while giving the PPO policy four times
  the initial 100,000-step placeholder more experience than an earlier
  100k-step CUDA probe (which already showed validation improvement from
  initial detection 0.289/coverage 0.527 to detection 0.467/coverage 0.678
  by ~50k steps). All 9 runs (3 presets × seeds 0, 1, 2) complete in roughly
  35 minutes sequentially. The budget remains configurable through
  `--total-environment-steps` / YAML and is not hard-coded in the training
  loop.
- The chosen settings are committed in `configs/training_default.yaml` and match
  the `TrainingConfig` defaults in `src/aeromarl/training_config.py`.

Shared hyperparameters (unchanged from the #15 training defaults, applied to
all presets and seeds):

| Setting | Value |
|---|---:|
| `num_envs` | 8 |
| `rollout_steps` | 64 |
| `learning_rate` | 0.0003 |
| `discount` | 0.99 |
| `gae_lambda` | 0.95 |
| `clip_range` | 0.2 |
| `epochs` | 4 |
| `minibatches` | 4 |
| `entropy_coef` | 0.01 |
| `value_coef` | 0.5 |
| `max_grad_norm` | 0.5 |
| `validation_interval_steps` | 20000 |
| `validation_scenario_count` | 30 |
| `validate_at_start` | true |
| `total_environment_steps` | 300000 |

Training scenarios come only from the training split (seeds 0–999).
Validation and lexicographic checkpoint selection use only the validation split
(seeds 5000–5029). Test scenarios (seeds 10000–10099) are never touched by
training, tuning, or checkpoint selection.

## Exact reproduction commands

Setup, from the repository root:

```bash
uv sync
uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
```

Optional throughput benchmark (same as above):

```bash
uv run python scripts/benchmark_training.py \
  --device cuda \
  --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results"
```

Full training runs (all three presets × seeds 0, 1, 2). Each command passes an
absolute results directory under the main repository's git-ignored `results/`
area, uses the committed `configs/training_default.yaml`, and requests
`--device cuda`:

```bash
uv run python scripts/train.py --config configs/training_default.yaml --preset default --seed 0 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_default_seed_0"
uv run python scripts/train.py --config configs/training_default.yaml --preset default --seed 1 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_default_seed_1"
uv run python scripts/train.py --config configs/training_default.yaml --preset default --seed 2 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_default_seed_2"

uv run python scripts/train.py --config configs/training_default.yaml --preset hard_medium --seed 0 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_hard_medium_seed_0"
uv run python scripts/train.py --config configs/training_default.yaml --preset hard_medium --seed 1 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_hard_medium_seed_1"
uv run python scripts/train.py --config configs/training_default.yaml --preset hard_medium --seed 2 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_hard_medium_seed_2"

uv run python scripts/train.py --config configs/training_default.yaml --preset hard_large --seed 0 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_hard_large_seed_0"
uv run python scripts/train.py --config configs/training_default.yaml --preset hard_large --seed 1 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_hard_large_seed_1"
uv run python scripts/train.py --config configs/training_default.yaml --preset hard_large --seed 2 --device cuda --results-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/train_hard_large_seed_2"
```

Each run directory contains:

- `checkpoint.pt` — lexicographically selected validation-best policy weights,
  architecture, environment config, and metadata (preset, training seed,
  config, code commit, device, selected environment steps, wall-clock time).
- `training_log.json` — full config, commit, device, environment steps,
  wall-clock time, update records, validation records, and selected validation.
- `updates.csv` — PPO update losses, entropy, returns, values, and timing.
- `validation_metrics.csv` — greedy validation metrics every check.
- `learning_curves.png` — losses, entropy, returns, and validation curves.

## Reported run artifacts

Artifacts are generated under the git-ignored main-repository results area and
are not committed. A machine-readable summary of the completed runs is written
to `results/training_runs_summary.json`.
