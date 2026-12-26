# Part 2 full multi-seed training runs

This document records the GPU throughput benchmark, the chosen environment-step
budget, the training configuration, and the exact reproduction commands for the
reported full multi-seed MAPPO training runs (GitHub issue #18, part of #11).

## Hardware requirement

Full multi-seed training requires a **CUDA GPU with at least 16 GB nominal
VRAM** (for example an NVIDIA GeForce RTX 4060 Ti 16 GB). CPU and MPS are only
for tiny smoke budgets and CI. `scripts/train.py` defaults `--device` to
`cuda`, fails fast if CUDA is unavailable instead of silently falling back to
CPU, rejects CUDA devices below 16 GB nominal VRAM, and rejects full-budget
CPU/MPS runs. Every benchmark and training command below passes
`--device cuda` explicitly. Do not start full multi-seed training on CPU/MPS.

Benchmark and training host: NVIDIA GeForce RTX 4060 Ti (16 GB nominal VRAM,
15.6 GiB reported by PyTorch), `torch 2.16.0+cu132` (CUDA 13.2).

## Throughput benchmark and budget choice

The benchmark command is:

```bash
uv run python scripts/benchmark_training.py \
  --device cuda \
  --results-dir results
```

`scripts/benchmark_training.py` measures, for each evaluation preset, 51,200
environment steps of pure training (rollouts, PPO updates, environment
stepping, and observation encoding, excluding greedy validation), followed by
one timed greedy validation check on the 30 validation-split scenarios
(seeds 5000–5029). It projects wall-clock time for candidate budgets using the
configured 20,000-step validation cadence. The machine-readable result is
written to the git-ignored `results/training_benchmark.json`. (The recorded
run used the original host's absolute results path; the relative path above,
from the repository root, produces the same layout.)

Recorded benchmark results on the RTX 4060 Ti:

| Preset | Benchmark steps | Train wall clock | Train throughput | Validation (30 scenarios) | Projected 300k run |
|---|---:|---:|---:|---:|---:|
| `default` | 51,200 | 33.22 s | 1541.1 steps/s | 4.33 s | 195 s + 16 × 4.33 s ≈ 4.4 min |
| `hard_medium` | 51,200 | 30.73 s | 1666.2 steps/s | 2.05 s | 180 s + 16 × 2.05 s ≈ 3.5 min |
| `hard_large` | 51,200 | 30.58 s | 1674.4 steps/s | 3.19 s | 179 s + 16 × 3.19 s ≈ 3.8 min |

Projections printed by the benchmark for all candidate budgets (train plus
validation checks at the 20,000-step cadence):

| Preset | 100,000 steps | 200,000 steps | 300,000 steps | 400,000 steps |
|---|---:|---:|---:|---:|
| `default` | 1.5 min | 3.0 min | 4.4 min | 5.8 min |
| `hard_medium` | 1.2 min | 2.4 min | 3.5 min | 4.7 min |
| `hard_large` | 1.3 min | 2.6 min | 3.8 min | 5.1 min |

### Chosen budget and rationale

- **Budget:** `total_environment_steps: 300000` per training seed, with
  `validation_interval_steps: 20000` and `validation_scenario_count: 30`
  (including a validation check at step 0).
- **Rationale:** The measured throughput puts 300,000 steps at roughly
  3.5–4.4 minutes per seed on the target GPU, comfortably inside the expected
  minutes-to-about-1-hour-per-seed range while giving the PPO policy three times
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
  --results-dir results
```

Full training runs (all three presets × seeds 0, 1, 2). The recorded runs used
absolute results directories under the original host's git-ignored `results/`
area (the `/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results`
prefix); the portable loop below uses the equivalent relative paths from the
repository root, uses the committed `configs/training_default.yaml`, requests
`--device cuda`, and captures each run's stdout/stderr to
`results/console_logs/train_<preset>_seed_<seed>.log`:

```bash
mkdir -p results/console_logs
for preset in default hard_medium hard_large; do
  for seed in 0 1 2; do
    uv run python scripts/train.py \
      --config configs/training_default.yaml \
      --preset "$preset" --seed "$seed" --device cuda \
      --results-dir "results/train_${preset}_seed_${seed}" \
      > "results/console_logs/train_${preset}_seed_${seed}.log" 2>&1
  done
done
```

For a single run, add the same redirection, e.g.
`> results/console_logs/train_default_seed_0.log 2>&1` (creating
`results/console_logs/` first).

After the training runs, generate the machine-readable summary of all runs:

```bash
uv run python scripts/summarize_training_runs.py --results-dir results
```

This writes `results/training_runs_summary.json`. Together with the benchmark
above (`results/training_benchmark.json`) and the captured console logs
(`results/console_logs/train_<preset>_seed_<seed>.log` for each of the nine
runs), these commands regenerate every recorded training artifact.

Each run directory contains:

- `checkpoint.pt` — lexicographically selected validation-best policy weights,
  architecture, environment config, and metadata (preset, training seed,
  config, code commit, device, selected environment steps, wall-clock time).
- `training_log.json` — full config, commit, device, environment steps,
  wall-clock time, update records, validation records, and selected validation.
- `updates.csv` — PPO update losses, entropy, returns, values, and timing.
- `validation_metrics.csv` — greedy validation metrics every check.
- `learning_curves.png` — losses, entropy, returns, and validation curves.

## Reported run results

All nine runs completed with exit code 0 from training code commit
`2ac62f6408481c91c3f09dbfe17da2bb4ec30c83` (`2ac62f6`) on the RTX 4060 Ti,
each with `device: cuda:0`, 300,000 environment steps, 586 PPO updates, and 16
greedy validation checks on validation seeds 5000–5029. Every run directory
contains a CUDA-trained selected `checkpoint.pt` that reloads with matching
metadata/config, finite CSV/JSON logs, and a valid `learning_curves.png`.
Artifacts are generated under the git-ignored main-repository results area and
are not committed; a machine-readable summary of the verified runs is written to
`results/training_runs_summary.json` by
`uv run python scripts/summarize_training_runs.py --results-dir results`, and
each run's captured stdout/stderr is under
`results/console_logs/train_<preset>_seed_<seed>.log` (see the reproduction
commands above).

| Preset | Seed | Budget | Wall clock (s) | Selected step | Selected validation detection | Selected validation coverage | Selected validation mission efficiency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `default` | 0 | 300000 | 258.02 | 220160 | 0.733 | 0.783 | 13.154 |
| `default` | 1 | 300000 | 257.37 | 300000 | 0.822 | 0.799 | 16.941 |
| `default` | 2 | 300000 | 257.13 | 300000 | 0.778 | 0.802 | 22.062 |
| `hard_medium` | 0 | 300000 | 216.74 | 120320 | 0.427 | 0.550 | 40.000 |
| `hard_medium` | 1 | 300000 | 213.82 | 300000 | 0.640 | 0.645 | 35.857 |
| `hard_medium` | 2 | 300000 | 217.20 | 300000 | 0.593 | 0.622 | 26.667 |
| `hard_large` | 0 | 300000 | 234.26 | 120320 | 0.317 | 0.405 | NaN (no validation episode completed) |
| `hard_large` | 1 | 300000 | 232.22 | 260096 | 0.306 | 0.401 | NaN (no validation episode completed) |
| `hard_large` | 2 | 300000 | 234.43 | 300000 | 0.400 | 0.452 | 55.000 |

Each checkpoint path is
`results/train_<preset>_seed_<seed>/checkpoint.pt` relative to the repository
root (recorded under the original host's absolute
`/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results` prefix).
The selected validation metrics are greedy means over the 30 validation
scenarios; mission efficiency is averaged only over episodes that found every
survivor (the selected `hard_large` seeds 0 and 1 checkpoints completed no
validation episodes, so it is undefined/NaN there). Selected validation means
± population standard deviation across the three training seeds:

| Preset | Detection | Coverage | Mission efficiency |
|---|---:|---:|---:|
| `default` | 0.778 ± 0.036 | 0.795 ± 0.008 | 17.39 ± 3.65 |
| `hard_medium` | 0.553 ± 0.092 | 0.606 ± 0.041 | 34.17 ± 5.57 |
| `hard_large` | 0.341 ± 0.042 | 0.419 ± 0.023 | 55.00 (1 completed seed) |

## P1 campaign reproduction commands

The contract-clean campaign in issues #22/#23 (reported in
`docs/semester-project-report.md` §3.3 and §5.5) is reproduced with the committed
experiment configs and scripts below. **Honest source note:** the recorded
campaign percentages exist only in issues #22/#23 — no campaign aggregate
artifact is committed in this repository — so rerunning these commands
*regenerates* the aggregates from fresh training logs; it does not recompute
the recorded figures from committed artifacts. P1 ego
(`configs/experiments/p1_ego.yaml`) is the accepted campaign candidate, not
the documented default.

The single change in `p1_ego.yaml` versus `p0_control.yaml` (the campaign
control) is `actor_architecture: legacy -> ego`; both use
`learning_rate: 0.0006` (the legacy documented default above uses 0.0003).
All other settings match the legacy runs: 300,000 steps, 8×64, validation
every 20,000 steps on 30 scenarios.

Train P1 (3 presets × seeds 0, 1, 2 on CUDA). The run directories are grouped
per experiment as `results/p1_ego/<preset>_seed_<seed>/`, which is the layout
`scripts/aggregate_campaign.py` expects (it also accepts `<preset>_seed<N>`;
keep the experiment directory name `p1_ego` — the aggregator keys its
accepted-candidate thresholds by that name):

```bash
mkdir -p results/console_logs
for preset in default hard_medium hard_large; do
  for seed in 0 1 2; do
    uv run python scripts/train.py \
      --config configs/experiments/p1_ego.yaml \
      --preset "$preset" --seed "$seed" --device cuda \
      --results-dir "results/p1_ego/${preset}_seed_${seed}" \
      > "results/console_logs/train_p1_${preset}_seed_${seed}.log" 2>&1
  done
done
```

Build the P0 incumbent campaign the same way, with
`configs/experiments/p0_control.yaml` and the `results/p0_control/` layout,
for the incumbent comparison in the aggregation step:

```bash
mkdir -p results/console_logs
for preset in default hard_medium hard_large; do
  for seed in 0 1 2; do
    uv run python scripts/train.py \
      --config configs/experiments/p0_control.yaml \
      --preset "$preset" --seed "$seed" --device cuda \
      --results-dir "results/p0_control/${preset}_seed_${seed}" \
      > "results/console_logs/train_p0_${preset}_seed_${seed}.log" 2>&1
  done
done
```

Aggregate the validation campaign and decide Part F acceptance against the
P0 incumbent (omit `--incumbent-dir` for candidate-only scores; only pass
`--tests-passed` when the test suite actually passed). Part F is the
acceptance protocol from issue #22: the deficit is the weighted shortfall
against the Baseline explorer validation targets, and the safeguards are
per-preset drop limits:

```bash
uv run python scripts/aggregate_campaign.py \
  --experiment-dir results/p1_ego \
  --incumbent-dir results/p0_control \
  --config configs/experiments/p1_ego.yaml \
  --output results/p1_ego/campaign_summary.json \
  --tests-passed
```

Held-out test evaluation note: `scripts/run_final_evaluation.py` uses a
different layout — its results root must contain
`train_<preset>_seed_<seed>/checkpoint.pt` — so stage the nine P1 run
directories under a separate root first (symlinks shown), then evaluate:

```bash
mkdir -p results/p1_eval_root
for preset in default hard_medium hard_large; do
  for seed in 0 1 2; do
    ln -sfn "../p1_ego/${preset}_seed_${seed}" "results/p1_eval_root/train_${preset}_seed_${seed}"
  done
done
uv run python scripts/run_final_evaluation.py \
  --results-dir results/p1_eval_root \
  --output-dir results/p1_eval_root/final_evaluation \
  --device cpu \
  --scenario-count 100 \
  --training-seeds 0 1 2
```

These P1 test figures are reported second, labelled as a candidate, in the
report (§5.5); the test scenarios were never used for training, tuning, or
checkpoint selection, and their earlier historical evaluation is disclosed
there.

## Masked variant (spec #25 / ADR-0003, after the recorded Part 2 runs)

The nine runs above are the recorded, unmasked Part 2 runs and are unchanged.
After those runs, spec #25 added legal-move masking as an **opt-in** variant
only — `legal_move_masking: true` (`--legal-move-masking`), default **off** —
recorded formally in [`docs/adr/0003-legal-move-masking.md`](adr/0003-legal-move-masking.md),
which supersedes only ADR-0002's "no action masking" clause. The committed
defaults in `configs/training_default.yaml` are unchanged: the legacy actor
with masking off (the omitted field defaults to `false` in `TrainingConfig`).
Unmasked P1 is the accepted campaign candidate and the incumbent for #25.
The masked example configuration is
`configs/experiments/p1_masked.yaml` (ego actor, otherwise identical to the P1
configuration). When masking is enabled, moves illegal in the drone's current
sensor window — a visible wall, a visible occupied cell, or outside the map —
are excluded consistently in rollout sampling, PPO updates, and greedy
selection; stay is always legal and the environment's collision semantics are
unchanged. Masked checkpoints are variant-tagged (`legal_move_masking` in
metadata) and loading with a mismatched variant fails clearly.

The masked campaign (300,000 steps, seeds 0–2, validation-only selection) was
accepted against the unmasked P1 incumbent, with a claimed `hard_large`
survivor-detection gain of +0.275926 against the predeclared 0.06 threshold.
Per-preset detection/coverage/completion numbers — and the caveat that the
collision reduction is partly by construction, so the gains are legality
information rather than learned collision avoidance — are in the numbers
package, [`docs/issue25-masked-campaign-results.md`](issue25-masked-campaign-results.md).
Headline unmasked results are unchanged.
