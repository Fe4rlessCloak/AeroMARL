# AeroMARL Part 2 report: MAPPO-style learned cooperative policy

## Executive summary

Part 2 adds a learned cooperative search policy to AeroMARL: a parameter-sharing feedforward CNN actor trained with PPO and a centralized critic on the unchanged Part 1 simulator. One policy is trained per evaluation preset (`default`, `hard_medium`, `hard_large`) with three independent training seeds each (nine 300,000-environment-step runs on an NVIDIA GeForce RTX 4060 Ti 16 GB). Checkpoints are selected using only 30 validation scenarios (seeds 5000–5029), then the baseline explorer and all nine selected checkpoints are evaluated greedily on the same untouched 100 test scenarios per preset (seeds 10000–10099).

The main findings from the recorded held-out test evaluation are:

- **The learned policies do not beat the Part 1 baseline explorer overall.** On `default` they essentially match baseline coverage (aggregate 0.799 vs baseline 0.797 — approximate parity, slightly higher for the learned aggregate) and trail slightly on held-out survivor detection (0.784 vs 0.797); on `hard_medium` and `hard_large` they trail the baseline on both detection and coverage, most sharply on the hard presets.
- **Learned policies collide far less** (aggregate collision frequency is roughly one-quarter of the baseline's on every preset), but lower collisions alone do not translate into better search performance; the policies also have higher redundant exploration and lower completion rates.
- **`default` is closest to parity.** Learned policies match baseline coverage (0.799 ± 0.007 vs 0.797 ± 0.151) and have slightly lower (better) mission efficiency on completed episodes (20.88 ± 0.38 vs 24.26 ± 12.54 steps), but lower detection (0.784 ± 0.056 vs 0.797 ± 0.340) and more excluded incomplete episodes (135/300 vs 32/100).
- **Hard presets expose severe failures.** `hard_medium` learned detection is 0.509 ± 0.089 vs 0.772 baseline, with 267/300 episodes excluded from mission efficiency. `hard_large` learned detection is 0.347 ± 0.063 vs 0.792; training seeds 0 and 1 completed **zero** and **one** of 100 held-out missions respectively, so seed 0's mission efficiency is `n/a` and the seed aggregate uses the two finite seed means only.
- **Training signals improve while held-out performance remains limited.** Rollout rewards and returns rise and the PPO-update entropy bonus falls, but validation curves are noisy, several checkpoints were selected on earlier spikes, and the learned policy remains behind the hand-written frontier explorer on the hard presets.

The rest of this report documents the method, protocol, evidence, learning curves, full comparison tables, success/failure analysis, and limitations. Exact reproduction commands are in [`README.md`](../README.md); benchmark and per-run details are in [`docs/part-2-training-runs.md`](part-2-training-runs.md); the full evaluation protocol and generated tables are in [`docs/part-2-evaluation.md`](part-2-evaluation.md). Generated result artifacts remain under the git-ignored `results/` directory.

## 1. Method

### 1.1 Algorithm and design choices

- **Algorithm:** MAPPO-style **parameter-sharing PPO** with a **centralized critic** (one shared policy per preset, no recurrent layers, no action masking in these recorded runs and by default, no reward shaping). An accessible explanation is in [`docs/rl-primer.md`](rl-primer.md); the architecture decision records are [`docs/adr/0002-mappo-pytorch.md`](adr/0002-mappo-pytorch.md) and [`docs/adr/0003-legal-move-masking.md`](adr/0003-legal-move-masking.md).
- **Masked-variant note (2026-12-27):** legal-move masking is now permitted only as an opt-in, default-off variant (`legal_move_masking`, `configs/experiments/p1_masked.yaml`) under ADR-0003, which supersedes only ADR-0002's "no action masking" clause. The unmasked contract-clean policy remains the default, and every result recorded in this report is unchanged. Masked-campaign numbers and their caveat are in [`docs/issue25-masked-campaign-results.md`](issue25-masked-campaign-results.md).
- **No new framework:** the learning stack is implemented directly in PyTorch over the existing Part 1 environment, runner, metrics, and renderer seams. Part 1 world rules, reward weights, metric formulas, and baseline explorer are unchanged.
- **Decentralized execution:** validation, test evaluation, and playback use only the actor applied to each drone's local observation encoding. The centralized critic and global state are used during training only.
- **Action space:** five actions (up, down, left, right, stay), unmasked in these recorded runs and by default. Collisions and blocked moves remain possible and are penalized by the Part 1 reward. (The opt-in masked variant excludes only moves illegal in the current sensor window; see the masked-variant note above.)
- **Stochastic vs greedy:** training samples actions stochastically and stores the sampled actions and their per-drone old log-probabilities; entropies are recomputed from the current policy during PPO updates rather than stored from rollout sampling. Validation, test evaluation, and learned playback use deterministic argmax actions for reproducibility.

### 1.2 Observation encoding

The encoder (`src/aeromarl/encoding.py`) pads every preset to one fixed architecture: maximum map side 32 and maximum sensor window 7×7 (radius 3), with masks distinguishing real cells from padding.

**Actor inputs (local only, per drone):**

| Input | Shape | Channels / values |
|---|---|---|
| Private memory | `3 × 32 × 32` | `known_open`, `known_wall`, `valid_cell_mask` |
| Current sensor window | `4 × 7 × 7` | `wall`, `survivor`, `other_drone`, `valid_window_mask`, center-padded to fixed 7×7 |
| Own position | `2` | normalized `(row, column)` in `[0, 1]` |
| Step progress | `1` | `steps / step_limit` |

The actor receives **no** frontier mask, distance-to-frontier map, baseline path, team coverage, global survivor information, or true map. It only sees what one drone can know from its own private memory, current sensor snapshot, position, and step count.

**Centralized critic inputs (training only):**

| Input | Shape | Channels / values |
|---|---|---|
| Global grid | `6 × 32 × 32` | `wall`, `open`, `covered`, `drone`, `survivor_unfound`, `survivor_found` |
| Step progress | `1` | `steps / step_limit` |

A single scalar value head produces `V(global_state)` for the team state.

### 1.3 Networks

The default `NetworkConfig` (`src/aeromarl/networks.py`) uses two 3×3 convolutions with 16 channels each for the actor's memory encoder (stride 2, then stride 2, reducing 32×32 to 8×8) and sensor encoder (stride 1, keeping 7×7), concatenated with normalized position and step progress and passed through an MLP action head `feature → 64 → 64 → 5` logits. The critic uses a similar two-convolution grid encoder (16 channels, stride 2 twice) plus step progress and an MLP `feature → 64 → 64 → 1` scalar value. Every drone shares the identical actor parameters. Checkpoints store weights, this architecture, the environment/training config, preset, training seed, code commit, device, selected environment steps, and wall-clock time; loading validates compatibility and fails clearly on mismatch.

### 1.4 Reward and truncation handling

Training uses the raw Part 1 **team reward** unchanged and creditable identically to every drone: `+10.0` per survivor found, `+0.1` per newly covered open cell, `−0.01` per step, `−0.5` per collision. GAE computes one shared advantage sequence per environment timestep and broadcasts it to all drone actions; per-drone log-probabilities (and entropies recomputed for the stored actions during the PPO update) remain separate. Episode endings distinguish:

- **termination** (all survivors found): value bootstrap zeroed;
- **truncation** (step limit reached with survivors remaining): critic value bootstrap retained, while advantage continuation is cut at the episode boundary.

This avoids corrupting value targets for long unsuccessful episodes that stop only because the mission budget ran out.

## 2. Training configuration, hardware, and throughput

### 2.1 Recorded training configuration

Committed in `configs/training_default.yaml` and matching `TrainingConfig` defaults:

| Setting | Value |
|---|---:|
| `num_envs` | 8 |
| `rollout_steps` | 64 (512 transitions per rollout) |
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

Each 300,000-step run performs 586 PPO updates and 16 greedy validation checks (step 0 plus every 20,000 steps through 300,000).

### 2.2 Hardware and recorded benchmark

Full multi-seed training requires a **CUDA GPU with at least 16 GB VRAM** (for example an RTX 4060 Ti 16 GB). CPU/MPS is only for smoke tests/CI, and `--device cuda` fails fast if unavailable. Recorded host: NVIDIA GeForce RTX 4060 Ti, 15.6 GiB reported by PyTorch, `torch 2.16.0+cu132`, CUDA 13.2.

`scripts/benchmark_training.py` measured 51,200 training steps per preset plus one 30-scenario greedy validation check on validation seeds 5000–5029. Recorded benchmark results (`results/training_benchmark.json`, code commit `2ac62f6`):

| Preset | Benchmark steps | Train wall clock | Train throughput | Validation (30 scenarios) | Projected 300k run |
|---|---:|---:|---:|---:|---:|
| `default` | 51,200 | 33.22 s | 1541.1 steps/s | 4.33 s | 195 s + 16 × 4.33 s ≈ 4.4 min |
| `hard_medium` | 51,200 | 30.73 s | 1666.2 steps/s | 2.05 s | 180 s + 16 × 2.05 s ≈ 3.5 min |
| `hard_large` | 51,200 | 30.58 s | 1674.4 steps/s | 3.19 s | 179 s + 16 × 3.19 s ≈ 3.8 min |

Candidate budget projections printed by the benchmark (train + validation checks at the 20,000-step cadence):

| Preset | 100,000 steps | 200,000 steps | 300,000 steps | 400,000 steps |
|---|---:|---:|---:|---:|
| `default` | 1.5 min | 3.0 min | 4.4 min | 5.8 min |
| `hard_medium` | 1.2 min | 2.4 min | 3.5 min | 4.7 min |
| `hard_large` | 1.3 min | 2.6 min | 3.8 min | 5.1 min |

### 2.3 Step-budget rationale

The 300,000-step budget was chosen after measuring throughput: it projects to roughly 3.5–4.4 minutes per seed, comfortably within the expected minutes-to-about-an-hour-per-seed range, and gives three times the initial 100,000-step placeholder more experience. The budget remains configurable via YAML/`--total-environment-steps`. Actual recorded run wall-clock times were 213.8–258.0 s per run (about 35.4 minutes for all nine runs sequentially). Importantly, the budget was chosen for practical training time from measured throughput, **not** because validation curves had converged; several runs were still changing at the end of training.

## 3. Training runs and learning curves

All nine runs completed with exit code 0 from training code commit `2ac62f6408481c91c3f09dbfe17da2bb4ec30c83` (`2ac62f6`) on `cuda:0`, with 300,000 environment steps, 586 PPO updates, 16 validation checks, finite logs, and valid checkpoints. The summary is recorded in `results/training_runs_summary.json` and `docs/part-2-training-runs.md`.

### 3.1 Selected validation checkpoints

| Preset | Seed | Wall clock (s) | Selected step | Selected validation detection | Selected validation coverage | Selected validation mission efficiency |
|---|---:|---:|---:|---:|---:|---:|
| `default` | 0 | 258.02 | 220160 | 0.733 | 0.783 | 13.154 |
| `default` | 1 | 257.37 | 300000 | 0.822 | 0.799 | 16.941 |
| `default` | 2 | 257.13 | 300000 | 0.778 | 0.802 | 22.062 |
| `hard_medium` | 0 | 216.74 | 120320 | 0.427 | 0.550 | 40.000 |
| `hard_medium` | 1 | 213.82 | 300000 | 0.640 | 0.645 | 35.857 |
| `hard_medium` | 2 | 217.20 | 300000 | 0.593 | 0.622 | 26.667 |
| `hard_large` | 0 | 234.26 | 120320 | 0.317 | 0.405 | `n/a` (no validation episode completed) |
| `hard_large` | 1 | 232.22 | 260096 | 0.306 | 0.401 | `n/a` (no validation episode completed) |
| `hard_large` | 2 | 234.43 | 300000 | 0.400 | 0.452 | 55.000 |

Selected validation means ± population standard deviation across the three training seeds (mission efficiency over finite seeds only):

| Preset | Detection | Coverage | Mission efficiency |
|---|---:|---:|---:|
| `default` | 0.778 ± 0.036 | 0.795 ± 0.008 | 17.39 ± 3.65 |
| `hard_medium` | 0.553 ± 0.092 | 0.606 ± 0.041 | 34.17 ± 5.57 |
| `hard_large` | 0.341 ± 0.042 | 0.419 ± 0.023 | 55.00 (1 finite seed) |

### 3.2 Learning-curve evidence from logged updates

Each run writes `updates.csv`, `validation_metrics.csv`, `training_log.json`, and `learning_curves.png`. The learning-curve panels show: PPO actor/value/total losses, policy entropy, rollout mean return/step reward/value, validation detection, validation coverage, and validation mission efficiency over environment steps. Averaging the first 10 and last 10 updates across the three seeds per preset gives the following training-signal trends:

| Preset | Mean step reward (first 10 → last 10 updates) | Mean rollout return (first 10 → last 10) | Entropy bonus (first 10 → last 10) | Value loss (first 10 → last 10) |
|---|---:|---:|---:|---:|
| `default` | 0.019 → 0.616 | −1.00 → 9.63 | 1.59 → 0.93 | 21.23 → 8.21 |
| `hard_medium` | 0.209 → 0.608 | 2.94 → 12.38 | 1.59 → 0.82 | 28.99 → 12.04 |
| `hard_large` | 0.056 → 0.386 | 0.30 → 6.74 | 1.59 → 0.90 | 25.06 → 14.42 |

Interpretation: reward and return rise and entropy falls as the policy sharpens and discovers rewarding behaviour on the training split; value loss falls as the critic fits returns better. Mean reward/return are rollout aggregates on **training scenarios** under the stochastic policy, while the entropy bonus and value loss in the table are averages over PPO minibatch updates (entropy recomputed from the current policy for the stored actions); none of these is held-out greedy performance. Learning is weaker on `hard_large` (lower final reward/return, higher value loss) than on `default`.

Validation curves are much noisier because they evaluate the greedy policy on only 30 scenarios:

| Preset | Seed | Step 0 detection / coverage | Selected step detection / coverage | Final step detection / coverage |
|---|---:|---:|---:|---:|
| `default` | 0 | 0.289 / 0.527 | 0.733 / 0.783 (step 220160) | 0.522 / 0.702 |
| `default` | 1 | 0.222 / 0.536 | 0.822 / 0.799 (step 300000) | 0.822 / 0.799 |
| `default` | 2 | 0.000 / 0.381 | 0.778 / 0.802 (step 300000) | 0.778 / 0.802 |
| `hard_medium` | 0 | 0.173 / 0.368 | 0.427 / 0.550 (step 120320) | 0.327 / 0.519 |
| `hard_medium` | 1 | 0.200 / 0.365 | 0.640 / 0.645 (step 300000) | 0.640 / 0.645 |
| `hard_medium` | 2 | 0.000 / 0.218 | 0.593 / 0.622 (step 300000) | 0.593 / 0.622 |
| `hard_large` | 0 | 0.111 / 0.263 | 0.317 / 0.405 (step 120320) | 0.233 / 0.348 |
| `hard_large` | 1 | 0.144 / 0.248 | 0.306 / 0.401 (step 260096) | 0.289 / 0.398 |
| `hard_large` | 2 | 0.000 / 0.146 | 0.400 / 0.452 (step 300000) | 0.400 / 0.452 |

Notable observations from the actual logs:

- `default` seeds 1 and 2, `hard_medium` seeds 1 and 2, and `hard_large` seed 2 improve substantially from step-0 validation to their selected (final, step-300000) checks; `hard_large` seed 2 improves from 0.000 detection at step 0 to 0.400 at step 300000.
- Validation is non-monotonic. `default` seed 0 dropped from 0.733 at its selected check (step 220160) to 0.522 at the end; `hard_medium` seed 0 selected 0.427 at step 120320 and ended at 0.327; `hard_large` seed 0 selected 0.317 at step 120320 and ended at 0.233. The lexicographic rule picks the best validation check, not necessarily the last one.
- Early `hard_large` validation was weak across all seeds (initial detection 0.000–0.144), and selected checkpoints for seeds 0 and 1 never completed a mission on the 30 validation scenarios (`mission_efficiency = n/a`), with detection only 0.317 and 0.306.
- Several runs contain early validation checks with zero collisions and flat coverage/detection near a passive policy (for example `default` seed 1 checks at 20,480–60,416 steps: detection 0.000, collisions 0; `hard_medium` seed 1 checks at 20,480–40,448 steps: detection 0.000, collisions 0; `hard_large` seed 1/2 early checks). These logs are consistent with a low-collision/passive local phase before later learning resumed, though the logs alone do not establish the cause.

Figure files generated by the recorded runs (git-ignored, relative to repository root):

- Learning curves: `results/train_default_seed_{0,1,2}/learning_curves.png`, `results/train_hard_medium_seed_{0,1,2}/learning_curves.png`, `results/train_hard_large_seed_{0,1,2}/learning_curves.png`.
- Held-out comparison and seed-variability plots: `results/final_evaluation/plots/{default,hard_medium,hard_large}_comparison.png`, `results/final_evaluation/plots/{default,hard_medium,hard_large}_seed_variability.png`, and `results/final_evaluation/plots/overview_comparison.png`.

## 4. Held-out evaluation protocol

- **Methods:** the Part 1 baseline explorer and all nine validation-selected checkpoints (3 presets × training seeds 0, 1, 2).
- **Test scenarios:** untouched test seeds `10000–10099`, exactly 100 scenarios per preset per method; baseline and learned methods run on identical seeds. No retraining, tuning, or checkpoint selection uses test scenarios.
- **Learning actions:** greedy deterministic argmax. Part 1 metrics formulas and environment rules are unchanged.
- **Aggregation:** baseline and each per-training-seed row report mean ± **population standard deviation across that method's 100 test episodes**. The learned seed-aggregate row reports mean ± population standard deviation **across per-training-seed episode means** (training-seed variability); non-finite per-seed means are omitted from that aggregate. Mission efficiency averages only episodes that found all survivors; the excluded column counts episodes omitted; for the seed-aggregate row, excluded counts are totals over 300 episodes. The pooled over-300-episode learned summaries are in `comparison_table.csv`/`final_evaluation_summary.json`. Reproduction command:

```bash
uv run python scripts/run_final_evaluation.py \
  --results-dir results \
  --output-dir results/final_evaluation \
  --device cpu \
  --scenario-count 100
```

## 5. Held-out baseline-vs-learned comparison

The tables below reproduce the recorded `results/final_evaluation/comparison_table.md` numbers (also in [`docs/part-2-evaluation.md`](part-2-evaluation.md)). Test seeds are 10000–10099.

### 5.1 Preset `default` (16×16, wall density 0.15, 3 drones, 3 survivors, sensor radius 3, step limit 200)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Exploration coverage | Mission efficiency (steps) | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 32/100 | 0.797 ± 0.340 | 0.797 ± 0.151 | 24.26 ± 12.54 | 0.938 ± 0.057 | 195.46 ± 258.64 |
| Learned seed 0 | 100 | 49/100 | 0.743 ± 0.316 | 0.790 ± 0.119 | 20.45 ± 14.53 | 0.945 ± 0.060 | 55.66 ± 118.58 |
| Learned seed 1 | 100 | 57/100 | 0.747 ± 0.254 | 0.801 ± 0.119 | 21.37 ± 15.22 | 0.952 ± 0.059 | 33.05 ± 72.93 |
| Learned seed 2 | 100 | 29/100 | 0.863 ± 0.236 | 0.807 ± 0.120 | 20.83 ± 13.24 | 0.925 ± 0.065 | 45.45 ± 110.54 |
| Learned (mean ± std across training seeds) | 300 | 135/300 | 0.784 ± 0.056 | 0.799 ± 0.007 | 20.88 ± 0.38 | 0.941 ± 0.011 | 44.72 ± 9.24 |

### 5.2 Preset `hard_medium` (20×20, wall density 0.15, 4 drones, 5 survivors, sensor radius 2, step limit 100)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Exploration coverage | Mission efficiency (steps) | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 44/100 | 0.772 ± 0.305 | 0.755 ± 0.180 | 59.86 ± 24.90 | 0.949 ± 0.037 | 175.48 ± 132.91 |
| Learned seed 0 | 100 | 97/100 | 0.384 ± 0.269 | 0.524 ± 0.145 | 24.00 ± 7.26 | 0.976 ± 0.016 | 70.11 ± 88.18 |
| Learned seed 1 | 100 | 85/100 | 0.562 ± 0.287 | 0.621 ± 0.163 | 34.93 ± 18.18 | 0.962 ± 0.041 | 22.68 ± 47.39 |
| Learned seed 2 | 100 | 85/100 | 0.582 ± 0.286 | 0.628 ± 0.142 | 28.80 ± 19.57 | 0.959 ± 0.041 | 30.46 ± 46.93 |
| Learned (mean ± std across training seeds) | 300 | 267/300 | 0.509 ± 0.089 | 0.591 ± 0.048 | 29.24 ± 4.47 | 0.966 ± 0.008 | 41.08 ± 20.77 |

### 5.3 Preset `hard_large` (24×24, wall density 0.20, 4 drones, 6 survivors, sensor radius 2, step limit 150)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Exploration coverage | Mission efficiency (steps) | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 47/100 | 0.792 ± 0.275 | 0.773 ± 0.190 | 98.66 ± 32.78 | 0.956 ± 0.029 | 283.01 ± 188.69 |
| Learned seed 0 | 100 | 100/100 | 0.288 ± 0.218 | 0.385 ± 0.113 | `n/a` | 0.986 ± 0.004 | 82.34 ± 112.22 |
| Learned seed 1 | 100 | 99/100 | 0.318 ± 0.240 | 0.411 ± 0.129 | 10.00 ± 0.00 | 0.983 ± 0.019 | 27.66 ± 59.28 |
| Learned seed 2 | 100 | 98/100 | 0.435 ± 0.264 | 0.520 ± 0.138 | 67.50 ± 0.50 | 0.979 ± 0.008 | 93.39 ± 107.30 |
| Learned (mean ± std across training seeds) | 300 | 297/300 | 0.347 ± 0.063 | 0.439 ± 0.058 | 38.75 ± 28.75 | 0.982 ± 0.003 | 67.80 ± 28.74 |

For `hard_large` mission efficiency, seed 0 has no completed test episode (`100/100` excluded, per-seed mean `n/a`); seed 1 has one completed episode and seed 2 has two, so the seed aggregate uses only those two finite seed means (`finite_training_seed_count = 2` in `seed_variability.csv`). Treat 38.75 ± 28.75 and the low per-seed efficiencies as conditional on extremely rare completions, not directly comparable to baseline's 53 completions.

### 5.4 Training-seed variability summary

From `results/final_evaluation/seed_variability.csv` (per-seed means across 100 test episodes; aggregate over finite seeds):

| Preset | Metric | Baseline | Learned seed 0 | Learned seed 1 | Learned seed 2 | Seed aggregate (mean ± std) | Finite seeds |
|---|---|---:|---:|---:|---:|---:|---:|
| `default` | Detection | 0.797 | 0.743 | 0.747 | 0.863 | 0.784 ± 0.056 | 3 |
| `default` | Coverage | 0.797 | 0.790 | 0.801 | 0.807 | 0.799 ± 0.007 | 3 |
| `default` | Mission efficiency | 24.26 | 20.45 | 21.37 | 20.83 | 20.88 ± 0.38 | 3 |
| `default` | Redundant exploration | 0.938 | 0.945 | 0.952 | 0.925 | 0.941 ± 0.011 | 3 |
| `default` | Collision frequency | 195.46 | 55.66 | 33.05 | 45.45 | 44.72 ± 9.24 | 3 |
| `hard_medium` | Detection | 0.772 | 0.384 | 0.562 | 0.582 | 0.509 ± 0.089 | 3 |
| `hard_medium` | Coverage | 0.755 | 0.524 | 0.621 | 0.628 | 0.591 ± 0.048 | 3 |
| `hard_medium` | Mission efficiency | 59.86 | 24.00 | 34.93 | 28.80 | 29.24 ± 4.47 | 3 |
| `hard_medium` | Redundant exploration | 0.949 | 0.976 | 0.962 | 0.959 | 0.966 ± 0.008 | 3 |
| `hard_medium` | Collision frequency | 175.48 | 70.11 | 22.68 | 30.46 | 41.08 ± 20.77 | 3 |
| `hard_large` | Detection | 0.792 | 0.288 | 0.318 | 0.435 | 0.347 ± 0.063 | 3 |
| `hard_large` | Coverage | 0.773 | 0.385 | 0.411 | 0.520 | 0.439 ± 0.058 | 3 |
| `hard_large` | Mission efficiency | 98.66 | `n/a` | 10.00 | 67.50 | 38.75 ± 28.75 | 2 |
| `hard_large` | Redundant exploration | 0.956 | 0.986 | 0.983 | 0.979 | 0.982 ± 0.003 | 3 |
| `hard_large` | Collision frequency | 283.01 | 82.34 | 27.66 | 93.39 | 67.80 ± 28.74 | 3 |

Training-seed spread is large relative to some differences (for example `default` detection spans 0.743–0.863 across seeds, and `hard_medium` seed 0 is much weaker than seeds 1–2), showing that three seeds give only coarse variability estimates. The full per-episode records are in `results/final_evaluation/per_preset/<preset>_test_comparison_episodes.csv`; pooled learned summaries across all 300 training-seed episodes are in `final_evaluation_summary.json`.

## 6. Success and failure-case analysis

### 6.1 What the learned policies do well

- **Collision avoidance:** learned policies have much lower collision frequency than the baseline on every preset (for example `default` 44.7 vs 195.5; `hard_medium` 41.1 vs 175.5; `hard_large` 67.8 vs 283.0). The shared actor learns to avoid repeated wall/off-map and drone-to-drone collisions.
- **`default` competitiveness:** `default` seed 2 achieved 0.863 ± 0.236 detection and 0.807 coverage with only 29/100 excluded episodes, slightly above baseline detection (0.797) and with 71 completed missions vs baseline's 68. Aggregate `default` coverage matches baseline (0.799 vs 0.797), and mission efficiency on completed episodes is slightly lower/better (20.88 vs 24.26 steps), though on a different conditional subset (135 vs 32 excluded). Learned policies complete some `default` missions the baseline misses — for example test seed 10003: baseline finds 2/3, all three learned seeds find 3/3 in 19, 13, and 23 steps; seed 10037: baseline finds 0/3, all three learned seeds find 3/3 in 26, 43, and 13 steps.
- **Occasional hard-preset wins:** learned policies can complete difficult episodes. In `hard_medium`, test seed 10058 baseline finds 3/5 while learned seeds 1 and 2 find 5/5 in 13 steps; seed 10011 baseline finds 4/5 while seeds 0 and 2 find 5/5. In `hard_large`, seed 2 completes test seeds 10048 (68 steps, 3 collisions, coverage 0.703) and 10074 (67 steps, 33 collisions, coverage 0.742); seed 1 completes seed 10071 in 10 steps.

### 6.2 Where and how the learned policies fail

- **Baseline remains stronger on the task objective.** Baseline detection is slightly higher on `default` (0.797 vs learned aggregate 0.784), while `default` coverage is essentially at parity (baseline 0.797 vs learned aggregate 0.799, slightly higher for learned); on `hard_medium` and `hard_large`, baseline detection and coverage are much higher. Incomplete learned episodes run to the step limit with high redundant exploration (aggregate 0.941–0.982: most sensor looks repeat already-covered cells) and incomplete coverage (per-seed means span 0.385–0.807). For example, in hard presets complete-mission counts are baseline 56/100 vs learned 3, 15, 15 per seed on `hard_medium`, and baseline 53/100 vs learned 0, 1, 2 per seed on `hard_large`. There is no `hard_large` test seed where a learned policy completed a mission that the baseline missed. Conversely, many seeds where baseline completes all survivors and all learned seeds fail are easy to find (for example `default` seed 10030: baseline 3/3; learned seeds 2/3, 2/3, 1/3; `hard_medium` seed 10005: baseline 5/5; learned seeds 1/5, 1/5, 2/5; `hard_large` seed 10001: baseline 6/6; learned seeds 3/6, 0/6, 1/6).
- **Low collisions can reflect under-exploration, not good coordination.** For example `hard_large` learned seed 1 has only 27.66 ± 59.28 collisions, but also only 0.318 detection, 0.411 coverage, and one completed mission; `default` seed 1 collides only 33.05 times per episode vs 195.46 baseline but has lower detection (0.747 vs 0.797) and more excluded episodes (57/100 vs 32/100). The reward penalizes collisions and every step, so a policy that moves less aggressively can look "safe" while searching poorly. The metrics do not let us attribute collision reduction solely to coordination.
- **Severe weak seeds:** `hard_medium` seed 0 (97/100 excluded, detection 0.384, coverage 0.524) and `hard_large` seeds 0/1 (100/100 and 99/100 excluded, detection 0.288/0.318) failed to learn reliable search within 300,000 steps. `hard_medium` seed 0's selected checkpoint was an early validation spike at 120,320 steps; after that validation dropped to 0.327 at 300,000. `hard_large` seed 0 similarly selected step 120,320 and fell to 0.233 by 300,000. This is a combination of weak optimization/limited budget on harder maps and noisy validation selection; the held-out evaluation exposes that the selected spikes did not generalize.
- **Early validation collapse / passive phases:** logs show checks where detection is 0 and collisions are 0 with flat coverage (for example `default` seed 1 at 20,480–60,416 steps; `hard_medium` seed 1 at 20,480–40,448 steps; `hard_large` seed 1/2 early steps). This pattern is consistent with the policy temporarily preferring staying/very cautious movement to avoid the −0.5 collision penalty and −0.01 step cost rather than exploring for uncertain future +10 survivor rewards. Later training recovered in several of these runs, but not all runs fully escaped weak behaviour.

## 7. Limitations and threats to validity

1. **Learned policies trail the baseline on the main task metrics.** The comparison is honest and negative for the learned method on held-out detection on all presets and on coverage on `hard_medium`/`hard_large` (coverage on `default` is at approximate parity: learned aggregate 0.799 vs baseline 0.797). The hand-written frontier explorer has exact breadth-first path planning over its private memory, whereas the learned feedforward actor has no recurrence, communication, or explicit planning; no ablation isolates which limitation dominates.
2. **Only three training seeds.** Population std across three seeds is a coarse variability estimate, especially when one seed is an outlier (e.g., `hard_medium` seed 0, `default` seed 2). More seeds would be needed to estimate seed variability reliably.
3. **Validation selection noise.** Each validation check uses only 30 scenarios, and the reported checkpoint is the lexicographically best of 16 checks. Early spikes can be selected and fail to generalize (e.g., `hard_medium` seed 0 and `hard_large` seed 0); validation means likely overstate expected performance. Test scenarios were not used for selection, so held-out estimates remain valid for the selected checkpoints, but they evaluate a noisy selection procedure.
4. **Mission efficiency is conditional and can be misleading across methods.** It averages only episodes where all survivors were found, so methods with fewer completions have a different, highly selected subset. For `hard_medium` learned mission efficiency looks lower/better than baseline (29.24 vs 59.86) despite far fewer completions (learned 33/300 episodes, 11%, vs baseline 56/100 episodes, 56%); for `hard_large`, only 3 learned episodes completed across 300, seed 0 has `n/a`, and the seed aggregate uses only finite seeds 1 and 2. Excluded counts must be read with efficiency.
5. **Finite test sample and high episode variance.** 100 test scenarios per preset per method still show large per-episode standard deviations (e.g., `default` baseline detection std 0.340), and per-seed results vary substantially. No statistical significance tests were performed; these are descriptive summaries.
6. **No test-scenario tuning or selection.** This is a deliberate validity safeguard, but it means checkpoint hyperparameters/architecture were not tuned at all beyond the committed defaults and validation selection; no hyperparameter sweep, reward shaping, or architecture ablation was attempted (out of scope).
7. **Fixed 300,000-step budget is throughput-driven, not convergence-driven.** Validation curves were still fluctuating or improving at 300,000 for several runs, and harder presets remained weak. A longer budget, more environments, or different hyperparameters might improve results but were not tested; the budget is configurable.
8. **Design scope limits.** One policy per preset (no cross-preset generalist), no inter-drone communication or shared memory, no line-of-sight, no recurrent policy (private memory only encodes observed cells), no action masking in these recorded runs and by default (opt-in masked variant only, per [`docs/adr/0003-legal-move-masking.md`](adr/0003-legal-move-masking.md)), no IPPO/other algorithm comparison. Results apply only to this simulator and evaluation protocol.
9. **Hardware/device scope.** Full training measurements come from one RTX 4060 Ti 16 GB host (`torch 2.16.0+cu132`); timings would differ on other GPUs/CPU. Final evaluation was run deterministically on CPU; greedy argmax actions are documented device-agnostic but no cross-device numerical differences were measured in the recorded artifacts.
10. **Recorded artifact paths.** Recorded docs from earlier tickets contain absolute paths under the planning repository's `results/` directory; the README and report use relative `results/...` paths from the repository root. Generated result artifacts (checkpoints, logs, plots, GIFs) remain git-ignored under `results/`.

## 8. Reproducibility and deliverables map

- **Reproduction commands:** [`README.md`](../README.md) — setup, hardware, benchmark, all nine training runs, final evaluation, baseline/learned playback, tests.
- **Benchmark and actual training runs:** [`docs/part-2-training-runs.md`](part-2-training-runs.md), `results/training_benchmark.json`, `results/training_runs_summary.json`, `results/train_<preset>_seed_<seed>/`.
- **Evaluation protocol and generated tables:** [`docs/part-2-evaluation.md`](part-2-evaluation.md), `results/final_evaluation/comparison_table.md`, `comparison_table.csv`, `seed_variability.csv`, `per_training_seed_summary.csv`, `per_preset/`, `plots/`.
- **RL primer:** [`docs/rl-primer.md`](rl-primer.md).
- **Slides:** [`docs/part-2-slides.md`](part-2-slides.md).
- **ADRs:** [`docs/adr/0001-custom-simulator-and-uv.md`](adr/0001-custom-simulator-and-uv.md), [`docs/adr/0002-mappo-pytorch.md`](adr/0002-mappo-pytorch.md) (superseded in part by ADR-0003), [`docs/adr/0003-legal-move-masking.md`](adr/0003-legal-move-masking.md).
- **Verification:** `uv run pytest` passes the Part 1 and Part 2 test suites without requiring a GPU.
