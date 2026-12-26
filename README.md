# AeroMARL

Cooperative drone swarm search and rescue simulation: a configurable, seeded 2D grid world where simulated drones search for hidden survivors, a hand-written baseline explorer, a learned cooperative policy trained with MAPPO-style parameter-sharing PPO and a centralized critic, proposal metrics, headless GIF playback, and a held-out baseline-vs-learned evaluation protocol.

## What is implemented

### Part 1 deliverables

- **Seeded world and episode rules** (`src/aeromarl/env.py`, `src/aeromarl/config.py`): square maps with walls and open cells, connected-map generation from a seed, drones and survivors placed on distinct open cells, 7×7 sensor windows, private per-drone memory, simultaneous movement and collisions, covered-cell tracking, team reward, and early episode end when all survivors are found.
- **Baseline explorer** (`src/aeromarl/baseline.py`): a non-learning frontier explorer where each drone independently walks the shortest path to its nearest frontier using only its own private memory and sensor window.
- **Episode runner** (`src/aeromarl/runner.py`): records transitions, per-drone team rewards, and a final summary for an episode.
- **Proposal metrics** (`src/aeromarl/metrics.py`): survivor detection rate, exploration coverage, mission efficiency, redundant exploration, and collision frequency per episode, summarised as mean ± standard deviation over multiple episodes. Mission efficiency is averaged over episodes in which every survivor was found, including episodes that found the last survivor on their final allowed step; episodes ending with survivors undiscovered are excluded and counted separately.
- **Headless GIF playback** (`src/aeromarl/render.py`): renders a recorded episode without an interactive window, showing walls, open cells, covered-cell highlights, distinct drone colours with optional trails, each drone's recalculated planned path to its nearest frontier on every frame (dashed in the drone's colour with a target frontier marker, toggleable), faint unfound survivors, clearly marked found survivors, a legend, and a step counter.
- **One-command baseline demo** (`scripts/run_demo.py`): runs a seeded baseline episode with the YAML defaults and optional CLI overrides, prints the five metrics, and writes a playback GIF plus a metrics JSON file under `results/`.

### Part 2 deliverables

- **Local observation encoding and batched adapter** (`src/aeromarl/encoding.py`, `src/aeromarl/adapter.py`): deterministic fixed-shape actor inputs (padded private memory, padded sensor window, normalized position, step progress) and a centralized critic input (true map, team coverage, all drone and survivor state during training only), plus multiple seeded in-process environment instances for rollouts.
- **Parameter-sharing actor and centralized critic** (`src/aeromarl/networks.py`, `src/aeromarl/policy.py`): a small feedforward CNN actor shared by every drone, a separate centralized CNN/MLP scalar value head, stochastic action sampling with per-drone log-probabilities/entropies for training, and greedy deterministic argmax actions for validation, evaluation, and playback.
- **PPO + GAE training core** (`src/aeromarl/ppo.py`, `src/aeromarl/training.py`, `src/aeromarl/training_config.py`): clipped PPO surrogate loss, value loss, entropy bonus, gradient clipping, GAE with time-limit truncation bootstrapping, validation-based lexicographic checkpoint selection, and reproducible config-driven training.
- **Checkpoints and metadata** (`src/aeromarl/checkpoint.py`): weights, architecture, environment/training configuration, preset, training seed, code commit, device, environment steps, and wall-clock time, with compatibility validation on load and device transfer.
- **Evaluation presets and comparison harness** (`src/aeromarl/presets.py`, `src/aeromarl/evaluation.py`, `src/aeromarl/final_evaluation.py`): three fixed presets, disjoint train/validation/test seed ranges, three training seeds per preset, 100 test scenarios per preset per method (never used for training, tuning, or checkpoint selection; previously evaluated historically for earlier policies, so not pristine/never-seen), all five metrics as mean ± standard deviation, excluded episode counts, and training-seed variability plots.
- **Learned-policy playback** (`src/aeromarl/playback.py`, `scripts/run_learned_playback.py`): loads a checkpoint, runs its greedy policy for a preset/seed, writes a GIF without the baseline-only frontier-path overlay, and writes a metrics JSON file.
- **Documentation deliverables**: this README, [`docs/rl-primer.md`](docs/rl-primer.md), [`docs/semester-project-report.md`](docs/semester-project-report.md), [`docs/viva-presentation-slides.md`](docs/viva-presentation-slides.md), [`docs/part-2-training-runs.md`](docs/part-2-training-runs.md), [`docs/part-2-evaluation.md`](docs/part-2-evaluation.md), [`docs/adr/0002-mappo-pytorch.md`](docs/adr/0002-mappo-pytorch.md), and [`docs/adr/0003-legal-move-masking.md`](docs/adr/0003-legal-move-masking.md).

## Setup with uv

The project uses [uv](https://docs.astral.sh/uv/) with dependencies locked in `uv.lock`; Python 3.11+ is required and uv can manage the interpreter. From the repository root:

```bash
uv sync
```

This creates the local `.venv` and installs the locked dependencies: `numpy`, `matplotlib`, `pyyaml`, `pytest`, and `torch>=2.16.0`. `uv run ...` commands will also sync automatically if needed.

## Hardware requirements

| Workload | Requirement |
|---|---|
| Full multi-seed training (`scripts/train.py`, 300,000 steps per run) | **CUDA GPU with at least 16 GB nominal VRAM** (for example an NVIDIA GeForce RTX 4060 Ti 16 GB), enforced by `scripts/train.py`: `--device` defaults to `cuda`, CUDA devices below 16 GB nominal VRAM are rejected, and full-budget CPU/MPS runs are rejected (CPU/MPS only for tiny smoke budgets). |
| Throughput benchmark (`scripts/benchmark_training.py`) | CUDA GPU; the script errors out on CPU/MPS. |
| Final held-out evaluation (`scripts/run_final_evaluation.py`) | Defaults to CPU and is fast enough for 3 presets × 4 methods × 100 scenarios; `--device cuda` or `--device mps` is also accepted. |
| Learned-policy playback (`scripts/run_learned_playback.py`) | Defaults to CPU; checkpoints can be loaded onto CPU, MPS, or CUDA at inference time. |
| Demo, tests, CI, smoke training | CPU or MPS; no CUDA required. |

CLI device selection fails fast when a requested accelerator is unavailable; `--device cuda` cannot silently fall back to CPU. `scripts/train.py` defaults `--device` to `cuda` and rejects CUDA devices with less than 16 GB nominal VRAM as well as full-budget CPU/MPS runs; CPU/MPS training is accepted only for tiny smoke budgets. For full training, do not use CPU/MPS: recorded CUDA runs take roughly 3.5–4.4 minutes per 300,000-step seed on an RTX 4060 Ti 16 GB (about 35 minutes for all nine runs sequentially). The recorded host reported `torch 2.16.0+cu132`, CUDA 13.2, and 15.6 GiB VRAM for its nominal-16-GB card. Smoke tests and the pytest suite run without a GPU.

## Quick checks

```bash
uv run pytest
uv run python scripts/run_demo.py
```

## Part 1: baseline demo

```bash
uv run python scripts/run_demo.py
```

The demo runs a seeded baseline episode with the defaults from `configs/default.yaml` (seed `0` when no seed is configured), prints the five metrics, and writes `results/playback_seed_<seed>.gif` and a matching `results/playback_seed_<seed>.json` (containing the settings, seed, episode outcome, and five metrics):

```
AeroMARL baseline demo: seed 0, 16x16 map, 3 drones, 3 survivors, sensor radius 3, step limit 200
Episode ended after ... step(s) with .../... survivors found; team reward ...
Metrics:
Survivor detection rate: ...
Exploration coverage: ...
Mission efficiency: ...
Redundant exploration: ...
Collision frequency: ...
Playback GIF: .../results/playback_seed_0.gif
Metrics JSON: .../results/playback_seed_0.json
```

Any setting can be overridden on the command line, for example:

```bash
uv run python scripts/run_demo.py --seed 7 --size 20 --steps 150
uv run python scripts/run_demo.py --drones 4 --survivors 5 --output results/custom.gif
uv run python scripts/run_demo.py --config path/to/custom.yaml --seed 3 --fps 2
```

`--output` (or `--out`) chooses the GIF path; by default it is `results/playback_seed_<seed>.gif`. The metrics JSON is written alongside it with the same stem and a `.json` suffix. Generated files under `results/` are git-ignored.

### Part 1 configuration options

Defaults live in `configs/default.yaml` and are human-editable. `--config FILE` loads another YAML file, and any explicit CLI flag overrides the YAML value for that run.

| Setting | YAML key | Default | CLI flag |
|---|---|---|---|
| Map size (square side length) | `size` | `16` | `--size` |
| Wall density (fraction of cells) | `wall_density` | `0.15` | `--wall-density` |
| Drones | `drones` | `3` | `--drones` |
| Survivors | `survivors` | `3` | `--survivors` |
| Sensor radius (3 gives a 7×7 window) | `sensor_radius` | `3` | `--sensor-radius` |
| Step limit | `step_limit` | `200` | `--steps` / `--step-limit` |
| Seed | `seed` | `null` | `--seed` |
| Survivor reward | `rewards.survivor` | `10.0` | `--survivor-reward` |
| New-coverage reward | `rewards.new_coverage` | `0.1` | `--coverage-reward` |
| Step cost | `rewards.step` | `-0.01` | `--step-cost` |
| Collision penalty | `rewards.collision` | `-0.5` | `--collision-penalty` |

Playback options for the baseline demo: `--output` / `--out` (GIF path), `--fps` (frames per second, default `4.0`), and `--frontier-paths` / `--no-frontier-paths` (frontier-path overlay, enabled by default). The overlay uses the same known-open-cell breadth-first search and row-major nearest-frontier tie-breaking as the baseline explorer, recalculated from each frame's recorded observations.

## Part 2 evaluation presets and seed splits

Presets are defined once in `src/aeromarl/presets.py` and shared by training, final evaluation, and learned playback. All presets use the Part 1 reward weights unchanged.

| Preset | Map | Wall density | Drones | Survivors | Sensor radius | Step limit |
|---|---|---:|---:|---:|---:|---:|
| `default` | 16×16 | 0.15 | 3 | 3 | 3 (7×7) | 200 |
| `hard_medium` | 20×20 | 0.15 | 4 | 5 | 2 (5×5) | 100 |
| `hard_large` | 24×24 | 0.20 | 4 | 6 | 2 (5×5) | 150 |

Scenario seeds are disjoint fixed ranges: **training** `0–999`, **validation** `5000–5029` (30 scenarios), and **test** `10000–10099` (100 scenarios). Training and checkpoint selection never touch the test split.

## Part 2 training

Full multi-seed training requires the CUDA GPU described under [Hardware requirements](#hardware-requirements) (`scripts/train.py` defaults `--device` to `cuda`, rejects CUDA devices below 16 GB nominal VRAM, and rejects full-budget CPU/MPS runs); CPU/MPS is only for tiny smoke budgets and CI.

### Training configuration

Defaults are committed in `configs/training_default.yaml` and match `TrainingConfig` in `src/aeromarl/training_config.py`. CLI flags override YAML values for that run.

| Setting | YAML key | Default | CLI flag |
|---|---|---:|---|
| Evaluation preset | `preset` | `default` | `--preset` |
| Training seed | `seed` | `0` | `--seed` |
| Total environment steps | `total_environment_steps` | `300000` | `--total-environment-steps` / `--env-steps` |
| Parallel in-process environments | `num_envs` | `8` | `--num-envs` |
| Rollout steps per environment | `rollout_steps` | `64` | `--rollout-steps` |
| PPO learning rate | `learning_rate` | `0.0003` | `--learning-rate` |
| Discount | `discount` | `0.99` | `--discount` |
| GAE lambda | `gae_lambda` | `0.95` | `--gae-lambda` |
| PPO clip range | `clip_range` | `0.2` | `--clip-range` |
| PPO epochs per rollout | `epochs` | `4` | `--epochs` |
| PPO minibatches per epoch | `minibatches` | `4` | `--minibatches` |
| Entropy coefficient | `entropy_coef` | `0.01` | `--entropy-coef` |
| Value-loss coefficient | `value_coef` | `0.5` | `--value-coef` |
| Gradient clipping norm | `max_grad_norm` | `0.5` | `--max-grad-norm` |
| Greedy validation cadence (steps) | `validation_interval_steps` | `20000` | `--validation-interval-steps` / `--validation-interval` |
| Validation scenarios per check | `validation_scenario_count` | `30` | `--validation-scenarios` |
| Validate before first update | `validate_at_start` | `true` | `--validate-at-start` / `--no-validate-at-start` |
| Actor architecture | `actor_architecture` | `legacy` (also `ego`, `ego_directional`) | `--actor-architecture` |
| Critic architecture | `critic_architecture` | `legacy` (also `summary`) | `--critic-architecture` |
| Normalize advantages | `normalize_advantages` | `false` | `--normalize-advantages` / `--no-normalize-advantages` |
| Separate gradient clipping | `separate_grad_clipping` | `false` | `--separate-grad-clipping` / `--no-separate-grad-clipping` |
| Legal-move masking (opt-in masked variant) | `legal_move_masking` | `false` | `--legal-move-masking` / `--no-legal-move-masking` |

`configs/training_default.yaml` omits the last five settings (`actor_architecture`, `critic_architecture`, `normalize_advantages`, `separate_grad_clipping`, `legal_move_masking`); the `TrainingConfig` dataclass defaults shown above apply when they are absent, so no YAML change is needed to keep the committed defaults.

`scripts/train.py` also takes `--config FILE`, `--device` (default `cuda`, required at ≥16 GB nominal VRAM for full runs; pass `--device cpu` or `--device mps` only with a tiny smoke-test step budget — full-budget CPU/MPS runs are rejected), and `--results-dir` / `--output-dir` (default `results/train_<preset>_seed_<seed>` when omitted).

Each training rollout collects `num_envs × rollout_steps = 8 × 64 = 512` environment transitions; a 300,000-step run performs 586 PPO updates and 16 greedy validation checks. The reported checkpoint is selected **lexicographically by validation survivor detection rate (higher), then exploration coverage (higher), then lower mission efficiency, then earlier environment steps**. Selection uses only the 30 validation scenarios. Rewards are the raw Part 1 team reward credited identically to every drone, with no shaping. See [`docs/rl-primer.md`](docs/rl-primer.md) for the learning-method explanation and [`docs/part-2-training-runs.md`](docs/part-2-training-runs.md) for recorded benchmark details.

**Opt-in masked variant (spec #25, [ADR-0003](docs/adr/0003-legal-move-masking.md)):** legal-move masking is available only as an opt-in variant, `legal_move_masking: true` (`--legal-move-masking`), as in `configs/experiments/p1_masked.yaml`; it is **default off** and the committed defaults use the unmasked policy. When enabled, moves that are illegal in the drone's current sensor window (visible wall, visible occupied cell, or outside the map) are excluded consistently in rollout sampling, PPO updates, and greedy selection; stay is always legal and the environment's collision semantics are unchanged. Masked checkpoints are variant-tagged and mismatched loads fail. The masked campaign was accepted against the unmasked P1 incumbent on validation (claimed `hard_large` detection gain +0.275926 vs the predeclared 0.06); see the numbers package, [`docs/issue25-masked-campaign-results.md`](docs/issue25-masked-campaign-results.md), for the per-preset results and the caveat that collision reduction is partly by construction. The headline unmasked results and all prior Part 2 results are unchanged.

### Optional throughput benchmark (CUDA only)

```bash
uv run python scripts/benchmark_training.py \
  --device cuda \
  --results-dir results
```

The benchmark requires CUDA, runs 51,200 training steps per preset plus one 30-scenario greedy validation check, projects candidate step budgets (`100000 200000 300000 400000` by default), and writes `results/training_benchmark.json` plus temporary run artifacts under `results/benchmark_training_runs/`. Recorded RTX 4060 Ti numbers: 1541.1 / 1666.2 / 1674.4 steps/s for `default` / `hard_medium` / `hard_large`; projected 300,000-step runs ≈ 4.4 / 3.5 / 3.8 minutes including validation checks. The full benchmark options are `--config`, `--device` (default `cuda`), `--benchmark-steps` (default `51200`), `--step-budgets`, `--validation-interval`, `--validation-scenarios`, and `--results-dir`.

### Train one policy or all nine reported runs

Single run (full CUDA):

```bash
uv run python scripts/train.py \
  --config configs/training_default.yaml \
  --preset default \
  --seed 0 \
  --device cuda \
  --results-dir results/train_default_seed_0
```

All nine reported runs (3 presets × training seeds 0, 1, 2), from the repository root. Each run's stdout/stderr is captured to `results/console_logs/train_<preset>_seed_<seed>.log`, and the summarizer afterwards writes `results/training_runs_summary.json`:

```bash
mkdir -p results/console_logs
for preset in default hard_medium hard_large; do
  for seed in 0 1 2; do
    uv run python scripts/train.py \
      --config configs/training_default.yaml \
      --preset "$preset" \
      --seed "$seed" \
      --device cuda \
      --results-dir "results/train_${preset}_seed_${seed}" \
      > "results/console_logs/train_${preset}_seed_${seed}.log" 2>&1
  done
done
uv run python scripts/summarize_training_runs.py --results-dir results
```

For a single run, add the same redirection, e.g. `> results/console_logs/train_default_seed_0.log 2>&1` (creating `results/console_logs/` first). After any training run(s), `uv run python scripts/summarize_training_runs.py --results-dir results` (re)generates `results/training_runs_summary.json` from the run directories under `results/`.

CPU/MPS smoke example (tiny budget only — full-budget CPU/MPS runs are rejected; not a reported result):

```bash
uv run python scripts/train.py \
  --config configs/training_default.yaml \
  --preset default --seed 0 --device cpu \
  --total-environment-steps 4096 \
  --validation-interval-steps 2048 \
  --validation-scenarios 2 \
  --results-dir results/smoke_train
```

Each run directory contains:

```text
results/train_<preset>_seed_<seed>/
├── checkpoint.pt          # lexicographically selected validation-best policy weights + metadata
├── training_log.json      # full config, commit, device, steps, wall clock, updates, validations, best check
├── updates.csv            # per-update PPO losses, entropy, returns, values, gradient norms, timing
├── validation_metrics.csv # greedy validation metrics at every check
└── learning_curves.png    # PPO losses, entropy, returns/values, validation detection/coverage/efficiency
```

Checkpoints store the model weights, network architecture, environment/training config, preset, training seed, code commit, device, selected environment steps, and wall-clock time. Loading validates compatibility and fails clearly on mismatch.

## Part 2 held-out final evaluation

The final comparison evaluates the Part 1 baseline explorer and all nine selected checkpoints on the **same test scenarios** (seeds `10000–10099`, 100 scenarios per preset per method) with greedy deterministic learned actions. Those test scenarios were never used for training, tuning, or checkpoint selection, but they were previously evaluated historically for earlier policies, so they are not pristine or never-seen. All five Part 1 metrics keep their unchanged formulas and are reported as mean ± standard deviation, with excluded episode counts for mission efficiency and variability across the three training seeds.

Run from the repository root (defaults to CPU; checkpoints must exist under `results/train_<preset>_seed_<seed>/checkpoint.pt`):

```bash
uv run python scripts/run_final_evaluation.py \
  --results-dir results \
  --output-dir results/final_evaluation \
  --device cpu \
  --scenario-count 100
```

CLI options:

| Option | Default | Meaning |
|---|---|---|
| `--results-dir` | `<repo>/results` | Base directory containing `train_<preset>_seed_<seed>/checkpoint.pt` for each selected run |
| `--output-dir` | `<results-dir>/final_evaluation` | Artifact output directory |
| `--device` | `cpu` | Explicit evaluation device (`cpu`, `mps`, `cuda`) |
| `--scenario-count` | `100` | Test scenarios per preset per method (`1–100`; reported comparison uses 100) |
| `--presets` | all three | Subset of `default`, `hard_medium`, `hard_large` |
| `--training-seeds` | `0 1 2` | Training seeds whose checkpoints are compared |

The driver fails clearly if a checkpoint is missing or incompatible. Given identical checkpoints and test seeds, all JSON/CSV/Markdown/PNG outputs are deterministic and reproducible (regeneration from the same checkpoints produces the same artifacts); the driver itself adds no new timestamps or absolute output paths, but generated JSON preserves embedded checkpoint metadata timestamps copied from the checkpoints loaded.

Artifact layout under the git-ignored `results/final_evaluation/`:

```text
results/final_evaluation/
├── final_evaluation_summary.json           # aggregate machine-readable summary
├── comparison_table.csv                    # wide per-preset comparison rows
├── comparison_table.md                     # report-ready Markdown tables
├── per_training_seed_summary.csv           # baseline + each training seed per preset
├── seed_variability.csv                    # per-seed means, aggregate across seeds, excluded counts
├── per_preset/
│   ├── <preset>_test_comparison.json       # full payload + all episodes
│   ├── <preset>_test_comparison_episodes.csv
│   └── <preset>_test_comparison_summary.csv
└── plots/
    ├── <preset>_comparison.png             # all five metrics + mission-efficiency exclusions
    ├── <preset>_seed_variability.png       # per-seed points ± episode std vs baseline and seed mean ± seed std
    └── overview_comparison.png             # all presets: baseline vs learned seed mean
```

Recorded results are summarised in [`docs/part-2-evaluation.md`](docs/part-2-evaluation.md) and analysed in [`docs/semester-project-report.md`](docs/semester-project-report.md). Headline finding: learned policies use far fewer collisions and trail the baseline explorer on held-out survivor detection on all presets; on coverage they trail on `hard_medium` and `hard_large` but are at approximate parity on `default` (learned 0.799 vs baseline 0.797). In `hard_large`, training seed 0 completed zero held-out test missions (mission efficiency `n/a`) and seed 1 completed exactly one test mission (scenario 10071, in 10 steps), so the training-seed aggregate for mission efficiency uses the finite seeds (1 and 2) only; separately, seeds 0 and 1 each completed zero *validation* missions during training-time checkpoint selection.

## Part 2 learned-policy playback

```bash
uv run python scripts/run_learned_playback.py \
  --checkpoint results/train_default_seed_0/checkpoint.pt \
  --preset default \
  --seed 10000 \
  --device cpu \
  --output results/learned_playback_default_seed_10000.gif
```

The command loads and compatibility-checks the checkpoint, runs the greedy deterministic policy through the existing Part 1 runner, prints the five metrics, and writes the GIF plus a metrics JSON with the same stem. Learned playback never draws the baseline-only frontier-path overlay. If `--output` is omitted, the default GIF path is `results/learned_playback_<preset>_seed_<seed>.gif`.

| Option | Default | Meaning |
|---|---|---|
| `--checkpoint` | required | Learned-policy checkpoint file produced by `scripts/train.py` |
| `--preset` | `default` | Preset whose settings and checkpoint compatibility are used (`default`, `hard_medium`, `hard_large`) |
| `--seed` | `0` | Scenario seed for the playback episode |
| `--device` | `cpu` | Explicit inference device (`cpu`, `mps`, `cuda`) |
| `--output` / `--out` | `results/learned_playback_<preset>_seed_<seed>.gif` | GIF output path; metrics JSON is written alongside with `.json` |
| `--fps` | `4.0` | GIF frames per second |

## Reproduce everything from scratch

Run these from the repository root on the target CUDA machine for full training (a CUDA GPU with at least 16 GB nominal VRAM; `scripts/train.py` defaults `--device` to `cuda` and rejects smaller CUDA devices and full-budget CPU/MPS runs — CPU/MPS only for tiny smoke budgets; all generated outputs stay in the git-ignored `results/` area):

```bash
# 1. Environment and sanity checks
uv sync
uv run pytest
uv run python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"

# 2. Optional throughput benchmark (CUDA)
uv run python scripts/benchmark_training.py --device cuda --results-dir results

# 3. Nine full training runs (3 presets x training seeds 0, 1, 2; CUDA),
#    capturing each run's stdout/stderr to results/console_logs/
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

# 4. Machine-readable summary of the training runs
#    (writes results/training_runs_summary.json)
uv run python scripts/summarize_training_runs.py --results-dir results

# 5. Held-out baseline-vs-learned comparison (CPU is sufficient)
uv run python scripts/run_final_evaluation.py \
  --results-dir results --output-dir results/final_evaluation \
  --device cpu --scenario-count 100

# 6. Baseline and learned playback examples
uv run python scripts/run_demo.py
uv run python scripts/run_learned_playback.py \
  --checkpoint results/train_default_seed_0/checkpoint.pt \
  --preset default --seed 10000 --device cpu
```

The recorded runs were produced from training code commit `2ac62f6` with absolute result paths under the planning repository's `results/` directory; using the relative paths above reproduces the same directory layout. Step 2 regenerates `results/training_benchmark.json`, step 3 regenerates each run directory plus its `results/console_logs/train_<preset>_seed_<seed>.log`, and step 4 regenerates `results/training_runs_summary.json`.

For the later contract-clean campaign's accepted candidate (P1 ego, issues #22/#23 — a candidate, not the documented default above), see [P1 campaign reproduction commands](docs/part-2-training-runs.md#p1-campaign-reproduction-commands) in `docs/part-2-training-runs.md`; its recorded percentages live in issues #22/#23, and rerunning those commands regenerates the aggregates.

## Project layout

```text
configs/default.yaml             Part 1 default episode settings
configs/training_default.yaml    Part 2 default MAPPO training settings
scripts/run_demo.py              Seeded baseline demo (metrics + GIF + JSON)
scripts/train.py                 Config-driven MAPPO training CLI
scripts/summarize_training_runs.py  Training-run summary JSON generator
scripts/benchmark_training.py    CUDA throughput benchmark and budget projection
scripts/run_final_evaluation.py  Held-out baseline-vs-learned comparison CLI
scripts/run_learned_playback.py  Learned-policy playback CLI
src/aeromarl/config.py           Episode settings, YAML loading, CLI overrides
src/aeromarl/env.py              World generation, rules, sensing, observations
src/aeromarl/baseline.py         Non-learning frontier explorer
src/aeromarl/runner.py           Episode runner and recorded results
src/aeromarl/metrics.py          Proposal metrics and multi-episode summaries
src/aeromarl/render.py           Headless animated GIF playback
src/aeromarl/encoding.py         Fixed-shape actor/critic observation encoding
src/aeromarl/adapter.py          Batched multi-environment training adapter
src/aeromarl/networks.py         CNN actor and centralized critic networks
src/aeromarl/policy.py           Action APIs, device selection, runner-compatible policy
src/aeromarl/ppo.py              GAE and PPO losses/update math
src/aeromarl/checkpoint.py       Checkpoint save/load and metadata validation
src/aeromarl/presets.py          Evaluation presets and disjoint seed splits
src/aeromarl/training_config.py  Training configuration and CLI flags
src/aeromarl/training_artifacts.py Training logs, CSVs, and learning-curve plots
src/aeromarl/training.py         Training loop, validation checks, checkpoint selection
src/aeromarl/evaluation.py       Evaluation harness on Part 1 seams
src/aeromarl/final_evaluation.py Final held-out comparison tables and plots
src/aeromarl/playback.py         Learned-policy playback
tests/                           Pytest suite (Part 1 + Part 2)
results/                         Generated outputs (git-ignored)
docs/                            Specs, ADRs, RL primer, report, slides, analysis notes
```

## Documentation map

- [`GLOSSARY.md`](GLOSSARY.md) — canonical domain vocabulary
- [`docs/specs/part-1-world-and-baseline.md`](docs/specs/part-1-world-and-baseline.md) — Part 1 spec
- [`docs/rl-primer.md`](docs/rl-primer.md) — accessible RL primer for the learning method
- [`docs/part-2-training-runs.md`](docs/part-2-training-runs.md) — benchmark, budget rationale, recorded training runs
- [`docs/part-2-evaluation.md`](docs/part-2-evaluation.md) — held-out evaluation protocol and recorded tables
- [`docs/semester-project-report.md`](docs/semester-project-report.md) — report-ready analysis
- [`docs/viva-presentation-slides.md`](docs/viva-presentation-slides.md) — slide-by-slide presentation material
- [`docs/adr/0001-custom-simulator-and-uv.md`](docs/adr/0001-custom-simulator-and-uv.md) — custom simulator and uv
- [`docs/adr/0002-mappo-pytorch.md`](docs/adr/0002-mappo-pytorch.md) — MAPPO-style PPO in PyTorch (no-action-masking clause superseded in part by ADR-0003)
- [`docs/adr/0003-legal-move-masking.md`](docs/adr/0003-legal-move-masking.md) — legal-move masking as an opt-in, default-off variant (spec #25)
- [`docs/issue25-masked-campaign-results.md`](docs/issue25-masked-campaign-results.md) — masked campaign vs P1 numbers package (spec #25)

## Run the tests

```bash
uv run pytest
```

---

## Authors

- **Abdullah Faisal (Fe4rlessCloak)** – [GitHub](https://github.com/Fe4rlessCloak)
- **Hashaam Sargaana (hash-shaam)** – [GitHub](https://github.com/hash-shaam)

---
