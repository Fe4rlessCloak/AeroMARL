# AeroMARL Part 2 — slide deck material

Slide-by-slide presentation content with bullets and speaker notes, based on the actual recorded results in `results/final_evaluation/` and `results/training_runs_summary.json`. Figures are generated under the git-ignored `results/` area by the commands in `README.md`.

---

## Slide 1 — Title

**AeroMARL Part 2: Learning Cooperative Drone Search**

- Cooperative drone swarm search-and-rescue on a seeded 2D grid
- MAPPO-style parameter-sharing PPO with a centralized critic (PyTorch)
- Held-out comparison against the Part 1 frontier-explorer baseline
- 3 presets × 3 training seeds × 100 untouched test scenarios

**Speaker notes:** This part of the project adds a learned cooperative policy to the AeroMARL simulator from Part 1. The world rules, metrics, and baseline explorer are unchanged. We trained nine policies on a CUDA GPU, selected checkpoints on validation scenarios only, and evaluated them on untouched test scenarios alongside the baseline.

---

## Slide 2 — Problem and Part 1 baseline

**Task: find hidden survivors under local sensing and a finite step budget**

- Seeded square grid: walls, open cells, 3–4 drones, 3–6 survivors
- Each drone sees only its local sensor window and keeps private memory
- Five actions: up, down, left, right, stay; simultaneous moves and collisions
- Team reward: `+10` survivor, `+0.1` new coverage, `−0.01` step, `−0.5` collision
- Five metrics: survivor detection rate, exploration coverage, mission efficiency, redundant exploration, collision frequency

**Part 1 baseline:** hand-written frontier explorer — each drone runs BFS to its nearest frontier using only its own memory and sensor window.

**Speaker notes:** The baseline is strong because it has exact shortest-path planning within each drone's known map and deterministic frontier tie-breaking. Part 2 asks whether a learned local policy can coordinate without any hand-written frontier planner and without sharing memory or global information.

---

## Slide 3 — Part 2 approach: parameter-sharing PPO + centralized critic

**MAPPO-style actor–critic on the existing simulator**

- One shared feedforward CNN **actor** applied to every drone's local observation
- Separate **centralized critic** estimates one scalar `V(global state)` during training only
- **CTDE:** centralized training with global critic; decentralized execution with local actor only
- Raw Part 1 team reward, no reward shaping, no action masking in these recorded runs / by default (opt-in masked variant only, per `docs/adr/0003-legal-move-masking.md`)
- PPO: clipped surrogate loss (`eps = 0.2`), value loss, entropy bonus (`0.01`), gradient clipping (`0.5`)
- GAE: discount `0.99`, lambda `0.95`; truncation bootstraps from critic value
- 300,000 environment steps per seed, 8 parallel envs × 64 rollout steps = 512 transitions per update

**Speaker notes:** This is a MAPPO-style implementation written directly in PyTorch rather than a framework. Every drone uses the same actor weights, which shares experience across the team. The critic is centralized only during training; validation, test evaluation, and playback run purely local actors greedily.

---

## Slide 4 — What the actor can and cannot see

**Local actor observables only**

- Private memory: `known_open`, `known_wall`, `valid_cell_mask`, padded to 32×32
- Current sensor window: `wall`, `survivor`, `other_drone`, `valid_window_mask`, padded to 7×7
- Normalized own row/column position
- Normalized step progress `steps / step_limit`

**Deliberately excluded from actor**

- No true map, team coverage, global survivor state
- No frontier mask, distance-to-frontier map, or baseline path
- No shared team memory or inter-drone communication

**Centralized critic (training only):** true wall/open map, coverage, all drone positions, all survivor locations/found status, step progress.

**Speaker notes:** The padding to fixed 32×32 and 7×7 shapes lets one architecture handle maps from 16×16 to 24×24 and sensor radii 2–3, with valid-cell and valid-window masks distinguishing padding. The actor has exactly the local information limits promised by the simulator; the global information is only used to train the value function.

---

## Slide 5 — Networks, actions, and checkpoints

- Actor: shared CNN encoders — memory (two stride-2 conv layers) and sensor (two stride-1 conv layers) + position + progress → MLP `64 → 64 → 5` logits per drone
- Critic: CNN over 6-channel global grid + progress → MLP `64 → 64 → 1` scalar value
- Training: sampled per-drone actions and old log-probabilities are stored for the rollout; entropies are recomputed from the current policy during PPO updates; one shared advantage broadcast to all drones
- Validation/eval/playback: deterministic argmax actions
- Checkpoints store weights + architecture + environment/training config + preset + seed + code commit + device + steps + wall clock
- Loading validates compatibility and fails clearly on mismatch; device transfer at load time

**Speaker notes:** No recurrence is used because each drone's private memory already records its observed map. No action mask is used in these recorded runs / by default, so the policy can still collide and must learn to avoid the collision penalty; the later opt-in masked variant (`legal_move_masking`, default off, ADR-0003) is variant-tagged in checkpoint metadata so it cannot be silently interchanged with the unmasked policy. Reproducibility is built in through explicit Python/NumPy/PyTorch seeds and checkpoint metadata.

---

## Slide 6 — Hardware, throughput, and step-budget choice

**Full training requirement: CUDA GPU with ≥16 GB VRAM (for example RTX 4060 Ti 16 GB); CPU/MPS only for smoke tests/CI; explicit `--device` fails fast if unavailable**

Recorded host: RTX 4060 Ti 16 GB (15.6 GiB), `torch 2.16.0+cu132`, CUDA 13.2.

| Preset | Benchmark train speed | 30-scenario validation | Projected 300k run |
|---|---:|---:|---:|
| `default` | 1541.1 steps/s | 4.33 s | 4.4 min |
| `hard_medium` | 1666.2 steps/s | 2.05 s | 3.5 min |
| `hard_large` | 1674.4 steps/s | 3.19 s | 3.8 min |

- Benchmark: 51,200 training steps per preset + one timed greedy validation check
- 300,000 steps chosen to fit practical single-GPU time (about 3.5–4.4 min/seed; 35.4 min all nine recorded runs)
- Budget was chosen from throughput, not proof of convergence → remains configurable

**Speaker notes:** The benchmark script measures pure training throughput and projects wall-clock time including validation checks every 20,000 steps. All nine recorded runs used 300,000 steps, 586 updates, and 16 validation checks each. The curves were not fully converged at 300k, which is important when interpreting results.

---

## Slide 7 — Evaluation protocol

**Presets (shared by training, evaluation, playback)**

| Preset | Map | Wall density | Drones | Survivors | Sensor radius | Step limit |
|---|---|---:|---:|---:|---:|---:|
| `default` | 16×16 | 0.15 | 3 | 3 | 3 | 200 |
| `hard_medium` | 20×20 | 0.15 | 4 | 5 | 2 | 100 |
| `hard_large` | 24×24 | 0.20 | 4 | 6 | 2 | 150 |

**Disjoint scenario seed ranges**

- Training: `0–999`
- Validation: `5000–5029` (30 scenarios; checkpoint selection only)
- Test: `10000–10099` (100 scenarios; final reporting only)

**Protocol**

- 3 independent training seeds per preset (9 checkpoints total)
- Checkpoint selection lexicographic: validation detection ↑, coverage ↑, mission efficiency ↓, earlier steps
- Baseline and all learned seeds evaluated on identical test seeds; greedy deterministic learned actions
- Metrics reported as mean ± std across episodes; seed aggregate across per-training-seed means; excluded episode counts for mission efficiency

**Speaker notes:** No test scenario is used for training, tuning, or checkpoint selection. Baseline and learned policies see identical worlds. Mission efficiency only averages episodes where all survivors were found, so we always report excluded counts next to it.

---

## Slide 8 — Training showed learning signals…

**First 10 → last 10 updates, averaged across 3 seeds per preset**

| Preset | Mean step reward | Mean rollout return | Policy entropy | Value loss |
|---|---:|---:|---:|---:|
| `default` | 0.019 → 0.616 | −1.00 → 9.63 | 1.59 → 0.93 | 21.23 → 8.21 |
| `hard_medium` | 0.209 → 0.608 | 2.94 → 12.38 | 1.59 → 0.82 | 28.99 → 12.04 |
| `hard_large` | 0.056 → 0.386 | 0.30 → 6.74 | 1.59 → 0.90 | 25.06 → 14.42 |

- Reward/return rise and entropy falls as policy sharpens
- Value loss falls as critic fits return targets
- These are **training-split stochastic rollout** statistics, not held-out greedy performance
- `hard_large` learns the least (lowest final reward/return, highest value loss)

**Speaker notes:** The learning objective clearly moves in the right direction, so the training loop, GAE, and PPO updates are functioning. The lower `hard_large` gains align with it being the hardest preset: bigger map, smaller sensor radius, tighter step limit, more survivors.

---

## Slide 9 — …but validation curves are noisy

**Greedy validation detection / coverage on 30 scenarios**

| Preset | Seed | Step 0 | Selected check | Final step 300k |
|---|---:|---:|---:|---:|
| `default` | 0 | 0.289 / 0.527 | 0.733 / 0.783 @ 220160 | 0.522 / 0.702 |
| `default` | 1 | 0.222 / 0.536 | 0.822 / 0.799 @ 300000 | 0.822 / 0.799 |
| `default` | 2 | 0.000 / 0.381 | 0.778 / 0.802 @ 300000 | 0.778 / 0.802 |
| `hard_medium` | 0 | 0.173 / 0.368 | 0.427 / 0.550 @ 120320 | 0.327 / 0.519 |
| `hard_medium` | 1 | 0.200 / 0.365 | 0.640 / 0.645 @ 300000 | 0.640 / 0.645 |
| `hard_medium` | 2 | 0.000 / 0.218 | 0.593 / 0.622 @ 300000 | 0.593 / 0.622 |
| `hard_large` | 0 | 0.111 / 0.263 | 0.317 / 0.405 @ 120320 | 0.233 / 0.348 |
| `hard_large` | 1 | 0.144 / 0.248 | 0.306 / 0.401 @ 260096 | 0.289 / 0.398 |
| `hard_large` | 2 | 0.000 / 0.146 | 0.400 / 0.452 @ 300000 | 0.400 / 0.452 |

- Validation is non-monotonic; early spikes can be selected (`default` seed 0, `hard_medium` seed 0, `hard_large` seed 0)
- `hard_large` seeds 0/1 selected checkpoints completed **zero** validation missions
- Some early checks show zero collisions + flat coverage → passive low-collision local phase

**Speaker notes:** The validation curves are in each run directory, for example `results/train_default_seed_0/learning_curves.png`. Because validation uses only 30 scenarios and selection picks the best of 16 checks, selected validation numbers are noisy and sometimes optimistic. The held-out test results confirm that for the hard presets.

---

## Slide 10 — Held-out results: `default`

**100 test scenarios (seeds 10000–10099), mean ± std across episodes; aggregate across training seeds**

| Method | Excluded | Detection | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 32/100 | 0.797 ± 0.340 | 0.797 ± 0.151 | 24.26 ± 12.54 | 0.938 ± 0.057 | 195.46 ± 258.64 |
| Learned seed 0 | 49/100 | 0.743 ± 0.316 | 0.790 ± 0.119 | 20.45 ± 14.53 | 0.945 ± 0.060 | 55.66 ± 118.58 |
| Learned seed 1 | 57/100 | 0.747 ± 0.254 | 0.801 ± 0.119 | 21.37 ± 15.22 | 0.952 ± 0.059 | 33.05 ± 72.93 |
| Learned seed 2 | 29/100 | 0.863 ± 0.236 | 0.807 ± 0.120 | 20.83 ± 13.24 | 0.925 ± 0.065 | 45.45 ± 110.54 |
| Learned seed aggregate | 135/300 | 0.784 ± 0.056 | 0.799 ± 0.007 | 20.88 ± 0.38 | 0.941 ± 0.011 | 44.72 ± 9.24 |

- Closest preset to parity: aggregate coverage matches baseline (0.799 vs 0.797, approximate parity/slightly higher learned); lower collisions
- Detection slightly lower overall; seed 2 beats baseline (0.863) while seeds 0/1 trail
- Fewer completed missions (165/300 vs baseline 68/100); efficiency is conditional on completions

**Speaker notes:** Default results are mixed. The learned policy cuts collisions by roughly 4× and matches coverage, and seed 2 is strong, but overall detection is slightly below baseline and the learned seed aggregate excludes 45% of episodes vs 32% for baseline. Mission efficiency looks slightly better but is computed over a different, easier-to-complete subset.

---

## Slide 11 — Held-out results: `hard_medium`

**100 test scenarios per method, mean ± std across episodes**

| Method | Excluded | Detection | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 44/100 | 0.772 ± 0.305 | 0.755 ± 0.180 | 59.86 ± 24.90 | 0.949 ± 0.037 | 175.48 ± 132.91 |
| Learned seed 0 | 97/100 | 0.384 ± 0.269 | 0.524 ± 0.145 | 24.00 ± 7.26 | 0.976 ± 0.016 | 70.11 ± 88.18 |
| Learned seed 1 | 85/100 | 0.562 ± 0.287 | 0.621 ± 0.163 | 34.93 ± 18.18 | 0.962 ± 0.041 | 22.68 ± 47.39 |
| Learned seed 2 | 85/100 | 0.582 ± 0.286 | 0.628 ± 0.142 | 28.80 ± 19.57 | 0.959 ± 0.041 | 30.46 ± 46.93 |
| Learned seed aggregate | 267/300 | 0.509 ± 0.089 | 0.591 ± 0.048 | 29.24 ± 4.47 | 0.966 ± 0.008 | 41.08 ± 20.77 |

- Learned detection drops to 0.509 vs 0.772 baseline; coverage 0.591 vs 0.755
- Learned policies complete only 33/300 episodes overall vs baseline 56/100
- Collision frequency is ~4× lower, but redundant exploration is higher
- Large seed variation: seed 0 is much weaker (97/100 excluded)

**Speaker notes:** Hard medium is not close: learned policies find far fewer survivors and cover much less of the map. The apparent lower mission efficiency on rare completed missions is not an apples-to-apples win because only 11% of learned episodes complete all survivors vs 56% for baseline. Seed 0 also illustrates selection noise: its selected validation spike at step 120,320 dropped to 0.327 detection by step 300,000.

---

## Slide 12 — Held-out results: `hard_large`

**100 test scenarios per method, mean ± std across episodes**

| Method | Excluded | Detection | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 47/100 | 0.792 ± 0.275 | 0.773 ± 0.190 | 98.66 ± 32.78 | 0.956 ± 0.029 | 283.01 ± 188.69 |
| Learned seed 0 | 100/100 | 0.288 ± 0.218 | 0.385 ± 0.113 | `n/a` | 0.986 ± 0.004 | 82.34 ± 112.22 |
| Learned seed 1 | 99/100 | 0.318 ± 0.240 | 0.411 ± 0.129 | 10.00 ± 0.00 | 0.983 ± 0.019 | 27.66 ± 59.28 |
| Learned seed 2 | 98/100 | 0.435 ± 0.264 | 0.520 ± 0.138 | 67.50 ± 0.50 | 0.979 ± 0.008 | 93.39 ± 107.30 |
| Learned seed aggregate | 297/300 | 0.347 ± 0.063 | 0.439 ± 0.058 | 38.75 ± 28.75* | 0.982 ± 0.003 | 67.80 ± 28.74 |

\*Aggregate mission efficiency uses only finite seeds 1 and 2; seed 0 has zero completed missions (`n/a`).

- Learned detection 0.347 vs 0.792; coverage 0.439 vs 0.773
- Only 3/300 learned episodes completed all survivors vs baseline 53/100
- No hard_large test seed where a learned policy completed a mission the baseline missed
- Learned collision frequency still ~4× lower, but policy under-explores and wastes looks (redundant exploration 0.982)

**Speaker notes:** Hard large is the clearest failure case. The larger 24×24 map, smaller 5×5 sensor window, six survivors, and 150-step limit make exploration hard. Seeds 0 and 1 selected checkpoints completed zero validation missions, and seed 0 completed zero test missions. The mission efficiency aggregate is conditional on just three completed episodes total across 300, so it should not be read as a reliable efficiency win.

---

## Slide 13 — Success and failure cases from the test episodes

**Successes**

- `default` seed 2: 0.863 detection, 0.807 coverage, 71 completions, 1 zero-found episode
- Learned policy avoids collisions consistently (41.1–67.8 aggregate mean collisions per episode vs 175.5–283.0 baseline)
- Some hard-preset completions: `hard_medium` seed 10058 (seeds 1/2 find 5/5 in 13 steps vs baseline 3/5); `hard_large` seed 10048 (seed 2 completes in 68 steps, 3 collisions) and 10074 (67 steps)
- `default` seed 10003: baseline 2/3; all learned seeds 3/3 in 13–23 steps

**Failures**

- Many baseline completions are missed by all learned seeds (`default` seed 10030: baseline 3/3, learned 2/2/1; `hard_medium` seed 10005: baseline 5/5, learned 1/1/2; `hard_large` seed 10001: baseline 6/6, learned 3/0/1)
- Low collisions can mean passive/under-exploring behaviour: `hard_large` seed 1 has 27.7 collisions but 0.411 coverage and 1 completion
- Early validation logs show passive checks (0 collisions, flat coverage) before later recovery; weak hard-preset seeds and noisy validation spikes select checkpoints that do not generalize

**Speaker notes:** Lower collision frequency is a real learned behaviour, but the evaluation shows it does not equal better search. The policy sometimes trades exploration for safety. The hard-preset failures are broad, not just one bad seed: in hard_large no learned completion occurred on any seed the baseline failed.

---

## Slide 14 — Limitations and threats to validity

- **Core result is negative:** learned policies trail baseline on held-out detection (all presets) and on coverage on the hard presets (`default` coverage is approximate parity, 0.799 vs 0.797); no claim of beating the baseline
- **Only 3 training seeds:** coarse variability estimate; seed spread can be large (`default` detection 0.743–0.863)
- **Validation selection noise:** 30 scenarios × 16 checks; early spikes selected (e.g., `hard_medium` seed 0, `hard_large` seed 0); validation metrics optimistic
- **Mission efficiency conditional:** only completed missions included; excluded counts differ hugely across methods; `hard_large` seed 0 is `n/a`, aggregate uses 2 finite seeds (3 completed episodes total across 300)
- **No test leakage:** no test tuning or selection; test seeds untouched; 100 scenarios per preset with high episode variance, descriptive stats only (no significance tests)
- **Budget chosen from throughput, not convergence:** 300k steps; validation curves still changing at end; harder presets under-trained
- **Scope:** one policy per preset, no communication/shared memory, no recurrent planning, no action masking in these recorded runs / by default (opt-in masked variant only, per ADR-0003), no algorithm/architecture ablation or hyperparameter sweep; one GPU host for timing

**Speaker notes:** The most important lessons are honesty about the negative result and the distinction between validation selection and held-out performance. We deliberately avoided tuning on test scenarios, so the held-out tables are a fair estimate for these selected checkpoints. Three seeds and conditional mission efficiency are the main statistical caveats.

---

## Slide 15 — Takeaways and reproducibility

**Takeaways**

- Built a complete, reproducible MAPPO-style PPO pipeline on the unchanged simulator: encoding, actor/critic, GAE/PPO, checkpoints, validation selection, held-out comparison, learned playback
- Training objective improves (reward/return up, entropy down, value loss down), and learned policies cut collisions strongly
- Learned policies still trail the frontier baseline on held-out survivor detection overall and on coverage on the hard presets (`default` coverage is approximate parity); hard presets expose under-exploration and noisy checkpoint selection
- Honest conclusion: Part 2 delivers the full learning/evaluation infrastructure, and the recorded evidence shows the learned policy is not yet competitive with the baseline

**Reproduce**

- `uv sync && uv run pytest`
- Benchmark: `uv run python scripts/benchmark_training.py --device cuda --results-dir results`
- Train (CUDA): `uv run python scripts/train.py --config configs/training_default.yaml --preset default --seed 0 --device cuda --results-dir results/train_default_seed_0`
- Evaluate: `uv run python scripts/run_final_evaluation.py --results-dir results --output-dir results/final_evaluation --device cpu --scenario-count 100`
- Playback: `uv run python scripts/run_learned_playback.py --checkpoint results/train_default_seed_0/checkpoint.pt --preset default --seed 10000`
- Full commands, artifacts, RL primer, report, and ADRs: `README.md`, `docs/rl-primer.md`, `docs/part-2-report.md`, `docs/adr/0002-mappo-pytorch.md`, `docs/adr/0003-legal-move-masking.md` (opt-in masked variant; headline unmasked results unchanged)

**Speaker notes:** Close by emphasizing that all parts of the Part 2 spec are implemented and reproducible on the documented hardware, while the recorded experiment gives a clear, honest baseline-vs-learned comparison: learning works at the optimization level and reduces collisions, but the hand-written explorer remains substantially better at finding survivors, especially on the harder presets.
