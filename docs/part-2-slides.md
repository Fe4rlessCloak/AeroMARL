# AeroMARL Part 2 — slide deck material

Slide-by-slide presentation content with bullets and speaker notes. The legacy headline figures are the committed final-evaluation tables in `docs/part-2-evaluation.md` and `docs/part-2-report.md` (the underlying `results/final_evaluation/` artifacts are git-ignored). Campaign validation percentages are recorded in issues #22/#23 — see the honest source note in the campaign speaker notes; no committed campaign aggregate artifact exists.

---

## Slide 1 — Title

**AeroMARL Part 2: Learning Cooperative Drone Search**

- Cooperative drone swarm search-and-rescue on a seeded 2D grid
- MAPPO-style parameter-sharing PPO with a centralized critic (PyTorch)
- Held-out comparison against the Part 1 frontier-explorer baseline
- 3 presets × 3 training seeds × 100 held-out test scenarios per preset (never used for training, tuning, or checkpoint selection; previously evaluated historically for earlier policies — disclosed)

**Speaker notes:** In plain words, a policy is the learned set of rules — the brain — that decides each drone's next move from what that drone can see. Formal term: policy. This part of the project adds a learned cooperative policy to the AeroMARL simulator from Part 1. The world rules, metrics, and baseline explorer are unchanged. We trained nine legacy policies on a CUDA GPU, picked the saved version to keep on validation scenarios only, and evaluated them on held-out test scenarios alongside the baseline. Split hygiene in one line: test scenarios were never used for training, tuning, or picking the saved version; they were evaluated historically for earlier policies, and we disclose that here.

---

## Slide 2 — Problem and Part 1 baseline

**Task: find hidden survivors under local sensing and a finite step budget**

- Seeded square grid: walls, open cells, 3–4 drones, 3–6 survivors
- Each drone sees only its local sensor window and keeps its own notebook of what it has seen (private memory: its own record of seen walls/open cells and its own position, never shared)
- Five actions: up, down, left, right, stay; simultaneous moves and collisions
- Team reward: `+10` survivor, `+0.1` new coverage, `−0.01` step, `−0.5` collision
- Five metrics: survivor detection rate, exploration coverage, mission efficiency, redundant exploration, collision frequency

**Part 1 baseline:** hand-written frontier explorer — each drone walks to the nearest edge of what it has seen whose neighbouring cell is still unknown (a frontier: a seen open cell next to an unseen cell), using BFS on its own memory and sensor window only.

**Speaker notes:** Say frontier plainly as "the edge of the known map" — the drone has seen the cell, but not what lies just beyond it, so walking there reveals new ground. The baseline is strong because it has exact shortest-path planning within each drone's known map and deterministic tie-breaking. Part 2 asks whether a learned local policy can coordinate without any hand-written frontier planner and without sharing memory or global information.

---

## Slide 3 — Part 2 approach: parameter-sharing PPO + centralized critic

**MAPPO-style actor–critic on the existing simulator**

- One shared feedforward CNN **actor** (the policy: the learned rules that turn what a drone sees into its next move) applied to every drone's local observation
- Separate **centralized critic** estimates one scalar `V(global state)` during training only
- **CTDE:** centralized training with global critic; decentralized execution with local actor only
- Raw Part 1 team reward, no extra reward tweaks, no action masking (no crossing out of illegal buttons) in the headline or campaign runs
- PPO: clipped surrogate loss (`eps = 0.2`), value loss, entropy bonus (`0.01`), gradient clipping (`0.5`)
- GAE: discount `0.99`, lambda `0.95`; truncation bootstraps from critic value
- 300,000 environment steps per seed, 8 parallel envs × 64 rollout steps = 512 transitions per update

**Speaker notes:** This is a MAPPO-style implementation written directly in PyTorch rather than a framework. Every drone uses the same actor weights, which shares experience across the team. The critic is centralized only during training; validation, test evaluation, and playback run purely local actors greedily. In plain words, masking would mean crossing out illegal buttons before the policy chooses; the headline and campaign policies were not given that help.

---

## Slide 4 — What the actor can and cannot see

**Local actor observables only**

- Its own notebook of seen places (private memory: `known_open`, `known_wall`, `valid_cell_mask`, padded to 32×32)
- Current sensor window: `wall`, `survivor`, `other_drone`, `valid_window_mask`, padded to 7×7
- Normalized own row/column position
- Normalized step progress `steps / step_limit`

**Deliberately excluded from actor**

- No true map, team coverage, global survivor state
- No frontier mask, distance-to-frontier map, or baseline path
- No shared team memory or inter-drone communication

**Centralized critic (training only):** true wall/open map, coverage, all drone positions, all survivor locations/found status, step progress.

**Speaker notes:** Private memory is just each drone's own notebook: places it has personally seen, kept in its own map, never shown to teammates. The padding to fixed 32×32 and 7×7 shapes lets one architecture handle maps from 16×16 to 24×24 and sensor radii 2–3, with valid-cell and valid-window masks distinguishing padding. The actor has exactly the local information limits promised by the simulator; the global information is only used to train the value function.

---

## Slide 5 — Networks, actions, and checkpoints

- Actor: shared CNN encoders — memory (two stride-2 conv layers) and sensor (two stride-1 conv layers) + position + progress → MLP `64 → 64 → 5` logits per drone
- Critic: CNN over 6-channel global grid + progress → MLP `64 → 64 → 1` scalar value
- Training: sampled per-drone actions and old log-probabilities are stored for the rollout; entropies are recomputed from the current policy during PPO updates; one shared advantage broadcast to all drones
- Validation/eval/playback: deterministic argmax actions
- Checkpoints store weights + architecture + environment/training config + preset + seed + code commit + device + steps + wall clock
- Loading validates compatibility and fails clearly on mismatch; device transfer at load time
- The documented-default actor described here is the legacy actor; the campaign's P1 variant changes the actor's view (a close-up crop around the drone) — see Slides 10–11. P1 is a candidate, not this documented default.

**Speaker notes:** No recurrence is used because each drone's private memory already records its observed map. No action mask is used, so the policy can still collide and must learn to avoid the collision penalty. Reproducibility is built in through explicit Python/NumPy/PyTorch seeds and checkpoint metadata.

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

**Speaker notes:** The benchmark script measures pure training throughput and projects wall-clock time including validation checks every 20,000 steps. All nine recorded legacy runs used 300,000 steps, 586 updates, and 16 validation checks each. The curves were not fully converged at 300k, which is important when interpreting results. This throughput table is from the legacy recorded runs; it was not re-measured for the campaign runs, which also used 300,000 steps per seed.

---

## Slide 7 — Evaluation protocol

**Presets (shared by training, evaluation, playback)**

| Preset | Map | Wall density | Drones | Survivors | Sensor radius | Step limit |
|---|---|---:|---:|---:|---:|---:|
| `default` | 16×16 | 0.15 | 3 | 3 | 3 | 200 |
| `hard_medium` | 20×20 | 0.15 | 4 | 5 | 2 | 100 |
| `hard_large` | 24×24 | 0.20 | 4 | 6 | 2 | 150 |

**Disjoint scenario seed ranges**

- Training (practice scenarios): `0–999`
- Validation (mock-exam scenarios, used only to choose which saved version to keep — checkpoint selection): `5000–5029` (30 scenarios)
- Test (final-exam scenarios, for final reporting): `10000–10099` (100 scenarios; never used for training, tuning, or checkpoint selection; previously evaluated historically for earlier policies — disclosed, so not presented as pristine)

**Protocol**

- 3 independent training seeds per preset (9 checkpoints total)
- Choosing which saved version to keep (checkpoint selection), in order: validation detection ↑, coverage ↑, mission efficiency ↓, earlier steps
- Baseline and all learned seeds evaluated on identical test seeds; greedy deterministic learned actions
- Metrics reported as mean ± std across episodes; seed aggregate across per-training-seed means; excluded episode counts for mission efficiency

**Speaker notes:** Checkpoint selection in plain words: training saves a snapshot of the brain many times; we keep the snapshot that did best on the mock-exam (validation) scenarios, using a fixed order — find most survivors first, then cover most map, then finish fastest, then earliest snapshot. Split hygiene: test scenarios were never used for training, tuning, or choosing the snapshot. They were evaluated historically for earlier policies, which we disclose — so "held-out" here means held out from training and selection, not never looked at in the project's history. Baseline and learned policies see identical worlds. Mission efficiency only averages episodes where all survivors were found, so we always report excluded counts next to it.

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

**Greedy validation detection / coverage on 30 scenarios (legacy documented-default runs)**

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
- These are the legacy runs (learning rate 3e-4); they are **not** the campaign control numbers on the next slides

**Speaker notes:** The validation curves are in each run directory, for example `results/train_default_seed_0/learning_curves.png`. Because validation uses only 30 scenarios and selection picks the best of 16 checks, selected validation numbers are noisy and sometimes optimistic. The held-out test results confirm that for the hard presets. Do not reuse this table as the campaign baseline — the campaign control (P0, learning rate 6e-4) is on Slide 10.

---

## Slide 10 — Campaign after the legacy policy: what we tried (validation)

**Validation only: 30 scenarios per preset, training seeds 0–2, 300,000 steps per seed. Each cell is detection / coverage / completion in %.**

| Variant | `default` det/cov/comp % | `hard_medium` det/cov/comp % | `hard_large` det/cov/comp % |
|---|---|---|---|
| P0 control (legacy actor, lr 6e-4) | 75.6 / 79.0 / 52.2 | 67.8 / 72.1 / 26.7 | 33.9 / 41.6 / 0.0 |
| P1 ego (15×15 egocentric crop) | 81.5 / 82.1 / 58.9 | 76.7 / 77.2 / 37.8 | 54.4 / 57.8 / 8.9 |
| P3 adv-norm + separate clipping (legacy actor) | 73.3 / 79.3 / 47.8 | 72.2 / 74.7 / 25.6 | 46.1 / 52.1 / 1.1 |
| P2 ego+directional | 83.0 / 86.5 / 65.6 | 54.4 / 64.8 / 16.7 | 31.3 / 39.6 / 1.1 |
| P4 GAE 0.995/0.975 | 58.9 / 74.7 / 24.4 | 59.8 / 67.6 / 16.7 | 27.6 / 37.1 / 0.0 |
| P6 critic summaries | 77.4 / 80.1 / 53.3 | 62.2 / 68.2 / 22.2 | 41.3 / 46.7 / 3.3 |
| P1+P3 combo | 80.0 / 80.6 / 62.2 | 78.4 / 80.7 / 36.7 | 60.0 / 66.8 / 2.2 |

- **P1 accepted** as the campaign candidate (not the documented default): on `hard_large`, detection 33.9% → 54.4%, coverage 41.6% → 57.8%, completion 0.0% → 8.9% vs P0
- **P3 accepted standalone** vs P0 — that is separate from the P1+P3 combo, which was rejected (next slide)
- Source recorded in issues #22/#23

**Speaker notes:** Honest source note: these campaign percentages are recorded in issues #22/#23 (the #23 campaign-outcome table, corroborated by the #22 closing comment). No committed aggregate artifacts exist for the campaign — there is no committed campaign summary or per-run training log to recompute them from in the repository — so please quote them as issue-recorded figures, not as recomputed from repository artifacts. For context, the Baseline explorer validation targets the campaign was measured against are: `default` 78.9 / 80.1 / 70.0, `hard_medium` 90.7 / 88.4 / 73.3, `hard_large` 78.9 / 75.9 / 60.0 (detection / coverage / completion %). P0 reproduces exp-001 exactly, so P0 is the campaign control, distinct from the legacy Slide 9 runs.

---

## Slide 11 — Campaign verdicts: accepted, and rejected with a diagnosed reason

- **P0 control** (legacy actor, lr 6e-4) — incumbent control; reproduces exp-001 exactly
- **P1 ego** (give the drone a close-up 15×15 crop centred on itself) — **Accepted vs P0** (worst-preset deficit .476 → .322)
- **P3 advantage normalisation + separate clipping, legacy actor** — **Accepted standalone vs P0** (deficit .397)
- **P2 ego+directional** — **Rejected — oscillation:** 88.8% two-step reversals, coverage frozen at .400 from ≤25% of the budget — the drone keeps reversing instead of staying and settling; it had the best `default` numbers, so the rejection is on the hard presets
- **P4 GAE 0.995/0.975** — **Rejected — worse everywhere** than P0
- **P6 critic summaries** — **Rejected — hard_medium safeguard breach** (a safeguard is a guardrail limit we promised not to cross)
- **P1+P3 combo** — **Rejected vs P1 — completion-safeguard breach:** better detection/coverage and a better deficit (.301 vs P1's .322), but `hard_large` completion fell 8.9% → 2.2%, breaching the 5-point safeguard

**Speaker notes:** Each rejection carries its diagnosed one-line reason, so a rejection reads as a finding, not an omission. Two accuracies to say out loud: P3 was accepted standalone, and the P1+P3 combination was still rejected — accepting the parts separately does not accept the combination. And P1 is the accepted campaign candidate; it was not silently promoted to the documented default, so the legacy final evaluation remains the headline on the next slides.

---

## Slide 12 — Held-out results: `default` (legacy documented-default HEADLINE)

**100 test scenarios (seeds 10000–10099), mean ± std across episodes; aggregate across training seeds. This is the legacy documented-default policy — the headline below.**

| Method | Excluded | Detection | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 32/100 | 0.797 ± 0.340 | 0.797 ± 0.151 | 24.26 ± 12.54 | 0.938 ± 0.057 | 195.46 ± 258.64 |
| Legacy documented-default seed 0 | 49/100 | 0.743 ± 0.316 | 0.790 ± 0.119 | 20.45 ± 14.53 | 0.945 ± 0.060 | 55.66 ± 118.58 |
| Legacy documented-default seed 1 | 57/100 | 0.747 ± 0.254 | 0.801 ± 0.119 | 21.37 ± 15.22 | 0.952 ± 0.059 | 33.05 ± 72.93 |
| Legacy documented-default seed 2 | 29/100 | 0.863 ± 0.236 | 0.807 ± 0.120 | 20.83 ± 13.24 | 0.925 ± 0.065 | 45.45 ± 110.54 |
| Legacy documented-default seed aggregate | 135/300 | 0.784 ± 0.056 | 0.799 ± 0.007 | 20.88 ± 0.38 | 0.941 ± 0.011 | 44.72 ± 9.24 |

- Closest preset to parity: aggregate coverage matches baseline (0.799 vs 0.797, approximate parity/slightly higher learned); lower collisions
- Detection slightly lower overall; seed 2 beats baseline (0.863) while seeds 0/1 trail
- Fewer completed missions (165/300 vs baseline 68/100); efficiency is conditional on completions
- **Second, labelled candidate (not the documented default):** P1 held-out test, detection/coverage only — .791 detection / .803 coverage. No P1 test completion figure is published, so none is shown. Below baseline on detection (.791 vs .797) but above it on coverage (.803 vs .797); the headline criteria are still not met overall.

**Speaker notes:** Default results are mixed for the legacy headline. The learned policy cuts collisions by roughly 4× and matches coverage, and seed 2 is strong, but overall detection is slightly below baseline and the legacy aggregate excludes 45% of episodes vs 32% for baseline. Mission efficiency looks slightly better but is computed over a different, easier-to-complete subset. The P1 candidate line is second and labelled as a candidate: detection/coverage only, from the #23 held-out test, with the same disclosed split hygiene — test was never used for training or selection, and was evaluated historically for earlier policies.

---

## Slide 13 — Held-out results: `hard_medium` (legacy documented-default HEADLINE)

**100 test scenarios per method, mean ± std across episodes. Legacy documented-default policy — the headline below.**

| Method | Excluded | Detection | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 44/100 | 0.772 ± 0.305 | 0.755 ± 0.180 | 59.86 ± 24.90 | 0.949 ± 0.037 | 175.48 ± 132.91 |
| Legacy documented-default seed 0 | 97/100 | 0.384 ± 0.269 | 0.524 ± 0.145 | 24.00 ± 7.26 | 0.976 ± 0.016 | 70.11 ± 88.18 |
| Legacy documented-default seed 1 | 85/100 | 0.562 ± 0.287 | 0.621 ± 0.163 | 34.93 ± 18.18 | 0.962 ± 0.041 | 22.68 ± 47.39 |
| Legacy documented-default seed 2 | 85/100 | 0.582 ± 0.286 | 0.628 ± 0.142 | 28.80 ± 19.57 | 0.959 ± 0.041 | 30.46 ± 46.93 |
| Legacy documented-default seed aggregate | 267/300 | 0.509 ± 0.089 | 0.591 ± 0.048 | 29.24 ± 4.47 | 0.966 ± 0.008 | 41.08 ± 20.77 |

- Learned detection drops to 0.509 vs 0.772 baseline; coverage 0.591 vs 0.755
- Learned policies complete only 33/300 episodes overall vs baseline 56/100
- Collision frequency is ~4× lower, but redundant exploration is higher
- Large seed variation: seed 0 is much weaker (97/100 excluded)
- **Second, labelled candidate (not the documented default):** P1 held-out test, detection/coverage only — .772 detection / .771 coverage. No P1 test completion figure is published, so none is shown. Equal to baseline on detection (.772 vs .772) and above it on coverage (.771 vs .755); the headline criteria are still not met overall.

**Speaker notes:** Hard medium is not close for the legacy headline: learned policies find far fewer survivors and cover much less of the map. The apparent lower mission efficiency on rare completed missions is not an apples-to-apples win because only 11% of learned episodes complete all survivors vs 56% for baseline. Seed 0 also illustrates selection noise: its selected validation spike at step 120,320 dropped to 0.327 detection by step 300,000. The P1 candidate test line (.772/.771, detection/coverage only) is shown second and labelled; the #23 record notes the headline criteria are still not met overall — P1 matches the baseline on detection (.772 vs .772) and exceeds it on coverage (.771 vs .755), rather than being below the Baseline explorer on every test metric.

---

## Slide 14 — Held-out results: `hard_large` (legacy documented-default HEADLINE)

**100 test scenarios per method, mean ± std across episodes. Legacy documented-default policy — the headline below.**

| Method | Excluded | Detection | Coverage | Mission efficiency | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 47/100 | 0.792 ± 0.275 | 0.773 ± 0.190 | 98.66 ± 32.78 | 0.956 ± 0.029 | 283.01 ± 188.69 |
| Legacy documented-default seed 0 | 100/100 | 0.288 ± 0.218 | 0.385 ± 0.113 | `n/a` | 0.986 ± 0.004 | 82.34 ± 112.22 |
| Legacy documented-default seed 1 | 99/100 | 0.318 ± 0.240 | 0.411 ± 0.129 | 10.00 ± 0.00 | 0.983 ± 0.019 | 27.66 ± 59.28 |
| Legacy documented-default seed 2 | 98/100 | 0.435 ± 0.264 | 0.520 ± 0.138 | 67.50 ± 0.50 | 0.979 ± 0.008 | 93.39 ± 107.30 |
| Legacy documented-default seed aggregate | 297/300 | 0.347 ± 0.063 | 0.439 ± 0.058 | 38.75 ± 28.75* | 0.982 ± 0.003 | 67.80 ± 28.74 |

\*Aggregate mission efficiency uses only finite seeds 1 and 2; seed 0 has zero completed missions (`n/a`).

- Learned detection 0.347 vs 0.792; coverage 0.439 vs 0.773
- Only 3/300 learned episodes completed all survivors vs baseline 53/100
- No hard_large test seed where a learned policy completed a mission the baseline missed
- Learned collision frequency still ~4× lower, but policy under-explores and wastes looks (redundant exploration 0.982)
- **Second, labelled candidate (not the documented default):** P1 held-out test, detection/coverage only — .538 detection / .592 coverage. No P1 test completion figure is published in #23, so none is invented or shown here.

**Speaker notes:** Hard large is the clearest failure case for the legacy headline, and state it plainly before being asked: the larger 24×24 map, smaller 5×5 sensor window, six survivors, and 150-step limit make exploration hard, and noisy checkpoint selection made it worse — seeds 0 and 1 selected checkpoints completed zero validation missions, and seed 0 completed zero test missions. The mission efficiency aggregate is conditional on just three completed episodes total across 300, so it should not be read as a reliable efficiency win. On gaps, attribute carefully: P1 test detection .538 is −25.4 points vs the baseline test .792, and #23 states a −47.3 points completion gap — that completion gap is #23's stated figure; #23 does not publish P1's own test completion number, so do not invent one. Likely causes to name: the hard_large completion gap reflects under-exploration on a big map with a small sensor window and few steps per survivor, plus validation-selection noise — the campaign's P1 close-up view improved validation completion from 0.0% to 8.9%, which shows the view mattered, but it did not close the test gap.

---

## Slide 15 — Success and failure cases from the test episodes (legacy headline)

**Successes**

- `default` seed 2: 0.863 detection, 0.807 coverage, 71 completions, 1 zero-found episode
- Learned policy avoids collisions consistently (41.1–67.8 aggregate mean collisions per episode vs 175.5–283.0 baseline)
- Some hard-preset completions: `hard_medium` seed 10058 (seeds 1/2 find 5/5 in 13 steps vs baseline 3/5); `hard_large` seed 10048 (seed 2 completes in 68 steps, 3 collisions) and 10074 (67 steps)
- `default` seed 10003: baseline 2/3; all learned seeds 3/3 in 13–23 steps

**Failures**

- Many baseline completions are missed by all learned seeds (`default` seed 10030: baseline 3/3, learned 2/2/1; `hard_medium` seed 10005: baseline 5/5, learned 1/1/2; `hard_large` seed 10001: baseline 6/6, learned 3/0/1)
- Low collisions can mean passive/under-exploring behaviour: `hard_large` seed 1 has 27.7 collisions but 0.411 coverage and 1 completion
- Early validation logs show passive checks (0 collisions, flat coverage) before later recovery; weak hard-preset seeds and noisy validation spikes select checkpoints that do not generalize

**Speaker notes:** Lower collision frequency is a real learned behaviour, but the evaluation shows it does not equal better search. The policy sometimes trades exploration for safety. The hard-preset failures are broad, not just one bad seed: in hard_large no learned completion occurred on any seed the baseline failed. These cases are from the legacy headline evaluation; the P1 candidate improved validation and test detection/coverage (Slides 10–14) but still trails the baseline on test.

---

## Slide 16 — Limitations and threats to validity

- **Core legacy result is negative:** the legacy documented-default policies trail the baseline on held-out detection (all presets) and on coverage on the hard presets (`default` coverage is approximate parity, 0.799 vs 0.797); no claim of beating the baseline, and the headline criteria are not met — including for the P1 candidate on test, which is still below the baseline there
- **Only 3 training seeds:** coarse variability estimate; seed spread can be large (`default` detection 0.743–0.863)
- **Validation selection noise:** 30 scenarios × 16 checks; early spikes selected (e.g., `hard_medium` seed 0, `hard_large` seed 0); validation metrics optimistic
- **Mission efficiency conditional:** only completed missions included; excluded counts differ hugely across methods; `hard_large` seed 0 is `n/a`, aggregate uses 2 finite seeds (3 completed episodes total across 300)
- **Split hygiene, stated honestly:** test scenarios were never used for training, tuning, or checkpoint selection; they were previously evaluated historically for earlier policies — disclosed here rather than described in stronger terms. 100 scenarios per preset with high episode variance, descriptive stats only (no significance tests)
- **Budget chosen from throughput, not convergence:** 300k steps; validation curves still changing at end; harder presets under-trained
- **Scope, updated after the campaign:** the #22 campaign did try architecture and training variants at 300k steps (egocentric crop, directional input, GAE settings, advantage normalisation with separate clipping, critic summaries, and the P1+P3 combination — Slides 10–11), with P1 accepted as a candidate and P3 accepted standalone. The headline evaluation still covers one legacy policy per preset, with no communication/shared memory, no recurrent planning, and no contract action masking; one GPU host for timing

**Speaker notes:** The most important lessons are honesty about the negative legacy headline result, the improvement-but-not-headline status of the P1 candidate, and the distinction between validation selection and held-out performance. We deliberately avoided tuning on test scenarios, so the held-out tables are a fair estimate for these selected checkpoints, with the historical-evaluation disclosure on the slide. Three seeds and conditional mission efficiency are the main statistical caveats.

---

## Slide 17 — Future work, in ranked order (#23)

**Highest-value next steps first. Items marked NEEDS SPEC APPROVAL would change the Part 2 specification/contract, so they are not done without a formal decision.**

1. **Consistent legal-move masking** — crossing out illegal buttons (known walls, off-map, occupied cells) the same way in training rollouts, PPO updates, and acting; **NEEDS SPEC APPROVAL**
2. **Cheap memory inputs first** — add previous displacement and a short visit-recency record to the drone's notebook before any recurrent actor; **NEEDS SEPARATE SPEC APPROVAL**
3. **GRU recurrent actor** — a notebook that remembers the order of visits, as the expensive follow-up after the cheap inputs; **NEEDS SPEC APPROVAL**
4. **Imitation pretraining** — first learn by copying the baseline explorer on training scenarios only, then fine-tune with PPO (inference never calls the baseline); **NEEDS SEPARATE SPEC APPROVAL**
5. **Reward shaping** — extra individual bonuses during training; plausible but riskier, so only after masking/memory; **NEEDS SEPARATE SPEC APPROVAL**
6. **Completion-aware checkpoint selection** — when choosing which saved version to keep, also reward actually finishing missions; **NEEDS SPEC APPROVAL** (would revise the current lexicographic selection rule)

**Within-rules options, listed separately (no spec extension needed for these options themselves):**

- **Decompose P3 on P1:** try P1 + advantage normalisation only, and P1 + separate clipping only (the combo changed two mechanisms at once)
- **Larger crop:** widen the close-up view to 21×21 before widening further
- **Gentler learning rate:** 3e-4 / 4.5e-4 vs the campaign's 6e-4, then at most one entropy change
- **Longer budget:** a 450k-step study, reported with throughput and validation timing
- **Replication protocol:** predeclare extra matched training seeds prospectively when a candidate improves the overall deficit but narrowly fails a low-count safeguard — adopt prospectively, never retroactively promote a result or weaken thresholds after seeing them

**Speaker notes:** Masking-parity spoken answer, word for word if challenged: "The Baseline explorer's planner only steps on known-open cells, so one-step legality is already implicit for it — it never has to learn not to walk into a wall it knows about. The learned policy is forbidden that same legality and must learn it from collision penalties. Masking parity would only give the learned policy the same one-step legality the baseline already gets by construction; it would not give it extra map knowledge, a shared map, or the baseline's planner. And any collision reduction under masking is partly by construction, because illegal moves are crossed out." The ranking above follows #23 exactly: masking → cheap memory → GRU → imitation → reward shaping → completion-aware selection, with the within-rules options kept in their own separate list.

---

## Slide 18 — Side experiment: out-of-contract (historical fallback)

**Out-of-contract side experiment — outside the ADR-0002 / Part 2 spec contract (no action masking allowed there); side experiment only, not a headline result**

- **Validation split, legacy architecture:** hard_large survivor detection: exp-002 **36.3% → exp-003 63.1% (+26.8 pts)**.
- exp-002 = greedy-only masking (crossing out illegal buttons only when acting); exp-003 = consistent masking in rollouts + PPO updates (crossing out illegal buttons the same way in training and acting). The comparison isolates **where** the mask is applied, not masking-vs-nothing.
- **Confounds:** legacy (pre-P1-ego) architecture; the exp-001 learning-rate predecessor in the lineage (3e-4→6e-4); and the greedy-only predecessor (exp-002). Labelled validation, legacy architecture — not the headline policy.
- **Collision caveat:** collision reductions under masking are partly **by construction** — illegal moves are crossed out before the policy chooses, so fewer collisions do not by themselves show learned collision avoidance.
- Context: even masked exp-004 hard_large completion was **13.3%** vs Baseline explorer **60.0%** (validation) — masking alone did not solve completion.
- Source: issue #22 Part C historical validation, restated in issue #23.

**Speaker notes:** This is the historical fall-back side slot (state (b)), kept separate from the headline evidence because masking sits outside the ADR-0002 / Part 2 contract. In plain words, masking means crossing out illegal buttons. Say the 36.3% → 63.1% rise only with its labels — validation split, legacy (pre-P1-ego) architecture, exp-001 learning-rate predecessor (3e-4→6e-4) and greedy-only predecessor — and stress that exp-002 → exp-003 isolates where the mask is applied (greedy-only vs consistent masking in rollouts + PPO updates), not masking-vs-nothing. Add the collision caveat verbatim from the slide: reductions are partly by construction. If challenged on fairness, use the masking-parity spoken answer on the future-work slide notes word for word.

---

## Slide 19 — Takeaways and reproducibility

**Takeaways**

- Built a complete, reproducible MAPPO-style PPO pipeline on the unchanged simulator: encoding, actor/critic, GAE/PPO, checkpoints, validation selection, held-out comparison, learned playback
- Training objective improves (reward/return up, entropy down, value loss down), and learned policies cut collisions strongly
- The legacy headline policies still trail the frontier baseline on held-out survivor detection overall and on coverage on the hard presets (`default` coverage is approximate parity); hard presets expose under-exploration and noisy checkpoint selection
- The campaign adds honest progress without changing the headline: P1 was accepted as the campaign candidate (validation `hard_large` detection 33.9% → 54.4%, coverage 41.6% → 57.8%, completion 0.0% → 8.9% vs P0) and P3 was accepted standalone, while P2, P4, P6, and the P1+P3 combo were rejected for the diagnosed reasons on Slide 11. P1's held-out test line stays second and labelled as a candidate — still below the baseline on test — and P1 does not replace the documented default
- Honest conclusion: Part 2 delivers the full learning/evaluation infrastructure, and the recorded evidence shows the legacy learned policy is not yet competitive with the baseline under the headline criteria; the campaign shows which single contract-clean change helped most

**Reproduce**

- `uv sync && uv run pytest`
- Benchmark: `uv run python scripts/benchmark_training.py --device cuda --results-dir results`
- Train (CUDA): `uv run python scripts/train.py --config configs/training_default.yaml --preset default --seed 0 --device cuda --results-dir results/train_default_seed_0`
- Evaluate: `uv run python scripts/run_final_evaluation.py --results-dir results --output-dir results/final_evaluation --device cpu --scenario-count 100`
- Playback: `uv run python scripts/run_learned_playback.py --checkpoint results/train_default_seed_0/checkpoint.pt --preset default --seed 10000`
- Campaign configs are committed under `configs/experiments/` (including `p1_ego.yaml` for the accepted candidate); the legacy headline commands above are unchanged. Campaign percentages are recorded in issues #22/#23 — see Slide 10 speaker notes
- Full commands, artifacts, RL primer, report, and ADRs: `README.md`, `docs/rl-primer.md`, `docs/part-2-report.md`, `docs/adr/0002-mappo-pytorch.md`

**Speaker notes:** Close by emphasizing that all parts of the Part 2 spec are implemented and reproducible on the documented hardware, while the recorded experiment gives a clear, honest baseline-vs-learned comparison: learning works at the optimization level and reduces collisions, but the hand-written explorer remains substantially better at finding survivors, especially on the harder presets. Then name the campaign honestly: P1 accepted candidate, P3 accepted standalone, four rejections with diagnosed reasons — and the legacy headline remains the headline.
