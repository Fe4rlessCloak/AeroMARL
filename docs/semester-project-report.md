# AeroMARL: cooperative drone search-and-rescue — simulator, Baseline explorer, and MAPPO learned policy

## Executive summary

Part 1 built the AeroMARL simulator and its hand-written Baseline explorer — the seeded world, the movement and sensing rules, and the five proposal measurements described in the Part 1 chapter below. Part 2, whose results this report presents, adds a learned cooperative search policy to that unchanged simulator: a parameter-sharing feedforward CNN actor trained with PPO and a centralized critic on the unchanged Part 1 simulator. One policy is trained per evaluation preset (`default`, `hard_medium`, `hard_large`) with three independent training seeds each (nine 300,000-environment-step runs on an NVIDIA GeForce RTX 4060 Ti 16 GB). Checkpoints are selected using only 30 validation scenarios (seeds 5000–5029), then the baseline explorer and all nine selected checkpoints are evaluated greedily on the same 100 test scenarios per preset (seeds 10000–10099). Those test scenarios were never used for training, tuning, or checkpoint selection; they were previously evaluated historically for earlier policies, and that historical use is disclosed here and wherever held-out figures appear below. They should not be described as pristine or never-before-seen.

A later contract-clean campaign (issues #22/#23, summarised in §3.3) then tried seven variants under the same rules. Its accepted candidate, **P1 ego** — which adds a 15×15 egocentric crop (a small square cut from the drone's own private memory, centred on the drone) to the actor — improved validation substantially, most clearly on `hard_large` (survivor detection 33.9% → 54.4%, coverage 41.6% → 57.8%, completion 0% → 8.9% against the P0 control). P1 is reported in this report as a labelled candidate, shown second in §5.5: it is **not the documented default** policy and has not been silently promoted to replace it. The legacy documented-default policy and its final-evaluation tables remain the **HEADLINE** held-out results in §5.

The main findings from the recorded held-out test evaluation are:

- **The legacy documented-default learned policies do not beat the Part 1 baseline explorer overall.** On `default` they essentially match baseline coverage (aggregate 0.799 vs baseline 0.797 — approximate parity, slightly higher for the learned aggregate) and trail slightly on held-out survivor detection (0.784 vs 0.797); on `hard_medium` and `hard_large` they trail the baseline on both detection and coverage, most sharply on the hard presets. P1's held-out test figures (§5.5, detection/coverage only) are closer, but still do not meet the headline criteria against the baseline explorer.
- **Learned policies collide far less** (aggregate collision frequency is roughly one-quarter of the baseline's on every preset), but lower collisions alone do not translate into better search performance; the policies also have higher redundant exploration and lower completion rates.
- **`default` is closest to parity.** Learned policies match baseline coverage (0.799 ± 0.007 vs 0.797 ± 0.151) and have slightly lower (better) mission efficiency on completed episodes (20.88 ± 0.38 vs 24.26 ± 12.54 steps), but lower detection (0.784 ± 0.056 vs 0.797 ± 0.340) and more excluded incomplete episodes (135/300 vs 32/100).
- **Hard presets expose severe failures.** `hard_medium` learned detection is 0.509 ± 0.089 vs 0.772 baseline, with 267/300 episodes excluded from mission efficiency. `hard_large` learned detection is 0.347 ± 0.063 vs 0.792; training seeds 0 and 1 completed **zero** and **one** of 100 held-out missions respectively, so seed 0's mission efficiency is `n/a` and the seed aggregate uses the two finite seed means only.
- **The large-map completion gap is the weakest result and is stated plainly.** On `hard_large`, the legacy headline policy completed only 3 of 300 held-out episodes (297/300 excluded from mission efficiency) versus the Baseline explorer's 53 of 100, and even P1's improved campaign validation completion on `hard_large` was 8.9% against a Baseline explorer validation target of 60.0%. Likely causes, examined in §6.3, are that the learned actor is reactive while the Baseline explorer plans a breadth-first-search route to the nearest frontier, and that checkpoint selection is detection-first while completion — finding *all* survivors — is not the selection criterion.
- **Training signals improve while held-out performance remains limited.** Rollout rewards and returns rise and the PPO-update entropy bonus falls, but validation curves are noisy, several checkpoints were selected on earlier spikes, and the learned policy remains behind the hand-written frontier explorer on the hard presets.

The rest of this report documents the method, protocol, evidence, learning curves, full comparison tables, success/failure analysis, and limitations. Exact reproduction commands are in [`README.md`](../README.md); benchmark and per-run details are in [`docs/part-2-training-runs.md`](part-2-training-runs.md); the full evaluation protocol and generated tables are in [`docs/part-2-evaluation.md`](part-2-evaluation.md). Generated result artifacts remain under the git-ignored `results/` directory.

## Part 1 — The world, the Baseline explorer, and the measurements

This chapter explains the foundation that everything else in this report stands on. Part 1 built a small simulated rescue world: a grid map with walls, a team of drones searching for hidden survivors, rules for how the drones see and remember, a hand-written search program (the **Baseline explorer**) that flies the drones without any learning, and five measurements for judging how well a search went. Part 2 then trained a learned policy inside exactly this world and changed none of its rules. Readers who only need the learning results can go straight to §1; readers who need to know what the drones could see, how the baseline planned its routes, or what the five numbers mean should read on. Plain words come first in each subsection, with the formal term glossed once where it first appears.

### The seeded map: walls, open cells, and one connected world

The world is a square grid of cells. Each cell is either **open** (free to fly over and to stand on) or a **wall** (blocked; a drone can never enter it). With the defaults in `configs/default.yaml` the map is 16×16 cells and walls cover about 15% of it (`wall_density` 0.15). Walls are placed as small random rectangular blocks, 1–3 cells wide and 1–3 cells tall, until the target wall count is reached.

Two guarantees make the map fair and reproducible. First, the map is **connected**: after walls are placed, the generator checks (by flood fill — spreading to neighbouring open cells until no new cell is reached) that every open cell can reach every other open cell moving up, down, left or right. If any open cell is cut off, the whole wall layout is discarded and regenerated. So no survivor or corner of the map is ever sealed away from the drones. Second, everything is driven by a single **seed** (a number that fixes all the randomness): the same seed always produces the same map, the same drone starting cells, and the same survivor cells. That is what lets two different policies be compared on identical missions, and what makes any single mission replayable. Drone starts are distinct open cells; survivors sit on distinct open cells outside every drone's starting view, so no mission is won before it begins. The map-building code is `src/aeromarl/env.py`; the settings live in `src/aeromarl/config.py` and `configs/default.yaml`.

### Drones and the five moves: moving together, and what counts as a collision

By default there are **3 drones**. On every step — think of one step as one heartbeat of the simulation — each drone picks exactly one of five moves: up, down, left, or right by one cell, or **stay** (the formal action set). All drones move at the same time, based on the positions at the start of that step; nobody moves first and then reacts. Staying put is always allowed and never counts against a drone.

A move can be **blocked**, and a blocked move is cancelled — the drone stays where it was — and counts as one **collision** for that drone (the formal rule: no two drones ever share a cell). A move is blocked when any of these holds:

- the target cell is outside the map (**out-of-map**) or is a wall;
- the target cell is occupied by another drone at the start of the step — even if that drone is itself about to move away;
- two or more drones pick the **same target** cell in the same step (a same-target conflict): all of them stay put and each counts one collision.

So collisions are not crashes in a physical sense; they are wasted moves, and the reward (below) charges −0.5 for each one. Because moves are simultaneous and the occupied-cell rule looks at the start of the step, two drones next to each other also cannot swap places or follow each other through a cell in one step.

### Seeing and remembering: the 7×7 window and each drone's private notebook

Each drone senses a small square neighbourhood around itself: with the default sensor radius of 3, a **7×7 window** (49 cells) centred on the drone, clipped where it would fall off the map edge. Inside its window a drone sees which cells are open or wall, any unfound survivor, and any other drone. Walls do **not** block this sensing — it is a simple proximity scanner that looks straight through walls; walls only block movement. If a survivor is inside any drone's window after a move, that survivor is **found**: counted once for the whole team and no longer shown as unfound.

Seeing is not the same as remembering, and here the two come apart in an important way. Each drone keeps its **private memory** — in plain words, its own notebook — recording, for every cell it has ever seen, whether that cell was open or wall, plus its own position. The notebook is updated from the drone's own sensor window at the start and after every step, and it is **never shared**: drone A cannot see drone B's notebook, and neither drone sees the true map. The simulator itself knows the true map, but only uses it to score episodes and draw playback pictures; it is never handed to a policy. Which means every policy in this project — the hand-written explorer below, and the learned policy in Part 2 — decides from one drone's view of the world plus that drone's own past views, and nothing else. That constraint is deliberate: it is what makes this a genuine multi-agent problem, where coordination has to emerge from what each drone can know alone (the formal term is **decentralised execution**).

### Survivors, covered ground, team reward, and how an episode ends

By default there are **3 survivors**, each stationary on an open cell. An open cell that has been inside at least one drone's sensor window at least once is a **covered cell**; coverage is simply the share of open cells covered so far. The starting windows already cover their cells at reset, but no reward is paid at reset — rewards only start once the drones move.

Every drone receives the **same team reward** each step (the formal term is a shared or team reward), built from four parts with the default weights:

| Event | Reward |
|---|---:|
| A survivor is found (first time only) | +10.0 |
| An open cell is covered for the first time | +0.1 |
| Each step taken | −0.01 |
| Each collision | −0.5 |

An **episode** (one mission) ends as soon as either all survivors have been found, or the step limit is reached — 200 steps by default — whichever comes first. Finding the last survivor exactly on the final allowed step still counts as a completed mission. These weights and rules are Part 1's, and Part 2 training used them unchanged, with no extra shaping added on top (§1.4).

### The Baseline explorer: walking to the nearest frontier, step by step

The Baseline explorer is a hand-written program, not a learned policy — it must be beatable, which is exactly why it makes a useful yardstick. Each drone runs its own copy independently, using only its own private memory and its own current sensor window; there is no sharing between drones, and the explorer is never given the true map.

The key idea is the **frontier**: an open cell that this drone has already seen, but which touches (shares an edge with) at least one cell this drone has not seen yet. In plain words, a frontier cell is the edge of the known world — a seen open square with at least one still-unseen neighbour. Mini-example: imagine a drone whose notebook shows open cells at (2, 2) and (2, 3), with (2, 4) still unseen. Then (2, 3) is a frontier cell, because it is seen and open, and its neighbour (2, 4) is unseen. Flying to (2, 3) will let the sensor reveal what lies beyond. On every step, each drone:

1. **Finds its frontier cells** from its own private memory, as just defined.
2. **Plans the shortest route** over cells it knows are open, from its current cell to any frontier cell. The route-finder is **breadth-first search (BFS)** — a systematic wave that explores outward ring by ring, so the first route it finds to a cell is guaranteed to be a shortest one. Only known-open cells are used; the drone never plans through walls or through cells it has not seen.
3. **Picks the nearest frontier.** If several frontier cells are equally close, the tie is broken by cell position in reading order — topmost first, then leftmost (**row-major tie-breaking**) — so the behaviour is deterministic and repeatable.
4. **Takes only the first step** of that planned route. Then it looks again: the new sensor window updates its notebook, and it re-plans from scratch. If no frontier exists, it stays. If its move is blocked by a collision, it simply stays that step and re-plans next step.

So the explorer repeatedly walks to the nearest edge of what it knows, which systematically sweeps the map. It is implemented in `src/aeromarl/baseline.py`, where the same planned-route function also draws the frontier-path overlay in playback (below), so what you see drawn is exactly what the explorer planned.

For reference, the baseline's recorded figures — reused unchanged in §§3.3 and 5 of this report — are: on the 30 validation scenarios per preset, detection / coverage / completion of 78.9% / 80.1% / 70.0% on `default`, 90.7% / 88.4% / 73.3% on `hard_medium`, and 78.9% / 75.9% / 60.0% on `hard_large`; and on the 100 held-out test scenarios per preset, the Baseline explorer rows of §5 (detection 0.797 on `default`, 0.772 on `hard_medium`, 0.792 on `hard_large`). Those are the numbers Part 2's learned policies are measured against in §5.

### The five measurements, in plain words

Every episode is scored with the same five measurements (`src/aeromarl/metrics.py`), then summarised across episodes as a mean with its spread (standard deviation), so a single lucky mission cannot masquerade as typical performance. Each one answers a different question:

| Measurement | Plain meaning | Formula | One-line example (illustrative) |
|---|---|---|---|
| Survivor detection rate | What share of the survivors did the team find? Higher is better. | found survivors ÷ total survivors | Finding 2 of 3 survivors gives 2/3 ≈ 0.667 |
| Exploration coverage | What share of the open map did the sensors ever cover? Higher is better. | covered open cells ÷ all open cells | Covering half the open cells gives 0.5 |
| Mission efficiency | How many steps did a *completed* mission take? Lower is better. | steps until all survivors found, completed episodes only | Finishing at step 40 contributes 40 |
| Redundant exploration | What share of all sensor looks repeated already-covered ground? Lower is better. | 1 − covered open cells ÷ total open-cell observations | 178 covered cells from 200 looks gives 1 − 178/200 = 0.11 |
| Collision frequency | How many collisions happened per episode? Lower is better. | total collisions in the episode | 7 collisions in one episode gives 7.0 for that episode |

Two reading rules matter. First, **mission efficiency counts only completed missions**: an episode that ends at the step limit with survivors still unfound is **excluded** from the efficiency average, and the count of excluded episodes is always reported alongside it. (An episode that finds its last survivor exactly on the step limit *is* completed and included.) Without that rule, a policy that rarely finishes could look "efficient" on the few missions it flukes. Second, redundant exploration counts every open-cell look across all drones and all moments, so standing still, retracing corridors, or several drones staring at the same new ground all push it up, while walls never count as looks at all. All five formulas are Part 1's and were reused unchanged for the Part 2 comparisons in §5.

### Running an episode and watching it: the runner, the GIF, and the one-command demo

An **episode runner** (`src/aeromarl/runner.py`) is the component that actually plays a mission: it resets the world with a seed, repeatedly asks the chosen policy for one action per drone, applies the simultaneous step, and records every transition — observations, actions, rewards, and summaries — into a single recorded episode. Metrics and playback are both computed from that recording afterwards, and they never need to re-run the world.

Playback renders a recording as an animated **GIF** (`src/aeromarl/render.py`) with no interactive window needed: walls, open cells, covered-cell highlights, each drone in its own colour with a short trail, unfound survivors faint for the viewer, found survivors clearly marked, a legend, and a step counter. On top of that, each frame draws the **frontier-path overlay**: every drone's currently planned route to its nearest frontier, recalculated from that frame's recorded observations using the same BFS and tie-breaking as the explorer itself, shown as a dashed line in the drone's colour ending in a target marker. The overlay is the quickest way to see the explorer's strategy — watch the dashed routes aim at the edge of each drone's known world, and re-aim after every step.

The whole Part 1 loop runs from one command, from the repository root:

```bash
uv run python scripts/run_demo.py
```

This runs one seeded baseline episode with the `configs/default.yaml` defaults (seed 0 when no seed is configured), prints the five measurements, and writes a playback GIF plus a matching metrics JSON under `results/`. Generated files under `results/` are git-ignored, so the demo is described here by its command and outputs rather than by citing any generated file as a repository artifact. Any setting can be overridden for one run, for example `uv run python scripts/run_demo.py --seed 7 --size 20 --steps 150`; §8 of this report and the README give the full reproduction commands.

### Settings, tooling, and tests: why these results can be trusted to repeat

None of the numbers above depend on settings hidden in code. Every tunable lives in `configs/default.yaml` — map size 16, wall density 0.15, 3 drones, 3 survivors, sensor radius 3 (the 7×7 window), step limit 200, and the four reward weights (+10.0, +0.1, −0.01, −0.5) — and any of them can be overridden for a single run from the command line (for example `--drones 4`), with the command-line value winning for that run only. A run therefore always states the exact world it flew in.

Tooling is deliberately boring: the project is managed with **uv** (`uv sync` creates the environment from the locked dependency file; `uv run ...` runs anything). The test suite (`uv run pytest`) covers the Part 1 rules directly — same-seed reproducibility and map connectedness, distinct placements, sensor clipping at edges, each collision case (wall or out-of-map, occupied target, same-target conflict, and stay-never-collides), covered-once and found-once bookkeeping, episode ending, baseline legality and reproducibility, hand-checkable metric values, GIF production, and config overrides. In other words, the rules in this chapter are not just described; they are pinned down by checks that fail loudly if the world ever drifts from them. Part 2's sections below reuse this same harness, so baseline and learned policies are always scored by identical rules on identical seeds.

**Bridge to Part 2.** Part 2 keeps all of this — the seeded connected map, the simultaneous movement and collision rules, the 7×7 sensing with private per-drone memory and no sharing, the survivors, covered cells, team reward, episode end, the runner, the GIF playback, and the five measurements — completely unchanged, and asks a single question on top of it: can a *learned* policy, trained by reinforcement learning to maximise the same team reward, match the hand-written Baseline explorer that plans BFS routes to the nearest frontier? The rest of this report answers that question; §1 begins with the learning method.

## 1. Method

### 1.1 Algorithm and design choices

- **Algorithm:** MAPPO-style **parameter-sharing PPO** with a **centralized critic** (one shared policy per preset, no recurrent layers, no action masking in these recorded runs and by default, no reward shaping) for both the legacy headline policy and every contract-clean campaign variant in §3.3. An accessible explanation is in [`docs/rl-primer.md`](rl-primer.md); the architecture decision records are [`docs/adr/0002-mappo-pytorch.md`](adr/0002-mappo-pytorch.md) and [`docs/adr/0003-legal-move-masking.md`](adr/0003-legal-move-masking.md).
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

This network description is the **legacy documented-default (HEADLINE)** policy. The accepted campaign candidate P1 (`configs/experiments/p1_ego.yaml`) keeps it and adds one extra actor branch: a 15×15 egocentric crop — a small square centred on the drone, cut from that drone's private memory (its own notebook of walls and open cells it has seen) — encoded separately and concatenated into the same action head. Campaign runs also used a learning rate of 0.0006 rather than the legacy headline 0.0003 (§2.1, §3.3).

### 1.4 Reward and truncation handling

Training uses the raw Part 1 **team reward** unchanged and creditable identically to every drone: `+10.0` per survivor found, `+0.1` per newly covered open cell, `−0.01` per step, `−0.5` per collision. GAE computes one shared advantage sequence per environment timestep and broadcasts it to all drone actions; per-drone log-probabilities (and entropies recomputed for the stored actions during the PPO update) remain separate. Episode endings distinguish:

- **termination** (all survivors found): value bootstrap zeroed;
- **truncation** (step limit reached with survivors remaining): critic value bootstrap retained, while advantage continuation is cut at the episode boundary.

This avoids corrupting value targets for long unsuccessful episodes that stop only because the mission budget ran out.

### 1.5 Checkpoint selection (detection-first)

Checkpoint selection is lexicographic and detection-first: among the periodic validation checks, the reported checkpoint is the one with the highest validation **survivor detection rate**; ties are broken by exploration **coverage**, then by lower (better) **mission efficiency**, then by earlier environment step. Completion — finding *all* survivors in an episode — is not itself a selection criterion. Selection uses validation scenarios only (§4), never test scenarios. This ordering matters for the large-map completion gap discussed in §6.3.

## 2. Training configuration, hardware, and throughput

### 2.1 Recorded training configuration

Committed in `configs/training_default.yaml` and matching `TrainingConfig` defaults. This is the legacy documented-default (HEADLINE) configuration; the contract-clean campaign in §3.3 used `configs/experiments/*.yaml` at a learning rate of 0.0006 with one variant change at a time:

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

All nine runs completed with exit code 0 from training code commit `2ac62f6408481c91c3f09dbfe17da2bb4ec30c83` (`2ac62f6`) on `cuda:0`, with 300,000 environment steps, 586 PPO updates, 16 validation checks, finite logs, and valid checkpoints. The summary is recorded in `results/training_runs_summary.json` and `docs/part-2-training-runs.md`. These nine runs are the legacy documented-default (HEADLINE) runs at a learning rate of 0.0003; their selected-checkpoint means below (for example `hard_large` detection 0.341) are **not** the P0 campaign control numbers in §3.3 (0.339 at a learning rate of 0.0006) and must not be conflated with them.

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

### 3.3 Contract-clean campaign (issues #22/#23): what was tried, what worked, what failed

After the legacy headline runs, a contract-clean campaign (issues #22/#23) tested seven variants under the same Part 2 rules — feedforward actor, no action masking in that campaign, no reward shaping, unchanged Part 1 simulator — changing essentially one thing at a time against the **P0 control** (the legacy actor at a learning rate of 0.0006). Each variant was trained for three training seeds (0, 1, 2) per evaluation preset for 300,000 environment steps, and compared on 30 validation scenarios per preset (validation seeds 5000–5029; greedy actions). In plain words: P1 gives the actor an extra centred close-up of its own private memory; P2 adds learned per-direction action scoring on top of P1; P3 turns on advantage normalization and separate gradient clipping; P4 lengthens the GAE horizon (discount 0.995, GAE lambda 0.975); P6 gives the centralized critic explicit remaining-search summaries; and P1+P3 stacks P1 and P3 on top of each other. A P5 longer-rollouts variant exists as a config only (`configs/experiments/p5_rollout.yaml`) and was skipped under the campaign's conditional plan, so it has no results row below.

> **Source flag, stated plainly:** every campaign percentage in the table below is sourced to the recorded campaign outcome in **issue #23** (verdicts corroborated by the closing comment on **issue #22**). These are issue-only figures: no campaign aggregate file for them is committed in this repository, so a reader cannot recompute them from committed artifacts alone (§8). The committed configs (`configs/experiments/{p0_control,p1_ego,p2_ego_directional,p3_advnorm,p4_gae,p6_critic_summary,p13_ego_advnorm}.yaml`) and aggregator (`scripts/aggregate_campaign.py`) are the means to regenerate them.

For context, the Baseline explorer validation targets on the same 30 validation scenarios per preset are detection/coverage/completion of 78.9%/80.1%/70.0% (`default`), 90.7%/88.4%/73.3% (`hard_medium`), and 78.9%/75.9%/60.0% (`hard_large`). Part F is the acceptance protocol from issue #22: the deficit is the weighted shortfall against the Baseline explorer validation targets, and the safeguards are per-preset drop limits.

| Variant | `default` detection / coverage / completion % | `hard_medium` detection / coverage / completion % | `hard_large` detection / coverage / completion % | Part F verdict and reason |
|---|---|---|---|---|
| **P0 control** (legacy actor, lr 6e-4) | 75.6 / 79.0 / 52.2 | 67.8 / 72.1 / 26.7 | 33.9 / 41.6 / 0.0 | Incumbent; reproduces exp-001 exactly (#23) |
| **P1 ego** (15×15 egocentric crop) | 81.5 / 82.1 / 58.9 | 76.7 / 77.2 / 37.8 | 54.4 / 57.8 / 8.9 | **Accepted** vs P0 (worst-preset deficit .476 → .322, #23) |
| **P3 adv-norm + separate clipping** (legacy actor) | 73.3 / 79.3 / 47.8 | 72.2 / 74.7 / 25.6 | 46.1 / 52.1 / 1.1 | **Accepted standalone** vs P0 (deficit .397, #23) |
| **P2 ego+directional** | 83.0 / 86.5 / 65.6 | 54.4 / 64.8 / 16.7 | 31.3 / 39.6 / 1.1 | **Rejected — oscillation:** 88.8% two-step reversals, coverage frozen at .400 from ≤25% of the budget — the drone keeps going back and forth instead of staying with one route (#23). Note its `default` numbers are the best of any variant; the rejection is on the hard presets |
| **P4 GAE 0.995/0.975** | 58.9 / 74.7 / 24.4 | 59.8 / 67.6 / 16.7 | 27.6 / 37.1 / 0.0 | **Rejected — worse everywhere** (#23) |
| **P6 critic summaries** | 77.4 / 80.1 / 53.3 | 62.2 / 68.2 / 22.2 | 41.3 / 46.7 / 3.3 | **Rejected — hard_medium safeguard breach** (#23) |
| **P1+P3 combo** | 80.0 / 80.6 / 62.2 | 78.4 / 80.7 / 36.7 | 60.0 / 66.8 / 2.2 | **Rejected vs P1 — completion-safeguard breach:** better detection/coverage and deficit (.301 vs P1's .322), but `hard_large` completion fell 8.9% → 2.2%, breaching the 5-point safeguard (#23) |

Reading the table honestly:

- **P1 is the accepted campaign candidate.** On `hard_large` validation it lifts detection 33.9% → 54.4%, coverage 41.6% → 57.8%, and completion 0.0% → 8.9% over P0. It is not the documented default (§5), and its own held-out test figures are reported second, labelled, in §5.5.
- **P3 helps on its own but not stacked.** P3 was accepted standalone against P0, yet the P1+P3 combination was rejected against P1 because `hard_large` completion dropped from 8.9% to 2.2% — detection and coverage improved while finishing whole missions got worse.
- **The large-map completion gap remains large for every variant.** Even the best `hard_large` completion in the table (P1, 8.9%) is far below the Baseline explorer validation target of 60.0%. §6.3 states this gap plainly with its likely causes: a reactive learned policy versus a planning Baseline explorer, and detection-first checkpoint selection that does not reward completing missions.
- **Rejections are findings, not omissions.** P2's diagnosed oscillation (88.8% two-step reversals), P4 being worse everywhere, and P6's `hard_medium` safeguard breach are the recorded reasons each variant was rejected (#23); §10 turns the P2 symptom into a future-work direction (cheap memory inputs).

## 4. Held-out evaluation protocol

- **Methods:** the Part 1 Baseline explorer and all nine legacy validation-selected checkpoints (3 presets × training seeds 0, 1, 2) for the HEADLINE tables; the accepted campaign candidate P1 was additionally evaluated on the same test scenarios and is reported second, labelled, in §5.5.
- **Test scenarios:** test seeds `10000–10099`, exactly 100 scenarios per preset per method; baseline and learned methods run on identical seeds. **Disclosure:** these test scenarios were never used for training, tuning, or checkpoint selection; they were previously evaluated historically for earlier policies, and that historical use is disclosed here, in the executive summary, and wherever held-out figures appear. They are not pristine or never-before-seen in the strong sense, and this report does not claim otherwise.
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

**Headline integrity:** the main tables in this section (§§5.1–5.4) are the **legacy documented-default policy — HEADLINE** results (`configs/training_default.yaml`, learning rate 0.0003). They are labelled "Legacy learned" below so they cannot be mistaken for the campaign candidate. The accepted campaign candidate **P1 ego** is reported **second, in §5.5, labelled as a candidate**: P1 is not the documented default, and adopting it as the default would be a separate maintainer decision. **Test-split disclosure:** the 100 test scenarios per preset (seeds 10000–10099) were never used for training, tuning, or checkpoint selection; they were previously evaluated historically for earlier policies, as disclosed in §4 — including for the P1 figures in §5.5.

The headline tables below reproduce the recorded `results/final_evaluation/comparison_table.md` numbers (also in [`docs/part-2-evaluation.md`](part-2-evaluation.md)). Test seeds are 10000–10099.

### 5.1 Preset `default` — legacy documented-default (HEADLINE) (16×16, wall density 0.15, 3 drones, 3 survivors, sensor radius 3, step limit 200)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Exploration coverage | Mission efficiency (steps) | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 32/100 | 0.797 ± 0.340 | 0.797 ± 0.151 | 24.26 ± 12.54 | 0.938 ± 0.057 | 195.46 ± 258.64 |
| Legacy learned seed 0 | 100 | 49/100 | 0.743 ± 0.316 | 0.790 ± 0.119 | 20.45 ± 14.53 | 0.945 ± 0.060 | 55.66 ± 118.58 |
| Legacy learned seed 1 | 100 | 57/100 | 0.747 ± 0.254 | 0.801 ± 0.119 | 21.37 ± 15.22 | 0.952 ± 0.059 | 33.05 ± 72.93 |
| Legacy learned seed 2 | 100 | 29/100 | 0.863 ± 0.236 | 0.807 ± 0.120 | 20.83 ± 13.24 | 0.925 ± 0.065 | 45.45 ± 110.54 |
| Legacy learned (mean ± std across training seeds) | 300 | 135/300 | 0.784 ± 0.056 | 0.799 ± 0.007 | 20.88 ± 0.38 | 0.941 ± 0.011 | 44.72 ± 9.24 |

### 5.2 Preset `hard_medium` — legacy documented-default (HEADLINE) (20×20, wall density 0.15, 4 drones, 5 survivors, sensor radius 2, step limit 100)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Exploration coverage | Mission efficiency (steps) | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 44/100 | 0.772 ± 0.305 | 0.755 ± 0.180 | 59.86 ± 24.90 | 0.949 ± 0.037 | 175.48 ± 132.91 |
| Legacy learned seed 0 | 100 | 97/100 | 0.384 ± 0.269 | 0.524 ± 0.145 | 24.00 ± 7.26 | 0.976 ± 0.016 | 70.11 ± 88.18 |
| Legacy learned seed 1 | 100 | 85/100 | 0.562 ± 0.287 | 0.621 ± 0.163 | 34.93 ± 18.18 | 0.962 ± 0.041 | 22.68 ± 47.39 |
| Legacy learned seed 2 | 100 | 85/100 | 0.582 ± 0.286 | 0.628 ± 0.142 | 28.80 ± 19.57 | 0.959 ± 0.041 | 30.46 ± 46.93 |
| Legacy learned (mean ± std across training seeds) | 300 | 267/300 | 0.509 ± 0.089 | 0.591 ± 0.048 | 29.24 ± 4.47 | 0.966 ± 0.008 | 41.08 ± 20.77 |

### 5.3 Preset `hard_large` — legacy documented-default (HEADLINE) (24×24, wall density 0.20, 4 drones, 6 survivors, sensor radius 2, step limit 150)

| Method | Episodes | Excluded (mission efficiency) | Survivor detection rate | Exploration coverage | Mission efficiency (steps) | Redundant exploration | Collision frequency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline explorer | 100 | 47/100 | 0.792 ± 0.275 | 0.773 ± 0.190 | 98.66 ± 32.78 | 0.956 ± 0.029 | 283.01 ± 188.69 |
| Legacy learned seed 0 | 100 | 100/100 | 0.288 ± 0.218 | 0.385 ± 0.113 | `n/a` | 0.986 ± 0.004 | 82.34 ± 112.22 |
| Legacy learned seed 1 | 100 | 99/100 | 0.318 ± 0.240 | 0.411 ± 0.129 | 10.00 ± 0.00 | 0.983 ± 0.019 | 27.66 ± 59.28 |
| Legacy learned seed 2 | 100 | 98/100 | 0.435 ± 0.264 | 0.520 ± 0.138 | 67.50 ± 0.50 | 0.979 ± 0.008 | 93.39 ± 107.30 |
| Legacy learned (mean ± std across training seeds) | 300 | 297/300 | 0.347 ± 0.063 | 0.439 ± 0.058 | 38.75 ± 28.75 | 0.982 ± 0.003 | 67.80 ± 28.74 |

For `hard_large` mission efficiency, seed 0 has no completed test episode (`100/100` excluded, per-seed mean `n/a`); seed 1 has one completed episode and seed 2 has two, so the seed aggregate uses only those two finite seed means (`finite_training_seed_count = 2` in `seed_variability.csv`). Treat 38.75 ± 28.75 and the low per-seed efficiencies as conditional on extremely rare completions, not directly comparable to baseline's 53 completions.

### 5.4 Training-seed variability summary (legacy documented-default — HEADLINE)

From `results/final_evaluation/seed_variability.csv` (per-seed means across 100 test episodes; aggregate over finite seeds). "Learned" in this table means the legacy documented-default policy only:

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

### 5.5 P1 held-out test — second, labelled candidate (not the documented default)

P1 ego, the accepted campaign candidate from §3.3, was also evaluated on the held-out test scenarios (100 scenarios per preset). It is shown **second** here, after the legacy HEADLINE tables, and labelled as a candidate: **P1 is not the documented default** policy. **Disclosure for these figures:** the test scenarios were never used for training, tuning, or checkpoint selection; they were previously evaluated historically for earlier policies (§4), and that historical use applies to this P1 evaluation too.

| Preset | P1 survivor detection rate | P1 exploration coverage |
|---|---:|---:|
| `default` | .791 | .803 |
| `hard_medium` | .772 | .771 |
| `hard_large` | .538 | .592 |

Flags that must travel with this table:

- **Detection/coverage only.** Issue #23 publishes no P1 test completion, mission efficiency, collision frequency, or per-seed figures, so **no completion value is reported for P1 on the test split in this report and none has been invented**. Where a P1 completion figure exists in this report it is the *validation* figure in §3.3 (for example `hard_large` 8.9%), which is a different split.
- **Still below the Baseline explorer overall.** Against the legacy Baseline explorer test rows in §§5.1–5.3, P1 detection/coverage are at or slightly above baseline on `default` coverage (.803 vs .797) and `hard_medium` (.772/.771 vs .772/.755), slightly below on `default` detection (.791 vs .797), and well below on `hard_large` (.538 vs .792 detection; .592 vs .773 coverage). Issue #23 records that the headline criteria were not met. On `hard_large` detection the gap is −25.4 points (.792 − .538); #23 also states a −47.3-point completion gap on `hard_large`, reported here only as #23's stated gap because #23 does not publish P1's own test completion figure (§8 on sourcing).
- **Source:** issue #23 (corroborated by the closing comment on issue #22); issue-only figures with no committed P1 final-evaluation artifact in this repository (§8).

## 6. Success and failure-case analysis

Sections 6.1–6.2 describe the legacy documented-default (HEADLINE) policy unless a campaign variant is named; campaign-variant evidence is in §3.3 and §6.3.

### 6.1 What the learned policies do well

- **Collision avoidance:** learned policies have much lower collision frequency than the baseline on every preset (for example `default` 44.7 vs 195.5; `hard_medium` 41.1 vs 175.5; `hard_large` 67.8 vs 283.0). The shared actor learns to avoid repeated wall/off-map and drone-to-drone collisions.
- **`default` competitiveness:** `default` seed 2 achieved 0.863 ± 0.236 detection and 0.807 coverage with only 29/100 excluded episodes, slightly above baseline detection (0.797) and with 71 completed missions vs baseline's 68. Aggregate `default` coverage matches baseline (0.799 vs 0.797), and mission efficiency on completed episodes is slightly lower/better (20.88 vs 24.26 steps), though on a different conditional subset (135 vs 32 excluded). Learned policies complete some `default` missions the baseline misses — for example test seed 10003: baseline finds 2/3, all three learned seeds find 3/3 in 19, 13, and 23 steps; seed 10037: baseline finds 0/3, all three learned seeds find 3/3 in 26, 43, and 13 steps.
- **Occasional hard-preset wins:** learned policies can complete difficult episodes. In `hard_medium`, test seed 10058 baseline finds 3/5 while learned seeds 1 and 2 find 5/5 in 13 steps; seed 10011 baseline finds 4/5 while seeds 0 and 2 find 5/5. In `hard_large`, seed 2 completes test seeds 10048 (68 steps, 3 collisions, coverage 0.703) and 10074 (67 steps, 33 collisions, coverage 0.742); seed 1 completes seed 10071 in 10 steps.

### 6.2 Where and how the learned policies fail

- **Baseline remains stronger on the task objective.** Baseline detection is slightly higher on `default` (0.797 vs learned aggregate 0.784), while `default` coverage is essentially at parity (baseline 0.797 vs learned aggregate 0.799, slightly higher for learned); on `hard_medium` and `hard_large`, baseline detection and coverage are much higher. Incomplete learned episodes run to the step limit with high redundant exploration (aggregate 0.941–0.982: most sensor looks repeat already-covered cells) and incomplete coverage (per-seed means span 0.385–0.807). For example, in hard presets complete-mission counts are baseline 56/100 vs learned 3, 15, 15 per seed on `hard_medium`, and baseline 53/100 vs learned 0, 1, 2 per seed on `hard_large`. There is no `hard_large` test seed where a learned policy completed a mission that the baseline missed. Conversely, many seeds where baseline completes all survivors and all learned seeds fail are easy to find (for example `default` seed 10030: baseline 3/3; learned seeds 2/3, 2/3, 1/3; `hard_medium` seed 10005: baseline 5/5; learned seeds 1/5, 1/5, 2/5; `hard_large` seed 10001: baseline 6/6; learned seeds 3/6, 0/6, 1/6).
- **Low collisions can reflect under-exploration, not good coordination.** For example `hard_large` learned seed 1 has only 27.66 ± 59.28 collisions, but also only 0.318 detection, 0.411 coverage, and one completed mission; `default` seed 1 collides only 33.05 times per episode vs 195.46 baseline but has lower detection (0.747 vs 0.797) and more excluded episodes (57/100 vs 32/100). The reward penalizes collisions and every step, so a policy that moves less aggressively can look "safe" while searching poorly. The metrics do not let us attribute collision reduction solely to coordination.
- **Severe weak seeds:** `hard_medium` seed 0 (97/100 excluded, detection 0.384, coverage 0.524) and `hard_large` seeds 0/1 (100/100 and 99/100 excluded, detection 0.288/0.318) failed to learn reliable search within 300,000 steps. `hard_medium` seed 0's selected checkpoint was an early validation spike at 120,320 steps; after that validation dropped to 0.327 at 300,000. `hard_large` seed 0 similarly selected step 120,320 and fell to 0.233 by 300,000. This is a combination of weak optimization/limited budget on harder maps and noisy validation selection; the held-out evaluation exposes that the selected spikes did not generalize.
- **Early validation collapse / passive phases:** logs show checks where detection is 0 and collisions are 0 with flat coverage (for example `default` seed 1 at 20,480–60,416 steps; `hard_medium` seed 1 at 20,480–40,448 steps; `hard_large` seed 1/2 early steps). This pattern is consistent with the policy temporarily preferring staying/very cautious movement to avoid the −0.5 collision penalty and −0.01 step cost rather than exploring for uncertain future +10 survivor rewards. Later training recovered in several of these runs, but not all runs fully escaped weak behaviour.

### 6.3 The large-map completion gap, stated plainly

The weakest result in this project is completion on the large map (`hard_large`): finishing a mission means finding *all* survivors before the step limit, and the learned policies rarely finish there.

- **Legacy headline (held-out test, §5.3):** the legacy learned policy completed 3 of 300 episodes across its three training seeds (297/300 excluded from mission efficiency — i.e. a derived 1.0% completion, derived from the excluded counts), versus the Baseline explorer completing 53 of 100 (47/100 excluded; derived 53%). No `hard_large` test seed exists where a legacy learned policy completed a mission the Baseline explorer missed (§6.2).
- **Campaign validation (§3.3):** `hard_large` completion was 0.0% for P0 control, 8.9% for the accepted candidate P1, 1.1% for P3 standalone, and 2.2% for the rejected P1+P3 combination — all far below the Baseline explorer validation target of 60.0%. P1's held-out test completion figure is not published in #23 and is not reported here (§5.5); the gap is real on validation numbers alone.
- **Likely cause 1 — a reactive policy versus a planning explorer.** In plain words, the learned actor is reactive: at each step it looks at its current sensor window and its private memory snapshot and picks the next move, without working out a multi-step route. The Baseline explorer instead plans: it runs a breadth-first search over the cells that drone knows are open in its private memory, finds the nearest frontier (a seen open cell next to a cell that drone has not seen yet), and takes the first step of that planned path. On a small map a reactive rule can get by; on the large map, with longer routes and more chances to revisit covered cells, the reactive policy wastes steps — the campaign's P2 diagnostics (88.8% two-step reversals, §3.3) are the extreme version of the same symptom — and the episode ends at the step limit with survivors still unfound.
- **Likely cause 2 — detection-first checkpoint selection.** Checkpoints are chosen detection-first (§1.5): survivor detection rate first, coverage second, mission efficiency third, and completion not at all. A checkpoint can therefore be selected for finding a larger share of survivors on average while rarely finishing a whole mission. The campaign shows this directly: for P1+P3, #23 records that the selected `hard_large` checkpoints completed 2/90 validation missions versus 6/90 for the same runs' final checkpoints, and the combination was rejected precisely because its `hard_large` completion fell to 2.2% despite better detection and coverage (§3.3). Selecting for detection/coverage first is a defensible rule, but on `hard_large` it is misaligned with completion.

These are likely contributors, not proven isolated causes: no ablation in the headline runs or the campaign separates planning, memory, and selection effects (§7, item 1). What is not in doubt is the gap itself, on test numbers for the legacy policy and on validation numbers for every campaign variant.

## 7. Limitations and threats to validity

1. **Learned policies trail the baseline on the main task metrics.** For the legacy documented-default (HEADLINE) policy the comparison is honest and negative on held-out detection on all presets and on coverage on `hard_medium`/`hard_large` (coverage on `default` is at approximate parity: learned aggregate 0.799 vs baseline 0.797). The accepted campaign candidate P1 improves validation substantially (§3.3) and its held-out detection/coverage are closer (§5.5), but issue #23 records that the headline criteria were still not met against the Baseline explorer, most sharply on `hard_large`. The hand-written frontier explorer has exact breadth-first path planning over its private memory, whereas the learned feedforward actor has no recurrence, communication, or explicit planning; no ablation isolates which limitation dominates (§6.3 names the likely contributors).
2. **Only three training seeds.** Population std across three seeds is a coarse variability estimate, especially when one seed is an outlier (e.g., `hard_medium` seed 0, `default` seed 2). More seeds would be needed to estimate seed variability reliably.
3. **Validation selection noise.** Each validation check uses only 30 scenarios, and the reported checkpoint is the lexicographically best of 16 checks. Early spikes can be selected and fail to generalize (e.g., `hard_medium` seed 0 and `hard_large` seed 0); validation means likely overstate expected performance. Test scenarios were not used for selection, so held-out estimates remain valid for the selected checkpoints, but they evaluate a noisy selection procedure. The selection rule is also detection-first (§1.5): completion is not a selection criterion, which §6.3 identifies as a likely contributor to the `hard_large` completion gap.
4. **Mission efficiency is conditional and can be misleading across methods.** It averages only episodes where all survivors were found, so methods with fewer completions have a different, highly selected subset. For `hard_medium` learned mission efficiency looks lower/better than baseline (29.24 vs 59.86) despite far fewer completions (learned 33/300 episodes, 11%, vs baseline 56/100 episodes, 56%); for `hard_large`, only 3 learned episodes completed across 300, seed 0 has `n/a`, and the seed aggregate uses only finite seeds 1 and 2. Excluded counts must be read with efficiency.
5. **Finite test sample and high episode variance.** 100 test scenarios per preset per method still show large per-episode standard deviations (e.g., `default` baseline detection std 0.340), and per-seed results vary substantially. No statistical significance tests were performed; these are descriptive summaries.
6. **Test-split hygiene, with historical use disclosed.** Test scenarios were never used for training, tuning, or checkpoint selection. They were previously evaluated historically for earlier policies — including the P1 held-out evaluation in §5.5 — so they are not pristine or never-before-seen, and this report repeats that disclosure wherever held-out figures appear (§4, §5). Separately, a contract-clean architecture and hyperparameter campaign *was* attempted after the legacy runs (issues #22/#23: P0–P6 and P1+P3, §3.3), accepting P1 and P3 standalone and rejecting the rest with recorded reasons. What that campaign did not attempt stayed outside the contract: reward shaping, recurrent actors, and action masking were excluded by the Part 2 rules for both the headline policy and the campaign (legal-move masking has since been permitted only as the opt-in, default-off variant under ADR-0003; see §1.1).
7. **Fixed 300,000-step budget is throughput-driven, not convergence-driven.** Validation curves were still fluctuating or improving at 300,000 for several runs, and harder presets remained weak. The campaign in §3.3 also used 300,000 steps per run. A longer budget, more environments, or different hyperparameters might improve results; a longer-budget study is listed as within-rules future work in §10, and the budget remains configurable.
8. **Design scope limits.** One policy per preset (no cross-preset generalist), no inter-drone communication or shared memory, no line-of-sight, no recurrent policy (private memory only encodes observed cells; P1's egocentric crop in §3.3 is still a feedforward snapshot, not a memory of *when* cells were visited), no action masking in these recorded runs and by default (opt-in masked variant only, per [`docs/adr/0003-legal-move-masking.md`](adr/0003-legal-move-masking.md)), no IPPO/other algorithm comparison. Results apply only to this simulator and evaluation protocol. The out-of-contract slot reserved in §9 is not part of these results.
9. **Hardware/device scope.** Full training measurements come from one RTX 4060 Ti 16 GB host (`torch 2.16.0+cu132`); timings would differ on other GPUs/CPU. Final evaluation was run deterministically on CPU; greedy argmax actions are documented device-agnostic but no cross-device numerical differences were measured in the recorded artifacts.
10. **Recorded artifact paths.** Recorded docs from earlier tickets contain absolute paths under the planning repository's `results/` directory; the README and report use relative `results/...` paths from the repository root. Generated result artifacts (checkpoints, logs, plots, GIFs) remain git-ignored under `results/`.
11. **Campaign figures are issue-only.** The campaign percentages in §3.3 and the P1 held-out test figures in §5.5 are sourced to recorded issues #22/#23 and cannot be recomputed from committed artifacts in this repository (§8). Variant verdicts and diagnoses (for example P2's oscillation) rest on the same recorded issues. This is a provenance limit, stated plainly rather than hidden: the configs and aggregation scripts needed to regenerate the campaign are committed, the aggregate outputs are not.

## 8. Reproducibility and deliverables map

- **Reproduction commands:** [`README.md`](../README.md) — setup, hardware, benchmark, all nine training runs, final evaluation, baseline/learned playback, tests.
- **Benchmark and actual training runs:** [`docs/part-2-training-runs.md`](part-2-training-runs.md), `results/training_benchmark.json`, `results/training_runs_summary.json`, `results/train_<preset>_seed_<seed>/`.
- **Evaluation protocol and generated tables:** [`docs/part-2-evaluation.md`](part-2-evaluation.md), `results/final_evaluation/comparison_table.md`, `comparison_table.csv`, `seed_variability.csv`, `per_training_seed_summary.csv`, `per_preset/`, `plots/`.
- **Contract-clean campaign (issues #22/#23):** configs in `configs/experiments/{p0_control,p1_ego,p2_ego_directional,p3_advnorm,p4_gae,p5_rollout,p6_critic_summary,p13_ego_advnorm}.yaml` (P1's single change from P0 is `actor_architecture: legacy → ego` at a learning rate of 0.0006); aggregation and diagnostics in `scripts/aggregate_campaign.py` and `scripts/diagnose_validation.py`; held-out evaluation via `scripts/run_final_evaluation.py`. **Campaign-number sourcing, stated plainly:** the percentages in §3.3 and the P1 held-out test figures in §5.5 come from the recorded campaign outcome in issue #23, with verdicts corroborated by the closing comment on issue #22 — issue-only figures, not from a committed campaign aggregate or P1 final-evaluation summary (none is committed in this repository; generated `results/` artifacts are git-ignored). A reader can therefore trace every campaign number to a recorded issue and can regenerate the campaign from the committed configs and scripts, but cannot recompute the recorded percentages from committed artifacts alone.
- **This report:** `docs/semester-project-report.md`, mirrored as `docs/semester-project-report.docx` in the maintainer-supplied template format (COMSATS cover page, then the same sections, tables, and numbers as this markdown).
- **RL primer:** [`docs/rl-primer.md`](rl-primer.md).
- **Slides:** [`docs/viva-presentation-slides.md`](viva-presentation-slides.md).
- **ADRs:** [`docs/adr/0001-custom-simulator-and-uv.md`](adr/0001-custom-simulator-and-uv.md), [`docs/adr/0002-mappo-pytorch.md`](adr/0002-mappo-pytorch.md) (superseded in part by ADR-0003), [`docs/adr/0003-legal-move-masking.md`](adr/0003-legal-move-masking.md).
- **Verification:** `uv run pytest` passes the Part 1 and Part 2 test suites without requiring a GPU.

## 9. Side experiment (out of contract) — historical fallback

> **Out-of-contract label:** **Out-of-contract side experiment — outside the ADR-0002 / Part 2 spec contract (no action masking allowed there); side experiment only, not a headline result.** Nothing in this section is a headline result, and no headline figure in this report depends on it. This section reports the historical fallback (state (b) chosen for ticket #33) in place of the masked-campaign results, which have not run before the freeze. After that freeze, spec #25 / ADR-0003 (2026-12-27) superseded ADR-0002's "no action masking" clause in part, permitting legal-move masking only as an opt-in, default-off variant; the later masked-campaign numbers are in [`docs/issue25-masked-campaign-results.md`](issue25-masked-campaign-results.md) and do not change the headline results in this report.

- **Validation split, legacy architecture:** hard_large survivor detection: exp-002 **36.3% → exp-003 63.1% (+26.8 pts)**.
- exp-002 = greedy-only masking (crossing out illegal buttons only when acting); exp-003 = consistent masking in rollouts + PPO updates (crossing out illegal buttons the same way in training and acting). The comparison isolates **where** the mask is applied, not masking-vs-nothing.
- **Confounds:** legacy (pre-P1-ego) architecture; the exp-001 learning-rate predecessor in the lineage (3e-4→6e-4); and the greedy-only predecessor (exp-002). Labelled validation, legacy architecture — not the headline policy.
- **Collision caveat:** collision reductions under masking are partly **by construction** — illegal moves are crossed out before the policy chooses, so fewer collisions do not by themselves show learned collision avoidance.
- Context: even masked exp-004 hard_large completion was **13.3%** vs Baseline explorer **60.0%** (validation) — masking alone did not solve completion.
- Source: issue #22 Part C historical validation, restated in issue #23.

## 10. Future work (in issue #23 order)

Future work is ranked exactly as recorded in issue #23. In plain words first: the list starts with the one change that needs formal permission (crossing out illegal buttons consistently), then cheap ways to give the drone a better memory of where it has just been, and only then the more expensive or riskier ideas.

**Ranked options, each marked as needing specification approval:**

1. **Consistent legal-move masking (needs spec approval first — now granted only as the opt-in ADR-0003 variant).** Crossing out illegal buttons — moves into a known wall, off the map, or into a currently occupied cell — the same way during training rollouts, PPO updates, and greedy use, instead of only at use time. This is the highest-value experiment in #23 *if* formally approved: it needs an amendment to the Part 2 specification, superseding ADR-0002, and matching updates to the README, methodology, report, evaluation docs, and policy-contract tests. Staying still and ordinary same-target conflicts stay as they are, and environment collision rules do not change. That approval now exists only in the bounded ADR-0003 / spec #25 form (opt-in, default-off variant); this report still makes no headline masking claim (§9 reports only the historical out-of-contract side experiment, labelled out of contract, and the masked-campaign numbers package is separate).
2. **Cheap memory inputs first (needs separate spec approval):** previous displacement (where the drone has just moved from) and a short visit-recency history (which cells were visited recently), added before any GRU is considered. Private memory today records *that* a cell was seen, not *when*, so the actor cannot tell a just-traversed corridor from one observed long ago — the P2 oscillation in §3.3 (88.8% two-step reversals) is the recorded symptom this targets.
3. **GRU / recurrent actor, only after the cheap inputs (needs spec approval).** A recurrent actor that carries a hidden state over time is the expensive follow-up: sequence-aware PPO, episode resets, and hidden-state checkpointing. #23 ranks it after the cheap memory inputs, not instead of them.
4. **Imitation pretraining, then PPO fine-tuning (needs separate spec approval).** Pretrain on Baseline explorer demonstrations from training scenarios only, then fine-tune with PPO as now. Inference must never call the Baseline explorer (that would be a concealed hybrid, not a learned policy), and the demonstration cost must be documented.
5. **Reward shaping / individual bonuses (needs separate spec approval).** Plausible but riskier: a private novelty bonus can reward redundant exploration by the team. #23 ranks this only after masking and memory work.
6. **Completion-aware checkpoint selection (needs spec approval).** Revise the detection-first selection rule (§1.5, §6.3) so that finishing whole missions counts directly, while preserving the original selector for historical comparison. This needs a spec change and care against overfitting noisy completion counts on 30 validation scenarios; #23 records real misalignment (selected `hard_large` checkpoints completing fewer validation missions than final checkpoints, §6.3) but warns the counts are small.

**Within-rules options (listed separately — needs no approval; no spec extension needed):**

- **Decompose P3 on P1:** run P1 + advantage normalization only, and P1 + separate clipping only, because the P1+P3 combination changed two mechanisms at once (§3.3) and its completion losses need isolating.
- **Larger egocentric crop:** try a larger crop (21×21) before widening the ego branch further, versioning the architecture so old checkpoints stay loadable.
- **Narrow P1 tuning at a gentler learning rate:** learning rate 3e-4 / 4.5e-4 against the campaign's 6e-4, then at most one entropy change — no factorial sweeps against the same 30 validation scenarios.
- **Longer budget study:** a 450k budget study first (#23), reporting throughput, elapsed time, and validation opportunities, proceeding to any larger budget only on sustained multi-seed late improvement.
- Skip P5 (longer rollouts) as already recorded, and treat rotation-equivariant scoring and preset curriculum only as stretch items with newly bounded scope.

**Replication protocol (adopt prospectively, never retroactively).** Issue #23 recommends adding a *replication-required* acceptance outcome: when a candidate improves the overall deficit substantially but narrowly fails a low-count safeguard — pooled completion over 30 shared scenarios × 3 seeds, where one mission is about 1.11 points — additional matched training seeds are predeclared, all results are retained, and paired scenario outcomes are examined. Thresholds are not weakened and the P1+P3 combination is not retroactively promoted after seeing results; any replication runs under a newly bounded, predeclared follow-up, with the test split kept out of tuning.
