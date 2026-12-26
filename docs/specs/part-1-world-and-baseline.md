# Part 1 Spec — World, Baseline Explorer, and Measurements

**Status:** Agreed. This spec covers the first build stage of AeroMARL only: the simulated world, a hand-written non-learning baseline explorer, measurements, and playback. Learning (PPO / MARL training) is Part 2; it is implemented in the current repository and documented in [`README.md`](../../README.md) and [`docs/semester-project-report.md`](../semester-project-report.md).

Related docs: [`GLOSSARY.md`](../../GLOSSARY.md) (canonical terms) and [`docs/adr/0001-custom-simulator-and-uv.md`](../adr/0001-custom-simulator-and-uv.md).

## 1. Scope and Definition of Done

Part 1 delivers:

1. A configurable, seeded 2D grid search world with drones, walls, hidden survivors, partial sensing, collisions, coverage, and team reward.
2. A hand-written **baseline explorer** implemented with only each drone's own private memory and sensor window.
3. The five proposal measures computed per episode and summarised over multiple episodes: survivor detection rate, exploration coverage, mission efficiency, redundant exploration, and collision frequency (with spread across episodes).
4. An animated **GIF playback** of a baseline episode.
5. Automated tests for the core rules and a short README covering how to run the demo and tests.

Part 1 is done when `uv run pytest` passes and `uv run python scripts/run_demo.py` writes a playback GIF for a seeded baseline episode and prints its metrics.

## 2. Map

- A square grid of cells, each either **open** or a **wall**.
- Default size: 16 × 16 cells (configurable).
- Wall generation per episode:
  - Start with all cells open.
  - Place random rectangular wall blocks (each 1–3 cells wide and 1–3 cells tall) until walls cover about 15% of the map (target = `round(wall_density × size²)`; configurable wall density).
  - Check that every open cell can reach every other open cell moving up/down/left/right through open cells (flood fill). If not connected, discard the wall layout and regenerate from the same seeded generator until a connected map is produced.
- Everything random is driven by the episode **seed**: the same seed always produces the same map, survivor placement, and drone starting positions.
- Configurable settings: map size, wall density, number of surviving targets, number of drones, sensor size, step limit, reward weights.

## 3. Drones, Actions, and Collisions

- Default: **3 drones** (configurable). Each starts on a random open cell; all starting cells are distinct.
- Each step, every drone chooses exactly one **action**: move up, move down, move left, move right, or stay.
- All drones move at the same time, based on the state at the start of the step.
- **Collision rule** — no two drones ever share a cell. A move is cancelled (the drone stays in its current cell) and counts as **1 collision** for that drone when:
  1. the target cell is outside the map or is a wall;
  2. the target cell is currently occupied by another drone at the start of the step (even if that drone is about to move away);
  3. two or more drones choose the same empty target cell (all of those drones stay and each counts 1 collision).
- Choosing **stay** is always legal and never a collision.
- A collision is recorded in the episode's collision count for the metric and triggers the collision reward penalty.

## 4. Survivors, Sensing, and Memory

- Default: **3 survivors** per episode (configurable), each stationary on a distinct open cell, never inside any drone's starting sensor window.
- **Sensor window**: the 7 × 7 square of cells centered on the drone (3 cells in every direction), clipped at the map edges. Walls do **not** block the sensor window (it is a simple proximity scanner; walls only block movement).
- Inside its sensor window a drone sees: every cell's open/wall status, any unfound survivor in the window, and any other drone in the window.
- **Found survivor**: a survivor inside any drone's sensor window is marked found. It is counted once, credited to the whole team, and no longer appears in later sensor windows. Detection is checked after movement at each step (at reset no survivor is in view by construction).
- **Covered cell**: an open cell that has been inside at least one drone's sensor window at least once in the episode. **Coverage** = covered open cells / all open cells.
- At reset, each drone's starting sensor window is applied to coverage and to its private memory; no reward is given at reset.
- **Private memory**: each drone keeps its own record of the cells it has seen (wall/open) and its own position, updated from its own sensor window at every observation. Maps/memory are not shared between drones by default. The simulator tracks full ground truth only for scoring and rendering.
- For Part 2 compatibility, the environment exposes per-drone observation pieces: own position, the current 7 × 7 local sensor snapshot, and the drone's private memory map. The exact neural-network input encoding was fixed in Part 2 on top of these pieces (see [`docs/semester-project-report.md`](../semester-project-report.md), Section 1.2).

## 5. Episode End and Team Reward

- **Episode ends** when all survivors have been found, or when the step limit is reached (default 200 steps, configurable), whichever comes first.
- **Team reward** is the same value for every drone, summed over the episode:
  - **+10.0** each time a survivor is found (first time only),
  - **+0.1** for each open cell covered for the first time by the team (first time only; not paid at reset),
  - **−0.01** per step,
  - **−0.5** per collision.
- Default weights are configurable; Part 2 training left these default weights unchanged (no reward shaping).

## 6. Baseline Explorer (Non-Learning)

- Each drone runs its own independent **frontier explorer** using only its own private memory, current sensor window, and the same 5 actions and collision rules as every other drone. No map sharing between drones.
- **Frontier** (for one drone): an open cell that this drone has already seen and that shares an edge with at least one cell this drone has not seen yet.
- Every step, a drone:
  1. searches, over the cells it knows are open, for the shortest path (breadth-first search, up/down/left/right) from its current cell to any frontier cell;
  2. ties between equally close frontier cells are broken by row-major cell index (top-left first), so behaviour is deterministic;
  3. if a frontier exists, takes the first step along that shortest path;
  4. if no frontier exists, it stays.
- The drone re-plans from scratch every step after observing its updated sensor window, so it adapts immediately when new open cells or walls appear. If its planned move is cancelled by a collision, it stays that step and re-plans from its new position next step.
- This is the only non-learning policy in Part 1.

## 7. Metrics

All metrics are computed per episode and summarised over test episodes as **mean ± standard deviation** (the "reliability/variation" requirement). Episodes are evaluated on the same maps, starts, and seeds for any policy being compared.

1. **Survivor detection rate** — share of the episode's survivors found by episode end: `found_survivors / total_survivors`. Higher is better.
2. **Exploration coverage** — share of open cells covered by episode end: `covered_open_cells / total_open_cells`. Higher is better.
3. **Mission efficiency** — number of steps until all survivors were found, averaged only over episodes where all survivors were found. Episodes that hit the step limit are excluded from this average and their count is reported alongside detection rate. Lower is better.
4. **Redundant exploration** — every drone's window looks at many cells each time it observes (at reset and after each step). Count all **open-cell observations** across the episode. Let `newly_covered` be the number of open cells covered for the first time at each observation point (a cell newly covered once; multiple drones looking at the same new cell in the same step counts once as new, with any extra looks redundant). Then:
   `redundant_exploration = 1 − (number of covered open cells at episode end) / (total open-cell observations in the episode)`.
   Lower is better (0% means every look hit a never-before-covered cell; retracing or standing still raises it). Walls are not searchable territory and are excluded from the observation count.
5. **Safety and reliability** — **collision frequency** = average number of collisions per episode (lower is better); **reliability/variation** = standard deviation of each metric across episodes, reported with every mean.

**Default-config note:** on the default 16 × 16 map with a 7 × 7 sensor and a 200-step cap, a competent explorer will usually find all survivors early and end the episode, so detection rate and coverage can sit near 100%. The remaining metrics (steps to finish, redundant exploration, collisions) still separate policies. Part 2 implemented that stricter/harder direction as evaluation presets — `hard_medium` (20 × 20, wall density 0.15, 4 drones, 5 survivors, sensor radius 2, step limit 100) and `hard_large` (24 × 24, wall density 0.20, 4 drones, 6 survivors, sensor radius 2, step limit 150) — alongside `default`; test scenarios were not adjusted to favour a method.

## 8. Playback

- `render` saves an animated **GIF** under `results/` for a seeded episode, showing:
  - walls, open cells, and a highlight over cells already covered,
  - the drones in distinct colors (optionally short trails),
  - unfound survivors drawn faintly for the viewer; found survivors clearly marked,
  - a legend and a step counter.
- No interactive window is required (headless-friendly). An optional MP4 export may be added if a video encoder is available.

## 9. Settings, Tooling, and Layout

- Package/project management: **uv** with `pyproject.toml` and committed `uv.lock`; `.venv` is local and git-ignored. Run commands like `uv run pytest` and `uv run python scripts/run_demo.py`.
- Part 1 dependencies: `numpy`, `matplotlib`, `pytest`, `pyyaml`. PyTorch is added in Part 2.
- `configs/default.yaml` holds the default settings, readable and human-editable:

| Setting | Default |
|---|---|
| Map size | 16 × 16 |
| Wall density | 0.15 |
| Drones | 3 |
| Survivors | 3 |
| Sensor radius | 3 (7 × 7 window) |
| Step limit | 200 |
| Survivor reward | +10.0 |
| New-coverage reward | +0.1 |
| Step cost | −0.01 |
| Collision penalty | −0.5 |
| Seed | supplied per run |

- Command-line flags can override any setting for a run (e.g. `--size 20 --seed 7 --steps 150`).
- Code layout:
  - `src/aeromarl/` — package: `config.py` (settings), `env.py` (world/rules/observations), `baseline.py` (frontier explorer), `metrics.py` (metric calculation/summary), `render.py` (GIF playback);
  - `configs/default.yaml` — defaults;
  - `scripts/run_demo.py` — run a seeded baseline episode, print metrics, write GIF;
  - `tests/` — pytest suite;
  - `results/` — generated GIFs/metrics (outputs).
- The environment exposes a simple two-method interface: `reset(seed)` and `step(actions)` (returning observations, team rewards for each drone, done flag, and info such as found/covered/collision stats).

## 10. Tests (Minimum)

- Map generation: same seed reproduces identical map/survivors/starts; generated map is connected; walls cover close to the target density.
- Placement: drones on distinct open cells; survivors on distinct open cells outside all starting sensor windows.
- Sensor window: clipped correctly at edges; sees through walls.
- Collisions: wall/off-map move cancelled + 1 collision; move into occupied cell cancelled + 1 collision; two drones targeting the same empty cell both cancelled + 1 collision each; stay never collides; no two drones ever end a step on the same cell.
- Coverage and reward: a cell is covered only once; a survivor is found and rewarded only once; newly covered cells reward 0.1 each, steps cost 0.01 each, collisions cost 0.5 each; no reward at reset.
- Episode end: ends early when all survivors are found; ends at step limit otherwise.
- Baseline: always returns legal actions; terminates; moves toward a frontier when one exists; stays when none exists; reproducible for the same seed.
- Metrics: small hand-checkable scenarios give expected detection rate, coverage, mission efficiency, redundant exploration, and collision frequency; summary returns mean and standard deviation.
- Playback: GIF file is produced and non-empty.
- Config: CLI overrides change settings as expected.

## 11. Out of Scope for Part 1

This section is kept in two parts so that Part 2 additions are not confused with still-deferred ideas.

### 11.1 Deferred beyond Part 1, implemented in Part 2

These items were out of scope *for Part 1* and are now implemented in the Part 2 repository code and documentation:

- PPO implementation, actor–critic networks, GAE, training loop, checkpoints.
- Learned cooperative policy and parameter-sharing MAPPO-style MARL setup.
- Evaluation protocol details: train/validation/test seed separation, number of training seeds, mission budgets, harder map presets (`hard_medium`, `hard_large`), learning curves, baseline-vs-learned comparisons.
- RL primer / report / slide deliverables.

### 11.2 Still out of scope after Part 2 (future extensions, not implemented in Part 2)

The following proposal extensions were **not** implemented in Part 2; listing them here does not claim otherwise:

- Inter-drone communication — actors share no messages.
- Shared team memory for actors — each actor sees only its own private memory; the centralized critic's global state is training-only and is not shared actor memory at execution.
- Line-of-sight sensing — the sensor window remains the simple proximity scanner of Section 4 (walls do not block it).
- Battery limits — there is no per-drone battery state or limit; episodes are bounded only by the step limit.
- Larger swarms — Part 2 evaluated the configured 3–4-drone presets only; scaling to larger swarms beyond those presets remains future work.
