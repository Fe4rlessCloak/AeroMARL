# AeroMARL

Cooperative drone swarm search and rescue simulation: a configurable, seeded 2D grid world where simulated drones search for hidden survivors, a hand-written baseline explorer, proposal metrics, and headless GIF playback.

## Part 1 deliverables

- **Seeded world and episode rules** (`src/aeromarl/env.py`, `src/aeromarl/config.py`): square maps with walls and open cells, connected-map generation from a seed, drones and survivors placed on distinct open cells, 7×7 sensor windows, private per-drone memory, simultaneous movement and collisions, covered-cell tracking, team reward, and early episode end when all survivors are found.
- **Baseline explorer** (`src/aeromarl/baseline.py`): a non-learning frontier explorer where each drone independently walks the shortest path to its nearest frontier using only its own private memory and sensor window.
- **Episode runner** (`src/aeromarl/runner.py`): records transitions, per-drone team rewards, and a final summary for an episode.
- **Proposal metrics** (`src/aeromarl/metrics.py`): survivor detection rate, exploration coverage, mission efficiency, redundant exploration, and collision frequency per episode, summarised as mean ± standard deviation over multiple episodes. Mission efficiency is averaged over episodes in which every survivor was found, including episodes that found the last survivor on their final allowed step; episodes ending with survivors undiscovered are excluded and counted separately.
- **Headless GIF playback** (`src/aeromarl/render.py`): renders a recorded episode without an interactive window, showing walls, open cells, covered-cell highlights, distinct drone colours with optional trails, each drone's recalculated planned path to its nearest frontier on every frame (dashed in the drone's colour with a target frontier marker, toggleable), faint unfound survivors, clearly marked found survivors, a legend, and a step counter.
- **One-command demo** (`scripts/run_demo.py`): runs a seeded baseline episode with the YAML defaults and optional CLI overrides, prints the five metrics, and writes a playback GIF plus a metrics JSON file under `results/`.
- **Automated tests** (`tests/`): pytest coverage of map generation, placement, sensing, collisions, coverage and rewards, episode end, baseline exploration, metrics, configuration overrides, rendering, and the demo path.

## Setup with uv

The project uses [uv](https://docs.astral.sh/uv/) with dependencies locked in `uv.lock`; Python 3.11+ is required and uv can manage the interpreter. From the repository root:

```bash
uv sync
```

This creates the local `.venv` and installs the locked Part 1 dependencies (`numpy`, `matplotlib`, `pyyaml`, `pytest`). `uv run ...` commands will also sync automatically if needed.

## Run the demo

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

`--output` (or `--out`) chooses the GIF path; by default it is `results/playback_seed_<seed>.gif`. The metrics JSON is written alongside it with the same stem and a `.json` suffix (for example `results/playback_seed_<seed>.json`). Generated files under `results/` are git-ignored.

## Run the tests

```bash
uv run pytest
```

## Configuration options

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

Playback options for the demo: `--output` / `--out` (GIF path), `--fps` (frames per second, default `4.0`), and `--frontier-paths` / `--no-frontier-paths` (frontier-path overlay, enabled by default). The overlay uses the same known-open-cell breadth-first search and row-major nearest-frontier tie-breaking as the baseline explorer, recalculated from each frame's recorded observations.

## Project layout

```
configs/default.yaml      Default episode settings
scripts/run_demo.py       Seeded baseline demo (metrics + GIF + JSON)
src/aeromarl/config.py    Settings, YAML loading, CLI overrides
src/aeromarl/env.py       World generation, rules, sensing, observations
src/aeromarl/baseline.py  Non-learning frontier explorer
src/aeromarl/runner.py    Episode runner and recorded results
src/aeromarl/metrics.py   Proposal metrics and multi-episode summaries
src/aeromarl/render.py    Headless animated GIF playback
tests/                    Pytest suite
results/                  Generated GIFs and metrics outputs (git-ignored)
docs/                     Spec, ADR, and agent conventions
```

---

## Authors

- **Abdullah Faisal (Fe4rlessCloak)** – [GitHub](https://github.com/Fe4rlessCloak)
- **Hashaam Sargaana (hash-shaam)** – [GitHub](https://github.com/hash-shaam)

---
