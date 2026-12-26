# AeroMARL

Cooperative drone swarm search-and-rescue simulation on a seeded 2D grid: simulated drones search for hidden
survivors, compared against a hand-written Baseline explorer and a learned MAPPO-style PPO policy
(parameter-sharing actor, centralized critic). Episodes report the proposal metrics, render headless GIF
playback, and feed a held-out baseline-vs-learned evaluation protocol reused by every campaign below.

Implemented:

- **World and episode rules** (`src/aeromarl/env.py`, `config.py`): connected seeded maps, distinct
  drone/survivor placement, sensor windows, private per-drone memory, simultaneous movement and collisions,
  coverage tracking, team reward, and early end when all survivors are found.
- **Baseline explorer** (`src/aeromarl/baseline.py`): each drone independently walks the shortest path to
  its nearest frontier using only its private memory and sensor window.
- **Metrics and playback** (`src/aeromarl/metrics.py`, `render.py`, `runner.py`): survivor detection rate,
  exploration coverage, mission efficiency, redundant exploration, and collision frequency (mean ± std over
  episodes); headless GIFs with covered-cell highlights, drone trails, and an optional baseline frontier-path overlay. Mission efficiency averages only episodes that found every survivor (including on the final
  step); incomplete episodes are excluded and counted separately — see the [evaluation
  protocol](docs/part-2-evaluation.md#protocol).
- **Learned policy and training** (`encoding.py`, `adapter.py`, `networks.py`, `policy.py`, `ppo.py`,
  `training.py`, `checkpoint.py`): fixed-shape local observations for the shared actor, a training-only
  centralized critic, PPO + GAE with validation-based lexicographic checkpoint selection (detection, then
  coverage, then mission efficiency, then earlier step — validation split only), and compatibility-validated
  checkpoints. Learned playback uses greedy deterministic actions (`scripts/run_learned_playback.py
  --help`).

## Where we are now

As of December 2026, the project is past its viva. The accepted learned variant is **P1 + legal-move
masking** ([ADR-0003](docs/adr/0003-legal-move-masking.md), spec #25): masking is opt-in
(`legal_move_masking: true`, `--legal-move-masking`; example in
[`configs/experiments/p1_masked.yaml`](configs/experiments/p1_masked.yaml)) and **default off**. Moves that
are illegal in the drone's current sensor window — a visible wall, a visible occupied cell, or outside the
map — are excluded consistently in rollout sampling, PPO updates, and greedy selection; stay is always legal
and the environment's collision semantics are unchanged. Masked checkpoints are variant-tagged and
mismatched loads fail.

Unmasked **P1 remains the accepted contract-clean incumbent**; the committed defaults are unchanged (legacy
actor, masking off), and masked numbers must not be quoted as contract-clean headline results. Follow-ups
are tracked in [#39](https://github.com/Fe4rlessCloak/AeroMARL/issues/39) (replication-required acceptance
protocol and completion-gap experiments).

## Current results

One-time held-out **test-split** final evaluation of frozen checkpoints (training seeds 0–2, 100 test
scenarios per preset/method; means over training seeds). Full package — validation verdict, per-seed tables,
provenance, and anomaly notes — in [`docs/issue25-masked-campaign-results.md`](docs/issue25-masked-campaign-results.md).

| Preset | System | Detection | Coverage | Completion |
|---|---|---:|---:|---:|
| `default` | P1 + legal-move masking | 0.929 | 0.843 | 0.843 |
| `default` | Baseline explorer | 0.797 | 0.797 | 0.680 |
| `default` | Unmasked P1 | 0.791 | 0.803 | 0.567 |
| `hard_medium` | P1 + legal-move masking | 0.917 | 0.841 | 0.697 |
| `hard_medium` | Baseline explorer | 0.772 | 0.755 | 0.560 |
| `hard_medium` | Unmasked P1 | 0.772 | 0.771 | 0.357 |
| `hard_large` | P1 + legal-move masking | 0.779 | 0.770 | 0.340 |
| `hard_large` | Baseline explorer | 0.792 | 0.773 | 0.530 |
| `hard_large` | Unmasked P1 | 0.538 | 0.592 | 0.057 |

Test-split disclosure: these test scenarios were never used for training, tuning, or checkpoint selection
(selection was validation-based, before this one-time evaluation), but they were previously evaluated
historically for earlier policies, so they are not pristine/never-seen.

On validation, the masked campaign was accepted against the unmasked P1 incumbent with a claimed
`hard_large` detection gain of **+0.275926** vs the predeclared 0.06 threshold. Honest reading of the test
table: the masked variant clears the Baseline explorer on detection, coverage, and completion on `default`
and `hard_medium`; on `hard_large` its detection is just below baseline, coverage essentially equal, and
completion still trails. Caveat: the collision-frequency reduction is partly by construction — the mask
removes selection of moves into visible walls, visible occupied cells, or off the map by design, so the
gains are legality information, not learned collision avoidance.

## Results ledger: previous sessions and campaigns

One row per session/campaign, so each one's results are a click away. Numbers quoted in the legacy and
contract-clean rows are held-out / validation figures from those records respectively (issue #22/#23 state
their splits); the test-split disclosure above applies wherever test numbers appear.

| Session / campaign | Records | Headline / verdict |
|---|---|---|
| Part 2 recorded runs + held-out final evaluation (legacy documented-default lineage) | [Training runs](docs/part-2-training-runs.md) · [Final evaluation](docs/part-2-evaluation.md) | Learned policies trail the Baseline explorer on detection on all presets (.784/.509/.347 vs .797/.772/.792) despite far fewer collisions; coverage is at approximate parity on `default` (.799 vs .797). |
| Contract-clean campaign (#22: P0–P6 + P1+P3 combo) | [Issue #22](https://github.com/Fe4rlessCloak/AeroMARL/issues/22) · [P1 reproduction](docs/part-2-training-runs.md#p1-campaign-reproduction-commands) | P1 (egocentric actor) accepted — `hard_large` validation detection .339→.544; P3 also accepted standalone; P2/P4/P6 and the P1+P3 combo rejected (combo breached the `hard_large` completion safeguard). |
| Astra follow-up summary (#23) | [Issue #23](https://github.com/Fe4rlessCloak/AeroMARL/issues/23) | Campaign outcome table and constraints analysis; closed with P1 as the accepted contract-clean result, the masking decision recorded in ADR-0003, and remaining follow-ups spun off to [#39](https://github.com/Fe4rlessCloak/AeroMARL/issues/39). |
| Historical overnight experiments exp001–exp004 | [Issue #25, Further Notes](https://github.com/Fe4rlessCloak/AeroMARL/issues/25) | Legacy-architecture motivation/fallback numbers only (sequential confounds stated): exp002→exp003 raised `hard_large` validation detection 36.3%→63.1% (+26.8 pts); exp004 (360k steps) reached 67.4% with `hard_large` completion still near 13%. |
| Masked campaign validation verdict (#25) | [Numbers package](docs/issue25-masked-campaign-results.md) | Accepted vs the unmasked P1 incumbent: claimed `hard_large` detection gain +0.275926 vs predeclared 0.06, seed support [0, 1, 2], no safeguard violations. |
| Masked one-time frozen test-split final evaluation | [Test section](docs/issue25-masked-campaign-results.md#one-time-held-out-test-split-final-evaluation-frozen-checkpoints) | Single evaluation of frozen, validation-selected checkpoints (no reruns); masked clears the Baseline explorer on `default`/`hard_medium` and trails it on `hard_large` completion — see the headline table above. |

## Quickstart

Uses [uv](https://docs.astral.sh/uv/) (Python 3.11+, dependencies locked in `uv.lock`) from the repository
root:

```bash
uv sync
uv run pytest
uv run python scripts/run_demo.py
```

The demo runs a seeded Baseline explorer episode from `configs/default.yaml`, prints the five metrics, and
writes `results/playback_seed_<seed>.gif` plus a matching metrics JSON (overrides and playback flags:
`scripts/run_demo.py --help`).

One full training run:

```bash
uv run python scripts/train.py \
  --config configs/training_default.yaml \
  --preset default \
  --seed 0 \
  --device cuda \
  --results-dir results/train_default_seed_0
```

Full training requires a CUDA GPU with at least 16 GB nominal VRAM (e.g. RTX 4060 Ti 16 GB; CPU/MPS is for
tiny smoke budgets only) — see [Hardware requirement](docs/part-2-training-runs.md#hardware-requirement) in
`docs/part-2-training-runs.md`, which also records the benchmark host and throughput.

Going deeper (full details live in the linked docs, not here):

- **Configuration:** defaults in `configs/default.yaml` and `configs/training_default.yaml`; every flag via
  `--help` on each script. Recorded training hyperparameters and budget rationale: [Throughput benchmark and
  budget choice](docs/part-2-training-runs.md#throughput-benchmark-and-budget-choice).
- **Benchmark, nine-run loop, and run artifacts:** [Throughput benchmark](docs/part-2-training-runs.md#throughput-benchmark-and-budget-choice) and [Exact reproduction commands](docs/part-2-training-runs.md#exact-reproduction-commands) (including each run directory's `checkpoint.pt`, logs, CSVs, and
  learning curves) in `docs/part-2-training-runs.md`.
- **Campaign reproduction:** P1 commands in [P1 campaign reproduction commands](docs/part-2-training-runs.md#p1-campaign-reproduction-commands); the masked campaign's aggregator invocation and verdict in
  [Aggregator run](docs/issue25-masked-campaign-results.md#aggregator-run).
- **Final evaluation command and outputs:** [Exact reproduction command](docs/part-2-evaluation.md#exact-reproduction-command) and [Artifact layout](docs/part-2-evaluation.md#artifact-layout) in
  `docs/part-2-evaluation.md` (defaults to CPU).
- **Learned playback:** `uv run python scripts/run_learned_playback.py --help` — loads a checkpoint, runs
  its greedy policy, and writes a GIF + metrics JSON with no baseline-only frontier-path overlay.

### Evaluation presets

Defined once in `src/aeromarl/presets.py`; all use the Part 1 reward weights unchanged.

| Preset | Map | Wall density | Drones | Survivors | Sensor radius | Step limit |
|---|---|---:|---:|---:|---:|---:|
| `default` | 16×16 | 0.15 | 3 | 3 | 3 (7×7) | 200 |
| `hard_medium` | 20×20 | 0.15 | 4 | 5 | 2 (5×5) | 100 |
| `hard_large` | 24×24 | 0.20 | 4 | 6 | 2 (5×5) | 150 |

Disjoint seed splits: training 0–999, validation 5000–5029 (30 scenarios), test 10000–10099 (100 scenarios).
Training and checkpoint selection never touch the test split (which was, however, previously evaluated
historically for earlier policies — see the disclosure above).

## Project layout

```text
configs/default.yaml              Part 1 episode defaults
configs/training_default.yaml     Part 2 training defaults
configs/experiments/              Campaign configs (p0_control, p1_ego, p1_masked, …)
scripts/run_demo.py               Seeded baseline demo (metrics + GIF + JSON)
scripts/train.py                  MAPPO training CLI
scripts/run_final_evaluation.py   Held-out baseline-vs-learned comparison
scripts/run_learned_playback.py   Learned-policy playback
scripts/benchmark_training.py     CUDA throughput benchmark
scripts/summarize_training_runs.py  Training-run summary JSON
scripts/aggregate_campaign.py     Part F campaign aggregation/acceptance
scripts/diagnose_validation.py, overnight.py  Campaign diagnostics/scoring
src/aeromarl/env.py, config.py    World rules, sensing, settings/YAML/CLI
src/aeromarl/baseline.py, runner.py  Frontier (Baseline) explorer, episode runner
src/aeromarl/metrics.py, render.py  Proposal metrics, headless GIF playback
src/aeromarl/encoding.py, adapter.py  Fixed-shape encoding, batched training envs
src/aeromarl/networks.py, policy.py  Actor/critic networks, action APIs
src/aeromarl/ppo.py               GAE and PPO losses/update math
src/aeromarl/training.py, training_config.py, training_artifacts.py  Training, config, logs/plots
src/aeromarl/presets.py, checkpoint.py  Presets/seed splits, checkpoint validation
src/aeromarl/evaluation.py, final_evaluation.py, playback.py  Evaluation harness, comparisons, learned playback
tests/                            Pytest suite (Part 1 + Part 2)
results/                          Generated outputs (git-ignored)
docs/                             Specs, ADRs, primer, report, slides, results packages
```

## Documentation map

- [`GLOSSARY.md`](GLOSSARY.md) — canonical domain vocabulary
- [`docs/specs/part-1-world-and-baseline.md`](docs/specs/part-1-world-and-baseline.md) — Part 1 spec (world,
  Baseline explorer, metrics, settings)
- [`docs/rl-primer.md`](docs/rl-primer.md) — accessible primer on the learning method
- [`docs/part-2-training-runs.md`](docs/part-2-training-runs.md) — benchmark, budget rationale, recorded
  runs, P1/masked reproduction
- [`docs/part-2-evaluation.md`](docs/part-2-evaluation.md) — held-out evaluation protocol and recorded
  tables
- [`docs/issue25-masked-campaign-results.md`](docs/issue25-masked-campaign-results.md) — masked campaign
  validation + frozen test-split numbers package
- [`docs/semester-project-report.md`](docs/semester-project-report.md) — report-ready analysis
- [`docs/viva-presentation-slides.md`](docs/viva-presentation-slides.md) — slide-by-slide presentation
  material
- [`docs/adr/0001-custom-simulator-and-uv.md`](docs/adr/0001-custom-simulator-and-uv.md) — custom simulator
  and uv
- [`docs/adr/0002-mappo-pytorch.md`](docs/adr/0002-mappo-pytorch.md) — MAPPO-style PPO in PyTorch (no-action-masking clause superseded in part by ADR-0003)
- [`docs/adr/0003-legal-move-masking.md`](docs/adr/0003-legal-move-masking.md) — legal-move masking as an
  opt-in, default-off variant

## Authors

- **Abdullah Faisal (Fe4rlessCloak)** – [GitHub](https://github.com/Fe4rlessCloak)
- **Hashaam Sargaana (hash-shaam)** – [GitHub](https://github.com/hash-shaam)
