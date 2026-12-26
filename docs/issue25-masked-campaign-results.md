# Issue #25 masked campaign — Part F verdict vs P1 (ticket #30)

Originally an out-of-contract side experiment, now approved as an opt-in variant under ADR-0003: P1 + legal-move masking (`p1_masked`)
vs the existing P1 incumbent (`p1_ego`), judged by the existing Part F
aggregation/acceptance machinery (`scripts/aggregate_campaign.py`, scoring
and acceptance delegated solely to `scripts/overnight.py`).

**Verdict: accepted.**

> accepted: rank beats incumbent (presets beating baseline 1/3: default,
> worst-preset deficit 0.0739, total deficit 0.0828); seed support
> [0, 1, 2] (>=2 of 3 for claimed hard_large/survivor_detection_rate)

Predeclared claimed improvement (recorded on #25 before launch):
`hard_large` survivor-detection improvement ≥ 0.06 vs the P1 incumbent.
Measured claimed gain: **+0.275926** (masked 0.8204 vs P1 0.5444 on
hard_large survivor detection), with all three seeds (0, 1, 2) supporting
the claim. The gain clears the predeclared 0.06 threshold
(`EXPERIMENT_THRESHOLDS["p1_masked"]` in
`scripts/aggregate_campaign.py`, added in #29 at commit `413ba96`).

## Caveat (read before quoting any number below)

Collision-frequency reduction is partly attributable to the mask by
construction: the masked policy cannot select moves into visible walls,
visible occupied cells, or out of the map, so one major collision source
is removed by design rather than learned away. Detection/coverage (and
completion) gains are the effect of consistent legality information —
the same legality the Baseline explorer's planner has by construction —
not learned collision avoidance. The campaign ran outside the original
Part 2 specification and ADR-0002. [ADR-0003](adr/0003-legal-move-masking.md)
subsequently superseded only ADR-0002's “no action masking” clause to
permit this opt-in variant. Committed defaults, unmasked P1 results and
headline numbers are unchanged.

## Per-preset results (masked vs P1 incumbent, validation split only)

Means over seeds 0–2 of each run's best-validation record (the
aggregator's per-preset means; completion is pooled across seeds by
`overnight._score_from_runs`). Deltas are masked − P1.

| Preset | Metric | P1 + masking | P1 incumbent | Delta |
|---|---|---:|---:|---:|
| default | survivor detection rate | 0.9000 | 0.8148 | +0.0852 |
| default | exploration coverage | 0.8670 | 0.8214 | +0.0456 |
| default | mission completion rate | 0.7778 | 0.5889 | +0.1889 |
| default | collision frequency | 16.76 | 50.09 | −33.33 |
| hard_medium | survivor detection rate | 0.9311 | 0.7667 | +0.1644 |
| hard_medium | exploration coverage | 0.8482 | 0.7716 | +0.0767 |
| hard_medium | mission completion rate | 0.7333 | 0.3778 | +0.3556 |
| hard_medium | collision frequency | 5.82 | 53.18 | −47.36 |
| hard_large | survivor detection rate | 0.8204 | 0.5444 | +0.2759 |
| hard_large | exploration coverage | 0.8117 | 0.5780 | +0.2337 |
| hard_large | mission completion rate | 0.3889 | 0.0889 | +0.3000 |
| hard_large | collision frequency | 18.60 | 87.46 | −68.86 |

Part F deficits vs the BaselineExplorer validation targets (weights
0.40 detection / 0.25 coverage / 0.35 completion): masked worst-preset
(hard_large) deficit 0.0739 and total deficit 0.0828, vs incumbent
worst-preset deficit 0.3220 and total deficit 0.5694. The masked variant
newly clears the baseline on all three primary outcomes on `default`
(presets clearing baseline: masked = default only; incumbent = none).
No safeguard violations (no preset dropped more than the Part F limits
vs the incumbent) and no evidence problems were reported.

## Aggregator run

Command (run from the repo root at commit `43722e4`, branch
`issue30-partf-verdict`):

```bash
uv run python scripts/aggregate_campaign.py \
  "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/issue25_masked_campaign/p1_masked" \
  --incumbent-dir "/home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/issue22_campaign/p1_ego" \
  --claimed-preset hard_large \
  --claimed-metric survivor_detection_rate \
  --config configs/experiments/p1_masked.yaml
```

Exit code 0. Provenance checks passed for all 18 runs (9 masked + 9
incumbent): completed `environment_steps` = 300,000 and recorded
validation seeds exactly 5000–5029 in every log; the candidate logs'
resolved configs also matched `configs/experiments/p1_masked.yaml`
(the same acceptance payload is produced without `--config`).
Full readable table output (stderr, verbatim):

```text
AeroMARL campaign aggregation
experiment: /home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/issue25_masked_campaign/p1_masked
incumbent:  /home/Fe4rlessCloak/Documents/Machine Learning/AeroMARL/results/issue22_campaign/p1_ego

preset             det     cov  completion  efficiency  collisions  deficit  clears-baseline(all 3)
default         0.9000  0.8670      0.7778     19.9469       16.76   0.0000  yes (baseline det 0.7889 cov 0.8010 comp 0.7000 coll 182.93)
  seed 0: det=0.9111 cov=0.8772 completion=0.8000 (24/30 completed, 6 excluded) efficiency=18.6667 collisions=10.93
  seed 1: det=0.8889 cov=0.8584 completion=0.7667 (23/30 completed, 7 excluded) efficiency=21.3043 collisions=39.27
  seed 2: det=0.9000 cov=0.8655 completion=0.7667 (23/30 completed, 7 excluded) efficiency=19.8696 collisions=0.07
hard_medium     0.9311  0.8482      0.7333     42.5535        5.82   0.0089  no (baseline det 0.9067 cov 0.8837 comp 0.7333 coll 169.87)
  seed 0: det=0.8933 cov=0.8436 completion=0.6667 (20/30 completed, 10 excluded) efficiency=44.3500 collisions=0.13
  seed 1: det=0.9467 cov=0.8312 completion=0.7333 (22/30 completed, 8 excluded) efficiency=39.7273 collisions=16.53
  seed 2: det=0.9533 cov=0.8699 completion=0.8000 (24/30 completed, 6 excluded) efficiency=43.5833 collisions=0.80
hard_large      0.8204  0.8117      0.3889     67.2264       18.60   0.0739  no (baseline det 0.7889 cov 0.7593 comp 0.6000 coll 288.27)
  seed 0: det=0.8389 cov=0.8141 completion=0.4667 (14/30 completed, 16 excluded) efficiency=70.6429 collisions=1.53
  seed 1: det=0.8056 cov=0.8077 completion=0.3333 (10/30 completed, 20 excluded) efficiency=60.4000 collisions=14.53
  seed 2: det=0.8167 cov=0.8132 completion=0.3667 (11/30 completed, 19 excluded) efficiency=70.6364 collisions=39.73

worst-preset deficit: 0.0739 (hard_large)
total deficit: 0.0828
presets clearing baseline on all three: default
overall: det=0.8838 cov=0.8423 completion=0.6333 efficiency=43.2423 collisions=13.73

acceptance vs incumbent: accepted
  reason: accepted: rank beats incumbent (presets beating baseline 1/3: default, worst-preset deficit 0.0739, total deficit 0.0828); seed support [0, 1, 2] (>=2 of 3 for claimed hard_large/survivor_detection_rate)
  rank candidate:  [1, -0.07388888888888889, -0.08276530844991184, 0.363189391240211, -13.725925925925926]
  rank incumbent:  [0, -0.32199209726337275, -0.5693652337723568, 0.046265726487727865, -63.574074074074076]
  worst-preset deficit: 0.0739 vs incumbent 0.3220; total deficit: 0.0828 vs 0.5694
  newly cleared presets: ['default']
  claimed improvement: hard_large/survivor_detection_rate (supporting seeds [0, 1, 2])
  experiment threshold: 0.06 (min_claimed_improvement=0.06); experiment 'p1_masked' requires claimed hard_large/survivor_detection_rate improvement >= 0.06 tests_passed=None
```

For reference, the incumbent's own aggregation (same machinery, no
incumbent argument) gives per-preset means matching the "P1 incumbent"
column above, worst-preset deficit 0.3220 (hard_large), total deficit
0.5694, and no preset clearing the baseline on all three outcomes.

## Provenance

- Masked campaign: 9 runs (`default`/`hard_medium`/`hard_large` ×
  seeds 0–2) under
  `results/issue25_masked_campaign/p1_masked/`, each 300,000 completed
  environment steps, device `cuda:0`, code commit
  `413ba9671ec19889ab8752bf4c0a0303b8b836a9` recorded in every
  `training_log.json`, config `configs/experiments/p1_masked.yaml`
  (`legal_move_masking: true`, ego actor, otherwise identical to
  `p1_ego.yaml`).
- P1 incumbent: 9 runs under `results/issue22_campaign/p1_ego/`, each
  300,000 steps, device `cuda:0`, code commit
  `300fc8cc88cf02b5519b32747cd03bea1a302457`, config `p1_ego.yaml`
  settings (no masking field; masking off by default).
- Validation (every run, both campaigns): seeds 5000–5029, 30 scenarios
  per run, best-validation checkpoint per each log's own selection
  record. **Validation campaign only:** this campaign used no test
  scenarios. The test results below come from a subsequent one-time final
  evaluation of frozen checkpoints.
- `default_seed1` rerun disclosure: the first masked `default_seed1`
  attempt was interrupted by a server restart. Its (empty) log is
  retained in the campaign directory as
  `default_seed1.interrupted-server-restart-20261221.log`, and the run
  was transparently rerun to completion (300,000 steps,
  `default_seed1.log` retained alongside); the completed rerun is the
  run aggregated above. No other run was affected.
- Aggregation run: this ticket's branch at base commit
  `43722e43fd71448f2a11ae085ce19729a19365ff`
  (`impl/issue25-masked-p1` tip), aggregator JSON preserved with the
  campaign artifacts outside the repo; no production code was changed
  by this ticket (the `p1_masked` threshold entry landed in #29).

## One-time held-out test-split final evaluation (frozen checkpoints)

This section is appended after the validation package above as the
one-time, held-out test-split final evaluation for #25. The checkpoints
were frozen before this evaluation: the validation-selected best
checkpoints from the #29 masked campaign (and the #22 P1 incumbent
campaign), evaluated as-is at code commit `79016f4` on CUDA. Test
results played no role in checkpoint selection or any tuning —
selection was validation-based — and this was a single evaluation run
with no reruns. The checkpoints are training seeds 0–2, evaluated on
100 test scenarios per preset (seeds 10000–10099) for `default`,
`hard_medium`, and `hard_large`.

Protocol/integrity:

- BaselineExplorer values were freshly computed through the same
  evaluation machinery in this run; they are identical to the #22
  precedent values for every preset and metric.
- Variant guard verified before any test scenario was evaluated: all
  18 checkpoints loaded only as their intended variant (`p1_masked`
  with masking on, P1 incumbent with masking off), and every
  wrong-variant load raised an error. No silent cross-variant
  evaluation occurred.

Per-preset test results (means over training seeds 0–2):

| Preset | System | Survivor detection | Coverage | Completion | Collision frequency | Mission efficiency |
|---|---|---:|---:|---:|---:|---:|
| default | masked | 0.9289 | 0.8426 | 0.8433 | 28.63 | 19.24 |
| default | P1 incumbent | 0.7911 | 0.8032 | 0.5667 | 70.88 | 17.50 |
| default | BaselineExplorer | 0.7967 | 0.7966 | 0.6800 | 195.46 | 24.26 |
| hard_medium | masked | 0.9167 | 0.8411 | 0.6967 | 8.25 | 40.77 |
| hard_medium | P1 incumbent | 0.7720 | 0.7712 | 0.3567 | 43.42 | 39.18 |
| hard_medium | BaselineExplorer | 0.7720 | 0.7547 | 0.5600 | 175.48 | 59.86 |
| hard_large | masked | 0.7789 | 0.7700 | 0.3400 | 15.33 | 57.48 |
| hard_large | P1 incumbent | 0.5378 | 0.5923 | 0.0567 | 98.76 | 58.52 |
| hard_large | BaselineExplorer | 0.7917 | 0.7725 | 0.5300 | 283.01 | 98.66 |

Mission efficiency is averaged over finite per-seed means (incumbent
`hard_large` seed 0 completed no episode, so its efficiency is `n/a`
and omitted from that mean).

Honest reading: on the held-out test split the masked variant clears
BaselineExplorer on detection, coverage, and completion on `default`
and `hard_medium`. On `hard_large` it does not: detection is just
below baseline (0.7789 vs 0.7917), coverage is essentially equal
(0.7700 vs 0.7725), and completion still trails (0.3400 vs 0.5300).
Against the P1 incumbent, however, the masked gains remain large on
test — `hard_large` detection is +0.2411 (0.7789 vs 0.5378).

Anomaly note: the fresh incumbent's survivor detection and mission
efficiency match the #22 precedent exactly for all 300 episodes, but
coverage and collision frequency diverge minutely on ≤8
episodes/seed-method (the precedent evaluation device is unrecorded;
the largest single-episode collision difference is 288 vs 80, with the
same steps and found count). The incumbent collision aggregates
therefore shift slightly (98.76 fresh vs 99.38 precedent on
`hard_large`). These values are reported as-is; the evaluation was not
rerun.

Caveat restated: as above, collision-frequency reductions are partly
by construction — the mask removes selection of moves into visible
walls, visible occupied cells, or out of the map by design. This test
disclosure is the final evaluation only, after frozen validation
selection.

## Tests

- `tests/test_aggregate_campaign.py`: 48 passed.
- Full suite in the main checkout (`uv run pytest -q`): 573 passed in
  main checkout at 79016f4 (recorded at merge). In a fresh worktree the
  same run is 572 passed, 1 failed —
  `test_load_baseline_real_summary_is_complete_evidence` fails there only
  because it needs the gitignored artifact
  `results/training_runs_summary.json`, which is absent in fresh
  worktrees (it exists in the main checkout, where the test passes).
  Pre-existing and unrelated: this ticket changes no code. The aggregator
  run above therefore records `tests_passed=None` (legacy behaviour, no
  test-evidence flag passed to the acceptance decision).
