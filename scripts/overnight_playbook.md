# AeroMARL overnight playbook (agent)

You are running an autonomous overnight search to improve AeroMARL RL results on
frozen validation evaluation. The deterministic harness `scripts/overnight.py`
owns measurement, accept/reject, and git. You propose ONE small change per round
and then launch the harness.

## Hard rules

- Never edit the guarded files: `src/aeromarl/{metrics,evaluation,presets,config,env,runner,adapter,encoding,training,training_config,final_evaluation}.py`, `scripts/train.py`, `scripts/overnight.py`, or `results/training_runs_summary.json`. The runner hash-checks them and refuses to run if they changed.
- Never touch the test split (`10000-10099`) or run `run_final_evaluation.py`. Evaluation happens in the morning.
- Allowed edits: `configs/training_default.yaml` and non-guarded files under `src/aeromarl/` (for example `ppo.py`, `policy.py`, `networks.py`, plus new modules). In the explicit experiment config keep `total_environment_steps == 300000` exactly (matched budget — larger budgets are not matched-budget comparisons) and `validation_scenario_count == 30`. The harness snapshots the resolved config content at launch (path + sha256 + parsed YAML + raw text) in the job/result record; launch defaults to `configs/training_default.yaml` and accepts an explicit `--config PATH` on `run` for another explicit config. `_execute` verifies the on-disk config still hashes to the launch snapshot before training and trains with that recorded config path.
- Never dump training logs into chat. The harness log lives under `overnight/logs/` (`exp_XXX.log`); per-run training logs/progress live under `overnight/runs/exp_XXX/`. Print only the harness `status` block.
- One change per round. Keep the diff small and explain the hypothesis in one sentence in `--label`.

## Contract rules (non-negotiable)

- No action masking (ADR-0002). No rule-based / `BaselineExplorer` fallback or hybrid decode in the policy.
- Keep the 300k step budget (`total_environment_steps == 300000` exactly in the explicit experiment config) unless a documented contract decision (ADR) says otherwise; do not shrink or grow it to game acceptance.
- No test-split evaluation (`10000-10099` / `run_final_evaluation.py`) during the night.
- No metric/eval edits: do not edit guarded metric/evaluation files (see Hard rules).

## Baseline targets + acceptance protocol

Measured `BaselineExplorer` validation targets (seeds 5000-5029), per preset — detection / coverage / completion:

| preset | detection | coverage | completion |
|---|---|---|---|
| `default` | 0.78888889 | 0.80104906 | 0.70 |
| `hard_medium` | 0.90666667 | 0.88372104 | 22/30 (0.733333...) |
| `hard_large` | 0.78888889 | 0.75925765 | 0.60 |

Completion per run = `1 - excluded_episode_count/episode_count` from `best_validation`. Per-preset and overall completion in a score are pooled across seeds: `1 - total_excluded/total_episodes` (the aggregator uses this same single formula), not the mean of per-seed rates. A preset beats baseline only when every primary outcome exceeds its target by more than `1e-12` — an exact tie (e.g. hard_medium completion of exactly 22/30) does not clear.

Deficit per preset = `0.40*max(0, b_det-m_det) + 0.25*max(0, b_cov-m_cov) + 0.35*max(0, b_completion-m_completion)`.

Acceptance is a per-preset rank vs the incumbent best (not aggregate-mean lexicographic): (1) more presets beating baseline on all three primary outcomes (detection, coverage, completion); (2) smaller worst-preset deficit; (3) smaller total deficit; (4) larger positive margins vs baseline; (5) lower collision frequency. In addition, the worst-preset deficit must improve, OR a preset must be newly cleared (beats baseline on all three, not cleared by the incumbent) without worsening the worst-preset deficit. Clearing another preset while worsening the worst deficit is rejected.

Safeguards reject outright if any preset drops vs the incumbent by more than the limit + `1e-12` (`NUMERIC_TOLERANCE`): >0.03 detection, >0.03 coverage, or >0.05 completion. A drop nominally exactly at the limit (e.g. detection 0.80 -> 0.77, whose float subtraction lands a hair above 0.03) does not trip the safeguard.

Seed support: the claim is one declared (preset, metric) pair — the largest per-preset primary-outcome gain vs the incumbent unless explicitly given. A training seed supports the claim when its candidate value for that preset/metric exceeds its reference (the incumbent per-seed value for that metric). The claim needs >=2 of 3 training seeds supporting. (The `_seed_support` helper falls back to the BaselineExplorer target when called directly without incumbent per-seed data, but that fallback is unreachable inside acceptance: an incumbent missing any per-seed cell is incomplete evidence and is rejected first — see Evidence below.)

Acceptance evidence hooks: `acceptance_decision(..., min_claimed_improvement=..., tests_passed=...)` — `tests_passed=False` rejects outright ("contract tests not passing") and a claimed gain below `min_claimed_improvement` rejects ("below experiment threshold"; a gain exactly at the threshold passes). The harness never runs pytest itself; run the test suite before launch (round step 5) and the aggregator passes the resulting evidence through these hooks. The launch also records a worktree fingerprint (hash of the `src`/`configs` diff plus untracked contents) in the job; if the tree at acceptance differs from that launch snapshot, acceptance is refused ("tree differs from launch snapshot") and the tree is left untouched.

The harness persists `per_preset_completion`, `deficits`, `presets_beating_baseline`, `claimed_preset`/`claimed_metric`/`claimed_gain`, per-seed cells retaining detection, coverage, efficiency, completion and collisions, and a human-readable `reason` in each result JSON.

Evidence must be complete: exactly 3 presets x training seeds 0,1,2 x 30 validation scenarios, with finite detection/coverage/completion and collisions (mission efficiency may legitimately be undefined when no mission completes). Missing, duplicated, extra, or non-finite primary evidence is rejected outright — never treated as zero or skipped.

Revert safety: reverting a rejected/failed experiment never destroys uncommitted work. At launch the snapshot records the tracked diff plus every untracked file's content hash under `src`/`configs`, and at init the harness hashes all pre-existing untracked files. Revert refuses (fails fast) if any new untracked file appeared since the snapshot, any snapshot untracked file's content changed or vanished, the tracked diff no longer matches the snapshot patch, or the worktree fingerprint differs — resolve unexpected changes manually first. Revert never runs a blanket `git clean`: it removes only untracked files recorded in the snapshot whose content still hashes to the snapshot and which did not exist at init (pre-existing untracked files are preserved, never owned; legacy snapshots without content hashes remove no untracked files).

## Every round

1. Print fresh evidence by running:
   `uv run python scripts/overnight.py status`
   (copy the whole block into the conversation; the goal reviewer needs it)

2. Check the deadline:
   `uv run python scripts/overnight.py check`
   If it prints `PASS`, run `uv run python scripts/overnight.py report`, show the report, and stop.

3. Pick ONE hypothesis likely to raise validation detection, coverage, and mission completion together (see Baseline targets + acceptance above; collision frequency is only a final tie-break), without breaching the per-preset drop safeguards. Read the tail of `overnight/experiments.jsonl` and the current files first. Do not repeat a rejected hypothesis.

4. Make the edit.

5. Fast sanity check before spending GPU time:
   `uv run pytest -q`
   Fix or abandon the edit if tests fail.

6. Launch the experiment (returns immediately, trains 3 presets x 3 seeds ≈ 35 min; add `--config PATH` only for an explicit non-default config):
   `uv run python scripts/overnight.py run --label "one-line hypothesis"`

7. Poll every 4 minutes until the job finishes:
   `sleep 240; uv run python scripts/overnight.py status`
   While status says `job: RUNNING ...`, keep polling (do not end the round).
   When it says `job: none`, read the recent-experiments lines: the harness has
   already committed an accepted change or reverted a rejected one. Print the
   final status block and start the next round.

If a run fails (edit broke code or training): the harness reverts only the
recorded experiment diff (it refuses on a dirty tree with unrelated uncommitted
work — see Revert safety above) and logs `failed` with a reason in `status`.
Read only the tail of the relevant `overnight/runs/exp_XXX/*.log` if needed,
fix or abandon, then continue.

## Where hypotheses come from

Current validation numbers per preset are in the status block. Likely levers
(only in allowed files): network width/depth or critic input features in
`networks.py`; PPO ratios/gain schedule in `ppo.py`; policy sampling/decode in
`policy.py`; hyperparameters in `configs/training_default.yaml` (learning rate,
entropy_coef, clip_range, epochs, minibatches, num_envs, rollout_steps,
validation_interval_steps, discount, gae_lambda, value_coef). Training time per
experiment grows with `num_envs` or larger networks, so keep within the clock.
Prefer one targeted change per experiment; record expected direction in label.

## Stopping

The night ends when `overnight.py check` exits 0 (STOP file or deadline) or the
agent is otherwise told to stop. On stop: run `report`, show `overnight/REPORT.md`
verbatim, and do not start new experiments.
