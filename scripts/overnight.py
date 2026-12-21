#!/usr/bin/env python3
"""Deterministic overnight experiment harness for AeroMARL.

The agent proposes one change per round and calls ``run``; this script owns the
measurement, acceptance decision, git commit/revert, and durable state so the
agent is never the judge of its own result.

Subcommands:
  init --stop-at HH:MM [--branch NAME]   create branch + baseline manifest/state
  status                                 compact human-readable status block
  run --label TEXT [--smoke]             launch training of current worktree diff
  check                                  exit 0 when the night is over (deadline/STOP)
  stop                                   create STOP (prevents new runs)
  report                                 write overnight/REPORT.md
  promote                                copy best experiment checkpoints into results/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OV = REPO / "overnight"
STATE_PATH = OV / "state.json"
EXPERIMENTS_PATH = OV / "experiments.jsonl"
JOB_PATH = OV / "job.json"
STOP_PATH = OV / "STOP"
REPORT_PATH = OV / "REPORT.md"
RUNS_DIR = OV / "runs"
PATCHES_DIR = OV / "patches"
LOGS_DIR = OV / "logs"

PRESETS = ("default", "hard_medium", "hard_large")
SEEDS = (0, 1, 2)
BASELINE_SUMMARY = REPO / "results" / "training_runs_summary.json"
TRAINING_CONFIG = REPO / "configs" / "training_default.yaml"
REQUIRED_FULL_STEPS = 300_000
# Back-compat alias; matched-budget campaigns require exactly this many steps.
MIN_FULL_STEPS = REQUIRED_FULL_STEPS
REQUIRED_VALIDATION_SCENARIOS = 30
TRAINING_SEEDS = SEEDS

# Measured BaselineExplorer validation targets (seeds 5000-5029), per preset.
BASELINE_TARGETS = {
    "default": {
        "survivor_detection_rate": 0.78888889,
        "exploration_coverage": 0.80104906,
        "mission_completion_rate": 0.70,
    },
    "hard_medium": {
        "survivor_detection_rate": 0.90666667,
        "exploration_coverage": 0.88372104,
        "mission_completion_rate": 0.73333333,
    },
    "hard_large": {
        "survivor_detection_rate": 0.78888889,
        "exploration_coverage": 0.75925765,
        "mission_completion_rate": 0.60,
    },
}
PRIMARY_OUTCOMES = ("survivor_detection_rate", "exploration_coverage", "mission_completion_rate")
# Acceptance safeguards vs the incumbent best, per preset.
MAX_DETECTION_DROP = 0.03
MAX_COVERAGE_DROP = 0.03
MAX_COMPLETION_DROP = 0.05

# Files the loop may NOT edit (hash-checked before every training run).
GUARDED = [
    "src/aeromarl/metrics.py",
    "src/aeromarl/evaluation.py",
    "src/aeromarl/presets.py",
    "src/aeromarl/config.py",
    "src/aeromarl/env.py",
    "src/aeromarl/runner.py",
    "src/aeromarl/adapter.py",
    "src/aeromarl/encoding.py",
    "src/aeromarl/training.py",
    "src/aeromarl/training_config.py",
    "src/aeromarl/final_evaluation.py",
    "scripts/train.py",
    "scripts/overnight.py",
]


# --------------------------------------------------------------------------- io


def now() -> datetime:
    return datetime.now().astimezone()


def iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_state() -> dict:
    if not STATE_PATH.exists():
        fail("not initialised; run `uv run python scripts/overnight.py init --stop-at HH:MM` first")
    return json.loads(STATE_PATH.read_text())


def save_state(state: dict) -> None:
    OV.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
    os.replace(tmp, STATE_PATH)


def fail(message: str, code: int = 2) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(REPO), *args],
        text=True,
        capture_output=True,
        check=check,
    )


def parse_stop_at(text: str) -> datetime:
    current = now()
    text = text.strip()
    if ":" in text and "T" not in text:
        hour, minute = (int(part) for part in text.split(":", 1))
        candidate = current.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= current:
            candidate += timedelta(days=1)
        return candidate
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=current.tzinfo)
    return parsed


# ------------------------------------------------------------------- baseline


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _mean(values: list[float], *, strict: bool = True) -> float | None:
    """Mean of `values`.

    Strict (default): empty or any missing/non-finite value raises ValueError --
    incomplete evidence is rejected, never silently skipped. Non-strict mode is
    retained only for smoke plumbing runs that are never accepted.
    """
    vals = list(values)
    if strict:
        if not vals:
            raise ValueError("cannot mean empty values (incomplete evidence)")
        for v in vals:
            if not _is_finite_number(v):
                raise ValueError(f"missing/non-finite metric value: {v!r}")
        return sum(float(v) for v in vals) / len(vals)
    clean = [float(v) for v in vals if _is_finite_number(v)]
    return sum(clean) / len(clean) if clean else None


SCORE_METRICS = (
    "survivor_detection_rate",
    "exploration_coverage",
    "mission_efficiency",
    "mission_completion_rate",
    "collision_frequency",
)


def _mission_completion(run: dict) -> float | None:
    """1 - excluded/episode for one run; handles logs and baseline summary shapes."""
    episode = run.get("episode_count", run.get("selected_validation_episode_count"))
    excluded = run.get("excluded_episode_count", run.get("selected_validation_excluded_episode_count"))
    if episode is None or excluded is None or not episode:
        return None
    return 1.0 - excluded / episode


def _run_metric(run: dict, name: str) -> float | None:
    if name == "mission_completion_rate":
        return _mission_completion(run)
    metrics = run.get("selected_validation_metrics")
    if not isinstance(metrics, dict):
        return None
    value = metrics.get(name)
    return value.get("mean") if isinstance(value, dict) else value


def _episode_count(run: dict):
    if "episode_count" in run and run.get("episode_count") is not None:
        return run.get("episode_count")
    return run.get("selected_validation_episode_count")


def _excluded_count(run: dict):
    if "excluded_episode_count" in run and run.get("excluded_episode_count") is not None:
        return run.get("excluded_episode_count")
    return run.get("selected_validation_excluded_episode_count")


def _validate_complete_runs(runs: list[dict]) -> None:
    """Reject incomplete/duplicated evidence: exactly 3 presets x seeds 0,1,2,
    each with exactly 30 validation scenarios and finite primary metrics."""
    if not isinstance(runs, list):
        raise ValueError("runs must be a list")
    seen: dict[tuple, dict] = {}
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError(f"run entries must be dicts, got {type(run).__name__}")
        preset, seed = run.get("preset"), run.get("seed")
        if preset not in PRESETS:
            raise ValueError(f"run has missing/unknown preset: {preset!r}")
        if isinstance(seed, bool) or seed not in SEEDS:
            raise ValueError(f"run for {preset} has missing/unknown seed: {seed!r}")
        key = (preset, seed)
        if key in seen:
            raise ValueError(f"duplicate run for preset={preset} seed={seed}")
        seen[key] = run
        episodes = _episode_count(run)
        if episodes != REQUIRED_VALIDATION_SCENARIOS:
            raise ValueError(
                f"{preset} seed {seed}: validation episode_count must be "
                f"{REQUIRED_VALIDATION_SCENARIOS} (got {episodes!r})"
            )
        excluded = _excluded_count(run)
        if (
            isinstance(excluded, bool)
            or not isinstance(excluded, (int, float))
            or not math.isfinite(float(excluded))
            or int(excluded) != excluded
            or not 0 <= excluded <= REQUIRED_VALIDATION_SCENARIOS
        ):
            raise ValueError(f"{preset} seed {seed}: invalid excluded_episode_count {excluded!r}")
        # Primary outcomes (+ collisions, the rank tie-break) must be finite.
        # mission_efficiency is legitimately undefined (None) when no mission
        # completes -- e.g. the shipped baseline hard_large runs -- so it is
        # retained as-is and never treated as evidence of completeness.
        for name in PRIMARY_OUTCOMES + ("collision_frequency",):
            value = _run_metric(run, name)
            if not _is_finite_number(value):
                raise ValueError(f"{preset} seed {seed}: missing/non-finite metric {name}={value!r}")
    expected = {(p, s) for p in PRESETS for s in SEEDS}
    if set(seen) != expected:
        missing = sorted(expected - set(seen))
        extra = sorted(set(seen) - expected, key=repr)
        raise ValueError(f"incomplete evidence: missing runs {missing}, extra runs {extra}")


def _score_from_runs(runs: list[dict], *, require_complete: bool = True) -> dict:
    """Score runs. By default requires complete evidence (see _validate_complete_runs).

    Per-seed cells retain every SCORE_METRIC (detection, coverage, efficiency,
    completion, collisions), not only detection+completion.
    """
    if require_complete:
        _validate_complete_runs(runs)
    strict = require_complete
    overall = {}
    per_preset = {}
    per_seed: dict = {}

    for preset in PRESETS:
        preset_runs = [r for r in runs if r.get("preset") == preset]
        per_preset[preset] = {
            name: _mean(
                [_run_metric(r, name) for r in preset_runs],
                strict=strict and name != "mission_efficiency",
            )
            for name in SCORE_METRICS
        }
        per_seed[preset] = {}
        for r in preset_runs:
            if r.get("seed") is None:
                continue
            per_seed[preset][str(r["seed"])] = {name: _run_metric(r, name) for name in SCORE_METRICS}
    for name in SCORE_METRICS:
        overall[name] = _mean(
            [per_preset[p][name] for p in PRESETS],
            strict=strict and name != "mission_efficiency",
        )
    return {
        "score": overall,
        "per_preset": per_preset,
        "per_seed": per_seed,
        "run_count": len(runs),
    }


def deficit(metrics: dict, baseline: dict) -> float:
    """Weighted shortfall vs a BaselineExplorer target (metrics/baseline are per-preset dicts).

    Weights fixed by Part F: 0.40 detection / 0.25 coverage / 0.35 completion.
    Missing/non-finite values in either dict raise ValueError (incomplete evidence).
    """
    def shortfall(key: str) -> float:
        m, b = metrics.get(key), baseline.get(key)
        if not _is_finite_number(m):
            raise ValueError(f"deficit: missing/non-finite metric {key}={m!r}")
        if not _is_finite_number(b):
            raise ValueError(f"deficit: missing/non-finite baseline {key}={b!r}")
        return max(0.0, float(b) - float(m))

    return (
        0.40 * shortfall("survivor_detection_rate")
        + 0.25 * shortfall("exploration_coverage")
        + 0.35 * shortfall("mission_completion_rate")
    )


def _preset_metrics(score: dict, preset: str) -> dict:
    return ((score or {}).get("per_preset") or {}).get(preset) or {}


def presets_beating_baseline(score: dict) -> list[str]:
    """Presets beating BaselineExplorer on all three primary outcomes."""
    beating = []
    for preset in PRESETS:
        m, b = _preset_metrics(score, preset), BASELINE_TARGETS[preset]
        if all(m.get(k) is not None and m[k] > b[k] for k in PRIMARY_OUTCOMES):
            beating.append(preset)
    return beating


def per_preset_deficits(score: dict) -> dict:
    return {p: deficit(_preset_metrics(score, p), BASELINE_TARGETS[p]) for p in PRESETS}


def _acceptance_rank(score: dict) -> tuple:
    """Higher tuple is better: (1) presets beating baseline on all 3 outcomes,
    (2) smaller worst-preset deficit, (3) smaller total deficit,
    (4) larger positive margins vs baseline, (5) lower collision frequency."""
    deficits = per_preset_deficits(score)
    positive_margin = 0.0
    for preset in PRESETS:
        m, b = _preset_metrics(score, preset), BASELINE_TARGETS[preset]
        for key in PRIMARY_OUTCOMES:
            if m.get(key) is not None:
                positive_margin += max(0.0, m[key] - b[key])
    collision = (score.get("score") or {}).get("collision_frequency")
    return (
        len(presets_beating_baseline(score)),
        -max(deficits.values(), default=0.0),
        -sum(deficits.values()),
        positive_margin,
        -(collision if collision is not None else 1e18),
    )


def _claimed_improvement(new_score: dict, old_score: dict) -> tuple[str, str]:
    """Declared (preset, metric) claim: largest per-preset mean gain vs incumbent
    among primary outcomes. Deterministic tie-break: PRESETS then PRIMARY_OUTCOMES order."""
    best_preset, best_metric, best_gain = PRESETS[0], PRIMARY_OUTCOMES[0], None
    for preset in PRESETS:
        new_m, old_m = _preset_metrics(new_score, preset), _preset_metrics(old_score, preset)
        for key in PRIMARY_OUTCOMES:
            gain = float(new_m[key]) - float(old_m[key])
            if best_gain is None or gain > best_gain:
                best_preset, best_metric, best_gain = preset, key, gain
    return best_preset, best_metric


def _seed_support(
    new_score: dict,
    old_score: dict,
    claimed_preset: str | None = None,
    claimed_metric: str | None = None,
) -> dict:
    """Seed support for the *claimed* improvement only.

    A training seed supports the claim when its (claimed_preset, seed) candidate
    value on claimed_metric exceeds its reference: the incumbent's per-seed value
    for that metric when stored, else the BaselineExplorer target for that
    preset/metric. Acceptance requires >=2 of 3 training seeds supporting.
    When the claim is not declared, it is derived by _claimed_improvement().
    """
    if claimed_preset is None and claimed_metric is None:
        claimed_preset, claimed_metric = _claimed_improvement(new_score, old_score)
    elif claimed_preset is None or claimed_metric is None:
        raise ValueError("claimed_preset and claimed_metric must be given together")
    if claimed_preset not in PRESETS:
        raise ValueError(f"unknown claimed preset: {claimed_preset!r}")
    if claimed_metric not in PRIMARY_OUTCOMES:
        raise ValueError(f"claimed metric must be a primary outcome, got {claimed_metric!r}")
    new_seed, old_seed = new_score.get("per_seed") or {}, old_score.get("per_seed") or {}
    verdicts: dict[str, bool] = {}
    cells: dict[str, dict] = {}
    for seed in SEEDS:
        cand_cell = (new_seed.get(claimed_preset) or {}).get(str(seed)) or {}
        cand = cand_cell.get(claimed_metric)
        ref_cell = (old_seed.get(claimed_preset) or {}).get(str(seed))
        if ref_cell is None:
            ref = BASELINE_TARGETS[claimed_preset][claimed_metric]
            ref_source = "baseline_target"
        else:
            ref = ref_cell.get(claimed_metric)
            ref_source = "incumbent_per_seed"
        supports = _is_finite_number(cand) and _is_finite_number(ref) and float(cand) > float(ref)
        verdicts[str(seed)] = bool(supports)
        cells[str(seed)] = {
            "candidate": cand if _is_finite_number(cand) else None,
            "reference": ref if _is_finite_number(ref) else None,
            "reference_source": ref_source,
            "supports": bool(supports),
        }
    return {
        "per_seed": verdicts,
        "supporting_seeds": [int(s) for s, ok in verdicts.items() if ok],
        "claimed_preset": claimed_preset,
        "claimed_metric": claimed_metric,
        "cells": cells,
    }


def _evidence_problems(score: dict, label: str) -> list[str]:
    """Problems if `score` lacks complete per-preset/per-seed finite evidence."""
    problems: list[str] = []
    if not isinstance(score, dict):
        return [f"{label} score must be a dict"]
    if score.get("run_count") is not None and score.get("run_count") != 9:
        problems.append(f"{label} run_count must be 9 (got {score.get('run_count')!r})")
    # Primary outcomes + collisions must be finite; mission_efficiency may be
    # undefined (None) when no mission completes, as in the shipped baseline.
    required = PRIMARY_OUTCOMES + ("collision_frequency",)
    for preset in PRESETS:
        m = _preset_metrics(score, preset)
        for name in required:
            if not _is_finite_number(m.get(name)):
                problems.append(f"{label} {preset} missing/non-finite {name}={m.get(name)!r}")
        for seed in SEEDS:
            cell = ((score.get("per_seed") or {}).get(preset) or {}).get(str(seed))
            if not isinstance(cell, dict):
                problems.append(f"{label} {preset} seed {seed}: missing per-seed cell")
                continue
            for name in required:
                if not _is_finite_number(cell.get(name)):
                    problems.append(
                        f"{label} {preset} seed {seed} missing/non-finite {name}={cell.get(name)!r}"
                    )
    return problems


def acceptance_decision(
    new_score: dict,
    old_score: dict,
    claimed_preset: str | None = None,
    claimed_metric: str | None = None,
) -> tuple[bool, str, dict]:
    """Per-preset rank acceptance with safeguards and seed support. See playbook.

    Part F progress rule (in addition to rank): the worst-preset deficit must
    improve, OR a preset must be newly cleared (beats baseline on all three
    primary outcomes, not cleared by the incumbent) without worsening the
    worst-preset deficit. Clearing another preset while worsening the worst
    deficit is rejected.
    """
    evidence = _evidence_problems(new_score, "candidate") + _evidence_problems(old_score, "incumbent")
    # Best-effort info even on rejection; deficit() would raise on incomplete data.
    beating = presets_beating_baseline(new_score) if not evidence else []
    incumbent_beating = [] if evidence else presets_beating_baseline(old_score)
    try:
        deficits = per_preset_deficits(new_score)
    except Exception:  # noqa: BLE001 - incomplete evidence handled below
        deficits = {p: None for p in PRESETS}
    try:
        incumbent_deficits = per_preset_deficits(old_score)
    except Exception:  # noqa: BLE001
        incumbent_deficits = {p: None for p in PRESETS}
    violations = []
    if not evidence:
        for preset in PRESETS:
            new_m, old_m = _preset_metrics(new_score, preset), _preset_metrics(old_score, preset)
            for key, limit in (
                ("survivor_detection_rate", MAX_DETECTION_DROP),
                ("exploration_coverage", MAX_COVERAGE_DROP),
                ("mission_completion_rate", MAX_COMPLETION_DROP),
            ):
                drop = float(old_m[key]) - float(new_m[key])
                if drop > limit:
                    violations.append(f"{preset} {key} dropped {drop:.4f} vs incumbent (limit {limit})")
    claimed_p = claimed_m = None
    support = None
    if not evidence:
        if claimed_preset is None and claimed_metric is None:
            claimed_p, claimed_m = _claimed_improvement(new_score, old_score)
        else:
            claimed_p, claimed_m = claimed_preset, claimed_metric
        support = _seed_support(new_score, old_score, claimed_p, claimed_m)
    newly_cleared = sorted(set(beating) - set(incumbent_beating))
    worst_new = max(deficits.values()) if deficits and all(v is not None for v in deficits.values()) else None
    worst_old = (
        max(incumbent_deficits.values())
        if incumbent_deficits and all(v is not None for v in incumbent_deficits.values())
        else None
    )
    info = {
        "per_preset_completion": {p: _preset_metrics(new_score, p).get("mission_completion_rate") for p in PRESETS},
        "deficits": deficits,
        "incumbent_deficits": incumbent_deficits,
        "worst_preset_deficit": worst_new,
        "incumbent_worst_preset_deficit": worst_old,
        "presets_beating_baseline": beating,
        "incumbent_presets_beating_baseline": incumbent_beating,
        "newly_cleared_presets": newly_cleared,
        "presets_beating_baseline_count": len(beating),
        "per_seed": new_score.get("per_seed"),
        "seed_support": support,
        "claimed_preset": claimed_p,
        "claimed_metric": claimed_m,
        "evidence_problems": evidence,
        "safeguard_violations": violations,
        "rank_new": list(_acceptance_rank(new_score)) if not evidence else None,
        "rank_incumbent": list(_acceptance_rank(old_score)) if not evidence else None,
    }
    if evidence:
        return False, "rejected: incomplete evidence: " + "; ".join(evidence), info
    if violations:
        return False, "rejected: safeguard(s): " + "; ".join(violations), info
    if not _acceptance_rank(new_score) > _acceptance_rank(old_score):
        return False, (
            f"rejected: rank not better than incumbent (presets beating baseline "
            f"{len(beating)}/3, worst-preset deficit {worst_new:.4f} vs "
            f"incumbent {worst_old:.4f}, total deficit "
            f"{sum(deficits.values()):.4f} vs {sum(incumbent_deficits.values()):.4f})"
        ), info
    worst_improved = worst_new < worst_old
    worst_worsened = worst_new > worst_old
    if not (worst_improved or (newly_cleared and not worst_worsened)):
        return False, (
            f"rejected: worst-preset deficit {worst_new:.4f} vs incumbent {worst_old:.4f} "
            f"(newly cleared presets: {newly_cleared or 'none'}); Part F requires worst-deficit "
            "improvement, or a newly cleared preset without worsening the worst deficit"
        ), info
    if len(support["supporting_seeds"]) < 2:
        return False, (
            f"rejected: seed support {support['supporting_seeds']} (<2 of 3 seeds support "
            f"claimed improvement {claimed_p}/{claimed_m}; rule in _seed_support)"
        ), info
    return True, (
        f"accepted: rank beats incumbent (presets beating baseline {len(beating)}/3: "
        f"{', '.join(beating) or 'none'}, worst-preset deficit {worst_new:.4f}, "
        f"total deficit {sum(deficits.values()):.4f}); seed support "
        f"{support['supporting_seeds']} (>=2 of 3 for claimed {claimed_p}/{claimed_m})"
    ), info


def load_baseline() -> dict:
    if not BASELINE_SUMMARY.exists():
        fail(f"missing baseline summary {BASELINE_SUMMARY}")
    data = json.loads(BASELINE_SUMMARY.read_text())
    runs = []
    for entry in data.get("runs", []):
        if not isinstance(entry, dict):
            continue
        if "selected_validation_metrics" not in entry:
            continue
        runs.append(entry)
    if len(runs) < 9:
        fail(f"expected 9 baseline runs in {BASELINE_SUMMARY}, found {len(runs)}")
    return _score_from_runs(runs)


def score_from_logs(run_dirs: list[Path], *, require_complete: bool = True) -> dict:
    runs = []
    for run_dir, preset, seed in run_dirs:
        log_path = run_dir / "training_log.json"
        if not log_path.exists():
            raise RuntimeError(f"missing training log: {log_path}")
        log = json.loads(log_path.read_text())
        best = log.get("best_validation") or {}
        metrics = {
            k: (v.get("mean") if isinstance(v, dict) else v)
            for k, v in (best.get("metrics") or {}).items()
        }
        if not metrics:
            raise RuntimeError(f"no best_validation metrics in {log_path}")
        runs.append({
            "preset": preset,
            "seed": seed,
            "selected_validation_metrics": metrics,
            "episode_count": best.get("episode_count"),
            "excluded_episode_count": best.get("excluded_episode_count"),
        })
    return _score_from_runs(runs, require_complete=require_complete)


def is_better(new: dict, old: dict) -> bool:
    """Backward-compat wrapper: per-preset rank only (no safeguards/seed support).

    The acceptance path uses acceptance_decision(); this remains for any callers
    that only need the rank comparison."""
    return _acceptance_rank(new) > _acceptance_rank(old)


# ------------------------------------------------------------------ guardrail


def check_guarded(state: dict) -> list[str]:
    problems = []
    for rel, expected in state.get("guarded", {}).items():
        path = REPO / rel
        if not path.exists():
            problems.append(f"missing {rel}")
        elif sha256(path) != expected:
            problems.append(f"modified {rel}")
    return problems


def resolved_training_config(config_path: Path | str | None = None) -> dict:
    """Explicitly resolved experiment config: path, file sha256, and parsed YAML.

    Recorded verbatim in job/result records so a matched-budget claim is tied to
    the exact config that was launched, not to whatever the default YAML says now.
    """
    path = Path(config_path) if config_path is not None else TRAINING_CONFIG
    import yaml

    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"training config {path} must be a mapping")
    return {"path": str(path), "sha256": sha256(path), "config": data}


def check_training_config(
    config_path: Path | str | None = None,
    *,
    required_steps: int = REQUIRED_FULL_STEPS,
) -> list[str]:
    """Matched-budget check on the *explicit* experiment config.

    Requires exactly `required_steps` (300,000 by default) total environment
    steps and exactly 30 validation scenarios. Larger budgets may be valid
    experiments, but they are not matched-budget comparisons and are rejected
    here rather than silently accepted via a >= check on the default YAML.
    """
    path = Path(config_path) if config_path is not None else TRAINING_CONFIG
    problems = []
    try:
        data = resolved_training_config(path)["config"]
    except Exception as exc:  # noqa: BLE001
        return [f"cannot read explicit training config {path}: {exc}"]
    steps = data.get("total_environment_steps")
    if isinstance(steps, bool) or steps != required_steps:
        problems.append(
            f"total_environment_steps must be exactly {required_steps} in explicit "
            f"config {path} for a matched-budget campaign (got {steps!r})"
        )
    scenarios = data.get("validation_scenario_count")
    if scenarios != REQUIRED_VALIDATION_SCENARIOS:
        problems.append(
            f"validation_scenario_count must be {REQUIRED_VALIDATION_SCENARIOS} (got {scenarios!r})"
        )
    return problems


# --------------------------------------------------------------------- init


def cmd_init(args: argparse.Namespace) -> int:
    if STATE_PATH.exists() and not args.force:
        fail("overnight/state.json already exists (use --force to reinitialise)")
    dirty = git("status", "--porcelain", "--untracked-files=no").stdout.strip()
    if dirty:
        fail(
            "working tree has tracked modifications; commit or stash changes before init:\n"
            + dirty
        )
    stop_at = parse_stop_at(args.stop_at)
    if stop_at <= now():
        fail("stop time must be in the future")
    base_commit = git("rev-parse", "HEAD").stdout.strip()
    branch = args.branch or f"overnight/{now():%Y-%m-%d}"
    existing = git("branch", "--list", branch).stdout.strip()
    if existing:
        git("switch", branch)
    else:
        git("switch", "-c", branch)
    OV.mkdir(parents=True, exist_ok=True)
    (OV / ".gitignore").write_text("*\n")
    for directory in (RUNS_DIR, PATCHES_DIR, LOGS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    playbook_src = REPO / "scripts" / "overnight_playbook.md"
    if playbook_src.exists():
        shutil.copyfile(playbook_src, OV / "PLAYBOOK.md")
    guarded = {rel: sha256(REPO / rel) for rel in GUARDED if (REPO / rel).exists()}
    missing = [rel for rel in GUARDED if rel not in guarded]
    if missing:
        fail("guarded files missing: " + ", ".join(missing))
    baseline = load_baseline()
    state = {
        "created_at": iso(now()),
        "stop_at": iso(stop_at),
        "branch": branch,
        "base_commit": base_commit,
        "guarded": guarded,
        "baseline_file_sha": sha256(BASELINE_SUMMARY),
        "baseline": baseline,
        "best": baseline,
        "best_exp": None,
        "best_label": "baseline",
        "experiments": 0,
        "accepted": 0,
        "job": None,
    }
    save_state(state)
    EXPERIMENTS_PATH.touch()
    print(f"initialised on branch {branch} (base {base_commit[:10]})")
    print(f"stop at {iso(stop_at)}")
    print(
        "baseline validation: detection={} coverage={} completion={} efficiency={}".format(
            _fmt(baseline["score"].get("survivor_detection_rate")),
            _fmt(baseline["score"].get("exploration_coverage")),
            _fmt(baseline["score"].get("mission_completion_rate")),
            _fmt(baseline["score"].get("mission_efficiency")),
        )
    )
    return 0


# ------------------------------------------------------------------- status


def _fmt(v: float | None, digits: int = 4) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{digits}f}"


def _read_jsonl() -> list[dict]:
    if not EXPERIMENTS_PATH.exists():
        return []
    rows = []
    for line in EXPERIMENTS_PATH.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _finalize(state: dict, exp_id: int, result: dict) -> None:
    """Idempotently record a finished experiment into state + jsonl."""
    if state.get("job") and state["job"].get("id") == exp_id:
        state["job"] = None
    rows = _read_jsonl()
    if not any(r.get("id") == exp_id for r in rows):
        with EXPERIMENTS_PATH.open("a") as handle:
            handle.write(json.dumps(result, sort_keys=True) + "\n")
    state["experiments"] = max(state.get("experiments", 0), exp_id)
    if result.get("status") == "accepted":
        state["best"] = result["new_score"]
        state["best_exp"] = exp_id
        state["best_label"] = result.get("label", "")
        state["accepted"] = state.get("accepted", 0) + 1
    save_state(state)
    write_report(state)


def _worktree_patch_text() -> str:
    patch = git("diff", "HEAD", "--", "src", "configs").stdout
    untracked = git(
        "ls-files", "--others", "--exclude-standard", "--", "src", "configs"
    ).stdout
    if untracked.strip():
        patch += "\n# untracked files:\n# " + "\n# ".join(untracked.split())
    return patch


def _experiment_patch_sha256(exp_id: int | None) -> str | None:
    if exp_id is None:
        return None
    path = PATCHES_DIR / f"exp_{exp_id:03d}.patch"
    return sha256(path) if path.exists() else None


def _revert_worktree(exp_id: int | None = None) -> None:
    """Revert src/configs experiment diff -- guarded, never destructive on dirty trees.

    Hard guard: if `src`/`configs` are dirty, refuse (raise RuntimeError) unless
    the current diff exactly matches the recorded experiment snapshot patch for
    `exp_id` (the harness-owned diff taken at launch). A bare _revert_worktree()
    therefore refuses on any dirty tree: uncommitted work is never silently
    destroyed by checkout/clean. Callers handling a known experiment pass its id.
    """
    dirty = git("status", "--porcelain", "--", "src", "configs").stdout.strip()
    if dirty:
        expected = _experiment_patch_sha256(exp_id)
        current = hashlib.sha256(_worktree_patch_text().encode()).hexdigest()
        if expected is None or current != expected:
            raise RuntimeError(
                "refusing to revert dirty worktree (src/configs have uncommitted "
                f"changes not matching the recorded experiment patch):\n{dirty}\n"
                "Inspect/commit/stash those changes manually; _revert_worktree "
                "never destroys uncommitted work."
            )
    git("checkout", "HEAD", "--", "src", "configs")
    git("clean", "-fdq", "--", "src", "configs")


def _reap_interrupted(state: dict) -> bool:
    job = state.get("job")
    if not job:
        return False
    exp_id = job["id"]
    exp_dir = RUNS_DIR / f"exp_{exp_id:03d}"
    result_path = exp_dir / "result.json"
    if result_path.exists():
        _finalize(state, exp_id, json.loads(result_path.read_text()))
        return True
    pid = job.get("pid")
    if isinstance(pid, int) and _pid_alive(pid):
        return False
    _revert_worktree(exp_id)
    result = {
        "id": exp_id,
        "label": job.get("label", ""),
        "kind": job.get("kind", "full"),
        "status": "failed",
        "reason": "job process died before finishing; worktree reverted",
        "finished_at": iso(now()),
    }
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True))
    _finalize(state, exp_id, result)
    return True


def _progress_line(exp_id: int) -> str:
    path = RUNS_DIR / f"exp_{exp_id:03d}" / "progress.txt"
    if path.exists():
        return path.read_text().strip()
    return "starting"


def cmd_status(args: argparse.Namespace) -> int:
    state = load_state()
    _reap_interrupted(state)
    state = load_state()
    problems = check_guarded(state)
    if sha256(BASELINE_SUMMARY) != state.get("baseline_file_sha"):
        problems.append("modified baseline summary (results/training_runs_summary.json)")
    current = now()
    stop_at = datetime.fromisoformat(state["stop_at"])
    remaining = stop_at - current
    minutes_left = int(remaining.total_seconds() // 60)
    baseline = state["baseline"]["score"]
    best = state["best"]["score"]
    rows = _read_jsonl()
    lines = []
    lines.append(
        f"now={iso(current)} stop_at={state['stop_at']} remaining={minutes_left}min "
        f"branch={state['branch']} head={git('rev-parse', '--short', 'HEAD').stdout.strip()}"
    )
    lines.append(
        "guarded=" + ("OK" if not problems else "VIOLATION: " + "; ".join(problems))
        + f" stop_file={'yes' if STOP_PATH.exists() else 'no'}"
    )
    lines.append(
        f"baseline: detection={_fmt(baseline.get('survivor_detection_rate'))} "
        f"coverage={_fmt(baseline.get('exploration_coverage'))} "
        f"completion={_fmt(baseline.get('mission_completion_rate'))} "
        f"efficiency={_fmt(baseline.get('mission_efficiency'))}"
    )
    lines.append(
        f"best ({state.get('best_label') or 'baseline'}"
        + (f", exp {state['best_exp']}" if state.get("best_exp") else "")
        + "): "
        f"detection={_fmt(best.get('survivor_detection_rate'))} "
        f"coverage={_fmt(best.get('exploration_coverage'))} "
        f"completion={_fmt(best.get('mission_completion_rate'))} "
        f"efficiency={_fmt(best.get('mission_efficiency'))} "
        f"presets_beating_baseline={presets_beating_baseline(state['best'])} "
        f"deficits={ {p: round(v, 4) for p, v in per_preset_deficits(state['best']).items()} }"
    )
    for preset in PRESETS:
        pb = state["baseline"]["per_preset"][preset]
        pn = state["best"]["per_preset"][preset]
        lines.append(
            f"  {preset}: detection {_fmt(pb.get('survivor_detection_rate'))} -> "
            f"{_fmt(pn.get('survivor_detection_rate'))}, coverage "
            f"{_fmt(pb.get('exploration_coverage'))} -> {_fmt(pn.get('exploration_coverage'))}, "
            f"completion {_fmt(pb.get('mission_completion_rate'))} -> "
            f"{_fmt(pn.get('mission_completion_rate'))}, "
            f"efficiency {_fmt(pb.get('mission_efficiency'))} -> {_fmt(pn.get('mission_efficiency'))}, "
            f"deficit {_fmt(per_preset_deficits(state['best'])[preset])}"
        )
    lines.append(f"experiments={state.get('experiments', 0)} accepted={state.get('accepted', 0)}")
    job = state.get("job")
    if job:
        lines.append(
            f"job: RUNNING exp {job['id']:03d} pid={job.get('pid')} label={job.get('label')!r} "
            f"progress=[{_progress_line(job['id'])}]"
        )
    else:
        lines.append("job: none")
    if rows:
        lines.append("recent experiments:")
        for r in rows[-5:]:
            score = (r.get("new_score") or {}).get("score", {})
            lines.append(
                f"  exp {r.get('id'):03d} {r.get('status')}: det={_fmt(score.get('survivor_detection_rate'))} "
                f"cov={_fmt(score.get('exploration_coverage'))} "
                f"completion={_fmt(score.get('mission_completion_rate'))} label={r.get('label', '')!r}"
            )
    else:
        lines.append("recent experiments: none")
    print("\n".join(lines))
    return 0


# ---------------------------------------------------------------------- run


def _snapshot_patch(exp_id: int) -> None:
    (PATCHES_DIR / f"exp_{exp_id:03d}.patch").write_text(_worktree_patch_text())


def _clean_env() -> dict:
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def cmd_run(args: argparse.Namespace) -> int:
    state = load_state()
    _reap_interrupted(state)
    state = load_state()
    if STOP_PATH.exists():
        fail("STOP file exists; not launching new experiments")
    if state.get("job"):
        fail(f"a job is already running (exp {state['job']['id']:03d}); wait for it")
    if now() >= datetime.fromisoformat(state["stop_at"]):
        fail("stop time reached; run `check`, `report`, and finish")
    problems = check_guarded(state)
    if problems:
        fail("guardrail violation: " + "; ".join(problems) + " -- restore change with `git checkout -- <file>`")
    if sha256(BASELINE_SUMMARY) != state.get("baseline_file_sha"):
        fail("guardrail violation: baseline summary was modified; restore it with `git checkout -- results/training_runs_summary.json`")
    resolved_config = None
    if not args.smoke:
        cfg_problems = check_training_config(TRAINING_CONFIG)
        if cfg_problems:
            fail("invalid training config: " + "; ".join(cfg_problems))
        resolved_config = resolved_training_config(TRAINING_CONFIG)

    exp_id = state.get("experiments", 0) + 1
    if any(p.exists() for p in (RUNS_DIR / f"exp_{exp_id:03d}", PATCHES_DIR / f"exp_{exp_id:03d}.patch")):
        fail(f"artifacts for exp {exp_id:03d} already exist; check overnight/runs")
    exp_dir = RUNS_DIR / f"exp_{exp_id:03d}"
    exp_dir.mkdir(parents=True)
    _snapshot_patch(exp_id)

    if args.smoke:
        saved = {rel: (REPO / rel).read_bytes() for rel in ("configs/training_default.yaml",)}
        # smoke writes its own tiny config so the real one is untouched
        smoke_cfg = exp_dir / "smoke_config.yaml"
        smoke_cfg.write_text(
            "preset: default\nseed: 0\ntotal_environment_steps: 2048\nnum_envs: 4\n"
            "rollout_steps: 32\nlearning_rate: 0.0003\ndiscount: 0.99\ngae_lambda: 0.95\n"
            "clip_range: 0.2\nepochs: 1\nminibatches: 2\nentropy_coef: 0.01\n"
            "value_coef: 0.5\nmax_grad_norm: 0.5\nvalidation_interval_steps: 1024\n"
            "validation_scenario_count: 2\nvalidate_at_start: true\n"
        )
        del saved

    log_path = LOGS_DIR / f"exp_{exp_id:03d}.log"
    log_handle = log_path.open("w")
    command = [sys.executable, str(REPO / "scripts" / "overnight.py"), "_execute", str(exp_id)]
    if args.smoke:
        command += ["--smoke"]
    if shutil.which("systemd-inhibit") and not args.no_inhibit:
        command = [
            "systemd-inhibit",
            "--what=idle:sleep",
            "--mode=block",
            "--who=AeroMARL overnight",
            "--why=run overnight RL experiment",
            *command,
        ]
    proc = subprocess.Popen(
        command,
        cwd=str(REPO),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=_clean_env(),
        close_fds=True,
    )
    job = {
        "id": exp_id,
        "pid": proc.pid,
        "label": args.label,
        "kind": "smoke" if args.smoke else "full",
        "started_at": iso(now()),
        "log": str(log_path),
        "resolved_training_config": resolved_config,
    }
    state["job"] = job
    save_state(state)
    (exp_dir / "job.json").write_text(json.dumps(job, indent=2, sort_keys=True))
    print(f"launched exp {exp_id:03d} pid={proc.pid} label={args.label!r} log={log_path}")
    print("poll with: sleep 240; uv run python scripts/overnight.py status")
    return 0


def _write_progress(exp_id: int, text: str) -> None:
    (RUNS_DIR / f"exp_{exp_id:03d}" / "progress.txt").write_text(text)


def cmd_execute(args: argparse.Namespace) -> int:
    exp_id = args.exp_id
    exp_dir = RUNS_DIR / f"exp_{exp_id:03d}"
    state = load_state()
    job = state.get("job") or {}
    label = job.get("label", "")
    smoke = args.smoke
    result: dict = {
        "id": exp_id,
        "label": label,
        "kind": "smoke" if smoke else "full",
        "started_at": job.get("started_at") or iso(now()),
    }
    try:
        if smoke:
            runs = [("default", 0)]
            results = []
            for preset, seed in runs:
                run_dir = exp_dir / f"{preset}_seed_{seed}"
                _write_progress(exp_id, f"training {preset} seed {seed} (smoke)")
                cmd = [
                    sys.executable,
                    str(REPO / "scripts" / "train.py"),
                    "--config",
                    str(exp_dir / "smoke_config.yaml"),
                    "--preset",
                    preset,
                    "--seed",
                    str(seed),
                    "--device",
                    "cpu",
                    "--results-dir",
                    str(run_dir),
                ]
                with (run_dir.parent / f"{preset}_seed_{seed}.log").open("w") as log:
                    completed = subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, timeout=900)
                if completed.returncode != 0:
                    raise RuntimeError(f"smoke training failed rc={completed.returncode}")
                results.append((run_dir, preset, seed))
            score = score_from_logs(results, require_complete=False)
            result.update(
                status="rejected",
                reason="smoke run: plumbing test only, never accepted",
                new_score=score,
                finished_at=iso(now()),
            )
            _revert_worktree(exp_id)
            (exp_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True))
            _finalize(load_state(), exp_id, result)
            return 0

        # ---- full experiment ------------------------------------------------
        problems = check_guarded(state)
        if problems:
            raise RuntimeError("guardrail violation: " + "; ".join(problems))
        cfg_problems = check_training_config(TRAINING_CONFIG)
        if cfg_problems:
            raise RuntimeError("invalid training config: " + "; ".join(cfg_problems))
        result["resolved_training_config"] = resolved_training_config(TRAINING_CONFIG)
        results = []
        total = len(PRESETS) * len(SEEDS)
        index = 0
        for preset in PRESETS:
            for seed in SEEDS:
                index += 1
                run_dir = exp_dir / f"{preset}_seed_{seed}"
                _write_progress(exp_id, f"{index}/{total} training {preset} seed {seed}")
                cmd = [
                    sys.executable,
                    str(REPO / "scripts" / "train.py"),
                    "--config",
                    str(TRAINING_CONFIG),
                    "--preset",
                    preset,
                    "--seed",
                    str(seed),
                    "--device",
                    "cuda",
                    "--results-dir",
                    str(run_dir),
                ]
                with (exp_dir / f"{preset}_seed_{seed}.log").open("w") as log:
                    completed = subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, timeout=3600)
                if completed.returncode != 0:
                    tail = (exp_dir / f"{preset}_seed_{seed}.log").read_text()[-1500:]
                    raise RuntimeError(f"training failed for {preset} seed {seed}:\n{tail}")
                results.append((run_dir, preset, seed))
        _write_progress(exp_id, "scoring")
        score = score_from_logs(results)
        current_state = load_state()
        baseline_before = current_state["best"]
        improved, accept_reason, accept_info = acceptance_decision(score, baseline_before)
        result["new_score"] = score
        result["previous_score"] = baseline_before
        result["acceptance"] = accept_info
        result["per_preset_completion"] = accept_info["per_preset_completion"]
        result["deficits"] = accept_info["deficits"]
        result["presets_beating_baseline"] = accept_info["presets_beating_baseline"]
        result["per_seed"] = accept_info["per_seed"]
        result["finished_at"] = iso(now())
        if improved:
            git("add", "-A", "--", "src", "configs")
            status_after = git("status", "--porcelain", "--", "src", "configs").stdout.strip()
            if status_after:
                git(
                    "commit",
                    "-m",
                    f"overnight exp {exp_id:03d}: {label}\n\n{accept_reason}",
                )
                result["status"] = "accepted"
                result["commit"] = git("rev-parse", "HEAD").stdout.strip()
                result["reason"] = accept_reason
            else:
                result["status"] = "rejected"
                result["reason"] = "no code/config change in worktree"
                _revert_worktree(exp_id)
        else:
            result["status"] = "rejected"
            result["reason"] = accept_reason
            _revert_worktree(exp_id)
        (exp_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True))
        _finalize(load_state(), exp_id, result)
        return 0
    except Exception as exc:  # noqa: BLE001
        try:
            _revert_worktree(exp_id)
        except Exception:  # noqa: BLE001 -- dirty-tree guard: leave worktree untouched
            pass
        result.update(
            status="failed",
            reason=str(exc)[:2000],
            finished_at=iso(now()),
        )
        try:
            (exp_dir / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True))
            _finalize(load_state(), exp_id, result)
        except Exception:  # noqa: BLE001
            pass
        print(f"exp {exp_id:03d} failed: {exc}", file=sys.stderr)
        return 1


# -------------------------------------------------------------------- check


def cmd_check(args: argparse.Namespace) -> int:
    state = load_state()
    if STOP_PATH.exists():
        print("PASS: STOP file present")
        write_report(state)
        return 0
    if now() >= datetime.fromisoformat(state["stop_at"]):
        print(f"PASS: deadline {state['stop_at']} reached")
        write_report(state)
        return 0
    remaining = datetime.fromisoformat(state["stop_at"]) - now()
    print(
        f"CONTINUE: {int(remaining.total_seconds() // 60)} min left; "
        "run one more overnight.py run experiment"
    )
    return 1


def cmd_stop(args: argparse.Namespace) -> int:
    OV.mkdir(parents=True, exist_ok=True)
    STOP_PATH.write_text(iso(now()) + "\n")
    print("STOP created; running experiments will finish, no new ones will start")
    return 0


# ------------------------------------------------------------------- report


def _write_result_table(lines: list[str], score: dict, prefix: str) -> None:
    s = score.get("score") or {}
    lines.append(
        f"{prefix} detection={_fmt(s.get('survivor_detection_rate'))} "
        f"coverage={_fmt(s.get('exploration_coverage'))} "
        f"completion={_fmt(s.get('mission_completion_rate'))} "
        f"efficiency={_fmt(s.get('mission_efficiency'))} "
        f"presets_beating_baseline={presets_beating_baseline(score)} "
        f"deficits={ {p: round(v, 4) for p, v in per_preset_deficits(score).items()} }"
    )


def write_report(state: dict | None = None) -> None:
    if state is None:
        state = load_state()
    rows = _read_jsonl()
    lines = ["# AeroMARL overnight report", ""]
    lines.append(f"- branch: `{state['branch']}`")
    lines.append(f"- base commit: `{state['base_commit']}`")
    lines.append(f"- stop_at: {state['stop_at']}")
    lines.append(f"- experiments: {state.get('experiments', 0)}, accepted: {state.get('accepted', 0)}")
    lines.append(f"- best: {state.get('best_label')} (exp {state.get('best_exp')})")
    lines.append("")
    lines.append("## Validation summary (seeds 5000-5029, 3 training seeds per preset)")
    _write_result_table(lines, state["baseline"], "baseline:")
    _write_result_table(lines, state["best"], "best: ")
    for preset in PRESETS:
        pb = state["baseline"]["per_preset"][preset]
        pn = state["best"]["per_preset"][preset]
        lines.append(
            f"- {preset}: detection {_fmt(pb.get('survivor_detection_rate'))} -> "
            f"{_fmt(pn.get('survivor_detection_rate'))}, coverage "
            f"{_fmt(pb.get('exploration_coverage'))} -> {_fmt(pn.get('exploration_coverage'))}, "
            f"completion {_fmt(pb.get('mission_completion_rate'))} -> "
            f"{_fmt(pn.get('mission_completion_rate'))}, "
            f"efficiency {_fmt(pb.get('mission_efficiency'))} -> {_fmt(pn.get('mission_efficiency'))}, "
            f"deficit {_fmt(per_preset_deficits(state['best'])[preset])}"
        )
    problems = check_guarded(state)
    baseline_changed = sha256(BASELINE_SUMMARY) != state.get("baseline_file_sha")
    lines.append("")
    lines.append("## Guardrails")
    lines.append(
        "guarded files: " + ("OK" if not problems and not baseline_changed else "VIOLATION: " + "; ".join(problems))
    )
    lines.append("")
    lines.append("## Experiments")
    if not rows:
        lines.append("none")
    for r in rows:
        score = (r.get("new_score") or {}).get("score", {})
        lines.append(
            f"- exp {r.get('id'):03d} **{r.get('status')}** ({r.get('kind', 'full')}): "
            f"{r.get('label', '')!r} -- detection={_fmt(score.get('survivor_detection_rate'))} "
            f"coverage={_fmt(score.get('exploration_coverage'))} "
            f"completion={_fmt(score.get('mission_completion_rate'))} "
            f"efficiency={_fmt(score.get('mission_efficiency'))} "
            f"reason={r.get('reason', '')!r}"
            + (f" commit={r.get('commit', '')[:10]}" if r.get("commit") else "")
        )
    lines.append("")
    lines.append("## Morning checklist")
    lines.append("- [ ] review `git log --oneline` and accepted diffs on this branch")
    lines.append("- [ ] `uv run pytest`")
    lines.append("- [ ] `uv run python scripts/overnight.py promote` (copies best checkpoints into results/train_<preset>_seed_<seed>)")
    lines.append("- [ ] `uv run python scripts/run_final_evaluation.py --device cuda` (untouched test split, once)")
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines))


# ------------------------------------------------------------------ promote


def cmd_promote(args: argparse.Namespace) -> int:
    state = load_state()
    exp_id = state.get("best_exp")
    if exp_id is None:
        print("no accepted experiment; nothing to promote")
        return 0
    src_root = RUNS_DIR / f"exp_{exp_id:03d}"
    for preset in PRESETS:
        for seed in SEEDS:
            src = src_root / f"{preset}_seed_{seed}"
            dst = REPO / "results" / f"train_{preset}_seed_{seed}"
            if not (src / "checkpoint.pt").exists():
                fail(f"missing checkpoint in {src}")
            dst.mkdir(parents=True, exist_ok=True)
            for name in ("checkpoint.pt", "training_log.json", "updates.csv", "validation_metrics.csv", "learning_curves.png"):
                if (src / name).exists():
                    shutil.copyfile(src / name, dst / name)
    print(f"promoted exp {exp_id:03d} artifacts into results/train_<preset>_seed_<seed>")
    print("next: uv run python scripts/run_final_evaluation.py --device cuda")
    return 0


# ---------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Deterministic overnight AeroMARL experiment harness")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init")
    p_init.add_argument("--stop-at", required=True, help="HH:MM local time (next occurrence) or ISO datetime")
    p_init.add_argument("--branch", default=None)
    p_init.add_argument("--force", action="store_true")
    p_init.set_defaults(func=cmd_init)

    p_status = sub.add_parser("status")
    p_status.set_defaults(func=cmd_status)

    p_run = sub.add_parser("run")
    p_run.add_argument("--label", required=True)
    p_run.add_argument("--smoke", action="store_true")
    p_run.add_argument("--no-inhibit", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_exec = sub.add_parser("_execute")
    p_exec.add_argument("exp_id", type=int)
    p_exec.add_argument("--smoke", action="store_true")
    p_exec.set_defaults(func=cmd_execute)

    p_check = sub.add_parser("check")
    p_check.set_defaults(func=cmd_check)

    p_stop = sub.add_parser("stop")
    p_stop.set_defaults(func=cmd_stop)

    p_report = sub.add_parser("report")
    p_report.set_defaults(func=lambda a: (write_report(), print(REPORT_PATH.read_text()), 0)[-1])

    p_promote = sub.add_parser("promote")
    p_promote.set_defaults(func=cmd_promote)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
