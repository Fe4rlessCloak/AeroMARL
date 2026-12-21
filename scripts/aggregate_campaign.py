#!/usr/bin/env python3
"""Aggregate a completed AeroMARL training campaign (issue #22 experiments).

An *experiment directory* contains one subdirectory per run::

    <experiment_dir>/<preset>_seed<N>/training_log.json

with ``preset`` in {default, hard_medium, hard_large} and ``N`` in {0, 1, 2}
(the overnight harness spells this ``<preset>_seed_<N>`` and ``train.py``
defaults to ``train_<preset>_seed_<N>``; both spellings are accepted, but a
complete campaign is exactly the 3 presets x 3 seeds).

For every run the metrics of the single *best-validation* record are used
(``best_validation.metrics.<name>.mean`` in ``training_log.json`` -- the same
record ``scripts/overnight.py:score_from_logs`` and the shipped baseline
summary use).  Per-field maxima over the ``validations`` history are never
used: if the log's best record differs across fields, the log's own
best/selection record wins for every field.

Outputs
-------
Read or write JSON for the candidate campaign (and, with
``--incumbent-dir``, the Part F acceptance decision vs a previous campaign in
the same layout):

* per preset: mean detection / coverage / mission efficiency / collisions,
  completion pooled equally across seeds (``1 - excluded/episodes`` over the
  pooled 90 episodes), completed/excluded/episode counts, and per-seed values;
* deficit vs the BaselineExplorer validation targets (Part F weights
  0.40 detection / 0.25 coverage / 0.35 completion), worst-preset and total
  deficit, and the presets clearing the baseline on all three outcomes;
* with ``--incumbent-dir``: the Part F acceptance decision (worst-preset
  deficit must improve, or a preset newly clears all three without worsening
  the worst deficit; no preset drops >0.03 detection/coverage or >0.05
  completion; >=2/3 seeds support the claimed improvement), including the
  rank tuples for candidate and incumbent.

Acceptance logic is *reused* from ``scripts/overnight.py`` when that module
imports cleanly (it has no import-time side effects beyond constants):
``_score_from_runs``, ``deficit``, ``per_preset_deficits``,
``presets_beating_baseline``, ``_acceptance_rank`` and
``acceptance_decision``.  A faithful local reimplementation is kept as a
fallback for the (currently hypothetical) case where ``overnight.py`` cannot
be imported.

Incomplete evidence is rejected loudly (non-zero exit): missing/duplicated
runs, a run directory that looks like a run but does not parse, wrong
validation scenario count (must be 30 per run), invalid excluded counts, or
missing/non-finite primary metrics (detection, coverage, completion derived
from counts, collisions).  ``mission_efficiency`` is the exception: it is
legitimately ``None`` when no mission completes, so it is averaged over the
finite per-seed values and reported as ``null`` when none are finite.

stdout carries pure JSON (so it can be piped to ``jq`` / parsed directly);
the readable table is printed to stderr and also embedded in the JSON under
``"table"``.  Use ``--output`` to additionally write the JSON to a file, and
``--no-table`` to suppress the stderr table.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OVERNIGHT_PATH = Path(__file__).resolve().parent / "overnight.py"

PRESETS = ("default", "hard_medium", "hard_large")
SEEDS = (0, 1, 2)
REQUIRED_VALIDATION_SCENARIOS = 30

PRIMARY_OUTCOMES = (
    "survivor_detection_rate",
    "exploration_coverage",
    "mission_completion_rate",
)
SCORE_METRICS = (
    "survivor_detection_rate",
    "exploration_coverage",
    "mission_efficiency",
    "mission_completion_rate",
    "collision_frequency",
)
# Part F acceptance safeguards vs the incumbent (mirrors overnight.py).
MAX_DETECTION_DROP = 0.03
MAX_COVERAGE_DROP = 0.03
MAX_COMPLETION_DROP = 0.05

# Measured BaselineExplorer validation targets (30 scenarios/preset).
# Precise values mirror overnight.BASELINE_TARGETS when importable; the
# collision reference values below are display-only (not part of deficit).
_FALLBACK_BASELINE_TARGETS = {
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
BASELINE_COLLISION_TARGETS = {
    "default": 182.93,
    "hard_medium": 169.87,
    "hard_large": 288.27,
}

_RUN_DIR_RE = re.compile(
    r"^(?:train_)?(?P<preset>default|hard_medium|hard_large)_seed_?(?P<seed>[0-2])$"
)


def _load_overnight():
    """Import scripts/overnight.py as ``_aero_overnight`` if it loads cleanly.

    overnight.py only defines constants/functions at import time (its CLI is
    behind ``__main__``), so importing it here touches no GPU, files, or git.
    Returns None when anything about the import fails; callers then fall back
    to the local reimplementations below.
    """
    try:
        spec = importlib.util.spec_from_file_location("_aero_overnight", OVERNIGHT_PATH)
        if spec is None or spec.loader is None:
            return None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        required = (
            "_score_from_runs",
            "deficit",
            "per_preset_deficits",
            "presets_beating_baseline",
            "_acceptance_rank",
            "acceptance_decision",
            "BASELINE_TARGETS",
        )
        if any(not hasattr(module, name) for name in required):
            return None
        return module
    except Exception:  # noqa: BLE001 - fall back to local faithful logic
        return None


OVERNIGHT = _load_overnight()
OVERNIGHT_REUSED = OVERNIGHT is not None

BASELINE_TARGETS = (
    {p: dict(OVERNIGHT.BASELINE_TARGETS[p]) for p in PRESETS}
    if OVERNIGHT_REUSED
    else {p: dict(v) for p, v in _FALLBACK_BASELINE_TARGETS.items()}
)


# --------------------------------------------------------------------- helpers


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _finite_or_none(value: object) -> float | None:
    return float(value) if _is_finite_number(value) else None


def _mean_strict(values, label: str) -> float:
    vals = list(values)
    if not vals:
        raise ValueError(f"{label}: cannot mean empty values (incomplete evidence)")
    for v in vals:
        if not _is_finite_number(v):
            raise ValueError(f"{label}: missing/non-finite metric value {v!r}")
    return sum(float(v) for v in vals) / len(vals)


def _mean_finite_or_none(values) -> float | None:
    clean = [float(v) for v in values if _is_finite_number(v)]
    return sum(clean) / len(clean) if clean else None


def _metric_mean(raw: dict, name: str):
    """``metrics[name]`` as a scalar: unwrap ``{"mean": ..., "std": ...}``."""
    value = raw.get(name)
    if isinstance(value, dict):
        return value.get("mean")
    return value


# ---------------------------------------------------------------------- deficit


def _local_deficit(metrics: dict, baseline: dict) -> float:
    """Part F weighted shortfall: 0.40 detection / 0.25 coverage / 0.35 completion."""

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


def deficit(metrics: dict, baseline: dict) -> float:
    """Weighted shortfall vs a baseline target (delegates to overnight.py when reused)."""
    if OVERNIGHT_REUSED:
        return float(OVERNIGHT.deficit(metrics, baseline))
    return _local_deficit(metrics, baseline)


def _local_presets_beating(score: dict) -> list[str]:
    beating = []
    for preset in PRESETS:
        m = ((score or {}).get("per_preset") or {}).get(preset) or {}
        b = BASELINE_TARGETS[preset]
        if all(m.get(k) is not None and _is_finite_number(m.get(k)) and float(m[k]) > float(b[k]) for k in PRIMARY_OUTCOMES):
            beating.append(preset)
    return beating


def presets_beating_baseline(score: dict) -> list[str]:
    if OVERNIGHT_REUSED:
        return list(OVERNIGHT.presets_beating_baseline(score))
    return _local_presets_beating(score)


def _local_per_preset_deficits(score: dict) -> dict:
    return {
        p: _local_deficit(((score or {}).get("per_preset") or {}).get(p) or {}, BASELINE_TARGETS[p])
        for p in PRESETS
    }


def per_preset_deficits(score: dict) -> dict:
    if OVERNIGHT_REUSED:
        return {p: float(v) for p, v in OVERNIGHT.per_preset_deficits(score).items()}
    return _local_per_preset_deficits(score)


def _local_acceptance_rank(score: dict) -> tuple:
    deficits = _local_per_preset_deficits(score)
    positive_margin = 0.0
    for preset in PRESETS:
        m = ((score or {}).get("per_preset") or {}).get(preset) or {}
        b = BASELINE_TARGETS[preset]
        for key in PRIMARY_OUTCOMES:
            if _is_finite_number(m.get(key)):
                positive_margin += max(0.0, float(m[key]) - float(b[key]))
    collision = ((score or {}).get("score") or {}).get("collision_frequency")
    return (
        len(_local_presets_beating(score)),
        -max(deficits.values(), default=0.0),
        -sum(deficits.values()),
        positive_margin,
        -(float(collision) if _is_finite_number(collision) else 1e18),
    )


def acceptance_rank(score: dict) -> tuple:
    if OVERNIGHT_REUSED:
        return tuple(OVERNIGHT._acceptance_rank(score))
    return _local_acceptance_rank(score)


# ------------------------------------------------- local acceptance (fallback)
# Faithful reimplementation of overnight.acceptance_decision, used only when
# overnight.py cannot be imported. Kept in sync conceptually: rank order,
# Part F progress rule, per-preset drop safeguards, >=2/3 seed support for the
# claimed (preset, metric).


def _local_claimed_improvement(new_score: dict, old_score: dict) -> tuple[str, str]:
    best_preset, best_metric, best_gain = PRESETS[0], PRIMARY_OUTCOMES[0], None
    for preset in PRESETS:
        new_m = ((new_score or {}).get("per_preset") or {}).get(preset) or {}
        old_m = ((old_score or {}).get("per_preset") or {}).get(preset) or {}
        for key in PRIMARY_OUTCOMES:
            gain = float(new_m[key]) - float(old_m[key])
            if best_gain is None or gain > best_gain:
                best_preset, best_metric, best_gain = preset, key, gain
    return best_preset, best_metric


def _local_seed_support(new_score, old_score, claimed_preset, claimed_metric) -> dict:
    new_seed = new_score.get("per_seed") or {}
    old_seed = old_score.get("per_seed") or {}
    verdicts, cells = {}, {}
    for seed in SEEDS:
        cand = ((new_seed.get(claimed_preset) or {}).get(str(seed)) or {}).get(claimed_metric)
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
            "candidate": _finite_or_none(cand),
            "reference": _finite_or_none(ref),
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


def _local_evidence_problems(score: dict, label: str) -> list[str]:
    problems = []
    if not isinstance(score, dict):
        return [f"{label} score must be a dict"]
    if score.get("run_count") is not None and score.get("run_count") != 9:
        problems.append(f"{label} run_count must be 9 (got {score.get('run_count')!r})")
    required = PRIMARY_OUTCOMES + ("collision_frequency",)
    for preset in PRESETS:
        m = ((score or {}).get("per_preset") or {}).get(preset) or {}
        for name in required:
            if not _is_finite_number(m.get(name)):
                problems.append(f"{label} {preset} missing/non-finite {name}={m.get(name)!r}")
        for seed in SEEDS:
            cell = (((score.get("per_seed") or {}).get(preset) or {}).get(str(seed)))
            if not isinstance(cell, dict):
                problems.append(f"{label} {preset} seed {seed}: missing per-seed cell")
                continue
            for name in required:
                if not _is_finite_number(cell.get(name)):
                    problems.append(f"{label} {preset} seed {seed} missing/non-finite {name}={cell.get(name)!r}")
    return problems


def _local_acceptance_decision(new_score, old_score, claimed_preset=None, claimed_metric=None):
    evidence = _local_evidence_problems(new_score, "candidate") + _local_evidence_problems(old_score, "incumbent")
    beating = [] if evidence else _local_presets_beating(new_score)
    incumbent_beating = [] if evidence else _local_presets_beating(old_score)
    deficits = {p: None for p in PRESETS}
    incumbent_deficits = {p: None for p in PRESETS}
    if not evidence:
        deficits = _local_per_preset_deficits(new_score)
        incumbent_deficits = _local_per_preset_deficits(old_score)
    violations = []
    claimed_p = claimed_m = None
    support = None
    if not evidence:
        for preset in PRESETS:
            new_m = ((new_score.get("per_preset") or {}).get(preset) or {})
            old_m = ((old_score.get("per_preset") or {}).get(preset) or {})
            for key, limit in (
                ("survivor_detection_rate", MAX_DETECTION_DROP),
                ("exploration_coverage", MAX_COVERAGE_DROP),
                ("mission_completion_rate", MAX_COMPLETION_DROP),
            ):
                drop = float(old_m[key]) - float(new_m[key])
                if drop > limit:
                    violations.append(f"{preset} {key} dropped {drop:.4f} vs incumbent (limit {limit})")
        if claimed_preset is None and claimed_metric is None:
            claimed_p, claimed_m = _local_claimed_improvement(new_score, old_score)
        elif claimed_preset is None or claimed_metric is None:
            raise ValueError("claimed_preset and claimed_metric must be given together")
        else:
            claimed_p, claimed_m = claimed_preset, claimed_metric
        support = _local_seed_support(new_score, old_score, claimed_p, claimed_m)
    newly_cleared = sorted(set(beating) - set(incumbent_beating))
    worst_new = max(deficits.values()) if deficits and all(v is not None for v in deficits.values()) else None
    worst_old = (
        max(incumbent_deficits.values())
        if incumbent_deficits and all(v is not None for v in incumbent_deficits.values())
        else None
    )
    info = {
        "per_preset_completion": {
            p: (((new_score or {}).get("per_preset") or {}).get(p) or {}).get("mission_completion_rate")
            for p in PRESETS
        },
        "deficits": deficits,
        "incumbent_deficits": incumbent_deficits,
        "worst_preset_deficit": worst_new,
        "incumbent_worst_preset_deficit": worst_old,
        "presets_beating_baseline": beating,
        "incumbent_presets_beating_baseline": incumbent_beating,
        "newly_cleared_presets": newly_cleared,
        "presets_beating_baseline_count": len(beating),
        "per_seed": (new_score or {}).get("per_seed"),
        "seed_support": support,
        "claimed_preset": claimed_p,
        "claimed_metric": claimed_m,
        "evidence_problems": evidence,
        "safeguard_violations": violations,
        "rank_new": list(_local_acceptance_rank(new_score)) if not evidence else None,
        "rank_incumbent": list(_local_acceptance_rank(old_score)) if not evidence else None,
    }
    if evidence:
        return False, "rejected: incomplete evidence: " + "; ".join(evidence), info
    if violations:
        return False, "rejected: safeguard(s): " + "; ".join(violations), info
    if not _local_acceptance_rank(new_score) > _local_acceptance_rank(old_score):
        return False, (
            f"rejected: rank not better than incumbent (presets beating baseline "
            f"{len(beating)}/3, worst-preset deficit {worst_new:.4f} vs "
            f"incumbent {worst_old:.4f}, total deficit "
            f"{sum(deficits.values()):.4f} vs {sum(incumbent_deficits.values()):.4f})"
        ), info
    if not (worst_new < worst_old or (newly_cleared and not worst_new > worst_old)):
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


def acceptance_decision(new_score, old_score, claimed_preset=None, claimed_metric=None):
    """Part F acceptance decision (reused from overnight.py when available)."""
    if claimed_preset is not None and claimed_metric is not None:
        if claimed_preset not in PRESETS:
            raise ValueError(f"unknown claimed preset: {claimed_preset!r}")
        if claimed_metric not in PRIMARY_OUTCOMES:
            raise ValueError(f"claimed metric must be a primary outcome, got {claimed_metric!r}")
    if OVERNIGHT_REUSED:
        return OVERNIGHT.acceptance_decision(new_score, old_score, claimed_preset, claimed_metric)
    return _local_acceptance_decision(new_score, old_score, claimed_preset, claimed_metric)


# ------------------------------------------------------------------ extraction


def parse_run_dir_name(name: str):
    """``default_seed0`` / ``default_seed_0`` / ``train_default_seed_0`` -> (preset, seed)."""
    match = _RUN_DIR_RE.match(name)
    if match is None:
        return None
    return match.group("preset"), int(match.group("seed"))


def discover_runs(experiment_dir) -> list[dict]:
    """Find run subdirectories under ``experiment_dir``; reject ambiguous layouts."""
    root = Path(experiment_dir)
    if not root.exists():
        raise FileNotFoundError(f"experiment directory not found: {root}")
    if not root.is_dir():
        raise ValueError(f"experiment directory is not a directory: {root}")
    found: list[dict] = []
    seen: dict[tuple[str, int], Path] = {}
    for child in sorted(root.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        parsed = parse_run_dir_name(child.name)
        if parsed is None:
            if "_seed" in child.name:
                raise ValueError(
                    f"unrecognised run directory name {child.name!r} under {root} "
                    "(expected <preset>_seed<N> with preset in "
                    "default|hard_medium|hard_large and N in 0|1|2)"
                )
            continue
        preset, seed = parsed
        key = (preset, seed)
        if key in seen:
            raise ValueError(
                f"duplicate run for preset={preset} seed={seed}: {seen[key]} and {child}"
            )
        seen[key] = child
        found.append({"preset": preset, "seed": seed, "run_dir": child})
    return found


def _best_record(log: dict, label: str):
    """Return (source_name, metrics_raw, episode_count, excluded, validation, steps).

    Primary source is the log's own best/selection record
    (``best_validation.metrics``), exactly as overnight.score_from_logs uses.
    The ``selected_validation_*`` shape (baseline summary runs) is accepted as
    a fallback; the ``validations`` history is never mined per-field.
    """
    best = log.get("best_validation")
    if isinstance(best, dict) and isinstance(best.get("metrics"), dict):
        return (
            "best_validation.metrics",
            best["metrics"],
            best.get("episode_count"),
            best.get("excluded_episode_count"),
            best.get("validation"),
            best.get("environment_steps"),
        )
    selected = log.get("selected_validation_metrics")
    if isinstance(selected, dict):
        return (
            "selected_validation_metrics",
            selected,
            log.get("selected_validation_episode_count", log.get("episode_count")),
            log.get("selected_validation_excluded_episode_count", log.get("excluded_episode_count")),
            log.get("selected_validation"),
            log.get("selected_validation_environment_steps"),
        )
    best_metrics = log.get("best_validation_metrics")
    if isinstance(best_metrics, dict):
        return (
            "best_validation_metrics",
            best_metrics,
            log.get("episode_count"),
            log.get("excluded_episode_count"),
            log.get("validation"),
            log.get("environment_steps"),
        )
    raise ValueError(
        f"{label}: no best-validation metrics record "
        "(expected best_validation.metrics.<name>.mean in training_log.json)"
    )


def extract_best_validation(log: dict, *, preset: str, seed: int, run_dir: str = "") -> dict:
    """Extract the best-checkpoint validation metrics from one training log.

    Exact log keys used (real schema, cf. results/train_default_seed_0):
    ``best_validation.metrics.{survivor_detection_rate,exploration_coverage,
    mission_efficiency,collision_frequency}.mean`` (each may also be a bare
    scalar), ``best_validation.episode_count`` and
    ``best_validation.excluded_episode_count``; ``best_validation.validation``
    and ``best_validation.environment_steps`` are carried through for
    provenance when present.
    """
    label = f"{preset} seed {seed}" + (f" ({run_dir})" if run_dir else "")
    if not isinstance(log, dict):
        raise ValueError(f"{label}: training_log.json must be a JSON object")
    # If the log declares its own preset/seed, require agreement with the
    # directory name (silent mislabelling would corrupt the campaign).
    for candidate in (log.get("preset"), (log.get("config") or {}).get("preset") if isinstance(log.get("config"), dict) else None):
        if candidate is not None and candidate != preset:
            raise ValueError(f"{label}: log preset {candidate!r} disagrees with run directory preset {preset!r}")
        if candidate is not None:
            break
    for candidate in (log.get("seed"), (log.get("config") or {}).get("seed") if isinstance(log.get("config"), dict) else None):
        if candidate is not None and candidate != seed:
            raise ValueError(f"{label}: log seed {candidate!r} disagrees with run directory seed {seed!r}")
        if candidate is not None:
            break

    source, metrics_raw, episode_count, excluded, validation_id, env_steps = _best_record(log, label)

    if isinstance(episode_count, bool) or not isinstance(episode_count, (int, float)) or not math.isfinite(float(episode_count)) or int(episode_count) != episode_count:
        raise ValueError(
            f"{label}: validation episode_count must be "
            f"{REQUIRED_VALIDATION_SCENARIOS} (got {episode_count!r} from {source})"
        )
    episode_count = int(episode_count)
    if episode_count != REQUIRED_VALIDATION_SCENARIOS:
        raise ValueError(
            f"{label}: validation episode_count must be "
            f"{REQUIRED_VALIDATION_SCENARIOS} (got {episode_count!r} from {source})"
        )
    if isinstance(excluded, bool) or not isinstance(excluded, (int, float)) or not math.isfinite(float(excluded)) or int(excluded) != excluded or not 0 <= excluded <= episode_count:
        raise ValueError(f"{label}: invalid excluded_episode_count {excluded!r}")
    excluded = int(excluded)

    detection = _metric_mean(metrics_raw, "survivor_detection_rate")
    coverage = _metric_mean(metrics_raw, "exploration_coverage")
    efficiency = _metric_mean(metrics_raw, "mission_efficiency")
    collisions = _metric_mean(metrics_raw, "collision_frequency")
    for name, value in (
        ("survivor_detection_rate", detection),
        ("exploration_coverage", coverage),
        ("collision_frequency", collisions),
    ):
        if not _is_finite_number(value):
            raise ValueError(f"{label}: missing/non-finite metric {name}={value!r} (from {source})")
    # mission_efficiency may legitimately be None (no completed mission):
    # normalise any non-finite/bool value to None instead of rejecting.
    efficiency = _finite_or_none(efficiency)

    completed = episode_count - excluded
    return {
        "preset": preset,
        "seed": seed,
        "run_dir": run_dir,
        "metrics_source": source,
        "best_validation_id": validation_id,
        "best_validation_environment_steps": env_steps,
        "survivor_detection_rate": float(detection),
        "exploration_coverage": float(coverage),
        "mission_efficiency": efficiency,
        "collision_frequency": float(collisions),
        "mission_completion_rate": 1.0 - excluded / episode_count,
        "episode_count": episode_count,
        "excluded_episode_count": excluded,
        "completed_episode_count": completed,
    }


def load_run(run_dir: Path, preset: str, seed: int) -> dict:
    run_dir = Path(run_dir)
    log_path = run_dir / "training_log.json"
    if not log_path.exists():
        raise FileNotFoundError(f"missing training log: {log_path}")
    try:
        log = json.loads(log_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {log_path}: {exc}") from exc
    run = extract_best_validation(log, preset=preset, seed=seed, run_dir=run_dir.name)
    run["run_dir"] = str(run_dir)
    run["checkpoint_present"] = (run_dir / "checkpoint.pt").exists()
    run["log_path"] = str(log_path)
    return run


def _validate_complete(runs: list[dict]) -> None:
    seen = {}
    for run in runs:
        key = (run.get("preset"), run.get("seed"))
        if key in seen:
            raise ValueError(f"duplicate run for preset={key[0]} seed={key[1]}")
        seen[key] = run
        # Primary-metric/sample-count checks already ran during extraction;
        # repeat the episode-count rule here so callers building runs by hand
        # get the same incomplete-evidence rejection.
        if run.get("episode_count") != REQUIRED_VALIDATION_SCENARIOS:
            raise ValueError(
                f"{run.get('preset')} seed {run.get('seed')}: validation episode_count must be "
                f"{REQUIRED_VALIDATION_SCENARIOS} (got {run.get('episode_count')!r})"
            )
        for name in PRIMARY_OUTCOMES + ("collision_frequency",):
            if not _is_finite_number(run.get(name)):
                raise ValueError(f"{run.get('preset')} seed {run.get('seed')}: missing/non-finite metric {name}={run.get(name)!r}")
    expected = {(p, s) for p in PRESETS for s in SEEDS}
    if set(seen) != expected:
        missing = sorted(expected - set(seen))
        extra = sorted(set(seen) - expected, key=repr)
        raise ValueError(f"incomplete evidence: missing runs {missing}, extra runs {extra}")


def _overnight_runs(runs: list[dict]) -> list[dict]:
    return [
        {
            "preset": r["preset"],
            "seed": r["seed"],
            "selected_validation_metrics": {
                "survivor_detection_rate": {"mean": r["survivor_detection_rate"]},
                "exploration_coverage": {"mean": r["exploration_coverage"]},
                "mission_efficiency": {"mean": r["mission_efficiency"]},
                "mission_completion_rate": {"mean": r["mission_completion_rate"]},
                "collision_frequency": {"mean": r["collision_frequency"]},
            },
            "episode_count": r["episode_count"],
            "excluded_episode_count": r["excluded_episode_count"],
        }
        for r in runs
    ]


def _score_from_runs_local(runs: list[dict]) -> dict:
    per_preset, per_seed = {}, {}
    for preset in PRESETS:
        preset_runs = sorted([r for r in runs if r["preset"] == preset], key=lambda r: r["seed"])
        pooled_completion = 1.0 - sum(r["excluded_episode_count"] for r in preset_runs) / sum(r["episode_count"] for r in preset_runs)
        per_preset[preset] = {
            "survivor_detection_rate": _mean_strict([r["survivor_detection_rate"] for r in preset_runs], f"{preset} detection"),
            "exploration_coverage": _mean_strict([r["exploration_coverage"] for r in preset_runs], f"{preset} coverage"),
            "mission_efficiency": _mean_finite_or_none([r["mission_efficiency"] for r in preset_runs]),
            "mission_completion_rate": pooled_completion,
            "collision_frequency": _mean_strict([r["collision_frequency"] for r in preset_runs], f"{preset} collisions"),
        }
        per_seed[preset] = {
            str(r["seed"]): {
                "survivor_detection_rate": r["survivor_detection_rate"],
                "exploration_coverage": r["exploration_coverage"],
                "mission_efficiency": r["mission_efficiency"],
                "mission_completion_rate": r["mission_completion_rate"],
                "collision_frequency": r["collision_frequency"],
            }
            for r in preset_runs
        }
    overall = {
        "survivor_detection_rate": _mean_strict([per_preset[p]["survivor_detection_rate"] for p in PRESETS], "overall detection"),
        "exploration_coverage": _mean_strict([per_preset[p]["exploration_coverage"] for p in PRESETS], "overall coverage"),
        "mission_efficiency": _mean_finite_or_none([per_preset[p]["mission_efficiency"] for p in PRESETS]),
        "mission_completion_rate": _mean_strict([per_preset[p]["mission_completion_rate"] for p in PRESETS], "overall completion"),
        "collision_frequency": _mean_strict([per_preset[p]["collision_frequency"] for p in PRESETS], "overall collisions"),
    }
    return {"score": overall, "per_preset": per_preset, "per_seed": per_seed, "run_count": len(runs)}


def build_score(runs: list[dict]) -> dict:
    """Overnight-shaped score dict; completion pooled equally across seeds.

    Delegates validation/averaging to overnight._score_from_runs when reused
    (its per-seed completion mean equals the pooled value because every run
    has exactly 30 episodes), then pins per-preset completion to the explicit
    pooled ``1 - excluded/episodes`` over all 90 episodes.
    """
    _validate_complete(runs)
    if OVERNIGHT_REUSED:
        score = OVERNIGHT._score_from_runs(_overnight_runs(runs))
        # Normalise to plain floats/None (overnight may retain raw scalars).
        score = {
            "score": {k: _finite_or_none(v) for k, v in score["score"].items()},
            "per_preset": {p: {k: _finite_or_none(v) for k, v in cells.items()} for p, cells in score["per_preset"].items()},
            "per_seed": {
                p: {s: {k: _finite_or_none(v) for k, v in cell.items()} for s, cell in seeds.items()}
                for p, seeds in score["per_seed"].items()
            },
            "run_count": score["run_count"],
        }
    else:
        score = _score_from_runs_local(runs)
    for preset in PRESETS:
        preset_runs = [r for r in runs if r["preset"] == preset]
        total_episodes = sum(r["episode_count"] for r in preset_runs)
        total_excluded = sum(r["excluded_episode_count"] for r in preset_runs)
        score["per_preset"][preset]["mission_completion_rate"] = 1.0 - total_excluded / total_episodes
    score["score"]["mission_completion_rate"] = _mean_strict(
        [score["per_preset"][p]["mission_completion_rate"] for p in PRESETS], "overall completion"
    )
    return score


def load_campaign(experiment_dir) -> dict:
    """Load and score one complete campaign directory (raises on incomplete evidence)."""
    root = Path(experiment_dir)
    discovered = discover_runs(root)
    runs = [load_run(d["run_dir"], d["preset"], d["seed"]) for d in discovered]
    # discover_runs reports duplicates; _validate_complete reports missing runs.
    score = build_score(runs)
    runs_sorted = sorted(runs, key=lambda r: (PRESETS.index(r["preset"]), r["seed"]))
    return {"experiment_dir": str(root), "runs": runs_sorted, "score_dict": score}


# ------------------------------------------------------------------- reporting


def _fmt(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def _per_preset_payload(runs: list[dict], score: dict, deficits: dict, beating: list[str]) -> dict:
    payload = {}
    for preset in PRESETS:
        preset_runs = sorted([r for r in runs if r["preset"] == preset], key=lambda r: r["seed"])
        cell = score["per_preset"][preset]
        total_episodes = sum(r["episode_count"] for r in preset_runs)
        total_excluded = sum(r["excluded_episode_count"] for r in preset_runs)
        per_seed = {}
        for r in preset_runs:
            per_seed[str(r["seed"])] = {
                "survivor_detection_rate": r["survivor_detection_rate"],
                "exploration_coverage": r["exploration_coverage"],
                "mission_efficiency": r["mission_efficiency"],
                "mission_completion_rate": r["mission_completion_rate"],
                "collision_frequency": r["collision_frequency"],
                "detection_rate": r["survivor_detection_rate"],
                "coverage": r["exploration_coverage"],
                "completion_rate": r["mission_completion_rate"],
                "collisions_per_episode": r["collision_frequency"],
                "episode_count": r["episode_count"],
                "excluded_episode_count": r["excluded_episode_count"],
                "completed_episode_count": r["completed_episode_count"],
                "best_validation_id": r["best_validation_id"],
                "best_validation_environment_steps": r["best_validation_environment_steps"],
                "run_dir": r["run_dir"],
                "checkpoint_present": r["checkpoint_present"],
            }
        clears = preset in beating
        payload[preset] = {
            "survivor_detection_rate": cell["survivor_detection_rate"],
            "exploration_coverage": cell["exploration_coverage"],
            "mission_completion_rate": cell["mission_completion_rate"],
            "mission_efficiency": cell["mission_efficiency"],
            "collision_frequency": cell["collision_frequency"],
            "detection_rate": cell["survivor_detection_rate"],
            "coverage": cell["exploration_coverage"],
            "completion_rate": cell["mission_completion_rate"],
            "collisions_per_episode": cell["collision_frequency"],
            "mission_completion_rate_per_seed_mean": _mean_finite_or_none(
                [r["mission_completion_rate"] for r in preset_runs]
            ),
            "episode_count": total_episodes,
            "excluded_episode_count": total_excluded,
            "completed_episode_count": total_episodes - total_excluded,
            "deficit": deficits[preset],
            "clears_baseline_all_three": clears,
            "beats_baseline_all_three": clears,
            "baseline_targets": dict(BASELINE_TARGETS[preset]),
            "baseline_collision_frequency": BASELINE_COLLISION_TARGETS[preset],
            "per_seed": per_seed,
        }
    return payload


def format_table(payload: dict) -> str:
    lines = []
    lines.append("AeroMARL campaign aggregation")
    lines.append(f"experiment: {payload['experiment_dir']}")
    if payload.get("incumbent_dir"):
        lines.append(f"incumbent:  {payload['incumbent_dir']}")
    lines.append("")
    lines.append(
        f"{'preset':<14} {'det':>7} {'cov':>7} {'completion':>11} {'efficiency':>11} "
        f"{'collisions':>11} {'deficit':>8}  clears-baseline(all 3)"
    )
    for preset in PRESETS:
        m = payload["per_preset"][preset]
        b = m["baseline_targets"]
        lines.append(
            f"{preset:<14} {_fmt(m['survivor_detection_rate']):>7} {_fmt(m['exploration_coverage']):>7} "
            f"{_fmt(m['mission_completion_rate']):>11} {_fmt(m['mission_efficiency']):>11} "
            f"{_fmt(m['collision_frequency'], 2):>11} {_fmt(m['deficit']):>8}  "
            f"{'yes' if m['clears_baseline_all_three'] else 'no'} "
            f"(baseline det {_fmt(b['survivor_detection_rate'])} cov {_fmt(b['exploration_coverage'])} "
            f"comp {_fmt(b['mission_completion_rate'])} coll {_fmt(m['baseline_collision_frequency'], 2)})"
        )
        for seed in SEEDS:
            s = m["per_seed"][str(seed)]
            lines.append(
                f"  seed {seed}: det={_fmt(s['survivor_detection_rate'])} cov={_fmt(s['exploration_coverage'])} "
                f"completion={_fmt(s['mission_completion_rate'])} "
                f"({_fmt(s['completed_episode_count'], 0) if s['completed_episode_count'] is None else s['completed_episode_count']}"
                f"/{s['episode_count']} completed, {s['excluded_episode_count']} excluded) "
                f"efficiency={_fmt(s['mission_efficiency'])} collisions={_fmt(s['collision_frequency'], 2)}"
            )
    lines.append("")
    lines.append(f"worst-preset deficit: {_fmt(payload['worst_preset_deficit_value'])} ({payload['worst_preset']})")
    lines.append(f"total deficit: {_fmt(payload['total_deficit'])}")
    clearing = payload["presets_clearing_baseline_all_three"]
    lines.append(f"presets clearing baseline on all three: {', '.join(clearing) if clearing else 'none'}")
    overall = payload["score"]
    lines.append(
        f"overall: det={_fmt(overall['survivor_detection_rate'])} cov={_fmt(overall['exploration_coverage'])} "
        f"completion={_fmt(overall['mission_completion_rate'])} efficiency={_fmt(overall['mission_efficiency'])} "
        f"collisions={_fmt(overall['collision_frequency'], 2)}"
    )
    acc = payload.get("acceptance")
    if acc is not None:
        lines.append("")
        lines.append(f"acceptance vs incumbent: {'accepted' if acc['accepted'] else 'rejected'}")
        lines.append(f"  reason: {acc['reason']}")
        lines.append(f"  rank candidate:  {acc['rank_new']}")
        lines.append(f"  rank incumbent:  {acc['rank_incumbent']}")
        lines.append(
            f"  worst-preset deficit: {_fmt(acc['worst_preset_deficit'])} vs incumbent "
            f"{_fmt(acc['incumbent_worst_preset_deficit'])}; total deficit: "
            f"{_fmt(sum(v for v in acc['deficits'].values() if v is not None))} vs "
            f"{_fmt(sum(v for v in acc['incumbent_deficits'].values() if v is not None))}"
        )
        lines.append(f"  newly cleared presets: {acc['newly_cleared_presets'] or 'none'}")
        if acc.get("seed_support"):
            ss = acc["seed_support"]
            lines.append(
                f"  claimed improvement: {ss['claimed_preset']}/{ss['claimed_metric']} "
                f"(supporting seeds {ss['supporting_seeds']})"
            )
        if acc.get("safeguard_violations"):
            lines.append(f"  safeguard violations: {'; '.join(acc['safeguard_violations'])}")
    return "\n".join(lines)


# ------------------------------------------------------------------ aggregate


def aggregate_campaign(
    experiment_dir,
    incumbent_dir=None,
    *,
    claimed_preset: str | None = None,
    claimed_metric: str | None = None,
) -> dict:
    """Aggregate ``experiment_dir`` (and optionally decide vs ``incumbent_dir``).

    Raises ValueError/FileNotFoundError on incomplete evidence -- including
    an incomplete incumbent campaign -- so callers can reject loudly instead
    of acting on partial results.
    """
    if (claimed_preset is None) != (claimed_metric is None):
        raise ValueError("claimed_preset and claimed_metric must be given together")
    if claimed_preset is not None and claimed_preset not in PRESETS:
        raise ValueError(f"unknown claimed preset: {claimed_preset!r}")
    if claimed_metric is not None and claimed_metric not in PRIMARY_OUTCOMES:
        raise ValueError(f"claimed metric must be a primary outcome, got {claimed_metric!r}")

    campaign = load_campaign(experiment_dir)
    score = campaign["score_dict"]
    runs = campaign["runs"]
    deficits = per_preset_deficits(score)
    beating = presets_beating_baseline(score)
    worst_preset = max(PRESETS, key=lambda p: deficits[p])
    total_deficit = sum(deficits.values())

    acceptance_payload = None
    incumbent_score = None
    if incumbent_dir is not None:
        incumbent = load_campaign(incumbent_dir)
        incumbent_score = incumbent["score_dict"]
        accepted, reason, info = acceptance_decision(score, incumbent_score, claimed_preset, claimed_metric)
        acceptance_payload = {
            "accepted": bool(accepted),
            "reason": reason,
            "deficits": info.get("deficits"),
            "incumbent_deficits": info.get("incumbent_deficits"),
            "worst_preset_deficit": info.get("worst_preset_deficit"),
            "incumbent_worst_preset_deficit": info.get("incumbent_worst_preset_deficit"),
            "presets_beating_baseline": info.get("presets_beating_baseline"),
            "incumbent_presets_beating_baseline": info.get("incumbent_presets_beating_baseline"),
            "newly_cleared_presets": info.get("newly_cleared_presets"),
            "presets_beating_baseline_count": info.get("presets_beating_baseline_count"),
            "seed_support": info.get("seed_support"),
            "claimed_preset": info.get("claimed_preset"),
            "claimed_metric": info.get("claimed_metric"),
            "evidence_problems": info.get("evidence_problems"),
            "safeguard_violations": info.get("safeguard_violations"),
            "rank_new": info.get("rank_new"),
            "rank_incumbent": info.get("rank_incumbent"),
            "incumbent_per_preset_deficits": per_preset_deficits(incumbent_score),
            "incumbent_worst_preset": max(PRESETS, key=lambda p: per_preset_deficits(incumbent_score)[p]),
            "incumbent_total_deficit": sum(per_preset_deficits(incumbent_score).values()),
            "incumbent_presets_beating_baseline": presets_beating_baseline(incumbent_score),
        }

    payload = {
        "experiment_dir": str(Path(experiment_dir)),
        "incumbent_dir": str(Path(incumbent_dir)) if incumbent_dir is not None else None,
        "baseline_targets": {p: dict(BASELINE_TARGETS[p]) for p in PRESETS},
        "baseline_collision_targets": dict(BASELINE_COLLISION_TARGETS),
        "acceptance_logic_source": (
            "scripts/overnight.py (reused via import: _score_from_runs, deficit, "
            "per_preset_deficits, presets_beating_baseline, _acceptance_rank, "
            "acceptance_decision)"
            if OVERNIGHT_REUSED
            else "local faithful reimplementation (scripts/overnight.py not importable)"
        ),
        "score": score["score"],
        "per_preset": _per_preset_payload(runs, score, deficits, beating),
        "per_seed": score["per_seed"],
        "per_preset_deficits": deficits,
        "worst_preset": worst_preset,
        "worst_preset_deficit_value": deficits[worst_preset],
        "worst_preset_deficit": deficits[worst_preset],
        "total_deficit": total_deficit,
        "presets_beating_baseline": beating,
        "presets_clearing_baseline_all_three": list(beating),
        "run_count": score["run_count"],
        "runs": runs,
        "acceptance": acceptance_payload,
    }
    payload["table"] = format_table(payload)
    return payload


# ------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate one AeroMARL training campaign directory "
            "(<preset>_seed<N> subdirectories, 3 presets x seeds 0,1,2) from "
            "training_log.json best-validation metrics. Prints JSON to stdout "
            "and a readable table to stderr (also embedded as 'table' in the "
            "JSON). Incomplete evidence exits non-zero."
        )
    )
    parser.add_argument(
        "experiment_dir",
        nargs="?",
        type=Path,
        default=None,
        help="experiment directory containing <preset>_seed<N> run subdirectories",
    )
    parser.add_argument(
        "--experiment-dir",
        dest="experiment_dir_opt",
        type=Path,
        default=None,
        help="same as the positional experiment_dir",
    )
    parser.add_argument(
        "--incumbent-dir",
        type=Path,
        default=None,
        help="previous experiment directory (same layout) for the Part F acceptance decision",
    )
    parser.add_argument(
        "--output",
        "--output-file",
        "-o",
        dest="output",
        type=Path,
        default=None,
        help="also write the JSON payload to this file",
    )
    parser.add_argument(
        "--claimed-preset",
        choices=PRESETS,
        default=None,
        help="claimed-improvement preset for seed support (with --claimed-metric)",
    )
    parser.add_argument(
        "--claimed-metric",
        choices=PRIMARY_OUTCOMES,
        default=None,
        help="claimed-improvement metric for seed support (with --claimed-preset)",
    )
    parser.add_argument(
        "--no-table",
        action="store_true",
        help="suppress the readable table on stderr",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    experiment_dir = args.experiment_dir
    if args.experiment_dir_opt is not None:
        if experiment_dir is not None and experiment_dir != args.experiment_dir_opt:
            parser.error("experiment directory given both positionally and via --experiment-dir")
        experiment_dir = args.experiment_dir_opt
    if experiment_dir is None:
        parser.error("an experiment directory is required (positional or --experiment-dir)")
    try:
        payload = aggregate_campaign(
            experiment_dir,
            incumbent_dir=args.incumbent_dir,
            claimed_preset=args.claimed_preset,
            claimed_metric=args.claimed_metric,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if not args.no_table:
        print(payload["table"], file=sys.stderr)
    try:
        json_text = json.dumps(payload, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        print(f"ERROR: payload is not JSON-serialisable: {exc}", file=sys.stderr)
        return 2
    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json_text + "\n")
        except OSError as exc:
            print(f"ERROR: cannot write --output {args.output}: {exc}", file=sys.stderr)
            return 2
    print(json_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
