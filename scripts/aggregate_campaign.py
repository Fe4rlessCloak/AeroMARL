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
  completion pooled across seeds by ``overnight._score_from_runs``
  (``1 - total_excluded/total_episodes`` over the pooled 90 episodes),
  completed/excluded/episode counts, and per-seed values;
* deficit vs the BaselineExplorer validation targets (Part F weights
  0.40 detection / 0.25 coverage / 0.35 completion), worst-preset and total
  deficit, and the presets clearing the baseline on all three outcomes;
* with ``--incumbent-dir``: the Part F acceptance decision (worst-preset
  deficit must improve, or a preset newly clears all three without worsening
  the worst deficit; no preset drops >0.03 detection/coverage or >0.05
  completion; >=2/3 seeds support the claimed improvement), including the
  rank tuples for candidate and incumbent.  Experiment-specific minimum
  claimed improvements (``EXPERIMENT_THRESHOLDS``) and an optional
  tests-passed flag are passed through to ``overnight.acceptance_decision``;
  unlisted experiments/(preset, metric) claims use no minimum
  (``experiment_threshold``/``min_claimed_improvement`` are ``null`` and
  ``threshold_note`` explains why).

Scoring and acceptance come *only* from ``scripts/overnight.py``:
``_score_from_runs``, ``deficit``, ``per_preset_deficits``,
``presets_beating_baseline``, ``_acceptance_rank``, ``_claimed_improvement``
and ``acceptance_decision`` are imported from that module; there is no local
reimplementation or fallback.  If ``overnight.py`` cannot be imported (or
lacks a required function), this module fails immediately with a clear
error instead of silently degrading.

Incomplete evidence is rejected loudly (non-zero exit): missing/duplicated
runs, a run directory that looks like a run but does not parse, wrong
validation scenario count (must be 30 per run), invalid excluded counts, or
missing/non-finite primary metrics (detection, coverage, completion derived
from counts, collisions).  ``mission_efficiency`` is the exception: it is
legitimately ``None`` when no mission completes, so it is averaged over the
finite per-seed values and reported as ``null`` when none are finite.

Matched-budget provenance is also verified from each candidate/incumbent
log (``--expected-steps``, default 300000): a top-level
completed/total ``environment_steps`` field must equal the expected budget
(missing provenance is an error, not a silent pass) and recorded validation
seeds must be exactly 5000..5029.  With ``--config <experiment YAML>`` the
candidate log's resolved ``config`` subset is additionally compared to the
YAML via ``TrainingConfig`` (``preset``/``seed`` excluded, as they vary per
run); mismatches are rejected.

stdout carries pure JSON (so it can be piped to ``jq`` / parsed directly);
the readable table is printed to stderr and also embedded in the JSON under
``"table"``.  Use ``--output`` to additionally write the JSON to a file, and
``--no-table`` to suppress the stderr table.
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import math
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OVERNIGHT_PATH = Path(__file__).resolve().parent / "overnight.py"

# The collision reference values below are display-only (not part of deficit
# and not defined by overnight.py).
BASELINE_COLLISION_TARGETS = {
    "default": 182.93,
    "hard_medium": 169.87,
    "hard_large": 288.27,
}

_RUN_DIR_RE = re.compile(
    r"^(?:train_)?(?P<preset>default|hard_medium|hard_large)_seed_?(?P<seed>[0-2])$"
)

# Minimum claimed improvements (absolute rate deltas) keyed by experiment
# directory name, then (preset, metric). Applied via the
# ``min_claimed_improvement`` argument to overnight.acceptance_decision.
# Experiments/(preset, metric) pairs not listed here get no minimum.
EXPERIMENT_THRESHOLDS = {
    "p1_ego": {
        ("hard_large", "survivor_detection_rate"): 0.06,
        ("hard_large", "exploration_coverage"): 0.05,
    },
    "p1_masked": {
        ("hard_large", "survivor_detection_rate"): 0.06,
    },
    "p2_ego_directional": {
        ("hard_large", "survivor_detection_rate"): 0.05,
        ("hard_large", "mission_completion_rate"): 0.06,
    },
    "p3_advnorm": {
        ("hard_medium", "survivor_detection_rate"): 0.03,
        ("hard_large", "survivor_detection_rate"): 0.03,
        ("hard_medium", "mission_completion_rate"): 0.05,
        ("hard_large", "mission_completion_rate"): 0.05,
    },
    "p4_gae": {
        ("hard_medium", "mission_completion_rate"): 0.05,
        ("hard_large", "mission_completion_rate"): 0.05,
        ("hard_medium", "exploration_coverage"): 0.03,
        ("hard_large", "exploration_coverage"): 0.03,
    },
    "p6_critic_summary": {
        ("hard_medium", "survivor_detection_rate"): 0.03,
        ("hard_large", "survivor_detection_rate"): 0.03,
        ("hard_medium", "mission_completion_rate"): 0.05,
        ("hard_large", "mission_completion_rate"): 0.05,
    },
}

REQUIRED_VALIDATION_SEEDS = tuple(range(5000, 5030))


def _load_overnight():
    """Import scripts/overnight.py as ``_aero_overnight`` (sole scoring source).

    overnight.py only defines constants/functions at import time (its CLI is
    behind ``__main__``), so importing it here touches no GPU, files, or git.
    Any import failure or missing required function raises RuntimeError with
    a clear message: there is deliberately no local fallback.
    """
    try:
        spec = importlib.util.spec_from_file_location("_aero_overnight", OVERNIGHT_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load overnight module from {OVERNIGHT_PATH} (no import spec)")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - re-raised with context below
        raise RuntimeError(
            f"failed to import scripts/overnight.py ({OVERNIGHT_PATH}), the sole "
            f"scoring/acceptance source for this aggregator (no local fallback): {exc}"
        ) from exc
    required = (
        "_score_from_runs",
        "deficit",
        "per_preset_deficits",
        "presets_beating_baseline",
        "_acceptance_rank",
        "_claimed_improvement",
        "acceptance_decision",
        "BASELINE_TARGETS",
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise RuntimeError(
            f"scripts/overnight.py ({OVERNIGHT_PATH}) is missing required "
            f"function(s)/constant(s) {missing}; it is the sole scoring/acceptance "
            "source for this aggregator (no local fallback)"
        )
    return module


OVERNIGHT = _load_overnight()

# Shared constants are aliased from overnight.py (single source of truth).
PRESETS = tuple(OVERNIGHT.PRESETS)
SEEDS = tuple(OVERNIGHT.SEEDS)
REQUIRED_VALIDATION_SCENARIOS = OVERNIGHT.REQUIRED_VALIDATION_SCENARIOS
PRIMARY_OUTCOMES = tuple(OVERNIGHT.PRIMARY_OUTCOMES)
SCORE_METRICS = tuple(OVERNIGHT.SCORE_METRICS)
BASELINE_TARGETS = {p: dict(OVERNIGHT.BASELINE_TARGETS[p]) for p in PRESETS}
DEFAULT_EXPECTED_STEPS = int(getattr(OVERNIGHT, "REQUIRED_FULL_STEPS", 300000))


# --------------------------------------------------------------------- helpers


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _finite_or_none(value: object) -> float | None:
    return float(value) if _is_finite_number(value) else None


def _mean_finite_or_none(values) -> float | None:
    clean = [float(v) for v in values if _is_finite_number(v)]
    return sum(clean) / len(clean) if clean else None


def _metric_mean(raw: dict, name: str):
    """``metrics[name]`` as a scalar: unwrap ``{"mean": ..., "std": ...}``."""
    value = raw.get(name)
    if isinstance(value, dict):
        return value.get("mean")
    return value


# ------------------------------------------------- overnight delegates (only source)


def deficit(metrics: dict, baseline: dict) -> float:
    """Weighted shortfall vs a baseline target (overnight.deficit)."""
    return float(OVERNIGHT.deficit(metrics, baseline))


def presets_beating_baseline(score: dict) -> list[str]:
    return list(OVERNIGHT.presets_beating_baseline(score))


def per_preset_deficits(score: dict) -> dict:
    return {p: float(v) for p, v in OVERNIGHT.per_preset_deficits(score).items()}


def acceptance_rank(score: dict) -> tuple:
    return tuple(OVERNIGHT._acceptance_rank(score))


def experiment_threshold_for(experiment_dir, claimed_preset, claimed_metric):
    """Return (threshold, note) for an experiment/(preset, metric) claim.

    ``threshold`` is None (with an explanatory note) for unknown experiments
    or unlisted (preset, metric) pairs.
    """
    name = Path(experiment_dir).name
    table = EXPERIMENT_THRESHOLDS.get(name)
    if table is None:
        return None, (
            f"no experiment threshold table for experiment {name!r}; "
            "min_claimed_improvement=None (legacy acceptance)"
        )
    threshold = table.get((claimed_preset, claimed_metric))
    if threshold is None:
        return None, (
            f"no threshold for experiment {name!r} claimed "
            f"{claimed_preset}/{claimed_metric}; "
            "min_claimed_improvement=None (legacy acceptance)"
        )
    return float(threshold), (
        f"experiment {name!r} requires claimed {claimed_preset}/{claimed_metric} "
        f"improvement >= {float(threshold)}"
    )


def acceptance_decision(
    new_score,
    old_score,
    claimed_preset=None,
    claimed_metric=None,
    *,
    min_claimed_improvement: float | None = None,
    tests_passed: bool | None = None,
):
    """Part F acceptance decision, delegated to overnight.acceptance_decision."""
    if claimed_preset is not None and claimed_metric is not None:
        if claimed_preset not in PRESETS:
            raise ValueError(f"unknown claimed preset: {claimed_preset!r}")
        if claimed_metric not in PRIMARY_OUTCOMES:
            raise ValueError(f"claimed metric must be a primary outcome, got {claimed_metric!r}")
    # Pass the keyword-only threshold/tests arguments through when the
    # overnight callable exposes them (its current interface); this keeps
    # older checkouts/mocks with the legacy signature callable.
    try:
        params = inspect.signature(OVERNIGHT.acceptance_decision).parameters
    except (TypeError, ValueError):
        params = {}
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    extra = {}
    if accepts_kwargs or "min_claimed_improvement" in params:
        extra["min_claimed_improvement"] = min_claimed_improvement
    if accepts_kwargs or "tests_passed" in params:
        extra["tests_passed"] = tests_passed
    return OVERNIGHT.acceptance_decision(new_score, old_score, claimed_preset, claimed_metric, **extra)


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


def _log_completed_steps(log: dict):
    """(value, source) of top-level completed/total steps, else (None, None).

    Real logs record the matched budget as top-level ``environment_steps``
    (and ``total_environment_steps``); ``best_validation.environment_steps``
    is only the best checkpoint's step and is *not* completed-steps proof.
    """
    for key in ("environment_steps", "total_environment_steps", "completed_environment_steps"):
        if key in log:
            return log.get(key), key
    return None, None


def _log_validation_seeds(log: dict):
    """(value, source) of recorded validation seeds, else (None, None)."""
    if "validation_seeds" in log:
        return log.get("validation_seeds"), "validation_seeds"
    best = log.get("best_validation")
    if isinstance(best, dict) and "seeds" in best:
        return best.get("seeds"), "best_validation.seeds"
    return None, None


def _verify_log_provenance(log, label, *, expected_steps, expected_config=None, config_label=None):
    """Reject logs without matched-budget provenance (never silently accept).

    Raises ValueError naming the missing provenance when the completed-steps
    or validation-seeds fields are absent, when completed steps differ from
    ``expected_steps``, when recorded validation seeds are not 5000..5029,
    or (when ``expected_config`` is given) when the log's resolved config
    subset disagrees with the expected TrainingConfig dict.
    """
    completed, steps_source = _log_completed_steps(log)
    if steps_source is None:
        raise ValueError(
            f"{label}: missing completed-steps provenance: no top-level "
            "environment_steps/total_environment_steps field in training_log.json; "
            f"cannot verify matched budget of {expected_steps} environment steps"
        )
    if isinstance(completed, bool) or not _is_finite_number(completed) or int(completed) != completed or int(completed) != int(expected_steps):
        raise ValueError(
            f"{label}: completed environment_steps must equal {expected_steps} "
            f"(got {completed!r} from {steps_source})"
        )
    seeds, seeds_source = _log_validation_seeds(log)
    if seeds_source is None:
        raise ValueError(
            f"{label}: missing validation-seeds provenance: no validation_seeds "
            "(or best_validation.seeds) field in training_log.json; "
            f"cannot verify validation seeds are {list(REQUIRED_VALIDATION_SEEDS)}"
        )
    if not isinstance(seeds, list) or [int(s) if _is_finite_number(s) else s for s in seeds] != list(REQUIRED_VALIDATION_SEEDS):
        raise ValueError(
            f"{label}: validation seeds must be {list(REQUIRED_VALIDATION_SEEDS)} "
            f"(got {seeds!r} from {seeds_source})"
        )
    if expected_config is not None:
        resolved = None
        for key in ("training_config", "config"):
            candidate = log.get(key)
            if isinstance(candidate, dict):
                resolved = candidate
                break
        if resolved is None:
            raise ValueError(
                f"{label}: missing resolved training-config provenance: no "
                "training_config/config object in training_log.json to compare "
                f"against {config_label or 'expected config'}"
            )
        mismatches = []
        for key in sorted(set(resolved) & set(expected_config)):
            if key in ("preset", "seed"):
                continue  # vary per run; the experiment YAML carries seed 0/default
            log_value, exp_value = resolved[key], expected_config[key]
            if isinstance(log_value, (int, float)) and isinstance(exp_value, (int, float)) and not isinstance(log_value, bool) and not isinstance(exp_value, bool):
                if not math.isclose(float(log_value), float(exp_value), rel_tol=0.0, abs_tol=0.0):
                    mismatches.append(f"{key}: log {log_value!r} != config {exp_value!r}")
            elif log_value != exp_value:
                mismatches.append(f"{key}: log {log_value!r} != config {exp_value!r}")
        if mismatches:
            raise ValueError(
                f"{label}: training config mismatch vs {config_label or 'expected config'}: "
                + "; ".join(mismatches)
            )
    return {"completed_environment_steps": int(completed), "validation_seeds": list(REQUIRED_VALIDATION_SEEDS)}


def _load_expected_config(config_path):
    """Load an experiment YAML via TrainingConfig and return its dict form."""
    config_path = Path(config_path)
    src = REPO / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    try:
        from aeromarl.training_config import load_training_config
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise RuntimeError(f"cannot import TrainingConfig loader to read --config {config_path}: {exc}") from exc
    loaded = load_training_config(config_path)  # ValueError/OSError propagate loudly
    return loaded.to_dict()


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
    completed_steps, completed_steps_source = _log_completed_steps(log)
    recorded_seeds, recorded_seeds_source = _log_validation_seeds(log)
    return {
        "preset": preset,
        "seed": seed,
        "run_dir": run_dir,
        "metrics_source": source,
        "best_validation_id": validation_id,
        "best_validation_environment_steps": env_steps,
        "completed_environment_steps": completed_steps,
        "completed_environment_steps_source": completed_steps_source,
        "validation_seeds": recorded_seeds,
        "validation_seeds_source": recorded_seeds_source,
        "survivor_detection_rate": float(detection),
        "exploration_coverage": float(coverage),
        "mission_efficiency": efficiency,
        "collision_frequency": float(collisions),
        "mission_completion_rate": 1.0 - excluded / episode_count,
        "episode_count": episode_count,
        "excluded_episode_count": excluded,
        "completed_episode_count": completed,
    }


def load_run(
    run_dir: Path,
    preset: str,
    seed: int,
    *,
    expected_steps: int = DEFAULT_EXPECTED_STEPS,
    expected_config: dict | None = None,
    config_label: str | None = None,
) -> dict:
    run_dir = Path(run_dir)
    log_path = run_dir / "training_log.json"
    if not log_path.exists():
        raise FileNotFoundError(f"missing training log: {log_path}")
    try:
        log = json.loads(log_path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {log_path}: {exc}") from exc
    label = f"{preset} seed {seed} ({run_dir.name})"
    if isinstance(log, dict):
        provenance = _verify_log_provenance(
            log,
            label,
            expected_steps=expected_steps,
            expected_config=expected_config,
            config_label=config_label,
        )
    else:
        provenance = {"completed_environment_steps": None, "validation_seeds": None}
    run = extract_best_validation(log, preset=preset, seed=seed, run_dir=run_dir.name)
    run.update(provenance)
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


def build_score(runs: list[dict]) -> dict:
    """Overnight-shaped score dict via overnight._score_from_runs (sole source).

    Per-preset mission completion in the returned dict is overnight's pooled
    ``1 - total_excluded/total_episodes``; this module does not recompute it.
    """
    _validate_complete(runs)
    raw = OVERNIGHT._score_from_runs(_overnight_runs(runs))
    # Normalise to plain floats/None (overnight may retain raw scalars).
    return {
        "score": {k: _finite_or_none(v) for k, v in raw["score"].items()},
        "per_preset": {p_: {k: _finite_or_none(v) for k, v in cells.items()} for p_, cells in raw["per_preset"].items()},
        "per_seed": {
            p_: {s: {k: _finite_or_none(v) for k, v in cell.items()} for s, cell in seeds.items()}
            for p_, seeds in raw["per_seed"].items()
        },
        "run_count": raw["run_count"],
    }


def load_campaign(
    experiment_dir,
    *,
    expected_steps: int = DEFAULT_EXPECTED_STEPS,
    config_path=None,
    expected_config: dict | None = None,
) -> dict:
    """Load and score one complete campaign directory (raises on incomplete evidence)."""
    root = Path(experiment_dir)
    if expected_config is None and config_path is not None:
        expected_config = _load_expected_config(config_path)
    config_label = str(Path(config_path)) if config_path is not None else None
    discovered = discover_runs(root)
    runs = [
        load_run(
            d["run_dir"],
            d["preset"],
            d["seed"],
            expected_steps=expected_steps,
            expected_config=expected_config,
            config_label=config_label,
        )
        for d in discovered
    ]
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
                "completed_environment_steps": r.get("completed_environment_steps"),
                "validation_seeds": r.get("validation_seeds"),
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
        lines.append(
            f"  experiment threshold: {acc.get('experiment_threshold')} "
            f"(min_claimed_improvement={acc.get('min_claimed_improvement')}); "
            f"{acc.get('threshold_note') or ''} tests_passed={acc.get('tests_passed')}"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ aggregate


def aggregate_campaign(
    experiment_dir,
    incumbent_dir=None,
    *,
    claimed_preset: str | None = None,
    claimed_metric: str | None = None,
    tests_passed: bool | None = None,
    expected_steps: int = DEFAULT_EXPECTED_STEPS,
    config_path=None,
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

    campaign = load_campaign(experiment_dir, expected_steps=expected_steps, config_path=config_path)
    score = campaign["score_dict"]
    runs = campaign["runs"]
    deficits = per_preset_deficits(score)
    beating = presets_beating_baseline(score)
    worst_preset = max(PRESETS, key=lambda p: deficits[p])
    total_deficit = sum(deficits.values())

    acceptance_payload = None
    incumbent_score = None
    experiment_threshold = None
    threshold_note = "no incumbent campaign; experiment threshold not applied"
    if incumbent_dir is not None:
        incumbent = load_campaign(incumbent_dir, expected_steps=expected_steps)
        incumbent_score = incumbent["score_dict"]
        # Claimed (preset, metric) for the threshold lookup: the caller's
        # override when given, else overnight's own derivation (largest
        # primary gain vs incumbent) -- the same claim acceptance will use.
        if claimed_preset is not None and claimed_metric is not None:
            lookup_preset, lookup_metric = claimed_preset, claimed_metric
        else:
            lookup_preset, lookup_metric = OVERNIGHT._claimed_improvement(score, incumbent_score)
        experiment_threshold, threshold_note = experiment_threshold_for(
            experiment_dir, lookup_preset, lookup_metric
        )
        accepted, reason, info = acceptance_decision(
            score,
            incumbent_score,
            claimed_preset,
            claimed_metric,
            min_claimed_improvement=experiment_threshold,
            tests_passed=tests_passed,
        )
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
            "experiment_threshold": info.get("experiment_threshold", experiment_threshold),
            "min_claimed_improvement": info.get("min_claimed_improvement", experiment_threshold),
            "threshold_note": info.get("threshold_note", threshold_note),
            "tests_passed": info.get("tests_passed", tests_passed),
            "claimed_gain": info.get("claimed_gain"),
        }

    payload = {
        "experiment_dir": str(Path(experiment_dir)),
        "incumbent_dir": str(Path(incumbent_dir)) if incumbent_dir is not None else None,
        "baseline_targets": {p: dict(BASELINE_TARGETS[p]) for p in PRESETS},
        "baseline_collision_targets": dict(BASELINE_COLLISION_TARGETS),
        "acceptance_logic_source": (
            "scripts/overnight.py (sole source, imported: _score_from_runs, deficit, "
            "per_preset_deficits, presets_beating_baseline, _acceptance_rank, "
            "_claimed_improvement, acceptance_decision)"
        ),
        "experiment_threshold": experiment_threshold,
        "min_claimed_improvement": experiment_threshold,
        "threshold_note": threshold_note,
        "tests_passed": tests_passed,
        "expected_steps": expected_steps,
        "config_path": str(Path(config_path)) if config_path is not None else None,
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
        "--tests-passed",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "whether the test suite passed for the candidate (passed to the "
            "overnight acceptance decision); omit for legacy behaviour, "
            "--no-tests-passed records a failing suite"
        ),
    )
    parser.add_argument(
        "--expected-steps",
        type=int,
        default=DEFAULT_EXPECTED_STEPS,
        help=f"completed environment steps required in every log (default {DEFAULT_EXPECTED_STEPS})",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="experiment YAML; candidate logs' resolved config must match it (via TrainingConfig)",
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
            tests_passed=args.tests_passed,
            expected_steps=args.expected_steps,
            config_path=args.config,
        )
    except (ValueError, FileNotFoundError, OSError, RuntimeError) as exc:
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
