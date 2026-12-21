#!/usr/bin/env python3
"""Summarize recorded Part 2 training runs under a results directory.

Scans ``train_<preset>_seed_<seed>/training_log.json`` run directories and
their artifacts (selected checkpoint, JSON/CSV logs, learning-curve PNG) and
writes ``training_runs_summary.json`` in the results directory, matching the
schema of the recorded summary committed with the Part 2 results. Each run
is verified against its directory name, configuration, sequential
update/validation records, selected validation entry, and artifact presence;
problems are reported in ``verification_errors`` and make the command exit
non-zero while still writing the summary.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aeromarl.presets import PRESET_NAMES  # noqa: E402
from aeromarl.training_artifacts import (  # noqa: E402
    TRAINING_FORMAT,
    TRAINING_FORMAT_VERSION,
)

SUMMARY_FORMAT = "aeromarl-training-runs-summary"
SUMMARY_FORMAT_VERSION = 1
ARTIFACT_NAMES = (
    "checkpoint.pt",
    "learning_curves.png",
    "training_log.json",
    "updates.csv",
    "validation_metrics.csv",
)
METRIC_NAMES = (
    "collision_frequency",
    "exploration_coverage",
    "mission_efficiency",
    "redundant_exploration",
    "survivor_detection_rate",
)
RUN_DIRECTORY_PATTERN = re.compile(r"^train_(.+)_seed_(\d+)$")


def _preset_order(preset: str) -> tuple[int, str]:
    if preset in PRESET_NAMES:
        return (PRESET_NAMES.index(preset), preset)
    return (len(PRESET_NAMES), preset)


def _finite_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _valid_non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _metric_aggregate(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "std": None}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {"count": len(values), "mean": mean, "std": math.sqrt(variance)}


def _check_sequential(
    records: Any, key: str, label: str, errors: list[str], prefix: str
) -> list[Any]:
    if not isinstance(records, list):
        errors.append(f"{prefix}: {label} records must be a list")
        return []
    for position, record in enumerate(records, start=1):
        number = record.get(key) if isinstance(record, dict) else None
        if number != position:
            errors.append(
                f"{prefix}: {label} record {position} has {key}={number!r}"
            )
    return records


def _run_record(
    run_dir: Path, log: Any, errors: list[str]
) -> tuple[dict[str, Any] | None, bool]:
    """Build one summary run record, appending verification errors."""

    prefix = run_dir.name
    match = RUN_DIRECTORY_PATTERN.match(run_dir.name)
    assert match is not None  # discovery only yields matching directories
    directory_preset = match.group(1)
    directory_seed = int(match.group(2))
    local_errors: list[str] = []

    if not isinstance(log, dict):
        errors.append(f"{prefix}: training_log.json must contain an object")
        return None, False

    if log.get("format") != TRAINING_FORMAT:
        local_errors.append(
            f"{prefix}: training log format {log.get('format')!r} does not "
            f"match {TRAINING_FORMAT!r}"
        )
    if log.get("format_version") != TRAINING_FORMAT_VERSION:
        local_errors.append(
            f"{prefix}: training log format_version "
            f"{log.get('format_version')!r} does not match "
            f"{TRAINING_FORMAT_VERSION}"
        )
    preset = log.get("preset")
    if preset != directory_preset:
        local_errors.append(
            f"{prefix}: log preset {preset!r} does not match directory "
            f"preset {directory_preset!r}"
        )
    seed = log.get("seed")
    if seed != directory_seed:
        local_errors.append(
            f"{prefix}: log seed {seed!r} does not match directory seed "
            f"{directory_seed}"
        )

    config = log.get("config")
    if not isinstance(config, dict):
        local_errors.append(f"{prefix}: training log config must be an object")
        config = {}
    if config.get("preset") != directory_preset:
        local_errors.append(
            f"{prefix}: config preset {config.get('preset')!r} does not "
            f"match directory preset {directory_preset!r}"
        )
    if config.get("seed") != directory_seed:
        local_errors.append(
            f"{prefix}: config seed {config.get('seed')!r} does not match "
            f"directory seed {directory_seed}"
        )
    budget = log.get(
        "total_environment_steps", config.get("total_environment_steps")
    )
    if config.get("total_environment_steps") != budget:
        local_errors.append(
            f"{prefix}: config total_environment_steps "
            f"{config.get('total_environment_steps')!r} does not match log "
            f"total_environment_steps {budget!r}"
        )
    if not _valid_non_negative_int(budget) or budget == 0:
        local_errors.append(
            f"{prefix}: total_environment_steps {budget!r} is not a "
            "positive integer"
        )
        budget_value = None
    else:
        budget_value = budget

    updates = _check_sequential(
        log.get("updates"), "update", "update", local_errors, prefix
    )
    validations = _check_sequential(
        log.get("validations"), "validation", "validation", local_errors, prefix
    )

    best = log.get("best_validation")
    selected_metrics: dict[str, float | None] = {}
    selected_steps = None
    selected_episode_count = None
    selected_excluded = None
    selected_wall_clock = None
    if not isinstance(best, dict):
        local_errors.append(f"{prefix}: best_validation must be an object")
    else:
        best_number = best.get("validation")
        if (
            not isinstance(best_number, int)
            or isinstance(best_number, bool)
            or not 1 <= best_number <= len(validations)
        ):
            local_errors.append(
                f"{prefix}: best_validation validation={best_number!r} is "
                "out of range"
            )
        else:
            selected_record = validations[best_number - 1]
            if (
                isinstance(selected_record, dict)
                and selected_record.get("metrics") != best.get("metrics")
            ):
                local_errors.append(
                    f"{prefix}: best_validation metrics do not match "
                    f"validation {best_number}"
                )
            if (
                isinstance(selected_record, dict)
                and selected_record.get("environment_steps")
                != best.get("environment_steps")
            ):
                local_errors.append(
                    f"{prefix}: best_validation environment_steps do not "
                    f"match validation {best_number}"
                )
        selected_steps = best.get("environment_steps")
        if not _valid_non_negative_int(selected_steps):
            local_errors.append(
                f"{prefix}: selected environment_steps {selected_steps!r} "
                "is not a non-negative integer"
            )
            selected_steps = None
        selected_episode_count = best.get("episode_count")
        if not _valid_non_negative_int(selected_episode_count):
            local_errors.append(
                f"{prefix}: selected episode_count "
                f"{selected_episode_count!r} is not a non-negative integer"
            )
            selected_episode_count = None
        selected_excluded = best.get("excluded_episode_count")
        if not _valid_non_negative_int(selected_excluded):
            local_errors.append(
                f"{prefix}: selected excluded_episode_count "
                f"{selected_excluded!r} is not a non-negative integer"
            )
            selected_excluded = None
        selected_wall_clock = _finite_float_or_none(best.get("wall_clock_seconds"))
        if selected_wall_clock is None:
            local_errors.append(
                f"{prefix}: selected wall_clock_seconds "
                f"{best.get('wall_clock_seconds')!r} is not a finite number"
            )
        metrics_entry = best.get("metrics")
        if not isinstance(metrics_entry, dict):
            local_errors.append(f"{prefix}: selected metrics must be an object")
            metrics_entry = {}
        for name in METRIC_NAMES:
            metric = metrics_entry.get(name)
            mean_value = metric.get("mean") if isinstance(metric, dict) else None
            finite = _finite_float_or_none(mean_value)
            if mean_value is not None and finite is None:
                local_errors.append(
                    f"{prefix}: selected metric {name} mean {mean_value!r} "
                    "is not a finite number or null"
                )
            selected_metrics[name] = finite

    wall_clock = _finite_float_or_none(log.get("wall_clock_seconds"))
    if wall_clock is None:
        local_errors.append(
            f"{prefix}: wall_clock_seconds {log.get('wall_clock_seconds')!r} "
            "is not a finite number"
        )
    environment_steps = log.get("environment_steps")
    if not _valid_non_negative_int(environment_steps):
        local_errors.append(
            f"{prefix}: environment_steps {environment_steps!r} is not a "
            "non-negative integer"
        )
        environment_steps = None

    artifacts = {}
    for name in ARTIFACT_NAMES:
        artifact_path = run_dir / name
        artifacts[name] = str(artifact_path)
        if not artifact_path.is_file() or artifact_path.stat().st_size == 0:
            local_errors.append(f"{prefix}: missing artifact {name}")

    errors.extend(local_errors)
    record = {
        "artifacts": artifacts,
        "budget_environment_steps": budget_value,
        "checkpoint_path": str(run_dir / "checkpoint.pt"),
        "code_commit": log.get("code_commit"),
        "device": log.get("device"),
        "environment_steps": environment_steps,
        "preset": preset if isinstance(preset, str) else directory_preset,
        "seed": seed if _valid_non_negative_int(seed) else directory_seed,
        "selected_environment_steps": selected_steps,
        "selected_validation_episode_count": selected_episode_count,
        "selected_validation_excluded_episode_count": selected_excluded,
        "selected_validation_metrics": selected_metrics,
        "selected_wall_clock_seconds": selected_wall_clock,
        "update_count": len(updates),
        "validation_count": len(validations),
        "wall_clock_seconds": wall_clock,
    }
    return record, not local_errors


def build_training_runs_summary(results_dir: Path | str) -> dict[str, Any]:
    """Scan ``results_dir`` run directories and build the summary mapping."""

    root = Path(results_dir).resolve()
    errors: list[str] = []
    runs: list[dict[str, Any]] = []
    verified_run_count = 0
    seen: set[tuple[str, int]] = set()

    if not root.is_dir():
        errors.append(f"results directory {root} does not exist")
        run_dirs: list[Path] = []
    else:
        run_dirs = sorted(
            (
                child
                for child in root.iterdir()
                if child.is_dir() and RUN_DIRECTORY_PATTERN.match(child.name)
            ),
            key=lambda child: child.name,
        )

    for run_dir in run_dirs:
        match = RUN_DIRECTORY_PATTERN.match(run_dir.name)
        assert match is not None
        key = (match.group(1), int(match.group(2)))
        if key in seen:
            errors.append(f"{run_dir.name}: duplicate training run")
            continue
        seen.add(key)
        log_path = run_dir / "training_log.json"
        if not log_path.is_file():
            errors.append(f"{run_dir.name}: missing artifact training_log.json")
            continue
        try:
            log = json.loads(log_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(
                f"{run_dir.name}: could not read training_log.json: {error}"
            )
            continue
        record, verified = _run_record(run_dir, log, errors)
        if record is not None:
            runs.append(record)
            verified_run_count += 1 if verified else 0

    if root.is_dir() and not run_dirs:
        errors.append(f"no training runs found under {root}")

    runs.sort(
        key=lambda run: (
            _preset_order(str(run["preset"])),
            run["preset"],
            run["seed"],
        )
    )
    presets: list[str] = []
    for run in runs:
        if run["preset"] not in presets:
            presets.append(run["preset"])
    presets.sort(key=_preset_order)
    seeds = sorted({run["seed"] for run in runs})

    budgets = {
        run["budget_environment_steps"]
        for run in runs
        if run["budget_environment_steps"] is not None
    }
    code_commits = {
        run["code_commit"] for run in runs if run["code_commit"] is not None
    }

    per_preset_aggregates: dict[str, Any] = {}
    for preset in presets:
        preset_runs = sorted(
            (run for run in runs if run["preset"] == preset),
            key=lambda run: run["seed"],
        )
        per_preset_aggregates[preset] = {
            "seeds": [run["seed"] for run in preset_runs],
            "selected_validation_metric_mean_std_across_seeds": {
                name: _metric_aggregate(
                    [
                        float(run["selected_validation_metrics"][name])
                        for run in preset_runs
                        if run["selected_validation_metrics"][name] is not None
                    ]
                )
                for name in METRIC_NAMES
            },
        }

    return {
        "budget_environment_steps": (
            next(iter(budgets)) if len(budgets) == 1 else None
        ),
        "code_commit": (
            next(iter(code_commits)) if len(code_commits) == 1 else None
        ),
        "format": SUMMARY_FORMAT,
        "format_version": SUMMARY_FORMAT_VERSION,
        "per_preset_aggregates": per_preset_aggregates,
        "presets": presets,
        "results_root": str(root),
        "runs": runs,
        "seeds": seeds,
        "verification_errors": errors,
        "verification_passed": bool(runs)
        and verified_run_count == len(runs)
        and not errors,
        "verified_run_count": verified_run_count,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Scan train_<preset>_seed_<seed> directories under a results "
            "directory and write training_runs_summary.json there."
        )
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="results directory to scan (default: results)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    results_dir = Path(args.results_dir).resolve()
    summary = build_training_runs_summary(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "training_runs_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Training runs summary: {summary_path}")
    print(
        f"Runs: {len(summary['runs'])} "
        f"(verified: {summary['verified_run_count']}), "
        f"verification passed: {summary['verification_passed']}"
    )
    for error in summary["verification_errors"]:
        print(f"verification error: {error}", file=sys.stderr)
    return 0 if summary["verification_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
