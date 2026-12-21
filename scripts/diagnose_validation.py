#!/usr/bin/env python3
"""Validation-only behavioral diagnostics for a learned-policy checkpoint.

Loads a learned-policy checkpoint for one evaluation preset, runs its greedy
deterministic policy on the validation split (``seeds_for_split("validation")``,
30 scenarios) through :func:`aeromarl.runner.run_episode`, and emits a JSON
summary of behavioral diagnostics derived purely from the recorded episode
results. Diagnostics are observational only: they never influence actions,
rewards, or checkpoint ranking (ADR-0002).

Diagnostic definitions (all per episode unless stated):

- ``stay_fraction``: fraction of drone-steps whose action is ``"stay"``.
- ``blocked_move_attempt_*``: drone-steps with a non-``"stay"`` action whose
  realized position did not change. Under :class:`AeroMARLEnv` simultaneous
  movement semantics such a step was blocked by a wall, the map border, a
  drone occupying the target at the start of the step, or a same-target
  conflict; intentional ``"stay"`` steps are excluded.
- same-target conflicts: steps where two or more drones issued non-``"stay"``
  actions intending the same destination cell (start position +
  ``ACTION_DELTAS[action]``), regardless of why they were blocked. A mover
  aiming at a staying/already-occupied cell is an occupancy block, not a
  same-target conflict. Sub-counts split conflicting drone-steps by realized
  outcome (blocked vs. reached the intended cell; the latter is 0 for genuine
  ``AeroMARLEnv`` episodes, where every conflicting mover is blocked).
- ``stationary_drone_steps``: drone-steps with a non-``"stay"`` action and no
  position change (equal to the blocked-move count by construction);
  ``stationary_steps_any_drone`` counts timesteps with at least one such
  drone-step; ``two_consecutive_stationary_drone_steps`` counts drone-steps
  (after the first) that were stationary while acting non-``"stay"`` and whose
  immediately preceding transition was also stationary (any action).
- two-step reversals: consecutive realized positions ``A -> B -> A`` with
  ``A != B`` (overlapping windows, realized movement only).
- coverage at 25/50/75/100% of the step budget: coverage after
  ``ceil(fraction * budget)`` transitions. If the episode ended early
  (completed), the final coverage is carried forward to later checkpoints.
- final-20 no-growth fraction: share of the last ``min(20, steps)`` transitions
  whose post-step coverage did not exceed the pre-step coverage (the first
  transition compares against the initial/reset coverage).
- completion/exclusion follows ``aeromarl.metrics``: an episode is complete
  when all survivors were found (vacuously true with zero survivors);
  otherwise it is excluded and its remaining survivors are reported.

Coverage/step-limit/survivor values are read from the per-step ``info`` dicts
recorded by the environment (``coverage`` or ``covered_open_cells`` /
``total_open_cells``), falling back to the union of drones' open-memory cells
when a recorded info dict omits coverage fields.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aeromarl import (  # noqa: E402
    PRESET_NAMES,
    AeroMARLEnv,
    preset_config,
    run_episode,
    seeds_for_split,
)
from aeromarl.checkpoint import resolve_checkpoint  # noqa: E402
from aeromarl.env import ACTION_DELTAS, CELL_OPEN  # noqa: E402
import numpy as np  # noqa: E402

#: Budget fractions reported by :func:`coverage_at_budget_fractions`.
BUDGET_FRACTIONS: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
#: Width (in transitions) of the trailing no-coverage-growth window.
FINAL_WINDOW_STEPS = 20

Cell = tuple[int, int]


def _cell(value: Any) -> Cell:
    if isinstance(value, Mapping) and "position" in value:
        value = value["position"]
    try:
        row, col = value
    except (TypeError, ValueError) as error:
        raise ValueError(f"observation position {value!r} is not a (row, col) pair") from error
    return (int(row), int(col))


def _transitions(episode: Any) -> list[Any]:
    transitions = getattr(episode, "transitions", None)
    if transitions is None:
        raise TypeError("episode must expose a 'transitions' sequence (EpisodeResult-like)")
    return list(transitions)


def _positions_series(episode: Any) -> list[list[Cell]]:
    """Return ``[initial, after step 1, ..., after step N]`` drone positions."""
    transitions = _transitions(episode)
    initial = getattr(episode, "initial_observations", None)
    if initial:
        series = [[_cell(obs) for obs in initial]]
    elif transitions:
        series = [[_cell(obs) for obs in transitions[0].observations]]
    else:
        series = [[]]
    for transition in transitions:
        series.append([_cell(obs) for obs in transition.next_observations])
    widths = {len(row) for row in series}
    if len(widths) > 1:
        raise ValueError(f"inconsistent drone counts across episode steps: {sorted(widths)}")
    return series


def _info_coverage(info: Any, observations: Sequence[Any] = ()) -> float | None:
    if not isinstance(info, Mapping):
        return None
    if "coverage" in info and info["coverage"] is not None:
        return float(info["coverage"])
    covered = info.get("covered_open_cells")
    total_open = info.get("total_open_cells")
    if covered is not None and total_open:
        return float(covered) / float(total_open)
    if observations and total_open:
        open_cells: set[Cell] = set()
        for observation in observations:
            if isinstance(observation, Mapping) and "memory" in observation:
                memory = observation["memory"]
                for row, col in zip(*np.nonzero(np.asarray(memory) == CELL_OPEN)):
                    open_cells.add((int(row), int(col)))
        return len(open_cells) / float(total_open)
    return None


def _coverage_series(episode: Any) -> tuple[float, list[float]]:
    """Return ``(initial coverage, coverage after each transition)``."""
    transitions = _transitions(episode)
    initial_info = getattr(episode, "initial_info", None) or {}
    initial_observations = getattr(episode, "initial_observations", ()) or ()
    initial = _info_coverage(initial_info, initial_observations)
    after: list[float] = []
    for transition in transitions:
        value = _info_coverage(transition.info, transition.next_observations)
        after.append(0.0 if value is None else value)
    if initial is None:
        initial = after[0] if after else 0.0
    return float(initial), after


def _step_budget(episode: Any, explicit: int | None) -> int:
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int) or explicit < 1:
            raise ValueError("step_budget must be a positive integer")
        return explicit
    candidates: list[Any] = [
        getattr(episode, "final_info", None),
        getattr(episode, "summary", None),
        getattr(episode, "initial_info", None),
    ]
    transitions = _transitions(episode)
    if transitions:
        candidates += [transitions[-1].info, transitions[0].info]
    for info in candidates:
        if isinstance(info, Mapping) and info.get("step_limit") is not None:
            return int(info["step_limit"])
    return max(1, len(transitions))


def _survivor_counts(episode: Any) -> tuple[int, int, int]:
    """Return ``(found, total, remaining)`` survivors at episode end."""
    for source in (getattr(episode, "final_info", None), getattr(episode, "summary", None)):
        if isinstance(source, Mapping) and "total_survivors" in source:
            total = int(source["total_survivors"])
            found = int(source.get("found_count", 0))
            return found, total, max(0, total - found)
        if isinstance(source, Mapping) and "survivors" in source:
            total = len(source["survivors"])
            found = len(source.get("found_survivors", ()))
            return found, total, max(0, total - found)
    initial_info = getattr(episode, "initial_info", None) or {}
    total = int(initial_info.get("total_survivors", 0)) if isinstance(initial_info, Mapping) else 0
    return 0, total, total


def budget_checkpoint_steps(
    step_budget: int, fractions: Sequence[float] = BUDGET_FRACTIONS
) -> dict[str, int]:
    """Map each budget fraction label (e.g. ``"25%"``) to its checkpoint step."""
    if isinstance(step_budget, bool) or not isinstance(step_budget, int) or step_budget < 1:
        raise ValueError("step_budget must be a positive integer")
    result: dict[str, int] = {}
    for fraction in fractions:
        if not 0.0 < fraction <= 1.0:
            raise ValueError(f"budget fraction {fraction!r} must be in (0, 1]")
        result[f"{int(round(fraction * 100))}%"] = max(1, math.ceil(fraction * step_budget))
    return result


def coverage_at_budget_fractions(
    episode: Any,
    *,
    step_budget: int | None = None,
    fractions: Sequence[float] = BUDGET_FRACTIONS,
) -> dict[str, float]:
    """Coverage at each budget fraction, carrying final coverage forward.

    Checkpoints beyond the episode length (early completion) report the final
    observed coverage; a zero-transition episode reports its initial coverage.
    """
    budget = _step_budget(episode, step_budget)
    checkpoints = budget_checkpoint_steps(budget, fractions)
    initial, after = _coverage_series(episode)
    final = after[-1] if after else initial
    result: dict[str, float] = {}
    for label, step in checkpoints.items():
        result[label] = float(after[step - 1]) if step <= len(after) else float(final)
    return result


def final_window_no_growth(
    episode: Any, *, window: int = FINAL_WINDOW_STEPS
) -> tuple[int, int, float]:
    """Return ``(window_steps, no_growth_count, no_growth_fraction)`` for the tail."""
    if isinstance(window, bool) or not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
    initial, after = _coverage_series(episode)
    used = min(window, len(after))
    if used == 0:
        return 0, 0, 0.0
    series = [initial, *after]
    tail = series[len(after) - used:]  # coverage before the window, then window steps
    no_growth = sum(
        1 for previous, current in zip(tail, tail[1:]) if current <= previous + 1e-12
    )
    return used, no_growth, no_growth / used


def final_window_no_growth_fraction(episode: Any, *, window: int = FINAL_WINDOW_STEPS) -> float:
    """Fraction of the final ``window`` transitions with no coverage growth."""
    return final_window_no_growth(episode, window=window)[2]


def diagnose_episode(episode: Any, *, step_budget: int | None = None) -> dict[str, Any]:
    """Compute all validation diagnostics for one EpisodeResult-like episode.

    Pure function of the recorded data: only ``seed``, ``initial_observations``,
    ``initial_info``, ``transitions`` (observations/actions/next_observations/
    info), ``final_info``, and ``summary`` attributes are read.
    """
    transitions = _transitions(episode)
    positions = _positions_series(episode)
    budget = _step_budget(episode, step_budget)
    initial_coverage, coverage_after = _coverage_series(episode)
    final_coverage = coverage_after[-1] if coverage_after else initial_coverage
    n_drones = len(positions[0]) if positions else 0

    stay_count = 0
    blocked_count = 0
    stationary_steps_any = 0
    conflict_events = 0
    conflict_steps = 0
    conflict_drone_steps = 0
    conflict_blocked = 0
    conflict_successful = 0
    # Per-drone "previous transition was stationary (any action)" flags.
    previous_unchanged = [False] * n_drones
    two_consecutive_stationary = 0

    for step_index, transition in enumerate(transitions):
        actions = list(transition.actions)
        if len(actions) != n_drones:
            raise ValueError(
                f"transition {step_index} has {len(actions)} action(s) for "
                f"{n_drones} drone(s)"
            )
        starts = positions[step_index]
        ends = positions[step_index + 1]
        intended: dict[Cell, list[int]] = {}
        step_blocked = False
        for drone, action in enumerate(actions):
            if action not in ACTION_DELTAS:
                raise ValueError(
                    f"transition {step_index} drone {drone} has unknown action {action!r}"
                )
            unchanged = ends[drone] == starts[drone]
            if action == "stay":
                stay_count += 1
            else:
                dr, dc = ACTION_DELTAS[action]
                target = (starts[drone][0] + dr, starts[drone][1] + dc)
                intended.setdefault(target, []).append(drone)
                if unchanged:
                    blocked_count += 1
                    step_blocked = True
                    if previous_unchanged[drone]:
                        two_consecutive_stationary += 1
            previous_unchanged[drone] = unchanged
        if step_blocked:
            stationary_steps_any += 1
        conflicts_here = [
            (target, drones) for target, drones in intended.items() if len(drones) > 1
        ]
        if conflicts_here:
            conflict_steps += 1
            conflict_events += len(conflicts_here)
            for target, drones in conflicts_here:
                conflict_drone_steps += len(drones)
                for drone in drones:
                    if ends[drone] == target:
                        conflict_successful += 1
                    elif ends[drone] == starts[drone]:
                        conflict_blocked += 1

    reversals = 0
    for drone in range(n_drones):
        trail = [row[drone] for row in positions]
        for step_index in range(len(trail) - 2):
            if trail[step_index] != trail[step_index + 1] and trail[step_index + 2] == trail[step_index]:
                reversals += 1
    reversal_windows = n_drones * max(0, len(positions) - 2)

    drone_steps = sum(len(list(t.actions)) for t in transitions)
    non_stay_count = drone_steps - stay_count
    found, total_survivors, remaining = _survivor_counts(episode)
    completed = total_survivors == 0 or found >= total_survivors
    window_used, no_growth_count, no_growth_fraction = final_window_no_growth(episode)
    collisions_info = None
    for source in (getattr(episode, "final_info", None), getattr(episode, "summary", None)):
        if isinstance(source, Mapping) and source.get("collisions") is not None:
            collisions_info = int(source["collisions"])
            break

    def _ratio(numerator: float, denominator: float) -> float:
        return float(numerator) / float(denominator) if denominator else 0.0

    return {
        "seed": int(episode.seed) if getattr(episode, "seed", None) is not None else None,
        "steps": len(transitions),
        "step_budget": budget,
        "drone_steps": drone_steps,
        "n_drones": n_drones,
        "completed": bool(completed),
        "excluded": bool(not completed),
        "found_survivors": found,
        "total_survivors": total_survivors,
        "remaining_survivors": remaining,
        "final_coverage": float(final_coverage),
        "stay_count": stay_count,
        "stay_fraction": _ratio(stay_count, drone_steps),
        "non_stay_count": non_stay_count,
        "blocked_move_attempt_count": blocked_count,
        "blocked_move_attempt_fraction": _ratio(blocked_count, drone_steps),
        "blocked_move_attempt_rate_among_non_stay": _ratio(blocked_count, non_stay_count),
        "stationary_drone_steps": blocked_count,
        "stationary_fraction": _ratio(blocked_count, drone_steps),
        "stationary_steps_any_drone": stationary_steps_any,
        "two_consecutive_stationary_drone_steps": two_consecutive_stationary,
        "same_target_conflict_events": conflict_events,
        "same_target_conflict_steps": conflict_steps,
        "same_target_conflict_drone_steps": conflict_drone_steps,
        "same_target_conflict_blocked_drone_steps": conflict_blocked,
        "same_target_conflict_successful_drone_steps": conflict_successful,
        "two_step_reversal_count": reversals,
        "two_step_reversal_eligible_windows": reversal_windows,
        "two_step_reversal_fraction": _ratio(reversals, reversal_windows),
        "coverage_at_budget_percent": coverage_at_budget_fractions(episode, step_budget=budget),
        "coverage_checkpoint_steps": budget_checkpoint_steps(budget),
        "final_window_steps": window_used,
        "final_20_no_coverage_growth_count": no_growth_count,
        "final_20_no_coverage_growth_fraction": float(no_growth_fraction),
        "collisions": collisions_info,
    }


def summarize_episodes(
    episodes: Sequence[Any],
    *,
    preset: str | None = None,
    checkpoint: str | Path | None = None,
    split: str = "validation",
    step_budget: int | None = None,
) -> dict[str, Any]:
    """Aggregate :func:`diagnose_episode` over episodes into a JSON-ready dict."""
    episode_list = list(episodes)
    if not episode_list:
        raise ValueError("at least one episode is required to summarize diagnostics")
    per_seed = [diagnose_episode(episode, step_budget=step_budget) for episode in episode_list]
    per_seed.sort(key=lambda row: (row["seed"] is None, row["seed"]))

    numeric_keys = [
        "steps", "drone_steps", "stay_count", "stay_fraction", "non_stay_count",
        "blocked_move_attempt_count", "blocked_move_attempt_fraction",
        "blocked_move_attempt_rate_among_non_stay", "stationary_drone_steps",
        "stationary_fraction", "stationary_steps_any_drone",
        "two_consecutive_stationary_drone_steps", "same_target_conflict_events",
        "same_target_conflict_steps", "same_target_conflict_drone_steps",
        "same_target_conflict_blocked_drone_steps",
        "same_target_conflict_successful_drone_steps", "two_step_reversal_count",
        "two_step_reversal_fraction", "final_window_steps",
        "final_20_no_coverage_growth_count", "final_20_no_coverage_growth_fraction",
        "found_survivors", "remaining_survivors", "final_coverage",
    ]
    count = len(per_seed)
    means = {
        key: sum(float(row[key]) for row in per_seed) / count for key in numeric_keys
    }
    coverage_means = {
        label: sum(row["coverage_at_budget_percent"][label] for row in per_seed) / count
        for label in per_seed[0]["coverage_at_budget_percent"]
    }
    completed_count = sum(1 for row in per_seed if row["completed"])
    return {
        "preset": preset,
        "split": split,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "episode_count": count,
        "seeds": [row["seed"] for row in per_seed],
        "step_budget": per_seed[0]["step_budget"],
        "completed_count": completed_count,
        "excluded_episode_count": count - completed_count,
        "completion_rate": completed_count / count,
        "remaining_survivors_total": sum(row["remaining_survivors"] for row in per_seed),
        "aggregate_mean": means,
        "coverage_at_budget_percent_mean": coverage_means,
        "pooled": {
            "drone_steps": sum(row["drone_steps"] for row in per_seed),
            "stay_count": sum(row["stay_count"] for row in per_seed),
            "blocked_move_attempt_count": sum(
                row["blocked_move_attempt_count"] for row in per_seed
            ),
            "same_target_conflict_events": sum(
                row["same_target_conflict_events"] for row in per_seed
            ),
            "same_target_conflict_drone_steps": sum(
                row["same_target_conflict_drone_steps"] for row in per_seed
            ),
            "two_step_reversal_count": sum(row["two_step_reversal_count"] for row in per_seed),
        },
        "per_seed": per_seed,
    }


def run_validation_diagnostics(
    checkpoint: str | Path | None = None,
    *,
    preset: str = "default",
    device: str = "cpu",
    seeds: Sequence[int] | None = None,
    policy: Any = None,
    split: str = "validation",
) -> dict[str, Any]:
    """Run ``policy`` (or a checkpoint) on ``split`` seeds and summarize.

    With ``policy=None`` the checkpoint is resolved via
    :func:`aeromarl.checkpoint.resolve_checkpoint` for ``preset``; an explicit
    ``policy`` callable (used by tests) takes precedence and ``checkpoint`` is
    ignored for action selection but still recorded in the summary.
    """
    config = preset_config(preset)
    if policy is None:
        if checkpoint is None:
            raise ValueError("a checkpoint path is required when no policy is given")
        resolved_policy = resolve_checkpoint(
            checkpoint, preset=preset, config=config, device=device
        )
    else:
        resolved_policy = policy
    resolved_seeds = tuple(seeds_for_split(split)) if seeds is None else tuple(int(s) for s in seeds)
    environment = AeroMARLEnv(config)
    episodes = [run_episode(environment, resolved_policy, seed) for seed in resolved_seeds]
    return summarize_episodes(
        episodes, preset=preset, checkpoint=checkpoint, split=split, step_budget=config.step_limit
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the validation-diagnostics CLI parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Run a greedy learned-policy checkpoint on the validation split "
            "(30 scenarios) and print validation-only behavioral diagnostics "
            "as JSON. Diagnostics never affect actions, rewards, or ranking."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="learned-policy checkpoint file saved by save_checkpoint",
    )
    parser.add_argument(
        "--preset",
        choices=PRESET_NAMES,
        default="default",
        help=(
            "evaluation preset whose settings and checkpoint compatibility are "
            f"used (default: default; choices: {', '.join(PRESET_NAMES)})"
        ),
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="explicit inference device, for example cpu, mps, or cuda (default: cpu)",
    )
    parser.add_argument(
        "--output",
        "--out",
        dest="output",
        type=Path,
        default=None,
        help="also write the JSON summary to this path (default: stdout only)",
    )
    return parser


build_diagnose_validation_parser = build_parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = run_validation_diagnostics(
            args.checkpoint, preset=args.preset, device=args.device
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    text = json.dumps(payload, indent=2)
    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        except OSError as error:
            parser.error(str(error))
        print(f"Wrote validation diagnostics: {args.output}", file=sys.stderr)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
