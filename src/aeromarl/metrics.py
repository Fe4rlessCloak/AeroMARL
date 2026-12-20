"""Proposal metrics computed per episode and summarised across episodes.

Metric functions are pure functions of recorded runner results:
:func:`compute_episode_metrics` extracts the five per-episode proposal
measures from a completed :class:`EpisodeResult`, and
:func:`summarize_metrics` / :func:`summarize_episodes` aggregate them into
mean and population standard deviation across episodes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Sequence

from aeromarl.runner import EpisodeResult


@dataclass(frozen=True)
class EpisodeMetrics:
    """The five proposal measures for one recorded episode.

    ``mission_efficiency`` is the number of steps until all survivors were
    found, or ``None`` when the episode ended without finding every survivor.
    An episode is complete whenever all survivors were found, even if the
    final survivor was found on the last allowed step (step == step_limit);
    only episodes ending without all survivors found are excluded.

    ``collision_frequency`` is the collision count for this one episode
    (collisions per episode). Its mean across episodes is the collision
    frequency per episode reported in :class:`MetricsSummary`.
    """

    survivor_detection_rate: float
    exploration_coverage: float
    mission_efficiency: int | None
    redundant_exploration: float
    collision_frequency: int


@dataclass(frozen=True)
class MetricSummary:
    """Mean and population standard deviation of one metric across episodes."""

    mean: float
    std: float


@dataclass(frozen=True)
class MetricsSummary:
    """Mean and standard deviation of every metric across a set of episodes.

    ``excluded_episode_count`` is the number of episodes that ended without
    finding all survivors and were therefore excluded from the
    mission-efficiency summary; it is reported alongside the
    ``survivor_detection_rate`` summary, as required by the spec. Episodes
    complete whenever all survivors are found, including on the step limit.
    When no episode completed the mission, mission efficiency is ``nan``.
    """

    episode_count: int
    excluded_episode_count: int
    survivor_detection_rate: MetricSummary
    exploration_coverage: MetricSummary
    mission_efficiency: MetricSummary
    redundant_exploration: MetricSummary
    collision_frequency: MetricSummary


METRIC_NAMES: tuple[str, ...] = tuple(
    field.name
    for field in fields(MetricsSummary)
    if field.name not in {"episode_count", "excluded_episode_count"}
)


def _summarize_values(values: Sequence[float]) -> MetricSummary:
    if not values:
        return MetricSummary(mean=math.nan, std=math.nan)
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return MetricSummary(mean=float(mean), std=float(math.sqrt(variance)))


def compute_episode_metrics(result: EpisodeResult) -> EpisodeMetrics:
    """Compute the five per-episode metrics from a recorded episode result.

    Mission efficiency is included for any episode in which all survivors were
    found, even when the final survivor was found on the step limit. Episodes
    ending with survivors still unfound are excluded (``None``).
    """

    # ``EpisodeResult.summary`` mirrors final_info plus total_rewards and is
    # kept for backward compatibility with metrics and tests.
    summary = result.summary
    total_survivors = int(summary["total_survivors"])
    found_count = int(summary["found_count"])
    if total_survivors > 0:
        detection_rate = found_count / total_survivors
        all_survivors_found = found_count >= total_survivors
    else:
        detection_rate = 0.0
        all_survivors_found = True

    total_open_cells = int(summary["total_open_cells"])
    covered_open_cells = int(summary["covered_open_cells"])
    coverage = covered_open_cells / total_open_cells if total_open_cells else 0.0

    if all_survivors_found:
        mission_efficiency = 0 if total_survivors == 0 else int(summary["steps"])
    else:
        mission_efficiency = None

    observations = int(summary["open_cell_observations"])
    redundant = 1.0 - covered_open_cells / observations if observations else 0.0

    return EpisodeMetrics(
        survivor_detection_rate=float(detection_rate),
        exploration_coverage=float(coverage),
        mission_efficiency=mission_efficiency,
        redundant_exploration=float(redundant),
        collision_frequency=int(summary["collisions"]),
    )


def summarize_metrics(metrics: Sequence[EpisodeMetrics]) -> MetricsSummary:
    """Summarise per-episode metrics as mean and standard deviation."""

    metric_list = list(metrics)
    if not metric_list:
        raise ValueError("at least one episode is required to summarize metrics")
    mission_values = [
        metric.mission_efficiency
        for metric in metric_list
        if metric.mission_efficiency is not None
    ]
    return MetricsSummary(
        episode_count=len(metric_list),
        excluded_episode_count=len(metric_list) - len(mission_values),
        survivor_detection_rate=_summarize_values(
            [metric.survivor_detection_rate for metric in metric_list]
        ),
        exploration_coverage=_summarize_values(
            [metric.exploration_coverage for metric in metric_list]
        ),
        mission_efficiency=_summarize_values(
            [float(value) for value in mission_values]
        ),
        redundant_exploration=_summarize_values(
            [metric.redundant_exploration for metric in metric_list]
        ),
        collision_frequency=_summarize_values(
            [float(metric.collision_frequency) for metric in metric_list]
        ),
    )


def summarize_episodes(results: Sequence[EpisodeResult]) -> MetricsSummary:
    """Compute and summarise metrics for a sequence of recorded episodes."""

    return summarize_metrics(
        [compute_episode_metrics(result) for result in results]
    )


def format_metrics(metrics: EpisodeMetrics) -> str:
    """Render the five per-episode metrics as the demo/playback text lines.

    This is the single formatter shared by ``scripts/run_demo.py`` and
    ``scripts/run_learned_playback.py`` so their printed output stays
    identical.
    """

    if metrics.mission_efficiency is None:
        efficiency = "not completed (all survivors not found)"
    else:
        unit = "step" if metrics.mission_efficiency == 1 else "steps"
        efficiency = f"{metrics.mission_efficiency} {unit}"
    return "\n".join(
        [
            f"Survivor detection rate: {metrics.survivor_detection_rate:.3f}",
            f"Exploration coverage: {metrics.exploration_coverage:.3f}",
            f"Mission efficiency: {efficiency}",
            f"Redundant exploration: {metrics.redundant_exploration:.3f}",
            f"Collision frequency: {float(metrics.collision_frequency):.3f}",
        ]
    )
