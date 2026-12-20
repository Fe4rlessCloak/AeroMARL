"""Baseline-versus-learned evaluation harness built on Part 1 seams.

Evaluation drives policies through the unchanged Part 1 environment, runner,
and metrics. Every method is evaluated on the exact same split-validated
scenario seeds; learned checkpoints are loaded with compatibility checks and
run greedily through the runner-compatible learned policy callable.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from aeromarl.baseline import BaselineExplorer
from aeromarl.checkpoint import CheckpointMetadata, load_checkpoint
from aeromarl.config import Config, config_to_dict
from aeromarl.env import AeroMARLEnv
from aeromarl.metrics import (
    EpisodeMetrics,
    MetricSummary,
    compute_episode_metrics,
    summarize_metrics,
)
from aeromarl.policy import LearnedPolicy, resolve_device
from aeromarl.presets import (
    preset_config,
    seeds_for_split,
    validate_scenario_seeds,
)
from aeromarl.runner import Policy, run_episode

EVALUATION_FORMAT = "aeromarl-evaluation"
EVALUATION_FORMAT_VERSION = 1
DEFAULT_EVALUATION_RESULTS_DIR = Path("results")

_METRIC_NAMES = (
    "survivor_detection_rate",
    "exploration_coverage",
    "mission_efficiency",
    "redundant_exploration",
    "collision_frequency",
)
_EPISODE_CSV_FIELDS = (
    "method",
    "role",
    "preset",
    "split",
    "seed",
    "steps",
    "done",
    "found_count",
    "total_survivors",
    "total_reward",
    "survivor_detection_rate",
    "exploration_coverage",
    "mission_efficiency",
    "redundant_exploration",
    "collision_frequency",
)
_SUMMARY_CSV_FIELDS = (
    "method",
    "role",
    "preset",
    "split",
    "episode_count",
    "excluded_episode_count",
    *(
        f"{name}_{statistic}"
        for name in _METRIC_NAMES
        for statistic in ("mean", "std")
    ),
)


@dataclass(frozen=True)
class EpisodeEvaluation:
    """One evaluated scenario episode with its Part 1 metrics."""

    method: str
    role: str
    preset: str
    split: str
    seed: int
    steps: int
    done: bool
    found_count: int
    total_survivors: int
    total_reward: float
    survivor_detection_rate: float
    exploration_coverage: float
    mission_efficiency: int | None
    redundant_exploration: float
    collision_frequency: int

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly record with per-episode metrics."""

        return {
            "method": self.method,
            "role": self.role,
            "preset": self.preset,
            "split": self.split,
            "seed": self.seed,
            "steps": self.steps,
            "done": self.done,
            "found_count": self.found_count,
            "total_survivors": self.total_survivors,
            "total_reward": self.total_reward,
            "metrics": {
                "survivor_detection_rate": self.survivor_detection_rate,
                "exploration_coverage": self.exploration_coverage,
                "mission_efficiency": self.mission_efficiency,
                "redundant_exploration": self.redundant_exploration,
                "collision_frequency": self.collision_frequency,
            },
        }


@dataclass(frozen=True)
class EvaluationSummary:
    """Mean and population standard deviation of all five metrics."""

    method: str
    role: str
    episode_count: int
    excluded_episode_count: int
    survivor_detection_rate: MetricSummary
    exploration_coverage: MetricSummary
    mission_efficiency: MetricSummary
    redundant_exploration: MetricSummary
    collision_frequency: MetricSummary


@dataclass(frozen=True)
class MethodEvaluation:
    """Per-episode metrics and summary for one method on one scenario split."""

    method: str
    role: str
    preset: str
    split: str
    seeds: tuple[int, ...]
    episodes: tuple[EpisodeEvaluation, ...]
    summary: EvaluationSummary
    metadata: CheckpointMetadata | Mapping[str, Any] | None = None


def _resolve_seeds(
    split: str,
    seeds: Sequence[int] | None,
    count: int | None,
) -> tuple[int, ...]:
    if seeds is not None and count is not None:
        raise ValueError("specify either seeds or count, not both")
    if seeds is None:
        return seeds_for_split(split, count=count)
    return validate_scenario_seeds(split, seeds)


def _evaluate_method(
    policy: Policy,
    config: Config,
    seeds: tuple[int, ...],
    *,
    method: str,
    role: str,
    preset: str,
    split: str,
    metadata: CheckpointMetadata | Mapping[str, Any] | None = None,
) -> MethodEvaluation:
    if not isinstance(method, str) or not method.strip():
        raise ValueError("method name must be a non-empty string")
    if not isinstance(role, str) or not role.strip():
        raise ValueError("method role must be a non-empty string")
    if not seeds:
        raise ValueError("at least one scenario seed is required")

    episodes: list[EpisodeEvaluation] = []
    metrics_list: list[EpisodeMetrics] = []
    for seed in seeds:
        result = run_episode(AeroMARLEnv(config), policy, seed=seed)
        metrics = compute_episode_metrics(result)
        metrics_list.append(metrics)
        episodes.append(
            EpisodeEvaluation(
                method=method,
                role=role,
                preset=preset,
                split=split,
                seed=seed,
                steps=result.steps,
                done=result.done,
                found_count=int(result.summary["found_count"]),
                total_survivors=int(result.summary["total_survivors"]),
                total_reward=float(result.total_rewards[0])
                if result.total_rewards
                else 0.0,
                survivor_detection_rate=metrics.survivor_detection_rate,
                exploration_coverage=metrics.exploration_coverage,
                mission_efficiency=metrics.mission_efficiency,
                redundant_exploration=metrics.redundant_exploration,
                collision_frequency=metrics.collision_frequency,
            )
        )

    summary = summarize_metrics(metrics_list)
    return MethodEvaluation(
        method=method,
        role=role,
        preset=preset,
        split=split,
        seeds=seeds,
        episodes=tuple(episodes),
        summary=EvaluationSummary(
            method=method,
            role=role,
            episode_count=summary.episode_count,
            excluded_episode_count=summary.excluded_episode_count,
            survivor_detection_rate=summary.survivor_detection_rate,
            exploration_coverage=summary.exploration_coverage,
            mission_efficiency=summary.mission_efficiency,
            redundant_exploration=summary.redundant_exploration,
            collision_frequency=summary.collision_frequency,
        ),
        metadata=metadata,
    )


def _validate_policy_config(
    policy: Policy, config: Config, *, preset: str
) -> None:
    if isinstance(policy, LearnedPolicy) and policy.env_config != config:
        raise ValueError(
            f"learned policy environment config does not match preset {preset!r}"
        )


def evaluate_policy(
    policy: Policy,
    *,
    preset: str,
    split: str,
    seeds: Sequence[int] | None = None,
    count: int | None = None,
    method: str = "policy",
    role: str = "learned",
) -> MethodEvaluation:
    """Evaluate one policy on split-validated scenarios for ``preset``.

    ``split`` is required so evaluation always names its scenario split
    explicitly. Passing ``seeds`` validates every seed against the split and
    passing ``count`` selects a deterministic prefix of the split's range.
    """

    config = preset_config(preset)
    _validate_policy_config(policy, config, preset=preset)
    resolved_seeds = _resolve_seeds(split, seeds, count)
    return _evaluate_method(
        policy,
        config,
        resolved_seeds,
        method=method,
        role=role,
        preset=preset,
        split=split,
    )


@dataclass(frozen=True)
class ComparisonResult:
    """Baseline-versus-learned evaluation results and written artifact paths."""

    preset: str
    split: str
    config: Config
    seeds: tuple[int, ...]
    methods: tuple[MethodEvaluation, ...]
    json_path: Path | None = None
    episodes_csv_path: Path | None = None
    summary_csv_path: Path | None = None


CheckpointInput = Path | str | LearnedPolicy


def _metadata_payload(
    metadata: CheckpointMetadata | Mapping[str, Any] | None,
) -> Any:
    if metadata is None:
        return None
    if isinstance(metadata, CheckpointMetadata):
        return metadata.to_dict()
    if isinstance(metadata, Mapping):
        return _jsonable(metadata)
    return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _finite_or_none(value: float) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _metric_summary_payload(summary: MetricSummary) -> dict[str, float | None]:
    return {
        "mean": _finite_or_none(summary.mean),
        "std": _finite_or_none(summary.std),
    }


def _evaluation_payload(result: ComparisonResult) -> dict[str, Any]:
    methods_payload: list[dict[str, Any]] = []
    for method in result.methods:
        summary = method.summary
        methods_payload.append(
            {
                "method": method.method,
                "role": method.role,
                "episode_count": summary.episode_count,
                "excluded_episode_count": summary.excluded_episode_count,
                "metrics": {
                    name: _metric_summary_payload(
                        getattr(summary, name)
                    )
                    for name in _METRIC_NAMES
                },
                "checkpoint_metadata": _metadata_payload(method.metadata),
                "episodes": [
                    episode.to_dict() for episode in method.episodes
                ],
            }
        )
    return {
        "format": EVALUATION_FORMAT,
        "format_version": EVALUATION_FORMAT_VERSION,
        "preset": result.preset,
        "split": result.split,
        "config": config_to_dict(result.config),
        "seeds": list(result.seeds),
        "methods": methods_payload,
    }


def _csv_float(value: Any) -> str:
    if value is None:
        return ""
    number = float(value)
    return repr(number) if math.isfinite(number) else ""


def _write_episodes_csv(path: Path, result: ComparisonResult) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=_EPISODE_CSV_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for method in result.methods:
            for episode in method.episodes:
                writer.writerow(
                    {
                        "method": episode.method,
                        "role": episode.role,
                        "preset": episode.preset,
                        "split": episode.split,
                        "seed": episode.seed,
                        "steps": episode.steps,
                        "done": "true" if episode.done else "false",
                        "found_count": episode.found_count,
                        "total_survivors": episode.total_survivors,
                        "total_reward": repr(float(episode.total_reward)),
                        "survivor_detection_rate": repr(
                            float(episode.survivor_detection_rate)
                        ),
                        "exploration_coverage": repr(
                            float(episode.exploration_coverage)
                        ),
                        "mission_efficiency": (
                            ""
                            if episode.mission_efficiency is None
                            else episode.mission_efficiency
                        ),
                        "redundant_exploration": repr(
                            float(episode.redundant_exploration)
                        ),
                        "collision_frequency": episode.collision_frequency,
                    }
                )


def _write_summary_csv(path: Path, result: ComparisonResult) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=_SUMMARY_CSV_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for method in result.methods:
            summary = method.summary
            row: dict[str, Any] = {
                "method": method.method,
                "role": method.role,
                "preset": method.preset,
                "split": method.split,
                "episode_count": summary.episode_count,
                "excluded_episode_count": summary.excluded_episode_count,
            }
            for name in _METRIC_NAMES:
                metric_summary = getattr(summary, name)
                row[f"{name}_mean"] = _csv_float(metric_summary.mean)
                row[f"{name}_std"] = _csv_float(metric_summary.std)
            writer.writerow(row)


def write_evaluation_artifacts(
    result: ComparisonResult,
    *,
    results_dir: Path | str = DEFAULT_EVALUATION_RESULTS_DIR,
    output_stem: str | None = None,
) -> tuple[Path, Path, Path]:
    """Write deterministic JSON and CSV evaluation artifacts under results.

    Returns ``(json_path, episodes_csv_path, summary_csv_path)``. File
    contents contain no timestamps or absolute paths, so identical inputs
    produce byte-identical artifacts.
    """

    if not isinstance(result, ComparisonResult):
        raise TypeError("result must be a ComparisonResult")
    if output_stem is None:
        stem = f"comparison_{result.preset}_{result.split}"
    elif (
        not isinstance(output_stem, str)
        or not output_stem.strip()
        or Path(output_stem).name != output_stem
    ):
        raise ValueError("output_stem must be a non-empty file-name stem")
    else:
        stem = output_stem.strip()
    directory = Path(results_dir)
    directory.mkdir(parents=True, exist_ok=True)
    json_path = directory / f"{stem}.json"
    episodes_csv_path = directory / f"{stem}_episodes.csv"
    summary_csv_path = directory / f"{stem}_summary.csv"

    payload = _evaluation_payload(result)
    json_path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    _write_episodes_csv(episodes_csv_path, result)
    _write_summary_csv(summary_csv_path, result)
    return json_path, episodes_csv_path, summary_csv_path


def evaluate_comparison(
    checkpoints: Mapping[str, CheckpointInput],
    *,
    preset: str,
    split: str,
    seeds: Sequence[int] | None = None,
    count: int | None = None,
    device: str | torch.device = "cpu",
    results_dir: Path | str | None = DEFAULT_EVALUATION_RESULTS_DIR,
    output_stem: str | None = None,
) -> ComparisonResult:
    """Compare the baseline explorer with one or more learned checkpoints.

    Baseline and learned methods run on the exact same split-validated
    scenario seeds with the fixed preset configuration. Learned actions use
    the greedy deterministic policy callable. Deterministic JSON/CSV artifacts
    are written under ``results_dir`` unless it is ``None``.
    """

    if not isinstance(checkpoints, Mapping):
        raise ValueError(
            "checkpoints must be a mapping of method name to checkpoint path "
            "or LearnedPolicy"
        )
    if not checkpoints:
        raise ValueError(
            "at least one learned-policy checkpoint is required"
        )
    method_names: list[str] = []
    for name in checkpoints:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("checkpoint method names must be non-empty strings")
        if name == "baseline":
            raise ValueError(
                "method name 'baseline' is reserved for the baseline explorer"
            )
        method_names.append(name)
    sorted_names = sorted(method_names)

    config = preset_config(preset)
    resolved_seeds = _resolve_seeds(split, seeds, count)
    resolved_device = resolve_device(device)

    baseline_evaluation = _evaluate_method(
        BaselineExplorer(),
        config,
        resolved_seeds,
        method="baseline",
        role="baseline",
        preset=preset,
        split=split,
    )

    learned_evaluations: list[MethodEvaluation] = []
    for name in sorted_names:
        checkpoint_input = checkpoints[name]
        if isinstance(checkpoint_input, (str, Path)):
            policy: Policy = load_checkpoint(
                checkpoint_input,
                device=resolved_device,
                expected_preset=preset,
                expected_config=config,
            )
            metadata = policy.metadata
        elif isinstance(checkpoint_input, LearnedPolicy):
            _validate_policy_config(checkpoint_input, config, preset=preset)
            policy = checkpoint_input
            metadata = policy.metadata
        else:
            raise TypeError(
                f"checkpoint {name!r} must be a path or LearnedPolicy"
            )
        learned_evaluations.append(
            _evaluate_method(
                policy,
                config,
                resolved_seeds,
                method=name,
                role="learned",
                preset=preset,
                split=split,
                metadata=metadata,
            )
        )

    result = ComparisonResult(
        preset=preset,
        split=split,
        config=config,
        seeds=resolved_seeds,
        methods=(baseline_evaluation, *learned_evaluations),
    )
    if results_dir is not None:
        json_path, episodes_csv_path, summary_csv_path = (
            write_evaluation_artifacts(
                result,
                results_dir=results_dir,
                output_stem=output_stem,
            )
        )
        result = replace(
            result,
            json_path=json_path,
            episodes_csv_path=episodes_csv_path,
            summary_csv_path=summary_csv_path,
        )
    return result
