"""Baseline-versus-learned evaluation harness built on Part 1 seams.

Evaluation drives policies through the unchanged Part 1 environment, runner,
and metrics. Every method is evaluated on the exact same split-validated
scenario seeds; learned checkpoints are loaded with compatibility checks and
run greedily through the runner-compatible learned policy callable.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from aeromarl.baseline import BaselineExplorer
from aeromarl.checkpoint import (
    CheckpointInput,
    CheckpointMetadata,
    resolve_checkpoint,
    validate_policy_config,
)
from aeromarl.config import Config, config_to_dict
from aeromarl.env import AeroMARLEnv
from aeromarl.metrics import (
    METRIC_NAMES,
    EpisodeMetrics,
    MetricsSummary,
    MetricSummary,
    compute_episode_metrics,
    summarize_metrics,
)
from aeromarl.policy import resolve_device
from aeromarl.presets import (
    preset_config,
    seeds_for_split,
    validate_scenario_seeds,
)
from aeromarl.runner import Policy, run_episode
from aeromarl.serialization import (
    csv_float,
    metadata_payload,
    metric_summary_csv_fields,
    metric_summary_csv_values,
    metric_summary_payload,
)

EVALUATION_FORMAT = "aeromarl-evaluation"
EVALUATION_FORMAT_VERSION = 1
DEFAULT_EVALUATION_RESULTS_DIR = Path("results")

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
    *METRIC_NAMES,
)
_SUMMARY_CSV_FIELDS = (
    "method",
    "role",
    "preset",
    "split",
    "episode_count",
    "excluded_episode_count",
    *metric_summary_csv_fields(),
)


_UNSET = object()


@dataclass(frozen=True, init=False)
class EpisodeEvaluation:
    """One evaluated scenario episode retaining its Part 1 metrics object.

    The five measures live on :attr:`metrics` (an
    :class:`~aeromarl.metrics.EpisodeMetrics`) and are flattened only for
    serialization (``to_dict`` / CSV rows). The flattened attribute names
    remain as read-only properties, and the legacy flattened constructor
    keywords are still accepted, so existing callers
    (``episode.survivor_detection_rate``, ``EpisodeEvaluation(...,
    survivor_detection_rate=..., ...)``) keep working.
    """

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
    metrics: EpisodeMetrics

    def __init__(
        self,
        method: str,
        role: str,
        preset: str,
        split: str,
        seed: int,
        steps: int,
        done: bool,
        found_count: int,
        total_survivors: int,
        total_reward: float,
        metrics: EpisodeMetrics | None = None,
        *,
        survivor_detection_rate: Any = _UNSET,
        exploration_coverage: Any = _UNSET,
        mission_efficiency: Any = _UNSET,
        redundant_exploration: Any = _UNSET,
        collision_frequency: Any = _UNSET,
    ) -> None:
        flattened = {
            "survivor_detection_rate": survivor_detection_rate,
            "exploration_coverage": exploration_coverage,
            "mission_efficiency": mission_efficiency,
            "redundant_exploration": redundant_exploration,
            "collision_frequency": collision_frequency,
        }
        provided = {
            name: value
            for name, value in flattened.items()
            if value is not _UNSET
        }
        if metrics is not None:
            if not isinstance(metrics, EpisodeMetrics):
                raise TypeError(
                    "metrics must be an EpisodeMetrics instance"
                )
            if provided:
                # ``replace(episode, survivor_detection_rate=...)`` passes
                # the current metrics plus the override; merge them.
                values = {
                    name: getattr(metrics, name) for name in METRIC_NAMES
                }
                values.update(provided)
                metrics = EpisodeMetrics(**values)
        else:
            missing = [name for name in METRIC_NAMES if name not in provided]
            if missing:
                raise TypeError(
                    "EpisodeEvaluation requires metrics=... or the five "
                    f"flattened metric fields; missing: {', '.join(missing)}"
                )
            metrics = EpisodeMetrics(
                **{name: provided[name] for name in METRIC_NAMES}
            )
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "preset", preset)
        object.__setattr__(self, "split", split)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "done", done)
        object.__setattr__(self, "found_count", found_count)
        object.__setattr__(self, "total_survivors", total_survivors)
        object.__setattr__(self, "total_reward", total_reward)
        object.__setattr__(self, "metrics", metrics)

    @property
    def survivor_detection_rate(self) -> float:
        return self.metrics.survivor_detection_rate

    @property
    def exploration_coverage(self) -> float:
        return self.metrics.exploration_coverage

    @property
    def mission_efficiency(self) -> int | None:
        return self.metrics.mission_efficiency

    @property
    def redundant_exploration(self) -> float:
        return self.metrics.redundant_exploration

    @property
    def collision_frequency(self) -> int:
        return self.metrics.collision_frequency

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
                name: getattr(self.metrics, name) for name in METRIC_NAMES
            },
        }


@dataclass(frozen=True)
class EvaluationSummary:
    """Method/role labels plus the shared metric summary object.

    Compatibility view retained for existing callers that read
    ``summary.episode_count`` / ``summary.survivor_detection_rate`` etc.
    New code should use :attr:`MethodEvaluation.metrics_summary` (the
    :class:`~aeromarl.metrics.MetricsSummary` directly) instead of
    reaching these forwarding properties.
    """

    method: str
    role: str
    metrics: MetricsSummary

    @property
    def episode_count(self) -> int:
        return self.metrics.episode_count

    @property
    def excluded_episode_count(self) -> int:
        return self.metrics.excluded_episode_count

    @property
    def survivor_detection_rate(self) -> MetricSummary:
        return self.metrics.survivor_detection_rate

    @property
    def exploration_coverage(self) -> MetricSummary:
        return self.metrics.exploration_coverage

    @property
    def mission_efficiency(self) -> MetricSummary:
        return self.metrics.mission_efficiency

    @property
    def redundant_exploration(self) -> MetricSummary:
        return self.metrics.redundant_exploration

    @property
    def collision_frequency(self) -> MetricSummary:
        return self.metrics.collision_frequency


def _as_metrics_summary(
    value: MetricsSummary | EvaluationSummary,
) -> MetricsSummary:
    if isinstance(value, MetricsSummary):
        return value
    if isinstance(value, EvaluationSummary):
        return value.metrics
    raise TypeError(
        "expected a MetricsSummary (or legacy EvaluationSummary)"
    )


@dataclass(frozen=True, init=False)
class MethodEvaluation:
    """Per-episode metrics and summary for one method on one scenario split.

    The aggregate lives directly on :attr:`metrics_summary` (a
    :class:`~aeromarl.metrics.MetricsSummary`). :attr:`summary` is retained
    as a compatibility view returning an :class:`EvaluationSummary`
    because existing callers in ``final_evaluation``/``training`` read
    ``method.summary.episode_count``, ``method.summary.metrics`` and the
    metric forwarding properties; removing it outright would break them.
    The legacy ``summary=EvaluationSummary(...)`` constructor keyword is
    still accepted and unwraps to ``metrics_summary``.
    """

    method: str
    role: str
    preset: str
    split: str
    seeds: tuple[int, ...]
    episodes: tuple[EpisodeEvaluation, ...]
    metrics_summary: MetricsSummary
    metadata: CheckpointMetadata | Mapping[str, Any] | None = None

    def __init__(
        self,
        method: str,
        role: str,
        preset: str,
        split: str,
        seeds: tuple[int, ...],
        episodes: tuple[EpisodeEvaluation, ...],
        metrics_summary: MetricsSummary | EvaluationSummary | None = None,
        metadata: CheckpointMetadata | Mapping[str, Any] | None = None,
        *,
        summary: MetricsSummary | EvaluationSummary | None = None,
        metrics: MetricsSummary | EvaluationSummary | None = None,
    ) -> None:
        # ``summary=``/``metrics=`` are compatibility aliases; they take
        # precedence so ``replace(method, summary=...)`` works even though
        # replace also passes the current ``metrics_summary`` field.
        if summary is not None:
            resolved = _as_metrics_summary(summary)
        elif metrics is not None:
            resolved = _as_metrics_summary(metrics)
        elif metrics_summary is not None:
            resolved = _as_metrics_summary(metrics_summary)
        else:
            raise TypeError(
                "MethodEvaluation requires metrics_summary=... "
                "(or the legacy summary=...)"
            )
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "preset", preset)
        object.__setattr__(self, "split", split)
        object.__setattr__(self, "seeds", seeds)
        object.__setattr__(self, "episodes", episodes)
        object.__setattr__(self, "metrics_summary", resolved)
        object.__setattr__(self, "metadata", metadata)

    @property
    def summary(self) -> EvaluationSummary:
        """Compatibility view; prefer :attr:`metrics_summary` directly."""

        return EvaluationSummary(
            method=self.method,
            role=self.role,
            metrics=self.metrics_summary,
        )

    @property
    def metrics(self) -> MetricsSummary:
        """Alias for :attr:`metrics_summary` (mirrors EvaluationSummary.metrics)."""

        return self.metrics_summary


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
                metrics=metrics,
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
        metrics_summary=summary,
        metadata=metadata,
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
    expected_legal_move_masking: bool | None = None,
) -> MethodEvaluation:
    """Evaluate one policy on split-validated scenarios for ``preset``.

    ``split`` is required so evaluation always names its scenario split
    explicitly. Passing ``seeds`` validates every seed against the split and
    passing ``count`` selects a deterministic prefix of the split's range.
    ``expected_legal_move_masking``, when given, must match a learned
    policy's masking variant (see
    :func:`aeromarl.checkpoint.validate_policy_config`).
    """

    config = preset_config(preset)
    validate_policy_config(
        policy,
        config,
        preset=preset,
        expected_legal_move_masking=expected_legal_move_masking,
    )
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


def _evaluation_payload(result: ComparisonResult) -> dict[str, Any]:
    methods_payload: list[dict[str, Any]] = []
    for method in result.methods:
        summary = method.metrics_summary
        methods_payload.append(
            {
                "method": method.method,
                "role": method.role,
                "episode_count": summary.episode_count,
                "excluded_episode_count": summary.excluded_episode_count,
                "metrics": {
                    name: metric_summary_payload(
                        getattr(summary, name)
                    )
                    for name in METRIC_NAMES
                },
                "checkpoint_metadata": metadata_payload(method.metadata),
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


def _write_episodes_csv(path: Path, result: ComparisonResult) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=_EPISODE_CSV_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for method in result.methods:
            for episode in method.episodes:
                # Flatten the retained EpisodeMetrics only for this row.
                metrics = episode.metrics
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
                        "total_reward": csv_float(episode.total_reward),
                        "survivor_detection_rate": csv_float(
                            metrics.survivor_detection_rate
                        ),
                        "exploration_coverage": csv_float(
                            metrics.exploration_coverage
                        ),
                        "mission_efficiency": (
                            ""
                            if metrics.mission_efficiency is None
                            else metrics.mission_efficiency
                        ),
                        "redundant_exploration": csv_float(
                            metrics.redundant_exploration
                        ),
                        "collision_frequency": metrics.collision_frequency,
                    }
                )


def _write_summary_csv(path: Path, result: ComparisonResult) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=_SUMMARY_CSV_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for method in result.methods:
            summary = method.metrics_summary
            row: dict[str, Any] = {
                "method": method.method,
                "role": method.role,
                "preset": method.preset,
                "split": method.split,
                "episode_count": summary.episode_count,
                "excluded_episode_count": summary.excluded_episode_count,
            }
            row.update(metric_summary_csv_values(summary))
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
    expected_legal_move_masking: bool | None = None,
) -> ComparisonResult:
    """Compare the baseline explorer with one or more learned checkpoints.

    Baseline and learned methods run on the exact same split-validated
    scenario seeds with the fixed preset configuration. Learned actions use
    the greedy deterministic policy callable. Deterministic JSON/CSV artifacts
    are written under ``results_dir`` unless it is ``None``.
    ``expected_legal_move_masking``, when given, is forwarded to checkpoint
    resolution so mismatched-variant checkpoints (paths or in-memory
    policies) fail instead of being silently evaluated.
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
        policy = resolve_checkpoint(
            checkpoint_input,
            preset=preset,
            config=config,
            device=resolved_device,
            label=name,
            expected_legal_move_masking=expected_legal_move_masking,
        )
        metadata = policy.metadata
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
