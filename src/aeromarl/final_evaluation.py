"""Final held-out test evaluation, comparison tables, and plots for Part 2.

This module evaluates the Part 1 baseline explorer and every selected learned
checkpoint (one per preset and training seed) on the untouched test scenario
split, reusing :func:`aeromarl.evaluation.evaluate_comparison` so all methods
run greedy deterministic learned actions through the unchanged Part 1
environment, runner, and metric formulas. It writes per-preset JSON/CSV
artifacts plus aggregate report tables and plots under the git-ignored results
area.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from aeromarl.checkpoint import CheckpointMetadata
from aeromarl.config import Config, config_to_dict
from aeromarl.evaluation import (
    ComparisonResult,
    EpisodeEvaluation,
    MethodEvaluation,
    evaluate_comparison,
)
from aeromarl.metrics import (
    METRIC_NAMES,
    EpisodeMetrics,
    MetricsSummary,
    summarize_metrics,
)
from aeromarl.presets import PRESET_NAMES, preset_config, seeds_for_split
from aeromarl.serialization import (
    csv_float,
    finite_or_none,
    metadata_payload,
    metric_summary_csv_fields,
    metric_summary_payload,
    metrics_payload,
)
from aeromarl.validation import validate_positive_int

FINAL_EVALUATION_FORMAT = "aeromarl-final-evaluation"
FINAL_EVALUATION_FORMAT_VERSION = 1
DEFAULT_TEST_SCENARIO_COUNT = 100
DEFAULT_FINAL_EVALUATION_TRAINING_SEEDS: tuple[int, ...] = (0, 1, 2)

_METRIC_LABELS = {
    "survivor_detection_rate": "Survivor detection rate",
    "exploration_coverage": "Exploration coverage",
    "mission_efficiency": "Mission efficiency (steps)",
    "redundant_exploration": "Redundant exploration",
    "collision_frequency": "Collision frequency",
}
_METRIC_SPECS = (
    ("survivor_detection_rate", "Survivor detection rate", ".3f"),
    ("exploration_coverage", "Exploration coverage", ".3f"),
    ("mission_efficiency", "Mission efficiency (steps)", ".2f"),
    ("redundant_exploration", "Redundant exploration", ".3f"),
    ("collision_frequency", "Collision frequency", ".2f"),
)

_BASELINE_COLOR = "#4c78a8"
_SEED_COLORS = (
    "#72b7b2",
    "#54a24b",
    "#e45756",
    "#b279a2",
    "#ff9da6",
    "#9d755d",
)
_AGGREGATE_COLOR = "#f58518"

_COMPARISON_CSV_FIELDS = (
    "preset",
    "comparison",
    "role",
    "training_seed",
    "training_seed_count",
    "episode_count",
    "excluded_episode_count",
    "std_basis",
    *metric_summary_csv_fields(),
)
_PER_SEED_CSV_FIELDS = (
    "preset",
    "method",
    "role",
    "training_seed",
    "training_seed_count",
    "episode_count",
    "excluded_episode_count",
    "std_basis",
    *metric_summary_csv_fields(),
)


@dataclass(frozen=True)
class FinalEvaluationResult:
    """Paths and aggregate payload produced by :func:`run_final_evaluation`."""

    split: str
    seeds: tuple[int, ...]
    presets: tuple[str, ...]
    training_seeds: tuple[int, ...]
    comparisons: Mapping[str, ComparisonResult]
    summary_payload: Mapping[str, Any]
    summary_json_path: Path
    comparison_csv_path: Path
    comparison_markdown_path: Path
    per_training_seed_csv_path: Path
    seed_variability_csv_path: Path
    plot_paths: Mapping[str, Path]


def final_evaluation_checkpoint_path(
    results_dir: Path | str,
    preset: str,
    training_seed: int,
) -> Path:
    """Return the conventional selected checkpoint path for a training run."""

    return (
        Path(results_dir)
        / f"train_{preset}_seed_{training_seed}"
        / "checkpoint.pt"
    )


def _normalize_presets(presets: Sequence[str]) -> tuple[str, ...]:
    if isinstance(presets, (str, bytes)):
        raise ValueError("presets must be a sequence of preset names")
    normalized: list[str] = []
    for preset in presets:
        if not isinstance(preset, str) or preset not in PRESET_NAMES:
            raise ValueError(
                f"unknown evaluation preset {preset!r}; expected one of "
                + ", ".join(PRESET_NAMES)
            )
        if preset in normalized:
            raise ValueError(f"duplicate evaluation preset {preset!r}")
        normalized.append(preset)
    if not normalized:
        raise ValueError("at least one evaluation preset is required")
    return tuple(normalized)


def _normalize_training_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    if isinstance(seeds, (str, bytes)):
        raise ValueError("training_seeds must be a sequence of integers")
    normalized: list[int] = []
    for seed in seeds:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError(
                "training seeds must be non-negative integers"
            )
        if seed in normalized:
            raise ValueError(f"duplicate training seed {seed}")
        normalized.append(int(seed))
    if not normalized:
        raise ValueError("at least one training seed is required")
    return tuple(sorted(normalized))


def _episode_metrics(episode: EpisodeEvaluation) -> EpisodeMetrics:
    return EpisodeMetrics(
        survivor_detection_rate=episode.survivor_detection_rate,
        exploration_coverage=episode.exploration_coverage,
        mission_efficiency=episode.mission_efficiency,
        redundant_exploration=episode.redundant_exploration,
        collision_frequency=episode.collision_frequency,
    )


def _method_record(method: MethodEvaluation) -> dict[str, Any]:
    return {
        "method": method.method,
        "role": method.role,
        "episode_count": method.summary.episode_count,
        "excluded_episode_count": method.summary.excluded_episode_count,
        "metrics": metrics_payload(method.summary.metrics),
    }


def _seed_variability_record(
    methods_by_seed: Mapping[int, MethodEvaluation],
    training_seeds: tuple[int, ...],
) -> dict[str, Any]:
    per_metric: dict[str, Any] = {}
    for name in METRIC_NAMES:
        per_seed_means: dict[str, float | None] = {}
        finite_means: list[float] = []
        for seed in training_seeds:
            mean = getattr(methods_by_seed[seed].summary, name).mean
            per_seed_means[str(seed)] = finite_or_none(mean)
            if math.isfinite(mean):
                finite_means.append(float(mean))
        if finite_means:
            aggregate_mean = sum(finite_means) / len(finite_means)
            variance = (
                sum(
                    (value - aggregate_mean) ** 2
                    for value in finite_means
                )
                / len(finite_means)
            )
            aggregate_std: float | None = float(math.sqrt(variance))
            aggregate_min: float | None = float(min(finite_means))
            aggregate_max: float | None = float(max(finite_means))
        else:
            aggregate_mean = None
            aggregate_std = None
            aggregate_min = None
            aggregate_max = None
        per_metric[name] = {
            "count": len(finite_means),
            "mean": finite_or_none(aggregate_mean)
            if aggregate_mean is not None
            else None,
            "std": aggregate_std,
            "min": aggregate_min,
            "max": aggregate_max,
            "per_training_seed_mean": per_seed_means,
        }
    excluded_by_seed = {
        str(seed): methods_by_seed[seed].summary.excluded_episode_count
        for seed in training_seeds
    }
    total_episodes = sum(
        methods_by_seed[seed].summary.episode_count
        for seed in training_seeds
    )
    total_excluded = sum(excluded_by_seed.values())
    return {
        "role": "learned",
        "training_seed_count": len(training_seeds),
        "episode_count": total_episodes,
        "excluded_episode_count": total_excluded,
        "excluded_episode_count_by_training_seed": excluded_by_seed,
        "per_metric": per_metric,
    }


def _preset_result_payload(
    comparison: ComparisonResult,
    training_seeds: tuple[int, ...],
) -> dict[str, Any]:
    baseline = comparison.methods[0]
    if baseline.method != "baseline":
        raise RuntimeError(
            "evaluation comparison must start with the baseline explorer"
        )
    methods_by_seed: dict[int, MethodEvaluation] = {}
    for seed in training_seeds:
        method_name = f"learned_seed_{seed}"
        matches = [
            method
            for method in comparison.methods
            if method.method == method_name
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"missing learned evaluation for training seed {seed}"
            )
        method = matches[0]
        metadata = method.metadata
        if isinstance(metadata, CheckpointMetadata) and (
            metadata.training_seed != seed
        ):
            raise ValueError(
                f"checkpoint metadata training_seed={metadata.training_seed} "
                f"does not match expected seed {seed} for method {method_name!r}"
            )
        methods_by_seed[seed] = method

    episodes = [
        episode
        for seed in training_seeds
        for episode in sorted(
            methods_by_seed[seed].episodes, key=lambda item: item.seed
        )
    ]
    pooled_summary: MetricsSummary = summarize_metrics(
        [_episode_metrics(episode) for episode in episodes]
    )
    pooled_record = {
        "method": "learned_pooled",
        "role": "learned",
        "episode_count": pooled_summary.episode_count,
        "excluded_episode_count": pooled_summary.excluded_episode_count,
        "metrics": metrics_payload(pooled_summary),
    }
    per_training_seed = {}
    for seed in training_seeds:
        method = methods_by_seed[seed]
        record = _method_record(method)
        record["training_seed"] = seed
        record["checkpoint_metadata"] = metadata_payload(method.metadata)
        per_training_seed[str(seed)] = record

    baseline_record = _method_record(baseline)
    baseline_record["training_seed"] = None
    return {
        "config": config_to_dict(comparison.config),
        "seeds": list(comparison.seeds),
        "baseline": baseline_record,
        "per_training_seed": per_training_seed,
        "learned_pooled": pooled_record,
        "learned_seed_aggregate": _seed_variability_record(
            methods_by_seed, training_seeds
        ),
    }


def _final_payload(
    comparisons: Mapping[str, ComparisonResult],
    *,
    presets: tuple[str, ...],
    training_seeds: tuple[int, ...],
    split: str,
    seeds: tuple[int, ...],
) -> dict[str, Any]:
    preset_results = {
        preset: _preset_result_payload(
            comparisons[preset], training_seeds
        )
        for preset in presets
    }
    return {
        "format": FINAL_EVALUATION_FORMAT,
        "format_version": FINAL_EVALUATION_FORMAT_VERSION,
        "presets": list(presets),
        "training_seeds": list(training_seeds),
        "split": split,
        "scenario_count": len(seeds),
        "seeds": list(seeds),
        "std_conventions": {
            "episode_metrics": (
                "Population standard deviation across evaluated episodes for "
                "baseline, each per-training-seed learned policy, and the "
                "pooled learned policy."
            ),
            "training_seed_variability": (
                "Mean and population standard deviation across the per-"
                "training-seed episode means, computed only over seeds with a "
                "finite metric mean; mission efficiency can be non-finite for "
                "a seed when no test episode found all survivors."
            ),
        },
        "preset_results": preset_results,
    }


def _write_csv(
    path: Path,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fieldnames, lineterminator="\n"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _metric_csv_values(metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    values: dict[str, str] = {}
    for name in METRIC_NAMES:
        values[f"{name}_mean"] = csv_float(metrics[name]["mean"])
        values[f"{name}_std"] = csv_float(metrics[name]["std"])
    return values


def _comparison_csv_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    training_seeds = payload["training_seeds"]
    for preset in payload["presets"]:
        entry = payload["preset_results"][preset]
        baseline = entry["baseline"]
        row: dict[str, Any] = {
            "preset": preset,
            "comparison": "baseline",
            "role": baseline["role"],
            "training_seed": "",
            "training_seed_count": "1",
            "episode_count": baseline["episode_count"],
            "excluded_episode_count": baseline["excluded_episode_count"],
            "std_basis": "episodes",
        }
        row.update(_metric_csv_values(baseline["metrics"]))
        rows.append(row)

        for seed in training_seeds:
            record = entry["per_training_seed"][str(seed)]
            row = {
                "preset": preset,
                "comparison": record["method"],
                "role": record["role"],
                "training_seed": seed,
                "training_seed_count": "1",
                "episode_count": record["episode_count"],
                "excluded_episode_count": record["excluded_episode_count"],
                "std_basis": "episodes",
            }
            row.update(_metric_csv_values(record["metrics"]))
            rows.append(row)

        pooled = entry["learned_pooled"]
        row = {
            "preset": preset,
            "comparison": pooled["method"],
            "role": pooled["role"],
            "training_seed": "",
            "training_seed_count": len(training_seeds),
            "episode_count": pooled["episode_count"],
            "excluded_episode_count": pooled["excluded_episode_count"],
            "std_basis": "episodes",
        }
        row.update(_metric_csv_values(pooled["metrics"]))
        rows.append(row)

        aggregate = entry["learned_seed_aggregate"]
        row = {
            "preset": preset,
            "comparison": "learned_seed_aggregate",
            "role": aggregate["role"],
            "training_seed": "",
            "training_seed_count": aggregate["training_seed_count"],
            "episode_count": aggregate["episode_count"],
            "excluded_episode_count": aggregate["excluded_episode_count"],
            "std_basis": "training_seeds",
        }
        for name in METRIC_NAMES:
            metric = aggregate["per_metric"][name]
            row[f"{name}_mean"] = csv_float(metric["mean"])
            row[f"{name}_std"] = csv_float(metric["std"])
        rows.append(row)
    return rows


def _per_seed_csv_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    training_seeds = payload["training_seeds"]
    for preset in payload["presets"]:
        entry = payload["preset_results"][preset]
        baseline = entry["baseline"]
        row: dict[str, Any] = {
            "preset": preset,
            "method": baseline["method"],
            "role": baseline["role"],
            "training_seed": "",
            "training_seed_count": "1",
            "episode_count": baseline["episode_count"],
            "excluded_episode_count": baseline["excluded_episode_count"],
            "std_basis": "episodes",
        }
        row.update(_metric_csv_values(baseline["metrics"]))
        rows.append(row)
        for seed in training_seeds:
            record = entry["per_training_seed"][str(seed)]
            row = {
                "preset": preset,
                "method": record["method"],
                "role": record["role"],
                "training_seed": seed,
                "training_seed_count": "1",
                "episode_count": record["episode_count"],
                "excluded_episode_count": record["excluded_episode_count"],
                "std_basis": "episodes",
            }
            row.update(_metric_csv_values(record["metrics"]))
            rows.append(row)
    return rows


def _seed_variability_csv(
    path: Path, payload: Mapping[str, Any]
) -> None:
    training_seeds = payload["training_seeds"]
    fieldnames = [
        "preset",
        "metric",
        "training_seed_count",
        "finite_training_seed_count",
        "baseline_mean_across_episodes",
        "aggregate_mean_across_seeds",
        "aggregate_std_across_seeds",
        "aggregate_min_across_seeds",
        "aggregate_max_across_seeds",
    ]
    for seed in training_seeds:
        fieldnames.extend(
            [
                f"seed_{seed}_mean",
                f"seed_{seed}_excluded_episode_count",
            ]
        )
    rows: list[dict[str, Any]] = []
    for preset in payload["presets"]:
        entry = payload["preset_results"][preset]
        aggregate = entry["learned_seed_aggregate"]
        for name in METRIC_NAMES:
            metric = aggregate["per_metric"][name]
            row: dict[str, Any] = {
                "preset": preset,
                "metric": name,
                "training_seed_count": aggregate["training_seed_count"],
                "finite_training_seed_count": metric["count"],
                "baseline_mean_across_episodes": csv_float(
                    entry["baseline"]["metrics"][name]["mean"]
                ),
                "aggregate_mean_across_seeds": csv_float(metric["mean"]),
                "aggregate_std_across_seeds": csv_float(metric["std"]),
                "aggregate_min_across_seeds": csv_float(metric["min"]),
                "aggregate_max_across_seeds": csv_float(metric["max"]),
            }
            for seed in training_seeds:
                row[f"seed_{seed}_mean"] = csv_float(
                    metric["per_training_seed_mean"][str(seed)]
                )
                row[f"seed_{seed}_excluded_episode_count"] = (
                    aggregate["excluded_episode_count_by_training_seed"][
                        str(seed)
                    ]
                )
            rows.append(row)
    _write_csv(path, fieldnames, rows)


def _format_mean_std(mean: float | None, std: float | None, precision: str) -> str:
    if mean is None:
        return "n/a"
    if std is None:
        return format(mean, precision)
    return f"{format(mean, precision)} ± {format(std, precision)}"


def _config_description(config: Mapping[str, Any]) -> str:
    return (
        f"{config['size']}×{config['size']}, wall density "
        f"{config['wall_density']:g}, {config['drones']} drones, "
        f"{config['survivors']} survivors, sensor radius "
        f"{config['sensor_radius']}, step limit {config['step_limit']}"
    )


def _write_markdown_table(path: Path, payload: Mapping[str, Any]) -> None:
    training_seeds = payload["training_seeds"]
    seed_start = payload["seeds"][0]
    seed_end = payload["seeds"][-1]
    lines = [
        "# Final held-out test evaluation",
        "",
        (
            f"Test scenarios: seeds {seed_start}–{seed_end} "
            f"({payload['scenario_count']} scenarios per preset per method). "
            "Baseline and learned methods use the exact same test seeds, and "
            "learned actions are greedy deterministic argmax actions."
        ),
        "",
        (
            "Baseline and per-training-seed rows report mean ± population "
            "standard deviation across that method's test episodes. The "
            "seed-aggregate row reports the mean ± population standard "
            "deviation across the per-training-seed means (training-seed "
            "variability); non-finite per-seed means are omitted from that "
            "aggregate (see seed_variability.csv for finite seed counts). "
            "Mission efficiency is averaged only over episodes that found all "
            "survivors; the excluded column counts episodes omitted from that "
            "metric. For the seed-aggregate row the excluded count is the "
            "total over all training-seed episodes. The pooled learned "
            "comparison over all training-seed episodes is included in the "
            "CSV/JSON artifacts."
        ),
        "",
    ]
    for preset in payload["presets"]:
        entry = payload["preset_results"][preset]
        lines.append(f"## Preset `{preset}`")
        lines.append("")
        lines.append(f"Settings: {_config_description(entry['config'])}.")
        lines.append("")
        header = [
            "Method",
            "Episodes",
            "Excluded (mission efficiency)",
            *[label for _, label, _ in _METRIC_SPECS],
        ]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")

        def add_row(
            label: str,
            episode_count: int,
            excluded_count: int,
            metrics: Mapping[str, Mapping[str, Any]],
        ) -> None:
            cells = [
                label,
                str(episode_count),
                f"{excluded_count}/{episode_count}",
            ]
            for name, _display, precision in _METRIC_SPECS:
                cells.append(
                    _format_mean_std(
                        metrics[name]["mean"],
                        metrics[name]["std"],
                        precision,
                    )
                )
            lines.append("| " + " | ".join(cells) + " |")

        baseline = entry["baseline"]
        add_row(
            "Baseline explorer",
            baseline["episode_count"],
            baseline["excluded_episode_count"],
            baseline["metrics"],
        )
        for seed in training_seeds:
            record = entry["per_training_seed"][str(seed)]
            add_row(
                f"Learned seed {seed}",
                record["episode_count"],
                record["excluded_episode_count"],
                record["metrics"],
            )
        aggregate = entry["learned_seed_aggregate"]
        aggregate_metrics = {
            name: aggregate["per_metric"][name]
            for name in METRIC_NAMES
        }
        add_row(
            "Learned (mean ± std across training seeds)",
            aggregate["episode_count"],
            aggregate["excluded_episode_count"],
            aggregate_metrics,
        )
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def _seed_color(index: int) -> str:
    return _SEED_COLORS[index % len(_SEED_COLORS)]


def _save_figure(figure: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png", metadata={"Software": None})
    figure.clear()


def _annotate_missing(axis: Any, positions: Sequence[int]) -> None:
    if not positions:
        return
    low, high = axis.get_ylim()
    if not math.isfinite(high) or high <= 0.0:
        low, high = 0.0, 1.0
        axis.set_ylim(low, high)
    else:
        axis.set_ylim(low, high * 1.15)
        high = high * 1.15
    for position in positions:
        axis.text(
            position,
            high * 0.94,
            "n/a",
            ha="center",
            va="top",
            fontsize=8,
        )


def _exclusion_counts(
    entry: Mapping[str, Any], training_seeds: tuple[int, ...]
) -> list[tuple[int, int]]:
    baseline = entry["baseline"]
    counts = [(baseline["excluded_episode_count"], baseline["episode_count"])]
    for seed in training_seeds:
        record = entry["per_training_seed"][str(seed)]
        counts.append(
            (record["excluded_episode_count"], record["episode_count"])
        )
    aggregate = entry["learned_seed_aggregate"]
    counts.append(
        (aggregate["excluded_episode_count"], aggregate["episode_count"])
    )
    return counts


def _write_preset_comparison_plot(
    path: Path,
    preset: str,
    entry: Mapping[str, Any],
    training_seeds: tuple[int, ...],
    scenario_count: int,
) -> None:
    figure = Figure(figsize=(15, 8.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = list(figure.subplots(2, 3).flat)
    labels = ["Baseline", *[f"Seed {seed}" for seed in training_seeds], "Seed mean"]
    colors = [
        _BASELINE_COLOR,
        *[_seed_color(index) for index in range(len(training_seeds))],
        _AGGREGATE_COLOR,
    ]
    hatches = ["", *[""] * len(training_seeds), "//"]
    positions = list(range(len(labels)))

    baseline = entry["baseline"]
    aggregate = entry["learned_seed_aggregate"]
    for axis, (name, display, _precision) in zip(
        axes[: len(METRIC_NAMES)], _METRIC_SPECS
    ):
        means = [baseline["metrics"][name]["mean"]]
        stds = [baseline["metrics"][name]["std"]]
        for seed in training_seeds:
            record = entry["per_training_seed"][str(seed)]
            means.append(record["metrics"][name]["mean"])
            stds.append(record["metrics"][name]["std"])
        means.append(aggregate["per_metric"][name]["mean"])
        stds.append(aggregate["per_metric"][name]["std"])
        missing_positions = []
        for position, mean, std, color, hatch in zip(
            positions, means, stds, colors, hatches
        ):
            if mean is None:
                missing_positions.append(position)
                continue
            axis.bar(
                position,
                mean,
                width=0.68,
                color=color,
                hatch=hatch,
                edgecolor="black",
                linewidth=0.5,
                yerr=std,
                capsize=4,
                error_kw={"elinewidth": 1.0, "capthick": 1.0},
            )
        axis.set_xticks(positions, labels, fontsize=8, rotation=15, ha="right")
        axis.set_title(display, fontsize=10)
        axis.grid(axis="y", alpha=0.3)
        _annotate_missing(axis, missing_positions)

    exclusion_axis = axes[len(METRIC_NAMES)]
    counts = _exclusion_counts(entry, training_seeds)
    fractions = [
        100.0 * excluded / episode_count if episode_count else 0.0
        for excluded, episode_count in counts
    ]
    for position, fraction, (excluded, episode_count), color, hatch in zip(
        positions, fractions, counts, colors, hatches
    ):
        exclusion_axis.bar(
            position,
            fraction,
            width=0.68,
            color=color,
            hatch=hatch,
            edgecolor="black",
            linewidth=0.5,
        )
        exclusion_axis.text(
            position,
            fraction,
            f"{excluded}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    exclusion_axis.set_xticks(
        positions, labels, fontsize=8, rotation=15, ha="right"
    )
    exclusion_axis.set_title(
        "Excluded from mission efficiency (% of episodes)", fontsize=10
    )
    exclusion_axis.set_ylabel("% excluded")
    exclusion_axis.grid(axis="y", alpha=0.3)
    if not any(fraction > 0.0 for fraction in fractions):
        exclusion_axis.set_ylim(0.0, 5.0)

    handles = [
        Patch(facecolor=_BASELINE_COLOR, label="Baseline (episode std)"),
        Patch(facecolor=_SEED_COLORS[0], label="Learned per seed (episode std)"),
        Patch(
            facecolor=_AGGREGATE_COLOR,
            hatch="//",
            label="Learned seed mean ± std across seeds",
        ),
    ]
    axes[0].legend(handles=handles, loc="upper right", fontsize=7)
    figure.suptitle(
        f"{preset} held-out test comparison — {scenario_count} scenarios per "
        "method\nError bars: population std across episodes (baseline and each "
        "training seed); seed-mean bar: std across training seeds",
        fontsize=11,
    )
    _save_figure(figure, path)


def _write_preset_seed_variability_plot(
    path: Path,
    preset: str,
    entry: Mapping[str, Any],
    training_seeds: tuple[int, ...],
    scenario_count: int,
) -> None:
    figure = Figure(figsize=(15, 8.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = list(figure.subplots(2, 3).flat)
    x_positions = list(range(len(training_seeds)))
    x_labels = [f"Seed {seed}" for seed in training_seeds]
    baseline = entry["baseline"]
    aggregate = entry["learned_seed_aggregate"]

    for axis, (name, display, _precision) in zip(
        axes[: len(METRIC_NAMES)], _METRIC_SPECS
    ):
        seed_means = [
            entry["per_training_seed"][str(seed)]["metrics"][name]["mean"]
            for seed in training_seeds
        ]
        seed_stds = [
            entry["per_training_seed"][str(seed)]["metrics"][name]["std"]
            for seed in training_seeds
        ]
        for index, (position, mean, std) in enumerate(
            zip(x_positions, seed_means, seed_stds)
        ):
            if mean is None:
                continue
            axis.errorbar(
                position,
                mean,
                yerr=std,
                fmt="o",
                color=_seed_color(index),
                ecolor=_seed_color(index),
                capsize=4,
                label=f"Seed {training_seeds[index]}",
            )
        baseline_mean = baseline["metrics"][name]["mean"]
        if baseline_mean is not None:
            axis.axhline(
                baseline_mean,
                color=_BASELINE_COLOR,
                linestyle="--",
                linewidth=1.4,
                label="Baseline mean",
            )
        metric_aggregate = aggregate["per_metric"][name]
        aggregate_mean = metric_aggregate["mean"]
        aggregate_std = metric_aggregate["std"]
        if aggregate_mean is not None:
            axis.axhline(
                aggregate_mean,
                color=_AGGREGATE_COLOR,
                linestyle=":",
                linewidth=1.6,
            )
            if aggregate_std is not None and aggregate_std > 0.0:
                axis.axhspan(
                    aggregate_mean - aggregate_std,
                    aggregate_mean + aggregate_std,
                    color=_AGGREGATE_COLOR,
                    alpha=0.15,
                )
            axis.set_title(
                f"{display}\nseed mean {aggregate_mean:.3f} ± "
                f"{aggregate_std:.3f} (n={metric_aggregate['count']})"
                if aggregate_std is not None
                else f"{display}\nseed mean {aggregate_mean:.3f}",
                fontsize=9,
            )
        else:
            axis.set_title(f"{display}\nseed mean n/a", fontsize=9)
        finite_values = [
            value
            for value in [baseline_mean, *seed_means, aggregate_mean]
            if value is not None
        ]
        if not finite_values:
            axis.set_ylim(0.0, 1.0)
        axis.set_xticks(x_positions, x_labels, fontsize=8)
        axis.grid(alpha=0.3)
        missing = [
            position
            for position, mean in zip(x_positions, seed_means)
            if mean is None
        ]
        if missing:
            low, high = axis.get_ylim()
            if not math.isfinite(high) or high <= low:
                axis.set_ylim(0.0, 1.0)
                high = 1.0
            for position in missing:
                axis.text(
                    position,
                    high * 0.95,
                    "n/a",
                    ha="center",
                    va="top",
                    fontsize=8,
                )

    exclusion_axis = axes[len(METRIC_NAMES)]
    seed_excluded = [
        entry["per_training_seed"][str(seed)]["excluded_episode_count"]
        for seed in training_seeds
    ]
    for position, excluded, seed in zip(
        x_positions, seed_excluded, training_seeds
    ):
        exclusion_axis.bar(
            position,
            excluded,
            width=0.6,
            color=_seed_color(position),
            edgecolor="black",
            linewidth=0.5,
        )
        exclusion_axis.text(
            position,
            excluded,
            str(excluded),
            ha="center",
            va="bottom",
            fontsize=8,
        )
    exclusion_axis.axhline(
        baseline["excluded_episode_count"],
        color=_BASELINE_COLOR,
        linestyle="--",
        linewidth=1.4,
    )
    exclusion_axis.set_xticks(x_positions, x_labels, fontsize=8)
    exclusion_axis.set_title(
        "Mission-efficiency exclusions per training seed", fontsize=9
    )
    exclusion_axis.set_ylabel("excluded episodes")
    exclusion_axis.grid(axis="y", alpha=0.3)
    if max([baseline["excluded_episode_count"], *seed_excluded]) == 0:
        exclusion_axis.set_ylim(0.0, 5.0)

    axes[0].legend(loc="best", fontsize=7)
    figure.suptitle(
        f"{preset} training-seed variability on held-out test — "
        f"{scenario_count} scenarios per method\nPoints and error bars: per-"
        "seed test means ± std across episodes; dashed line: baseline mean; "
        "dotted line and band: mean ± std across training seeds",
        fontsize=10,
    )
    _save_figure(figure, path)


def _write_overview_plot(
    path: Path, payload: Mapping[str, Any]
) -> None:
    presets = payload["presets"]
    figure = Figure(figsize=(19, 9.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(presets), 6, squeeze=False)
    for row_index, preset in enumerate(presets):
        entry = payload["preset_results"][preset]
        baseline = entry["baseline"]
        aggregate = entry["learned_seed_aggregate"]
        for column_index, (name, display, _precision) in enumerate(
            _METRIC_SPECS
        ):
            axis = axes[row_index, column_index]
            means = [
                baseline["metrics"][name]["mean"],
                aggregate["per_metric"][name]["mean"],
            ]
            stds = [
                baseline["metrics"][name]["std"],
                aggregate["per_metric"][name]["std"],
            ]
            missing = []
            for position, mean, std, color in zip(
                (0, 1), means, stds, (_BASELINE_COLOR, _AGGREGATE_COLOR)
            ):
                if mean is None:
                    missing.append(position)
                    continue
                axis.bar(
                    position,
                    mean,
                    width=0.62,
                    color=color,
                    edgecolor="black",
                    linewidth=0.5,
                    yerr=std,
                    capsize=3,
                    error_kw={"elinewidth": 1.0, "capthick": 1.0},
                )
            axis.set_xticks((0, 1), ("Base", "Learn"), fontsize=8)
            axis.set_title(f"{preset}: {display}", fontsize=8)
            axis.grid(axis="y", alpha=0.3)
            _annotate_missing(axis, missing)
        exclusion_axis = axes[row_index, 5]
        counts = _exclusion_counts(
            entry, tuple(payload["training_seeds"])
        )
        # Compare baseline vs pooled learned exclusion percentages.
        learned_counts = counts[2:]
        learned_excluded = sum(item[0] for item in learned_counts)
        learned_episodes = sum(item[1] for item in learned_counts)
        fractions = [
            100.0 * counts[0][0] / counts[0][1]
            if counts[0][1]
            else 0.0,
            100.0 * learned_excluded / learned_episodes
            if learned_episodes
            else 0.0,
        ]
        for position, fraction, color in zip(
            (0, 1), fractions, (_BASELINE_COLOR, _AGGREGATE_COLOR)
        ):
            exclusion_axis.bar(
                position,
                fraction,
                width=0.62,
                color=color,
                edgecolor="black",
                linewidth=0.5,
            )
        exclusion_axis.set_xticks((0, 1), ("Base", "Learn"), fontsize=8)
        exclusion_axis.set_title(
            f"{preset}: mission-eff. exclusions (%)", fontsize=8
        )
        exclusion_axis.grid(axis="y", alpha=0.3)
        if max(fractions) <= 0.0:
            exclusion_axis.set_ylim(0.0, 5.0)
    figure.suptitle(
        "Final held-out test overview: baseline explorer vs learned seed mean\n"
        "Error bars: baseline std across episodes; learned std across "
        "training-seed means; exclusion bars: baseline vs pooled learned",
        fontsize=12,
    )
    _save_figure(figure, path)


def run_final_evaluation(
    *,
    results_dir: Path | str,
    output_dir: Path | str | None = None,
    presets: Sequence[str] = PRESET_NAMES,
    training_seeds: Sequence[int] = DEFAULT_FINAL_EVALUATION_TRAINING_SEEDS,
    split: str = "test",
    scenario_count: int = DEFAULT_TEST_SCENARIO_COUNT,
    device: str | Any = "cpu",
) -> FinalEvaluationResult:
    """Evaluate baseline and learned checkpoints on the untouched test split.

    ``results_dir`` is the base results directory containing
    ``train_<preset>_seed_<seed>/checkpoint.pt``. Artifacts are written under
    ``output_dir`` (default ``<results_dir>/final_evaluation``) as
    deterministic JSON/CSV/PNG files with no timestamps or absolute paths.
    """

    if split != "test":
        raise ValueError(
            "final evaluation only supports the untouched 'test' scenario "
            f"split, got {split!r}"
        )
    normalized_presets = _normalize_presets(presets)
    normalized_seeds = _normalize_training_seeds(training_seeds)
    resolved_scenario_count = validate_positive_int(
        scenario_count, "scenario_count"
    )
    seeds = seeds_for_split("test", count=resolved_scenario_count)
    base_results_dir = Path(results_dir)
    resolved_output_dir = (
        Path(output_dir)
        if output_dir is not None
        else base_results_dir / "final_evaluation"
    )
    per_preset_dir = resolved_output_dir / "per_preset"
    plots_dir = resolved_output_dir / "plots"

    comparisons: dict[str, ComparisonResult] = {}
    for preset in normalized_presets:
        checkpoints: dict[str, Path] = {}
        for seed in normalized_seeds:
            path = final_evaluation_checkpoint_path(
                base_results_dir, preset, seed
            )
            if not path.is_file():
                raise FileNotFoundError(
                    f"selected checkpoint not found for preset {preset!r} "
                    f"training seed {seed}: {path}"
                )
            checkpoints[f"learned_seed_{seed}"] = path
        comparison = evaluate_comparison(
            checkpoints,
            preset=preset,
            split="test",
            count=resolved_scenario_count,
            device=device,
            results_dir=per_preset_dir,
            output_stem=f"{preset}_test_comparison",
        )
        comparisons[preset] = comparison

    payload = _final_payload(
        comparisons,
        presets=normalized_presets,
        training_seeds=normalized_seeds,
        split=split,
        seeds=seeds,
    )

    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = resolved_output_dir / "final_evaluation_summary.json"
    summary_json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    comparison_csv_path = resolved_output_dir / "comparison_table.csv"
    _write_csv(
        comparison_csv_path,
        _COMPARISON_CSV_FIELDS,
        _comparison_csv_rows(payload),
    )
    comparison_markdown_path = resolved_output_dir / "comparison_table.md"
    _write_markdown_table(comparison_markdown_path, payload)
    per_training_seed_csv_path = (
        resolved_output_dir / "per_training_seed_summary.csv"
    )
    _write_csv(
        per_training_seed_csv_path,
        _PER_SEED_CSV_FIELDS,
        _per_seed_csv_rows(payload),
    )
    seed_variability_csv_path = (
        resolved_output_dir / "seed_variability.csv"
    )
    _seed_variability_csv(seed_variability_csv_path, payload)

    plot_paths: dict[str, Path] = {}
    for preset in normalized_presets:
        entry = payload["preset_results"][preset]
        comparison_plot = plots_dir / f"{preset}_comparison.png"
        _write_preset_comparison_plot(
            comparison_plot,
            preset,
            entry,
            normalized_seeds,
            resolved_scenario_count,
        )
        plot_paths[f"{preset}_comparison"] = comparison_plot
        variability_plot = plots_dir / f"{preset}_seed_variability.png"
        _write_preset_seed_variability_plot(
            variability_plot,
            preset,
            entry,
            normalized_seeds,
            resolved_scenario_count,
        )
        plot_paths[f"{preset}_seed_variability"] = variability_plot
    overview_path = plots_dir / "overview_comparison.png"
    _write_overview_plot(overview_path, payload)
    plot_paths["overview"] = overview_path

    return FinalEvaluationResult(
        split=split,
        seeds=seeds,
        presets=normalized_presets,
        training_seeds=normalized_seeds,
        comparisons=comparisons,
        summary_payload=payload,
        summary_json_path=summary_json_path,
        comparison_csv_path=comparison_csv_path,
        comparison_markdown_path=comparison_markdown_path,
        per_training_seed_csv_path=per_training_seed_csv_path,
        seed_variability_csv_path=seed_variability_csv_path,
        plot_paths=plot_paths,
    )
