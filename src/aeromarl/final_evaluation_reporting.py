"""Aggregation, artifact formatting, and plotting for final evaluation.

Split out of :mod:`aeromarl.final_evaluation` so orchestration (checkpoint
discovery and running comparisons) stays separate from how results are
aggregated, written as CSV/Markdown artifacts, and plotted. This module is
*not* re-exported from ``aeromarl``; ``final_evaluation`` is the public seam.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from aeromarl.checkpoint import CheckpointMetadata
from aeromarl.config import config_to_dict
from aeromarl.evaluation import (
    ComparisonResult,
    EpisodeEvaluation,
    MethodEvaluation,
)
from aeromarl.metrics import (
    METRIC_NAMES,
    EpisodeMetrics,
    MetricsSummary,
    summarize_metrics,
)
from aeromarl.serialization import (
    csv_float,
    finite_or_none,
    metadata_payload,
    metric_summary_csv_fields,
    metrics_payload,
)

FINAL_EVALUATION_FORMAT = "aeromarl-final-evaluation"
FINAL_EVALUATION_FORMAT_VERSION = 1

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
        # This driver only ever evaluates the untouched test split.
        "split": "test",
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


def _method_csv_row(
    preset: str,
    *,
    name_field: str,
    name: str,
    record: Mapping[str, Any],
    training_seed: int | None,
) -> dict[str, Any]:
    """Shared baseline/per-training-seed CSV row for both CSV exports."""
    row: dict[str, Any] = {
        "preset": preset,
        name_field: name,
        "role": record["role"],
        "training_seed": "" if training_seed is None else training_seed,
        "training_seed_count": "1",
        "episode_count": record["episode_count"],
        "excluded_episode_count": record["excluded_episode_count"],
        "std_basis": "episodes",
    }
    row.update(_metric_csv_values(record["metrics"]))
    return row


def _comparison_csv_rows(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    training_seeds = payload["training_seeds"]
    for preset in payload["presets"]:
        entry = payload["preset_results"][preset]
        baseline = entry["baseline"]
        rows.append(
            _method_csv_row(
                preset,
                name_field="comparison",
                name="baseline",
                record=baseline,
                training_seed=None,
            )
        )
        for seed in training_seeds:
            record = entry["per_training_seed"][str(seed)]
            rows.append(
                _method_csv_row(
                    preset,
                    name_field="comparison",
                    name=record["method"],
                    record=record,
                    training_seed=seed,
                )
            )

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
        rows.append(
            _method_csv_row(
                preset,
                name_field="method",
                name=baseline["method"],
                record=baseline,
                training_seed=None,
            )
        )
        for seed in training_seeds:
            record = entry["per_training_seed"][str(seed)]
            rows.append(
                _method_csv_row(
                    preset,
                    name_field="method",
                    name=record["method"],
                    record=record,
                    training_seed=seed,
                )
            )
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


def exclusion_counts(
    entry: Mapping[str, Any], training_seeds: tuple[int, ...]
) -> list[tuple[int, int]]:
    """Return (excluded, total) counts: baseline, each seed, then aggregate."""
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


# Backward-compatible private alias for the former location in
# ``aeromarl.final_evaluation``.
_exclusion_counts = exclusion_counts


def overview_exclusion_counts(
    entry: Mapping[str, Any], training_seeds: tuple[int, ...]
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Return (baseline, pooled-learned) exclusion counts for the overview.

    The learned count pools the per-training-seed counts only, so it equals
    the seed aggregate without ever including the aggregate itself (which
    previously double-counted seeds 1..n and dropped seed 0).
    """
    baseline = entry["baseline"]
    baseline_count = (
        baseline["excluded_episode_count"],
        baseline["episode_count"],
    )
    learned_excluded = 0
    learned_episodes = 0
    for seed in training_seeds:
        record = entry["per_training_seed"][str(seed)]
        learned_excluded += record["excluded_episode_count"]
        learned_episodes += record["episode_count"]
    return baseline_count, (learned_excluded, learned_episodes)


def exclusion_percentage(count: tuple[int, int]) -> float:
    excluded, episode_count = count
    return 100.0 * excluded / episode_count if episode_count else 0.0


def exclusion_label(count: tuple[int, int]) -> str:
    """Label for a percentage-axis exclusion bar, e.g. ``297/300 (99%)``."""
    excluded, episode_count = count
    return f"{excluded}/{episode_count} ({exclusion_percentage(count):.0f}%)"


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
    counts = exclusion_counts(entry, training_seeds)
    fractions = [exclusion_percentage(count) for count in counts]
    for position, fraction, count, color, hatch in zip(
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
            exclusion_label(count),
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
    exclusion_axis.set_ylim(0.0, max(5.0, max(fractions, default=0.0) * 1.15))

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
        # Baseline vs pooled learned (all training seeds, no aggregate
        # double-count) exclusion percentages.
        overview_counts = overview_exclusion_counts(
            entry, tuple(payload["training_seeds"])
        )
        fractions = [
            exclusion_percentage(count) for count in overview_counts
        ]
        for position, fraction, count, color in zip(
            (0, 1),
            fractions,
            overview_counts,
            (_BASELINE_COLOR, _AGGREGATE_COLOR),
        ):
            exclusion_axis.bar(
                position,
                fraction,
                width=0.62,
                color=color,
                edgecolor="black",
                linewidth=0.5,
            )
            exclusion_axis.text(
                position,
                fraction,
                exclusion_label(count),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        exclusion_axis.set_xticks((0, 1), ("Base", "Learn"), fontsize=8)
        exclusion_axis.set_title(
            f"{preset}: mission-eff. exclusions (%)", fontsize=8
        )
        exclusion_axis.grid(axis="y", alpha=0.3)
        exclusion_axis.set_ylim(
            0.0, max(5.0, max(fractions, default=0.0) * 1.15)
        )
    figure.suptitle(
        "Final held-out test overview: baseline explorer vs learned seed mean\n"
        "Error bars: baseline std across episodes; learned std across "
        "training-seed means; exclusion bars: baseline vs pooled learned",
        fontsize=12,
    )
    _save_figure(figure, path)
