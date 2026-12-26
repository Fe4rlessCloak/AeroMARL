"""Final held-out test evaluation orchestration for Part 2.

This module evaluates the Part 1 baseline explorer and every selected learned
checkpoint (one per preset and training seed) on the untouched test scenario
split, reusing :func:`aeromarl.evaluation.evaluate_comparison` so all methods
run greedy deterministic learned actions through the unchanged Part 1
environment, runner, and metric formulas. Aggregation, artifact formatting,
and plotting live in :mod:`aeromarl.final_evaluation_reporting`; this module
keeps checkpoint discovery, comparison orchestration, and the public
``run_final_evaluation`` entry point.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from aeromarl.evaluation import ComparisonResult, evaluate_comparison
from aeromarl.final_evaluation_reporting import (
    FINAL_EVALUATION_FORMAT,
    FINAL_EVALUATION_FORMAT_VERSION,
    _COMPARISON_CSV_FIELDS,
    _PER_SEED_CSV_FIELDS,
    _comparison_csv_rows,
    _final_payload,
    _per_seed_csv_rows,
    _seed_variability_csv,
    _write_csv,
    _write_markdown_table,
    _write_overview_plot,
    _write_preset_comparison_plot,
    _write_preset_seed_variability_plot,
)
from aeromarl.presets import PRESET_NAMES, seeds_for_split
from aeromarl.validation import validate_positive_int

__all__ = [
    "DEFAULT_FINAL_EVALUATION_TRAINING_SEEDS",
    "DEFAULT_TEST_SCENARIO_COUNT",
    "FINAL_EVALUATION_FORMAT",
    "FINAL_EVALUATION_FORMAT_VERSION",
    "FinalEvaluationResult",
    "final_evaluation_checkpoint_path",
    "run_final_evaluation",
]

DEFAULT_TEST_SCENARIO_COUNT = 100
DEFAULT_FINAL_EVALUATION_TRAINING_SEEDS: tuple[int, ...] = (0, 1, 2)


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


def run_final_evaluation(
    *,
    results_dir: Path | str,
    output_dir: Path | str | None = None,
    presets: Sequence[str] = PRESET_NAMES,
    training_seeds: Sequence[int] = DEFAULT_FINAL_EVALUATION_TRAINING_SEEDS,
    scenario_count: int = DEFAULT_TEST_SCENARIO_COUNT,
    device: str | Any = "cpu",
    expected_legal_move_masking: bool = False,
) -> FinalEvaluationResult:
    """Evaluate baseline and learned checkpoints on the untouched test split.

    All checkpoints must match ``expected_legal_move_masking`` (unmasked
    by default for headline results).

    ``results_dir`` is the base results directory containing
    ``train_<preset>_seed_<seed>/checkpoint.pt``. Artifacts are written under
    ``output_dir`` (default ``<results_dir>/final_evaluation``). Given
    identical checkpoints the outputs are deterministic; checkpoint metadata
    (including any embedded timestamps) is preserved verbatim in the JSON.
    """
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
            expected_legal_move_masking=expected_legal_move_masking,
            results_dir=per_preset_dir,
            output_stem=f"{preset}_test_comparison",
        )
        comparisons[preset] = comparison

    payload = _final_payload(
        comparisons,
        presets=normalized_presets,
        training_seeds=normalized_seeds,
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
        split="test",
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
