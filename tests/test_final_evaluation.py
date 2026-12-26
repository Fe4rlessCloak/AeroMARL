import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from aeromarl import (
    CheckpointError,
    FINAL_EVALUATION_FORMAT,
    FINAL_EVALUATION_FORMAT_VERSION,
    run_final_evaluation,
)
from aeromarl.final_evaluation_reporting import (
    exclusion_counts,
    exclusion_label,
    exclusion_percentage,
    overview_exclusion_counts,
)
from aeromarl.metrics import METRIC_NAMES
from support import make_test_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_final_evaluation.py"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _make_training_checkpoints(
    results_dir: Path,
    *,
    preset: str = "default",
    seeds=(0, 1),
):
    for seed in seeds:
        make_test_checkpoint(
            results_dir,
            preset=preset,
            seed=seed,
            name=f"train_{preset}_seed_{seed}/checkpoint.pt",
        )


def _exclusion_entry(baseline, per_seed, aggregate):
    return {
        "baseline": {
            "excluded_episode_count": baseline[0],
            "episode_count": baseline[1],
        },
        "per_training_seed": {
            str(seed): {
                "excluded_episode_count": count[0],
                "episode_count": count[1],
            }
            for seed, count in per_seed.items()
        },
        "learned_seed_aggregate": {
            "excluded_episode_count": aggregate[0],
            "episode_count": aggregate[1],
        },
    }


def test_exclusion_counts_are_baseline_seeds_then_aggregate():
    entry = _exclusion_entry(
        baseline=(32, 100),
        per_seed={0: (49, 100), 1: (57, 100), 2: (29, 100)},
        aggregate=(135, 300),
    )
    assert exclusion_counts(entry, (0, 1, 2)) == [
        (32, 100),
        (49, 100),
        (57, 100),
        (29, 100),
        (135, 300),
    ]


def test_overview_exclusion_counts_pool_all_seeds_without_double_counting():
    # Independently known aggregates from the recorded final evaluation:
    # default learned 135/300 = 45%, hard_medium 267/300 = 89%,
    # hard_large 297/300 = 99%. The buggy counts[2:] slice dropped seed 0
    # and double-counted the aggregate, giving 44.2/87.4/98.8 instead.
    cases = [
        ((32, 100), {0: (49, 100), 1: (57, 100), 2: (29, 100)}, (135, 300), 45.0),
        ((44, 100), {0: (97, 100), 1: (85, 100), 2: (85, 100)}, (267, 300), 89.0),
        ((47, 100), {0: (100, 100), 1: (99, 100), 2: (98, 100)}, (297, 300), 99.0),
    ]
    for baseline, per_seed, aggregate, learned_pct in cases:
        entry = _exclusion_entry(baseline, per_seed, aggregate)
        overview_baseline, overview_learned = overview_exclusion_counts(
            entry, (0, 1, 2)
        )
        assert overview_baseline == baseline
        assert overview_learned == aggregate
        assert exclusion_percentage(overview_learned) == pytest.approx(
            learned_pct
        )
        assert exclusion_percentage(overview_baseline) == pytest.approx(
            100.0 * baseline[0] / baseline[1]
        )


def test_exclusion_label_includes_denominator_and_percent():
    assert exclusion_label((297, 300)) == "297/300 (99%)"
    assert exclusion_label((32, 100)) == "32/100 (32%)"
    assert exclusion_label((0, 0)) == "0/0 (0%)"
    assert exclusion_percentage((0, 0)) == 0.0


def test_final_evaluation_writes_per_seed_and_aggregate_artifacts(tmp_path):
    results_dir = tmp_path / "results"
    _make_training_checkpoints(results_dir, seeds=(0, 1))

    result = run_final_evaluation(
        results_dir=results_dir,
        presets=("default",),
        training_seeds=(0, 1),
        scenario_count=2,
        device="cpu",
    )

    output_dir = results_dir / "final_evaluation"
    assert result.split == "test"
    assert result.seeds == (10000, 10001)
    assert result.presets == ("default",)
    assert result.training_seeds == (0, 1)
    assert result.summary_json_path == output_dir / "final_evaluation_summary.json"
    assert result.comparison_csv_path == output_dir / "comparison_table.csv"
    assert result.comparison_markdown_path == output_dir / "comparison_table.md"
    assert (
        result.per_training_seed_csv_path
        == output_dir / "per_training_seed_summary.csv"
    )
    assert result.seed_variability_csv_path == output_dir / "seed_variability.csv"

    comparison = result.comparisons["default"]
    assert comparison.json_path is not None
    assert comparison.episodes_csv_path is not None
    assert comparison.summary_csv_path is not None
    assert comparison.json_path.parent == output_dir / "per_preset"
    per_preset_payload = json.loads(
        comparison.json_path.read_text(encoding="utf-8")
    )
    assert per_preset_payload["split"] == "test"
    assert per_preset_payload["seeds"] == [10000, 10001]
    assert [method["method"] for method in per_preset_payload["methods"]] == [
        "baseline",
        "learned_seed_0",
        "learned_seed_1",
    ]
    method_seed_sets = []
    for method_payload in per_preset_payload["methods"]:
        assert method_payload["episode_count"] == 2
        assert set(method_payload["metrics"]) == set(METRIC_NAMES)
        episodes = method_payload["episodes"]
        assert [episode["seed"] for episode in episodes] == [10000, 10001]
        method_seed_sets.append(
            tuple(episode["seed"] for episode in episodes)
        )
        excluded = sum(
            episode["metrics"]["mission_efficiency"] is None
            for episode in episodes
        )
        assert method_payload["excluded_episode_count"] == excluded
        for name in METRIC_NAMES:
            assert set(method_payload["metrics"][name]) == {"mean", "std"}
    assert len(set(method_seed_sets)) == 1

    with comparison.episodes_csv_path.open(
        newline="", encoding="utf-8"
    ) as handle:
        episode_rows = list(csv.DictReader(handle))
    assert len(episode_rows) == 3 * 2
    assert {row["split"] for row in episode_rows} == {"test"}
    assert {row["seed"] for row in episode_rows} == {"10000", "10001"}

    with comparison.summary_csv_path.open(
        newline="", encoding="utf-8"
    ) as handle:
        per_preset_rows = list(csv.DictReader(handle))
    assert [row["method"] for row in per_preset_rows] == [
        "baseline",
        "learned_seed_0",
        "learned_seed_1",
    ]

    payload = json.loads(result.summary_json_path.read_text(encoding="utf-8"))
    assert payload["format"] == FINAL_EVALUATION_FORMAT
    assert payload["format_version"] == FINAL_EVALUATION_FORMAT_VERSION
    assert payload["split"] == "test"
    assert payload["scenario_count"] == 2
    assert payload["seeds"] == [10000, 10001]
    assert payload["presets"] == ["default"]
    assert payload["training_seeds"] == [0, 1]
    entry = payload["preset_results"]["default"]
    assert entry["baseline"]["method"] == "baseline"
    assert entry["baseline"]["episode_count"] == 2
    assert set(entry["per_training_seed"]) == {"0", "1"}
    for seed in (0, 1):
        record = entry["per_training_seed"][str(seed)]
        assert record["training_seed"] == seed
        assert record["episode_count"] == 2
        assert record["checkpoint_metadata"]["training_seed"] == seed
        assert set(record["metrics"]) == set(METRIC_NAMES)
    pooled = entry["learned_pooled"]
    assert pooled["episode_count"] == 4
    assert pooled["excluded_episode_count"] == sum(
        entry["per_training_seed"][str(seed)]["excluded_episode_count"]
        for seed in (0, 1)
    )
    aggregate = entry["learned_seed_aggregate"]
    assert aggregate["training_seed_count"] == 2
    assert aggregate["episode_count"] == 4
    assert aggregate["excluded_episode_count"] == pooled[
        "excluded_episode_count"
    ]
    assert aggregate["excluded_episode_count_by_training_seed"] == {
        "0": entry["per_training_seed"]["0"]["excluded_episode_count"],
        "1": entry["per_training_seed"]["1"]["excluded_episode_count"],
    }
    # Overview plot data must match the payload aggregates exactly.
    overview_baseline, overview_learned = overview_exclusion_counts(
        entry, (0, 1)
    )
    assert overview_baseline == (
        entry["baseline"]["excluded_episode_count"],
        entry["baseline"]["episode_count"],
    )
    assert overview_learned == (
        aggregate["excluded_episode_count"],
        aggregate["episode_count"],
    )
    assert exclusion_label(overview_learned).endswith("%)")
    assert "/" in exclusion_label(overview_learned)
    for name in METRIC_NAMES:
        metric = aggregate["per_metric"][name]
        seed_means = [
            entry["per_training_seed"][str(seed)]["metrics"][name]["mean"]
            for seed in (0, 1)
        ]
        finite = [
            value for value in seed_means if value is not None
        ]
        assert set(metric["per_training_seed_mean"]) == {"0", "1"}
        assert metric["count"] == len(finite)
        if finite:
            expected_mean = sum(finite) / len(finite)
            expected_std = math.sqrt(
                sum((value - expected_mean) ** 2 for value in finite)
                / len(finite)
            )
            assert metric["mean"] == pytest.approx(expected_mean)
            assert metric["std"] == pytest.approx(expected_std)
            assert metric["min"] == pytest.approx(min(finite))
            assert metric["max"] == pytest.approx(max(finite))
        else:
            assert metric["mean"] is None
            assert metric["std"] is None

    with result.comparison_csv_path.open(
        newline="", encoding="utf-8"
    ) as handle:
        comparison_rows = list(csv.DictReader(handle))
    assert [row["comparison"] for row in comparison_rows] == [
        "baseline",
        "learned_seed_0",
        "learned_seed_1",
        "learned_pooled",
        "learned_seed_aggregate",
    ]
    for row in comparison_rows:
        for name in METRIC_NAMES:
            assert f"{name}_mean" in row
            assert f"{name}_std" in row
    aggregate_row = comparison_rows[-1]
    assert aggregate_row["std_basis"] == "training_seeds"
    assert aggregate_row["training_seed_count"] == "2"
    assert aggregate_row["episode_count"] == "4"

    with result.per_training_seed_csv_path.open(
        newline="", encoding="utf-8"
    ) as handle:
        per_seed_rows = list(csv.DictReader(handle))
    assert [
        (row["preset"], row["method"], row["training_seed"])
        for row in per_seed_rows
    ] == [
        ("default", "baseline", ""),
        ("default", "learned_seed_0", "0"),
        ("default", "learned_seed_1", "1"),
    ]

    with result.seed_variability_csv_path.open(
        newline="", encoding="utf-8"
    ) as handle:
        variability_rows = list(csv.DictReader(handle))
    assert [row["metric"] for row in variability_rows] == list(METRIC_NAMES)
    for row in variability_rows:
        assert row["preset"] == "default"
        assert row["training_seed_count"] == "2"
        for seed in (0, 1):
            assert f"seed_{seed}_mean" in row
            assert f"seed_{seed}_excluded_episode_count" in row

    markdown = result.comparison_markdown_path.read_text(encoding="utf-8")
    assert "## Preset `default`" in markdown
    assert "Baseline explorer" in markdown
    assert "Learned seed 0" in markdown
    assert "Learned seed 1" in markdown
    assert "Learned (mean ± std across training seeds)" in markdown

    expected_plot_keys = {
        "default_comparison",
        "default_seed_variability",
        "overview",
    }
    assert set(result.plot_paths) == expected_plot_keys
    for plot_path in result.plot_paths.values():
        assert plot_path.is_file()
        assert plot_path.stat().st_size > 0
        assert plot_path.read_bytes()[:8] == PNG_SIGNATURE


def test_final_evaluation_is_byte_deterministic_for_same_inputs(tmp_path):
    results_dir = tmp_path / "results"
    _make_training_checkpoints(results_dir, seeds=(0,))
    first = run_final_evaluation(
        results_dir=results_dir,
        output_dir=tmp_path / "first",
        presets=("default",),
        training_seeds=(0,),
        scenario_count=1,
    )
    second = run_final_evaluation(
        results_dir=results_dir,
        output_dir=tmp_path / "second",
        presets=("default",),
        training_seeds=(0,),
        scenario_count=1,
    )
    for attribute in (
        "summary_json_path",
        "comparison_csv_path",
        "comparison_markdown_path",
        "per_training_seed_csv_path",
        "seed_variability_csv_path",
    ):
        assert (
            getattr(first, attribute).read_bytes()
            == getattr(second, attribute).read_bytes()
        )
    for key in first.plot_paths:
        assert (
            first.plot_paths[key].read_bytes()
            == second.plot_paths[key].read_bytes()
        )
    first_comparison = first.comparisons["default"]
    second_comparison = second.comparisons["default"]
    for attribute in (
        "json_path",
        "episodes_csv_path",
        "summary_csv_path",
    ):
        assert (
            getattr(first_comparison, attribute).read_bytes()
            == getattr(second_comparison, attribute).read_bytes()
        )


def test_final_evaluation_validates_inputs_and_requires_checkpoints(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    # split is not configurable: this driver is test-only by construction.
    with pytest.raises(TypeError, match="split"):
        run_final_evaluation(results_dir=results_dir, split="validation")
    with pytest.raises(ValueError, match="unknown evaluation preset"):
        run_final_evaluation(results_dir=results_dir, presets=("unknown",))
    with pytest.raises(ValueError, match="duplicate training seed"):
        run_final_evaluation(
            results_dir=results_dir, training_seeds=(0, 0)
        )
    with pytest.raises(ValueError, match="scenario_count"):
        run_final_evaluation(
            results_dir=results_dir, training_seeds=(0,), scenario_count=0
        )
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        run_final_evaluation(
            results_dir=results_dir,
            presets=("default",),
            training_seeds=(0,),
            scenario_count=1,
        )


@pytest.mark.parametrize("options", [{}, {"expected_legal_move_masking": True}])
def test_final_evaluation_rejects_mixed_checkpoint_variants(tmp_path, options):
    for seed, masked in enumerate((False, True)):
        make_test_checkpoint(
            tmp_path,
            seed=seed,
            name=f"train_default_seed_{seed}/checkpoint.pt",
            legal_move_masking=masked,
        )
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        run_final_evaluation(
            results_dir=tmp_path,
            presets=("default",),
            training_seeds=(0, 1),
            scenario_count=1,
            **options,
        )


@pytest.mark.parametrize("masked", [False, True])
def test_final_evaluation_cli_writes_report_artifacts(tmp_path, masked):
    results_dir = tmp_path / "results"
    make_test_checkpoint(
        results_dir,
        name="train_default_seed_0/checkpoint.pt",
        legal_move_masking=masked,
    )
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            *(["--legal-move-masking"] if masked else []),
            "--results-dir",
            str(results_dir),
            "--presets",
            "default",
            "--training-seeds",
            "0",
            "--scenario-count",
            "1",
            "--device",
            "cpu",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    assert "final held-out test evaluation" in completed.stdout
    assert "Summary JSON:" in completed.stdout
    output_dir = results_dir / "final_evaluation"
    assert (output_dir / "final_evaluation_summary.json").is_file()
    assert (output_dir / "comparison_table.md").is_file()
    assert (output_dir / "plots" / "default_comparison.png").is_file()
    payload = json.loads(
        (output_dir / "final_evaluation_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["scenario_count"] == 1
    assert payload["seeds"] == [10000]
