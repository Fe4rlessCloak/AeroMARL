import json
import pytest

from aeromarl import (
    AeroMARLEnv,
    BaselineExplorer,
    compute_episode_metrics,
    evaluate_policy,
    preset_config,
    run_episode,
    summarize_metrics,
)


def _manual_episode(config, policy, seed):
    result = run_episode(AeroMARLEnv(config), policy, seed=seed)
    return result, compute_episode_metrics(result)


def test_evaluate_policy_reuses_part1_metrics_and_reports_summary_schema():
    config = preset_config("default")
    seeds = [10000, 10001]

    evaluation = evaluate_policy(
        BaselineExplorer(),
        preset="default",
        split="test",
        seeds=seeds,
        method="baseline",
        role="baseline",
    )

    assert evaluation.method == "baseline"
    assert evaluation.role == "baseline"
    assert evaluation.preset == "default"
    assert evaluation.split == "test"
    assert evaluation.seeds == (10000, 10001)
    assert len(evaluation.episodes) == 2

    expected_metrics = []
    for seed, episode in zip(seeds, evaluation.episodes):
        result, metrics = _manual_episode(config, BaselineExplorer(), seed)
        expected_metrics.append(metrics)
        assert episode.method == "baseline"
        assert episode.role == "baseline"
        assert episode.preset == "default"
        assert episode.split == "test"
        assert episode.seed == seed
        assert episode.steps == result.steps
        assert episode.done is result.done
        assert episode.found_count == result.summary["found_count"]
        assert episode.total_survivors == result.summary["total_survivors"]
        assert episode.total_reward == pytest.approx(result.total_rewards[0])
        assert episode.survivor_detection_rate == pytest.approx(
            metrics.survivor_detection_rate
        )
        assert episode.exploration_coverage == pytest.approx(
            metrics.exploration_coverage
        )
        assert episode.mission_efficiency == metrics.mission_efficiency
        assert episode.redundant_exploration == pytest.approx(
            metrics.redundant_exploration
        )
        assert episode.collision_frequency == metrics.collision_frequency
        assert episode.metrics == metrics

    expected_summary = summarize_metrics(expected_metrics)
    summary = evaluation.summary
    assert summary.method == "baseline"
    assert summary.role == "baseline"
    assert isinstance(summary.metrics, MetricsSummary)
    assert summary.metrics == expected_summary
    assert summary.episode_count == 2
    assert summary.excluded_episode_count == expected_summary.excluded_episode_count
    assert summary.excluded_episode_count == sum(
        episode.mission_efficiency is None for episode in evaluation.episodes
    )
    for name in (
        "survivor_detection_rate",
        "exploration_coverage",
        "mission_efficiency",
        "redundant_exploration",
        "collision_frequency",
    ):
        actual = getattr(summary, name)
        expected = getattr(expected_summary, name)
        assert actual.mean == pytest.approx(expected.mean)
        assert actual.std == pytest.approx(expected.std)


def test_evaluate_policy_requires_an_explicit_split_and_valid_split_seeds():
    with pytest.raises(TypeError):
        evaluate_policy(
            BaselineExplorer(), preset="default", seeds=[10000]
        )

    with pytest.raises(ValueError, match="unknown scenario split"):
        evaluate_policy(
            BaselineExplorer(), preset="default", split="train", seeds=[0]
        )
    with pytest.raises(ValueError, match="outside"):
        evaluate_policy(
            BaselineExplorer(), preset="default", split="test", seeds=[5000]
        )
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_policy(
            BaselineExplorer(),
            preset="default",
            split="test",
            seeds=[10000, 10000],
        )
    with pytest.raises(ValueError, match="count"):
        evaluate_policy(
            BaselineExplorer(), preset="default", split="test", count=0
        )
    with pytest.raises(ValueError):
        evaluate_policy(
            BaselineExplorer(),
            preset="default",
            split="test",
            seeds=[10000],
            count=1,
        )

    explicit_count = evaluate_policy(
        BaselineExplorer(), preset="default", split="validation", count=1
    )
    assert explicit_count.seeds == (5000,)
    assert len(explicit_count.episodes) == 1


import csv
import math
from pathlib import Path

import torch

from aeromarl import (
    CheckpointError,
    LearnedPolicy,
    MetricsSummary,
    config_to_dict,
    evaluate_comparison,
    load_checkpoint,
)
from aeromarl.metrics import METRIC_NAMES
from support import make_test_checkpoint


def _make_checkpoint(tmp_path, preset="default", seed=0, name="policy.pt"):
    return make_test_checkpoint(
        tmp_path, preset=preset, seed=seed, name=name
    )


def _assert_close_or_none(actual, expected):
    if expected is None or (
        isinstance(expected, float) and math.isnan(expected)
    ):
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def test_compare_checkpoints_evaluates_baseline_and_learned_on_identical_scenarios(
    tmp_path,
):
    checkpoint, config, metadata = _make_checkpoint(tmp_path)
    results_dir = tmp_path / "results"

    comparison = evaluate_comparison(
        {"learned": checkpoint},
        preset="default",
        split="test",
        seeds=[10001, 10000],
        device="cpu",
        results_dir=results_dir,
    )

    assert comparison.preset == "default"
    assert comparison.split == "test"
    assert comparison.config == config
    assert comparison.seeds == (10000, 10001)
    assert [method.method for method in comparison.methods] == [
        "baseline",
        "learned",
    ]
    assert [method.role for method in comparison.methods] == [
        "baseline",
        "learned",
    ]
    baseline_method, learned_method = comparison.methods
    assert baseline_method.metadata is None
    assert learned_method.metadata == metadata
    assert baseline_method.seeds == learned_method.seeds == (10000, 10001)

    loaded = load_checkpoint(checkpoint, device="cpu")
    for seed in (10000, 10001):
        baseline_episode = next(
            episode
            for episode in baseline_method.episodes
            if episode.seed == seed
        )
        learned_episode = next(
            episode
            for episode in learned_method.episodes
            if episode.seed == seed
        )
        manual_baseline, baseline_metrics = _manual_episode(
            config, BaselineExplorer(), seed
        )
        manual_learned, learned_metrics = _manual_episode(
            config, loaded, seed
        )
        for episode, result, metrics in (
            (baseline_episode, manual_baseline, baseline_metrics),
            (learned_episode, manual_learned, learned_metrics),
        ):
            assert episode.steps == result.steps
            assert episode.done is result.done
            assert episode.found_count == result.summary["found_count"]
            assert episode.total_survivors == result.summary["total_survivors"]
            assert episode.total_reward == pytest.approx(result.total_rewards[0])
            assert episode.survivor_detection_rate == pytest.approx(
                metrics.survivor_detection_rate
            )
            assert episode.exploration_coverage == pytest.approx(
                metrics.exploration_coverage
            )
            assert episode.mission_efficiency == metrics.mission_efficiency
            assert episode.redundant_exploration == pytest.approx(
                metrics.redundant_exploration
            )
            assert episode.collision_frequency == metrics.collision_frequency

    # Learned actions are greedy and deterministic: evaluating the same
    # checkpoint again reproduces identical per-episode metrics.
    repeated = evaluate_comparison(
        {"learned": checkpoint},
        preset="default",
        split="test",
        seeds=[10000, 10001],
        device="cpu",
        results_dir=None,
    )
    assert repeated.methods[1].episodes == learned_method.episodes

    assert comparison.json_path is not None
    assert comparison.episodes_csv_path is not None
    assert comparison.summary_csv_path is not None
    for path in (
        comparison.json_path,
        comparison.episodes_csv_path,
        comparison.summary_csv_path,
    ):
        assert path.is_file()
        assert path.parent == results_dir
        assert path.stat().st_size > 0

    payload = json.loads(comparison.json_path.read_text(encoding="utf-8"))
    assert payload["format"] == "aeromarl-evaluation"
    assert payload["format_version"] == 1
    assert payload["preset"] == "default"
    assert payload["split"] == "test"
    assert payload["config"] == config_to_dict(config)
    assert payload["seeds"] == [10000, 10001]
    assert [method["method"] for method in payload["methods"]] == [
        "baseline",
        "learned",
    ]

    for method_payload, method_eval in zip(
        payload["methods"], comparison.methods
    ):
        assert method_payload["role"] == method_eval.role
        assert method_payload["episode_count"] == 2
        assert (
            method_payload["excluded_episode_count"]
            == method_eval.summary.excluded_episode_count
        )
        assert set(method_payload["metrics"]) == set(METRIC_NAMES)
        for name in METRIC_NAMES:
            metric_payload = method_payload["metrics"][name]
            float_metric = getattr(method_eval.summary, name)
            assert set(metric_payload) == {"mean", "std"}
            _assert_close_or_none(metric_payload["mean"], float_metric.mean)
            _assert_close_or_none(metric_payload["std"], float_metric.std)
        assert len(method_payload["episodes"]) == 2
        for episode_payload, episode_eval in zip(
            method_payload["episodes"], method_eval.episodes
        ):
            assert episode_payload["seed"] == episode_eval.seed
            assert episode_payload["steps"] == episode_eval.steps
            assert episode_payload["done"] is episode_eval.done
            assert set(episode_payload["metrics"]) == set(METRIC_NAMES)
            assert episode_payload["metrics"][
                "mission_efficiency"
            ] == episode_eval.mission_efficiency
            assert episode_payload["metrics"][
                "collision_frequency"
            ] == episode_eval.collision_frequency
        if method_eval.role == "learned":
            assert method_payload["checkpoint_metadata"] == metadata.to_dict()
        else:
            assert method_payload["checkpoint_metadata"] is None

    with comparison.episodes_csv_path.open(
        newline="", encoding="utf-8"
    ) as handle:
        episode_rows = list(csv.DictReader(handle))
    assert len(episode_rows) == 4
    assert [
        (row["method"], row["seed"]) for row in episode_rows
    ] == [
        ("baseline", "10000"),
        ("baseline", "10001"),
        ("learned", "10000"),
        ("learned", "10001"),
    ]
    assert set(METRIC_NAMES) <= set(episode_rows[0])
    assert episode_rows[0]["preset"] == "default"
    assert episode_rows[0]["split"] == "test"

    with comparison.summary_csv_path.open(
        newline="", encoding="utf-8"
    ) as handle:
        summary_rows = list(csv.DictReader(handle))
    assert [row["method"] for row in summary_rows] == ["baseline", "learned"]
    for row in summary_rows:
        assert row["episode_count"] == "2"
        for name in METRIC_NAMES:
            assert f"{name}_mean" in row
            assert f"{name}_std" in row


def test_evaluation_artifacts_are_byte_deterministic_for_same_inputs(tmp_path):
    checkpoint, _, _ = _make_checkpoint(tmp_path)
    first = evaluate_comparison(
        {"learned": checkpoint},
        preset="default",
        split="test",
        seeds=[10000, 10001],
        device="cpu",
        results_dir=tmp_path / "first",
    )
    second = evaluate_comparison(
        {"learned": checkpoint},
        preset="default",
        split="test",
        seeds=[10001, 10000],
        device="cpu",
        results_dir=tmp_path / "second",
    )

    assert first.json_path.read_bytes() == second.json_path.read_bytes()
    assert first.episodes_csv_path.read_bytes() == second.episodes_csv_path.read_bytes()
    assert first.summary_csv_path.read_bytes() == second.summary_csv_path.read_bytes()


def test_evaluate_comparison_writes_under_default_results_area(
    tmp_path, monkeypatch
):
    checkpoint, _, _ = _make_checkpoint(tmp_path)
    monkeypatch.chdir(tmp_path)

    comparison = evaluate_comparison(
        {"learned": checkpoint},
        preset="default",
        split="test",
        seeds=[10000],
        device="cpu",
    )

    assert comparison.json_path.parent == Path("results")
    assert (tmp_path / "results").is_dir()
    assert (tmp_path / comparison.json_path).is_file()


def test_evaluate_comparison_validates_inputs_and_checkpoints(tmp_path):
    checkpoint, config, metadata = _make_checkpoint(tmp_path)

    with pytest.raises(ValueError):
        evaluate_comparison(
            {}, preset="default", split="test", seeds=[10000]
        )
    with pytest.raises(ValueError):
        evaluate_comparison(
            ["not-a-mapping"],
            preset="default",
            split="test",
            seeds=[10000],
        )
    with pytest.raises(ValueError, match="reserved"):
        evaluate_comparison(
            {"baseline": checkpoint},
            preset="default",
            split="test",
            seeds=[10000],
        )
    with pytest.raises(ValueError, match="unknown evaluation preset"):
        evaluate_comparison(
            {"learned": checkpoint},
            preset="unknown",
            split="test",
            seeds=[10000],
        )
    with pytest.raises(TypeError):
        evaluate_comparison(
            {"learned": checkpoint}, preset="default", seeds=[10000]
        )
    with pytest.raises(ValueError, match="outside"):
        evaluate_comparison(
            {"learned": checkpoint},
            preset="default",
            split="validation",
            seeds=[10000],
        )
    with pytest.raises(CheckpointError, match="preset"):
        evaluate_comparison(
            {"learned": checkpoint},
            preset="hard_medium",
            split="test",
            seeds=[10000],
        )
    with pytest.raises(ValueError):
        evaluate_comparison(
            {"learned": checkpoint},
            preset="default",
            split="test",
            seeds=[10000],
            device="not-a-device",
        )

    wrong_config_policy = LearnedPolicy(env_config=preset_config("hard_large"))
    with pytest.raises(ValueError, match="does not match preset"):
        evaluate_comparison(
            {"direct": wrong_config_policy},
            preset="default",
            split="test",
            seeds=[10000],
            results_dir=None,
        )


def test_evaluate_comparison_rejects_mismatched_masking_variant(tmp_path):
    checkpoint, _, _ = make_test_checkpoint(
        tmp_path, preset="default", legal_move_masking=True
    )

    with pytest.raises(CheckpointError, match="legal_move_masking"):
        evaluate_comparison(
            {"learned": checkpoint},
            preset="default",
            split="validation",
            seeds=[5000],
            device="cpu",
            results_dir=None,
            expected_legal_move_masking=False,
        )

    comparison = evaluate_comparison(
        {"learned": checkpoint},
        preset="default",
        split="validation",
        seeds=[5000],
        device="cpu",
        results_dir=None,
        expected_legal_move_masking=True,
    )
    assert comparison.methods[1].metadata.legal_move_masking is True


def test_evaluate_policy_rejects_mismatched_masking_variant():
    policy = LearnedPolicy(
        env_config=preset_config("default"), legal_move_masking=True
    )

    with pytest.raises(CheckpointError, match="legal_move_masking"):
        evaluate_policy(
            policy,
            preset="default",
            split="validation",
            seeds=[5000],
            expected_legal_move_masking=False,
        )


def test_evaluate_comparison_accepts_learned_policy_for_small_device_run(
    tmp_path,
):
    checkpoint, config, _ = _make_checkpoint(tmp_path, preset="hard_medium")
    loaded = load_checkpoint(
        checkpoint, device="cpu", expected_preset="hard_medium"
    )
    assert loaded.env_config == config

    devices = ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    for device in devices:
        comparison = evaluate_comparison(
            {"learned": checkpoint, "direct": loaded},
            preset="hard_medium",
            split="validation",
            seeds=[5000],
            device=device,
            results_dir=tmp_path / f"results_{device}",
        )
        assert [method.method for method in comparison.methods] == [
            "baseline",
            "direct",
            "learned",
        ]
        for method in comparison.methods:
            assert method.seeds == (5000,)
            assert len(method.episodes) == 1
        if device == "cpu":
            direct_episode = comparison.methods[1].episodes[0]
            loaded_episode = comparison.methods[2].episodes[0]
            for field in (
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
            ):
                assert getattr(direct_episode, field) == getattr(
                    loaded_episode, field
                )


def test_episode_evaluation_retains_episode_metrics_object():
    from aeromarl import EpisodeEvaluation
    from aeromarl.metrics import EpisodeMetrics

    metrics = EpisodeMetrics(
        survivor_detection_rate=0.5,
        exploration_coverage=0.25,
        mission_efficiency=None,
        redundant_exploration=0.75,
        collision_frequency=3,
    )
    episode = EpisodeEvaluation(
        method="baseline",
        role="baseline",
        preset="default",
        split="test",
        seed=10000,
        steps=4,
        done=True,
        found_count=1,
        total_survivors=2,
        total_reward=1.5,
        metrics=metrics,
    )

    assert episode.metrics is metrics
    assert episode.metrics == metrics
    # Flattened attribute access is preserved for existing callers.
    assert episode.survivor_detection_rate == 0.5
    assert episode.exploration_coverage == 0.25
    assert episode.mission_efficiency is None
    assert episode.redundant_exploration == 0.75
    assert episode.collision_frequency == 3
    # Serialization flattens the retained metrics object.
    payload = episode.to_dict()
    assert payload["metrics"] == {
        "survivor_detection_rate": 0.5,
        "exploration_coverage": 0.25,
        "mission_efficiency": None,
        "redundant_exploration": 0.75,
        "collision_frequency": 3,
    }

    # The legacy flattened constructor shape still works.
    legacy = EpisodeEvaluation(
        method="baseline",
        role="baseline",
        preset="default",
        split="test",
        seed=10000,
        steps=4,
        done=True,
        found_count=1,
        total_survivors=2,
        total_reward=1.5,
        survivor_detection_rate=0.5,
        exploration_coverage=0.25,
        mission_efficiency=None,
        redundant_exploration=0.75,
        collision_frequency=3,
    )
    assert legacy == episode
    assert legacy.metrics == metrics


def test_method_evaluation_exposes_metrics_summary_directly():
    from aeromarl import EvaluationSummary, MethodEvaluation

    evaluation = evaluate_policy(
        BaselineExplorer(),
        preset="default",
        split="test",
        seeds=[10000],
        method="baseline",
        role="baseline",
    )

    # Direct MetricsSummary exposure.
    assert isinstance(evaluation.metrics_summary, MetricsSummary)
    assert evaluation.metrics_summary == evaluation.summary.metrics
    assert evaluation.metrics_summary.episode_count == 1

    # ``summary`` remains as a compatibility view for existing callers
    # (final_evaluation / training), including its forwarding accessors.
    summary = evaluation.summary
    assert summary.method == "baseline"
    assert summary.role == "baseline"
    assert summary.metrics is evaluation.metrics_summary
    assert summary.episode_count == evaluation.metrics_summary.episode_count
    assert (
        summary.survivor_detection_rate
        == evaluation.metrics_summary.survivor_detection_rate
    )

    # Legacy construction via summary=EvaluationSummary(...) still works
    # and unwraps to the same direct MetricsSummary.
    legacy = MethodEvaluation(
        method=evaluation.method,
        role=evaluation.role,
        preset=evaluation.preset,
        split=evaluation.split,
        seeds=evaluation.seeds,
        episodes=evaluation.episodes,
        summary=EvaluationSummary(
            method=evaluation.method,
            role=evaluation.role,
            metrics=evaluation.metrics_summary,
        ),
    )
    assert legacy == evaluation
    assert legacy.metrics_summary == evaluation.metrics_summary
