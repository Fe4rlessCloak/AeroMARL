import numpy as np
import pytest

from aeromarl import (
    Scenario,
    compute_episode_metrics,
    load_config,
    run_episode,
    summarize_episodes,
    summarize_metrics,
)
from aeromarl.metrics import EpisodeMetrics, format_metrics
from support import ScenarioEnv, open_map


def test_episode_detection_rate_and_exploration_coverage_from_recorded_result():
    scenario = Scenario(
        map=open_map(3),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 5}), scenario
    )

    result = run_episode(env, lambda observations: ["right"], seed=11)
    metrics = compute_episode_metrics(result)

    # The drone reaches and finds the single survivor in two steps, covering
    # three of the nine open cells along its path.
    assert metrics.survivor_detection_rate == 1.0
    assert metrics.exploration_coverage == pytest.approx(3 / 9)
    assert metrics.mission_efficiency == 2


def test_partial_survivor_detection_rate_is_found_over_total():
    scenario = Scenario(
        map=open_map(3),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 1), (2, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 1}), scenario
    )

    result = run_episode(env, lambda observations: ["right"], seed=11)
    metrics = compute_episode_metrics(result)

    assert result.summary["found_count"] == 1
    assert result.summary["total_survivors"] == 2
    assert metrics.survivor_detection_rate == 0.5


def test_incomplete_episode_has_no_mission_efficiency():
    scenario = Scenario(
        map=open_map(3),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 2}), scenario
    )

    result = run_episode(env, lambda observations: ["stay"], seed=11)
    metrics = compute_episode_metrics(result)

    assert metrics.survivor_detection_rate == 0.0
    assert metrics.mission_efficiency is None


def test_redundant_exploration_counts_reset_and_post_step_observations():
    scenario = Scenario(
        map=open_map(3),
        drone_starts=[(0, 0)],
        survivor_cells=[(2, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 1}), scenario
    )

    result = run_episode(env, lambda observations: ["stay"], seed=11)
    metrics = compute_episode_metrics(result)

    # One open cell observed at reset and once more after the step: two
    # open-cell observations cover one distinct open cell.
    assert metrics.redundant_exploration == pytest.approx(1 - 1 / 2)


def test_redundant_exploration_excludes_walls_from_observations():
    walls = open_map(5)
    walls[1, 1] = True
    walls[3, 3] = True
    scenario = Scenario(
        map=walls,
        drone_starts=[(2, 2)],
        survivor_cells=[(0, 0)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 1, "step_limit": 1}), scenario
    )

    result = run_episode(env, lambda observations: ["stay"], seed=11)
    metrics = compute_episode_metrics(result)

    # The 3x3 window has seven open cells and two walls. It is observed at
    # reset and again after the step: 14 open-cell observations cover 7 cells.
    assert metrics.redundant_exploration == pytest.approx(1 - 7 / 14)


def test_redundant_exploration_counts_same_step_duplicate_looks_as_redundant():
    scenario = Scenario(
        map=open_map(7),
        drone_starts=[(0, 0), (0, 4)],
        survivor_cells=[(0, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 1, "step_limit": 5}), scenario
    )

    def policy(observations):
        return ["right", "left"]

    result = run_episode(env, policy, seed=11)
    metrics = compute_episode_metrics(result)

    # Reset: 4 + 6 = 10 disjoint open-cell observations covering 10 cells.
    # After the step both windows newly see the two cells in column 2, so
    # those 2 cells are covered once but looked at twice: +12 observations,
    # 12 covered cells at episode end, 22 observations overall.
    assert result.summary["open_cell_observations"] == 22
    assert result.summary["covered_open_cells"] == 12
    assert metrics.redundant_exploration == pytest.approx(1 - 12 / 22)


def test_episode_collision_frequency_is_the_collisions_in_that_episode():
    scenario = Scenario(
        map=open_map(3),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 2}), scenario
    )

    result = run_episode(env, lambda observations: ["up"], seed=11)
    metrics = compute_episode_metrics(result)

    # Moving up from row 0 hits the map edge on both steps.
    assert result.summary["collisions"] == 2
    assert metrics.collision_frequency == 2


def test_multi_episode_summary_returns_mean_and_std_with_excluded_count():
    scenario = Scenario(
        map=open_map(3),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 2}), scenario
    )

    complete = run_episode(env, lambda observations: ["right"], seed=11)
    incomplete = run_episode(env, lambda observations: ["up"], seed=11)
    complete_metrics = compute_episode_metrics(complete)
    incomplete_metrics = compute_episode_metrics(incomplete)

    assert complete_metrics.survivor_detection_rate == 1.0
    assert complete_metrics.exploration_coverage == pytest.approx(3 / 9)
    assert complete_metrics.mission_efficiency == 2
    assert complete_metrics.redundant_exploration == pytest.approx(0.0)
    assert complete_metrics.collision_frequency == 0
    assert incomplete_metrics.survivor_detection_rate == 0.0
    assert incomplete_metrics.exploration_coverage == pytest.approx(1 / 9)
    assert incomplete_metrics.mission_efficiency is None
    assert incomplete_metrics.redundant_exploration == pytest.approx(2 / 3)
    assert incomplete_metrics.collision_frequency == 2

    summary = summarize_metrics([complete_metrics, incomplete_metrics])

    assert summary.episode_count == 2
    assert summary.excluded_episode_count == 1
    assert summary.survivor_detection_rate.mean == pytest.approx(0.5)
    assert summary.survivor_detection_rate.std == pytest.approx(0.5)
    assert summary.exploration_coverage.mean == pytest.approx(2 / 9)
    assert summary.exploration_coverage.std == pytest.approx(1 / 9)
    # Mission efficiency averages only the complete episode (2 steps).
    assert summary.mission_efficiency.mean == pytest.approx(2.0)
    assert summary.mission_efficiency.std == pytest.approx(0.0)
    assert summary.redundant_exploration.mean == pytest.approx(1 / 3)
    assert summary.redundant_exploration.std == pytest.approx(1 / 3)
    assert summary.collision_frequency.mean == pytest.approx(1.0)
    assert summary.collision_frequency.std == pytest.approx(1.0)
    assert summarize_episodes([complete, incomplete]) == summary


def test_survivor_found_on_last_allowed_step_is_a_complete_episode():
    scenario = Scenario(
        map=open_map(3),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 2}), scenario
    )

    complete = run_episode(env, lambda observations: ["right"], seed=11)
    incomplete = run_episode(env, lambda observations: ["stay"], seed=11)

    assert complete.steps == complete.summary["steps"] == 2
    assert complete.done is True
    assert complete.summary["found_count"] == 1
    complete_metrics = compute_episode_metrics(complete)
    assert complete_metrics.mission_efficiency == 2
    assert compute_episode_metrics(incomplete).mission_efficiency is None

    summary = summarize_episodes([complete, incomplete])

    # Finding the last survivor on the step limit still completes the mission;
    # only episodes ending without all survivors found are excluded.
    assert summary.excluded_episode_count == 1
    assert summary.mission_efficiency.mean == pytest.approx(2.0)
    assert summary.mission_efficiency.std == pytest.approx(0.0)
    assert summary.survivor_detection_rate.mean == pytest.approx(0.5)


def test_mission_efficiency_summary_averages_multiple_complete_episodes():
    config = load_config(overrides={"sensor_radius": 0, "step_limit": 3})
    one_step_env = ScenarioEnv(
        config,
        Scenario(
            map=open_map(3),
            drone_starts=[(0, 0)],
            survivor_cells=[(0, 1)],
        ),
    )
    two_step_env = ScenarioEnv(
        config,
        Scenario(
            map=open_map(3),
            drone_starts=[(0, 0)],
            survivor_cells=[(0, 2)],
        ),
    )
    incomplete_env = ScenarioEnv(
        config,
        Scenario(
            map=open_map(3),
            drone_starts=[(0, 0)],
            survivor_cells=[(0, 2)],
        ),
    )

    one_step = run_episode(one_step_env, lambda observations: ["right"], seed=1)
    two_step = run_episode(two_step_env, lambda observations: ["right"], seed=2)
    incomplete = run_episode(
        incomplete_env, lambda observations: ["stay"], seed=3
    )

    summary = summarize_episodes([one_step, two_step, incomplete])

    assert compute_episode_metrics(one_step).mission_efficiency == 1
    assert compute_episode_metrics(two_step).mission_efficiency == 2
    assert compute_episode_metrics(incomplete).mission_efficiency is None
    assert summary.excluded_episode_count == 1
    assert summary.mission_efficiency.mean == pytest.approx(1.5)
    assert summary.mission_efficiency.std == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("metrics", "expected"),
    [
        (
            EpisodeMetrics(
                survivor_detection_rate=1.0,
                exploration_coverage=0.5,
                mission_efficiency=1,
                redundant_exploration=0.25,
                collision_frequency=2,
            ),
            "Survivor detection rate: 1.000\n"
            "Exploration coverage: 0.500\n"
            "Mission efficiency: 1 step\n"
            "Redundant exploration: 0.250\n"
            "Collision frequency: 2.000",
        ),
        (
            EpisodeMetrics(
                survivor_detection_rate=0.0,
                exploration_coverage=0.46875,
                mission_efficiency=12,
                redundant_exploration=2 / 3,
                collision_frequency=0,
            ),
            "Survivor detection rate: 0.000\n"
            "Exploration coverage: 0.469\n"
            "Mission efficiency: 12 steps\n"
            "Redundant exploration: 0.667\n"
            "Collision frequency: 0.000",
        ),
        (
            EpisodeMetrics(
                survivor_detection_rate=0.5,
                exploration_coverage=0.25,
                mission_efficiency=None,
                redundant_exploration=0.0,
                collision_frequency=1,
            ),
            "Survivor detection rate: 0.500\n"
            "Exploration coverage: 0.250\n"
            "Mission efficiency: not completed (all survivors not found)\n"
            "Redundant exploration: 0.000\n"
            "Collision frequency: 1.000",
        ),
    ],
)
def test_format_metrics_renders_the_five_metrics(metrics, expected):
    assert format_metrics(metrics) == expected
