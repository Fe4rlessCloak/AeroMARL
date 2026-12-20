import numpy as np

from aeromarl import EpisodeResult, Scenario, load_config, run_episode
from support import ScenarioEnv, open_map


def test_run_episode_records_transitions_rewards_and_summary():
    scenario = Scenario(
        map=open_map(5),
        drone_starts=[(0, 0), (4, 4)],
        survivor_cells=[(2, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 1, "step_limit": 3}), scenario
    )

    result = run_episode(env, lambda observations: ["stay"] * len(observations), seed=7)

    assert isinstance(result, EpisodeResult)
    assert result.seed == 7
    assert len(result.initial_observations) == 2
    assert result.initial_info["steps"] == 0
    assert result.initial_info["rewards"] == [0.0, 0.0]
    assert len(result.transitions) == 3
    assert result.steps == 3
    assert result.done is True
    assert result.summary["done"] is True
    assert result.summary["steps"] == 3
    assert result.summary["found_count"] == 0
    assert result.summary["total_survivors"] == 1

    expected_total = 0.0
    previous_positions = [(0, 0), (4, 4)]
    for step_index, transition in enumerate(result.transitions):
        assert transition.actions == ["stay", "stay"]
        assert [obs["position"] for obs in transition.observations] == previous_positions
        assert [obs["position"] for obs in transition.next_observations] == previous_positions
        assert len(transition.rewards) == 2
        assert transition.rewards[0] == transition.rewards[1]
        expected_total += transition.rewards[0]
        assert transition.info["steps"] == step_index + 1
        assert transition.info["walls"].shape == (5, 5)
        assert transition.info["covered"].shape == (5, 5)
        assert transition.done is (step_index == 2)

    assert result.total_rewards == [expected_total, expected_total]
    assert result.rewards == [expected_total, expected_total]
    assert result.summary["total_rewards"] == [expected_total, expected_total]
    assert result.final_info["steps"] == 3
    assert result.final_info["collisions"] == 0


def test_run_episode_with_zero_survivors_returns_no_transitions():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(0, 0), (3, 3)],
        survivor_cells=[],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 1, "step_limit": 5}), scenario
    )
    calls = []

    def policy(observations):
        calls.append(observations)
        return ["stay"] * len(observations)

    result = run_episode(env, policy, seed=3)

    assert calls == []
    assert result.transitions == []
    assert result.steps == 0
    assert result.total_rewards == [0.0, 0.0]
    assert result.summary["total_survivors"] == 0
    assert result.summary["done"] is True
    assert result.initial_info["done"] is True


def test_policy_in_place_mutation_does_not_corrupt_recorded_history():
    scenario = Scenario(
        map=open_map(5),
        drone_starts=[(0, 0)],
        survivor_cells=[(4, 4)],
    )
    config = load_config(overrides={"sensor_radius": 1, "step_limit": 2})

    def stay_policy(observations):
        return ["stay"] * len(observations)

    def mutating_policy(observations):
        count = len(observations)
        for observation in observations:
            observation["position"] = (-1, -1)
            observation["sensor"][:] = 99
            observation["memory"].fill(-99)
            observation["injected"] = True
        observations.append({"position": (9, 9), "sensor": np.full((1, 1), 99)})
        observations.clear()
        return ["stay"] * count

    clean = run_episode(ScenarioEnv(config, scenario), stay_policy, seed=4)
    mutated = run_episode(ScenarioEnv(config, scenario), mutating_policy, seed=4)

    assert mutated == clean
    assert mutated.initial_observations[0]["position"] == (0, 0)
    assert mutated.initial_observations[0]["sensor"][1, 1] == 0
    assert mutated.initial_observations[0]["memory"][4, 4] == -1
    assert "injected" not in mutated.initial_observations[0]
    for transition in mutated.transitions:
        assert transition.observations[0]["sensor"][1, 1] == 0
        assert transition.next_observations[0]["memory"][0, 0] == 0
    assert mutated.initial_info["walls"].shape == (5, 5)
    assert mutated.summary["walls"] is not mutated.final_info["walls"]


def test_run_episode_stops_as_soon_as_the_done_flag_is_set():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 1)],
    )
    env = ScenarioEnv(load_config(overrides={"sensor_radius": 0, "step_limit": 10}), scenario)
    seen_positions = []

    def policy(observations):
        seen_positions.append(observations[0]["position"])
        return ["right"]

    result = run_episode(env, policy, seed=3)

    assert seen_positions == [(0, 0)]
    assert len(result.transitions) == 1
    assert result.transitions[0].done is True
    assert result.summary["found_count"] == 1
    assert result.summary["steps"] == 1
    assert result.steps == 1
    assert result.done is True
