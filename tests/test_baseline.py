import numpy as np
import pytest

from aeromarl import (
    AeroMARLEnv,
    BaselineExplorer,
    DRONE_ACTIONS,
    Scenario,
    load_config,
    planned_frontier_path,
    run_episode,
)
from support import ScenarioEnv


def make_env(**overrides):
    settings = {
        "size": 8,
        "drones": 3,
        "survivors": 2,
        "sensor_radius": 1,
        "step_limit": 40,
    }
    settings.update(overrides)
    return AeroMARLEnv(load_config(overrides=settings))


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_baseline_produces_legal_actions_for_every_drone_and_terminates(seed):
    env = make_env()
    baseline = BaselineExplorer()

    result = run_episode(env, baseline, seed=seed)

    assert result.transitions
    for transition in result.transitions:
        assert len(transition.actions) == env.config.drones
        assert all(action in DRONE_ACTIONS for action in transition.actions)
        positions = [obs["position"] for obs in transition.next_observations]
        assert len(set(positions)) == len(positions)
    assert result.done is True
    assert result.steps <= env.config.step_limit
    assert result.steps == len(result.transitions)
    assert result.summary["steps"] == len(result.transitions)


def test_baseline_episode_is_reproducible_for_the_same_settings_and_seed():
    env = make_env()
    first = run_episode(env, BaselineExplorer(), seed=11)
    second = run_episode(make_env(), BaselineExplorer(), seed=11)

    assert first == second
    assert any(
        action != "stay"
        for transition in first.transitions
        for action in transition.actions
    )


def memory_grid(size):
    return np.full((size, size), -1, dtype=np.int8)


WALL = 1
OPEN = 0
UNKNOWN = -1


def observation(position, memory):
    return {
        "position": position,
        "sensor": np.zeros((3, 3), dtype=np.int8),
        "memory": np.asarray(memory, dtype=np.int8),
    }


def test_baseline_action_for_a_drone_uses_only_that_drones_own_observation():
    first_memory = np.full((5, 5), WALL, dtype=np.int8)
    first_memory[2, 2] = OPEN
    first_memory[2, 3] = OPEN
    first_memory[0, 3] = UNKNOWN
    first_observation = observation((2, 2), first_memory)

    second_memory = np.full((5, 5), WALL, dtype=np.int8)
    second_memory[4, 4] = OPEN
    second_memory[3, 4] = OPEN
    second_memory[0, 0] = UNKNOWN
    second_observation = observation((4, 4), second_memory)

    baseline = BaselineExplorer()
    alone_first = baseline([first_observation])[0]
    alone_second = baseline([second_observation])[0]

    assert baseline([first_observation, second_observation]) == [
        alone_first,
        alone_second,
    ]
    forged_second = observation((0, 0), np.full((5, 5), UNKNOWN, dtype=np.int8))
    assert baseline([first_observation, forged_second])[0] == alone_first


def known_walls(size):
    return np.full((size, size), WALL, dtype=np.int8)


def test_baseline_follows_the_shortest_known_path_to_the_nearest_frontier():
    memory = known_walls(5)
    for cell in [
        (2, 2),
        (2, 1),
        (2, 0),
        (1, 0),
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
    ]:
        memory[cell] = OPEN
    memory[0, 4] = UNKNOWN  # frontier is (0, 3), reachable only via the detour

    baseline = BaselineExplorer()

    assert baseline([observation((2, 2), memory)]) == ["left"]


def test_baseline_breaks_frontier_ties_by_row_major_cell_index():
    row_tie_memory = known_walls(5)
    for cell in [(2, 2), (1, 2), (0, 2), (2, 3), (2, 4)]:
        row_tie_memory[cell] = OPEN
    row_tie_memory[0, 3] = UNKNOWN  # frontier (0, 2), distance 2
    row_tie_memory[1, 4] = UNKNOWN  # frontier (2, 4), distance 2

    column_tie_memory = known_walls(5)
    for cell in [(2, 2), (2, 1), (2, 0), (2, 3), (2, 4)]:
        column_tie_memory[cell] = OPEN
    column_tie_memory[1, 0] = UNKNOWN  # frontier (2, 0), distance 2
    column_tie_memory[1, 4] = UNKNOWN  # frontier (2, 4), distance 2

    baseline = BaselineExplorer()

    assert baseline([observation((2, 2), row_tie_memory)]) == ["up"]
    assert baseline([observation((2, 2), column_tie_memory)]) == ["left"]


def test_baseline_stays_when_no_frontier_exists():
    all_known_open = np.full((5, 5), OPEN, dtype=np.int8)
    isolated_known_cell = known_walls(5)
    isolated_known_cell[2, 2] = OPEN
    baseline = BaselineExplorer()

    assert baseline([observation((2, 2), all_known_open)]) == ["stay"]
    assert baseline([observation((2, 2), isolated_known_cell)]) == ["stay"]


def test_baseline_calls_through_runner_follow_frontier_and_stay_without_one():
    frontier_scenario = Scenario(
        map=np.zeros((5, 5), dtype=bool),
        drone_starts=[(2, 2)],
        survivor_cells=[(0, 0)],
    )
    frontier_env = ScenarioEnv(
        load_config(
            overrides={
                "drones": 1,
                "survivors": 1,
                "sensor_radius": 1,
                "step_limit": 1,
            }
        ),
        frontier_scenario,
    )
    frontier_result = run_episode(frontier_env, BaselineExplorer(), seed=0)
    assert frontier_result.actions == [["up"]]
    assert frontier_result.transitions[0].next_observations[0]["position"] == (1, 2)

    # The drone is sealed in a known 1x1 room with no frontier, while the
    # survivor waits in another part of the map: the baseline stays each step.
    known_map = np.zeros((4, 4), dtype=bool)
    known_map[0, 1] = True
    known_map[1, 0] = True
    known_map[1, 1] = True
    known_scenario = Scenario(
        map=known_map,
        drone_starts=[(0, 0)],
        survivor_cells=[(3, 3)],
    )
    known_env = ScenarioEnv(
        load_config(
            overrides={
                "drones": 1,
                "survivors": 1,
                "sensor_radius": 1,
                "step_limit": 2,
            }
        ),
        known_scenario,
    )
    known_result = run_episode(known_env, BaselineExplorer(), seed=0)
    assert known_result.actions == [["stay"], ["stay"]]
    assert all(
        transition.next_observations[0]["position"] == (0, 0)
        for transition in known_result.transitions
    )


def test_baseline_stays_when_only_frontier_is_its_current_cell():
    memory = np.full((3, 3), WALL, dtype=np.int8)
    memory[1, 1] = OPEN  # its unknown neighbours make (1, 1) a frontier
    baseline = BaselineExplorer()

    assert baseline([observation((1, 1), memory)]) == ["stay"]

    # With a 1x1 sensor (radius 0) the drone only ever knows its current cell,
    # so that cell is the only frontier and there is no first step to take.
    scenario = Scenario(
        map=np.zeros((3, 3), dtype=bool),
        drone_starts=[(0, 0)],
        survivor_cells=[(2, 2)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 1}), scenario
    )
    result = run_episode(env, baseline, seed=0)
    assert result.actions == [["stay"]]


def test_baseline_episode_with_zero_survivors_ends_at_reset():
    zero_survivor_scenario = Scenario(
        map=np.zeros((4, 4), dtype=bool),
        drone_starts=[(0, 0)],
        survivor_cells=[],
    )
    env = ScenarioEnv(
        load_config(
            overrides={
                "drones": 1,
                "survivors": 0,
                "sensor_radius": 1,
                "step_limit": 5,
            }
        ),
        zero_survivor_scenario,
    )

    result = run_episode(env, BaselineExplorer(), seed=0)

    assert result.transitions == []
    assert result.steps == 0
    assert result.done is True
    assert result.total_rewards == [0.0]


def test_baseline_stays_after_a_collision_and_replans_from_its_position_next_step():
    scenario = Scenario(
        map=np.zeros((5, 5), dtype=bool),
        drone_starts=[(0, 0), (0, 1)],
        survivor_cells=[(4, 4)],
    )
    env = ScenarioEnv(
        load_config(
            overrides={
                "drones": 2,
                "survivors": 1,
                "sensor_radius": 1,
                "step_limit": 2,
            }
        ),
        scenario,
    )

    result = run_episode(env, BaselineExplorer(), seed=0)

    assert len(result.transitions) == 2
    first, second = result.transitions
    assert first.actions == ["right", "right"]
    assert first.info["drone_collisions"] == [1, 0]
    assert first.info["drone_positions"] == [(0, 0), (0, 2)]
    assert first.done is False
    # Next step the collided drone re-plans from (0, 0) and its move succeeds
    # because the other drone has moved on.
    assert second.actions == ["right", "right"]
    assert second.info["drone_collisions"] == [1, 0]
    assert second.info["drone_positions"] == [(0, 1), (0, 3)]
    assert second.done is True


def test_baseline_planned_path_follows_the_shortest_known_path_to_nearest_frontier():
    memory = known_walls(5)
    for cell in [
        (2, 2),
        (2, 1),
        (2, 0),
        (1, 0),
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
    ]:
        memory[cell] = OPEN
    memory[0, 4] = UNKNOWN  # frontier is (0, 3), reachable only via the detour

    path = planned_frontier_path(observation((2, 2), memory))

    assert path == [
        (2, 2),
        (2, 1),
        (2, 0),
        (1, 0),
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
    ]
    assert BaselineExplorer()([observation((2, 2), memory)]) == ["left"]


def test_baseline_planned_path_breaks_frontier_ties_by_row_major_cell_index():
    row_tie_memory = known_walls(5)
    for cell in [(2, 2), (1, 2), (0, 2), (2, 3), (2, 4)]:
        row_tie_memory[cell] = OPEN
    row_tie_memory[0, 3] = UNKNOWN  # frontier (0, 2), distance 2
    row_tie_memory[1, 4] = UNKNOWN  # frontier (2, 4), distance 2

    column_tie_memory = known_walls(5)
    for cell in [(2, 2), (2, 1), (2, 0), (2, 3), (2, 4)]:
        column_tie_memory[cell] = OPEN
    column_tie_memory[1, 0] = UNKNOWN  # frontier (2, 0), distance 2
    column_tie_memory[1, 4] = UNKNOWN  # frontier (2, 4), distance 2

    baseline = BaselineExplorer()
    row_observation = observation((2, 2), row_tie_memory)
    column_observation = observation((2, 2), column_tie_memory)

    assert planned_frontier_path(row_observation) == [(2, 2), (1, 2), (0, 2)]
    assert planned_frontier_path(column_observation) == [
        (2, 2),
        (2, 1),
        (2, 0),
    ]
    assert baseline([row_observation]) == ["up"]
    assert baseline([column_observation]) == ["left"]


def test_baseline_planned_path_is_empty_without_a_reachable_frontier():
    all_known_open = np.full((5, 5), OPEN, dtype=np.int8)

    unreachable_memory = known_walls(5)
    unreachable_memory[2, 2] = OPEN
    unreachable_memory[0, 0] = OPEN  # frontier next to unknown (0, 1), but walled off
    unreachable_memory[0, 1] = UNKNOWN

    baseline = BaselineExplorer()

    assert planned_frontier_path(observation((2, 2), all_known_open)) == []
    assert baseline([observation((2, 2), all_known_open)]) == ["stay"]
    assert planned_frontier_path(observation((2, 2), unreachable_memory)) == []
    assert baseline([observation((2, 2), unreachable_memory)]) == ["stay"]


def test_baseline_planned_path_is_just_current_cell_for_zero_length_frontier():
    memory = np.full((3, 3), UNKNOWN, dtype=np.int8)
    memory[1, 1] = OPEN  # its unknown neighbours make (1, 1) a zero-length frontier
    cell_observation = observation((1, 1), memory)

    assert planned_frontier_path(cell_observation) == [(1, 1)]
    assert BaselineExplorer()([cell_observation]) == ["stay"]


def test_baseline_planned_path_matches_actions_and_updates_every_step():
    result = run_episode(make_env(), BaselineExplorer(), seed=0)
    frame_observations = [
        result.initial_observations,
        *(transition.next_observations for transition in result.transitions),
    ]
    plan_frames = [
        [planned_frontier_path(obs) for obs in observations]
        for observations in frame_observations
    ]

    for transition, frame_plans in zip(result.transitions, plan_frames):
        for observation_item, path, action in zip(
            transition.observations, frame_plans, transition.actions
        ):
            start = tuple(observation_item["position"])
            memory = observation_item["memory"]
            if action == "stay":
                assert path in ([], [start])
                continue
            assert len(path) >= 2
            assert path[0] == start
            assert memory[path[1]] == OPEN
            delta = (path[1][0] - start[0], path[1][1] - start[1])
            expected_action = {
                (-1, 0): "up",
                (1, 0): "down",
                (0, -1): "left",
                (0, 1): "right",
            }[delta]
            assert action == expected_action

    # Re-planning after observations changes at least one drone's path.
    assert any(
        before != after
        for before_frame, after_frame in zip(plan_frames, plan_frames[1:])
        for before, after in zip(before_frame, after_frame)
    )
