from collections import deque

import numpy as np
import pytest

from aeromarl import (
    AeroMARLEnv,
    Config,
    Scenario,
    build_parser,
    config_from_args,
    load_config,
)
from aeromarl.env import CELL_DRONE, CELL_OPEN, CELL_SURVIVOR, CELL_UNKNOWN, CELL_WALL


def make_env(**overrides):
    return AeroMARLEnv(load_config(overrides=overrides))


def expected_window(position, radius, size):
    row, col = position
    return {
        (r, c)
        for r in range(max(0, row - radius), min(size, row + radius + 1))
        for c in range(max(0, col - radius), min(size, col + radius + 1))
    }


def connected_open_cells(walls):
    size = walls.shape[0]
    open_cells = {(r, c) for r in range(size) for c in range(size) if not walls[r, c]}
    if not open_cells:
        return open_cells
    start = next(iter(open_cells))
    seen = {start}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if (nr, nc) in open_cells and (nr, nc) not in seen:
                seen.add((nr, nc))
                queue.append((nr, nc))
    return seen


def test_reset_same_seed_reproduces_world():
    env = make_env()
    observations_1, info_1 = env.reset(1234)
    walls_1 = env.walls.copy()
    drones_1 = list(env.drone_positions)
    survivors_1 = set(env.survivors)
    covered_1 = env.covered.copy()
    memory_1 = [obs["memory"].copy() for obs in observations_1]
    sensor_1 = [obs["sensor"].copy() for obs in observations_1]

    observations_2, info_2 = env.reset(1234)

    assert np.array_equal(env.walls, walls_1)
    assert env.drone_positions == drones_1
    assert set(env.survivors) == survivors_1
    assert np.array_equal(env.covered, covered_1)
    assert info_1["survivors"] == info_2["survivors"]
    for obs, memory, sensor in zip(observations_2, memory_1, sensor_1):
        assert np.array_equal(obs["memory"], memory)
        assert np.array_equal(obs["sensor"], sensor)


@pytest.mark.parametrize("seed", [0, 3, 7, 21])
def test_generated_maps_are_connected(seed):
    env = make_env()
    env.reset(seed)

    reachable = connected_open_cells(env.walls)

    assert len(reachable) == int((~env.walls).sum())


def test_generated_wall_count_is_near_configured_density():
    size = 16
    density = 0.15
    target = round(density * size * size)
    env = make_env(size=size, wall_density=density)
    env.reset(42)

    wall_count = int(env.walls.sum())

    assert target <= wall_count <= target + 9


def test_zero_wall_density_produces_empty_map():
    env = make_env(size=8, wall_density=0.0)
    env.reset(5)

    assert not env.walls.any()


def test_placement_rules_hold_for_generated_worlds():
    config = load_config()
    env = AeroMARLEnv(config)
    for seed in range(5):
        env.reset(seed)
        open_cells = {
            (r, c)
            for r in range(env.size)
            for c in range(env.size)
            if not env.walls[r, c]
        }
        assert len(env.drone_positions) == config.drones
        assert len(set(env.drone_positions)) == config.drones
        assert set(env.drone_positions) <= open_cells
        assert len(env.survivors) == config.survivors
        assert len(set(env.survivors)) == config.survivors
        assert set(env.survivors) <= open_cells
        windows = set()
        for position in env.drone_positions:
            windows |= expected_window(position, config.sensor_radius, env.size)
        assert not (set(env.survivors) & windows)


def test_reset_uses_explicit_scenario_instead_of_random_generation():
    scenario = Scenario(
        map=[
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        drone_starts=[(2, 2), (4, 0)],
        survivor_cells=[(0, 0)],
    )
    env = make_env(
        size=16, drones=3, survivors=3, sensor_radius=1, seed=99
    )

    observations, info = env.reset(seed=123, scenario=scenario)

    assert env.size == 5
    assert env.walls.tolist() == [
        [False, False, True, False, False],
        [False, False, False, False, False],
        [False, False, False, False, True],
        [False, False, False, False, False],
        [False, False, False, False, False],
    ]
    assert env.drone_positions == [(2, 2), (4, 0)]
    assert env.survivors == {(0, 0)}
    assert len(observations) == 2
    assert info["drone_positions"] == [(2, 2), (4, 0)]
    assert info["total_survivors"] == 1
    assert info["seed"] == 123


def test_reset_accepts_scenario_mapping():
    scenario = {
        "map": np.zeros((7, 7), dtype=bool),
        "drone_starts": [(3, 3)],
        "survivor_cells": [(0, 0)],
    }
    env = make_env(sensor_radius=1)

    env.reset(scenario=scenario)

    assert env.size == 7
    assert env.drone_positions == [(3, 3)]
    assert env.survivors == {(0, 0)}


def test_explicit_scenario_rejects_survivor_in_starting_sensor_window():
    scenario = Scenario(
        map=np.zeros((7, 7), dtype=bool),
        drone_starts=[(3, 3)],
        survivor_cells=[(1, 1)],
    )
    env = make_env(sensor_radius=3)

    with pytest.raises(ValueError):
        env.reset(scenario=scenario)


def test_explicit_scenario_rejects_invalid_positions():
    base_map = np.zeros((5, 5), dtype=bool)
    env = make_env(sensor_radius=1)

    with pytest.raises(ValueError):
        env.reset(
            scenario=Scenario(
                map=base_map, drone_starts=[(0, 0), (0, 0)], survivor_cells=[]
            )
        )
    with pytest.raises(ValueError):
        env.reset(
            scenario=Scenario(
                map=base_map, drone_starts=[(-1, 0)], survivor_cells=[]
            )
        )
    wall_map = base_map.copy()
    wall_map[2, 2] = True
    with pytest.raises(ValueError):
        env.reset(
            scenario=Scenario(
                map=wall_map, drone_starts=[(2, 2)], survivor_cells=[]
            )
        )


def test_observations_expose_position_clipped_sensor_and_private_memory():
    walls = [[0, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    scenario = Scenario(
        map=walls,
        drone_starts=[(0, 0)],
        survivor_cells=[(4, 4)],
    )
    env = make_env(sensor_radius=1)
    observations, info = env.reset(scenario=scenario)

    obs = observations[0]
    assert obs["position"] == (0, 0)
    assert obs["sensor"].shape == (2, 2)
    assert obs["sensor"].tolist() == [
        [CELL_OPEN, CELL_WALL],
        [CELL_OPEN, CELL_OPEN],
    ]
    assert obs["memory"].shape == (5, 5)
    assert obs["memory"][0, 0] == CELL_OPEN
    assert obs["memory"][0, 1] == CELL_WALL
    assert obs["memory"][1, 1] == CELL_OPEN
    assert obs["memory"][4, 4] == CELL_UNKNOWN
    assert info["covered"][0, 1] == False  # wall is never covered


def test_sensor_window_has_full_inner_size_and_sees_through_walls():
    walls = np.zeros((9, 9), dtype=bool)
    walls[4, 5] = True
    scenario = Scenario(
        map=walls,
        drone_starts=[(4, 4)],
        survivor_cells=[(0, 0)],
    )
    env = make_env(sensor_radius=2)
    observations, _ = env.reset(scenario=scenario)

    sensor = observations[0]["sensor"]
    assert sensor.shape == (5, 5)
    assert sensor[2, 3] == CELL_WALL
    assert sensor[2, 4] == CELL_OPEN  # cell behind the wall is still seen


def test_observation_marks_other_drones_in_sensor_snapshot():
    scenario = Scenario(
        map=np.zeros((7, 7), dtype=bool),
        drone_starts=[(3, 3), (3, 4)],
        survivor_cells=[(0, 0)],
    )
    env = make_env(sensor_radius=1)
    observations, _ = env.reset(scenario=scenario)

    assert observations[0]["sensor"][1, 2] == CELL_DRONE
    assert observations[1]["sensor"][1, 0] == CELL_DRONE


def test_private_memory_is_isolated_per_drone():
    scenario = Scenario(
        map=[
            [0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        drone_starts=[(0, 0), (8, 8)],
        survivor_cells=[(4, 4)],
    )
    env = make_env(sensor_radius=1)
    observations, _ = env.reset(scenario=scenario)

    first, second = observations[0]["memory"], observations[1]["memory"]
    assert first[0, 1] == CELL_WALL
    assert second[0, 1] == CELL_UNKNOWN
    assert second[8, 8] == CELL_OPEN
    assert first[8, 8] == CELL_UNKNOWN
    assert first is not second
    first[8, 8] = CELL_WALL
    assert env.memories[0][8, 8] == CELL_UNKNOWN


def test_reset_applies_starting_sensor_windows_without_reward():
    scenario = Scenario(
        map=[
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ],
        drone_starts=[(0, 0), (6, 6)],
        survivor_cells=[(3, 3)],
    )
    env = make_env(sensor_radius=1)
    observations, info = env.reset(scenario=scenario)

    expected_covered = set()
    expected_open_observations = 0
    for position in env.drone_positions:
        for row, col in expected_window(position, 1, 7):
            if not env.walls[row, col]:
                expected_covered.add((row, col))
                expected_open_observations += 1
    covered_cells = {
        (r, c)
        for r in range(7)
        for c in range(7)
        if env.covered[r, c]
    }
    assert covered_cells == expected_covered
    assert not (env.covered & env.walls).any()
    assert info["covered_open_cells"] == len(expected_covered)
    assert info["open_cell_observations"] == expected_open_observations
    assert info["rewards"] == [0.0, 0.0]
    assert info["reward"] == 0.0
    assert info["steps"] == 0
    assert info["collisions"] == 0
    assert info["done"] is False
    assert info["found_count"] == 0
    assert all(
        obs["memory"][obs["position"]] == CELL_OPEN for obs in observations
    )


def test_reset_with_zero_survivors_is_done_with_zero_reward():
    scenario = Scenario(
        map=np.zeros((4, 4), dtype=bool),
        drone_starts=[(0, 0), (3, 3)],
        survivor_cells=[],
    )
    env = make_env(sensor_radius=1)

    _, info = env.reset(seed=5, scenario=scenario)

    assert env.done is True
    assert info["done"] is True
    assert info["steps"] == 0
    assert info["total_survivors"] == 0
    assert info["found_count"] == 0
    assert info["rewards"] == [0.0, 0.0]
    assert info["reward"] == 0.0


def test_reset_generated_world_with_zero_survivors_is_done():
    env = make_env(size=6, survivors=0, sensor_radius=1)

    _, info = env.reset(seed=3)

    assert env.survivors == set()
    assert env.done is True
    assert info["done"] is True
    assert info["rewards"] == [0.0, 0.0, 0.0]


def test_config_overrides_control_world_construction():
    args = build_parser().parse_args(
        [
            "--size",
            "10",
            "--wall-density",
            "0.1",
            "--drones",
            "2",
            "--survivors",
            "1",
            "--sensor-radius",
            "2",
            "--steps",
            "50",
            "--seed",
            "7",
        ]
    )
    env = AeroMARLEnv(config_from_args(args))

    observations, info = env.reset(seed=env.config.seed)

    assert env.size == 10
    assert len(env.drone_positions) == 2
    assert len(env.survivors) == 1
    assert env.sensor_radius == 2
    assert info["step_limit"] == 50
    assert info["seed"] == 7
    assert 10 <= int(env.walls.sum()) <= 19
    for obs in observations:
        assert obs["sensor"].shape[0] <= 5
        assert obs["sensor"].shape[1] <= 5


def test_reset_without_seed_or_scenario_raises():
    with pytest.raises(ValueError):
        make_env().reset()


def test_reset_info_exposes_ground_truth_and_counts():
    env = make_env(sensor_radius=1)
    scenario = Scenario(
        map=[
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ],
        drone_starts=[(2, 2)],
        survivor_cells=[(0, 0), (4, 4)],
    )
    _, info = env.reset(seed=8, scenario=scenario)

    assert np.array_equal(info["walls"], env.walls)
    assert np.array_equal(info["covered"], env.covered)
    assert info["drone_positions"] == [(2, 2)]
    assert info["survivors"] == [(0, 0), (4, 4)]
    assert info["found_survivors"] == []
    assert info["total_survivors"] == 2
    assert info["total_open_cells"] == 24
    assert info["coverage"] == pytest.approx(info["covered_open_cells"] / 24)
    assert info["step_limit"] == 200
    assert info["size"] == 5
    assert info["seed"] == 8
