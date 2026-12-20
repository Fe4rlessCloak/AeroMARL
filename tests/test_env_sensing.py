import numpy as np
import pytest

from aeromarl import AeroMARLEnv, Scenario, load_config
from aeromarl.env import CELL_DRONE, CELL_OPEN, CELL_SURVIVOR, CELL_UNKNOWN, CELL_WALL
from support import open_map


def make_env(**overrides):
    return AeroMARLEnv(load_config(overrides=overrides))


def test_step_rewards_newly_covered_cells_once_across_drones():
    scenario = Scenario(
        map=open_map(9),
        drone_starts=[(0, 0), (0, 4)],
        survivor_cells=[(8, 8)],
    )
    env = make_env(sensor_radius=2)
    _, reset_info = env.reset(seed=0, scenario=scenario)

    assert reset_info["rewards"] == [0.0, 0.0]
    assert reset_info["covered_open_cells"] == 21

    observations, rewards, done, info = env.step(["down", "down"])

    # The two sensor windows overlap on column 2; the new row 3 is covered
    # once by the team, so seven new open cells add +0.7.
    assert info["covered_open_cells"] == 28
    assert env.covered[3].tolist() == [True] * 7 + [False] * 2
    assert rewards == pytest.approx([0.69, 0.69])
    assert info["rewards"] == pytest.approx([0.69, 0.69])
    assert info["reward"] == pytest.approx(0.69)
    assert done is False
    assert all(obs["position"] == pos for obs, pos in zip(observations, [(1, 0), (1, 4)]))


def test_walls_are_never_covered_and_sensor_sees_through_them():
    walls = open_map(7)
    walls[2, 4] = True
    scenario = Scenario(
        map=walls,
        drone_starts=[(2, 2)],
        survivor_cells=[(6, 6)],
    )
    env = make_env(sensor_radius=2)
    env.reset(seed=0, scenario=scenario)

    observations, rewards, done, info = env.step(["right"])

    assert not env.covered[2, 4]
    assert info["covered_open_cells"] == 29
    assert rewards == pytest.approx([0.49])
    sensor = observations[0]["sensor"]
    assert sensor[2, 3] == CELL_WALL
    assert sensor[2, 4] == CELL_OPEN  # cell behind the wall is still seen
    memory = observations[0]["memory"]
    assert memory[2, 4] == CELL_WALL
    assert memory[2, 5] == CELL_OPEN
    assert memory[2, 3] == CELL_OPEN
    assert memory[6, 6] == CELL_UNKNOWN
    assert done is False


def test_survivor_is_visible_in_the_sensor_snapshot_on_its_detection_step():
    scenario = Scenario(
        map=open_map(7),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 2)],
    )
    env = make_env(sensor_radius=1)
    reset_observations, reset_info = env.reset(seed=0, scenario=scenario)

    assert reset_info["found_count"] == 0
    assert not (reset_observations[0]["sensor"] == CELL_SURVIVOR).any()

    observations, rewards, done, info = env.step(["right"])

    assert env.found_survivors == {(0, 2)}
    assert info["found_survivors"] == [(0, 2)]
    assert info["found_count"] == 1
    assert info["covered_open_cells"] == 6
    assert rewards == pytest.approx([10.19])
    assert info["rewards"] == pytest.approx([10.19])
    assert done is True
    assert info["done"] is True
    # The newly found survivor is in this detection step's snapshot.
    assert observations[0]["sensor"][0, 2] == CELL_SURVIVOR
    with pytest.raises(RuntimeError):
        env.step(["stay"])


def test_survivor_in_two_windows_is_credited_once_to_the_whole_team():
    scenario = Scenario(
        map=open_map(7),
        drone_starts=[(0, 0), (0, 4)],
        survivor_cells=[(0, 2)],
    )
    env = make_env(sensor_radius=1)
    _, reset_info = env.reset(seed=0, scenario=scenario)
    assert reset_info["covered_open_cells"] == 10

    observations, rewards, done, info = env.step(["right", "left"])

    assert env.drone_positions == [(0, 1), (0, 3)]
    assert env.found_survivors == {(0, 2)}
    assert info["found_survivors"] == [(0, 2)]
    assert info["found_count"] == 1
    # Both windows newly cover column 2, but it is counted once.
    assert info["covered_open_cells"] == 12
    assert rewards == pytest.approx([10.19, 10.19])
    assert info["rewards"] == pytest.approx([10.19, 10.19])
    assert done is True
    assert info["done"] is True
    # Every drone whose window contains the newly found survivor sees it.
    assert observations[0]["sensor"][0, 2] == CELL_SURVIVOR
    assert observations[1]["sensor"][0, 0] == CELL_SURVIVOR


def test_found_survivor_disappears_from_detecting_drones_next_step():
    scenario = Scenario(
        map=open_map(7),
        drone_starts=[(0, 0), (0, 4)],
        survivor_cells=[(0, 2), (6, 6)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    observations, _, done, info = env.step(["right", "left"])

    assert done is False
    assert info["found_count"] == 1
    assert observations[0]["sensor"][0, 2] == CELL_SURVIVOR
    assert observations[1]["sensor"][0, 0] == CELL_SURVIVOR

    next_observations, _, next_done, next_info = env.step(["stay", "stay"])

    assert next_done is False
    assert next_info["found_count"] == 1
    assert next_observations[0]["sensor"][0, 2] == CELL_OPEN
    assert next_observations[1]["sensor"][0, 0] == CELL_OPEN
    assert all(
        not (obs["sensor"] == CELL_SURVIVOR).any() for obs in next_observations
    )


def test_survivor_cannot_be_found_or_rewarded_twice():
    scenario = Scenario(
        map=open_map(7),
        drone_starts=[(0, 0)],
        survivor_cells=[(0, 2), (6, 6)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    observations_1, rewards_1, done_1, info_1 = env.step(["right"])

    assert rewards_1 == pytest.approx([10.19])
    assert done_1 is False
    assert info_1["found_count"] == 1
    assert info_1["covered_open_cells"] == 6
    assert observations_1[0]["sensor"][0, 2] == CELL_SURVIVOR

    observations, rewards_2, done_2, info_2 = env.step(["right"])

    assert info_2["found_count"] == 1
    assert info_2["found_survivors"] == [(0, 2)]
    assert rewards_2 == pytest.approx([0.19])
    assert info_2["rewards"] == pytest.approx([0.19])
    assert done_2 is False
    assert info_2["covered_open_cells"] == 8
    assert observations[0]["sensor"][0, 1] == CELL_OPEN
    assert not (observations[0]["sensor"] == CELL_SURVIVOR).any()


def test_step_updates_each_drones_private_memory_only_from_its_own_window():
    walls = open_map(7)
    walls[2, 1] = True
    scenario = Scenario(
        map=walls,
        drone_starts=[(0, 0), (6, 6)],
        survivor_cells=[(4, 4)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    observations, rewards, done, info = env.step(["down", "up"])

    assert env.drone_positions == [(1, 0), (5, 6)]
    first_memory = env.memories[0]
    second_memory = env.memories[1]
    assert first_memory[2, 1] == CELL_WALL
    assert first_memory[2, 0] == CELL_OPEN
    assert first_memory[1, 0] == CELL_OPEN
    assert first_memory[4, 5] == CELL_UNKNOWN
    assert second_memory[2, 1] == CELL_UNKNOWN
    assert second_memory[4, 5] == CELL_OPEN
    assert second_memory[4, 6] == CELL_OPEN
    assert second_memory[1, 0] == CELL_UNKNOWN

    assert observations[0]["position"] == (1, 0)
    assert observations[0]["sensor"].shape == (3, 2)
    assert observations[0]["sensor"][2, 1] == CELL_WALL
    assert np.array_equal(observations[0]["memory"], first_memory)
    assert observations[1]["position"] == (5, 6)
    assert observations[1]["sensor"].shape == (3, 2)
    assert np.array_equal(observations[1]["memory"], second_memory)
    assert rewards == pytest.approx([0.29, 0.29])
    assert info["covered_open_cells"] == 11
    assert done is False
