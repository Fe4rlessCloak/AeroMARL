import numpy as np
import pytest

from aeromarl import AeroMARLEnv, Scenario, load_config
from support import open_map


def make_env(**overrides):
    rewards = {"new_coverage": 0.0, "survivor": 0.0}
    rewards.update(overrides.pop("rewards", {}))
    return AeroMARLEnv(load_config(overrides={**overrides, "rewards": rewards}))


def test_env_snapshot_and_restore_replays_from_snapshot_state():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(0, 0)],
        survivor_cells=[(3, 3)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=7, scenario=scenario)

    snapshot = env.snapshot()
    start_positions = list(env.drone_positions)
    start_covered = env.covered.copy()
    start_memories = [memory.copy() for memory in env.memories]
    first_observations, first_rewards, _, first_info = env.step(["down"])
    assert env.drone_positions == [(1, 0)]
    assert env.steps == 1

    env.restore(snapshot)

    assert env.drone_positions == start_positions
    assert env.steps == 0
    assert env.collisions == 0
    assert env.drone_collisions == [0]
    assert env.found_survivors == set()
    assert env.done is False
    assert env.seed == 7
    assert np.array_equal(env.covered, start_covered)
    for memory, expected in zip(env.memories, start_memories):
        assert np.array_equal(memory, expected)

    # The snapshot is not aliased to live state: a second restore after
    # stepping again returns to the same state and replay is identical.
    replay_observations, replay_rewards, _, replay_info = env.step(["down"])
    env.restore(snapshot)
    assert env.steps == 0
    assert np.array_equal(replay_observations[0]["memory"], first_observations[0]["memory"])
    assert np.array_equal(replay_observations[0]["sensor"], first_observations[0]["sensor"])
    assert replay_rewards == pytest.approx(first_rewards)
    assert replay_info["steps"] == first_info["steps"] == 1
    assert replay_info["covered_open_cells"] == first_info["covered_open_cells"]


def test_env_restore_rejects_non_snapshot_values():
    env = make_env(sensor_radius=1)
    env.reset(seed=7, scenario=Scenario(
        map=open_map(3), drone_starts=[(0, 0)], survivor_cells=[(2, 2)]
    ))

    with pytest.raises(TypeError):
        env.restore({"steps": 99})


def test_step_moves_drones_advances_clock_and_pays_step_cost():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(0, 0)],
        survivor_cells=[(3, 3)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    observations, rewards, done, info = env.step(["down"])

    assert env.drone_positions == [(1, 0)]
    assert observations[0]["position"] == (1, 0)
    assert rewards == pytest.approx([-0.01])
    assert info["rewards"] == pytest.approx([-0.01])
    assert info["reward"] == pytest.approx(-0.01)
    assert info["steps"] == 1
    assert info["collisions"] == 0
    assert info["done"] is False
    assert done is False


def test_wall_and_off_map_moves_are_cancelled_and_record_collisions():
    walls = [
        [0, 0, 0],
        [0, 1, 0],
        [0, 0, 0],
    ]
    scenario = Scenario(
        map=walls,
        drone_starts=[(0, 1), (1, 0)],
        survivor_cells=[(2, 2)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    observations, rewards, done, info = env.step(["up", "right"])

    assert env.drone_positions == [(0, 1), (1, 0)]
    assert observations[0]["position"] == (0, 1)
    assert observations[1]["position"] == (1, 0)
    assert info["collisions"] == 2
    assert info["drone_collisions"] == [1, 1]
    assert rewards == pytest.approx([-1.01, -1.01])
    assert info["rewards"] == pytest.approx([-1.01, -1.01])
    assert done is False


def test_move_into_cell_occupied_at_start_is_cancelled_even_if_it_empties():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(1, 1), (1, 2)],
        survivor_cells=[(3, 0)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    _, rewards, _, info = env.step(["right", "right"])

    assert env.drone_positions == [(1, 1), (1, 3)]
    assert info["collisions"] == 1
    assert info["drone_collisions"] == [1, 0]
    assert rewards == pytest.approx([-0.51, -0.51])


def test_drones_moving_into_each_others_start_cells_both_collide():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(1, 1), (1, 2)],
        survivor_cells=[(3, 0)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    _, rewards, _, info = env.step(["right", "left"])

    assert env.drone_positions == [(1, 1), (1, 2)]
    assert info["collisions"] == 2
    assert info["drone_collisions"] == [1, 1]
    assert rewards == pytest.approx([-1.01, -1.01])


def test_drones_targeting_same_empty_cell_all_stay_and_each_collide():
    scenario = Scenario(
        map=open_map(5),
        drone_starts=[(1, 2), (3, 2), (2, 1), (0, 0)],
        survivor_cells=[(4, 4)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    _, rewards, _, info = env.step(["down", "up", "right", "right"])

    assert env.drone_positions == [(1, 2), (3, 2), (2, 1), (0, 1)]
    assert len(set(env.drone_positions)) == len(env.drone_positions)
    assert info["collisions"] == 3
    assert info["drone_collisions"] == [1, 1, 1, 0]
    assert rewards == pytest.approx([-1.51] * 4)


def test_staying_is_legal_and_never_records_a_collision():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(1, 1), (1, 2)],
        survivor_cells=[(3, 0)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    _, rewards, _, info = env.step(["stay", "right"])

    assert env.drone_positions == [(1, 1), (1, 3)]
    assert info["collisions"] == 0
    assert info["drone_collisions"] == [0, 0]
    assert rewards == pytest.approx([-0.01, -0.01])


def test_staying_still_collides_only_the_drone_that_targets_it():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(1, 1), (1, 2)],
        survivor_cells=[(3, 0)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    _, rewards, _, info = env.step(["stay", "left"])

    assert env.drone_positions == [(1, 1), (1, 2)]
    assert info["collisions"] == 1
    assert info["drone_collisions"] == [0, 1]
    assert rewards == pytest.approx([-0.51, -0.51])


@pytest.mark.parametrize(
    "actions",
    [
        ["up"],
        ["up", "jump"],
        ["up", 0],
        [None, "stay"],
        "up",
        {"drone_0": "up", "drone_1": "stay"},
        None,
    ],
)
def test_invalid_action_input_is_rejected_without_changing_state(actions):
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(1, 1), (1, 2)],
        survivor_cells=[(3, 0)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    with pytest.raises(ValueError):
        env.step(actions)

    assert env.drone_positions == [(1, 1), (1, 2)]
    assert env.steps == 0
    assert env.collisions == 0
    assert env.done is False


def test_episode_ends_when_step_limit_is_reached():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(0, 0)],
        survivor_cells=[(3, 3)],
    )
    env = make_env(sensor_radius=1, step_limit=3)
    env.reset(seed=0, scenario=scenario)

    for expected_step in (1, 2):
        _, _, done, info = env.step(["stay"])
        assert done is False
        assert info["done"] is False
        assert info["steps"] == expected_step

    _, rewards, done, info = env.step(["stay"])

    assert done is True
    assert info["done"] is True
    assert info["steps"] == 3
    assert info["steps"] == info["step_limit"]
    assert rewards == pytest.approx([-0.01])
    with pytest.raises(RuntimeError):
        env.step(["stay"])


def test_collisions_and_rewards_accumulate_across_steps():
    scenario = Scenario(
        map=open_map(4),
        drone_starts=[(0, 0), (2, 2)],
        survivor_cells=[(0, 3)],
    )
    env = make_env(sensor_radius=1)
    env.reset(seed=0, scenario=scenario)

    _, rewards_1, _, info_1 = env.step(["up", "left"])
    _, rewards_2, _, info_2 = env.step(["right", "stay"])

    assert info_1["collisions"] == 1
    assert info_1["drone_collisions"] == [1, 0]
    assert info_1["steps"] == 1
    assert rewards_1 == pytest.approx([-0.51, -0.51])

    assert info_2["collisions"] == 1
    assert info_2["drone_collisions"] == [1, 0]
    assert info_2["steps"] == 2
    assert info_2["drone_positions"] == [(0, 1), (2, 1)]
    assert rewards_2 == pytest.approx([-0.01, -0.01])
