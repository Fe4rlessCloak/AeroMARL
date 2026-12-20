import numpy as np
import pytest
import torch

from aeromarl import AeroMARLEnv, Scenario, load_config
from aeromarl.encoding import (
    MAX_MAP_SIZE,
    MAX_SENSOR_WINDOW,
    ActorEncoding,
    CriticEncoding,
    ObservationEncoder,
)


def test_actor_encoding_has_fixed_shapes_and_local_channels():
    walls = np.zeros((5, 5), dtype=bool)
    walls[0, 1] = True
    scenario = Scenario(
        map=walls,
        drone_starts=[(0, 0), (0, 2)],
        survivor_cells=[(3, 3)],
    )
    config = load_config(overrides={"sensor_radius": 1, "step_limit": 10})
    env = AeroMARLEnv(config)
    observations, _ = env.reset(seed=0, scenario=scenario)
    encoder = ObservationEncoder(config)

    encoded = encoder.encode_actor(observations[0], step=0)

    assert isinstance(encoded, ActorEncoding)
    assert encoded.memory.shape == (3, MAX_MAP_SIZE, MAX_MAP_SIZE)
    assert encoded.memory.shape == (3, 32, 32)
    assert encoded.sensor.shape == (4, MAX_SENSOR_WINDOW, MAX_SENSOR_WINDOW)
    assert encoded.sensor.shape == (4, 7, 7)
    assert encoded.position.shape == (2,)
    assert encoded.step_progress.shape == ()
    assert encoded.memory.dtype == torch.float32
    assert encoded.sensor.dtype == torch.float32

    # Memory channels: known-open, known-wall, valid-cell mask.
    assert encoded.memory[0, 0, 0] == 1.0  # starting cell is open
    assert encoded.memory[0, 0, 1] == 0.0
    assert encoded.memory[1, 0, 1] == 1.0  # the one wall in the starting window
    assert encoded.memory[1, 4, 4] == 0.0  # unknown cell
    assert torch.all(encoded.memory[2, :5, :5] == 1.0)
    assert torch.all(encoded.memory[2, 5:, :] == 0.0)
    assert torch.all(encoded.memory[2, :, 5:] == 0.0)

    # Sensor channels: wall, survivor, other drone, valid window.
    # A radius-1 window is centered in the 7x7 grid at index 3.
    assert encoded.sensor[0, 3, 4] == 1.0  # wall at offset (0, +1)
    assert encoded.sensor[1].sum() == 0.0  # survivor is outside this window
    assert encoded.sensor[2].sum() == 0.0  # other drone is outside this window
    assert encoded.sensor[3, 3, 3] == 1.0
    assert encoded.sensor[3, 3, 4] == 1.0
    assert encoded.sensor[3, 4, 3] == 1.0
    assert encoded.sensor[3, 4, 4] == 1.0
    assert encoded.sensor[3].sum() == 4.0

    assert torch.allclose(encoded.position, torch.tensor([0.0, 0.0]))
    assert torch.allclose(encoded.step_progress, torch.tensor(0.0))


def test_actor_encoding_marks_other_drone_in_sensor_window():
    scenario = Scenario(
        map=np.zeros((7, 7), dtype=bool),
        drone_starts=[(3, 3), (3, 4)],
        survivor_cells=[(0, 0)],
    )
    config = load_config(overrides={"sensor_radius": 1, "step_limit": 10})
    env = AeroMARLEnv(config)
    observations, _ = env.reset(seed=0, scenario=scenario)
    encoder = ObservationEncoder(config)

    encoded = encoder.encode_actor(observations[0], step=0)

    assert encoded.sensor[2].sum() == 1.0
    assert encoded.sensor[2, 3, 4] == 1.0  # other drone at offset (0, +1)
    assert encoded.sensor[1].sum() == 0.0
    assert encoded.sensor[0].sum() == 0.0
    assert encoded.sensor[3].sum() == 9.0


def test_actor_encoding_marks_survivor_in_sensor_window_on_detection_step():
    scenario = Scenario(
        map=np.zeros((5, 5), dtype=bool),
        drone_starts=[(2, 2)],
        survivor_cells=[(0, 0)],
    )
    config = load_config(overrides={"sensor_radius": 1, "step_limit": 10})
    env = AeroMARLEnv(config)
    env.reset(seed=0, scenario=scenario)
    observations, _, done, _ = env.step(["up"])
    assert done is False
    observations, _, done, _ = env.step(["left"])
    assert done is True
    encoder = ObservationEncoder(config)

    encoded = encoder.encode_actor(observations[0], step=2)

    assert encoded.sensor[1].sum() == 1.0
    assert encoded.sensor[1, 2, 2] == 1.0  # survivor at offset (-1, -1)
    assert encoded.sensor[0].sum() == 0.0
    assert encoded.sensor[2].sum() == 0.0
    assert encoded.sensor[3].sum() == 9.0


@pytest.mark.parametrize("size", [16, 20, 24])
@pytest.mark.parametrize("radius", [2, 3])
def test_actor_encoding_pads_map_and_sensor_for_supported_sizes(size, radius):
    scenario = Scenario(
        map=np.zeros((size, size), dtype=bool),
        drone_starts=[(size // 2, size // 2)],
        survivor_cells=[(0, 0)],
    )
    config = load_config(
        overrides={"size": size, "sensor_radius": radius, "step_limit": 10}
    )
    env = AeroMARLEnv(config)
    observations, _ = env.reset(seed=0, scenario=scenario)
    encoder = ObservationEncoder(config)

    encoded = encoder.encode_actor(observations[0], step=0)

    assert encoded.memory.shape == (3, 32, 32)
    assert encoded.sensor.shape == (4, 7, 7)
    assert float(encoded.memory[2].sum()) == size * size
    assert torch.count_nonzero(encoded.memory[:, size:, :]) == 0
    assert torch.count_nonzero(encoded.memory[:, :, size:]) == 0
    assert float(encoded.memory[0].sum()) == (2 * radius + 1) ** 2
    assert encoded.memory[1].sum() == 0.0

    expected_window = (2 * radius + 1) ** 2
    assert float(encoded.sensor[3].sum()) == expected_window
    center = 3
    expected_rows = slice(center - radius, center + radius + 1)
    expected_cols = slice(center - radius, center + radius + 1)
    assert torch.all(encoded.sensor[3, expected_rows, expected_cols] == 1.0)
    mask = torch.zeros((7, 7), dtype=torch.bool)
    mask[expected_rows, expected_cols] = True
    assert torch.count_nonzero(encoded.sensor[3, ~mask]) == 0


@pytest.mark.parametrize(
    "position,expected_rows,expected_cols",
    [
        ((0, 0), slice(3, 7), slice(3, 7)),
        ((0, 15), slice(3, 7), slice(0, 4)),
        ((15, 0), slice(0, 4), slice(3, 7)),
        ((15, 15), slice(0, 4), slice(0, 4)),
    ],
)
def test_actor_encoding_center_pads_and_masks_sensor_at_map_edges(
    position, expected_rows, expected_cols
):
    scenario = Scenario(
        map=np.zeros((16, 16), dtype=bool),
        drone_starts=[position],
        survivor_cells=[(7, 7)],
    )
    config = load_config(overrides={"sensor_radius": 3, "step_limit": 10})
    env = AeroMARLEnv(config)
    observations, _ = env.reset(seed=0, scenario=scenario)
    encoder = ObservationEncoder(config)

    encoded = encoder.encode_actor(observations[0], step=0)

    mask = torch.zeros((7, 7), dtype=torch.bool)
    mask[expected_rows, expected_cols] = True
    assert torch.equal(encoded.sensor[3].bool(), mask)
    assert encoded.sensor[0].sum() == 0.0
    # The drone's own cell is always represented at the fixed grid center.
    assert encoded.sensor[3, 3, 3] == 1.0


def test_actor_encoding_normalizes_position_and_step_progress():
    scenario = Scenario(
        map=np.zeros((5, 5), dtype=bool),
        drone_starts=[(4, 2)],
        survivor_cells=[(0, 0)],
    )
    config = load_config(overrides={"sensor_radius": 1, "step_limit": 4})
    env = AeroMARLEnv(config)
    observations, _ = env.reset(seed=0, scenario=scenario)
    encoder = ObservationEncoder(config)

    at_start = encoder.encode_actor(observations[0], step=0)
    midpoint = encoder.encode_actor(observations[0], step=2)
    at_limit = encoder.encode_actor(observations[0], step=4)

    assert torch.allclose(at_start.position, torch.tensor([1.0, 0.5]))
    assert torch.allclose(at_start.step_progress, torch.tensor(0.0))
    assert torch.allclose(midpoint.step_progress, torch.tensor(0.5))
    assert torch.allclose(at_limit.step_progress, torch.tensor(1.0))


def test_actor_encoding_is_deterministic_for_same_observation_and_step():
    scenario = Scenario(
        map=np.zeros((16, 16), dtype=bool),
        drone_starts=[(2, 2), (14, 14)],
        survivor_cells=[(12, 12)],
    )
    config = load_config(overrides={"sensor_radius": 1, "step_limit": 10})
    env = AeroMARLEnv(config)
    observations, _ = env.reset(seed=0, scenario=scenario)
    encoder = ObservationEncoder(config)

    first = encoder.encode_actor(observations[0], step=3)
    second = encoder.encode_actor(observations[0], step=3)

    assert torch.equal(first.memory, second.memory)
    assert torch.equal(first.sensor, second.sensor)
    assert torch.equal(first.position, second.position)
    assert torch.equal(first.step_progress, second.step_progress)


def test_actor_encoding_ignores_unobserved_global_state():
    def encode_first_drone(wall_cell, survivor_cell, other_drone_start):
        walls = np.zeros((16, 16), dtype=bool)
        walls[wall_cell] = True
        scenario = Scenario(
            map=walls,
            drone_starts=[(2, 2), other_drone_start],
            survivor_cells=[survivor_cell],
        )
        config = load_config(overrides={"sensor_radius": 1, "step_limit": 10})
        env = AeroMARLEnv(config)
        observations, _ = env.reset(seed=0, scenario=scenario)
        encoder = ObservationEncoder(config)
        return env, observations, encoder.encode_actor(observations[0], step=0)

    env_a, obs_a, encoded_a = encode_first_drone(
        (10, 10), (12, 12), (14, 14)
    )
    env_b, obs_b, encoded_b = encode_first_drone(
        (11, 11), (13, 13), (15, 15)
    )

    assert not np.array_equal(env_a.walls, env_b.walls)
    assert env_a.survivors != env_b.survivors
    assert np.array_equal(obs_a[0]["memory"], obs_b[0]["memory"])
    assert np.array_equal(obs_a[0]["sensor"], obs_b[0]["sensor"])
    assert torch.equal(encoded_a.memory, encoded_b.memory)
    assert torch.equal(encoded_a.sensor, encoded_b.sensor)
    assert torch.equal(encoded_a.position, encoded_b.position)
    assert torch.equal(encoded_a.step_progress, encoded_b.step_progress)


def test_critic_encoding_exposes_global_state_and_step_progress():
    walls = np.zeros((5, 5), dtype=bool)
    walls[0, 4] = True
    scenario = Scenario(
        map=walls,
        drone_starts=[(2, 2), (4, 4)],
        survivor_cells=[(0, 0)],
    )
    config = load_config(overrides={"sensor_radius": 1, "step_limit": 10})
    env = AeroMARLEnv(config)
    _, reset_info = env.reset(seed=0, scenario=scenario)
    encoder = ObservationEncoder(config)

    at_reset = encoder.encode_critic(reset_info)

    assert isinstance(at_reset, CriticEncoding)
    assert at_reset.grid.shape == (6, MAX_MAP_SIZE, MAX_MAP_SIZE)
    assert at_reset.grid.shape == (6, 32, 32)
    assert at_reset.step_progress.shape == ()
    assert at_reset.grid.dtype == torch.float32
    assert at_reset.grid[0, 0, 4] == 1.0  # wall channel
    assert at_reset.grid[1, 0, 4] == 0.0
    assert at_reset.grid[1, 0, 0] == 1.0  # open channel
    assert float(at_reset.grid[0, :5, :5].sum()) == 1.0
    assert float(at_reset.grid[1, :5, :5].sum()) == 24.0
    assert torch.equal(
        at_reset.grid[2, :5, :5],
        torch.from_numpy(reset_info["covered"].astype(np.float32)),
    )
    assert torch.count_nonzero(at_reset.grid[:, 5:, :]) == 0
    assert torch.count_nonzero(at_reset.grid[:, :, 5:]) == 0
    # All drone positions and unfound survivor location.
    assert at_reset.grid[3, 2, 2] == 1.0
    assert at_reset.grid[3, 4, 4] == 1.0
    assert float(at_reset.grid[3].sum()) == 2.0
    assert at_reset.grid[4, 0, 0] == 1.0  # survivor unfound
    assert float(at_reset.grid[4].sum()) == 1.0
    assert at_reset.grid[5].sum() == 0.0  # no found survivor yet
    assert torch.allclose(at_reset.step_progress, torch.tensor(0.0))

    repeated = encoder.encode_critic(reset_info)
    assert torch.equal(at_reset.grid, repeated.grid)
    assert torch.equal(at_reset.step_progress, repeated.step_progress)

    env.step(["up", "stay"])
    _, _, _, info_after = env.step(["left", "stay"])
    after = encoder.encode_critic(info_after)

    assert after.grid[3, 1, 1] == 1.0
    assert after.grid[3, 2, 2] == 0.0
    assert after.grid[3, 4, 4] == 1.0
    assert float(after.grid[4].sum()) == 0.0  # survivor no longer unfound
    assert after.grid[5, 0, 0] == 1.0  # found survivor stays visible
    assert float(after.grid[5].sum()) == 1.0
    assert torch.equal(
        after.grid[2, :5, :5],
        torch.from_numpy(info_after["covered"].astype(np.float32)),
    )
    assert torch.allclose(after.step_progress, torch.tensor(0.2))


@pytest.mark.parametrize("size", [16, 20, 24])
def test_critic_encoding_pads_larger_map_sizes(size):
    scenario = Scenario(
        map=np.zeros((size, size), dtype=bool),
        drone_starts=[(0, 0)],
        survivor_cells=[(size - 1, size - 1)],
    )
    config = load_config(overrides={"size": size, "sensor_radius": 2, "step_limit": 10})
    env = AeroMARLEnv(config)
    _, info = env.reset(seed=0, scenario=scenario)
    encoder = ObservationEncoder(config)

    encoded = encoder.encode_critic(info)

    assert encoded.grid.shape == (6, 32, 32)
    assert float(encoded.grid[1].sum()) == size * size
    assert torch.count_nonzero(encoded.grid[:, size:, :]) == 0
    assert torch.count_nonzero(encoded.grid[:, :, size:]) == 0
    assert encoded.grid[3, 0, 0] == 1.0
    assert encoded.grid[4, size - 1, size - 1] == 1.0
