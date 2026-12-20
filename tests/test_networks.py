import pytest
import torch

from aeromarl.encoding import (
    ACTOR_MEMORY_CHANNELS,
    ACTOR_SENSOR_CHANNELS,
    CRITIC_CHANNELS,
    MAX_MAP_SIZE,
    MAX_SENSOR_WINDOW,
)
from aeromarl.networks import ActorNetwork, CriticNetwork, NetworkConfig


def make_actor_inputs(batch=(2, 3), *, seed=0):
    generator = torch.Generator().manual_seed(seed)
    memory = torch.rand(
        *batch,
        ACTOR_MEMORY_CHANNELS,
        MAX_MAP_SIZE,
        MAX_MAP_SIZE,
        generator=generator,
    )
    sensor = torch.rand(
        *batch,
        ACTOR_SENSOR_CHANNELS,
        MAX_SENSOR_WINDOW,
        MAX_SENSOR_WINDOW,
        generator=generator,
    )
    position = torch.rand(*batch, 2, generator=generator)
    step_progress = torch.rand((*batch,), generator=generator)
    return memory, sensor, position, step_progress


def test_actor_network_shares_weights_across_drones_and_outputs_five_logits():
    torch.manual_seed(0)
    config = NetworkConfig()
    actor = ActorNetwork(config)
    memory, sensor, position, step_progress = make_actor_inputs((2, 3))

    logits = actor(memory, sensor, position, step_progress)

    assert logits.shape == (2, 3, 5)
    assert torch.isfinite(logits).all()
    # Parameter sharing: identical local inputs produce identical logits.
    repeated_logits = actor(
        memory[:, :1].expand(-1, 3, -1, -1, -1),
        sensor[:, :1].expand(-1, 3, -1, -1, -1),
        position[:, :1].expand(-1, 3, -1),
        step_progress[:, :1].expand(-1, 3),
    )
    assert torch.allclose(repeated_logits[:, 0], repeated_logits[:, 1])
    assert torch.allclose(repeated_logits[:, 1], repeated_logits[:, 2])


def test_actor_network_accepts_single_actor_encoding_shape():
    torch.manual_seed(1)
    actor = ActorNetwork()
    memory, sensor, position, step_progress = make_actor_inputs(())

    logits = actor(memory, sensor, position, step_progress)

    assert logits.shape == (5,)
    assert torch.isfinite(logits).all()


def test_actor_network_supports_partial_batches_and_finite_gradients():
    torch.manual_seed(2)
    actor = ActorNetwork()
    memory, sensor, position, step_progress = make_actor_inputs((1, 2))
    memory.requires_grad_(True)

    logits = actor(memory, sensor, position, step_progress)
    logits.sum().backward()

    assert logits.shape == (1, 2, 5)
    assert memory.grad is not None
    assert torch.isfinite(memory.grad).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in actor.parameters()
    )


def test_critic_network_produces_one_centralized_scalar_per_global_state():
    torch.manual_seed(3)
    critic = CriticNetwork()
    grid = torch.rand(2, CRITIC_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE)
    step_progress = torch.tensor([0.1, 0.75])

    values = critic(grid, step_progress)

    assert values.shape == (2,)
    assert torch.isfinite(values).all()
    single = critic(grid[0], step_progress[0])
    assert single.shape == ()
    assert torch.allclose(single, values[0])


def test_critic_network_supports_finite_gradients():
    torch.manual_seed(4)
    critic = CriticNetwork()
    grid = torch.rand(1, CRITIC_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE)
    step_progress = torch.tensor([0.2])

    values = critic(grid, step_progress)
    values.sum().backward()

    assert values.shape == (1,)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in critic.parameters()
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"map_size": 16},
        {"sensor_window": 5},
        {"memory_channels": 2},
        {"sensor_channels": 3},
        {"critic_channels": 5},
        {"action_count": 4},
        {"actor_conv_channels": (16, 0)},
        {"critic_hidden_dim": 0},
    ],
)
def test_network_config_rejects_unsupported_architecture_values(overrides):
    with pytest.raises(ValueError):
        NetworkConfig(**overrides)


def test_network_config_round_trips_through_mapping():
    config = NetworkConfig(
        actor_conv_channels=(8, 16),
        sensor_conv_channels=(4, 8),
        critic_conv_channels=(8, 8),
        actor_hidden_dim=32,
        critic_hidden_dim=24,
    )

    restored = NetworkConfig.from_dict(config.to_dict())

    assert restored == config
