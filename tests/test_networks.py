import pytest
import torch

from aeromarl.encoding import (
    ACTOR_MEMORY_CHANNELS,
    ACTOR_SENSOR_CHANNELS,
    CRITIC_CHANNELS,
    CRITIC_CHANNEL_COVERED,
    CRITIC_CHANNEL_OPEN,
    CRITIC_CHANNEL_SURVIVOR_FOUND,
    CRITIC_CHANNEL_SURVIVOR_UNFOUND,
    MAX_MAP_SIZE,
    MAX_SENSOR_WINDOW,
)
from aeromarl.env import DRONE_ACTIONS
from aeromarl.networks import (
    MOVEMENT_NEIGHBOR_POSITIONS,
    SUMMARY_CRITIC_HIDDEN_DIM,
    ActorNetwork,
    CriticNetwork,
    NetworkConfig,
    critic_summary_features,
    extract_egocentric_memory_crop,
)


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


def test_network_config_architecture_defaults_are_legacy():
    config = NetworkConfig()

    assert config.actor_architecture == "legacy"
    assert config.critic_architecture == "legacy"
    assert config.to_dict()["actor_architecture"] == "legacy"
    assert config.to_dict()["critic_architecture"] == "legacy"
    # Legacy defaults keep the historical module names/state-dict keys.
    assert "action_head.0.weight" in ActorNetwork(config).state_dict()
    assert "value_head.0.weight" in CriticNetwork(config).state_dict()


@pytest.mark.parametrize("actor", ["legacy", "ego", "ego_directional"])
@pytest.mark.parametrize("critic", ["legacy", "summary"])
def test_network_config_architecture_round_trip(actor, critic):
    config = NetworkConfig(actor_architecture=actor, critic_architecture=critic)

    restored = NetworkConfig.from_dict(config.to_dict())

    assert restored == config
    assert restored.actor_architecture == actor
    assert restored.critic_architecture == critic


@pytest.mark.parametrize(
    "overrides",
    [
        {"actor_architecture": "unknown"},
        {"actor_architecture": "EGO"},
        {"actor_architecture": ""},
        {"actor_architecture": None},
        {"actor_architecture": True},
        {"actor_architecture": 1},
        {"critic_architecture": "unknown"},
        {"critic_architecture": "ego"},
        {"critic_architecture": None},
        {"critic_architecture": True},
        {"critic_architecture": 1},
    ],
)
def test_network_config_rejects_invalid_architecture_identifiers(overrides):
    with pytest.raises(ValueError):
        NetworkConfig(**overrides)


def test_network_config_from_dict_requires_exact_architecture_keys():
    config = NetworkConfig(actor_architecture="ego", critic_architecture="summary")

    missing = dict(config.to_dict())
    del missing["actor_architecture"]
    with pytest.raises(ValueError, match="missing"):
        NetworkConfig.from_dict(missing)

    unknown = dict(config.to_dict(), unexpected=1)
    with pytest.raises(ValueError, match="unknown"):
        NetworkConfig.from_dict(unknown)


# --- Issue #22 P1: egocentric crop helper ---------------------------------


def _valid_memory(side, batch=()):
    """Memory with a ``side``x``side`` valid map; ch0 encodes row*100+col."""
    memory = torch.zeros(*batch, ACTOR_MEMORY_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE)
    rows = torch.arange(side).view(-1, 1)
    cols = torch.arange(side).view(1, -1)
    memory[..., 0, :side, :side] = (rows * 100 + cols).float()
    memory[..., 1, :side, :side] = (rows + cols).float()
    memory[..., 2, :side, :side] = 1.0
    return memory


@pytest.mark.parametrize("side", [16, 20, 24])
def test_egocentric_crop_reconstructs_coordinates_for_every_preset_size(side):
    memory = _valid_memory(side)
    for row, col in [(0, 0), (side - 1, side - 1), (side // 2, side // 3), (3, side - 2)]:
        position = torch.tensor([row / (side - 1), col / (side - 1)])
        crop = extract_egocentric_memory_crop(memory, position)
        assert crop.shape == (3, 15, 15)
        # Drone sits at the crop center with its own cell value there.
        assert crop[0, 7, 7].item() == row * 100 + col
        assert crop[2, 7, 7].item() == 1.0


def test_egocentric_crop_interior_window():
    memory = _valid_memory(16)
    position = torch.tensor([8 / 15, 8 / 15])
    crop = extract_egocentric_memory_crop(memory, position)
    expected = memory[0, 1:16, 1:16]
    assert torch.equal(crop[0], expected)


def test_egocentric_crop_corners_pad_with_zeros_without_wraparound():
    memory = _valid_memory(16)
    # Top-left corner: rows/cols above/left of (0, 0) are zero padding,
    # never wrapped values from the far edge of the map.
    crop = extract_egocentric_memory_crop(memory, torch.tensor([0.0, 0.0]))
    assert crop[0, 7, 7].item() == 0.0
    assert (crop[:, :7, :] == 0).all()
    assert (crop[:, :, :7] == 0).all()
    assert crop[0, 7, 8].item() == 1.0  # cell (0, 1)
    assert crop[0, 8, 7].item() == 100.0  # cell (1, 0)
    assert crop[0, 0, 0].item() == 0.0  # not cell (15, 15) wrapped around

    # Bottom-right corner.
    crop = extract_egocentric_memory_crop(memory, torch.tensor([1.0, 1.0]))
    assert crop[0, 7, 7].item() == 1500 + 15
    assert (crop[:, 8:, :] == 0).all()
    assert (crop[:, :, 8:] == 0).all()
    assert crop[0, 14, 14].item() == 0.0  # not cell (0, 0) wrapped around


def test_egocentric_crop_preserves_leading_batch_dimensions():
    memory = _valid_memory(20, batch=(2, 3))
    position = torch.rand(2, 3, 2)
    crop = extract_egocentric_memory_crop(memory, position)
    assert crop.shape == (2, 3, 3, 15, 15)


# --- Issue #22 P1/P2: ego and ego_directional actors -----------------------


def _realistic_inputs(batch=(3,), *, side=16, seed=0):
    generator = torch.Generator().manual_seed(seed)
    memory = _valid_memory(side, batch=batch)
    memory[..., 0, :, :] = torch.rand(
        *batch, MAX_MAP_SIZE, MAX_MAP_SIZE, generator=generator
    ) * memory[..., 0, :, :]
    memory[..., 1, :, :] = torch.rand(
        *batch, MAX_MAP_SIZE, MAX_MAP_SIZE, generator=generator
    ) * memory[..., 1, :, :]
    sensor = torch.rand(
        *batch, ACTOR_SENSOR_CHANNELS, MAX_SENSOR_WINDOW, MAX_SENSOR_WINDOW,
        generator=generator,
    )
    position = torch.rand(*batch, 2, generator=generator)
    step_progress = torch.rand((*batch,), generator=generator)
    return memory, sensor, position, step_progress


@pytest.mark.parametrize("architecture", ["ego", "ego_directional"])
def test_ego_actor_shapes_leading_dims_permutation_and_round_trip(architecture):
    torch.manual_seed(10)
    config = NetworkConfig(actor_architecture=architecture)
    actor = ActorNetwork(config)
    memory, sensor, position, step_progress = _realistic_inputs((2, 3))

    logits = actor(memory, sensor, position, step_progress)
    assert logits.shape == (2, 3, 5)
    assert torch.isfinite(logits).all()

    single = actor(memory[0, 0], sensor[0, 0], position[0, 0], step_progress[0, 0])
    assert single.shape == (5,)

    # Batch permutation permutes outputs identically (per-example ops only).
    flat_memory = memory.reshape(6, 3, 32, 32)
    flat_sensor = sensor.reshape(6, 4, 7, 7)
    flat_position = position.reshape(6, 2)
    flat_progress = step_progress.reshape(6)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    permuted = actor(
        flat_memory[perm], flat_sensor[perm],
        flat_position[perm], flat_progress[perm],
    )
    base = actor(flat_memory, flat_sensor, flat_position, flat_progress)
    assert torch.allclose(permuted, base[perm])

    # State-dict round-trip into a freshly constructed same-config network.
    fresh = ActorNetwork(config)
    fresh.load_state_dict(actor.state_dict())
    for p1, p2 in zip(actor.parameters(), fresh.parameters()):
        assert torch.equal(p1, p2)
    assert torch.allclose(fresh(memory, sensor, position, step_progress), logits)


@pytest.mark.parametrize("architecture", ["ego", "ego_directional"])
def test_ego_actor_gradients_flow_through_ego_branch(architecture):
    torch.manual_seed(11)
    actor = ActorNetwork(NetworkConfig(actor_architecture=architecture))
    memory, sensor, position, step_progress = _realistic_inputs((4,))
    memory.requires_grad_(True)

    actor(memory, sensor, position, step_progress).sum().backward()

    for module in (actor.ego_encoder, actor.ego_projection):
        for parameter in module.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
    assert any(p.grad.abs().sum() > 0 for p in actor.ego_encoder.parameters())
    assert memory.grad is not None and torch.isfinite(memory.grad).all()


def test_directional_head_gradients_flow_through_movement_embedding_and_stay():
    torch.manual_seed(12)
    actor = ActorNetwork(NetworkConfig(actor_architecture="ego_directional"))
    memory, sensor, position, step_progress = _realistic_inputs((4,))

    actor(memory, sensor, position, step_progress).sum().backward()

    for module in (actor.movement_head, actor.stay_head):
        for parameter in module.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
    embedding_grad = actor.direction_embedding.weight.grad
    assert embedding_grad is not None and torch.isfinite(embedding_grad).all()
    assert (embedding_grad.abs().sum(dim=1) > 0).all()


def test_directional_logits_finite_with_wall_facing_neighbors():
    torch.manual_seed(13)
    actor = ActorNetwork(NetworkConfig(actor_architecture="ego_directional"))
    memory, sensor, position, step_progress = _realistic_inputs((4,))
    # Wall channel (0) on at every neighbor cell: still raw finite logits,
    # no masking (ADR-0002) and no special inference behavior.
    for row, col in MOVEMENT_NEIGHBOR_POSITIONS:
        sensor[:, 0, row, col] = 1.0

    logits = actor(memory, sensor, position, step_progress)

    assert logits.shape == (4, 5)
    assert torch.isfinite(logits).all()


def test_directional_logits_reflect_neighbor_position_in_action_order():
    torch.manual_seed(14)
    actor = ActorNetwork(NetworkConfig(actor_architecture="ego_directional"))
    # Isolate the raw wall channel of each neighbor: movement logit becomes
    # relu(raw wall value at that neighbor). Context/CNN/embedding zeroed.
    hidden = actor.config.actor_hidden_dim
    with torch.no_grad():
        actor.movement_head[0].weight.zero_()
        actor.movement_head[0].bias.zero_()
        actor.movement_head[0].weight[0, hidden] = 1.0  # raw channel 0 offset
        actor.movement_head[2].weight.zero_()
        actor.movement_head[2].weight[0, 0] = 1.0
        actor.movement_head[2].bias.zero_()

    memory, _, position, step_progress = _realistic_inputs((1,))
    base_sensor = torch.zeros(1, ACTOR_SENSOR_CHANNELS, MAX_SENSOR_WINDOW, MAX_SENSOR_WINDOW)
    sensor = base_sensor.clone()
    sensor[0, 0, *MOVEMENT_NEIGHBOR_POSITIONS[0]] = 3.0  # up neighbor only
    logits = actor(memory, sensor, position, step_progress)
    assert logits[0, 0].item() == pytest.approx(3.0)
    assert (logits[0, 1:4] == 0).all()
    # Movement scores are not all identical for an asymmetric sensor.
    assert len(set(logits[0, :4].tolist())) > 1

    sensor = base_sensor.clone()
    sensor[0, 0, *MOVEMENT_NEIGHBOR_POSITIONS[3]] = 2.0  # right neighbor only
    logits = actor(memory, sensor, position, step_progress)
    assert logits[0, 3].item() == pytest.approx(2.0)
    assert logits[0, :3].abs().sum() == 0

    # Action order is up/down/left/right/stay, matching DRONE_ACTIONS.
    assert DRONE_ACTIONS == ("up", "down", "left", "right", "stay")


def test_legacy_state_dict_keys_are_exactly_historical():
    actor = ActorNetwork(NetworkConfig())
    expected = {
        "memory_encoder.0.weight", "memory_encoder.0.bias",
        "memory_encoder.2.weight", "memory_encoder.2.bias",
        "sensor_encoder.0.weight", "sensor_encoder.0.bias",
        "sensor_encoder.2.weight", "sensor_encoder.2.bias",
        "action_head.0.weight", "action_head.0.bias",
        "action_head.2.weight", "action_head.2.bias",
        "action_head.4.weight", "action_head.4.bias",
    }
    assert set(actor.state_dict()) == expected


def test_legacy_actor_behavior_unchanged_same_seed_same_logits():
    inputs = make_actor_inputs((2, 2), seed=5)
    torch.manual_seed(99)
    first = ActorNetwork(NetworkConfig())
    torch.manual_seed(99)
    second = ActorNetwork(NetworkConfig())
    assert torch.allclose(first(*inputs), second(*inputs))
    assert first(*inputs).shape == (2, 2, 5)


# --- Legacy golden references frozen from main ----------------------------
# Provenance: expected values below were generated on 2026-12-21 from the
# pre-PR main-branch code at commit
# 3f22e7e5027a26482b631e33bbb02246f72138af, run from a temporary detached
# worktree of that commit (PYTHONPATH=<worktree>/src) with the legacy
# (pre-architecture-fields) NetworkConfig. Config used there and here:
# actor/sensor/critic conv channels (4, 8), actor_hidden_dim=16,
# critic_hidden_dim=12 (all other fields at main's defaults). Networks were
# constructed under torch.manual_seed(12345) (actor) / torch.manual_seed(67890)
# (critic), in eval/no_grad. Inputs come from _legacy_golden_inputs below
# (torch.Generator().manual_seed(20261221): memory (2,3,32,32) rand with a
# 16-side valid channel and zeros outside it, sensor (2,4,7,7), position
# (2,2), step_progress (2,), critic grid (2,6,32,32), drawn in that order).
# Unlike the same-seed tests above, these compare the *current* code against
# those frozen historical outputs/key sets, so a legacy-path regression
# versus main cannot pass by construction. Tolerance is tight
# (rtol/atol=1e-6); CPU float32 conv/linear is deterministic for a fixed
# module/order graph, and the literals below carry 10 significant digits.


def _legacy_golden_inputs():
    generator = torch.Generator().manual_seed(20261221)
    memory = torch.rand(2, 3, 32, 32, generator=generator)
    # Valid channel (index 2) marks a 16-side valid map inside the 32x32 pad;
    # channels 0/1 are zero outside that valid region.
    memory[:, 2, :, :] = 0.0
    memory[:, 2, :16, :16] = 1.0
    memory[:, 0, 16:, :] = 0.0
    memory[:, 0, :, 16:] = 0.0
    memory[:, 1, 16:, :] = 0.0
    memory[:, 1, :, 16:] = 0.0
    sensor = torch.rand(2, 4, 7, 7, generator=generator)
    position = torch.rand(2, 2, generator=generator)
    step_progress = torch.rand(2, generator=generator)
    critic_grid = torch.rand(2, 6, 32, 32, generator=generator)
    return memory, sensor, position, step_progress, critic_grid


def _legacy_golden_config():
    return NetworkConfig(
        actor_conv_channels=(4, 8),
        sensor_conv_channels=(4, 8),
        critic_conv_channels=(4, 8),
        actor_hidden_dim=16,
        critic_hidden_dim=12,
    )


def test_legacy_actor_matches_main_golden_values_keys_and_shapes():
    config = _legacy_golden_config()
    torch.manual_seed(12345)
    actor = ActorNetwork(config).eval()
    memory, sensor, position, step_progress, _ = _legacy_golden_inputs()

    with torch.no_grad():
        logits = actor(memory, sensor, position, step_progress)

    expected = torch.tensor(
        [
            [-0.2174240947, 0.1303802133, -0.1098206863, -0.08332013339, -0.03556913882],
            [-0.2176948488, 0.1314563155, -0.1078106165, -0.08490557969, -0.03461072221],
        ]
    )
    torch.testing.assert_close(logits, expected, rtol=1e-6, atol=1e-6)

    state = actor.state_dict()
    assert set(state) == {
        "memory_encoder.0.weight", "memory_encoder.0.bias",
        "memory_encoder.2.weight", "memory_encoder.2.bias",
        "sensor_encoder.0.weight", "sensor_encoder.0.bias",
        "sensor_encoder.2.weight", "sensor_encoder.2.bias",
        "action_head.0.weight", "action_head.0.bias",
        "action_head.2.weight", "action_head.2.bias",
        "action_head.4.weight", "action_head.4.bias",
    }
    assert {key: tuple(value.shape) for key, value in state.items()} == {
        "memory_encoder.0.weight": (4, 3, 3, 3),
        "memory_encoder.0.bias": (4,),
        "memory_encoder.2.weight": (8, 4, 3, 3),
        "memory_encoder.2.bias": (8,),
        "sensor_encoder.0.weight": (4, 4, 3, 3),
        "sensor_encoder.0.bias": (4,),
        "sensor_encoder.2.weight": (8, 4, 3, 3),
        "sensor_encoder.2.bias": (8,),
        "action_head.0.weight": (16, 907),
        "action_head.0.bias": (16,),
        "action_head.2.weight": (16, 16),
        "action_head.2.bias": (16,),
        "action_head.4.weight": (5, 16),
        "action_head.4.bias": (5,),
    }


def test_legacy_critic_matches_main_golden_values_keys_and_shapes():
    config = _legacy_golden_config()
    torch.manual_seed(67890)
    critic = CriticNetwork(config).eval()
    _, _, _, step_progress, critic_grid = _legacy_golden_inputs()

    with torch.no_grad():
        values = critic(critic_grid, step_progress)

    expected = torch.tensor([-0.03363157809, -0.03369797394])
    torch.testing.assert_close(values, expected, rtol=1e-6, atol=1e-6)

    state = critic.state_dict()
    assert set(state) == {
        "grid_encoder.0.weight", "grid_encoder.0.bias",
        "grid_encoder.2.weight", "grid_encoder.2.bias",
        "value_head.0.weight", "value_head.0.bias",
        "value_head.2.weight", "value_head.2.bias",
        "value_head.4.weight", "value_head.4.bias",
    }
    assert {key: tuple(value.shape) for key, value in state.items()} == {
        "grid_encoder.0.weight": (4, 6, 3, 3),
        "grid_encoder.0.bias": (4,),
        "grid_encoder.2.weight": (8, 4, 3, 3),
        "grid_encoder.2.bias": (8,),
        "value_head.0.weight": (12, 513),
        "value_head.0.bias": (12,),
        "value_head.2.weight": (12, 12),
        "value_head.2.bias": (12,),
        "value_head.4.weight": (1, 12),
        "value_head.4.bias": (1,),
    }


# --- Issue #22 P6: summary centralized critic ------------------------------


def _summary_grid(batch=(), *, open_count=0, covered_count=0, unfound=0, found=0):
    """Zero grid with the first N cells of each summary channel set to 1."""
    grid = torch.zeros(*batch, CRITIC_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE)
    flat = grid.reshape(-1, CRITIC_CHANNELS, MAX_MAP_SIZE * MAX_MAP_SIZE)
    for channel, count in (
        (CRITIC_CHANNEL_OPEN, open_count),
        (CRITIC_CHANNEL_COVERED, covered_count),
        (CRITIC_CHANNEL_SURVIVOR_UNFOUND, unfound),
        (CRITIC_CHANNEL_SURVIVOR_FOUND, found),
    ):
        flat[..., channel, :count] = 1.0
    return grid


def test_critic_summary_features_known_counts_and_fractions():
    grid = _summary_grid(
        (2,), open_count=100, covered_count=25, unfound=4, found=6
    )
    # Second example: fully covered, nothing remaining.
    grid[1] = _summary_grid(
        (), open_count=10, covered_count=10, unfound=0, found=5
    )

    features = critic_summary_features(grid)

    assert set(features) == {
        "open_count", "covered_count", "unfound_count", "found_count",
        "coverage_fraction", "remaining_fraction",
        "normalized_unfound_count",
    }
    for value in features.values():
        assert value.shape == (2,)
        assert torch.isfinite(value).all()
    assert features["open_count"].tolist() == [100.0, 10.0]
    assert features["covered_count"].tolist() == [25.0, 10.0]
    assert features["unfound_count"].tolist() == [4.0, 0.0]
    assert features["found_count"].tolist() == [6.0, 5.0]
    assert features["coverage_fraction"].tolist() == pytest.approx([0.25, 1.0])
    assert features["remaining_fraction"].tolist() == pytest.approx([0.4, 0.0])
    # Documented definition: unfound/open clamped to [0, 1].
    assert features["normalized_unfound_count"].tolist() == pytest.approx(
        [0.04, 0.0]
    )


def test_critic_summary_features_empty_denominators_are_finite():
    # open == 0 and unfound+found == 0: clamped denominators, all zeros.
    features = critic_summary_features(torch.zeros(3, CRITIC_CHANNELS, 32, 32))
    for value in features.values():
        assert value.shape == (3,)
        assert torch.isfinite(value).all()
        assert (value == 0).all()

    # open == 0 with unfound survivors only: remaining 3/(3+0)=1 and
    # normalized unfound clamped to [0, 1] (raw 3/1) stays finite.
    degenerate = _summary_grid((1,), open_count=0, unfound=3, found=0)
    features = critic_summary_features(degenerate)
    assert features["coverage_fraction"].item() == 0.0
    assert features["remaining_fraction"].item() == pytest.approx(1.0)
    assert features["normalized_unfound_count"].item() == pytest.approx(1.0)
    assert all(torch.isfinite(v).all() for v in features.values())


def test_critic_summary_features_preserves_leading_batch_dims_and_gradients():
    grid = _summary_grid((2, 3), open_count=8, covered_count=2, unfound=1, found=1)
    grid.requires_grad_(True)

    features = critic_summary_features(grid)

    for value in features.values():
        assert value.shape == (2, 3)
    features["coverage_fraction"].sum().backward()
    assert grid.grad is not None and torch.isfinite(grid.grad).all()
    assert grid.grad[..., CRITIC_CHANNEL_COVERED, :, :].abs().sum() > 0


def test_critic_summary_features_zero_padding_invariance_and_raw_sum_semantics():
    # Valid critic grids are zero outside the valid map (no valid channel
    # exists to mask with), so zero-padding a small grid to 32x32 must not
    # change any feature.
    small_valid = torch.zeros(CRITIC_CHANNELS, 16, 16)
    flat_valid = small_valid.reshape(CRITIC_CHANNELS, -1)
    flat_valid[CRITIC_CHANNEL_OPEN, :20] = 1.0
    flat_valid[CRITIC_CHANNEL_COVERED, :5] = 1.0
    flat_valid[CRITIC_CHANNEL_SURVIVOR_UNFOUND, :2] = 1.0
    flat_valid[CRITIC_CHANNEL_SURVIVOR_FOUND, :3] = 1.0
    padded = small_valid.new_zeros(CRITIC_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE)
    padded[:, :16, :16] = small_valid

    expected = critic_summary_features(small_valid)
    for key, value in critic_summary_features(padded).items():
        assert torch.equal(value, expected[key]), key

    # Documented behavior: the helper is a raw sum over the whole grid, so
    # nonzero padding (never produced by a valid encoding) does count.
    padded_with_padding = padded.clone()
    padded_with_padding[CRITIC_CHANNEL_COVERED, 20, 20] = 1.0
    changed = critic_summary_features(padded_with_padding)
    assert changed["covered_count"].item() == expected["covered_count"].item() + 1
    assert changed["coverage_fraction"].item() == pytest.approx(6 / 20)


@pytest.mark.parametrize("side", [16, 20, 24, 32])
def test_summary_critic_scalar_shape_for_all_preset_grid_sizes(side):
    torch.manual_seed(20)
    critic = CriticNetwork(NetworkConfig(critic_architecture="summary"))
    # Presets pad to MAX_MAP_SIZE with a valid ``side`` x ``side`` region.
    grid = _summary_grid(
        (2, 3), open_count=side * side // 2, covered_count=side,
        unfound=2, found=1,
    )
    grid[..., side:, :] = 0
    grid[..., :, side:] = 0
    step_progress = torch.rand(2, 3)

    values = critic(grid, step_progress)
    assert values.shape == (2, 3)
    assert torch.isfinite(values).all()

    single = critic(grid[0, 0], step_progress[0, 0])
    assert single.shape == ()
    assert torch.allclose(single, values[0, 0])
    # (..., 1) step-progress form is accepted like the legacy critic.
    assert torch.allclose(
        critic(grid, step_progress.unsqueeze(-1)), values
    )


def test_summary_critic_gradients_are_finite_and_flow_through_fusion():
    torch.manual_seed(21)
    critic = CriticNetwork(NetworkConfig(critic_architecture="summary"))
    grid = _summary_grid((4,), open_count=50, covered_count=10, unfound=3, found=2)
    grid.requires_grad_(True)

    values = critic(grid, torch.tensor([0.0, 0.25, 0.5, 1.0]))
    values.sum().backward()

    assert values.shape == (4,)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in critic.parameters()
    )
    assert grid.grad is not None and torch.isfinite(grid.grad).all()


def test_legacy_critic_keys_shapes_and_outputs_unchanged():
    torch.manual_seed(22)
    critic = CriticNetwork(NetworkConfig())
    assert set(critic.state_dict()) == {
        "grid_encoder.0.weight", "grid_encoder.0.bias",
        "grid_encoder.2.weight", "grid_encoder.2.bias",
        "value_head.0.weight", "value_head.0.bias",
        "value_head.2.weight", "value_head.2.bias",
        "value_head.4.weight", "value_head.4.bias",
    }
    # 16 channels * 8x8 pooled grid + step progress; critic_hidden_dim=64.
    assert critic.value_head[0].weight.shape == (64, 1025)
    assert critic.value_head[2].weight.shape == (64, 64)
    assert critic.value_head[4].weight.shape == (1, 64)

    # Same seed constructs an identical legacy critic (init order kept).
    inputs = (
        torch.rand(2, CRITIC_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE),
        torch.tensor([0.3, 0.9]),
    )
    torch.manual_seed(23)
    first = CriticNetwork(NetworkConfig())
    torch.manual_seed(23)
    second = CriticNetwork(NetworkConfig(critic_architecture="legacy"))
    assert torch.allclose(first(*inputs), second(*inputs))


def test_summary_critic_state_dict_and_config_round_trip():
    torch.manual_seed(24)
    config = NetworkConfig(critic_architecture="summary")
    critic = CriticNetwork(config)
    # Fusion head: CNN features + progress + 3 summary fractions, with two
    # spec-constant 128-wide hidden layers.
    assert SUMMARY_CRITIC_HIDDEN_DIM == 128
    assert critic.value_head[0].weight.shape == (128, 1028)
    assert critic.value_head[2].weight.shape == (128, 128)
    assert critic.value_head[4].weight.shape == (1, 128)
    # The shared CNN encoder keeps its legacy module names/shapes.
    assert critic.grid_encoder[0].weight.shape == (16, CRITIC_CHANNELS, 3, 3)
    assert critic.grid_encoder[2].weight.shape == (16, 16, 3, 3)

    grid = _summary_grid((3,), open_count=40, covered_count=15, unfound=2, found=2)
    step_progress = torch.tensor([0.1, 0.5, 0.9])
    expected = critic(grid, step_progress)

    restored_config = NetworkConfig.from_dict(config.to_dict())
    assert restored_config == config
    fresh = CriticNetwork(restored_config)
    fresh.load_state_dict(critic.state_dict())
    for p1, p2 in zip(critic.parameters(), fresh.parameters()):
        assert torch.equal(p1, p2)
    assert torch.allclose(fresh(grid, step_progress), expected)
    # Zero grid (all denominators empty) still yields a finite scalar.
    zero_value = critic(
        torch.zeros(1, CRITIC_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE),
        torch.zeros(1),
    )
    assert torch.isfinite(zero_value).all()


def test_actor_outputs_independent_of_critic_architecture():
    inputs = _realistic_inputs((2, 3), seed=7)
    torch.manual_seed(30)
    legacy_actor = ActorNetwork(
        NetworkConfig(actor_architecture="ego", critic_architecture="legacy")
    )
    torch.manual_seed(30)
    summary_actor = ActorNetwork(
        NetworkConfig(actor_architecture="ego", critic_architecture="summary")
    )
    assert torch.allclose(legacy_actor(*inputs), summary_actor(*inputs))

    # Also identical when the same actor weights are copied across.
    summary_actor.load_state_dict(legacy_actor.state_dict())
    assert torch.allclose(legacy_actor(*inputs), summary_actor(*inputs))
