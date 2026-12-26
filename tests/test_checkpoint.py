import pytest
import torch

from aeromarl import (
    LearnedPolicy,
    Scenario,
    compute_episode_metrics,
    load_config,
    render_gif,
    run_episode,
)
from aeromarl.adapter import TrainingEnvAdapter
from aeromarl.checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    CheckpointError,
    CheckpointMetadata,
    current_code_commit,
    load_checkpoint,
    resolve_checkpoint,
    save_checkpoint,
    state_dict_to_cpu,
)
from aeromarl.config import config_to_dict
from support import (
    ScenarioEnv,
    make_test_metadata,
    make_test_policy,
    open_map,
)

make_policy = make_test_policy


def make_metadata(env_config, **overrides):
    values = {
        "preset": "default",
        "training_seed": 17,
        "code_commit": "abc123",
        "environment_steps": 1234,
        "wall_clock_seconds": 42.5,
        "timestamp": "2026-01-02T03:04:05+00:00",
    }
    values.update(overrides)
    return make_test_metadata(env_config, **values)


def load_payload(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save_payload(path, payload):
    torch.save(payload, path)


def test_checkpoint_round_trip_reproduces_deterministic_actions_and_metadata(
    tmp_path,
):
    policy = make_policy(seed=12)
    metadata = make_metadata(policy.env_config)
    checkpoint_path = tmp_path / "nested" / "policy.pt"

    written = save_checkpoint(checkpoint_path, policy, metadata)
    loaded = load_checkpoint(written, device="cpu")

    assert written == checkpoint_path
    assert checkpoint_path.is_file()
    assert isinstance(loaded, LearnedPolicy)
    assert loaded.metadata == metadata
    assert loaded.metadata.preset == "default"
    assert loaded.metadata.training_seed == 17
    assert loaded.metadata.config == config_to_dict(policy.env_config)
    assert loaded.metadata.code_commit == "abc123"
    assert loaded.metadata.device == "cpu"
    assert loaded.metadata.environment_steps == 1234
    assert loaded.metadata.wall_clock_seconds == 42.5
    assert loaded.metadata.timestamp == "2026-01-02T03:04:05+00:00"
    assert loaded.env_config == policy.env_config
    assert loaded.network_config == policy.network_config
    assert loaded.device == torch.device("cpu")

    for key, value in policy.actor.state_dict().items():
        assert torch.equal(value, loaded.actor.state_dict()[key])
    for key, value in policy.critic.state_dict().items():
        assert torch.equal(value, loaded.critic.state_dict()[key])

    batch = TrainingEnvAdapter(policy.env_config, num_envs=2).reset([1, 2])
    original_actions = policy.deterministic_action_indices(batch.actor)
    loaded_actions = loaded.deterministic_action_indices(batch.actor)
    assert torch.equal(original_actions, loaded_actions)

    env = ScenarioEnv(
        policy.env_config,
        Scenario(
            map=open_map(10),
            drone_starts=[(0, 0), (9, 9), (0, 9)],
            survivor_cells=[(5, 5)],
        ),
    )
    original_result = run_episode(env, policy, seed=21)
    loaded_result = run_episode(env, loaded, seed=21)
    assert original_result.actions == loaded_result.actions
    assert original_result.total_rewards == loaded_result.total_rewards


def test_state_dict_to_cpu_returns_detached_cpu_clone_snapshot():
    policy = make_policy(seed=13)
    if torch.cuda.is_available():
        policy.to("cuda")

    snapshot = state_dict_to_cpu(policy.actor)

    assert snapshot.keys() == policy.actor.state_dict().keys()
    for name, tensor in snapshot.items():
        assert tensor.device.type == "cpu"
        assert not tensor.requires_grad
        assert torch.equal(tensor, policy.actor.state_dict()[name].cpu())

    # The snapshot is a clone: later mutations on either side stay isolated.
    first_name = next(iter(snapshot))
    expected = snapshot[first_name].clone()
    with torch.no_grad():
        snapshot[first_name].add_(1.0)
    assert not torch.equal(snapshot[first_name], expected)
    assert torch.equal(
        policy.actor.state_dict()[first_name].cpu(), expected
    )


def test_checkpoint_save_uses_policy_metadata_when_omitted(tmp_path):
    policy = make_policy(seed=1)
    metadata = make_metadata(policy.env_config, preset="hard_medium")
    policy.metadata = metadata
    path = save_checkpoint(tmp_path / "policy.pt", policy)

    loaded = load_checkpoint(path, expected_preset="hard_medium")

    assert loaded.metadata == metadata


def test_checkpoint_metadata_defaults_timestamp_and_validates_fields(tmp_path):
    policy = make_policy(seed=2)
    metadata = make_metadata(policy.env_config, timestamp=None)
    assert isinstance(metadata.timestamp, str) and metadata.timestamp

    dumps = metadata.to_dict()
    assert CheckpointMetadata.from_dict(dumps) == metadata

    with pytest.raises(ValueError):
        make_metadata(policy.env_config, preset="")
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, training_seed=True)
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, environment_steps=-1)
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, wall_clock_seconds=-0.1)
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, wall_clock_seconds=float("nan"))
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, code_commit="")
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, device="")
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, config="not a mapping")
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, training_config="not a mapping")


def test_checkpoint_metadata_round_trips_full_training_config(tmp_path):
    policy = make_policy(seed=12)
    training_config = {
        "preset": "default",
        "seed": 17,
        "total_environment_steps": 100000,
        "num_envs": 8,
        "rollout_steps": 64,
        "learning_rate": 0.0003,
        "discount": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "epochs": 4,
        "minibatches": 4,
        "entropy_coef": 0.01,
        "value_coef": 0.5,
        "max_grad_norm": 0.5,
        "validation_interval_steps": 10000,
        "validation_scenario_count": 30,
        "validate_at_start": True,
    }
    metadata = make_metadata(
        policy.env_config, training_config=training_config
    )
    path = save_checkpoint(
        tmp_path / "policy.pt", policy, metadata
    )

    loaded = load_checkpoint(path)

    assert loaded.metadata.training_config == training_config
    assert loaded.metadata.to_dict()["training_config"] == training_config

    # Older metadata without the optional training_config key still loads.
    payload = load_payload(path)
    legacy_metadata = dict(payload["metadata"])
    legacy_metadata.pop("training_config")
    payload["metadata"] = legacy_metadata
    legacy_path = tmp_path / "legacy.pt"
    save_payload(legacy_path, payload)
    loaded_legacy = load_checkpoint(legacy_path)
    assert loaded_legacy.metadata.training_config is None


def test_checkpoint_metadata_snapshot_does_not_alias_caller_mapping(tmp_path):
    config = load_config(overrides={"step_limit": 5})
    config_dict = config_to_dict(config)
    training_dict = {"preset": "default", "seed": 1}
    metadata = make_metadata(
        config, config=config_dict, training_config=training_dict
    )
    config_dict["step_limit"] = 999
    training_dict["seed"] = 999

    assert metadata.config["step_limit"] == 5
    assert metadata.to_dict()["config"]["step_limit"] == 5
    assert metadata.training_config["seed"] == 1
    assert metadata.to_dict()["training_config"]["seed"] == 1


def test_checkpoint_load_transfers_to_requested_available_devices(tmp_path):
    policy = make_policy(seed=3)
    path = save_checkpoint(tmp_path / "policy.pt", policy, make_metadata(policy.env_config))
    batch = TrainingEnvAdapter(policy.env_config, num_envs=1).reset([0])
    expected = policy.deterministic_action_indices(batch.actor)

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    for device in devices:
        loaded = load_checkpoint(path, device=device)
        assert loaded.device.type == torch.device(device).type
        assert all(
            parameter.device.type == torch.device(device).type
            for parameter in loaded.actor.parameters()
        )
        assert all(
            parameter.device.type == torch.device(device).type
            for parameter in loaded.critic.parameters()
        )
        actions = loaded.deterministic_action_indices(batch.actor)
        assert actions.shape == expected.shape
        if device == "cpu":
            assert torch.equal(actions, expected)


def test_checkpoint_saved_with_cuda_device_metadata_loads_on_cpu(tmp_path):
    policy = make_policy(seed=4)
    path = save_checkpoint(
        tmp_path / "policy.pt",
        policy,
        make_metadata(policy.env_config, device="cuda:0"),
    )

    loaded = load_checkpoint(path, device="cpu")

    assert loaded.device == torch.device("cpu")
    assert loaded.metadata.device == "cuda:0"

    if torch.cuda.is_available():
        policy.to("cuda")
        cuda_path = save_checkpoint(
            tmp_path / "cuda_policy.pt",
            policy,
            make_metadata(policy.env_config, device="cuda:0"),
        )
        reloaded = load_checkpoint(cuda_path, device="cpu")
        assert reloaded.device == torch.device("cpu")
        batch = TrainingEnvAdapter(policy.env_config, num_envs=1).reset([5])
        assert torch.equal(
            policy.deterministic_action_indices(batch.actor).cpu(),
            reloaded.deterministic_action_indices(batch.actor),
        )


def test_checkpoint_loading_fails_clearly_for_missing_or_corrupt_file(tmp_path):
    with pytest.raises(CheckpointError, match="could not load checkpoint"):
        load_checkpoint(tmp_path / "missing.pt")

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_text("not a checkpoint")
    with pytest.raises(CheckpointError):
        load_checkpoint(corrupt)

    wrong_type = tmp_path / "list.pt"
    torch.save([1, 2, 3], wrong_type)
    with pytest.raises(CheckpointError, match="mapping"):
        load_checkpoint(wrong_type)


def test_checkpoint_loading_rejects_format_and_version_mismatches(tmp_path):
    policy = make_policy(seed=5)
    base_path = save_checkpoint(
        tmp_path / "base.pt", policy, make_metadata(policy.env_config)
    )
    base = load_payload(base_path)

    for key, value, message in (
        ("format", "other-format", "unsupported checkpoint format"),
        ("format_version", CHECKPOINT_VERSION + 1, "format version"),
        ("format_version", True, "format version"),
    ):
        payload = dict(base)
        payload[key] = value
        path = tmp_path / f"bad_{key}_{value}.pt"
        save_payload(path, payload)
        with pytest.raises(CheckpointError, match=message):
            load_checkpoint(path)

    payload = dict(base)
    del payload["architecture"]
    path = tmp_path / "missing_key.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="missing key"):
        load_checkpoint(path)

    payload = dict(base)
    payload["unexpected"] = 1
    path = tmp_path / "extra_key.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="unknown key"):
        load_checkpoint(path)


def test_checkpoint_loading_rejects_incompatible_architecture_and_weights(
    tmp_path,
):
    policy = make_policy(seed=6)
    base_path = save_checkpoint(
        tmp_path / "base.pt", policy, make_metadata(policy.env_config)
    )
    base = load_payload(base_path)

    payload = dict(base)
    payload["architecture"] = dict(base["architecture"], actor_hidden_dim=7)
    path = tmp_path / "bad_hidden.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="incompatible actor weights"):
        load_checkpoint(path)

    payload = dict(base)
    architecture = dict(base["architecture"])
    architecture["map_size"] = 16
    payload["architecture"] = architecture
    path = tmp_path / "bad_map_size.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="incompatible checkpoint architecture"):
        load_checkpoint(path)

    payload = dict(base)
    actor_state = dict(base["actor_state_dict"])
    actor_state.pop(next(iter(actor_state)))
    payload["actor_state_dict"] = actor_state
    path = tmp_path / "bad_weights.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="incompatible actor weights"):
        load_checkpoint(path)

    payload = dict(base)
    payload["critic_state_dict"] = "not a mapping"
    path = tmp_path / "bad_critic.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="weights must be mappings"):
        load_checkpoint(path)


@pytest.mark.parametrize(
    ("state_key", "label", "bad_value"),
    [
        ("actor_state_dict", "actor", float("nan")),
        ("actor_state_dict", "actor", float("inf")),
        ("critic_state_dict", "critic", float("nan")),
        ("critic_state_dict", "critic", float("-inf")),
    ],
)
def test_checkpoint_loading_rejects_non_finite_weights(
    tmp_path, state_key, label, bad_value
):
    policy = make_policy(seed=11)
    base_path = save_checkpoint(
        tmp_path / "base.pt", policy, make_metadata(policy.env_config)
    )
    base = load_payload(base_path)
    state = {
        name: tensor.clone() for name, tensor in base[state_key].items()
    }
    first_name = next(iter(state))
    state[first_name] = torch.full_like(state[first_name], bad_value)
    payload = dict(base)
    payload[state_key] = state
    path = tmp_path / f"non_finite_{label}_{state_key}.pt"
    save_payload(path, payload)

    with pytest.raises(CheckpointError, match=f"non-finite {label} weights"):
        load_checkpoint(path)


def test_checkpoint_loading_rejects_invalid_metadata_and_env_config(tmp_path):
    policy = make_policy(seed=7)
    base_path = save_checkpoint(
        tmp_path / "base.pt", policy, make_metadata(policy.env_config)
    )
    base = load_payload(base_path)

    payload = dict(base)
    metadata = dict(base["metadata"])
    metadata.pop("training_seed")
    payload["metadata"] = metadata
    path = tmp_path / "missing_metadata.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="metadata"):
        load_checkpoint(path)

    payload = dict(base)
    env_config = dict(base["env_config"])
    env_config.pop("step_limit")
    payload["env_config"] = env_config
    path = tmp_path / "missing_env_config.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="env_config"):
        load_checkpoint(path)

    payload = dict(base)
    env_config = dict(base["env_config"], size=64)
    payload["env_config"] = env_config
    path = tmp_path / "bad_size.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="maximum supported map size"):
        load_checkpoint(path)

    payload = dict(base)
    payload["env_config"] = "not a mapping"
    path = tmp_path / "bad_config_type.pt"
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="env_config"):
        load_checkpoint(path)


def test_checkpoint_loading_validates_expected_preset_and_config(tmp_path):
    policy = make_policy(seed=8, step_limit=5, sensor_radius=2)
    metadata = make_metadata(policy.env_config, preset="hard_large")
    path = save_checkpoint(
        tmp_path / "policy.pt", policy, metadata
    )

    loaded = load_checkpoint(
        path,
        expected_preset="hard_large",
        expected_config=policy.env_config,
    )
    assert loaded.metadata.preset == "hard_large"

    with pytest.raises(CheckpointError, match="preset"):
        load_checkpoint(path, expected_preset="default")

    wrong_config = load_config(
        overrides={
            "size": 16,
            "drones": 3,
            "survivors": 3,
            "sensor_radius": 2,
            "step_limit": 6,
        }
    )
    with pytest.raises(CheckpointError, match="step_limit"):
        load_checkpoint(path, expected_config=wrong_config)

    with pytest.raises(CheckpointError, match="step_limit"):
        load_checkpoint(path, expected_config={"step_limit": 6})

    with pytest.raises(CheckpointError, match="unknown environment"):
        load_checkpoint(path, expected_config={"not_a_setting": 1})


def test_checkpoint_loading_fails_fast_for_unavailable_device(tmp_path, monkeypatch):
    policy = make_policy(seed=9)
    path = save_checkpoint(
        tmp_path / "policy.pt", policy, make_metadata(policy.env_config)
    )

    with pytest.raises(ValueError, match="invalid device|unsupported device"):
        load_checkpoint(path, device="not-a-device")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        load_checkpoint(path, device="cuda")

    monkeypatch.setattr(
        torch.backends.mps, "is_available", lambda: False, raising=False
    )
    with pytest.raises(ValueError, match="MPS"):
        load_checkpoint(path, device="mps")


def test_loaded_untrained_policy_runs_runner_metrics_and_renderer(tmp_path):
    policy = make_policy(seed=10, step_limit=3, sensor_radius=1)
    path = save_checkpoint(
        tmp_path / "policy.pt",
        policy,
        make_metadata(policy.env_config, preset="default"),
    )
    loaded = load_checkpoint(path, device="cpu", expected_preset="default")
    env = ScenarioEnv(
        loaded.env_config,
        Scenario(
            map=open_map(5),
            drone_starts=[(0, 0), (4, 4), (0, 4)],
            survivor_cells=[(2, 2)],
        ),
    )

    result = run_episode(env, loaded, seed=7)
    metrics = compute_episode_metrics(result)
    gif_path = render_gif(
        result,
        tmp_path / "learned.gif",
        show_frontier_paths=False,
    )

    assert result.done
    assert all(
        action in ("up", "down", "left", "right", "stay")
        for transition in result.transitions
        for action in transition.actions
    )
    assert 0.0 <= metrics.survivor_detection_rate <= 1.0
    assert 0.0 <= metrics.exploration_coverage <= 1.0
    assert gif_path.is_file() and gif_path.stat().st_size > 0


def test_current_code_commit_returns_string(tmp_path):
    commit = current_code_commit(tmp_path)
    assert isinstance(commit, str) and commit


_V1_ARCHITECTURE_KEYS = {
    "memory_channels",
    "sensor_channels",
    "critic_channels",
    "map_size",
    "sensor_window",
    "action_count",
    "actor_conv_channels",
    "sensor_conv_channels",
    "critic_conv_channels",
    "actor_hidden_dim",
    "critic_hidden_dim",
}


def test_checkpoint_v2_round_trip(tmp_path):
    policy = make_policy(seed=21)
    path = save_checkpoint(
        tmp_path / "v2.pt", policy, make_metadata(policy.env_config)
    )

    payload = load_payload(path)
    assert payload["format_version"] == 2
    assert payload["architecture"]["actor_architecture"] == "legacy"
    assert payload["architecture"]["critic_architecture"] == "legacy"

    loaded = load_checkpoint(path)
    assert loaded.network_config == policy.network_config
    assert "action_head.0.weight" in loaded.actor.state_dict()


def test_checkpoint_v1_payload_loads_as_legacy(tmp_path):
    policy = make_policy(seed=22)
    v2_path = save_checkpoint(
        tmp_path / "v2.pt", policy, make_metadata(policy.env_config)
    )
    payload = load_payload(v2_path)
    # Genuine historical v1 shape: exact old architecture key set, version 1,
    # legacy state-dict names (actor.action_head / critic.value_head).
    payload["format_version"] = 1
    payload["architecture"] = {
        key: value
        for key, value in payload["architecture"].items()
        if key in _V1_ARCHITECTURE_KEYS
    }
    assert set(payload["architecture"]) == _V1_ARCHITECTURE_KEYS
    assert "action_head.0.weight" in payload["actor_state_dict"]
    v1_path = tmp_path / "v1.pt"
    save_payload(v1_path, payload)

    loaded = load_checkpoint(v1_path)

    assert loaded.network_config.actor_architecture == "legacy"
    assert loaded.network_config.critic_architecture == "legacy"
    assert loaded.network_config == policy.network_config
    for key, value in policy.actor.state_dict().items():
        assert torch.equal(value, loaded.actor.state_dict()[key])


def test_checkpoint_v1_rejects_non_historical_architecture_keys(tmp_path):
    policy = make_policy(seed=23)
    path = save_checkpoint(
        tmp_path / "base.pt", policy, make_metadata(policy.env_config)
    )
    payload = load_payload(path)
    payload["format_version"] = 1
    # Keep the v2 architecture keys in a v1 payload: not the historical set.
    v1_path = tmp_path / "v1_bad.pt"
    save_payload(v1_path, payload)
    with pytest.raises(CheckpointError, match="incompatible checkpoint architecture"):
        load_checkpoint(v1_path)

    payload2 = load_payload(path)
    payload2["format_version"] = 1
    payload2["architecture"] = {
        key: value
        for key, value in payload2["architecture"].items()
        if key in _V1_ARCHITECTURE_KEYS
    }
    del payload2["architecture"]["critic_hidden_dim"]
    v1_missing = tmp_path / "v1_missing.pt"
    save_payload(v1_missing, payload2)
    with pytest.raises(CheckpointError, match="incompatible checkpoint architecture"):
        load_checkpoint(v1_missing)


def test_checkpoint_v2_requires_complete_architecture_schema(tmp_path):
    policy = make_policy(seed=24)
    path = save_checkpoint(
        tmp_path / "base.pt", policy, make_metadata(policy.env_config)
    )
    payload = load_payload(path)
    del payload["architecture"]["critic_architecture"]
    bad_path = tmp_path / "v2_missing.pt"
    save_payload(bad_path, payload)
    with pytest.raises(CheckpointError, match="incompatible checkpoint architecture"):
        load_checkpoint(bad_path)


def test_checkpoint_rejects_unsupported_versions(tmp_path):
    policy = make_policy(seed=25)
    path = save_checkpoint(
        tmp_path / "base.pt", policy, make_metadata(policy.env_config)
    )
    for version in (0, 3, "2"):
        payload = load_payload(path)
        payload["format_version"] = version
        bad_path = tmp_path / f"bad_version_{version}.pt"
        save_payload(bad_path, payload)
        with pytest.raises(CheckpointError, match="format version"):
            load_checkpoint(bad_path)


@pytest.mark.parametrize("variant", [False, True])
def test_legal_move_masking_checkpoint_round_trip_within_variant(tmp_path, variant):
    policy = make_policy(seed=31, legal_move_masking=variant)
    metadata = make_metadata(
        policy.env_config, legal_move_masking=variant
    )
    path = save_checkpoint(
        tmp_path / f"variant_{variant}.pt", policy, metadata
    )

    loaded = load_checkpoint(
        path, expected_legal_move_masking=variant
    )

    assert loaded.legal_move_masking is variant
    assert loaded.metadata.legal_move_masking is variant
    assert loaded.metadata == metadata
    batch = TrainingEnvAdapter(policy.env_config, num_envs=2).reset(
        [1, 2]
    )
    assert torch.equal(
        policy.deterministic_action_indices(batch.actor),
        loaded.deterministic_action_indices(batch.actor),
    )


def test_legal_move_masking_mismatched_variant_load_fails_clearly(tmp_path):
    policy = make_policy(seed=32, legal_move_masking=True)
    metadata = make_metadata(policy.env_config, legal_move_masking=True)
    path = save_checkpoint(tmp_path / "masked.pt", policy, metadata)

    with pytest.raises(CheckpointError, match="legal_move_masking"):
        load_checkpoint(path, expected_legal_move_masking=False)

    unmasked = make_policy(seed=33)
    plain_path = save_checkpoint(
        tmp_path / "plain.pt",
        unmasked,
        make_metadata(unmasked.env_config),
    )
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        load_checkpoint(plain_path, expected_legal_move_masking=True)


def test_legal_move_masking_legacy_checkpoint_without_key_loads_unmasked(
    tmp_path,
):
    policy = make_policy(seed=34)
    path = save_checkpoint(
        tmp_path / "policy.pt", policy, make_metadata(policy.env_config)
    )
    payload = load_payload(path)
    legacy_metadata = dict(payload["metadata"])
    legacy_metadata.pop("legal_move_masking")
    payload["metadata"] = legacy_metadata
    legacy_path = tmp_path / "legacy.pt"
    save_payload(legacy_path, payload)

    loaded = load_checkpoint(legacy_path)

    assert loaded.legal_move_masking is False
    assert loaded.metadata.legal_move_masking is False


@pytest.mark.parametrize("variant", [False, True])
def test_legal_move_masking_load_rejects_training_config_disagreement(
    tmp_path, variant
):
    policy = make_policy(seed=34, legal_move_masking=variant)
    metadata = make_metadata(policy.env_config, legal_move_masking=variant)
    path = save_checkpoint(tmp_path / "policy.pt", policy, metadata)
    payload = load_payload(path)
    payload["metadata"]["training_config"] = {"legal_move_masking": not variant}
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        load_checkpoint(path)


def test_load_rejects_missing_masking_tag_with_masked_training_config(
    tmp_path,
):
    policy = make_policy(seed=34)
    path = save_checkpoint(
        tmp_path / "policy.pt", policy, make_metadata(policy.env_config)
    )
    payload = load_payload(path)
    legacy_metadata = dict(payload["metadata"])
    legacy_metadata.pop("legal_move_masking")
    legacy_metadata["training_config"] = {"legal_move_masking": True}
    payload["metadata"] = legacy_metadata
    legacy_path = tmp_path / "legacy.pt"
    save_payload(legacy_path, payload)

    with pytest.raises(CheckpointError, match="legal_move_masking"):
        load_checkpoint(legacy_path)


def test_legal_move_masking_resolve_checkpoint_mismatch(tmp_path):
    policy = make_policy(seed=35, legal_move_masking=True)
    config = policy.env_config

    resolved = resolve_checkpoint(
        policy,
        preset="default",
        config=config,
        expected_legal_move_masking=True,
    )
    assert resolved is policy

    with pytest.raises(CheckpointError, match="legal_move_masking"):
        resolve_checkpoint(
            policy,
            preset="default",
            config=config,
            expected_legal_move_masking=False,
        )

    metadata = make_metadata(config, legal_move_masking=True)
    path = save_checkpoint(tmp_path / "masked.pt", policy, metadata)
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        resolve_checkpoint(
            path,
            preset="default",
            config=config,
            expected_legal_move_masking=False,
        )
    loaded = resolve_checkpoint(
        path,
        preset="default",
        config=config,
        expected_legal_move_masking=True,
    )
    assert loaded.legal_move_masking is True


def test_save_checkpoint_rejects_metadata_variant_mismatch(tmp_path):
    policy = make_policy(seed=36, legal_move_masking=True)
    wrong_metadata = make_metadata(
        policy.env_config, legal_move_masking=False
    )
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        save_checkpoint(tmp_path / "bad.pt", policy, wrong_metadata)

    training_config = {"preset": "default", "legal_move_masking": False}
    clashing_metadata = make_metadata(
        policy.env_config,
        legal_move_masking=True,
        training_config=training_config,
    )
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        save_checkpoint(tmp_path / "bad2.pt", policy, clashing_metadata)


@pytest.mark.parametrize("variant,stored", [(False, 0), (True, 1)])
def test_integer_training_masking_tag_rejected_on_save_and_load(
    tmp_path, variant, stored
):
    policy = make_policy(seed=37, legal_move_masking=variant)
    config = {"legal_move_masking": stored}
    metadata = make_metadata(policy.env_config, legal_move_masking=variant)
    path = save_checkpoint(tmp_path / "policy.pt", policy, metadata)
    payload = load_payload(path)
    payload["metadata"]["training_config"] = config
    save_payload(path, payload)
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        load_checkpoint(path)
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        save_checkpoint(path, policy, payload["metadata"])


def test_legal_move_masking_metadata_and_policy_reject_non_bool():
    policy = make_policy(seed=37)
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, legal_move_masking=1)
    with pytest.raises(ValueError):
        make_metadata(policy.env_config, legal_move_masking="yes")
    with pytest.raises(ValueError):
        LearnedPolicy(
            env_config=policy.env_config, legal_move_masking=1
        )


def test_legal_move_masking_off_is_bit_identical_to_default():
    default_policy = make_policy(seed=38)
    explicit_off = make_policy(seed=38, legal_move_masking=False)
    batch = TrainingEnvAdapter(
        default_policy.env_config, num_envs=2
    ).reset([3, 4])

    assert torch.equal(
        default_policy.deterministic_action_indices(batch.actor),
        explicit_off.deterministic_action_indices(batch.actor),
    )
    default_sample = default_policy.stochastic_actions(
        batch.actor, generator=torch.Generator().manual_seed(7)
    )
    off_sample = explicit_off.stochastic_actions(
        batch.actor, generator=torch.Generator().manual_seed(7)
    )
    assert torch.equal(default_sample.actions, off_sample.actions)
    assert torch.equal(default_sample.log_probs, off_sample.log_probs)
    assert torch.equal(default_sample.entropies, off_sample.entropies)

    default_log_probs, default_entropies = default_policy.evaluate_actions(
        batch.actor, default_sample.actions
    )
    off_log_probs, off_entropies = explicit_off.evaluate_actions(
        batch.actor, off_sample.actions
    )
    assert torch.equal(default_log_probs, off_log_probs)
    assert torch.equal(default_entropies, off_entropies)
