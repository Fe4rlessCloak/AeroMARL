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
    save_checkpoint,
)
from aeromarl.config import config_to_dict
from support import ScenarioEnv, open_map


def make_policy(seed=0, **overrides):
    torch.manual_seed(seed)
    config = load_config(
        overrides={
            "size": 16,
            "drones": 3,
            "survivors": 3,
            "sensor_radius": 3,
            "step_limit": 5,
            **overrides,
        }
    )
    return LearnedPolicy(env_config=config)


def make_metadata(env_config, **overrides):
    values = {
        "preset": "default",
        "training_seed": 17,
        "config": config_to_dict(env_config),
        "code_commit": "abc123",
        "device": "cpu",
        "environment_steps": 1234,
        "wall_clock_seconds": 42.5,
        "timestamp": "2026-01-02T03:04:05+00:00",
    }
    values.update(overrides)
    return CheckpointMetadata(**values)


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


def test_checkpoint_metadata_snapshot_does_not_alias_caller_mapping(tmp_path):
    config = load_config(overrides={"step_limit": 5})
    config_dict = config_to_dict(config)
    metadata = make_metadata(config, config=config_dict)
    config_dict["step_limit"] = 999

    assert metadata.config["step_limit"] == 5
    assert metadata.to_dict()["config"]["step_limit"] == 5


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
