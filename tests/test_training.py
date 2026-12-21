import argparse
import csv
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aeromarl import (
    PPOConfig,
    config_to_dict,
    load_checkpoint,
    preset_config,
)
from aeromarl.adapter import TrainingEnvAdapter
from aeromarl.networks import NetworkConfig
from aeromarl.training import (
    FULL_TRAINING_MIN_CUDA_MEMORY_BYTES,
    _explained_variance,
    SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS,
    TrainingConfig,
    add_training_arguments,
    load_training_config,
    run_training,
    training_config_from_args,
    validate_training_device_and_budget,
    validation_rank_key,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO_ROOT / "scripts" / "train.py"


def training_smoke_devices():
    devices = ["cpu"]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    return devices


def tiny_network_config():
    return NetworkConfig(
        actor_conv_channels=(4, 4),
        sensor_conv_channels=(4, 4),
        critic_conv_channels=(4, 4),
        actor_hidden_dim=8,
        critic_hidden_dim=8,
    )


def tiny_training_config(**overrides):
    values = {
        "preset": "default",
        "seed": 0,
        "total_environment_steps": 4,
        "num_envs": 2,
        "rollout_steps": 2,
        "epochs": 1,
        "minibatches": 1,
        "learning_rate": 1e-3,
        "validation_interval_steps": 2,
        "validation_scenario_count": 1,
    }
    values.update(overrides)
    return TrainingConfig(**values)


def run_tiny_training(tmp_path, *, name="run", device="cpu", **overrides):
    return run_training(
        tiny_training_config(**overrides),
        device=device,
        results_dir=tmp_path / name,
        code_commit="test-commit",
        network_config=tiny_network_config(),
    )


def mock_cuda_device(monkeypatch, total_memory_bytes):
    properties = SimpleNamespace(total_memory=total_memory_bytes)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device=None: properties,
    )


def metric_values(record):
    summary = record.summary
    return (
        summary.survivor_detection_rate.mean,
        summary.exploration_coverage.mean,
        summary.mission_efficiency.mean,
        summary.redundant_exploration.mean,
        summary.collision_frequency.mean,
    )


def test_training_config_exposes_budget_rollout_hyperparameters_and_cadence():
    config = TrainingConfig()

    assert config.preset == "default"
    assert config.seed == 0
    assert config.total_environment_steps > 0
    assert config.num_envs == 8
    assert config.rollout_steps == 64
    assert config.learning_rate == pytest.approx(3e-4)
    assert config.discount == pytest.approx(0.99)
    assert config.gae_lambda == pytest.approx(0.95)
    assert config.clip_range == pytest.approx(0.2)
    assert config.epochs == 4
    assert config.minibatches == 4
    assert config.entropy_coef == pytest.approx(0.01)
    assert config.value_coef == pytest.approx(0.5)
    assert config.max_grad_norm == pytest.approx(0.5)
    assert config.validation_interval_steps > 0
    assert config.validation_scenario_count == 30
    assert config.validate_at_start is True

    restored = TrainingConfig.from_dict(config.to_dict())
    assert restored == config
    ppo = config.ppo_config
    assert ppo.learning_rate == config.learning_rate
    assert ppo.discount == config.discount
    assert ppo.gae_lambda == config.gae_lambda


def test_training_config_inherits_ppo_defaults_from_ppo_config():
    assert TrainingConfig().ppo_config == PPOConfig()


def test_training_config_opt_in_field_defaults_and_round_trip():
    config = TrainingConfig(
        actor_architecture="ego_directional",
        critic_architecture="summary",
        normalize_advantages=True,
        separate_grad_clipping=True,
    )

    assert TrainingConfig.from_dict(config.to_dict()) == config
    defaults = TrainingConfig()
    assert defaults.actor_architecture == "legacy"
    assert defaults.critic_architecture == "legacy"
    assert defaults.normalize_advantages is False
    assert defaults.separate_grad_clipping is False


def test_training_config_from_dict_accepts_legacy_schema_without_new_fields():
    legacy_keys = {
        "preset", "seed", "total_environment_steps", "num_envs",
        "rollout_steps", "learning_rate", "discount", "gae_lambda",
        "clip_range", "epochs", "minibatches", "entropy_coef",
        "value_coef", "max_grad_norm", "validation_interval_steps",
        "validation_scenario_count", "validate_at_start",
    }
    legacy = {
        key: value
        for key, value in TrainingConfig().to_dict().items()
        if key in legacy_keys
    }
    assert set(legacy) == legacy_keys

    restored = TrainingConfig.from_dict(legacy)

    assert restored.actor_architecture == "legacy"
    assert restored.critic_architecture == "legacy"
    assert restored.normalize_advantages is False
    assert restored.separate_grad_clipping is False


@pytest.mark.parametrize(
    "overrides",
    [
        {"actor_architecture": "unknown"},
        {"actor_architecture": True},
        {"critic_architecture": "ego"},
        {"critic_architecture": None},
        {"normalize_advantages": "yes"},
        {"normalize_advantages": 1},
        {"separate_grad_clipping": 0},
    ],
)
def test_training_config_rejects_invalid_opt_in_fields(overrides):
    with pytest.raises(ValueError):
        TrainingConfig(**overrides)


def test_training_cli_arguments_wire_opt_in_fields(tmp_path):
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    args = parser.parse_args(
        [
            "--config", str(tmp_path / "missing-not-used.yaml"),
            "--actor-architecture", "ego",
            "--critic-architecture", "summary",
            "--normalize-advantages",
            "--separate-grad-clipping",
        ]
    )
    # training_config_from_args would load the YAML; point it at a real tiny
    # file via --config by writing one, to exercise the full CLI->YAML path.
    (tmp_path / "missing-not-used.yaml").write_text("seed: 3\n")

    config = training_config_from_args(args)

    assert config.actor_architecture == "ego"
    assert config.critic_architecture == "summary"
    assert config.normalize_advantages is True
    assert config.separate_grad_clipping is True


def test_legal_move_masking_defaults_off_and_round_trips():
    assert TrainingConfig().legal_move_masking is False

    enabled = TrainingConfig(legal_move_masking=True)
    assert enabled.legal_move_masking is True
    assert TrainingConfig.from_dict(enabled.to_dict()) == enabled


def test_training_config_from_dict_legacy_without_legal_move_masking():
    legacy = {
        key: value
        for key, value in TrainingConfig().to_dict().items()
        if key != "legal_move_masking"
    }

    restored = TrainingConfig.from_dict(legacy)

    assert restored.legal_move_masking is False


@pytest.mark.parametrize(
    "value", [1, 0, "yes", None]
)
def test_training_config_rejects_non_bool_legal_move_masking(value):
    with pytest.raises(ValueError):
        TrainingConfig(legal_move_masking=value)


def test_legal_move_masking_cli_opt_in_and_opt_out(tmp_path):
    parser = argparse.ArgumentParser()
    add_training_arguments(parser)
    yaml_path = tmp_path / "tiny.yaml"
    yaml_path.write_text("seed: 3\nlegal_move_masking: true\n")

    enabled = training_config_from_args(
        parser.parse_args(["--config", str(yaml_path)])
    )
    assert enabled.legal_move_masking is True

    disabled = training_config_from_args(
        parser.parse_args(
            ["--config", str(yaml_path), "--no-legal-move-masking"]
        )
    )
    assert disabled.legal_move_masking is False

    cli_enabled = training_config_from_args(
        parser.parse_args(
            ["--config", str(yaml_path), "--legal-move-masking"]
        )
    )
    assert cli_enabled.legal_move_masking is True


def test_resolve_network_config_uses_training_architectures_without_explicit():
    from aeromarl.training import _resolve_network_config

    config = TrainingConfig(
        actor_architecture="ego_directional", critic_architecture="summary"
    )

    resolved = _resolve_network_config(config, None)

    assert resolved.actor_architecture == "ego_directional"
    assert resolved.critic_architecture == "summary"


def test_resolve_network_config_explicit_config_wins():
    # The explicit seam wins; run_training persists the effective
    # (explicit) architectures in metadata/log/result.config, verified by
    # test_run_training_wires_training_config_architectures (and its
    # reverse-direction counterpart below).
    from aeromarl.training import _resolve_network_config

    explicit = tiny_network_config()
    config = TrainingConfig(
        actor_architecture="ego", critic_architecture="summary"
    )

    assert _resolve_network_config(config, explicit) is explicit


def test_run_training_wires_training_config_architectures(tmp_path):
    # Explicit tiny network carries the identifiers; the resolved config is
    # recorded in the checkpoint (explicit-injection seam wins by design).
    tiny = NetworkConfig(
        actor_conv_channels=(4, 4),
        sensor_conv_channels=(4, 4),
        critic_conv_channels=(4, 4),
        actor_hidden_dim=8,
        critic_hidden_dim=8,
        actor_architecture="ego",
        critic_architecture="summary",
    )
    result = run_training(
        tiny_training_config(),
        device="cpu",
        results_dir=tmp_path / "arch-wiring",
        code_commit="test-commit",
        network_config=tiny,
    )

    loaded = load_checkpoint(result.checkpoint_path)
    assert loaded.network_config.actor_architecture == "ego"
    assert loaded.network_config.critic_architecture == "summary"
    # Persisted metadata/log/result record the effective (injected)
    # architectures, superseding the TrainingConfig defaults ("legacy").
    assert loaded.metadata.training_config["actor_architecture"] == "ego"
    assert loaded.metadata.training_config["critic_architecture"] == "summary"
    assert result.config.actor_architecture == "ego"
    assert result.config.critic_architecture == "summary"
    payload = json.loads(result.log_json_path.read_text(encoding="utf-8"))
    assert payload["config"]["actor_architecture"] == "ego"
    assert payload["config"]["critic_architecture"] == "summary"
    assert payload["config"] == loaded.metadata.training_config


def test_run_training_persists_effective_architectures_over_config(tmp_path):
    # Reverse direction: TrainingConfig asks for ego/summary, but the
    # injected tiny network is legacy — persisted metadata must say legacy.
    result = run_training(
        tiny_training_config(
            actor_architecture="ego", critic_architecture="summary"
        ),
        device="cpu",
        results_dir=tmp_path / "effective-arch",
        code_commit="test-commit",
        network_config=tiny_network_config(),
    )

    loaded = load_checkpoint(result.checkpoint_path)
    assert loaded.network_config.actor_architecture == "legacy"
    assert loaded.network_config.critic_architecture == "legacy"
    assert loaded.metadata.training_config["actor_architecture"] == "legacy"
    assert loaded.metadata.training_config["critic_architecture"] == "legacy"
    assert result.config.actor_architecture == "legacy"
    assert result.config.critic_architecture == "legacy"
    payload = json.loads(result.log_json_path.read_text(encoding="utf-8"))
    assert payload["config"] == loaded.metadata.training_config


def test_run_training_persists_legal_move_masking_opt_in(tmp_path):
    result = run_tiny_training(
        tmp_path, name="masked-run", legal_move_masking=True
    )

    loaded = load_checkpoint(result.checkpoint_path)
    assert result.config.legal_move_masking is True
    assert loaded.legal_move_masking is True
    assert loaded.metadata.legal_move_masking is True
    assert loaded.metadata.training_config["legal_move_masking"] is True
    payload = json.loads(result.log_json_path.read_text(encoding="utf-8"))
    assert payload["config"]["legal_move_masking"] is True
    assert payload["config"] == loaded.metadata.training_config


def test_run_training_persists_legal_move_masking_default_off(tmp_path):
    result = run_tiny_training(tmp_path, name="unmasked-run")

    loaded = load_checkpoint(result.checkpoint_path)
    assert result.config.legal_move_masking is False
    assert loaded.legal_move_masking is False
    assert loaded.metadata.legal_move_masking is False
    assert loaded.metadata.training_config["legal_move_masking"] is False
    payload = json.loads(result.log_json_path.read_text(encoding="utf-8"))
    assert payload["config"]["legal_move_masking"] is False


def test_training_config_loads_yaml_and_applies_overrides(tmp_path: Path):
    yaml_path = tmp_path / "train.yaml"
    yaml_path.write_text(
        "preset: hard_medium\nseed: 7\ntotal_environment_steps: 128\n"
        "num_envs: 2\nrollout_steps: 4\nvalidation_scenario_count: 2\n"
    )

    config = load_training_config(
        yaml_path,
        overrides={"seed": 9, "learning_rate": 1e-3, "epochs": None},
    )

    assert config.preset == "hard_medium"
    assert config.seed == 9
    assert config.total_environment_steps == 128
    assert config.num_envs == 2
    assert config.rollout_steps == 4
    assert config.validation_scenario_count == 2
    assert config.learning_rate == pytest.approx(1e-3)
    assert config.epochs == 4


@pytest.mark.parametrize(
    "overrides",
    [
        {"preset": "unknown"},
        {"seed": -1},
        {"seed": True},
        {"total_environment_steps": 0},
        {"num_envs": 0},
        {"rollout_steps": 0},
        {"learning_rate": 0.0},
        {"discount": 1.5},
        {"gae_lambda": -0.1},
        {"clip_range": -0.1},
        {"epochs": 0},
        {"minibatches": 0},
        {"entropy_coef": -0.1},
        {"value_coef": -0.1},
        {"max_grad_norm": 0.0},
        {"validation_interval_steps": 0},
        {"validation_scenario_count": 0},
        {"validation_scenario_count": 31},
        {"validate_at_start": "yes"},
    ],
)
def test_training_config_rejects_invalid_values(overrides):
    with pytest.raises((ValueError, TypeError)):
        TrainingConfig(**overrides)


def test_training_config_rejects_unknown_yaml_keys(tmp_path: Path):
    yaml_path = tmp_path / "bad.yaml"
    yaml_path.write_text("not_a_setting: 1\n")
    with pytest.raises(ValueError, match="unknown"):
        load_training_config(yaml_path)


def test_full_training_budget_and_cuda_requirements_match_adr():
    # ADR-0002: full training is the recorded 300,000-step budget on CUDA
    # with at least 16 GB (decimal) nominal VRAM; CPU/MPS are smoke only.
    assert TrainingConfig().total_environment_steps == 300_000
    assert SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS == 10_000
    assert FULL_TRAINING_MIN_CUDA_MEMORY_BYTES == 16_000_000_000


@pytest.mark.parametrize(
    ("device", "steps"),
    [
        ("cpu", 1),
        ("cpu", SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS),
    ],
)
def test_validate_training_device_and_budget_allows_cpu_smoke_budgets(
    device, steps
):
    resolved = validate_training_device_and_budget(device, steps)

    assert resolved == torch.device(device)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_validate_training_device_and_budget_rejects_non_cuda_full_budgets(
    device, monkeypatch
):
    if device == "mps":
        monkeypatch.setattr(
            torch.backends.mps, "is_available", lambda: True, raising=False
        )

    with pytest.raises(ValueError, match="smoke"):
        validate_training_device_and_budget(
            device, SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS + 1
        )
    with pytest.raises(ValueError, match="CUDA"):
        validate_training_device_and_budget(device, 300_000)


@pytest.mark.parametrize(
    "total_memory_bytes",
    [
        FULL_TRAINING_MIN_CUDA_MEMORY_BYTES,
        16_773_218_304,  # RTX 4060 Ti nominal 16 GB (~15.6 GiB)
    ],
)
def test_validate_training_device_and_budget_allows_qualifying_cuda_full(
    total_memory_bytes, monkeypatch
):
    mock_cuda_device(monkeypatch, total_memory_bytes)

    resolved = validate_training_device_and_budget("cuda", 300_000)

    assert resolved == torch.device("cuda", 0)


@pytest.mark.parametrize(
    ("steps", "total_memory_bytes"),
    [
        (SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS + 1, 8_000_000_000),
        (300_000, FULL_TRAINING_MIN_CUDA_MEMORY_BYTES - 1),
    ],
)
def test_validate_training_device_and_budget_rejects_underqualified_cuda_full(
    steps, total_memory_bytes, monkeypatch
):
    mock_cuda_device(monkeypatch, total_memory_bytes)

    with pytest.raises(ValueError, match="16 GB"):
        validate_training_device_and_budget("cuda", steps)


@pytest.mark.parametrize(
    "steps",
    [1, SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS],
)
def test_validate_training_device_and_budget_allows_small_cuda_smoke(
    steps, monkeypatch
):
    mock_cuda_device(monkeypatch, 8_000_000_000)

    resolved = validate_training_device_and_budget("cuda", steps)

    assert resolved.type == "cuda"


@pytest.mark.parametrize("steps", [0, -1, True, 1.5, "4"])
def test_validate_training_device_and_budget_rejects_invalid_budgets(steps):
    with pytest.raises(ValueError, match="environment steps"):
        validate_training_device_and_budget("cpu", steps)


def test_run_training_rejects_full_cpu_budget_before_creating_artifacts(tmp_path):
    results_dir = tmp_path / "full_cpu_run"

    with pytest.raises(ValueError, match="smoke"):
        run_training(
            tiny_training_config(
                total_environment_steps=(
                    SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS + 1
                )
            ),
            device="cpu",
            results_dir=results_dir,
            code_commit="test-commit",
            network_config=tiny_network_config(),
        )

    assert not results_dir.exists()


def test_run_training_rejects_full_mps_budget_before_creating_artifacts(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        torch.backends.mps, "is_available", lambda: True, raising=False
    )
    results_dir = tmp_path / "full_mps_run"

    with pytest.raises(ValueError, match="smoke"):
        run_training(
            tiny_training_config(
                total_environment_steps=(
                    SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS + 1
                )
            ),
            device="mps",
            results_dir=results_dir,
            code_commit="test-commit",
            network_config=tiny_network_config(),
        )

    assert not results_dir.exists()


def test_run_training_rejects_underqualified_cuda_full_before_artifacts(
    tmp_path, monkeypatch
):
    mock_cuda_device(monkeypatch, 8_000_000_000)
    results_dir = tmp_path / "full_small_cuda_run"

    with pytest.raises(ValueError, match="16 GB"):
        run_training(
            tiny_training_config(
                total_environment_steps=(
                    SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS + 1
                )
            ),
            device="cuda",
            results_dir=results_dir,
            code_commit="test-commit",
            network_config=tiny_network_config(),
        )

    assert not results_dir.exists()


def test_train_cli_defaults_to_cuda_device():
    spec = importlib.util.spec_from_file_location(
        "aeromarl_train_script", TRAIN_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    parser = module.build_train_parser()

    assert parser.get_default("device") == "cuda"


def test_validation_rank_key_orders_detection_then_coverage_then_lower_efficiency():
    # Higher detection wins even with lower coverage/efficiency.
    better_detection = validation_rank_key(0.9, 0.1, 100.0, 10)
    worse_detection = validation_rank_key(0.8, 0.9, 1.0, 5)
    assert better_detection < worse_detection

    # Equal detection: higher coverage wins.
    better_coverage = validation_rank_key(0.9, 0.8, 100.0, 10)
    worse_coverage = validation_rank_key(0.9, 0.7, 1.0, 5)
    assert better_coverage < worse_coverage

    # Equal detection and coverage: lower mission efficiency wins.
    better_efficiency = validation_rank_key(0.9, 0.8, 20.0, 10)
    worse_efficiency = validation_rank_key(0.9, 0.8, 30.0, 5)
    assert better_efficiency < worse_efficiency

    # Missing mission efficiency (NaN) is worse than any finite value.
    no_efficiency = validation_rank_key(0.9, 0.8, math.nan, 10)
    assert better_efficiency < no_efficiency
    assert no_efficiency < validation_rank_key(0.9, 0.8, math.nan, 20)

    # Exact metric tie: earliest environment steps wins deterministically.
    earlier = validation_rank_key(0.9, 0.8, 20.0, 10)
    later = validation_rank_key(0.9, 0.8, 20.0, 20)
    assert earlier < later


@pytest.mark.parametrize("device", training_smoke_devices())
def test_run_training_smoke_writes_checkpoint_logs_csv_and_learning_curve(
    tmp_path, device
):
    result = run_tiny_training(
        tmp_path, name=f"run_{device}", device=device
    )
    results_dir = tmp_path / f"run_{device}"
    canonical_env_config = preset_config("default")

    assert result.environment_steps == 4
    assert result.total_environment_steps == 4
    assert result.seed == 0
    assert result.device == device
    assert result.code_commit == "test-commit"
    assert result.wall_clock_seconds >= 0.0
    assert math.isfinite(result.wall_clock_seconds)
    assert len(result.updates) == 1
    assert len(result.validations) == 2
    assert [record.environment_steps for record in result.validations] == [0, 4]

    update = result.updates[0]
    assert update.update == 1
    assert update.environment_steps == 4
    assert update.wall_clock_seconds >= 0.0
    for value in (
        update.actor_loss,
        update.value_loss,
        update.entropy_bonus,
        update.total_loss,
        update.grad_norm,
        update.actor_grad_norm,
        update.critic_grad_norm,
        update.approx_kl,
        update.clip_fraction,
        update.explained_variance,
        update.mean_reward,
        update.mean_return,
        update.mean_value,
    ):
        assert math.isfinite(value)

    for validation in result.validations:
        assert validation.seeds == (5000,)
        assert validation.episode_count == 1
        assert validation.wall_clock_seconds >= 0.0
        for value in metric_values(validation):
            assert math.isfinite(value) or math.isnan(value)
        assert math.isfinite(validation.summary.survivor_detection_rate.mean)
        assert math.isfinite(validation.summary.exploration_coverage.mean)
    assert update.explained_variance <= 1.0 + 1e-9

    expected_best = min(
        result.validations,
        key=lambda record: validation_rank_key(
            record.summary.survivor_detection_rate.mean,
            record.summary.exploration_coverage.mean,
            record.summary.mission_efficiency.mean,
            record.environment_steps,
        ),
    )
    assert result.best_validation == expected_best

    for path in (
        result.checkpoint_path,
        result.log_json_path,
        result.updates_csv_path,
        result.validation_csv_path,
        result.learning_curve_path,
    ):
        assert path.is_file()
        assert path.parent == results_dir
        assert path.stat().st_size > 0

    assert result.learning_curve_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    loaded = load_checkpoint(
        result.checkpoint_path,
        device=device,
        expected_preset="default",
        expected_config=canonical_env_config,
    )
    metadata = loaded.metadata
    assert metadata.preset == "default"
    assert metadata.training_seed == 0
    assert metadata.config == config_to_dict(canonical_env_config)
    assert metadata.training_config == result.config.to_dict()
    assert set(metadata.training_config) == set(result.config.to_dict())
    assert metadata.code_commit == "test-commit"
    assert metadata.device == device
    assert metadata.environment_steps == (
        result.best_validation.environment_steps
    )
    assert metadata.wall_clock_seconds == pytest.approx(
        result.best_validation.wall_clock_seconds
    )
    assert isinstance(metadata.timestamp, str) and metadata.timestamp

    payload = json.loads(
        result.log_json_path.read_text(encoding="utf-8"),
        parse_constant=lambda token: (_ for _ in ()).throw(
            AssertionError(f"non-standard JSON constant {token}")
        ),
    )
    assert payload["format"] == "aeromarl-training"
    assert payload["preset"] == "default"
    assert payload["seed"] == 0
    assert payload["device"] == "cpu"
    assert payload["code_commit"] == "test-commit"
    assert payload["environment_steps"] == 4
    assert payload["config"] == result.config.to_dict()
    assert payload["environment_config"] == config_to_dict(
        canonical_env_config
    )
    assert payload["validation_seeds"] == [5000]
    assert len(payload["updates"]) == 1
    assert len(payload["validations"]) == 2
    assert payload["best_validation"]["environment_steps"] == (
        result.best_validation.environment_steps
    )
    assert set(payload["updates"][0]) >= {
        "update",
        "environment_steps",
        "wall_clock_seconds",
        "actor_loss",
        "value_loss",
        "entropy_bonus",
        "total_loss",
        "grad_norm",
        "actor_grad_norm",
        "critic_grad_norm",
        "approx_kl",
        "clip_fraction",
        "explained_variance",
        "mean_return",
    }
    assert payload["updates"][0]["explained_variance"] == pytest.approx(
        update.explained_variance
    )

    with result.updates_csv_path.open(newline="", encoding="utf-8") as handle:
        update_rows = list(csv.DictReader(handle))
    assert len(update_rows) == 1
    assert list(update_rows[0]) == [
        "update",
        "environment_steps",
        "wall_clock_seconds",
        "samples",
        "epochs",
        "minibatches",
        "minibatch_updates",
        "actor_loss",
        "value_loss",
        "entropy_bonus",
        "total_loss",
        "grad_norm",
        "actor_grad_norm",
        "critic_grad_norm",
        "approx_kl",
        "clip_fraction",
        "explained_variance",
        "mean_reward",
        "mean_return",
        "mean_value",
    ]
    assert update_rows[0]["environment_steps"] == "4"
    assert float(update_rows[0]["actor_loss"]) == pytest.approx(
        update.actor_loss
    )
    for column in (
        "actor_grad_norm",
        "critic_grad_norm",
        "approx_kl",
        "clip_fraction",
        "explained_variance",
    ):
        assert float(update_rows[0][column]) == pytest.approx(
            getattr(update, column)
        )
    assert "wall_clock_seconds" in update_rows[0]
    assert "mean_return" in update_rows[0]

    with result.validation_csv_path.open(
        newline="", encoding="utf-8"
    ) as handle:
        validation_rows = list(csv.DictReader(handle))
    assert len(validation_rows) == 2
    assert [row["environment_steps"] for row in validation_rows] == ["0", "4"]
    for row in validation_rows:
        assert "survivor_detection_rate_mean" in row
        assert "exploration_coverage_mean" in row
        assert "mission_efficiency_mean" in row
        assert "wall_clock_seconds" in row


def test_explained_variance_matches_population_formula_and_constant_returns():
    values = torch.tensor([1.0, 2.0, 3.0])
    returns = torch.tensor([1.0, 2.0, 4.0])
    expected = 1.0 - float(
        (returns - values).var(correction=0) / returns.var(correction=0)
    )
    assert _explained_variance(values, returns) == pytest.approx(expected)
    assert _explained_variance(values, values.clone()) == pytest.approx(1.0)
    # Constant (and singleton) targets: defined finite sentinel 0.0.
    assert _explained_variance(values, torch.full((3,), 2.0)) == 0.0
    assert _explained_variance(torch.tensor([1.0]), torch.tensor([3.0])) == 0.0


def test_run_training_is_reproducible_for_the_same_seed(tmp_path):
    first = run_tiny_training(tmp_path, name="first", seed=5)
    second = run_tiny_training(tmp_path, name="second", seed=5)

    def update_signature(record):
        return (
            record.update,
            record.environment_steps,
            record.samples,
            record.actor_loss,
            record.value_loss,
            record.entropy_bonus,
            record.total_loss,
            record.grad_norm,
            record.actor_grad_norm,
            record.critic_grad_norm,
            record.approx_kl,
            record.clip_fraction,
            record.explained_variance,
            record.mean_reward,
            record.mean_return,
            record.mean_value,
        )

    def validation_signature(record):
        normalized_metrics = tuple(
            None if math.isnan(value) else value
            for value in metric_values(record)
        )
        return (
            record.environment_steps,
            record.seeds,
            record.episode_count,
            record.excluded_episode_count,
            normalized_metrics,
        )

    assert [update_signature(r) for r in first.updates] == [
        update_signature(r) for r in second.updates
    ]
    assert [validation_signature(r) for r in first.validations] == [
        validation_signature(r) for r in second.validations
    ]
    assert validation_signature(first.best_validation) == (
        validation_signature(second.best_validation)
    )

    loaded_first = load_checkpoint(first.checkpoint_path, device="cpu")
    loaded_second = load_checkpoint(second.checkpoint_path, device="cpu")
    for module in ("actor", "critic"):
        first_state = getattr(loaded_first, module).state_dict()
        second_state = getattr(loaded_second, module).state_dict()
        assert first_state.keys() == second_state.keys()
        for name in first_state:
            assert torch.equal(first_state[name], second_state[name])

    batch = TrainingEnvAdapter(
        preset_config("default"), num_envs=2
    ).reset([1, 2])
    assert torch.equal(
        loaded_first.deterministic_action_indices(batch.actor),
        loaded_second.deterministic_action_indices(batch.actor),
    )


def test_run_training_enables_deterministic_torch_settings(tmp_path):
    run_tiny_training(tmp_path, name="deterministic_flags", seed=5)

    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA GPU"
)
def test_run_training_cuda_is_reproducible_for_same_seed(tmp_path):
    first = run_tiny_training(
        tmp_path, name="cuda_first", device="cuda", seed=5
    )
    second = run_tiny_training(
        tmp_path, name="cuda_second", device="cuda", seed=5
    )

    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") in {
        ":4096:8",
        ":16:8",
    }

    def update_signature(record):
        return (
            record.update,
            record.environment_steps,
            record.samples,
            record.actor_loss,
            record.value_loss,
            record.entropy_bonus,
            record.total_loss,
            record.grad_norm,
            record.actor_grad_norm,
            record.critic_grad_norm,
            record.approx_kl,
            record.clip_fraction,
            record.explained_variance,
            record.mean_reward,
            record.mean_return,
            record.mean_value,
        )

    def validation_signature(record):
        normalized_metrics = tuple(
            None if math.isnan(value) else value
            for value in metric_values(record)
        )
        return (
            record.environment_steps,
            record.seeds,
            record.episode_count,
            record.excluded_episode_count,
            normalized_metrics,
        )

    assert [update_signature(r) for r in first.updates] == [
        update_signature(r) for r in second.updates
    ]
    assert [validation_signature(r) for r in first.validations] == [
        validation_signature(r) for r in second.validations
    ]
    assert validation_signature(first.best_validation) == (
        validation_signature(second.best_validation)
    )

    loaded_first = load_checkpoint(first.checkpoint_path, device="cpu")
    loaded_second = load_checkpoint(second.checkpoint_path, device="cpu")
    for module in ("actor", "critic"):
        first_state = getattr(loaded_first, module).state_dict()
        second_state = getattr(loaded_second, module).state_dict()
        assert first_state.keys() == second_state.keys()
        for name in first_state:
            assert torch.equal(first_state[name], second_state[name])


def test_validation_cadence_and_start_precheck_use_validation_split_only(tmp_path):
    result = run_tiny_training(
        tmp_path,
        name="cadence",
        total_environment_steps=8,
        rollout_steps=2,
        validation_interval_steps=4,
        validation_scenario_count=2,
        validate_at_start=True,
    )

    assert result.environment_steps == 8
    assert len(result.updates) == 2
    assert [record.environment_steps for record in result.validations] == [
        0,
        4,
        8,
    ]
    for record in result.validations:
        assert record.seeds == (5000, 5001)
        assert set(record.seeds) <= set(range(5000, 5030))

    no_precheck = run_tiny_training(
        tmp_path,
        name="no_precheck",
        total_environment_steps=8,
        rollout_steps=2,
        validation_interval_steps=4,
        validation_scenario_count=1,
        validate_at_start=False,
    )
    assert [record.environment_steps for record in no_precheck.validations] == [
        4,
        8,
    ]


def test_run_training_fails_fast_for_unavailable_device_before_artifacts(
    tmp_path, monkeypatch
):
    results_dir = tmp_path / "should_not_exist"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="CUDA"):
        run_training(
            tiny_training_config(),
            device="cuda",
            results_dir=results_dir,
            code_commit="test-commit",
            network_config=tiny_network_config(),
        )

    assert not results_dir.exists()


def test_run_training_rejects_invalid_device_and_unavailable_mps_early(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        torch.backends.mps, "is_available", lambda: False, raising=False
    )
    for device, match in (("not-a-device", "invalid device"), ("mps", "MPS")):
        results_dir = tmp_path / f"bad_{device}"
        with pytest.raises(ValueError, match=match):
            run_training(
                tiny_training_config(),
                device=device,
                results_dir=results_dir,
                code_commit="test-commit",
                network_config=tiny_network_config(),
            )
        assert not results_dir.exists()


def test_run_training_defaults_results_under_git_ignored_results_area(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    result = run_training(
        tiny_training_config(seed=2),
        device="cpu",
        code_commit="test-commit",
        network_config=tiny_network_config(),
    )

    assert result.checkpoint_path.parent == Path("results") / "train_default_seed_2"
    assert (tmp_path / result.checkpoint_path).is_file()


def run_train_cli(*args, cwd=REPO_ROOT, extra_env=None):
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, str(TRAIN_SCRIPT), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_training_checkpoint_metadata_records_selected_validation_state(
    tmp_path,
):
    result = run_tiny_training(
        tmp_path,
        name="selected",
        total_environment_steps=4,
        validation_interval_steps=4,
        learning_rate=1e-12,
        validate_at_start=True,
    )

    assert result.best_validation is result.validations[0]
    assert result.best_validation.environment_steps == 0
    assert result.environment_steps == 4
    loaded = load_checkpoint(result.checkpoint_path, device="cpu")
    assert loaded.metadata.environment_steps == 0
    assert loaded.metadata.environment_steps == (
        result.best_validation.environment_steps
    )
    assert loaded.metadata.wall_clock_seconds == pytest.approx(
        result.best_validation.wall_clock_seconds
    )
    assert loaded.metadata.wall_clock_seconds < result.wall_clock_seconds
    assert loaded.metadata.training_config == result.config.to_dict()


def test_training_cli_smoke_runs_from_config_and_writes_artifacts(tmp_path):
    config_yaml = tmp_path / "train.yaml"
    config_yaml.write_text(
        "preset: default\nseed: 1\ntotal_environment_steps: 4\n"
        "num_envs: 2\nrollout_steps: 2\nlearning_rate: 0.001\n"
        "discount: 0.99\ngae_lambda: 0.95\nclip_range: 0.2\n"
        "epochs: 1\nminibatches: 1\nentropy_coef: 0.01\n"
        "value_coef: 0.5\nmax_grad_norm: 0.5\n"
        "validation_interval_steps: 4\nvalidation_scenario_count: 1\n"
        "validate_at_start: true\n"
    )
    results_dir = tmp_path / "cli_results"

    completed = run_train_cli(
        "--config",
        str(config_yaml),
        "--seed",
        "3",
        "--device",
        "cpu",
        "--results-dir",
        str(results_dir),
    )

    assert completed.returncode == 0, completed.stderr
    assert "checkpoint" in completed.stdout.lower()
    checkpoint_path = results_dir / "checkpoint.pt"
    assert checkpoint_path.is_file()
    log_path = results_dir / "training_log.json"
    assert log_path.is_file()
    assert (results_dir / "updates.csv").is_file()
    assert (results_dir / "validation_metrics.csv").is_file()
    assert (results_dir / "learning_curves.png").is_file()
    canonical_config = preset_config("default")
    loaded = load_checkpoint(
        checkpoint_path,
        device="cpu",
        expected_preset="default",
        expected_config=canonical_config,
    )
    payload = json.loads(log_path.read_text(encoding="utf-8"))
    assert loaded.metadata.training_seed == 3
    assert loaded.metadata.environment_steps == (
        payload["best_validation"]["environment_steps"]
    )
    assert loaded.metadata.device == "cpu"
    assert loaded.metadata.config == config_to_dict(canonical_config)
    assert loaded.metadata.training_config == payload["config"]
    assert payload["environment_config"] == config_to_dict(canonical_config)


def test_training_cli_rejects_environment_config_override(tmp_path):
    env_yaml = tmp_path / "env.yaml"
    env_yaml.write_text(
        "size: 5\nwall_density: 0.0\ndrones: 2\nsurvivors: 1\n"
        "sensor_radius: 1\nstep_limit: 2\n"
    )
    results_dir = tmp_path / "cli_results"

    completed = run_train_cli(
        "--env-config",
        str(env_yaml),
        "--preset",
        "default",
        "--total-environment-steps",
        "4",
        "--device",
        "cpu",
        "--results-dir",
        str(results_dir),
    )

    assert completed.returncode != 0
    assert "unrecognized" in completed.stderr.lower()
    assert not results_dir.exists()


def test_training_cli_fails_fast_when_requested_accelerator_unavailable(tmp_path):
    results_dir = tmp_path / "cuda_results"

    completed = run_train_cli(
        "--preset",
        "default",
        "--total-environment-steps",
        "4",
        "--device",
        "cuda",
        "--results-dir",
        str(results_dir),
        extra_env={"CUDA_VISIBLE_DEVICES": ""},
    )

    assert completed.returncode != 0
    assert "CUDA" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not results_dir.exists()


def test_training_cli_rejects_full_cpu_budget_without_creating_artifacts(tmp_path):
    results_dir = tmp_path / "full_cpu_cli_results"

    completed = run_train_cli(
        "--preset",
        "default",
        "--device",
        "cpu",
        "--results-dir",
        str(results_dir),
    )

    assert completed.returncode != 0
    assert "smoke" in completed.stderr
    assert "CUDA" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not results_dir.exists()
