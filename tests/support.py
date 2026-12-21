"""Shared helpers and deterministic fixtures for AeroMARL tests."""

from pathlib import Path

import numpy as np
import torch

from aeromarl import (
    AeroMARLEnv,
    CheckpointMetadata,
    LearnedPolicy,
    config_to_dict,
    load_config,
    preset_config,
    save_checkpoint,
)


class ScenarioEnv(AeroMARLEnv):
    """Environment that resets onto a fixed scenario unless overridden."""

    def __init__(self, config, scenario):
        super().__init__(config)
        self._scenario = scenario

    def reset(self, seed=None, scenario=None):
        return super().reset(
            seed=seed,
            scenario=scenario if scenario is not None else self._scenario,
        )


def open_map(size):
    return np.zeros((size, size), dtype=bool)


def make_test_config(**overrides):
    """Build the shared small test environment configuration."""

    values = {
        "size": 16,
        "drones": 3,
        "survivors": 3,
        "sensor_radius": 3,
        "step_limit": 5,
    }
    values.update(overrides)
    return load_config(overrides=values)


def make_test_policy(seed=0, *, legal_move_masking=False, **config_overrides):
    """Build a deterministically seeded learned policy for tests."""

    torch.manual_seed(seed)
    return LearnedPolicy(
        env_config=make_test_config(**config_overrides),
        legal_move_masking=legal_move_masking,
    )


def make_test_metadata(env_config, **overrides):
    """Build deterministic checkpoint metadata for tests."""

    values = {
        "preset": "default",
        "training_seed": 0,
        "config": config_to_dict(env_config),
        "code_commit": "test-commit",
        "device": "cpu",
        "environment_steps": 0,
        "wall_clock_seconds": 1.0,
        "timestamp": "2026-01-01T00:00:00+00:00",
    }
    values.update(overrides)
    return CheckpointMetadata(**values)


def make_test_checkpoint(
    tmp_path: Path,
    *,
    preset="default",
    seed=0,
    name="policy.pt",
    metadata_overrides=None,
    legal_move_masking=False,
):
    """Save a deterministic checkpoint for evaluation and playback tests."""

    config = preset_config(preset)
    overrides = dict(metadata_overrides or {})
    variant = overrides.pop("legal_move_masking", legal_move_masking)
    torch.manual_seed(seed)
    policy = LearnedPolicy(
        env_config=config, legal_move_masking=variant
    )
    metadata = make_test_metadata(
        config,
        preset=preset,
        training_seed=seed,
        legal_move_masking=variant,
        **overrides,
    )
    path = save_checkpoint(tmp_path / name, policy, metadata)
    return path, config, metadata
