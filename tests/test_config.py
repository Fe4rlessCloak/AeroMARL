import argparse
from pathlib import Path

import pytest

from aeromarl.config import (
    Config,
    RewardWeights,
    add_config_arguments,
    config_from_args,
    load_config,
)


def test_default_yaml_has_agreed_defaults():
    config = load_config()

    assert config.size == 16
    assert config.wall_density == 0.15
    assert config.drones == 3
    assert config.survivors == 3
    assert config.sensor_radius == 3
    assert config.step_limit == 200
    assert config.seed is None
    assert config.rewards == RewardWeights(
        survivor=10.0,
        new_coverage=0.1,
        step=-0.01,
        collision=-0.5,
    )


def test_yaml_file_can_override_defaults(tmp_path: Path):
    custom = tmp_path / "custom.yaml"
    custom.write_text("size: 8\ndrones: 2\nrewards:\n  step: -0.02\n")

    config = load_config(custom)

    assert config.size == 8
    assert config.drones == 2
    assert config.survivors == 3
    assert config.rewards.step == -0.02
    assert config.rewards.survivor == 10.0


def test_load_config_applies_overrides_and_ignores_none():
    config = load_config(overrides={"size": 20, "wall_density": 0.2, "seed": None})

    assert config.size == 20
    assert config.wall_density == 0.2
    assert config.seed is None


def test_load_config_rejects_unknown_override():
    with pytest.raises(ValueError):
        load_config(overrides={"not_a_setting": 1})


def test_cli_overrides_change_settings():
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    args = parser.parse_args(
        [
            "--size",
            "20",
            "--wall-density",
            "0.25",
            "--drones",
            "4",
            "--survivors",
            "2",
            "--sensor-radius",
            "2",
            "--steps",
            "150",
            "--seed",
            "7",
            "--survivor-reward",
            "5.0",
            "--coverage-reward",
            "0.2",
            "--step-cost",
            "-0.05",
            "--collision-penalty",
            "-1.0",
        ]
    )

    config = config_from_args(args)

    assert config.size == 20
    assert config.wall_density == 0.25
    assert config.drones == 4
    assert config.survivors == 2
    assert config.sensor_radius == 2
    assert config.step_limit == 150
    assert config.seed == 7
    assert config.rewards == RewardWeights(
        survivor=5.0,
        new_coverage=0.2,
        step=-0.05,
        collision=-1.0,
    )


def test_cli_without_overrides_uses_yaml_defaults():
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)

    config = config_from_args(parser.parse_args([]))

    assert config == Config()


@pytest.mark.parametrize(
    "field", ["survivor", "new_coverage", "step", "collision"]
)
@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf")]
)
def test_reward_weights_reject_non_finite_values(field, value):
    with pytest.raises(ValueError, match=field):
        RewardWeights(**{field: value})


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), float("-inf")]
)
def test_config_rejects_non_finite_wall_density(value):
    with pytest.raises(ValueError, match="wall_density"):
        load_config(overrides={"wall_density": value})


@pytest.mark.parametrize(
    "flag", ["--survivor-reward", "--coverage-reward", "--step-cost", "--collision-penalty"]
)
def test_cli_rejects_non_finite_reward_values(flag):
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    args = parser.parse_args([flag, "nan"])

    with pytest.raises(ValueError, match="finite"):
        config_from_args(args)
