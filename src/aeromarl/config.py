"""Configuration loading and command-line overrides."""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"

_REWARD_FIELDS = ("survivor", "new_coverage", "step", "collision")
_CONFIG_FIELDS = (
    "size",
    "wall_density",
    "drones",
    "survivors",
    "sensor_radius",
    "step_limit",
    "seed",
    "rewards",
)
_DIRECT_CONFIG_FIELDS = tuple(name for name in _CONFIG_FIELDS if name != "rewards")


@dataclass(frozen=True)
class RewardWeights:
    """Team reward weights for the four episode events."""

    survivor: float = 10.0
    new_coverage: float = 0.1
    step: float = -0.01
    collision: float = -0.5

    def __post_init__(self) -> None:
        for name in _REWARD_FIELDS:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                raise ValueError(f"reward weight {name} must be a finite number")


@dataclass(frozen=True)
class Config:
    """All tunable settings for an AeroMARL episode."""

    size: int = 16
    wall_density: float = 0.15
    drones: int = 3
    survivors: int = 3
    sensor_radius: int = 3
    step_limit: int = 200
    seed: int | None = None
    rewards: RewardWeights = field(default_factory=RewardWeights)

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("size must be at least 1")
        if (
            not math.isfinite(self.wall_density)
            or not 0.0 <= self.wall_density < 1.0
        ):
            raise ValueError("wall_density must be a finite number in [0, 1)")
        if self.drones < 1:
            raise ValueError("drones must be at least 1")
        if self.survivors < 0:
            raise ValueError("survivors must be non-negative")
        if self.sensor_radius < 0:
            raise ValueError("sensor_radius must be non-negative")
        if self.step_limit < 1:
            raise ValueError("step_limit must be at least 1")


def _read_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, Mapping):
        raise ValueError(f"config file {path} must contain a mapping")
    return dict(data)


def _as_reward_mapping(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("rewards must be a mapping")
    return dict(raw)


def _merge_rewards(base: Mapping[str, Any], override: Any) -> dict[str, Any]:
    merged = dict(base)
    merged.update(_as_reward_mapping(override))
    unknown = set(merged) - set(_REWARD_FIELDS)
    if unknown:
        raise ValueError(f"unknown reward setting(s): {', '.join(sorted(unknown))}")
    return merged


def _build_config(data: Mapping[str, Any]) -> Config:
    unknown = set(data) - set(_CONFIG_FIELDS)
    if unknown:
        raise ValueError(f"unknown configuration setting(s): {', '.join(sorted(unknown))}")
    values = {key: value for key, value in data.items() if key != "rewards"}
    rewards = _merge_rewards({}, data.get("rewards"))
    return Config(**values, rewards=replace(RewardWeights(), **rewards))


def config_to_dict(config: Config) -> dict[str, Any]:
    """Return a checkpoint/JSON-friendly mapping of every configuration field."""

    return {
        "size": config.size,
        "wall_density": config.wall_density,
        "drones": config.drones,
        "survivors": config.survivors,
        "sensor_radius": config.sensor_radius,
        "step_limit": config.step_limit,
        "seed": config.seed,
        "rewards": {
            "survivor": config.rewards.survivor,
            "new_coverage": config.rewards.new_coverage,
            "step": config.rewards.step,
            "collision": config.rewards.collision,
        },
    }


def config_from_dict(data: Mapping[str, Any]) -> Config:
    """Rebuild a :class:`Config` from a mapping produced by :func:`config_to_dict`."""

    if not isinstance(data, Mapping):
        raise ValueError("config must be a mapping")
    raw = dict(data)
    if "rewards" in raw:
        raw["rewards"] = _as_reward_mapping(raw["rewards"])
    return _build_config(raw)


def load_config(
    path: Path | str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Load settings from YAML, then apply non-None overrides on top."""

    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    data = _read_yaml(config_path)
    if "rewards" in data:
        data["rewards"] = _as_reward_mapping(data["rewards"])

    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            if key == "rewards":
                data["rewards"] = _merge_rewards(data.get("rewards") or {}, value)
            elif key not in _CONFIG_FIELDS:
                raise ValueError(f"unknown configuration setting(s): {key}")
            else:
                data[key] = value

    return _build_config(data)


def add_config_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register configuration flags on an argument parser. Unset flags default to None."""

    parser.add_argument("--config", type=Path, default=None, help="YAML config file")
    parser.add_argument("--size", type=int, default=None, help="map side length")
    parser.add_argument("--wall-density", dest="wall_density", type=float, default=None)
    parser.add_argument("--drones", type=int, default=None)
    parser.add_argument("--survivors", type=int, default=None)
    parser.add_argument("--sensor-radius", dest="sensor_radius", type=int, default=None)
    parser.add_argument("--steps", "--step-limit", dest="step_limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--survivor-reward", dest="survivor_reward", type=float, default=None)
    parser.add_argument("--coverage-reward", dest="coverage_reward", type=float, default=None)
    parser.add_argument("--step-cost", dest="step_cost", type=float, default=None)
    parser.add_argument(
        "--collision-penalty", dest="collision_penalty", type=float, default=None
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Build a standalone parser carrying only the configuration flags."""

    return add_config_arguments(argparse.ArgumentParser())


def config_from_args(args: argparse.Namespace) -> Config:
    """Build a Config from parsed CLI arguments."""

    overrides: dict[str, Any] = {
        name: getattr(args, name, None) for name in _DIRECT_CONFIG_FIELDS
    }
    reward_overrides = {
        "survivor": getattr(args, "survivor_reward", None),
        "new_coverage": getattr(args, "coverage_reward", None),
        "step": getattr(args, "step_cost", None),
        "collision": getattr(args, "collision_penalty", None),
    }
    reward_overrides = {
        key: value for key, value in reward_overrides.items() if value is not None
    }
    if reward_overrides:
        overrides["rewards"] = reward_overrides
    return load_config(getattr(args, "config", None), overrides=overrides)
