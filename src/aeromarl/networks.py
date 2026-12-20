"""PyTorch actor and centralized critic networks for Part 2 MAPPO.

The actor is a parameter-sharing feedforward CNN encoder with a small MLP
action head. Any number of leading batch dimensions is preserved, so the same
network maps ``(N, D, ...)`` batches of per-drone actor encodings to
``(N, D, 5)`` action logits and automatically shares parameters across every
drone. The critic is a separate feedforward CNN/MLP with one shared scalar
value head over the global critic encoding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn

from aeromarl.encoding import (
    ACTOR_MEMORY_CHANNELS,
    ACTOR_SENSOR_CHANNELS,
    CRITIC_CHANNELS,
    MAX_MAP_SIZE,
    MAX_SENSOR_WINDOW,
)
from aeromarl.env import DRONE_ACTIONS

_ARCHITECTURE_KEYS = (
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
)


def _validate_channels(value: Any, label: str) -> tuple[int, int]:
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{label} must be a pair of positive integers")
    try:
        channels = tuple(value)
    except TypeError as error:
        raise ValueError(
            f"{label} must be a pair of positive integers"
        ) from error
    if len(channels) != 2:
        raise ValueError(f"{label} must be a pair of positive integers")
    for channel in channels:
        if isinstance(channel, bool) or not isinstance(channel, int) or channel < 1:
            raise ValueError(f"{label} must be a pair of positive integers")
    return int(channels[0]), int(channels[1])


def _validate_positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class NetworkConfig:
    """Architecture settings needed to rebuild actor and critic networks.

    Input channels and padded grid/window sizes are fixed by the Part 2
    observation encoding. Conv channels and MLP hidden widths are configurable
    and stored in checkpoints so a saved policy can be reconstructed exactly.
    """

    actor_conv_channels: tuple[int, int] = (16, 16)
    sensor_conv_channels: tuple[int, int] = (16, 16)
    critic_conv_channels: tuple[int, int] = (16, 16)
    actor_hidden_dim: int = 64
    critic_hidden_dim: int = 64

    memory_channels: int = ACTOR_MEMORY_CHANNELS
    sensor_channels: int = ACTOR_SENSOR_CHANNELS
    critic_channels: int = CRITIC_CHANNELS
    map_size: int = MAX_MAP_SIZE
    sensor_window: int = MAX_SENSOR_WINDOW
    action_count: int = len(DRONE_ACTIONS)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "actor_conv_channels",
            _validate_channels(self.actor_conv_channels, "actor_conv_channels"),
        )
        object.__setattr__(
            self,
            "sensor_conv_channels",
            _validate_channels(
                self.sensor_conv_channels, "sensor_conv_channels"
            ),
        )
        object.__setattr__(
            self,
            "critic_conv_channels",
            _validate_channels(
                self.critic_conv_channels, "critic_conv_channels"
            ),
        )
        object.__setattr__(
            self,
            "actor_hidden_dim",
            _validate_positive_int(self.actor_hidden_dim, "actor_hidden_dim"),
        )
        object.__setattr__(
            self,
            "critic_hidden_dim",
            _validate_positive_int(self.critic_hidden_dim, "critic_hidden_dim"),
        )
        fixed = {
            "memory_channels": (self.memory_channels, ACTOR_MEMORY_CHANNELS),
            "sensor_channels": (self.sensor_channels, ACTOR_SENSOR_CHANNELS),
            "critic_channels": (self.critic_channels, CRITIC_CHANNELS),
            "map_size": (self.map_size, MAX_MAP_SIZE),
            "sensor_window": (self.sensor_window, MAX_SENSOR_WINDOW),
            "action_count": (self.action_count, len(DRONE_ACTIONS)),
        }
        for label, (actual, expected) in fixed.items():
            if (
                isinstance(actual, bool)
                or not isinstance(actual, int)
                or actual != expected
            ):
                raise ValueError(
                    f"unsupported {label} {actual!r}; this architecture requires "
                    f"{expected}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Return a checkpoint-safe mapping of all architecture settings."""

        return {
            "memory_channels": self.memory_channels,
            "sensor_channels": self.sensor_channels,
            "critic_channels": self.critic_channels,
            "map_size": self.map_size,
            "sensor_window": self.sensor_window,
            "action_count": self.action_count,
            "actor_conv_channels": list(self.actor_conv_channels),
            "sensor_conv_channels": list(self.sensor_conv_channels),
            "critic_conv_channels": list(self.critic_conv_channels),
            "actor_hidden_dim": self.actor_hidden_dim,
            "critic_hidden_dim": self.critic_hidden_dim,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "NetworkConfig":
        """Rebuild architecture settings, rejecting unknown/missing keys."""

        if not isinstance(data, Mapping):
            raise ValueError("architecture must be a mapping")
        keys = set(data)
        missing = set(_ARCHITECTURE_KEYS) - keys
        if missing:
            raise ValueError(
                "architecture is missing key(s): "
                + ", ".join(sorted(missing))
            )
        unknown = keys - set(_ARCHITECTURE_KEYS)
        if unknown:
            raise ValueError(
                "architecture has unknown key(s): "
                + ", ".join(sorted(unknown))
            )
        return cls(**{key: data[key] for key in _ARCHITECTURE_KEYS})


def _conv_output_size(size: int, stride: int = 1, padding: int = 1) -> int:
    return (size + 2 * padding - 3) // stride + 1


class ActorNetwork(nn.Module):
    """Parameter-sharing CNN actor producing five action logits per drone."""

    def __init__(self, config: NetworkConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else NetworkConfig()
        memory_channels, memory_channels_2 = self.config.actor_conv_channels
        sensor_channels, sensor_channels_2 = self.config.sensor_conv_channels

        self.memory_encoder = nn.Sequential(
            nn.Conv2d(
                self.config.memory_channels,
                memory_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                memory_channels,
                memory_channels_2,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
        )
        self.sensor_encoder = nn.Sequential(
            nn.Conv2d(
                self.config.sensor_channels,
                sensor_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                sensor_channels,
                sensor_channels_2,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(),
        )

        memory_side = _conv_output_size(
            _conv_output_size(self.config.map_size, stride=2), stride=2
        )
        sensor_side = _conv_output_size(self.config.sensor_window)
        feature_dim = (
            memory_channels_2 * memory_side * memory_side
            + sensor_channels_2 * sensor_side * sensor_side
            + 2
            + 1
        )
        hidden = self.config.actor_hidden_dim
        self.action_head = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.config.action_count),
        )

    def forward(
        self,
        memory: torch.Tensor,
        sensor: torch.Tensor,
        position: torch.Tensor,
        step_progress: torch.Tensor,
    ) -> torch.Tensor:
        """Map per-drone actor encodings to action logits.

        ``memory`` has shape ``(*batch, 3, 32, 32)``, ``sensor`` has shape
        ``(*batch, 4, 7, 7)``, ``position`` has shape ``(*batch, 2)``, and
        ``step_progress`` has shape ``(*batch)`` or ``(*batch, 1)``. Output
        logits have shape ``(*batch, 5)``.
        """

        leading = memory.shape[:-3]
        if sensor.shape[:-3] != leading:
            raise ValueError("memory and sensor batch dimensions must match")
        if position.shape[:-1] != leading or position.shape[-1] != 2:
            raise ValueError(
                "position must have shape (*batch, 2) matching memory"
            )
        progress = step_progress
        if progress.ndim == len(leading) + 1 and progress.shape[-1] == 1:
            progress = progress.squeeze(-1)
        if progress.shape != leading:
            raise ValueError(
                "step_progress must have shape (*batch) matching memory"
            )

        flat_memory = memory.reshape(-1, *memory.shape[-3:])
        flat_sensor = sensor.reshape(-1, *sensor.shape[-3:])
        memory_features = self.memory_encoder(flat_memory).reshape(
            flat_memory.shape[0], -1
        )
        sensor_features = self.sensor_encoder(flat_sensor).reshape(
            flat_sensor.shape[0], -1
        )
        flat_position = position.reshape(-1, 2)
        flat_progress = progress.reshape(-1, 1)
        features = torch.cat(
            [memory_features, sensor_features, flat_position, flat_progress],
            dim=-1,
        )
        logits = self.action_head(features)
        return logits.reshape(*leading, self.config.action_count)


class CriticNetwork(nn.Module):
    """Centralized CNN/MLP critic producing one scalar value per global state."""

    def __init__(self, config: NetworkConfig | None = None) -> None:
        super().__init__()
        self.config = config if config is not None else NetworkConfig()
        critic_channels, critic_channels_2 = self.config.critic_conv_channels

        self.grid_encoder = nn.Sequential(
            nn.Conv2d(
                self.config.critic_channels,
                critic_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
            nn.Conv2d(
                critic_channels,
                critic_channels_2,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.ReLU(),
        )
        grid_side = _conv_output_size(
            _conv_output_size(self.config.map_size, stride=2), stride=2
        )
        feature_dim = critic_channels_2 * grid_side * grid_side + 1
        hidden = self.config.critic_hidden_dim
        self.value_head = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        grid: torch.Tensor,
        step_progress: torch.Tensor,
    ) -> torch.Tensor:
        """Map global critic encodings to one scalar value per example.

        ``grid`` has shape ``(*batch, 6, 32, 32)`` and ``step_progress`` has
        shape ``(*batch)`` or ``(*batch, 1)``. Output values have shape
        ``(*batch)``.
        """

        leading = grid.shape[:-3]
        progress = step_progress
        if progress.ndim == len(leading) + 1 and progress.shape[-1] == 1:
            progress = progress.squeeze(-1)
        if progress.shape != leading:
            raise ValueError(
                "step_progress must have shape (*batch) matching grid"
            )

        flat_grid = grid.reshape(-1, *grid.shape[-3:])
        grid_features = self.grid_encoder(flat_grid).reshape(
            flat_grid.shape[0], -1
        )
        flat_progress = progress.reshape(-1, 1)
        features = torch.cat([grid_features, flat_progress], dim=-1)
        values = self.value_head(features)
        return values.reshape(leading)
