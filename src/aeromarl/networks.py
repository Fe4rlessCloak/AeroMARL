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
    CRITIC_CHANNEL_COVERED,
    CRITIC_CHANNEL_OPEN,
    CRITIC_CHANNEL_SURVIVOR_FOUND,
    CRITIC_CHANNEL_SURVIVOR_UNFOUND,
    MAX_MAP_SIZE,
    MAX_SENSOR_WINDOW,
)
from aeromarl.env import DRONE_ACTIONS
from aeromarl.validation import validate_positive_int

ACTOR_ARCHITECTURES = ("legacy", "ego", "ego_directional")
CRITIC_ARCHITECTURES = ("legacy", "summary")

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
    "actor_architecture",
    "critic_architecture",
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
    actor_architecture: str = "legacy"
    critic_architecture: str = "legacy"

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
            validate_positive_int(self.actor_hidden_dim, "actor_hidden_dim"),
        )
        object.__setattr__(
            self,
            "critic_hidden_dim",
            validate_positive_int(self.critic_hidden_dim, "critic_hidden_dim"),
        )
        if (
            not isinstance(self.actor_architecture, str)
            or self.actor_architecture not in ACTOR_ARCHITECTURES
        ):
            raise ValueError(
                f"unsupported actor_architecture {self.actor_architecture!r}; "
                f"expected one of {', '.join(ACTOR_ARCHITECTURES)}"
            )
        if (
            not isinstance(self.critic_architecture, str)
            or self.critic_architecture not in CRITIC_ARCHITECTURES
        ):
            raise ValueError(
                f"unsupported critic_architecture "
                f"{self.critic_architecture!r}; expected one of "
                f"{', '.join(CRITIC_ARCHITECTURES)}"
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
            "actor_architecture": self.actor_architecture,
            "critic_architecture": self.critic_architecture,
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


# Egocentric (Issue #22 P1) and learned directional head (P2) constants.
# The ego CNN stack (channels/spatial sizes) and the direction-embedding width
# are fixed by the P1/P2 spec; there are no NetworkConfig fields for them, so
# they live here rather than silently extending the frozen schema. Widths that
# do have config fields (projection/trunk/movement widths, sensor channels)
# are derived from NetworkConfig in ActorNetwork.
EGO_CROP_SIZE = 15
EGO_CONV_CHANNELS = (16, 24, 24)
DIRECTION_EMBEDDING_DIM = 8
# Neighbor cells in the 7x7 sensor window (center (3, 3)), in DRONE_ACTIONS
# order: up, down, left, right (see env.DRONE_ACTIONS).
MOVEMENT_NEIGHBOR_POSITIONS = ((2, 3), (4, 3), (3, 2), (3, 4))


def extract_egocentric_memory_crop(
    memory: torch.Tensor,
    position: torch.Tensor,
    crop_size: int = EGO_CROP_SIZE,
) -> torch.Tensor:
    """Extract a zero-padded egocentric crop of private memory around a drone.

    ``memory`` has shape ``(*batch, C, H, W)`` (channels ``(known_open,
    known_wall, valid_cell_mask)``, padded to square ``H == W``) and
    ``position`` has shape ``(*batch, 2)`` with normalized ``(row, col)`` in
    ``[0, 1]`` over the *valid* map. The valid map side is derived per example
    from the valid channel as ``memory[:, 2, :, 0].sum(-1)``; the integer
    center is ``round(position * (side - 1))`` per axis. The returned crop has
    shape ``(*batch, C, crop_size, crop_size)`` with the drone at its center;
    cells outside the valid map are zero (never index wraparound).

    Vectorized integer indexing (clamp + mask); no per-example Python loops.
    """

    if crop_size < 1 or crop_size % 2 == 0:
        raise ValueError("crop_size must be a positive odd integer")
    leading = memory.shape[:-3]
    if position.shape[:-1] != leading or position.shape[-1] != 2:
        raise ValueError("position must have shape (*batch, 2) matching memory")
    flat_memory = memory.reshape(-1, *memory.shape[-3:])
    batch, channels, height, width = flat_memory.shape
    flat_position = position.reshape(-1, 2)

    # Per-example valid map side from the first column of the valid channel.
    side = flat_memory[:, 2, :, 0].sum(dim=-1).round().long()
    side = side.clamp(min=1, max=min(height, width))

    center = (flat_position * (side - 1).to(flat_position.dtype).unsqueeze(-1)).round()
    center = center.long().clamp(min=0)
    center_row = center[:, 0].clamp(max=side - 1)
    center_col = center[:, 1].clamp(max=side - 1)

    offsets = (
        torch.arange(crop_size, device=memory.device) - crop_size // 2
    )
    rows = center_row.unsqueeze(-1) + offsets.unsqueeze(0)
    cols = center_col.unsqueeze(-1) + offsets.unsqueeze(0)
    valid_rows = (rows >= 0) & (rows < side.unsqueeze(-1)) & (rows < height)
    valid_cols = (cols >= 0) & (cols < side.unsqueeze(-1)) & (cols < width)
    clamped_rows = rows.clamp(min=0, max=height - 1)
    clamped_cols = cols.clamp(min=0, max=width - 1)

    row_index = (
        clamped_rows.unsqueeze(1).unsqueeze(-1).expand(batch, channels, crop_size, width)
    )
    gathered = torch.gather(flat_memory, 2, row_index)
    col_index = (
        clamped_cols.view(batch, 1, 1, crop_size)
        .expand(batch, channels, crop_size, crop_size)
    )
    gathered = torch.gather(gathered, 3, col_index)
    mask = (valid_rows.unsqueeze(-1) & valid_cols.unsqueeze(1)).unsqueeze(1)
    crop = gathered * mask.to(gathered.dtype)
    return crop.reshape(*leading, channels, crop_size, crop_size)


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
        # Dispatch-by-architecture is retained deliberately (construction and
        # forward branch independently; "ego_directional" is the fallthrough
        # else-branch): each architecture creates its modules under distinct
        # names/order, and a shared head builder would risk changing legacy/
        # ego/directional state-dict keys, shapes, or seeded init order. The
        # per-architecture branches below are the checkpoint-compat contract.
        if self.config.actor_architecture == "legacy":
            self.action_head = nn.Sequential(
                nn.Linear(feature_dim, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, self.config.action_count),
            )
            return

        # ego / ego_directional (P1/P2): project each branch to ``hidden``
        # features (64 by default), concat ego features too, then a wider
        # trunk. Defaults: 64 (memory) + 64 (ego) + 64 (sensor) + 2 + 1 = 195.
        memory_flat_dim = memory_channels_2 * memory_side * memory_side
        sensor_flat_dim = sensor_channels_2 * sensor_side * sensor_side
        ego_in, ego_mid, ego_out = EGO_CONV_CHANNELS
        ego_side = _conv_output_size(
            _conv_output_size(
                _conv_output_size(EGO_CROP_SIZE), stride=2
            ),
            stride=2,
        )
        ego_flat_dim = ego_out * ego_side * ego_side
        self.memory_projection = nn.Sequential(
            nn.Linear(memory_flat_dim, hidden), nn.ReLU()
        )
        self.ego_encoder = nn.Sequential(
            nn.Conv2d(
                self.config.memory_channels, ego_in, kernel_size=3, padding=1
            ),
            nn.ReLU(),
            nn.Conv2d(
                ego_in, ego_mid, kernel_size=3, stride=2, padding=1
            ),
            nn.ReLU(),
            nn.Conv2d(
                ego_mid, ego_out, kernel_size=3, stride=2, padding=1
            ),
            nn.ReLU(),
        )
        self.ego_projection = nn.Sequential(
            nn.Linear(ego_flat_dim, hidden), nn.ReLU()
        )
        self.sensor_projection = nn.Sequential(
            nn.Linear(sensor_flat_dim, hidden), nn.ReLU()
        )
        context_input_dim = 3 * hidden + 3
        if self.config.actor_architecture == "ego":
            self.action_head = nn.Sequential(
                nn.Linear(context_input_dim, 2 * hidden),
                nn.ReLU(),
                nn.Linear(2 * hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, self.config.action_count),
            )
            return
        trunk = nn.Sequential(
            nn.Linear(context_input_dim, 2 * hidden),
            nn.ReLU(),
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
        )

        # ego_directional (P2): the trunk output is the shared actor context;
        # each movement action gets a learned raw logit from a shared MLP over
        # context + raw neighbor sensor channels + learned neighbor CNN
        # features + a learned direction embedding. No masking/bias constants.
        # Default input width: 64 + 4 + 16 + 8 = 92.
        self.context_head = trunk
        self.direction_embedding = nn.Embedding(
            len(MOVEMENT_NEIGHBOR_POSITIONS), DIRECTION_EMBEDDING_DIM
        )
        movement_input_dim = (
            hidden
            + self.config.sensor_channels
            + sensor_channels_2
            + DIRECTION_EMBEDDING_DIM
        )
        self.movement_head = nn.Sequential(
            nn.Linear(movement_input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        stay_hidden = max(1, hidden // 2)
        self.stay_head = nn.Sequential(
            nn.Linear(hidden, stay_hidden),
            nn.ReLU(),
            nn.Linear(stay_hidden, 1),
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
        flat_position = position.reshape(-1, 2)
        flat_progress = progress.reshape(-1, 1)
        sensor_spatial = self.sensor_encoder(flat_sensor)
        sensor_features = sensor_spatial.reshape(flat_sensor.shape[0], -1)

        if self.config.actor_architecture == "legacy":
            features = torch.cat(
                [memory_features, sensor_features, flat_position, flat_progress],
                dim=-1,
            )
            logits = self.action_head(features)
            return logits.reshape(*leading, self.config.action_count)

        ego_crop = extract_egocentric_memory_crop(
            flat_memory, flat_position, crop_size=EGO_CROP_SIZE
        )
        ego_features = self.ego_encoder(ego_crop).reshape(
            flat_memory.shape[0], -1
        )
        context_features = torch.cat(
            [
                self.memory_projection(memory_features),
                self.ego_projection(ego_features),
                self.sensor_projection(sensor_features),
                flat_position,
                flat_progress,
            ],
            dim=-1,
        )
        if self.config.actor_architecture == "ego":
            logits = self.action_head(context_features)
            return logits.reshape(*leading, self.config.action_count)

        # ego_directional: learned per-direction raw logits + learned stay.
        context = self.context_head(context_features)
        rows = torch.tensor(
            [position_[0] for position_ in MOVEMENT_NEIGHBOR_POSITIONS],
            device=flat_sensor.device,
        )
        cols = torch.tensor(
            [position_[1] for position_ in MOVEMENT_NEIGHBOR_POSITIONS],
            device=flat_sensor.device,
        )
        # (B, channels, 4) -> (B, 4, channels), in DRONE_ACTIONS order.
        raw_neighbors = flat_sensor[:, :, rows, cols].permute(0, 2, 1)
        cnn_neighbors = sensor_spatial[:, :, rows, cols].permute(0, 2, 1)
        direction_ids = torch.arange(
            len(MOVEMENT_NEIGHBOR_POSITIONS), device=flat_sensor.device
        )
        embeddings = self.direction_embedding(direction_ids)
        embeddings = embeddings.unsqueeze(0).expand(
            context.shape[0], -1, -1
        )
        movement_input = torch.cat(
            [
                context.unsqueeze(1).expand(-1, len(MOVEMENT_NEIGHBOR_POSITIONS), -1),
                raw_neighbors,
                cnn_neighbors,
                embeddings,
            ],
            dim=-1,
        )
        movement_logits = self.movement_head(movement_input).squeeze(-1)
        stay_logit = self.stay_head(context)
        logits = torch.cat([movement_logits, stay_logit], dim=-1)
        return logits.reshape(*leading, self.config.action_count)


# Summary critic (Issue #22 P6) constants. There is no NetworkConfig field
# for the fusion MLP width (``critic_hidden_dim`` remains the legacy head
# width), so the P6 spec fixes both fusion hidden layers at 128 wide. The
# fusion input width itself is derived from NetworkConfig
# (``critic_conv_channels`` via the grid encoder, plus step progress and the
# three summary fractions below).
SUMMARY_CRITIC_HIDDEN_DIM = 128
SUMMARY_CRITIC_FUSION_FEATURES = 3


def critic_summary_features(grid: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compute centralized summary features from a critic grid.

    ``grid`` has shape ``(*batch, CRITIC_CHANNELS, H, W)`` (channels as in
    :mod:`aeromarl.encoding`). Returns a dict of tensors each with shape
    ``(*batch)``:

    - ``open_count`` / ``covered_count`` / ``unfound_count`` / ``found_count``:
      raw sums over the spatial dims of the ``open`` / ``covered`` /
      ``survivor_unfound`` / ``survivor_found`` channels.
    - ``coverage_fraction``: ``covered_count / open_count.clamp_min(1)``.
    - ``remaining_fraction``:
      ``unfound_count / (unfound_count + found_count).clamp_min(1)``.
    - ``normalized_unfound_count``: DEFINED here as
      ``(unfound_count / open_count.clamp_min(1)).clamp(0, 1)`` -- the share
      of open cells holding a still-unfound survivor, clamped to ``[0, 1]``
      (in valid encodings unfound survivors sit on open cells, so the raw
      ratio is already in that range; the clamp only guards degenerate
      synthetic grids, and the ``clamp_min(1)`` denominator keeps it finite
      when ``open_count == 0``).

    Denominators are clamped (never zero), so empty grids yield finite
    zeros rather than NaN. Sums are raw sums over the whole padded grid:
    valid ``ObservationEncoder`` critic grids are zero outside the valid
    map (the critic grid has no valid-cell channel to mask with), so the
    features are invariant to zero padding, while nonzero padding would
    contribute to the sums by construction. No information beyond the
    existing critic grid channels is used.
    """

    if grid.ndim < 3 or grid.shape[-3] != CRITIC_CHANNELS:
        raise ValueError(
            "grid must have shape (*batch, CRITIC_CHANNELS, H, W) matching "
            "the critic encoding"
        )
    open_count = grid[..., CRITIC_CHANNEL_OPEN, :, :].sum(dim=(-1, -2))
    covered_count = grid[..., CRITIC_CHANNEL_COVERED, :, :].sum(dim=(-1, -2))
    unfound_count = grid[
        ..., CRITIC_CHANNEL_SURVIVOR_UNFOUND, :, :
    ].sum(dim=(-1, -2))
    found_count = grid[
        ..., CRITIC_CHANNEL_SURVIVOR_FOUND, :, :
    ].sum(dim=(-1, -2))
    coverage_fraction = covered_count / open_count.clamp_min(1)
    remaining_fraction = unfound_count / (unfound_count + found_count).clamp_min(1)
    normalized_unfound_count = (
        unfound_count / open_count.clamp_min(1)
    ).clamp(0, 1)
    return {
        "open_count": open_count,
        "covered_count": covered_count,
        "unfound_count": unfound_count,
        "found_count": found_count,
        "coverage_fraction": coverage_fraction,
        "remaining_fraction": remaining_fraction,
        "normalized_unfound_count": normalized_unfound_count,
    }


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
        cnn_feature_dim = critic_channels_2 * grid_side * grid_side
        if self.config.critic_architecture == "summary":
            # P6 summary critic (training-only, ADR-0002): CNN features +
            # step progress + coverage/remaining/normalized-unfound
            # fractions -> MLP with two SUMMARY_CRITIC_HIDDEN_DIM-wide
            # (128) hidden layers -> scalar. The fusion width is a spec
            # constant (no NetworkConfig field for it); only derived
            # summary fractions are fused, never the raw counts.
            feature_dim = (
                cnn_feature_dim + 1 + SUMMARY_CRITIC_FUSION_FEATURES
            )
            hidden = SUMMARY_CRITIC_HIDDEN_DIM
        else:
            # Legacy: unchanged input width, widths, module order, and keys.
            feature_dim = cnn_feature_dim + 1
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
        if self.config.critic_architecture == "summary":
            summary = critic_summary_features(flat_grid)
            summary_features = torch.stack(
                [
                    summary["coverage_fraction"],
                    summary["remaining_fraction"],
                    summary["normalized_unfound_count"],
                ],
                dim=-1,
            )
            features = torch.cat(
                [grid_features, flat_progress, summary_features], dim=-1
            )
        else:
            features = torch.cat([grid_features, flat_progress], dim=-1)
        values = self.value_head(features)
        return values.reshape(leading)
