"""Deterministic fixed-shape actor and critic encodings for Part 2.

The encoder pads maps to :data:`MAX_MAP_SIZE` and sensor windows to
:data:`MAX_SENSOR_WINDOW` so one policy architecture can handle every
supported evaluation preset. Actor encodings use only a drone's own raw
observation (position, private memory, and current sensor snapshot) plus the
current step count; global ground truth, coverage, and frontier helpers are
never consulted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

from aeromarl.config import Config, load_config
from aeromarl.env import CELL_DRONE, CELL_OPEN, CELL_SURVIVOR, CELL_WALL

MAX_MAP_SIZE = 32
MAX_SENSOR_RADIUS = 3
MAX_SENSOR_WINDOW = 2 * MAX_SENSOR_RADIUS + 1

ACTOR_MEMORY_CHANNELS = 3
ACTOR_SENSOR_CHANNELS = 4
ACTOR_SENSOR_CHANNEL_WALL = 0
ACTOR_SENSOR_CHANNEL_SURVIVOR = 1
ACTOR_SENSOR_CHANNEL_OTHER_DRONE = 2
ACTOR_SENSOR_CHANNEL_VALID = 3

CRITIC_CHANNEL_WALL = 0
CRITIC_CHANNEL_OPEN = 1
CRITIC_CHANNEL_COVERED = 2
CRITIC_CHANNEL_DRONE = 3
CRITIC_CHANNEL_SURVIVOR_UNFOUND = 4
CRITIC_CHANNEL_SURVIVOR_FOUND = 5
CRITIC_CHANNELS = 6

# Neighbor cells in the 7x7 sensor window (center (3, 3)), in DRONE_ACTIONS
# order: up, down, left, right (see env.DRONE_ACTIONS).
MOVEMENT_NEIGHBOR_POSITIONS = ((2, 3), (4, 3), (3, 2), (3, 4))


def movement_neighbor_indices(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return sensor row and column indices in movement action order."""
    rows, cols = zip(*MOVEMENT_NEIGHBOR_POSITIONS)
    return torch.tensor(rows, device=device), torch.tensor(cols, device=device)


@dataclass(frozen=True)
class ActorEncoding:
    """Fixed-shape local features for one drone.

    ``memory`` has shape ``(3, MAX_MAP_SIZE, MAX_MAP_SIZE)`` with channels
    ``(known_open, known_wall, valid_cell_mask)``. ``sensor`` has shape
    ``(4, MAX_SENSOR_WINDOW, MAX_SENSOR_WINDOW)`` with channels
    ``(wall, survivor, other_drone, valid_window_mask)`` centered on the drone.
    ``position`` is normalized ``(row, column)`` and ``step_progress`` is the
    scalar ``steps / step_limit``.
    """

    memory: torch.Tensor
    sensor: torch.Tensor
    position: torch.Tensor
    step_progress: torch.Tensor


@dataclass(frozen=True)
class CriticEncoding:
    """Fixed-shape global training state for the centralized critic.

    ``grid`` has shape ``(CRITIC_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE)`` with
    channels ``(wall, open, covered, drone, survivor_unfound,
    survivor_found)``. ``step_progress`` is the scalar ``steps / step_limit``.
    """

    grid: torch.Tensor
    step_progress: torch.Tensor


def _normalize_step_progress(step: Any, step_limit: Any) -> torch.Tensor:
    if isinstance(step_limit, bool) or not isinstance(
        step_limit, (int, np.integer)
    ):
        raise ValueError("step_limit must be a positive integer")
    step_limit = int(step_limit)
    if step_limit < 1:
        raise ValueError("step_limit must be at least 1")
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)):
        raise ValueError("step must be a non-negative integer")
    step = int(step)
    if step < 0 or step > step_limit:
        raise ValueError(f"step must be between 0 and step_limit ({step_limit})")
    return torch.tensor(float(step) / float(step_limit), dtype=torch.float32)


def _square_array(value: Any, label: str) -> np.ndarray:
    array = np.asarray(value)
    if (
        array.ndim != 2
        or array.shape[0] != array.shape[1]
        or array.shape[0] < 1
    ):
        raise ValueError(f"{label} must be a non-empty square 2D grid")
    if array.shape[0] > MAX_MAP_SIZE:
        raise ValueError(
            f"{label} side length {array.shape[0]} exceeds maximum "
            f"supported map side {MAX_MAP_SIZE}"
        )
    return array


def _parse_position(value: Any, size: int) -> tuple[int, int]:
    try:
        row, col = value
    except (TypeError, ValueError) as error:
        raise ValueError("observation position must be a (row, col) pair") from error
    if (
        isinstance(row, bool)
        or isinstance(col, bool)
        or not isinstance(row, (int, np.integer))
        or not isinstance(col, (int, np.integer))
    ):
        raise ValueError("observation position coordinates must be integers")
    row, col = int(row), int(col)
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"observation position {(row, col)} is outside the map")
    return row, col


class ObservationEncoder:
    """Build deterministic fixed-shape actor and critic tensors."""

    def __init__(self, config: Config | None = None) -> None:
        self.config = config if config is not None else load_config()
        self.sensor_radius = self.config.sensor_radius
        self.step_limit = self.config.step_limit
        if self.sensor_radius > MAX_SENSOR_RADIUS:
            raise ValueError(
                f"sensor_radius {self.sensor_radius} exceeds maximum "
                f"supported radius {MAX_SENSOR_RADIUS}"
            )

    def encode_actor(
        self, observation: Mapping[str, Any], *, step: int
    ) -> ActorEncoding:
        """Encode one drone's raw local observation at ``step``."""

        memory = _square_array(observation["memory"], "observation memory")
        size = memory.shape[0]
        row, col = _parse_position(observation["position"], size)

        top = max(0, row - self.sensor_radius)
        bottom = min(size, row + self.sensor_radius + 1)
        left = max(0, col - self.sensor_radius)
        right = min(size, col + self.sensor_radius + 1)
        sensor = np.asarray(observation["sensor"])
        expected_shape = (bottom - top, right - left)
        if sensor.shape != expected_shape:
            raise ValueError(
                f"observation sensor shape {sensor.shape} does not match "
                f"expected clipped window shape {expected_shape}"
            )

        memory_tensor = torch.zeros(
            (ACTOR_MEMORY_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE),
            dtype=torch.float32,
        )
        memory_tensor[
            0, :size, :size
        ] = torch.from_numpy((memory == CELL_OPEN).astype(np.float32))
        memory_tensor[
            1, :size, :size
        ] = torch.from_numpy((memory == CELL_WALL).astype(np.float32))
        memory_tensor[2, :size, :size] = 1.0

        sensor_tensor = torch.zeros(
            (ACTOR_SENSOR_CHANNELS, MAX_SENSOR_WINDOW, MAX_SENSOR_WINDOW),
            dtype=torch.float32,
        )
        center = MAX_SENSOR_RADIUS
        for sensor_row in range(sensor.shape[0]):
            target_row = center + (top + sensor_row - row)
            for sensor_col in range(sensor.shape[1]):
                target_col = center + (left + sensor_col - col)
                value = int(sensor[sensor_row, sensor_col])
                sensor_tensor[
                    ACTOR_SENSOR_CHANNEL_VALID, target_row, target_col
                ] = 1.0
                if value == CELL_WALL:
                    sensor_tensor[
                        ACTOR_SENSOR_CHANNEL_WALL, target_row, target_col
                    ] = 1.0
                elif value == CELL_SURVIVOR:
                    sensor_tensor[
                        ACTOR_SENSOR_CHANNEL_SURVIVOR, target_row, target_col
                    ] = 1.0
                elif value == CELL_DRONE:
                    sensor_tensor[
                        ACTOR_SENSOR_CHANNEL_OTHER_DRONE,
                        target_row,
                        target_col,
                    ] = 1.0

        denominator = size - 1
        if denominator > 0:
            normalized_row = float(row) / float(denominator)
            normalized_col = float(col) / float(denominator)
        else:
            normalized_row = 0.0
            normalized_col = 0.0
        position_tensor = torch.tensor(
            [normalized_row, normalized_col], dtype=torch.float32
        )
        progress = _normalize_step_progress(step, self.step_limit)
        return ActorEncoding(
            memory=memory_tensor,
            sensor=sensor_tensor,
            position=position_tensor,
            step_progress=progress,
        )

    def encode_critic(
        self,
        info: Mapping[str, Any],
        *,
        step: int | None = None,
        step_limit: int | None = None,
    ) -> CriticEncoding:
        """Encode global training state from an environment info mapping.

        ``step`` and ``step_limit`` default to the values reported in
        ``info`` (falling back to the encoder's configured step limit).
        """

        walls = _square_array(info["walls"], "info walls").astype(bool)
        size = walls.shape[0]
        covered = np.asarray(info["covered"]).astype(bool)
        if covered.shape != walls.shape:
            raise ValueError(
                f"info covered shape {covered.shape} does not match walls "
                f"shape {walls.shape}"
            )

        grid = torch.zeros(
            (CRITIC_CHANNELS, MAX_MAP_SIZE, MAX_MAP_SIZE), dtype=torch.float32
        )
        grid[
            CRITIC_CHANNEL_WALL, :size, :size
        ] = torch.from_numpy(walls.astype(np.float32))
        grid[
            CRITIC_CHANNEL_OPEN, :size, :size
        ] = torch.from_numpy((~walls).astype(np.float32))
        grid[
            CRITIC_CHANNEL_COVERED, :size, :size
        ] = torch.from_numpy(covered.astype(np.float32))

        for cell in info["drone_positions"]:
            row, col = _parse_position(cell, size)
            grid[CRITIC_CHANNEL_DRONE, row, col] = 1.0

        found_survivors = {
            _parse_position(cell, size) for cell in info["found_survivors"]
        }
        for cell in info["survivors"]:
            row, col = _parse_position(cell, size)
            if (row, col) in found_survivors:
                grid[CRITIC_CHANNEL_SURVIVOR_FOUND, row, col] = 1.0
            else:
                grid[CRITIC_CHANNEL_SURVIVOR_UNFOUND, row, col] = 1.0

        resolved_step = info.get("steps", 0) if step is None else step
        if step_limit is None:
            resolved_limit = info.get("step_limit", self.step_limit)
        else:
            resolved_limit = step_limit
        progress = _normalize_step_progress(resolved_step, resolved_limit)
        return CriticEncoding(grid=grid, step_progress=progress)
