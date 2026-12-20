"""AeroMARL search world: seeded maps, placement, reset, and observations."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from aeromarl.config import Config, load_config

CELL_UNKNOWN = -1
CELL_OPEN = 0
CELL_WALL = 1
CELL_SURVIVOR = 2
CELL_DRONE = 3

_MAX_BLOCK_SIZE = 3
_MAX_GENERATION_ATTEMPTS = 1000
_MAX_PLACEMENT_ATTEMPTS = 100

DRONE_ACTIONS = ("up", "down", "left", "right", "stay")
ACTION_DELTAS = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
    "stay": (0, 0),
}

Cell = tuple[int, int]


@dataclass(frozen=True)
class Scenario:
    """Explicit world layout used instead of random generation.

    ``map`` is a square 2D array where 0/False is an open cell and 1/True is a
    wall. ``drone_starts`` and ``survivor_cells`` are lists of ``(row, col)``.
    """

    map: Any
    drone_starts: Sequence[Cell]
    survivor_cells: Sequence[Cell]


def _sensor_bounds(
    position: Cell, radius: int, size: int
) -> tuple[int, int, int, int]:
    """Clipped ``(top, bottom, left, right)`` bounds of a sensor window."""

    row, col = position
    return (
        max(0, row - radius),
        min(size, row + radius + 1),
        max(0, col - radius),
        min(size, col + radius + 1),
    )


def sensor_window_cells(position: Cell, radius: int, size: int) -> list[Cell]:
    """Cells inside the clipped square sensor window centered on position."""

    top, bottom, left, right = _sensor_bounds(position, radius, size)
    return [(r, c) for r in range(top, bottom) for c in range(left, right)]


def _is_connected(walls: np.ndarray) -> bool:
    open_cells = ~walls
    total_open = int(open_cells.sum())
    if total_open == 0:
        return False
    size = walls.shape[0]
    start_flat = int(np.argmax(open_cells))
    start = (start_flat // size, start_flat % size)
    seen = np.zeros_like(walls, dtype=bool)
    seen[start] = True
    stack = [start]
    reached = 1
    while stack:
        row, col = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if (
                0 <= nr < size
                and 0 <= nc < size
                and open_cells[nr, nc]
                and not seen[nr, nc]
            ):
                seen[nr, nc] = True
                reached += 1
                stack.append((nr, nc))
    return reached == total_open


def _generate_walls(
    rng: np.random.Generator, size: int, target_walls: int
) -> np.ndarray:
    walls = np.zeros((size, size), dtype=bool)
    max_block = min(_MAX_BLOCK_SIZE, size)
    while int(walls.sum()) < target_walls:
        height = int(rng.integers(1, max_block + 1))
        width = int(rng.integers(1, max_block + 1))
        row = int(rng.integers(0, size - height + 1))
        col = int(rng.integers(0, size - width + 1))
        walls[row : row + height, col : col + width] = True
    return walls


def _flat_to_cell(flat: int, size: int) -> Cell:
    return (int(flat // size), int(flat % size))


def _place_agents(
    rng: np.random.Generator,
    walls: np.ndarray,
    n_drones: int,
    n_survivors: int,
    sensor_radius: int,
) -> tuple[list[Cell], list[Cell]] | None:
    size = walls.shape[0]
    open_flat = np.flatnonzero(~walls)
    if len(open_flat) < n_drones + n_survivors:
        return None
    for _ in range(_MAX_PLACEMENT_ATTEMPTS):
        drone_flat = rng.choice(open_flat, size=n_drones, replace=False)
        drone_starts = [
            _flat_to_cell(int(flat), size) for flat in np.atleast_1d(drone_flat)
        ]
        forbidden = np.zeros((size, size), dtype=bool)
        for position in drone_starts:
            for row, col in sensor_window_cells(position, sensor_radius, size):
                forbidden[row, col] = True
        eligible = np.array(
            [
                int(flat)
                for flat in open_flat
                if not forbidden[int(flat) // size, int(flat) % size]
            ],
            dtype=int,
        )
        if len(eligible) >= n_survivors:
            if n_survivors:
                survivor_flat = rng.choice(
                    eligible, size=n_survivors, replace=False
                )
                survivor_cells = [
                    _flat_to_cell(int(flat), size)
                    for flat in np.atleast_1d(survivor_flat)
                ]
            else:
                survivor_cells = []
            return drone_starts, survivor_cells
    return None


def _generate_world(rng: np.random.Generator, config: Config) -> Scenario:
    size = config.size
    target_walls = round(config.wall_density * size * size)
    for _ in range(_MAX_GENERATION_ATTEMPTS):
        walls = _generate_walls(rng, size, target_walls)
        if not _is_connected(walls):
            continue
        placement = _place_agents(
            rng, walls, config.drones, config.survivors, config.sensor_radius
        )
        if placement is None:
            continue
        drone_starts, survivor_cells = placement
        return Scenario(
            map=walls,
            drone_starts=drone_starts,
            survivor_cells=survivor_cells,
        )
    raise ValueError(
        "could not generate a connected map with valid drone and survivor "
        "placement for the configured settings"
    )


def _parse_cell(cell: Any, size: int, label: str) -> Cell:
    try:
        row, col = cell
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a (row, col) pair") from error
    if (
        isinstance(row, bool)
        or isinstance(col, bool)
        or not isinstance(row, (int, np.integer))
        or not isinstance(col, (int, np.integer))
    ):
        raise ValueError(f"{label} coordinates must be integers")
    row, col = int(row), int(col)
    if not (0 <= row < size and 0 <= col < size):
        raise ValueError(f"{label} {(row, col)} is outside the map")
    return row, col


def _validate_scenario(
    scenario: Scenario | Mapping[str, Any], sensor_radius: int
) -> Scenario:
    if isinstance(scenario, Scenario):
        raw_map = scenario.map
        raw_drone_starts = scenario.drone_starts
        raw_survivor_cells = scenario.survivor_cells
    elif isinstance(scenario, Mapping):
        missing = {"map", "drone_starts"} - set(scenario)
        if missing:
            raise ValueError(
                f"scenario is missing key(s): {', '.join(sorted(missing))}"
            )
        if "survivor_cells" in scenario:
            raw_survivor_cells = scenario["survivor_cells"]
        elif "survivors" in scenario:
            raw_survivor_cells = scenario["survivors"]
        else:
            raise ValueError("scenario is missing key(s): survivor_cells")
        raw_map = scenario["map"]
        raw_drone_starts = scenario["drone_starts"]
    else:
        raise TypeError("scenario must be a Scenario or a mapping")

    map_array = np.asarray(raw_map)
    if (
        map_array.ndim != 2
        or map_array.shape[0] != map_array.shape[1]
        or map_array.shape[0] < 1
    ):
        raise ValueError("scenario map must be a non-empty square 2D grid")
    if map_array.dtype.kind not in "biuf":
        raise ValueError("scenario map must contain 0/1 or boolean values")
    if not np.all((map_array == 0) | (map_array == 1)):
        raise ValueError(
            "scenario map must contain only 0 (open) and 1 (wall) values"
        )
    walls = map_array.astype(bool)
    size = walls.shape[0]

    drone_starts = [
        _parse_cell(cell, size, "drone start") for cell in raw_drone_starts
    ]
    if not drone_starts:
        raise ValueError("scenario must define at least one drone start")
    if len(set(drone_starts)) != len(drone_starts):
        raise ValueError("drone starts must be on distinct cells")

    survivor_cells = [
        _parse_cell(cell, size, "survivor cell") for cell in raw_survivor_cells
    ]
    if len(set(survivor_cells)) != len(survivor_cells):
        raise ValueError("survivor cells must be on distinct cells")

    for position in drone_starts:
        if walls[position]:
            raise ValueError(f"drone start {position} is on a wall")
    for position in survivor_cells:
        if walls[position]:
            raise ValueError(f"survivor cell {position} is on a wall")

    starting_windows = set()
    for position in drone_starts:
        starting_windows.update(sensor_window_cells(position, sensor_radius, size))
    for position in survivor_cells:
        if position in starting_windows:
            raise ValueError(
                f"survivor cell {position} is inside a drone's starting sensor window"
            )

    return Scenario(
        map=walls,
        drone_starts=drone_starts,
        survivor_cells=survivor_cells,
    )


@dataclass(frozen=True, eq=False)
class EnvSnapshot:
    """Opaque copy of an :class:`AeroMARLEnv`'s mutable episode state.

    Created by :meth:`AeroMARLEnv.snapshot` and consumed by
    :meth:`AeroMARLEnv.restore`. Equality is identity-based because the
    snapshot holds NumPy arrays; compare restored behaviour, not snapshots.
    """

    size: int
    sensor_radius: int
    walls: np.ndarray
    drone_positions: list[Cell]
    survivors: set[Cell]
    found_survivors: set[Cell]
    covered: np.ndarray
    memories: list[np.ndarray]
    open_cell_observations: int
    steps: int
    collisions: int
    drone_collisions: list[int]
    done: bool
    seed: int | None


class AeroMARLEnv:
    """Configurable seeded grid search world.

    Public state after :meth:`reset`: ``walls`` (True where wall),
    ``drone_positions``, ``survivors``, ``found_survivors``, ``covered``,
    ``memories``, and the episode counters.
    """

    def __init__(self, config: Config | None = None) -> None:
        self.config = config if config is not None else load_config()
        self.sensor_radius = self.config.sensor_radius
        self.size = self.config.size
        self.walls = np.zeros((self.size, self.size), dtype=bool)
        self.drone_positions: list[Cell] = []
        self.survivors: set[Cell] = set()
        self.found_survivors: set[Cell] = set()
        self.covered = np.zeros((self.size, self.size), dtype=bool)
        self.memories: list[np.ndarray] = []
        self.open_cell_observations = 0
        self.steps = 0
        self.collisions = 0
        self.drone_collisions: list[int] = []
        self.done = False
        self.seed: int | None = None

    def snapshot(self) -> EnvSnapshot:
        """Return an independent copy of the env's mutable episode state.

        The env owns which attributes constitute its state, so callers
        (e.g. the training adapter's rollback) do not need to copy or
        assign arbitrary simulator attributes themselves. ``config`` is
        not included: it is fixed for the env's lifetime.
        """

        return EnvSnapshot(
            size=self.size,
            sensor_radius=self.sensor_radius,
            walls=self.walls.copy(),
            drone_positions=list(self.drone_positions),
            survivors=set(self.survivors),
            found_survivors=set(self.found_survivors),
            covered=self.covered.copy(),
            memories=[memory.copy() for memory in self.memories],
            open_cell_observations=self.open_cell_observations,
            steps=self.steps,
            collisions=self.collisions,
            drone_collisions=list(self.drone_collisions),
            done=self.done,
            seed=self.seed,
        )

    def restore(self, snapshot: EnvSnapshot) -> None:
        """Restore state captured by :meth:`snapshot`.

        Mutable values are copied again on restore, so the snapshot stays
        valid for reuse and later env mutation cannot alias into it.
        """

        if not isinstance(snapshot, EnvSnapshot):
            raise TypeError(
                "restore() requires an EnvSnapshot from snapshot()"
            )
        self.size = snapshot.size
        self.sensor_radius = snapshot.sensor_radius
        self.walls = snapshot.walls.copy()
        self.drone_positions = list(snapshot.drone_positions)
        self.survivors = set(snapshot.survivors)
        self.found_survivors = set(snapshot.found_survivors)
        self.covered = snapshot.covered.copy()
        self.memories = [memory.copy() for memory in snapshot.memories]
        self.open_cell_observations = snapshot.open_cell_observations
        self.steps = snapshot.steps
        self.collisions = snapshot.collisions
        self.drone_collisions = list(snapshot.drone_collisions)
        self.done = snapshot.done
        self.seed = snapshot.seed

    def reset(
        self,
        seed: int | None = None,
        scenario: Scenario | Mapping[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Build the world and return starting observations and an info summary.

        With no survivors the episode is already done at reset (``done`` is
        True and no reward is paid).
        """

        resolved_seed = self.config.seed if seed is None else int(seed)
        if scenario is not None:
            layout = _validate_scenario(scenario, self.sensor_radius)
        else:
            if resolved_seed is None:
                raise ValueError(
                    "a seed is required when no explicit scenario is given"
                )
            rng = np.random.default_rng(resolved_seed)
            layout = _generate_world(rng, self.config)

        self.size = layout.map.shape[0]
        self.walls = layout.map
        self.drone_positions = list(layout.drone_starts)
        self.survivors = set(layout.survivor_cells)
        self.seed = resolved_seed

        self.found_survivors = set()
        self.covered = np.zeros((self.size, self.size), dtype=bool)
        self.memories = [
            np.full((self.size, self.size), CELL_UNKNOWN, dtype=np.int8)
            for _ in self.drone_positions
        ]
        self.open_cell_observations = 0
        self.steps = 0
        self.collisions = 0
        self.drone_collisions = [0] * len(self.drone_positions)
        # An episode ends when all survivors have been found; with no
        # survivors there are none left to find, so it is done immediately.
        self.done = len(self.survivors) == 0

        _, newly_found = self._apply_sensing()
        observations = [
            self._observation(index, newly_found)
            for index in range(len(self.drone_positions))
        ]
        info = self._build_info(rewards=[0.0] * len(self.drone_positions))
        return observations, info

    def _validate_actions(self, actions: Any) -> list[str]:
        n_drones = len(self.drone_positions)
        if isinstance(actions, (str, bytes, Mapping)):
            raise ValueError(
                "actions must be a sequence with one action per drone, not a "
                "string or mapping"
            )
        try:
            action_list = list(actions)
        except TypeError as error:
            raise ValueError(
                "actions must be a sequence with one action per drone"
            ) from error
        if len(action_list) != n_drones:
            raise ValueError(
                f"expected {n_drones} action(s), one per drone, "
                f"got {len(action_list)}"
            )
        for index, action in enumerate(action_list):
            if not isinstance(action, str) or action not in ACTION_DELTAS:
                allowed = ", ".join(repr(name) for name in DRONE_ACTIONS)
                raise ValueError(
                    f"invalid action {action!r} for drone {index}; "
                    f"expected one of {allowed}"
                )
        return action_list

    def _resolve_moves(
        self, actions: Sequence[str]
    ) -> tuple[list[Cell], list[bool]]:
        targets: list[Cell] = []
        collided = [False] * len(self.drone_positions)
        occupied_at_start = set(self.drone_positions)
        for index, (position, action) in enumerate(
            zip(self.drone_positions, actions)
        ):
            if action == "stay":
                targets.append(position)
                continue
            dr, dc = ACTION_DELTAS[action]
            target = (position[0] + dr, position[1] + dc)
            if (
                not (0 <= target[0] < self.size and 0 <= target[1] < self.size)
                or self.walls[target]
                or target in occupied_at_start
            ):
                collided[index] = True
                targets.append(position)
            else:
                targets.append(target)

        target_counts = Counter(
            target
            for target, did_collide in zip(targets, collided)
            if not did_collide
        )
        for index, (position, target) in enumerate(
            zip(self.drone_positions, targets)
        ):
            if not collided[index] and target_counts[target] > 1:
                collided[index] = True
                targets[index] = position
        return targets, collided

    def step(
        self, actions: Sequence[str]
    ) -> tuple[list[dict[str, Any]], list[float], bool, dict[str, Any]]:
        """Advance the world by one simultaneous step.

        ``actions`` holds one action per drone, each one of
        :data:`DRONE_ACTIONS`. Returns per-drone observations, the identical
        team reward for every drone, the done flag, and an info summary.
        """

        if not self.drone_positions:
            raise RuntimeError("reset() must be called before step()")
        if self.done:
            raise RuntimeError("episode is done; call reset() before stepping")
        action_list = self._validate_actions(actions)

        new_positions, collided = self._resolve_moves(action_list)
        step_collisions = sum(collided)
        for index, did_collide in enumerate(collided):
            if did_collide:
                self.collisions += 1
                self.drone_collisions[index] += 1
        self.drone_positions = new_positions

        self.steps += 1
        newly_covered, newly_found = self._apply_sensing()
        reward = (
            self.config.rewards.step
            + self.config.rewards.collision * step_collisions
            + self.config.rewards.new_coverage * newly_covered
            + self.config.rewards.survivor * len(newly_found)
        )
        rewards = [reward] * len(self.drone_positions)
        self.done = (
            self.steps >= self.config.step_limit
            or len(self.found_survivors) >= len(self.survivors)
        )
        observations = [
            self._observation(index, newly_found)
            for index in range(len(self.drone_positions))
        ]
        info = self._build_info(rewards)
        return observations, rewards, self.done, info

    def _apply_sensing(self) -> tuple[int, set[Cell]]:
        newly_covered = 0
        newly_found: set[Cell] = set()
        for index, position in enumerate(self.drone_positions):
            memory = self.memories[index]
            for row, col in sensor_window_cells(
                position, self.sensor_radius, self.size
            ):
                if self.walls[row, col]:
                    memory[row, col] = CELL_WALL
                else:
                    memory[row, col] = CELL_OPEN
                    self.open_cell_observations += 1
                    if not self.covered[row, col]:
                        self.covered[row, col] = True
                        newly_covered += 1
                    if (
                        (row, col) in self.survivors
                        and (row, col) not in self.found_survivors
                    ):
                        newly_found.add((row, col))
        self.found_survivors.update(newly_found)
        return newly_covered, newly_found

    def _observation(
        self, index: int, newly_found: set[Cell] | frozenset[Cell] = frozenset()
    ) -> dict[str, Any]:
        position = self.drone_positions[index]
        row, col = position
        top, bottom, left, right = _sensor_bounds(
            position, self.sensor_radius, self.size
        )

        sensor = np.where(
            self.walls[top:bottom, left:right], CELL_WALL, CELL_OPEN
        ).astype(np.int8)
        for other_index, (other_row, other_col) in enumerate(self.drone_positions):
            if (
                other_index != index
                and top <= other_row < bottom
                and left <= other_col < right
            ):
                sensor[other_row - top, other_col - left] = CELL_DRONE
        visible_survivors = (self.survivors - self.found_survivors) | newly_found
        for survivor_row, survivor_col in visible_survivors:
            if top <= survivor_row < bottom and left <= survivor_col < right:
                sensor[survivor_row - top, survivor_col - left] = CELL_SURVIVOR

        return {
            "position": (row, col),
            "sensor": sensor,
            "memory": self.memories[index].copy(),
        }

    def _build_info(self, rewards: list[float]) -> dict[str, Any]:
        total_open = int((~self.walls).sum())
        covered_count = int(self.covered.sum())
        return {
            "seed": self.seed,
            "size": self.size,
            "sensor_radius": self.sensor_radius,
            "walls": self.walls.copy(),
            "covered": self.covered.copy(),
            "drone_positions": list(self.drone_positions),
            "survivors": sorted(self.survivors),
            "found_survivors": sorted(self.found_survivors),
            "total_survivors": len(self.survivors),
            "found_count": len(self.found_survivors),
            "total_open_cells": total_open,
            "covered_open_cells": covered_count,
            "coverage": covered_count / total_open if total_open else 0.0,
            "open_cell_observations": self.open_cell_observations,
            "steps": self.steps,
            "step_limit": self.config.step_limit,
            "collisions": self.collisions,
            "drone_collisions": list(self.drone_collisions),
            "done": self.done,
            "reward": float(rewards[0]) if rewards else 0.0,
            "rewards": list(rewards),
        }
