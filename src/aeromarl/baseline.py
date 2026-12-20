"""Hand-written non-learning baseline explorer policy.

The baseline is a policy callable: it maps the list of per-drone observations
to one action per drone. Each drone independently plans from only its own
private memory and position; nothing is shared between drones.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Mapping, Sequence

from aeromarl.env import ACTION_DELTAS, CELL_OPEN, CELL_UNKNOWN

Cell = tuple[int, int]

_MOVE_ACTIONS = tuple(
    (action, dr, dc)
    for action, (dr, dc) in ACTION_DELTAS.items()
    if action != "stay"
)


def _in_bounds_neighbors(row: int, col: int, size: int):
    for _, dr, dc in _MOVE_ACTIONS:
        neighbor_row, neighbor_col = row + dr, col + dc
        if 0 <= neighbor_row < size and 0 <= neighbor_col < size:
            yield neighbor_row, neighbor_col


def _frontier_cells(memory: Any) -> list[Cell]:
    """Seen open cells sharing an edge with at least one unseen cell."""

    size = memory.shape[0]
    frontier: list[Cell] = []
    for row in range(size):
        for col in range(size):
            if memory[row, col] != CELL_OPEN:
                continue
            if any(
                memory[neighbor_row, neighbor_col] == CELL_UNKNOWN
                for neighbor_row, neighbor_col in _in_bounds_neighbors(row, col, size)
            ):
                frontier.append((row, col))
    return frontier


def _action_for_observation(observation: Mapping[str, Any]) -> str:
    position = observation["position"]
    start = (int(position[0]), int(position[1]))
    memory = observation["memory"]
    size = memory.shape[0]

    frontier = _frontier_cells(memory)
    if not frontier:
        return "stay"

    parents: dict[Cell, Cell | None] = {start: None}
    distances: dict[Cell, int] = {start: 0}
    queue: deque[Cell] = deque([start])
    while queue:
        row, col = queue.popleft()
        for neighbor in _in_bounds_neighbors(row, col, size):
            if (
                neighbor not in parents
                and memory[neighbor[0], neighbor[1]] == CELL_OPEN
            ):
                parents[neighbor] = (row, col)
                distances[neighbor] = distances[(row, col)] + 1
                queue.append(neighbor)

    reachable = [cell for cell in frontier if cell in distances]
    if not reachable:
        return "stay"

    target = min(reachable, key=lambda cell: (distances[cell], cell[0], cell[1]))
    if target == start:
        # The frontier is the drone's current cell, so the shortest path has
        # length 0 and there is no first step to take (for example with a 1x1
        # sensor window, where the current cell always borders unseen cells).
        return "stay"

    step_cell = target
    while parents[step_cell] != start:
        parent = parents[step_cell]
        if parent is None:
            return "stay"
        step_cell = parent

    delta = (step_cell[0] - start[0], step_cell[1] - start[1])
    for action, dr, dc in _MOVE_ACTIONS:
        if (dr, dc) == delta:
            return action
    return "stay"


class BaselineExplorer:
    """Independent frontier-exploring drone policy.

    Call it with the current per-drone observations to get one action per
    drone. Each drone re-plans from scratch from its own private memory only.
    """

    def __call__(
        self, observations: Sequence[Mapping[str, Any]]
    ) -> list[str]:
        return [_action_for_observation(observation) for observation in observations]
