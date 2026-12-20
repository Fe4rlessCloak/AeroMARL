"""Headless animated GIF playback of recorded AeroMARL episodes.

The renderer consumes a recorded :class:`~aeromarl.runner.EpisodeResult` and
writes an animated GIF showing walls, open cells, covered-cell highlights,
distinct drone colours (with optional short trails), faint unfound survivors,
clearly marked found survivors, a legend, and a step counter. It uses the
Agg canvas directly, so no interactive display or GUI backend is required.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from aeromarl.runner import EpisodeResult

OPEN_COLOR = "#f7f7f2"
WALL_COLOR = "#333333"
COVERED_COLOR = "#b7e4c7"
SURVIVOR_UNFOUND_COLOR = "#f4a261"
SURVIVOR_FOUND_COLOR = "#e63946"

DRONE_COLORS = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#9467bd",
    "#ff7f0e",
    "#17becf",
    "#8c564b",
    "#e377c2",
)

DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_FPS = 4.0
DEFAULT_TRAIL_LENGTH = 8


def _frame_infos(result: EpisodeResult) -> list[Mapping[str, Any]]:
    return [result.initial_info, *(transition.info for transition in result.transitions)]


def render_gif(
    result: EpisodeResult,
    output_path: Path | str | None = None,
    *,
    results_dir: Path | str | None = None,
    fps: float = DEFAULT_FPS,
    show_trails: bool = True,
    trail_length: int = DEFAULT_TRAIL_LENGTH,
) -> Path:
    """Render ``result`` to an animated GIF and return the written path.

    When ``output_path`` is omitted, the GIF is written under the results
    folder as ``<results_dir>/playback_seed_<seed>.gif``.
    """

    if output_path is None:
        base_dir = (
            Path(results_dir)
            if results_dir is not None
            else DEFAULT_RESULTS_DIR
        )
        path = base_dir / f"playback_seed_{result.seed}.gif"
    else:
        path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    frames = _frame_infos(result)
    if not frames:
        raise ValueError("recorded episode has no frames to render")

    first_info = frames[0]
    walls = np.asarray(first_info["walls"], dtype=bool)
    size = walls.shape[0]
    drone_count = len(first_info["drone_positions"])
    step_limit = int(first_info.get("step_limit", result.steps))

    map_side = max(4.0, min(size * 0.45, 9.0))
    width = map_side + 2.4
    height = map_side + 0.8
    figure = Figure(figsize=(width, height), dpi=100)
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111)
    figure.subplots_adjust(
        left=0.04,
        right=1.0 - 2.3 / width,
        bottom=0.04,
        top=0.90,
    )

    cmap = ListedColormap([OPEN_COLOR, WALL_COLOR, COVERED_COLOR])

    def legend_handles() -> list[Any]:
        handles: list[Any] = [
            Patch(facecolor=WALL_COLOR, label="Wall"),
            Patch(facecolor=OPEN_COLOR, edgecolor="#cccccc", label="Open cell"),
            Patch(
                facecolor=COVERED_COLOR,
                edgecolor="#cccccc",
                label="Covered cell",
            ),
        ]
        for index in range(drone_count):
            color = DRONE_COLORS[index % len(DRONE_COLORS)]
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="",
                    markerfacecolor=color,
                    markeredgecolor="black",
                    markersize=8,
                    label=f"Drone {index + 1}",
                )
            )
        handles.extend(
            [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="",
                    markerfacecolor=SURVIVOR_UNFOUND_COLOR,
                    markeredgecolor=SURVIVOR_UNFOUND_COLOR,
                    markersize=8,
                    alpha=0.4,
                    label="Unfound survivor",
                ),
                Line2D(
                    [0],
                    [0],
                    marker="X",
                    linestyle="",
                    markerfacecolor=SURVIVOR_FOUND_COLOR,
                    markeredgecolor="black",
                    markersize=9,
                    label="Found survivor",
                ),
            ]
        )
        return handles

    def update(frame_index: int) -> list[Any]:
        info = frames[frame_index]
        frame_walls = np.asarray(info["walls"], dtype=bool)
        frame_covered = np.asarray(info["covered"], dtype=bool)

        raster = np.zeros((size, size), dtype=np.int8)
        raster[frame_walls] = 1
        raster[frame_covered & ~frame_walls] = 2

        axis.clear()
        axis.imshow(
            raster,
            cmap=cmap,
            vmin=0,
            vmax=2,
            origin="upper",
            interpolation="nearest",
        )
        axis.set_xlim(-0.5, size - 0.5)
        axis.set_ylim(size - 0.5, -0.5)
        axis.set_aspect("equal")
        axis.set_xticks(np.arange(-0.5, size, 1), minor=True)
        axis.set_yticks(np.arange(-0.5, size, 1), minor=True)
        axis.grid(which="minor", color="#9a9a9a", linewidth=0.3, alpha=0.45)
        axis.tick_params(
            which="both",
            bottom=False,
            left=False,
            labelbottom=False,
            labelleft=False,
        )

        positions = info["drone_positions"]
        if show_trails:
            start_index = max(0, frame_index - max(1, trail_length) + 1)
            for index in range(drone_count):
                rows = [
                    frames[back]["drone_positions"][index][0]
                    for back in range(start_index, frame_index + 1)
                ]
                cols = [
                    frames[back]["drone_positions"][index][1]
                    for back in range(start_index, frame_index + 1)
                ]
                if len(rows) > 1:
                    axis.plot(
                        cols,
                        rows,
                        color=DRONE_COLORS[index % len(DRONE_COLORS)],
                        linewidth=1.4,
                        alpha=0.5,
                        zorder=3,
                    )

        found = set(info["found_survivors"])
        survivors = set(info["survivors"])
        unfound = sorted(survivors - found)
        if unfound:
            rows = [cell[0] for cell in unfound]
            cols = [cell[1] for cell in unfound]
            axis.scatter(
                cols,
                rows,
                marker="o",
                s=95,
                facecolors=SURVIVOR_UNFOUND_COLOR,
                edgecolors=SURVIVOR_UNFOUND_COLOR,
                alpha=0.35,
                linewidths=1.2,
                zorder=4,
            )
        if found:
            ordered_found = sorted(found)
            rows = [cell[0] for cell in ordered_found]
            cols = [cell[1] for cell in ordered_found]
            axis.scatter(
                cols,
                rows,
                marker="X",
                s=130,
                facecolors=SURVIVOR_FOUND_COLOR,
                edgecolors="black",
                linewidths=0.8,
                zorder=5,
            )

        for index, position in enumerate(positions):
            row, col = position
            axis.scatter(
                [col],
                [row],
                marker="o",
                s=150,
                facecolors=DRONE_COLORS[index % len(DRONE_COLORS)],
                edgecolors="black",
                linewidths=1.0,
                zorder=6,
            )

        axis.legend(
            handles=legend_handles(),
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
            fontsize=8,
            borderaxespad=0.0,
        )

        step = int(info.get("steps", 0))
        found_count = int(info.get("found_count", len(found)))
        total_survivors = int(
            info.get("total_survivors", len(survivors))
        )
        coverage = float(info.get("coverage", 0.0))
        axis.set_title(
            f"Step {step}/{step_limit}  |  Survivors {found_count}/{total_survivors}"
            f"  |  Coverage {coverage:.0%}",
            fontsize=10,
            pad=8,
        )
        return []

    animation = FuncAnimation(
        figure,
        update,
        frames=len(frames),
        blit=False,
        repeat=False,
    )
    animation.save(str(path), writer=PillowWriter(fps=fps))
    return path
