#!/usr/bin/env python3
"""Run a seeded baseline AeroMARL episode, and write its GIF and metrics.

Defaults come from ``configs/default.yaml`` and can be overridden with the
same configuration flags used elsewhere (for example ``--size 20 --seed 7
--steps 150``). The demo also accepts ``--output``/``--out`` for the GIF path;
a matching metrics JSON file is written alongside it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aeromarl import (  # noqa: E402
    AeroMARLEnv,
    BaselineExplorer,
    Config,
    build_parser,
    compute_episode_metrics,
    config_from_args,
    run_episode,
)
from aeromarl.metrics import EpisodeMetrics  # noqa: E402
from aeromarl.render import (  # noqa: E402
    DEFAULT_FPS,
    DEFAULT_RESULTS_DIR,
    render_gif,
)

DEMO_SEED = 0


def build_demo_parser() -> argparse.ArgumentParser:
    """Build the demo CLI: all config flags plus output and playback options."""

    parser = build_parser()
    parser.description = (
        "Run a seeded baseline episode using configs/default.yaml defaults "
        "with optional CLI overrides, print the five metrics, and write a GIF."
    )
    parser.add_argument(
        "--output",
        "--out",
        dest="output",
        type=Path,
        default=None,
        help="GIF output path (default: results/playback_seed_<seed>.gif)",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"GIF playback frames per second (default: {DEFAULT_FPS})",
    )
    parser.add_argument(
        "--frontier-paths",
        dest="show_frontier_paths",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "draw each drone's planned path to its nearest frontier on every "
            "GIF frame (default: enabled; use --no-frontier-paths to disable)"
        ),
    )
    return parser


def metrics_output_path(output_path: Path | str) -> Path:
    """Path of the metrics JSON written alongside a demo GIF."""

    return Path(output_path).with_suffix(".json")


def _metrics_payload(
    config: Config, result, metrics: EpisodeMetrics, seed: int
) -> dict:
    return {
        "seed": seed,
        "settings": {
            "size": config.size,
            "wall_density": config.wall_density,
            "drones": config.drones,
            "survivors": config.survivors,
            "sensor_radius": config.sensor_radius,
            "step_limit": config.step_limit,
            "rewards": {
                "survivor": config.rewards.survivor,
                "new_coverage": config.rewards.new_coverage,
                "step": config.rewards.step,
                "collision": config.rewards.collision,
            },
        },
        "outcome": {
            "steps": result.steps,
            "done": result.done,
            "found_count": result.summary["found_count"],
            "total_survivors": result.summary["total_survivors"],
            "collisions": result.summary["collisions"],
            "total_rewards": list(result.total_rewards),
        },
        "metrics": {
            "survivor_detection_rate": metrics.survivor_detection_rate,
            "exploration_coverage": metrics.exploration_coverage,
            "mission_efficiency": metrics.mission_efficiency,
            "redundant_exploration": metrics.redundant_exploration,
            "collision_frequency": metrics.collision_frequency,
        },
    }


def run_demo(
    config: Config,
    output_path: Path | str | None = None,
    *,
    fps: float = DEFAULT_FPS,
    show_frontier_paths: bool = True,
):
    """Run one seeded baseline episode, write GIF + metrics, and return results."""

    seed = DEMO_SEED if config.seed is None else int(config.seed)
    if output_path is None:
        output_path = REPO_ROOT / DEFAULT_RESULTS_DIR / f"playback_seed_{seed}.gif"
    output_path = Path(output_path)

    environment = AeroMARLEnv(config)
    result = run_episode(environment, BaselineExplorer(), seed=seed)
    metrics = compute_episode_metrics(result)
    render_gif(
        result,
        output_path,
        fps=fps,
        show_frontier_paths=show_frontier_paths,
    )
    metrics_path = metrics_output_path(output_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(
            _metrics_payload(config, result, metrics, seed),
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return result, metrics, output_path, seed


def format_metrics(metrics: EpisodeMetrics) -> str:
    if metrics.mission_efficiency is None:
        efficiency = "not completed (all survivors not found)"
    else:
        unit = "step" if metrics.mission_efficiency == 1 else "steps"
        efficiency = f"{metrics.mission_efficiency} {unit}"
    return "\n".join(
        [
            f"Survivor detection rate: {metrics.survivor_detection_rate:.3f}",
            f"Exploration coverage: {metrics.exploration_coverage:.3f}",
            f"Mission efficiency: {efficiency}",
            f"Redundant exploration: {metrics.redundant_exploration:.3f}",
            f"Collision frequency: {float(metrics.collision_frequency):.3f}",
        ]
    )


def main(argv=None) -> int:
    parser = build_demo_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        result, metrics, output_path, seed = run_demo(
            config,
            args.output,
            fps=args.fps,
            show_frontier_paths=args.show_frontier_paths,
        )
    except ValueError as error:
        parser.error(str(error))

    print(
        f"AeroMARL baseline demo: seed {seed}, {config.size}x{config.size} map, "
        f"{config.drones} drones, {config.survivors} survivors, "
        f"sensor radius {config.sensor_radius}, step limit {config.step_limit}"
    )
    print(
        f"Episode ended after {result.steps} step(s) with "
        f"{result.summary['found_count']}/{result.summary['total_survivors']} "
        f"survivors found; team reward {result.total_rewards[0]:.2f}."
    )
    print("Metrics:")
    print(format_metrics(metrics))
    print(f"Playback GIF: {output_path}")
    print(f"Metrics JSON: {metrics_output_path(output_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
