#!/usr/bin/env python3
"""Run a seeded baseline AeroMARL episode, print its metrics, and write a GIF.

Defaults come from ``configs/default.yaml`` and can be overridden with the
same configuration flags used elsewhere (for example ``--size 20 --seed 7
--steps 150``). The demo also accepts ``--output``/``--out`` for the GIF path.
"""

from __future__ import annotations

import argparse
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
    return parser


def run_demo(
    config: Config,
    output_path: Path | str | None = None,
    *,
    fps: float = DEFAULT_FPS,
):
    """Run one seeded baseline episode, render its GIF, and return results."""

    seed = DEMO_SEED if config.seed is None else int(config.seed)
    if output_path is None:
        output_path = REPO_ROOT / DEFAULT_RESULTS_DIR / f"playback_seed_{seed}.gif"
    output_path = Path(output_path)

    environment = AeroMARLEnv(config)
    result = run_episode(environment, BaselineExplorer(), seed=seed)
    metrics = compute_episode_metrics(result)
    render_gif(result, output_path, fps=fps)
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
    config = config_from_args(args)
    result, metrics, output_path, seed = run_demo(
        config, args.output, fps=args.fps
    )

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
