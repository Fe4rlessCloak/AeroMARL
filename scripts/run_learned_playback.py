#!/usr/bin/env python3
"""Run a seeded learned-policy playback episode, writing a GIF and metrics.

Loads a validated learned-policy checkpoint for one of the shared evaluation
presets, runs its greedy deterministic policy through the existing episode
runner on the requested scenario seed, and writes an animated GIF without the
baseline-only frontier-path overlay plus a matching metrics JSON file under
``results/``.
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
    PRESET_NAMES,
    learned_playback_output_path,
    run_learned_playback,
)
from aeromarl.metrics import EpisodeMetrics  # noqa: E402
from aeromarl.render import DEFAULT_FPS, DEFAULT_RESULTS_DIR  # noqa: E402


def build_learned_playback_parser() -> argparse.ArgumentParser:
    """Build the learned-policy playback CLI parser."""

    parser = argparse.ArgumentParser(
        description=(
            "Run a seeded greedy learned-policy episode from a checkpoint for "
            "an evaluation preset, print the five metrics, and write a "
            "playback GIF plus metrics JSON without baseline frontier paths."
        )
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="learned-policy checkpoint file saved by save_checkpoint",
    )
    parser.add_argument(
        "--preset",
        choices=PRESET_NAMES,
        default="default",
        help=(
            "evaluation preset whose settings and checkpoint compatibility are "
            f"used (default: default; choices: {', '.join(PRESET_NAMES)})"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="scenario seed for the playback episode (default: 0)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="explicit inference device, for example cpu, mps, or cuda (default: cpu)",
    )
    parser.add_argument(
        "--output",
        "--out",
        dest="output",
        type=Path,
        default=None,
        help=(
            "GIF output path (default: "
            "results/learned_playback_<preset>_seed_<seed>.gif)"
        ),
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"GIF playback frames per second (default: {DEFAULT_FPS})",
    )
    return parser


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
    parser = build_learned_playback_parser()
    args = parser.parse_args(argv)
    try:
        output_path = args.output
        if output_path is None:
            output_path = learned_playback_output_path(
                args.preset,
                args.seed,
                results_dir=REPO_ROOT / DEFAULT_RESULTS_DIR,
            )
        playback = run_learned_playback(
            args.checkpoint,
            preset=args.preset,
            seed=args.seed,
            device=args.device,
            output_path=output_path,
            fps=args.fps,
        )
    except (ValueError, TypeError, OSError) as error:
        parser.error(str(error))

    config = playback.config
    episode = playback.episode
    print(
        f"AeroMARL learned-policy playback: preset {playback.preset}, "
        f"seed {playback.seed}, {config.size}x{config.size} map, "
        f"{config.drones} drones, {config.survivors} survivors, "
        f"sensor radius {config.sensor_radius}, step limit {config.step_limit}, "
        f"device {playback.device}"
    )
    print(f"Checkpoint: {args.checkpoint}")
    print(
        f"Episode ended after {episode.steps} step(s) with "
        f"{episode.summary['found_count']}/{episode.summary['total_survivors']} "
        f"survivors found; team reward {episode.total_rewards[0]:.2f}."
    )
    print("Metrics:")
    print(format_metrics(playback.metrics))
    print(f"Playback GIF: {playback.gif_path}")
    print(f"Metrics JSON: {playback.metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
