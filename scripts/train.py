#!/usr/bin/env python3
"""Train a Part 2 MAPPO policy from config and seed.

Full multi-seed training requires a CUDA GPU (at least 16 GB VRAM, for example
an RTX 4060 Ti 16 GB); CPU and MPS are intended for smoke tests and CI. All
artifacts (selected checkpoint, JSON/CSV logs, learning-curve PNG) are written
under the git-ignored ``results/`` area unless ``--results-dir`` is given.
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
    Config,
    add_training_arguments,
    current_code_commit,
    load_config,
    run_training,
    training_config_from_args,
)


def build_train_parser() -> argparse.ArgumentParser:
    """Build the training CLI: training config flags plus device/output options."""

    parser = add_training_arguments(argparse.ArgumentParser())
    parser.description = (
        "Train a seeded MAPPO policy with PPO/GAE on the fixed training split, "
        "validate greedily on validation scenarios only, and write the selected "
        "checkpoint, logs, and learning curves under results/."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="explicit torch device (cpu, mps, or cuda; default: cpu)",
    )
    parser.add_argument(
        "--results-dir",
        "--output-dir",
        dest="results_dir",
        type=Path,
        default=None,
        help="artifact output directory (default: results/train_<preset>_seed_<seed>)",
    )
    parser.add_argument(
        "--env-config",
        type=Path,
        default=None,
        help="optional Part 1 YAML environment config overriding preset world settings",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_train_parser()
    args = parser.parse_args(argv)
    try:
        training_config = training_config_from_args(args)
        env_config: Config | None = (
            load_config(args.env_config) if args.env_config is not None else None
        )
        result = run_training(
            training_config,
            env_config=env_config,
            device=args.device,
            results_dir=args.results_dir,
            code_commit=current_code_commit(),
        )
    except ValueError as error:
        parser.error(str(error))

    best = result.best_validation.summary
    print(
        f"AeroMARL training: preset {result.config.preset}, seed {result.seed}, "
        f"device {result.device}, environment steps {result.environment_steps}, "
        f"wall clock {result.wall_clock_seconds:.2f}s"
    )
    print(
        f"Best validation check at step {result.best_validation.environment_steps}: "
        f"survivor detection rate "
        f"{best.survivor_detection_rate.mean:.3f}, coverage "
        f"{best.exploration_coverage.mean:.3f}, mission efficiency "
        f"{best.mission_efficiency.mean:.3f}"
    )
    print(f"Checkpoint: {result.checkpoint_path}")
    print(f"Training log JSON: {result.log_json_path}")
    print(f"Updates CSV: {result.updates_csv_path}")
    print(f"Validation CSV: {result.validation_csv_path}")
    print(f"Learning curves PNG: {result.learning_curve_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
