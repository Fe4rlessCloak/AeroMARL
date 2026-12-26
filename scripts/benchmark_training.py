#!/usr/bin/env python3
"""Benchmark CUDA training throughput and project environment-step budgets.

Full multi-seed training requires a CUDA GPU with at least 16 GB VRAM (for
example an NVIDIA RTX 4060 Ti 16 GB). CPU and MPS are only for smoke tests and
CI, so this benchmark requires a CUDA device and fails fast otherwise. For
each shared evaluation preset it measures:

* pure training throughput (rollouts, PPO updates, environment stepping and
  observation encoding, excluding greedy validation), and
* one greedy validation check on 30 validation-split scenarios.

It then projects wall-clock time for candidate environment-step budgets using
the configured validation cadence and writes a machine-readable JSON summary
under the git-ignored ``results/`` area (unless ``--results-dir`` is given).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch  # noqa: E402

from aeromarl import (  # noqa: E402
    PRESET_NAMES,
    TrainingConfig,
    current_code_commit,
    evaluate_policy,
    load_checkpoint,
    load_training_config,
    preset_config,
    resolve_device,
    run_training,
)

BENCHMARK_FORMAT = "aeromarl-training-benchmark"
BENCHMARK_FORMAT_VERSION = 1
DEFAULT_STEP_BUDGETS = (100_000, 200_000, 300_000, 400_000)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Measure CUDA training throughput per evaluation preset and "
            "project wall-clock time for environment-step budgets. Requires a "
            "CUDA GPU (>=16 GB VRAM); CPU/MPS is only for smoke tests/CI."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="training YAML config providing hyperparameters (default: "
        "configs/training_default.yaml)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="explicit CUDA torch device (default: cuda)",
    )
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=51_200,
        help="environment steps per preset for the training-only benchmark "
        "(default: 51200, 100 updates at 8 envs x 64 rollout steps)",
    )
    parser.add_argument(
        "--step-budgets",
        type=int,
        nargs="+",
        default=list(DEFAULT_STEP_BUDGETS),
        help="candidate environment-step budgets to project",
    )
    parser.add_argument(
        "--validation-interval",
        type=int,
        default=None,
        help="validation cadence in environment steps for projections "
        "(default: training config value)",
    )
    parser.add_argument(
        "--validation-scenarios",
        type=int,
        default=None,
        help="number of validation scenarios timed separately "
        "(default: training config value)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="directory for benchmark JSON and temporary run artifacts "
        "(default: <repo>/results)",
    )
    return parser


def _load_benchmark_checkpoint(
    checkpoint_path: Path,
    *,
    preset: str,
    training_config: TrainingConfig,
    device: torch.device,
):
    """Load a benchmark checkpoint, requiring the configured masking variant."""

    return load_checkpoint(
        checkpoint_path,
        device=device,
        expected_preset=preset,
        expected_config=preset_config(preset),
        expected_legal_move_masking=training_config.legal_move_masking,
    )


def _project_budget(
    budget: int,
    steps_per_second: float,
    validation_seconds: float,
    validation_interval: int,
) -> dict[str, float | int]:
    validation_checks = budget // validation_interval + 1
    train_seconds = budget / steps_per_second
    validation_total = validation_checks * validation_seconds
    total = train_seconds + validation_total
    return {
        "budget_environment_steps": budget,
        "projected_train_seconds": train_seconds,
        "projected_validation_checks": validation_checks,
        "projected_validation_seconds": validation_total,
        "projected_total_seconds": total,
        "projected_total_minutes": total / 60.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        resolved_device = resolve_device(args.device)
    except ValueError as error:
        parser.error(str(error))
    if resolved_device.type != "cuda":
        parser.error(
            "training throughput benchmark requires a CUDA GPU (>=16 GB VRAM); "
            f"CPU/MPS is only for smoke tests and CI, got {str(resolved_device)!r}"
        )
    if args.benchmark_steps < 1:
        parser.error("--benchmark-steps must be a positive integer")
    if any(budget < 1 for budget in args.step_budgets):
        parser.error("--step-budgets values must be positive integers")

    base_config = load_training_config(args.config)
    validation_interval = (
        base_config.validation_interval_steps
        if args.validation_interval is None
        else args.validation_interval
    )
    validation_scenarios = (
        base_config.validation_scenario_count
        if args.validation_scenarios is None
        else args.validation_scenarios
    )
    if validation_interval < 1:
        parser.error("--validation-interval must be a positive integer")
    if not 1 <= validation_scenarios <= 30:
        parser.error("--validation-scenarios must be between 1 and 30")
    started_timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results_dir = Path(args.results_dir).resolve()
    benchmark_runs_dir = results_dir / "benchmark_training_runs"
    code_commit = current_code_commit()
    device_name = torch.cuda.get_device_name(resolved_device)
    total_memory_gb = (
        torch.cuda.get_device_properties(resolved_device).total_memory
        / (1024**3)
    )

    print(
        f"AeroMARL training throughput benchmark: device {resolved_device} "
        f"({device_name}, {total_memory_gb:.1f} GiB), torch {torch.__version__}, "
        f"CUDA {torch.version.cuda}, commit {code_commit}"
    )
    print(
        f"Benchmark training steps per preset: {args.benchmark_steps}; "
        f"timed validation: {validation_scenarios} scenarios; "
        f"projection validation interval: {validation_interval}"
    )

    preset_results: dict[str, object] = {}
    for preset in PRESET_NAMES:
        benchmark_config = TrainingConfig(
            **{
                **base_config.to_dict(),
                "preset": preset,
                "seed": 0,
                "total_environment_steps": args.benchmark_steps,
                "validation_interval_steps": args.benchmark_steps * 10,
                "validation_scenario_count": 1,
                "validate_at_start": False,
            }
        )
        start = time.perf_counter()
        train_result = run_training(
            benchmark_config,
            device=resolved_device,
            results_dir=benchmark_runs_dir / f"{preset}_trainonly",
            code_commit=code_commit,
        )
        external_wall = time.perf_counter() - start
        train_wall = train_result.updates[-1].wall_clock_seconds
        train_steps = train_result.environment_steps
        steps_per_second = train_steps / train_wall

        policy = _load_benchmark_checkpoint(
            train_result.checkpoint_path,
            preset=preset,
            training_config=benchmark_config,
            device=resolved_device,
        )
        validation_start = time.perf_counter()
        validation_result = evaluate_policy(
            policy,
            preset=preset,
            split="validation",
            count=validation_scenarios,
            method="benchmark_validation",
            role="validation",
        )
        validation_seconds = time.perf_counter() - validation_start

        projections = [
            _project_budget(
                budget,
                steps_per_second,
                validation_seconds,
                validation_interval,
            )
            for budget in args.step_budgets
        ]
        preset_payload = {
            "preset": preset,
            "benchmark_environment_steps": train_steps,
            "benchmark_updates": len(train_result.updates),
            "train_wall_seconds": train_wall,
            "external_wall_seconds_including_final_validation": external_wall,
            "steps_per_second": steps_per_second,
            "validation_scenario_count": validation_scenarios,
            "validation_seconds": validation_seconds,
            "validation_episode_count": validation_result.summary.episode_count,
            "validation_checks_for_budget_basis": validation_interval,
            "projections": projections,
        }
        preset_results[preset] = preset_payload
        print(
            f"{preset}: {train_steps} steps in {train_wall:.2f}s = "
            f"{steps_per_second:.1f} steps/s; "
            f"validation({validation_scenarios}) {validation_seconds:.2f}s"
        )
        for projection in projections:
            print(
                f"  budget {projection['budget_environment_steps']}: "
                f"train {projection['projected_train_seconds']:.0f}s + "
                f"validation "
                f"{projection['projected_validation_checks']}x"
                f"{validation_seconds:.2f}s = "
                f"{projection['projected_total_minutes']:.1f} min projected"
            )

    payload = {
        "format": BENCHMARK_FORMAT,
        "format_version": BENCHMARK_FORMAT_VERSION,
        "code_commit": code_commit,
        "device": str(resolved_device),
        "device_name": device_name,
        "device_total_memory_gib": total_memory_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "benchmark_environment_steps": args.benchmark_steps,
        "validation_interval_steps": validation_interval,
        "validation_scenario_count": validation_scenarios,
        "training_hyperparameters": base_config.to_dict(),
        "candidate_step_budgets": list(args.step_budgets),
        "presets": preset_results,
        "started_timestamp_utc": started_timestamp,
        "finished_timestamp_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
        ),
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "training_benchmark.json"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Benchmark JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
