"""Training records and deterministic artifact writers for Part 2 MAPPO."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from aeromarl.config import Config, config_to_dict
from aeromarl.metrics import MetricsSummary
from aeromarl.networks import NetworkConfig
from aeromarl.serialization import (
    csv_float,
    finite_or_none,
    metric_summary_csv_fields,
    metric_summary_csv_values,
    metrics_payload,
)
from aeromarl.training_config import TrainingConfig

DEFAULT_TRAINING_RESULTS_DIR = Path("results")
TRAINING_FORMAT = "aeromarl-training"
TRAINING_FORMAT_VERSION = 1

_UPDATE_CSV_FIELDS = (
    "update",
    "environment_steps",
    "wall_clock_seconds",
    "samples",
    "epochs",
    "minibatches",
    "minibatch_updates",
    "actor_loss",
    "value_loss",
    "entropy_bonus",
    "total_loss",
    "grad_norm",
    "actor_grad_norm",
    "critic_grad_norm",
    "approx_kl",
    "clip_fraction",
    "explained_variance",
    "mean_reward",
    "mean_return",
    "mean_value",
)
_VALIDATION_CSV_FIELDS = (
    "validation",
    "environment_steps",
    "wall_clock_seconds",
    "seeds",
    "episode_count",
    "excluded_episode_count",
    *metric_summary_csv_fields(),
)


@dataclass(frozen=True)
class UpdateRecord:
    """One PPO rollout update and its logged training metrics."""

    update: int
    environment_steps: int
    wall_clock_seconds: float
    samples: int
    epochs: int
    minibatches: int
    minibatch_updates: int
    actor_loss: float
    value_loss: float
    entropy_bonus: float
    total_loss: float
    grad_norm: float
    mean_reward: float
    mean_return: float
    mean_value: float
    # P0 diagnostics (defaulted for backward-compatible construction).
    actor_grad_norm: float = 0.0
    critic_grad_norm: float = 0.0
    approx_kl: float = 0.0
    clip_fraction: float = 0.0
    explained_variance: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "update": self.update,
            "environment_steps": self.environment_steps,
            "wall_clock_seconds": self.wall_clock_seconds,
            "samples": self.samples,
            "epochs": self.epochs,
            "minibatches": self.minibatches,
            "minibatch_updates": self.minibatch_updates,
            "actor_loss": finite_or_none(self.actor_loss),
            "value_loss": finite_or_none(self.value_loss),
            "entropy_bonus": finite_or_none(self.entropy_bonus),
            "total_loss": finite_or_none(self.total_loss),
            "grad_norm": finite_or_none(self.grad_norm),
            "actor_grad_norm": finite_or_none(self.actor_grad_norm),
            "critic_grad_norm": finite_or_none(self.critic_grad_norm),
            "approx_kl": finite_or_none(self.approx_kl),
            "clip_fraction": finite_or_none(self.clip_fraction),
            "explained_variance": finite_or_none(self.explained_variance),
            "mean_reward": finite_or_none(self.mean_reward),
            "mean_return": finite_or_none(self.mean_return),
            "mean_value": finite_or_none(self.mean_value),
        }


@dataclass(frozen=True)
class ValidationRecord:
    """One greedy validation evaluation on validation-split scenarios."""

    validation: int
    environment_steps: int
    wall_clock_seconds: float
    seeds: tuple[int, ...]
    summary: MetricsSummary

    @property
    def episode_count(self) -> int:
        return self.summary.episode_count

    @property
    def excluded_episode_count(self) -> int:
        return self.summary.excluded_episode_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "validation": self.validation,
            "environment_steps": self.environment_steps,
            "wall_clock_seconds": self.wall_clock_seconds,
            "seeds": list(self.seeds),
            "episode_count": self.summary.episode_count,
            "excluded_episode_count": self.summary.excluded_episode_count,
            "metrics": metrics_payload(self.summary),
        }


def write_updates_csv(
    path: Path, updates: tuple[UpdateRecord, ...]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=_UPDATE_CSV_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for record in updates:
            writer.writerow(
                {
                    "update": record.update,
                    "environment_steps": record.environment_steps,
                    "wall_clock_seconds": csv_float(
                        record.wall_clock_seconds
                    ),
                    "samples": record.samples,
                    "epochs": record.epochs,
                    "minibatches": record.minibatches,
                    "minibatch_updates": record.minibatch_updates,
                    "actor_loss": csv_float(record.actor_loss),
                    "value_loss": csv_float(record.value_loss),
                    "entropy_bonus": csv_float(record.entropy_bonus),
                    "total_loss": csv_float(record.total_loss),
                    "grad_norm": csv_float(record.grad_norm),
                    "actor_grad_norm": csv_float(record.actor_grad_norm),
                    "critic_grad_norm": csv_float(record.critic_grad_norm),
                    "approx_kl": csv_float(record.approx_kl),
                    "clip_fraction": csv_float(record.clip_fraction),
                    "explained_variance": csv_float(
                        record.explained_variance
                    ),
                    "mean_reward": csv_float(record.mean_reward),
                    "mean_return": csv_float(record.mean_return),
                    "mean_value": csv_float(record.mean_value),
                }
            )


def write_validation_csv(
    path: Path, validations: tuple[ValidationRecord, ...]
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=_VALIDATION_CSV_FIELDS, lineterminator="\n"
        )
        writer.writeheader()
        for record in validations:
            row: dict[str, Any] = {
                "validation": record.validation,
                "environment_steps": record.environment_steps,
                "wall_clock_seconds": csv_float(
                    record.wall_clock_seconds
                ),
                "seeds": ";".join(str(seed) for seed in record.seeds),
                "episode_count": record.summary.episode_count,
                "excluded_episode_count": record.summary.excluded_episode_count,
            }
            row.update(metric_summary_csv_values(record.summary))
            writer.writerow(row)


def write_learning_curves(
    path: Path,
    updates: tuple[UpdateRecord, ...],
    validations: tuple[ValidationRecord, ...],
) -> None:
    figure = Figure(figsize=(12, 8), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3)
    update_steps = [record.environment_steps for record in updates]
    validation_steps = [
        record.environment_steps for record in validations
    ]

    loss_axis = axes[0, 0]
    loss_axis.plot(update_steps, [r.actor_loss for r in updates], label="actor")
    loss_axis.plot(update_steps, [r.value_loss for r in updates], label="value")
    loss_axis.plot(update_steps, [r.total_loss for r in updates], label="total")
    loss_axis.set_title("PPO losses")
    loss_axis.set_xlabel("environment steps")
    loss_axis.legend()

    entropy_axis = axes[0, 1]
    entropy_axis.plot(
        update_steps, [r.entropy_bonus for r in updates], label="entropy"
    )
    entropy_axis.set_title("Policy entropy")
    entropy_axis.set_xlabel("environment steps")
    entropy_axis.legend()

    return_axis = axes[0, 2]
    return_axis.plot(
        update_steps, [r.mean_return for r in updates], label="return"
    )
    return_axis.plot(
        update_steps, [r.mean_reward for r in updates], label="step reward"
    )
    return_axis.plot(
        update_steps, [r.mean_value for r in updates], label="value"
    )
    return_axis.set_title("Rollout returns and values")
    return_axis.set_xlabel("environment steps")
    return_axis.legend()

    detection_axis = axes[1, 0]
    detection_axis.plot(
        validation_steps,
        [
            record.summary.survivor_detection_rate.mean
            for record in validations
        ],
        marker="o",
    )
    detection_axis.set_title("Validation survivor detection")
    detection_axis.set_xlabel("environment steps")

    coverage_axis = axes[1, 1]
    coverage_axis.plot(
        validation_steps,
        [
            record.summary.exploration_coverage.mean
            for record in validations
        ],
        marker="o",
    )
    coverage_axis.set_title("Validation exploration coverage")
    coverage_axis.set_xlabel("environment steps")

    efficiency_axis = axes[1, 2]
    efficiency_points = [
        (
            record.environment_steps,
            record.summary.mission_efficiency.mean,
        )
        for record in validations
        if math.isfinite(record.summary.mission_efficiency.mean)
    ]
    if efficiency_points:
        efficiency_axis.plot(
            [point[0] for point in efficiency_points],
            [point[1] for point in efficiency_points],
            marker="o",
        )
    efficiency_axis.set_title("Validation mission efficiency")
    efficiency_axis.set_xlabel("environment steps")

    for axis in axes.flat:
        axis.grid(True, alpha=0.3)

    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="png")
    figure.clear()


def write_training_log(
    path: Path,
    *,
    config: TrainingConfig,
    env_config: Config,
    network_config: NetworkConfig,
    seed: int,
    device: str,
    code_commit: str,
    environment_steps: int,
    wall_clock_seconds: float,
    validation_seeds: tuple[int, ...],
    updates: tuple[UpdateRecord, ...],
    validations: tuple[ValidationRecord, ...],
    best_validation: ValidationRecord,
) -> None:
    payload = {
        "format": TRAINING_FORMAT,
        "format_version": TRAINING_FORMAT_VERSION,
        "preset": config.preset,
        "seed": seed,
        "device": device,
        "code_commit": code_commit,
        "config": config.to_dict(),
        "environment_config": config_to_dict(env_config),
        "network_config": network_config.to_dict(),
        "total_environment_steps": config.total_environment_steps,
        "environment_steps": environment_steps,
        "wall_clock_seconds": wall_clock_seconds,
        "validation_seeds": list(validation_seeds),
        "best_validation": best_validation.to_dict(),
        "updates": [record.to_dict() for record in updates],
        "validations": [record.to_dict() for record in validations],
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
