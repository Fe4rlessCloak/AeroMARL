"""Config-driven Part 2 MAPPO training loop, validation selection, and logs.

Training collects batched rollouts across seeded in-process environment
instances, updates the parameter-sharing actor and centralized critic with
:mod:`aeromarl.ppo`, periodically evaluates the greedy learned policy on
validation-split scenarios, and selects the reported checkpoint
lexicographically by validation survivor detection rate, then exploration
coverage, then lower mission efficiency (with deterministic tie-breakers).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from aeromarl.adapter import ActorBatch, CriticBatch, TrainingEnvAdapter
from aeromarl.checkpoint import (
    CheckpointMetadata,
    current_code_commit,
    save_checkpoint,
)
from aeromarl.config import Config, config_to_dict, load_config
from aeromarl.env import AeroMARLEnv
from aeromarl.evaluation import evaluate_policy
from aeromarl.metrics import (
    MetricsSummary,
    compute_episode_metrics,
    summarize_metrics,
)
from aeromarl.networks import NetworkConfig
from aeromarl.policy import LearnedPolicy, action_names, resolve_device
from aeromarl.ppo import (
    PPOConfig,
    compute_gae,
    make_ppo_optimizer,
    ppo_update_step,
)
from aeromarl.presets import (
    PRESET_NAMES,
    preset_config,
    seeds_for_split,
    validate_scenario_seeds,
)
from aeromarl.runner import run_episode

DEFAULT_TRAINING_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "training_default.yaml"
)
DEFAULT_TRAINING_RESULTS_DIR = Path("results")
TRAINING_FORMAT = "aeromarl-training"
TRAINING_FORMAT_VERSION = 1

_METRIC_NAMES = (
    "survivor_detection_rate",
    "exploration_coverage",
    "mission_efficiency",
    "redundant_exploration",
    "collision_frequency",
)
_TRAINING_CONFIG_FIELDS = (
    "preset",
    "seed",
    "total_environment_steps",
    "num_envs",
    "rollout_steps",
    "learning_rate",
    "discount",
    "gae_lambda",
    "clip_range",
    "epochs",
    "minibatches",
    "entropy_coef",
    "value_coef",
    "max_grad_norm",
    "validation_interval_steps",
    "validation_scenario_count",
    "validate_at_start",
)
_PPO_FIELD_NAMES = (
    "discount",
    "gae_lambda",
    "clip_range",
    "epochs",
    "minibatches",
    "entropy_coef",
    "value_coef",
    "learning_rate",
    "max_grad_norm",
)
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
    *(
        f"{name}_{statistic}"
        for name in _METRIC_NAMES
        for statistic in ("mean", "std")
    ),
)


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


@dataclass(frozen=True)
class TrainingConfig:
    """All tunable settings for one Part 2 training run.

    The environment-step budget is ``total_environment_steps`` measured in
    per-environment transitions. Each rollout collects ``num_envs *
    rollout_steps`` transitions (capped to reach the budget with at most
    ``num_envs - 1`` final overshoot). PPO/GAE hyperparameters mirror
    :class:`~aeromarl.ppo.PPOConfig`.
    """

    preset: str = "default"
    seed: int = 0
    total_environment_steps: int = 100_000
    num_envs: int = 8
    rollout_steps: int = 64
    learning_rate: float = 3e-4
    discount: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    validation_interval_steps: int = 10_000
    validation_scenario_count: int = 30
    validate_at_start: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.preset, str) or self.preset not in PRESET_NAMES:
            raise ValueError(
                f"unknown evaluation preset {self.preset!r}; expected one of "
                + ", ".join(PRESET_NAMES)
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be a non-negative integer")
        if self.seed < 0:
            raise ValueError("seed must be a non-negative integer")

        ppo = PPOConfig(
            **{name: getattr(self, name) for name in _PPO_FIELD_NAMES}
        )
        for name in _PPO_FIELD_NAMES:
            object.__setattr__(self, name, getattr(ppo, name))

        for name in (
            "total_environment_steps",
            "num_envs",
            "rollout_steps",
            "validation_interval_steps",
            "validation_scenario_count",
        ):
            object.__setattr__(
                self, name, _positive_int(getattr(self, name), name)
            )
        # Validate the count against the fixed validation split size.
        seeds_for_split("validation", count=self.validation_scenario_count)
        if not isinstance(self.validate_at_start, bool):
            raise ValueError("validate_at_start must be a boolean")

    @property
    def ppo_config(self) -> PPOConfig:
        """Build the shared :class:`~aeromarl.ppo.PPOConfig` for this run."""

        return PPOConfig(
            **{name: getattr(self, name) for name in _PPO_FIELD_NAMES}
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/checkpoint-friendly mapping of every setting."""

        return {
            field.name: getattr(self, field.name) for field in fields(self)
        }

    @classmethod
    def from_dict(cls, data: Any) -> "TrainingConfig":
        """Rebuild training settings, rejecting unknown or missing keys."""

        if not isinstance(data, Mapping):
            raise ValueError("training config must be a mapping")
        expected = set(_TRAINING_CONFIG_FIELDS)
        keys = set(data)
        missing = expected - keys
        if missing:
            raise ValueError(
                "training config is missing key(s): "
                + ", ".join(sorted(missing))
            )
        unknown = keys - expected
        if unknown:
            raise ValueError(
                "training config has unknown key(s): "
                + ", ".join(sorted(unknown))
            )
        return cls(**{name: data[name] for name in _TRAINING_CONFIG_FIELDS})


def load_training_config(
    path: Path | str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> TrainingConfig:
    """Load training settings from YAML, then apply non-None overrides."""

    config_path = (
        Path(path) if path is not None else DEFAULT_TRAINING_CONFIG_PATH
    )
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        data = {}
    if not isinstance(data, Mapping):
        raise ValueError(f"config file {config_path} must contain a mapping")
    merged = dict(data)
    unknown = set(merged) - set(_TRAINING_CONFIG_FIELDS)
    if unknown:
        raise ValueError(
            "unknown training configuration setting(s): "
            + ", ".join(sorted(unknown))
        )
    if overrides:
        for key, value in overrides.items():
            if value is None:
                continue
            if key not in _TRAINING_CONFIG_FIELDS:
                raise ValueError(
                    f"unknown training configuration setting(s): {key}"
                )
            merged[key] = value
    return TrainingConfig(**merged)


def validation_rank_key(
    survivor_detection_rate: float,
    exploration_coverage: float,
    mission_efficiency: float,
    environment_steps: int = 0,
) -> tuple[float, float, float, int]:
    """Return the deterministic lexicographic selection key (lower is better).

    Order: higher survivor detection rate, higher exploration coverage, lower
    mission efficiency (finite beats missing/NaN), then earlier environment
    steps. Selection never considers test scenarios or metrics.
    """

    detection = (
        float(survivor_detection_rate)
        if math.isfinite(float(survivor_detection_rate))
        else -math.inf
    )
    coverage = (
        float(exploration_coverage)
        if math.isfinite(float(exploration_coverage))
        else -math.inf
    )
    efficiency = float(mission_efficiency)
    if not math.isfinite(efficiency):
        efficiency = math.inf
    if isinstance(environment_steps, bool) or not isinstance(
        environment_steps, int
    ):
        raise ValueError("environment_steps must be an integer")
    if environment_steps < 0:
        raise ValueError("environment_steps must be non-negative")
    return (-detection, -coverage, efficiency, environment_steps)


def _finite_or_none(value: Any) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def _csv_float(value: Any) -> str:
    if value is None:
        return ""
    number = float(value)
    return repr(number) if math.isfinite(number) else ""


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

    def to_dict(self) -> dict[str, Any]:
        return {
            "update": self.update,
            "environment_steps": self.environment_steps,
            "wall_clock_seconds": self.wall_clock_seconds,
            "samples": self.samples,
            "epochs": self.epochs,
            "minibatches": self.minibatches,
            "minibatch_updates": self.minibatch_updates,
            "actor_loss": _finite_or_none(self.actor_loss),
            "value_loss": _finite_or_none(self.value_loss),
            "entropy_bonus": _finite_or_none(self.entropy_bonus),
            "total_loss": _finite_or_none(self.total_loss),
            "grad_norm": _finite_or_none(self.grad_norm),
            "mean_reward": _finite_or_none(self.mean_reward),
            "mean_return": _finite_or_none(self.mean_return),
            "mean_value": _finite_or_none(self.mean_value),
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
            "metrics": {
                name: {
                    "mean": _finite_or_none(
                        getattr(self.summary, name).mean
                    ),
                    "std": _finite_or_none(getattr(self.summary, name).std),
                }
                for name in _METRIC_NAMES
            },
        }


@dataclass(frozen=True)
class TrainingResult:
    """Completed training run result, records, and artifact paths."""

    config: TrainingConfig
    env_config: Config
    seed: int
    device: str
    code_commit: str
    total_environment_steps: int
    environment_steps: int
    wall_clock_seconds: float
    updates: tuple[UpdateRecord, ...]
    validations: tuple[ValidationRecord, ...]
    best_validation: ValidationRecord
    checkpoint_path: Path
    log_json_path: Path
    updates_csv_path: Path
    validation_csv_path: Path
    learning_curve_path: Path


class _TrainingSeedCycler:
    """Deterministic shuffled cycle over the fixed training scenario seeds."""

    def __init__(self, seeds: tuple[int, ...], rng: np.random.Generator) -> None:
        self._seeds = tuple(seeds)
        self._rng = rng
        self._order: list[int] = []
        self._position = 0

    def next(self) -> int:
        if self._position >= len(self._order):
            self._order = list(self._seeds)
            self._rng.shuffle(self._order)
            self._position = 0
        seed = int(self._order[self._position])
        self._position += 1
        return seed


def _cat_actor(batches: list[ActorBatch]) -> ActorBatch:
    return ActorBatch(
        memory=torch.cat([batch.memory for batch in batches], dim=0),
        sensor=torch.cat([batch.sensor for batch in batches], dim=0),
        position=torch.cat([batch.position for batch in batches], dim=0),
        step_progress=torch.cat(
            [batch.step_progress for batch in batches], dim=0
        ),
    )


def _cat_critic(batches: list[CriticBatch]) -> CriticBatch:
    return CriticBatch(
        grid=torch.cat([batch.grid for batch in batches], dim=0),
        step_progress=torch.cat(
            [batch.step_progress for batch in batches], dim=0
        ),
    )


def _stack_actor_rollout(batches: list[ActorBatch]) -> ActorBatch:
    return ActorBatch(
        memory=torch.stack([batch.memory for batch in batches], dim=0),
        sensor=torch.stack([batch.sensor for batch in batches], dim=0),
        position=torch.stack([batch.position for batch in batches], dim=0),
        step_progress=torch.stack(
            [batch.step_progress for batch in batches], dim=0
        ),
    )


def _stack_critic_rollout(batches: list[CriticBatch]) -> CriticBatch:
    return CriticBatch(
        grid=torch.stack([batch.grid for batch in batches], dim=0),
        step_progress=torch.stack(
            [batch.step_progress for batch in batches], dim=0
        ),
    )


def _summary_from_evaluation(evaluation_summary: Any) -> MetricsSummary:
    return MetricsSummary(
        episode_count=evaluation_summary.episode_count,
        excluded_episode_count=evaluation_summary.excluded_episode_count,
        survivor_detection_rate=evaluation_summary.survivor_detection_rate,
        exploration_coverage=evaluation_summary.exploration_coverage,
        mission_efficiency=evaluation_summary.mission_efficiency,
        redundant_exploration=evaluation_summary.redundant_exploration,
        collision_frequency=evaluation_summary.collision_frequency,
    )


def _evaluate_on_validation(
    policy: LearnedPolicy,
    env_config: Config,
    preset: str,
    seeds: tuple[int, ...],
) -> MetricsSummary:
    """Evaluate the greedy policy on validation-split scenarios only."""

    validated_seeds = validate_scenario_seeds("validation", seeds)
    if env_config == preset_config(preset):
        evaluation = evaluate_policy(
            policy,
            preset=preset,
            split="validation",
            seeds=validated_seeds,
            method="greedy_validation",
            role="validation",
        )
        summary = _summary_from_evaluation(evaluation.summary)
    else:
        metrics = []
        for seed in validated_seeds:
            result = run_episode(
                AeroMARLEnv(env_config), policy, seed=seed
            )
            metrics.append(compute_episode_metrics(result))
        summary = summarize_metrics(metrics)
    policy.reset()
    return summary


def _snapshot_parameters(
    module: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
    }


def _write_updates_csv(path: Path, updates: tuple[UpdateRecord, ...]) -> None:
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
                    "wall_clock_seconds": _csv_float(
                        record.wall_clock_seconds
                    ),
                    "samples": record.samples,
                    "epochs": record.epochs,
                    "minibatches": record.minibatches,
                    "minibatch_updates": record.minibatch_updates,
                    "actor_loss": _csv_float(record.actor_loss),
                    "value_loss": _csv_float(record.value_loss),
                    "entropy_bonus": _csv_float(record.entropy_bonus),
                    "total_loss": _csv_float(record.total_loss),
                    "grad_norm": _csv_float(record.grad_norm),
                    "mean_reward": _csv_float(record.mean_reward),
                    "mean_return": _csv_float(record.mean_return),
                    "mean_value": _csv_float(record.mean_value),
                }
            )


def _write_validation_csv(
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
                "wall_clock_seconds": _csv_float(
                    record.wall_clock_seconds
                ),
                "seeds": ";".join(str(seed) for seed in record.seeds),
                "episode_count": record.summary.episode_count,
                "excluded_episode_count": record.summary.excluded_episode_count,
            }
            for name in _METRIC_NAMES:
                metric_summary = getattr(record.summary, name)
                row[f"{name}_mean"] = _csv_float(metric_summary.mean)
                row[f"{name}_std"] = _csv_float(metric_summary.std)
            writer.writerow(row)


def _write_learning_curves(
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


def _write_training_log(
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


def run_training(
    config: TrainingConfig | None = None,
    *,
    env_config: Config | None = None,
    device: str | torch.device = "cpu",
    results_dir: Path | str | None = None,
    code_commit: str | None = None,
    network_config: NetworkConfig | None = None,
) -> TrainingResult:
    """Run a reproducible seeded MAPPO training job and write artifacts.

    Artifacts (selected checkpoint, JSON/CSV logs, learning-curve PNG) are
    written to ``results_dir``; when omitted they go under
    ``results/train_<preset>_seed_<seed>``. The requested ``device`` is
    resolved explicitly and unavailable accelerators fail fast before any
    artifact is created.
    """

    resolved_config = config if config is not None else TrainingConfig()
    if not isinstance(resolved_config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    resolved_device = resolve_device(device)
    if env_config is not None and not isinstance(env_config, Config):
        raise TypeError("env_config must be a Config or None")
    if network_config is not None and not isinstance(
        network_config, NetworkConfig
    ):
        raise TypeError("network_config must be a NetworkConfig or None")
    resolved_env_config = (
        env_config
        if env_config is not None
        else preset_config(resolved_config.preset)
    )
    resolved_commit = (
        current_code_commit() if code_commit is None else code_commit
    )
    if not isinstance(resolved_commit, str) or not resolved_commit:
        raise ValueError("code_commit must be a non-empty string")

    random.seed(resolved_config.seed)
    np.random.seed(resolved_config.seed % (2**32))
    torch.manual_seed(resolved_config.seed)

    policy = LearnedPolicy(
        env_config=resolved_env_config,
        network_config=network_config,
        device=resolved_device,
    )
    resolved_network_config = policy.network_config

    if results_dir is None:
        run_directory = DEFAULT_TRAINING_RESULTS_DIR / (
            f"train_{resolved_config.preset}_seed_{resolved_config.seed}"
        )
    else:
        run_directory = Path(results_dir)

    validation_seeds = seeds_for_split(
        "validation", count=resolved_config.validation_scenario_count
    )
    training_seed_cycler = _TrainingSeedCycler(
        seeds_for_split("training"),
        np.random.default_rng(resolved_config.seed),
    )
    action_generator = torch.Generator(device="cpu").manual_seed(
        resolved_config.seed + 1
    )
    ppo_generator = torch.Generator(device="cpu").manual_seed(
        resolved_config.seed + 2
    )

    adapters = [
        TrainingEnvAdapter(
            resolved_env_config, num_envs=1, encoder=policy.encoder
        )
        for _ in range(resolved_config.num_envs)
    ]
    ppo_config = resolved_config.ppo_config
    optimizer = make_ppo_optimizer(policy, ppo_config)

    start_time = time.perf_counter()
    updates: list[UpdateRecord] = []
    validations: list[ValidationRecord] = []
    best_validation: ValidationRecord | None = None
    best_key: tuple[float, float, float, int] | None = None
    best_actor_state: dict[str, torch.Tensor] | None = None
    best_critic_state: dict[str, torch.Tensor] | None = None
    environment_steps = 0

    def record_validation() -> ValidationRecord:
        nonlocal best_validation, best_key
        nonlocal best_actor_state, best_critic_state
        elapsed = time.perf_counter() - start_time
        summary = _evaluate_on_validation(
            policy,
            resolved_env_config,
            resolved_config.preset,
            validation_seeds,
        )
        record = ValidationRecord(
            validation=len(validations) + 1,
            environment_steps=environment_steps,
            wall_clock_seconds=elapsed,
            seeds=validation_seeds,
            summary=summary,
        )
        validations.append(record)
        key = validation_rank_key(
            summary.survivor_detection_rate.mean,
            summary.exploration_coverage.mean,
            summary.mission_efficiency.mean,
            environment_steps,
        )
        if best_key is None or key < best_key:
            best_key = key
            best_validation = record
            best_actor_state = _snapshot_parameters(policy.actor)
            best_critic_state = _snapshot_parameters(policy.critic)
        return record

    if resolved_config.validate_at_start:
        record_validation()

    next_validation_step = resolved_config.validation_interval_steps
    current_batches = [
        adapters[index].reset([training_seed_cycler.next()])
        for index in range(resolved_config.num_envs)
    ]

    while environment_steps < resolved_config.total_environment_steps:
        remaining = (
            resolved_config.total_environment_steps - environment_steps
        )
        rollout_length = min(
            resolved_config.rollout_steps,
            max(1, math.ceil(remaining / resolved_config.num_envs)),
        )

        actor_batches: list[ActorBatch] = []
        critic_batches: list[CriticBatch] = []
        action_steps: list[torch.Tensor] = []
        log_prob_steps: list[torch.Tensor] = []
        value_steps: list[torch.Tensor] = []
        next_value_steps: list[torch.Tensor] = []
        reward_steps: list[torch.Tensor] = []
        terminated_steps: list[torch.Tensor] = []
        truncated_steps: list[torch.Tensor] = []

        for _ in range(rollout_length):
            actor_batch = _cat_actor(
                [batch.actor for batch in current_batches]
            )
            critic_batch = _cat_critic(
                [batch.critic for batch in current_batches]
            )
            with torch.no_grad():
                sample = policy.stochastic_actions(
                    actor_batch, generator=action_generator
                )
                values = policy.critic_values(critic_batch).detach().cpu()
            actions_cpu = sample.actions.detach().cpu()
            actor_batches.append(actor_batch)
            critic_batches.append(critic_batch)
            action_steps.append(actions_cpu)
            log_prob_steps.append(sample.log_probs.detach().cpu())
            value_steps.append(values)

            action_sets = [
                action_names(actions_cpu[index])
                for index in range(resolved_config.num_envs)
            ]
            next_batches = [
                adapters[index].step([action_sets[index]])
                for index in range(resolved_config.num_envs)
            ]
            reward_steps.append(
                torch.cat([batch.rewards for batch in next_batches]).detach()
            )
            terminated_steps.append(
                torch.cat(
                    [batch.terminated for batch in next_batches]
                ).detach()
            )
            truncated_steps.append(
                torch.cat(
                    [batch.truncated for batch in next_batches]
                ).detach()
            )
            next_critic = _cat_critic(
                [batch.critic for batch in next_batches]
            )
            with torch.no_grad():
                next_value_steps.append(
                    policy.critic_values(next_critic).detach().cpu()
                )

            for index, batch in enumerate(next_batches):
                if bool(batch.done[0].item()):
                    current_batches[index] = adapters[index].reset(
                        [training_seed_cycler.next()]
                    )
                else:
                    current_batches[index] = batch

        environment_steps += (
            rollout_length * resolved_config.num_envs
        )
        rollout_actor = _stack_actor_rollout(actor_batches)
        rollout_critic = _stack_critic_rollout(critic_batches)
        rewards = torch.stack(reward_steps, dim=0)
        values = torch.stack(value_steps, dim=0)
        next_values = torch.stack(next_value_steps, dim=0)
        terminated = torch.stack(terminated_steps, dim=0)
        truncated = torch.stack(truncated_steps, dim=0)
        gae = compute_gae(
            rewards,
            values,
            next_values,
            terminated=terminated,
            truncated=truncated,
            discount=ppo_config.discount,
            gae_lambda=ppo_config.gae_lambda,
        )
        update_result = ppo_update_step(
            policy,
            actor=rollout_actor,
            critic=rollout_critic,
            actions=torch.stack(action_steps, dim=0),
            old_log_probs=torch.stack(log_prob_steps, dim=0),
            advantages=gae.advantages,
            returns=gae.returns,
            config=ppo_config,
            optimizer=optimizer,
            generator=ppo_generator,
        )
        updates.append(
            UpdateRecord(
                update=len(updates) + 1,
                environment_steps=environment_steps,
                wall_clock_seconds=time.perf_counter() - start_time,
                samples=update_result.samples,
                epochs=update_result.epochs,
                minibatches=update_result.minibatches,
                minibatch_updates=update_result.minibatch_updates,
                actor_loss=update_result.actor_loss,
                value_loss=update_result.value_loss,
                entropy_bonus=update_result.entropy_bonus,
                total_loss=update_result.total_loss,
                grad_norm=update_result.grad_norm,
                mean_reward=float(rewards.mean().item()),
                mean_return=float(gae.returns.mean().item()),
                mean_value=float(values.mean().item()),
            )
        )

        if environment_steps >= next_validation_step:
            record_validation()
            next_validation_step = (
                environment_steps // resolved_config.validation_interval_steps
                + 1
            ) * resolved_config.validation_interval_steps

    if not validations or validations[-1].environment_steps != environment_steps:
        record_validation()

    assert best_validation is not None
    assert best_actor_state is not None and best_critic_state is not None
    policy.actor.load_state_dict(best_actor_state)
    policy.critic.load_state_dict(best_critic_state)

    run_directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_directory / "checkpoint.pt"
    log_json_path = run_directory / "training_log.json"
    updates_csv_path = run_directory / "updates.csv"
    validation_csv_path = run_directory / "validation_metrics.csv"
    learning_curve_path = run_directory / "learning_curves.png"

    final_wall_clock = time.perf_counter() - start_time
    device_name = str(resolved_device)
    metadata = CheckpointMetadata(
        preset=resolved_config.preset,
        training_seed=resolved_config.seed,
        config=resolved_env_config,
        code_commit=resolved_commit,
        device=device_name,
        environment_steps=environment_steps,
        wall_clock_seconds=final_wall_clock,
    )
    policy.metadata = metadata
    save_checkpoint(checkpoint_path, policy, metadata)

    updates_tuple = tuple(updates)
    validations_tuple = tuple(validations)
    _write_updates_csv(updates_csv_path, updates_tuple)
    _write_validation_csv(validation_csv_path, validations_tuple)
    _write_learning_curves(
        learning_curve_path, updates_tuple, validations_tuple
    )
    _write_training_log(
        log_json_path,
        config=resolved_config,
        env_config=resolved_env_config,
        network_config=resolved_network_config,
        seed=resolved_config.seed,
        device=device_name,
        code_commit=resolved_commit,
        environment_steps=environment_steps,
        wall_clock_seconds=final_wall_clock,
        validation_seeds=validation_seeds,
        updates=updates_tuple,
        validations=validations_tuple,
        best_validation=best_validation,
    )
    return TrainingResult(
        config=resolved_config,
        env_config=resolved_env_config,
        seed=resolved_config.seed,
        device=device_name,
        code_commit=resolved_commit,
        total_environment_steps=resolved_config.total_environment_steps,
        environment_steps=environment_steps,
        wall_clock_seconds=final_wall_clock,
        updates=updates_tuple,
        validations=validations_tuple,
        best_validation=best_validation,
        checkpoint_path=checkpoint_path,
        log_json_path=log_json_path,
        updates_csv_path=updates_csv_path,
        validation_csv_path=validation_csv_path,
        learning_curve_path=learning_curve_path,
    )


def add_training_arguments(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """Register training configuration flags. Unset flags default to None."""

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="training YAML config file",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="evaluation preset (" + ", ".join(PRESET_NAMES) + ")",
    )
    parser.add_argument("--seed", type=int, default=None, help="training seed")
    parser.add_argument(
        "--total-environment-steps",
        "--env-steps",
        dest="total_environment_steps",
        type=int,
        default=None,
        help="environment-step budget",
    )
    parser.add_argument(
        "--num-envs", dest="num_envs", type=int, default=None
    )
    parser.add_argument(
        "--rollout-steps", dest="rollout_steps", type=int, default=None
    )
    parser.add_argument(
        "--learning-rate", dest="learning_rate", type=float, default=None
    )
    parser.add_argument("--discount", type=float, default=None)
    parser.add_argument(
        "--gae-lambda", dest="gae_lambda", type=float, default=None
    )
    parser.add_argument(
        "--clip-range", dest="clip_range", type=float, default=None
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--minibatches", type=int, default=None)
    parser.add_argument(
        "--entropy-coef", dest="entropy_coef", type=float, default=None
    )
    parser.add_argument(
        "--value-coef", dest="value_coef", type=float, default=None
    )
    parser.add_argument(
        "--max-grad-norm", dest="max_grad_norm", type=float, default=None
    )
    parser.add_argument(
        "--validation-interval-steps",
        "--validation-interval",
        dest="validation_interval_steps",
        type=int,
        default=None,
        help="environment steps between greedy validation checks",
    )
    parser.add_argument(
        "--validation-scenarios",
        dest="validation_scenario_count",
        type=int,
        default=None,
        help="number of validation-split scenarios per check",
    )
    parser.add_argument(
        "--validate-at-start",
        dest="validate_at_start",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="run a validation check before the first update",
    )
    return parser


def training_config_from_args(args: argparse.Namespace) -> TrainingConfig:
    """Build a :class:`TrainingConfig` from parsed CLI arguments."""

    overrides = {
        name: getattr(args, name, None) for name in _TRAINING_CONFIG_FIELDS
    }
    return load_training_config(
        getattr(args, "config", None), overrides=overrides
    )
