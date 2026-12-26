"""Config-driven Part 2 MAPPO training orchestration.

Training collects batched rollouts across seeded in-process environment
instances, updates the parameter-sharing actor and centralized critic with
:mod:`aeromarl.ppo`, periodically evaluates the greedy learned policy on
validation-split scenarios, and selects the reported checkpoint
lexicographically by validation survivor detection rate, then exploration
coverage, then lower mission efficiency (with deterministic tie-breakers).
Configuration/CLI handling lives in :mod:`aeromarl.training_config` and
artifact/plot generation lives in :mod:`aeromarl.training_artifacts`; their
public names remain re-exported here for compatibility.
"""

from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from aeromarl.adapter import ActorBatch, CriticBatch, TrainingEnvAdapter
from aeromarl.checkpoint import (
    CheckpointMetadata,
    current_code_commit,
    save_checkpoint,
    state_dict_to_cpu,
)
from aeromarl.config import Config
from aeromarl.evaluation import evaluate_policy
from aeromarl.metrics import MetricsSummary
from aeromarl.networks import NetworkConfig
from aeromarl.policy import LearnedPolicy, action_names, resolve_device
from aeromarl.ppo import (
    compute_gae,
    make_ppo_optimizer,
    ppo_update_step,
)
from aeromarl.presets import (
    preset_config,
    seeds_for_split,
    validate_scenario_seeds,
)
from aeromarl.training_artifacts import (
    DEFAULT_TRAINING_RESULTS_DIR,
    TRAINING_FORMAT,
    TRAINING_FORMAT_VERSION,
    UpdateRecord,
    ValidationRecord,
    write_learning_curves,
    write_training_log,
    write_updates_csv,
    write_validation_csv,
)
from aeromarl.training_config import (
    DEFAULT_TRAINING_CONFIG_PATH,
    FULL_TRAINING_MIN_CUDA_MEMORY_BYTES,
    SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS,
    TrainingConfig,
    add_training_arguments,
    load_training_config,
    training_config_from_args,
)

__all__ = [
    "DEFAULT_TRAINING_CONFIG_PATH",
    "DEFAULT_TRAINING_RESULTS_DIR",
    "FULL_TRAINING_MIN_CUDA_MEMORY_BYTES",
    "SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS",
    "TRAINING_FORMAT",
    "TRAINING_FORMAT_VERSION",
    "TrainingConfig",
    "TrainingResult",
    "UpdateRecord",
    "ValidationRecord",
    "add_training_arguments",
    "load_training_config",
    "run_training",
    "training_config_from_args",
    "validate_training_device_and_budget",
    "validation_rank_key",
]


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


def _explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
    """Critic explained variance ``1 - Var(returns-values)/Var(returns)``.

    Uses population variance over the rollout. When returns are constant
    (zero population variance, including a singleton rollout) explained
    variance is undefined; report ``0.0`` — a finite sentinel that keeps
    JSON (``allow_nan=False``) and CSV serialization valid — rather than
    ``None``/NaN (``finite_or_none``/``csv_float`` would blank it anyway).
    """

    values64 = values.detach().to(dtype=torch.float64).reshape(-1)
    returns64 = returns.detach().to(dtype=torch.float64).reshape(-1)
    if returns64.numel() == 0:
        return 0.0
    returns_var = float(returns64.var(correction=0).item())
    if not math.isfinite(returns_var) or returns_var <= 0.0:
        return 0.0
    residual_var = float((returns64 - values64).var(correction=0).item())
    result = 1.0 - residual_var / returns_var
    return result if math.isfinite(result) else 0.0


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


def _evaluate_on_validation(
    policy: LearnedPolicy,
    preset: str,
    seeds: tuple[int, ...],
) -> MetricsSummary:
    """Evaluate the greedy policy on validation-split scenarios only."""

    validated_seeds = validate_scenario_seeds("validation", seeds)
    evaluation = evaluate_policy(
        policy,
        preset=preset,
        split="validation",
        seeds=validated_seeds,
        method="greedy_validation",
        role="validation",
    )
    policy.reset()
    return evaluation.summary.metrics


def _seed_training_run(seed: int, device: torch.device) -> None:
    """Seed all RNGs and enable deterministic PyTorch/CUDA execution.

    ``CUBLAS_WORKSPACE_CONFIG`` must be set before CUDA initialization for
    deterministic cuBLAS GEMMs, so it is set here before any CUDA tensor is
    created. Deterministic algorithms are enabled in warn-only mode so a
    tiny CPU/MPS/CUDA smoke run still completes if an op lacks a
    deterministic implementation on some backend, while every op used by
    training (convolutions, linears, sampling via seeded CPU generators)
    runs deterministically.
    """

    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    cudnn = getattr(torch.backends, "cudnn", None)
    if cudnn is not None:
        cudnn.deterministic = True
        cudnn.benchmark = False


def validate_training_device_and_budget(
    device: str | torch.device,
    total_environment_steps: int,
) -> torch.device:
    """Resolve ``device`` and enforce the ADR-0002 training device rules.

    Budgets at or below ``SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS`` are smoke
    runs and may use CPU, MPS, or any available CUDA device. Larger budgets
    are full training: they require CUDA with at least
    ``FULL_TRAINING_MIN_CUDA_MEMORY_BYTES`` (16 GB decimal) of nominal VRAM.
    Unavailable accelerators fail fast via :func:`resolve_device`.
    """

    if (
        isinstance(total_environment_steps, bool)
        or not isinstance(total_environment_steps, int)
        or total_environment_steps < 1
    ):
        raise ValueError("total environment steps must be a positive integer")
    # Set the deterministic-cuBLAS config before device resolution can
    # initialize a CUDA context; invalid devices still fail in resolve_device.
    try:
        requested_type = torch.device(device).type
    except (RuntimeError, TypeError, ValueError):
        requested_type = None
    if requested_type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    resolved_device = resolve_device(device)
    if total_environment_steps <= SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS:
        return resolved_device
    if resolved_device.type != "cuda":
        raise ValueError(
            "full training "
            f"({total_environment_steps} environment steps) requires a CUDA "
            "GPU with at least 16 GB VRAM; CPU/MPS are limited to smoke "
            f"budgets of at most {SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS} "
            "environment steps"
        )
    total_memory = torch.cuda.get_device_properties(
        resolved_device
    ).total_memory
    if total_memory < FULL_TRAINING_MIN_CUDA_MEMORY_BYTES:
        raise ValueError(
            "full training requires a CUDA GPU with at least 16 GB VRAM "
            f"({FULL_TRAINING_MIN_CUDA_MEMORY_BYTES} bytes); device "
            f"{str(resolved_device)!r} reports only {total_memory} bytes"
        )
    return resolved_device


def _resolve_network_config(
    config: TrainingConfig,
    network_config: NetworkConfig | None,
) -> NetworkConfig:
    """Resolve the network config for a run.

    An explicit ``network_config`` (the small-network test seam) wins over
    the ``TrainingConfig`` architecture selection; otherwise the training
    config's actor/critic architecture identifiers are applied to a default
    ``NetworkConfig``. Callers persist the returned (effective)
    architectures, not the ``TrainingConfig`` identifiers, when they differ.
    """

    if network_config is not None:
        if not isinstance(network_config, NetworkConfig):
            raise TypeError("network_config must be a NetworkConfig or None")
        return network_config
    return NetworkConfig(
        actor_architecture=config.actor_architecture,
        critic_architecture=config.critic_architecture,
    )


def run_training(
    config: TrainingConfig | None = None,
    *,
    device: str | torch.device = "cpu",
    results_dir: Path | str | None = None,
    code_commit: str | None = None,
    network_config: NetworkConfig | None = None,
) -> TrainingResult:
    """Run a reproducible seeded MAPPO training job and write artifacts.

    Training always uses the canonical preset environment configuration so the
    selected checkpoint is accepted by evaluation and playback for the same
    preset. Artifacts (selected checkpoint, JSON/CSV logs, learning-curve PNG)
    are written to ``results_dir``; when omitted they go under
    ``results/train_<preset>_seed_<seed>``. The requested ``device`` is
    resolved explicitly and unavailable accelerators fail fast before any
    artifact is created. Full-training budgets (above
    ``SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS``) additionally require CUDA with
    at least 16 GB VRAM per ADR-0002; CPU/MPS are smoke-only.
    """

    resolved_config = config if config is not None else TrainingConfig()
    if not isinstance(resolved_config, TrainingConfig):
        raise TypeError("config must be a TrainingConfig")
    resolved_device = validate_training_device_and_budget(
        device, resolved_config.total_environment_steps
    )
    resolved_requested_network_config = _resolve_network_config(
        resolved_config, network_config
    )
    resolved_env_config = preset_config(resolved_config.preset)
    resolved_commit = (
        current_code_commit() if code_commit is None else code_commit
    )
    if not isinstance(resolved_commit, str) or not resolved_commit:
        raise ValueError("code_commit must be a non-empty string")

    _seed_training_run(resolved_config.seed, resolved_device)

    policy = LearnedPolicy(
        env_config=resolved_env_config,
        network_config=resolved_requested_network_config,
        device=resolved_device,
        legal_move_masking=resolved_config.legal_move_masking,
    )
    resolved_network_config = policy.network_config
    # Persist the effective architectures actually trained: an explicit
    # network_config seam wins over TrainingConfig's identifiers, so
    # checkpoint/log metadata must not claim the TrainingConfig values.
    effective_config = (
        resolved_config
        if (
            resolved_config.actor_architecture
            == resolved_network_config.actor_architecture
            and resolved_config.critic_architecture
            == resolved_network_config.critic_architecture
        )
        else replace(
            resolved_config,
            actor_architecture=resolved_network_config.actor_architecture,
            critic_architecture=resolved_network_config.critic_architecture,
        )
    )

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

    adapter = TrainingEnvAdapter(
        resolved_env_config,
        num_envs=resolved_config.num_envs,
        encoder=policy.encoder,
    )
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
            best_actor_state = state_dict_to_cpu(policy.actor)
            best_critic_state = state_dict_to_cpu(policy.critic)
        return record

    if resolved_config.validate_at_start:
        record_validation()

    next_validation_step = resolved_config.validation_interval_steps
    current_batch = adapter.reset(
        [
            training_seed_cycler.next()
            for _ in range(resolved_config.num_envs)
        ]
    )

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
            actor_batch = current_batch.actor
            critic_batch = current_batch.critic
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
            next_batch = adapter.step(action_sets)
            reward_steps.append(next_batch.rewards.detach())
            terminated_steps.append(next_batch.terminated.detach())
            truncated_steps.append(next_batch.truncated.detach())
            with torch.no_grad():
                next_value_steps.append(
                    policy.critic_values(next_batch.critic).detach().cpu()
                )

            reset_seeds: list[int | None] = [
                None
            ] * resolved_config.num_envs
            for index in range(resolved_config.num_envs):
                if bool(next_batch.done[index].item()):
                    reset_seeds[index] = training_seed_cycler.next()
            if any(seed is not None for seed in reset_seeds):
                current_batch = adapter.reset(reset_seeds)
            else:
                current_batch = next_batch

        environment_steps += (
            rollout_length * resolved_config.num_envs
        )
        rollout_actor = ActorBatch.stack(actor_batches)
        rollout_critic = CriticBatch.stack(critic_batches)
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
                actor_grad_norm=update_result.actor_grad_norm,
                critic_grad_norm=update_result.critic_grad_norm,
                approx_kl=update_result.approx_kl,
                clip_fraction=update_result.clip_fraction,
                explained_variance=_explained_variance(values, gae.returns),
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
        training_config=effective_config.to_dict(),
        code_commit=resolved_commit,
        device=device_name,
        environment_steps=best_validation.environment_steps,
        wall_clock_seconds=best_validation.wall_clock_seconds,
        legal_move_masking=effective_config.legal_move_masking,
    )
    policy.metadata = metadata
    save_checkpoint(checkpoint_path, policy, metadata)

    updates_tuple = tuple(updates)
    validations_tuple = tuple(validations)
    write_updates_csv(updates_csv_path, updates_tuple)
    write_validation_csv(validation_csv_path, validations_tuple)
    write_learning_curves(
        learning_curve_path, updates_tuple, validations_tuple
    )
    write_training_log(
        log_json_path,
        config=effective_config,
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
        config=effective_config,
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
