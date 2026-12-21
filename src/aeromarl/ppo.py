"""PPO and GAE training math for Part 2 MAPPO.

The functions in this module are pure, hand-checkable operations over raw
Part 1 team rewards and per-drone action log-probabilities. Time-limit
truncation bootstraps value targets from the centralized critic without
treating truncation as a true terminal state. One shared advantage sequence
is computed per environment timestep and broadcast across drones, while
per-drone log-probabilities and entropies remain separate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping

import torch

from aeromarl.adapter import ActorBatch, CriticBatch
from aeromarl.validation import (
    validate_finite_number,
    validate_positive_int,
)
from aeromarl.encoding import (
    ACTOR_MEMORY_CHANNELS,
    ACTOR_SENSOR_CHANNELS,
    CRITIC_CHANNELS,
    MAX_MAP_SIZE,
    MAX_SENSOR_WINDOW,
)
from aeromarl.policy import LearnedPolicy


@dataclass(frozen=True)
class PPOConfig:
    """Configurable PPO/GAE hyperparameters with reproducible defaults.

    ``learning_rate`` is used when :func:`ppo_update_step` creates its own
    optimizer; callers may also build and pass an optimizer explicitly.
    """

    discount: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    learning_rate: float = 3e-4
    max_grad_norm: float = 0.5
    normalize_advantages: bool = False
    separate_grad_clipping: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "discount",
            validate_finite_number(
                self.discount, "discount", minimum=0.0, maximum=1.0
            ),
        )
        object.__setattr__(
            self,
            "gae_lambda",
            validate_finite_number(
                self.gae_lambda, "gae_lambda", minimum=0.0, maximum=1.0
            ),
        )
        object.__setattr__(
            self,
            "clip_range",
            validate_finite_number(
                self.clip_range, "clip_range", minimum=0.0
            ),
        )
        object.__setattr__(
            self, "epochs", validate_positive_int(self.epochs, "epochs")
        )
        object.__setattr__(
            self,
            "minibatches",
            validate_positive_int(self.minibatches, "minibatches"),
        )
        object.__setattr__(
            self,
            "entropy_coef",
            validate_finite_number(
                self.entropy_coef, "entropy_coef", minimum=0.0
            ),
        )
        object.__setattr__(
            self,
            "value_coef",
            validate_finite_number(self.value_coef, "value_coef", minimum=0.0),
        )
        object.__setattr__(
            self,
            "learning_rate",
            validate_finite_number(
                self.learning_rate, "learning_rate", minimum=0.0
            ),
        )
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be greater than 0")
        object.__setattr__(
            self,
            "max_grad_norm",
            validate_finite_number(
                self.max_grad_norm, "max_grad_norm", minimum=0.0
            ),
        )
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be greater than 0")
        for name in ("normalize_advantages", "separate_grad_clipping"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        """Return a checkpoint/JSON-friendly mapping of every setting."""

        return {
            field.name: getattr(self, field.name) for field in fields(self)
        }

    @classmethod
    def from_dict(cls, data: Any) -> "PPOConfig":
        """Rebuild PPO settings, rejecting unknown or missing keys."""

        if not isinstance(data, Mapping):
            raise ValueError("PPO config must be a mapping")
        expected = {field.name for field in fields(cls)}
        keys = set(data)
        missing = expected - keys
        if missing:
            raise ValueError(
                "PPO config is missing key(s): " + ", ".join(sorted(missing))
            )
        unknown = keys - expected
        if unknown:
            raise ValueError(
                "PPO config has unknown key(s): " + ", ".join(sorted(unknown))
            )
        return cls(**{name: data[name] for name in expected})


@dataclass(frozen=True)
class GAEResult:
    """Generalized advantage estimates and value targets.

    ``advantages`` and ``returns`` have the same shape as the time-major input
    rewards/values (leading dimension is time). ``returns`` equals
    ``advantages + values``.
    """

    advantages: torch.Tensor
    returns: torch.Tensor

    def broadcast_advantages(self, num_drones: int) -> torch.Tensor:
        """Broadcast shared advantages over drones as a trailing dimension."""

        return broadcast_advantages(self.advantages, num_drones)


def broadcast_advantages(
    advantages: torch.Tensor, num_drones: int
) -> torch.Tensor:
    """Broadcast one advantage per timestep/environment to every drone.

    Adds a trailing drone dimension of size ``num_drones`` and expands it
    without modifying or averaging the shared advantage values.
    """

    if not isinstance(advantages, torch.Tensor):
        raise TypeError("advantages must be a torch.Tensor")
    if advantages.ndim < 1:
        raise ValueError("advantages must have at least one dimension")
    num_drones = validate_positive_int(num_drones, "num_drones")
    return advantages.unsqueeze(-1).expand(*advantages.shape, num_drones)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    *,
    terminated: torch.Tensor | None = None,
    truncated: torch.Tensor | None = None,
    discount: float = 0.99,
    gae_lambda: float = 0.95,
) -> GAEResult:
    """Compute generalized advantage estimates over time-major rollouts.

    ``rewards``, ``values`` (``V(s_t)``), and ``next_values`` (``V(s_{t+1})``)
    are floating tensors with time as dimension 0 and any trailing environment
    batch dimensions. ``terminated`` marks true terminal states (value
    bootstrap zeroed); ``truncated`` marks time-limit endings (value bootstrap
    kept). Both cut advantage continuation into the next timestep because a new
    episode begins there.
    """

    for name, tensor in (
        ("rewards", rewards),
        ("values", values),
        ("next_values", next_values),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not tensor.is_floating_point():
            raise ValueError(f"{name} must be a floating-point tensor")
        if tensor.ndim < 1:
            raise ValueError(f"{name} must have a time dimension")
        if tensor.shape != rewards.shape:
            raise ValueError(f"{name} shape must match rewards shape")
    discount = validate_finite_number(discount, "discount", minimum=0.0)
    gae_lambda = validate_finite_number(gae_lambda, "gae_lambda", minimum=0.0)
    if discount > 1.0:
        raise ValueError("discount must be between 0 and 1")
    if gae_lambda > 1.0:
        raise ValueError("gae_lambda must be between 0 and 1")

    def _flag(name: str, flag: torch.Tensor | None) -> torch.Tensor:
        if flag is None:
            return torch.zeros(
                rewards.shape, dtype=torch.bool, device=rewards.device
            )
        if not isinstance(flag, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if flag.dtype != torch.bool:
            raise ValueError(f"{name} must be a boolean tensor")
        if flag.shape != rewards.shape:
            raise ValueError(f"{name} shape must match rewards shape")
        return flag.to(rewards.device)

    terminated_tensor = _flag("terminated", terminated)
    truncated_tensor = _flag("truncated", truncated)
    if bool((terminated_tensor & truncated_tensor).any()):
        raise ValueError("a timestep cannot be both terminated and truncated")

    time_steps = rewards.shape[0]
    if time_steps == 0:
        empty = torch.zeros_like(values)
        return GAEResult(advantages=empty, returns=empty.clone())

    not_terminated = (~terminated_tensor).to(dtype=values.dtype)
    not_done = (~(terminated_tensor | truncated_tensor)).to(dtype=values.dtype)
    next_advantage = torch.zeros_like(values[0])
    advantages_by_step: list[torch.Tensor] = []
    for step in range(time_steps - 1, -1, -1):
        bootstrap = next_values[step] * not_terminated[step]
        delta = rewards[step] + discount * bootstrap - values[step]
        next_advantage = (
            delta
            + discount * gae_lambda * not_done[step] * next_advantage
        )
        advantages_by_step.append(next_advantage)
    advantages = torch.stack(list(reversed(advantages_by_step)), dim=0)
    return GAEResult(advantages=advantages, returns=advantages + values)


def _validate_float_tensor(tensor: object, label: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{label} must be a torch.Tensor")
    if not tensor.is_floating_point():
        raise ValueError(f"{label} must be a floating-point tensor")
    if tensor.numel() == 0:
        raise ValueError(f"{label} must not be empty")
    return tensor


def _validate_same_shape(
    left: torch.Tensor, right: torch.Tensor, left_label: str, right_label: str
) -> None:
    if left.shape != right.shape:
        raise ValueError(
            f"{left_label} shape {tuple(left.shape)} must match "
            f"{right_label} shape {tuple(right.shape)}"
        )


def clipped_surrogate_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_range: float = 0.2,
) -> torch.Tensor:
    """Mean clipped PPO surrogate policy loss.

    ``log_probs``, ``old_log_probs``, and ``advantages`` have matching shapes
    (one entry per drone action). Advantages may be shared copies produced by
    :func:`broadcast_advantages`; no action masking is applied.
    """

    log_probs = _validate_float_tensor(log_probs, "log_probs")
    old_log_probs = _validate_float_tensor(old_log_probs, "old_log_probs")
    advantages = _validate_float_tensor(advantages, "advantages")
    _validate_same_shape(log_probs, old_log_probs, "log_probs", "old_log_probs")
    _validate_same_shape(log_probs, advantages, "log_probs", "advantages")
    clip_range = validate_finite_number(
        clip_range, "clip_range", minimum=0.0
    )
    ratio = torch.exp(log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * advantages
    return -torch.minimum(unclipped, clipped).mean()


def value_loss(values: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """Mean squared error value loss between critic values and returns."""

    values = _validate_float_tensor(values, "values")
    returns = _validate_float_tensor(returns, "returns")
    _validate_same_shape(values, returns, "values", "returns")
    return ((values - returns) ** 2).mean()


def entropy_bonus(entropies: torch.Tensor) -> torch.Tensor:
    """Mean per-drone policy entropy (positive quantity to maximize)."""

    entropies = _validate_float_tensor(entropies, "entropies")
    return entropies.mean()


@dataclass(frozen=True)
class PPOLoss:
    """Components of the combined PPO loss for one minibatch."""

    actor_loss: torch.Tensor
    value_loss: torch.Tensor
    entropy_bonus: torch.Tensor
    total_loss: torch.Tensor


def compute_ppo_loss(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    returns: torch.Tensor,
    entropies: torch.Tensor,
    *,
    clip_range: float = 0.2,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
) -> PPOLoss:
    """Combine clipped actor loss, value loss, and entropy bonus.

    ``total_loss = actor_loss + value_coef * value_loss
    - entropy_coef * mean(entropy)``.
    """

    entropy_coef = validate_finite_number(
        entropy_coef, "entropy_coef", minimum=0.0
    )
    value_coef = validate_finite_number(
        value_coef, "value_coef", minimum=0.0
    )
    actor = clipped_surrogate_loss(
        log_probs,
        old_log_probs,
        advantages,
        clip_range=clip_range,
    )
    critic_loss = value_loss(values, returns)
    entropy = entropy_bonus(entropies)
    total = actor + value_coef * critic_loss - entropy_coef * entropy
    return PPOLoss(
        actor_loss=actor,
        value_loss=critic_loss,
        entropy_bonus=entropy,
        total_loss=total,
    )


@dataclass(frozen=True)
class PPOUpdateResult:
    """Mean minibatch metrics from one :func:`ppo_update_step` call.

    Losses, entropy, ``grad_norm``, and the P0 diagnostics are averaged over
    every minibatch update performed. ``grad_norm`` is the pre-clipping total
    gradient norm across actor and critic parameters; ``actor_grad_norm`` and
    ``critic_grad_norm`` are its separate pre-clipping components (always
    measured, including in legacy combined-clipping mode). ``approx_kl`` is
    ``mean(exp(log_ratio) - 1 - log_ratio)`` and ``clip_fraction`` is the
    fraction of per-drone ratios outside ``[1 - clip_range, 1 + clip_range]``.
    Diagnostics never affect losses, updates, or RNG ordering.
    """

    epochs: int
    minibatches: int
    minibatch_updates: int
    samples: int
    actor_loss: float
    value_loss: float
    entropy_bonus: float
    total_loss: float
    grad_norm: float
    actor_grad_norm: float = 0.0
    critic_grad_norm: float = 0.0
    approx_kl: float = 0.0
    clip_fraction: float = 0.0


def make_ppo_optimizer(
    policy: LearnedPolicy, config: PPOConfig | None = None
) -> torch.optim.Optimizer:
    """Create the default Adam optimizer over actor and critic parameters."""

    if not isinstance(policy, LearnedPolicy):
        raise TypeError("policy must be a LearnedPolicy")
    resolved = config if config is not None else PPOConfig()
    if not isinstance(resolved, PPOConfig):
        raise TypeError("config must be a PPOConfig")
    parameters = list(policy.actor.parameters()) + list(
        policy.critic.parameters()
    )
    return torch.optim.Adam(parameters, lr=resolved.learning_rate)


_ADVANTAGE_STD_EPSILON = 1e-12


def _normalize_advantages(advantages: torch.Tensor) -> torch.Tensor:
    """Population-normalize detached advantages, computed in float64.

    ``(a - mean) / std`` uses the population standard deviation
    (``correction=0``) of the float64-cast detached input, and the result
    is cast back to the input dtype. Computing in float64 and applying no
    clamp in the input dtype avoids two low-precision failure modes:
    float32 mean-subtraction residue on constant inputs being amplified
    by a tiny computed std, and ``clamp_min(1e-8)`` rounding to zero in
    float16 (which could yield 0/0 NaN).

    Constant or singleton inputs, and inputs whose float64 population
    std is at or below ``_ADVANTAGE_STD_EPSILON`` (1e-12, absolute),
    normalize to zeros in the input dtype (finite, no NaN).
    """

    detached = advantages.detach()
    if detached.numel() == 0:
        return torch.zeros_like(detached)
    computed = detached.to(torch.float64)
    std = computed.std(correction=0)
    if float(std.item()) <= _ADVANTAGE_STD_EPSILON:
        return torch.zeros_like(detached)
    return ((computed - computed.mean()) / std).to(detached.dtype)


def _grad_norm(parameters: list[torch.Tensor]) -> float:
    total = sum(
        parameter.grad.detach().pow(2).sum()
        for parameter in parameters
        if parameter.grad is not None
    )
    if isinstance(total, int):
        return 0.0
    return float(torch.sqrt(total).item())


def _validate_update_tensors(
    actor: ActorBatch,
    critic: CriticBatch,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    *,
    normalize_advantages: bool = False,
) -> tuple[tuple[int, ...], int, torch.Tensor]:
    if not isinstance(actor, ActorBatch):
        raise TypeError("actor must be an ActorBatch")
    if not isinstance(critic, CriticBatch):
        raise TypeError("critic must be a CriticBatch")
    for name, tensor in (
        ("actor.memory", actor.memory),
        ("actor.sensor", actor.sensor),
        ("actor.position", actor.position),
        ("actor.step_progress", actor.step_progress),
        ("critic.grid", critic.grid),
        ("critic.step_progress", critic.step_progress),
        ("old_log_probs", old_log_probs),
        ("advantages", advantages),
        ("returns", returns),
    ):
        _validate_float_tensor(tensor, name)
    if not isinstance(actions, torch.Tensor):
        raise TypeError("actions must be a torch.Tensor")
    if actions.dtype == torch.bool or actions.is_floating_point():
        raise ValueError("actions must be integer action indices")

    memory = actor.memory
    if memory.ndim < 4 or memory.shape[-3:] != (
        ACTOR_MEMORY_CHANNELS,
        MAX_MAP_SIZE,
        MAX_MAP_SIZE,
    ):
        raise ValueError(
            "actor.memory must have shape (*samples, drones, 3, 32, 32)"
        )
    sample_shape = tuple(memory.shape[:-4])
    num_drones = int(memory.shape[-4])
    if num_drones < 1:
        raise ValueError("actor batch must include at least one drone")
    if 0 in sample_shape:
        raise ValueError("rollout must contain at least one sample")

    if (
        actor.sensor.shape[:-4] != sample_shape
        or actor.sensor.shape[-4] != num_drones
        or actor.sensor.shape[-3:]
        != (ACTOR_SENSOR_CHANNELS, MAX_SENSOR_WINDOW, MAX_SENSOR_WINDOW)
    ):
        raise ValueError(
            "actor.sensor must match actor.memory batch and drone shape"
        )
    if (
        actor.position.shape[:-2] != sample_shape
        or actor.position.shape[-2:] != (num_drones, 2)
    ):
        raise ValueError(
            "actor.position must have shape (*samples, drones, 2)"
        )
    if (
        actor.step_progress.shape[:-1] != sample_shape
        or actor.step_progress.shape[-1] != num_drones
    ):
        raise ValueError(
            "actor.step_progress must have shape (*samples, drones)"
        )
    if critic.grid.shape[:-3] != sample_shape or critic.grid.shape[-3:] != (
        CRITIC_CHANNELS,
        MAX_MAP_SIZE,
        MAX_MAP_SIZE,
    ):
        raise ValueError(
            "critic.grid must have shape (*samples, 6, 32, 32) matching "
            "actor samples"
        )
    if critic.step_progress.shape != sample_shape:
        raise ValueError("critic.step_progress must have shape (*samples)")

    expected_action_shape = (*sample_shape, num_drones)
    if tuple(actions.shape) != expected_action_shape:
        raise ValueError(
            f"actions shape {tuple(actions.shape)} must match "
            f"(*samples, drones) shape {expected_action_shape}"
        )
    if tuple(old_log_probs.shape) != expected_action_shape:
        raise ValueError(
            f"old_log_probs shape {tuple(old_log_probs.shape)} must match "
            f"(*samples, drones) shape {expected_action_shape}"
        )
    if tuple(advantages.shape) == sample_shape:
        # Normalize once over the complete (unbroadcast) rollout, then broadcast.
        resolved_advantages = (
            _normalize_advantages(advantages)
            if normalize_advantages
            else advantages
        )
        shared_advantages = broadcast_advantages(
            resolved_advantages, num_drones
        )
    elif tuple(advantages.shape) == expected_action_shape:
        if normalize_advantages:
            # Pre-broadcast team advantages (identical across drones) must
            # normalize exactly like the unbroadcast form: normalize the
            # shared slice once, then re-broadcast. Genuinely per-drone
            # inputs are normalized once over all rollout entries.
            if num_drones == 1 or bool(
                torch.equal(
                    advantages, advantages[..., :1].expand_as(advantages)
                )
            ):
                shared_advantages = broadcast_advantages(
                    _normalize_advantages(advantages[..., 0]), num_drones
                )
            else:
                shared_advantages = _normalize_advantages(advantages)
        else:
            shared_advantages = advantages
    else:
        raise ValueError(
            "advantages must be shared per sample with shape (*samples) or "
            f"broadcast with shape (*samples, drones) {expected_action_shape}"
        )
    if tuple(returns.shape) != sample_shape:
        raise ValueError("returns must have shape (*samples)")
    return sample_shape, num_drones, shared_advantages


def ppo_update_step(
    policy: LearnedPolicy,
    actor: ActorBatch,
    critic: CriticBatch,
    actions: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    returns: torch.Tensor,
    *,
    config: PPOConfig | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    generator: torch.Generator | None = None,
    seed: int | None = None,
) -> PPOUpdateResult:
    """Run ``config.epochs`` PPO epochs over minibatches of a rollout.

    ``actor`` and ``critic`` hold time-major rollout batches with leading
    sample dimensions ``(*samples)`` (for example ``(time, envs)``), ``drones``
    before the fixed encoding dimensions, and per-drone ``actions`` /
    ``old_log_probs`` of shape ``(*samples, drones)``. Shared ``advantages`` of
    shape ``(*samples)`` are broadcast to every drone; already-broadcast
    advantages are also accepted. ``returns`` has shape ``(*samples)``.

    Each epoch reshuffles the flattened sample dimension with ``generator`` or
    ``seed``. If ``optimizer`` is omitted, a fresh Adam optimizer using
    ``config.learning_rate`` is created; pass a persistent optimizer to keep
    its state across calls. Gradients are clipped to ``config.max_grad_norm``.

    With ``config.normalize_advantages``, the detached advantages are
    population-normalized once over the complete rollout before broadcast /
    minibatch split; ``returns`` (critic targets) are never changed. With
    ``config.separate_grad_clipping``, actor and critic gradients are clipped
    independently at ``max_grad_norm``; otherwise the legacy combined clip is
    preserved. Separate pre-clip actor/critic norms, approximate KL, and clip
    fraction are always reported as diagnostics.
    """

    if not isinstance(policy, LearnedPolicy):
        raise TypeError("policy must be a LearnedPolicy")
    resolved = config if config is not None else PPOConfig()
    if not isinstance(resolved, PPOConfig):
        raise TypeError("config must be a PPOConfig")
    if optimizer is not None and not isinstance(optimizer, torch.optim.Optimizer):
        raise TypeError("optimizer must be a torch.optim.Optimizer")
    if seed is not None and generator is not None:
        raise ValueError("pass either generator or seed, not both")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer")
        generator = torch.Generator(device="cpu").manual_seed(seed)

    sample_shape, num_drones, shared_advantages = _validate_update_tensors(
        actor,
        critic,
        actions,
        old_log_probs,
        advantages,
        returns,
        normalize_advantages=resolved.normalize_advantages,
    )
    sample_count = math.prod(sample_shape) if sample_shape else 1
    device = policy.device

    memory = actor.memory.detach().to(device).reshape(
        sample_count, num_drones, *actor.memory.shape[-3:]
    )
    sensor = actor.sensor.detach().to(device).reshape(
        sample_count, num_drones, *actor.sensor.shape[-3:]
    )
    position = actor.position.detach().to(device).reshape(
        sample_count, num_drones, 2
    )
    actor_progress = actor.step_progress.detach().to(device).reshape(
        sample_count, num_drones
    )
    grid = critic.grid.detach().to(device).reshape(
        sample_count, *critic.grid.shape[-3:]
    )
    critic_progress = critic.step_progress.detach().to(device).reshape(
        sample_count
    )
    actions_flat = actions.detach().to(device).reshape(
        sample_count, num_drones
    )
    old_log_probs_flat = old_log_probs.detach().to(device).reshape(
        sample_count, num_drones
    )
    advantages_flat = shared_advantages.detach().to(device).reshape(
        sample_count, num_drones
    )
    returns_flat = returns.detach().to(device).reshape(sample_count)

    if optimizer is None:
        optimizer = make_ppo_optimizer(policy, resolved)
    actor_parameters = list(policy.actor.parameters())
    critic_parameters = list(policy.critic.parameters())
    parameters = actor_parameters + critic_parameters
    minibatches = min(resolved.minibatches, sample_count)

    actor_loss_total = 0.0
    value_loss_total = 0.0
    entropy_total = 0.0
    total_loss_total = 0.0
    grad_norm_total = 0.0
    actor_grad_norm_total = 0.0
    critic_grad_norm_total = 0.0
    approx_kl_total = 0.0
    clip_fraction_total = 0.0
    updates = 0

    for _ in range(resolved.epochs):
        if generator is None:
            permutation = torch.randperm(sample_count, device=device)
        else:
            permutation = torch.randperm(
                sample_count,
                generator=generator,
                device=generator.device,
            ).to(device)
        for chunk in torch.tensor_split(permutation, minibatches):
            indices = chunk.to(device)
            # Evaluate through the policy seam (not policy.actor directly)
            # so an opt-in legal-move-masked policy re-evaluates actions
            # under the same masked distribution that sampled them.
            minibatch = ActorBatch(
                memory=memory.index_select(0, indices),
                sensor=sensor.index_select(0, indices),
                position=position.index_select(0, indices),
                step_progress=actor_progress.index_select(0, indices),
            )
            log_probs, entropies = policy.evaluate_actions(
                minibatch, actions_flat.index_select(0, indices)
            )
            values = policy.critic(
                grid.index_select(0, indices),
                critic_progress.index_select(0, indices),
            )
            old_log_probs_mb = old_log_probs_flat.index_select(0, indices)
            losses = compute_ppo_loss(
                log_probs,
                old_log_probs_mb,
                advantages_flat.index_select(0, indices),
                values,
                returns_flat.index_select(0, indices),
                entropies,
                clip_range=resolved.clip_range,
                entropy_coef=resolved.entropy_coef,
                value_coef=resolved.value_coef,
            )
            # P0 diagnostics (detached; no RNG, no effect on the update).
            log_ratio = log_probs.detach() - old_log_probs_mb.detach()
            ratio = torch.exp(log_ratio)
            approx_kl_mb = float(
                (ratio - 1.0 - log_ratio).mean().item()
            )
            clip_fraction_mb = float(
                (
                    (ratio < 1.0 - resolved.clip_range)
                    | (ratio > 1.0 + resolved.clip_range)
                )
                .to(dtype=ratio.dtype)
                .mean()
                .item()
            )
            optimizer.zero_grad(set_to_none=True)
            losses.total_loss.backward()
            if resolved.separate_grad_clipping:
                # clip_grad_norm_ returns the total norm before clipping.
                actor_grad_norm_mb = float(
                    torch.nn.utils.clip_grad_norm_(
                        actor_parameters, resolved.max_grad_norm
                    )
                    .detach()
                    .item()
                )
                critic_grad_norm_mb = float(
                    torch.nn.utils.clip_grad_norm_(
                        critic_parameters, resolved.max_grad_norm
                    )
                    .detach()
                    .item()
                )
                grad_norm_mb = math.sqrt(
                    actor_grad_norm_mb**2 + critic_grad_norm_mb**2
                )
            else:
                # Separate pre-clip norms are measured before any clipping
                # for reporting; the combined call returns its own norm.
                actor_grad_norm_mb = _grad_norm(actor_parameters)
                critic_grad_norm_mb = _grad_norm(critic_parameters)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    parameters, resolved.max_grad_norm
                )
                grad_norm_mb = float(grad_norm.detach().item())
            optimizer.step()

            actor_loss_total += float(losses.actor_loss.detach().item())
            value_loss_total += float(losses.value_loss.detach().item())
            entropy_total += float(losses.entropy_bonus.detach().item())
            total_loss_total += float(losses.total_loss.detach().item())
            grad_norm_total += grad_norm_mb
            actor_grad_norm_total += actor_grad_norm_mb
            critic_grad_norm_total += critic_grad_norm_mb
            approx_kl_total += approx_kl_mb
            clip_fraction_total += clip_fraction_mb
            updates += 1

    return PPOUpdateResult(
        epochs=resolved.epochs,
        minibatches=minibatches,
        minibatch_updates=updates,
        samples=sample_count,
        actor_loss=actor_loss_total / updates,
        value_loss=value_loss_total / updates,
        entropy_bonus=entropy_total / updates,
        total_loss=total_loss_total / updates,
        grad_norm=grad_norm_total / updates,
        actor_grad_norm=actor_grad_norm_total / updates,
        critic_grad_norm=critic_grad_norm_total / updates,
        approx_kl=approx_kl_total / updates,
        clip_fraction=clip_fraction_total / updates,
    )
