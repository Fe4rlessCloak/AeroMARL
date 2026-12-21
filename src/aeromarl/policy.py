"""Action APIs and runner-compatible learned policy wrapper for Part 2.

Training uses :func:`sample_actions` (or
:meth:`LearnedPolicy.stochastic_actions`) for stochastic per-drone action
sampling with log-probabilities and entropies. Validation, evaluation, and
playback use deterministic argmax actions. :class:`LearnedPolicy` wraps the
parameter-sharing actor and centralized critic, encodes raw environment
observations into fixed-shape tensors, and implements the existing policy
callable interface so it can be passed directly to
:func:`aeromarl.runner.run_episode`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from aeromarl.adapter import ActorBatch, CriticBatch
from aeromarl.config import Config, load_config
from aeromarl.encoding import (
    MAX_MAP_SIZE,
    ObservationEncoder,
)
from aeromarl.env import CELL_UNKNOWN, DRONE_ACTIONS
from aeromarl.networks import ActorNetwork, CriticNetwork, NetworkConfig

ACTION_COUNT = len(DRONE_ACTIONS)


@dataclass(frozen=True)
class ActionSample:
    """Stochastic action selection result for one or more actor inputs.

    ``actions`` is a ``torch.long`` tensor of action indices with the logits'
    leading shape (for example ``(N, D)`` or ``(D,)``). ``log_probs`` and
    ``entropies`` have the same shape, giving one value per drone.
    """

    actions: torch.Tensor
    log_probs: torch.Tensor
    entropies: torch.Tensor


def _validate_logits(logits: torch.Tensor) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.ndim < 1 or logits.shape[-1] != ACTION_COUNT:
        raise ValueError(
            f"logits must have final dimension {ACTION_COUNT} for the five "
            "drone actions"
        )
    if not logits.is_floating_point():
        raise ValueError("logits must be a floating-point tensor")
    return logits


def _entropy_from_log_probs(log_probs: torch.Tensor) -> torch.Tensor:
    # Compute entropy from log-probabilities instead of torch.special.entr on
    # probabilities: when softmax probabilities underflow to zero, entr(0)
    # has a non-finite backward gradient. ``probs * log_probs`` with the
    # zero-probability terms masked out stays finite in both value and gradient.
    probs = log_probs.exp()
    terms = torch.where(
        probs > 0, probs * log_probs, torch.zeros_like(probs)
    )
    return -terms.sum(dim=-1)


def sample_actions(
    logits: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> ActionSample:
    """Sample one unmasked drone action per logit row.

    Returns action indices, per-row log-probabilities, and per-row entropies.
    No action masking is applied, so collisions remain possible.
    """

    logits = _validate_logits(logits)
    probs = torch.softmax(logits, dim=-1)
    flat_probs = probs.reshape(-1, ACTION_COUNT)
    sample_probs = flat_probs
    if generator is not None and generator.device != flat_probs.device:
        sample_probs = flat_probs.to(generator.device)
    flat_actions = torch.multinomial(
        sample_probs, 1, generator=generator
    ).squeeze(-1)
    actions = flat_actions.to(logits.device).reshape(logits.shape[:-1])
    log_probs = torch.log_softmax(logits, dim=-1)
    selected_log_probs = log_probs.gather(
        -1, actions.unsqueeze(-1)
    ).squeeze(-1)
    entropies = _entropy_from_log_probs(log_probs)
    return ActionSample(
        actions=actions,
        log_probs=selected_log_probs,
        entropies=entropies,
    )


def deterministic_actions(logits: torch.Tensor) -> torch.Tensor:
    """Select reproducible greedy argmax action indices from ``logits``."""

    logits = _validate_logits(logits)
    return logits.argmax(dim=-1)


def action_log_probs_and_entropies(
    logits: torch.Tensor, actions: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate log-probabilities and entropies for given action indices."""

    logits = _validate_logits(logits)
    action_tensor = torch.as_tensor(actions, device=logits.device)
    if action_tensor.dtype == torch.bool or action_tensor.is_floating_point():
        raise ValueError("actions must be integer action indices")
    action_tensor = action_tensor.to(dtype=torch.long)
    if action_tensor.shape != logits.shape[:-1]:
        raise ValueError(
            f"actions shape {tuple(action_tensor.shape)} does not match "
            f"logits leading shape {tuple(logits.shape[:-1])}"
        )
    if action_tensor.numel() and (
        int(action_tensor.min()) < 0
        or int(action_tensor.max()) >= ACTION_COUNT
    ):
        raise ValueError(f"actions must be in [0, {ACTION_COUNT - 1}]")
    log_probs = torch.log_softmax(logits, dim=-1)
    selected_log_probs = log_probs.gather(
        -1, action_tensor.unsqueeze(-1)
    ).squeeze(-1)
    return selected_log_probs, _entropy_from_log_probs(log_probs)


def action_names(actions: torch.Tensor | Sequence[Any]) -> Any:
    """Convert action indices into Part 1 drone action names.

    A one-dimensional sequence maps to ``list[str]``; higher-dimensional
    tensors map recursively to nested lists with the same leading shape.
    """

    if isinstance(actions, torch.Tensor):
        tensor = actions.detach()
        if tensor.dtype == torch.bool or tensor.is_floating_point():
            raise ValueError("actions must be integer action indices")
        if tensor.ndim == 0:
            index = int(tensor.item())
            if not 0 <= index < ACTION_COUNT:
                raise ValueError(f"action index {index} is out of range")
            return DRONE_ACTIONS[index]
        if tensor.ndim > 1:
            return [action_names(row) for row in tensor]
        indices = tensor.tolist()
    else:
        if isinstance(actions, (str, bytes)):
            raise ValueError("actions must be integer action indices")
        indices = list(actions)
        if indices and isinstance(indices[0], (torch.Tensor, list, tuple)):
            return [action_names(item) for item in indices]
    names: list[str] = []
    for raw_index in indices:
        if isinstance(raw_index, bool) or not isinstance(
            raw_index, (int, np.integer)
        ):
            raise ValueError("actions must be integer action indices")
        index = int(raw_index)
        if not 0 <= index < ACTION_COUNT:
            raise ValueError(f"action index {index} is out of range")
        names.append(DRONE_ACTIONS[index])
    return names


def resolve_device(device: str | torch.device) -> torch.device:
    """Validate an explicit device choice and fail fast if unavailable."""

    if isinstance(device, torch.device):
        requested = device
    elif isinstance(device, str) and device.strip():
        try:
            requested = torch.device(device)
        except (RuntimeError, ValueError) as error:
            raise ValueError(f"invalid device {device!r}") from error
    else:
        raise ValueError("device must be a device string or torch.device")
    if requested.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                f"requested device {str(requested)!r} is unavailable: "
                "CUDA is not available"
            )
        if (
            requested.index is not None
            and requested.index >= torch.cuda.device_count()
        ):
            raise ValueError(
                f"requested device {str(requested)!r} is unavailable: "
                f"only {torch.cuda.device_count()} CUDA device(s) detected"
            )
    elif requested.type == "mps":
        available = bool(
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        )
        if not available:
            raise ValueError(
                f"requested device {str(requested)!r} is unavailable: "
                "MPS is not available"
            )
    elif requested.type != "cpu":
        raise ValueError(
            f"unsupported device type {requested.type!r}; expected cpu, mps, "
            "or cuda"
        )
    if requested.type == "cuda" and requested.index is None:
        requested = torch.device("cuda", torch.cuda.current_device())
    return requested


class LearnedPolicy:
    """Actor/critic bundle and runner-compatible greedy policy callable.

    The object is callable with raw per-drone observations exactly like
    :class:`~aeromarl.baseline.BaselineExplorer`. It tracks the current step
    index (the existing runner provides no explicit step counter) and advances
    ``step_progress`` in the actor encoding on each call. It also accepts
    :class:`~aeromarl.adapter.ActorBatch` / ``CriticBatch`` inputs through
    :meth:`stochastic_actions`, :meth:`deterministic_action_indices`,
    :meth:`actor_logits`, and :meth:`critic_values` for training and
    evaluation.
    """

    def __init__(
        self,
        actor: ActorNetwork | None = None,
        critic: CriticNetwork | None = None,
        *,
        env_config: Config | None = None,
        network_config: NetworkConfig | None = None,
        metadata: Any = None,
        device: str | torch.device = "cpu",
        legal_move_masking: bool = False,
    ) -> None:
        if actor is not None and not isinstance(actor, ActorNetwork):
            raise TypeError("actor must be an ActorNetwork")
        if critic is not None and not isinstance(critic, CriticNetwork):
            raise TypeError("critic must be a CriticNetwork")
        if not isinstance(legal_move_masking, bool):
            raise ValueError("legal_move_masking must be a boolean")
        network_config = network_config or (
            actor.config if actor is not None else None
        ) or (
            critic.config if critic is not None else None
        ) or NetworkConfig()
        if actor is not None and actor.config != network_config:
            raise ValueError("actor network config does not match network_config")
        if critic is not None and critic.config != network_config:
            raise ValueError("critic network config does not match network_config")

        self.network_config = network_config
        self.env_config = env_config if env_config is not None else load_config()
        if self.env_config.size > MAX_MAP_SIZE:
            raise ValueError(
                f"environment size {self.env_config.size} exceeds actor "
                f"maximum map size {MAX_MAP_SIZE}"
            )
        self.encoder = ObservationEncoder(self.env_config)
        self.actor = actor if actor is not None else ActorNetwork(network_config)
        self.critic = (
            critic if critic is not None else CriticNetwork(network_config)
        )
        self.metadata = metadata
        self.legal_move_masking = legal_move_masking
        self.device = resolve_device(device)
        self.actor.to(self.device)
        self.critic.to(self.device)
        self._step = 0
        self._last_memories: list[np.ndarray] | None = None

    @property
    def current_step(self) -> int:
        """Step index that will be used for the next callable invocation."""

        return self._step

    def reset(self) -> None:
        """Reset tracked episode step progress for a new episode."""

        self._step = 0
        self._last_memories = None

    def reset_episode(self) -> None:
        """Alias for :meth:`reset`, called by the runner at episode start."""

        self.reset()

    def to(self, device: str | torch.device) -> "LearnedPolicy":
        """Move actor and critic weights to ``device`` in place."""

        resolved = resolve_device(device)
        self.actor.to(resolved)
        self.critic.to(resolved)
        self.device = resolved
        return self

    def actor_logits(self, batch: ActorBatch) -> torch.Tensor:
        """Compute ``(*batch, 5)`` logits from an ``ActorBatch``."""

        return self.actor(
            batch.memory.to(self.device),
            batch.sensor.to(self.device),
            batch.position.to(self.device),
            batch.step_progress.to(self.device),
        )

    def critic_values(self, batch: CriticBatch) -> torch.Tensor:
        """Compute ``(*batch)`` scalar values from a ``CriticBatch``."""

        return self.critic(
            batch.grid.to(self.device),
            batch.step_progress.to(self.device),
        )

    def stochastic_actions(
        self,
        batch: ActorBatch,
        *,
        generator: torch.Generator | None = None,
    ) -> ActionSample:
        """Sample stochastic actions with per-drone log-probs and entropies."""

        logits = self.actor_logits(batch)
        return sample_actions(logits, generator=generator)

    def deterministic_action_indices(self, batch: ActorBatch) -> torch.Tensor:
        """Select deterministic greedy action indices for an ``ActorBatch``."""

        with torch.no_grad():
            logits = self.actor_logits(batch)
            return deterministic_actions(logits)

    def evaluate_actions(
        self, batch: ActorBatch, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log-probs and entropies for logged action indices."""

        logits = self.actor_logits(batch)
        return action_log_probs_and_entropies(logits, actions)

    def encode_observations(
        self, observations: Sequence[dict[str, Any]], *, step: int
    ) -> ActorBatch:
        """Encode a single environment's per-drone observations into a batch."""

        if not observations:
            raise ValueError("at least one observation is required")
        encodings = [
            self.encoder.encode_actor(observation, step=step)
            for observation in observations
        ]
        return ActorBatch.from_encodings(encodings)

    def deterministic_actions_for_observations(
        self, observations: Sequence[dict[str, Any]], *, step: int
    ) -> list[str]:
        """Encode observations at an explicit ``step`` and select greedy actions."""

        batch = self.encode_observations(observations, step=step)
        with torch.no_grad():
            logits = self.actor_logits(batch)
            indices = deterministic_actions(logits)
        return action_names(indices)

    def _observations_signal_new_episode(
        self, observations: Sequence[dict[str, Any]]
    ) -> bool:
        if self._last_memories is None:
            return False
        if self._step >= self.env_config.step_limit:
            return True
        if len(observations) != len(self._last_memories):
            return True
        for previous, observation in zip(self._last_memories, observations):
            current = np.asarray(observation["memory"])
            if previous.shape != current.shape:
                return True
            known = previous != CELL_UNKNOWN
            # Within one episode a drone's private memory never forgets cells
            # or changes values it has already observed. Any regression signals
            # a fresh episode reset through the existing runner.
            if not np.array_equal(previous[known], current[known]):
                return True
        return False

    def __call__(
        self, observations: Sequence[dict[str, Any]]
    ) -> list[str]:
        """Return one deterministic greedy drone action per observation."""

        if not observations:
            return []
        if self._observations_signal_new_episode(observations):
            self.reset()
        step = self._step
        actions = self.deterministic_actions_for_observations(
            observations, step=step
        )
        self._step += 1
        self._last_memories = [
            np.array(observation["memory"], copy=True)
            for observation in observations
        ]
        return actions
