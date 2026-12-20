"""Training-facing batched adapter over seeded in-process AeroMARL worlds.

The adapter owns multiple independent :class:`~aeromarl.env.AeroMARLEnv`
instances and turns their raw observations into fixed-shape actor and critic
tensors. It returns raw team rewards, done flags, and explicit
terminated/truncated flags while preserving the Part 1 environment rules and
outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

from aeromarl.config import Config, load_config
from aeromarl.encoding import ActorEncoding, CriticEncoding, ObservationEncoder
from aeromarl.env import ACTION_DELTAS, AeroMARLEnv


@dataclass(frozen=True)
class ActorBatch:
    """Batched actor inputs for every environment and drone.

    Shapes are ``memory (N, D, 3, 32, 32)``, ``sensor (N, D, 4, 7, 7)``,
    ``position (N, D, 2)``, and ``step_progress (N, D)``.
    """

    memory: torch.Tensor
    sensor: torch.Tensor
    position: torch.Tensor
    step_progress: torch.Tensor


@dataclass(frozen=True)
class CriticBatch:
    """Batched critic inputs for every environment.

    Shapes are ``grid (N, 6, 32, 32)`` and ``step_progress (N,)``.
    """

    grid: torch.Tensor
    step_progress: torch.Tensor


@dataclass(frozen=True)
class AdapterBatch:
    """Result of an adapter reset or step.

    ``rewards`` holds the raw Part 1 team reward per environment (shape
    ``(N,)``). ``done``, ``terminated``, and ``truncated`` are boolean tensors
    of shape ``(N,)``; a time-limit end with survivors remaining is marked
    ``truncated`` rather than ``terminated``. ``observations`` and ``infos``
    retain the raw per-environment environment data.
    """

    actor: ActorBatch
    critic: CriticBatch
    rewards: torch.Tensor
    done: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    observations: list[list[dict[str, Any]]]
    infos: list[dict[str, Any]]


def _completion_flags(info: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    done = bool(info.get("done", False))
    total_survivors = int(info.get("total_survivors", 0))
    found_count = int(info.get("found_count", 0))
    terminated = done and found_count >= total_survivors
    truncated = done and not terminated
    return done, terminated, truncated


def _stack_actor_batch(
    encodings: list[list[ActorEncoding]],
) -> ActorBatch:
    return ActorBatch(
        memory=torch.stack(
            [
                torch.stack([encoding.memory for encoding in env_encodings])
                for env_encodings in encodings
            ]
        ),
        sensor=torch.stack(
            [
                torch.stack([encoding.sensor for encoding in env_encodings])
                for env_encodings in encodings
            ]
        ),
        position=torch.stack(
            [
                torch.stack([encoding.position for encoding in env_encodings])
                for env_encodings in encodings
            ]
        ),
        step_progress=torch.stack(
            [
                torch.stack(
                    [encoding.step_progress for encoding in env_encodings]
                )
                for env_encodings in encodings
            ]
        ),
    )


def _stack_critic_batch(encodings: list[CriticEncoding]) -> CriticBatch:
    return CriticBatch(
        grid=torch.stack([encoding.grid for encoding in encodings]),
        step_progress=torch.stack(
            [encoding.step_progress for encoding in encodings]
        ),
    )


class TrainingEnvAdapter:
    """Run several seeded :class:`AeroMARLEnv` instances in process.

    Instances are independent and receive explicit per-environment seeds on
    :meth:`reset`. Steps accept one action sequence per environment using the
    same five action names as the Part 1 environment. Episode completion is
    reported both as the environment ``done`` flag and as ``terminated``
    (all survivors found, including zero-survivor episodes) versus
    ``truncated`` (step limit reached with survivors remaining).
    """

    def __init__(
        self,
        config: Config | None = None,
        num_envs: int = 1,
        *,
        encoder: ObservationEncoder | None = None,
    ) -> None:
        if isinstance(num_envs, bool) or not isinstance(num_envs, int):
            raise ValueError("num_envs must be a positive integer")
        if num_envs < 1:
            raise ValueError("num_envs must be at least 1")
        self.config = config if config is not None else load_config()
        self.num_envs = num_envs
        self.encoder = (
            encoder if encoder is not None else ObservationEncoder(self.config)
        )
        self.envs = [AeroMARLEnv(self.config) for _ in range(num_envs)]

    def _build_batch(
        self,
        raw_observations: list[list[dict[str, Any]]],
        infos: list[dict[str, Any]],
        rewards: list[float],
    ) -> AdapterBatch:
        actor_encodings = [
            [
                self.encoder.encode_actor(observation, step=env.steps)
                for observation in observations
            ]
            for env, observations in zip(self.envs, raw_observations)
        ]
        critic_encodings = [
            self.encoder.encode_critic(info) for info in infos
        ]
        flags = [_completion_flags(info) for info in infos]
        return AdapterBatch(
            actor=_stack_actor_batch(actor_encodings),
            critic=_stack_critic_batch(critic_encodings),
            rewards=torch.tensor(rewards, dtype=torch.float32),
            done=torch.tensor([flag[0] for flag in flags], dtype=torch.bool),
            terminated=torch.tensor(
                [flag[1] for flag in flags], dtype=torch.bool
            ),
            truncated=torch.tensor([flag[2] for flag in flags], dtype=torch.bool),
            observations=raw_observations,
            infos=infos,
        )

    def reset(self, seeds: Sequence[int]) -> AdapterBatch:
        """Reset every environment with its own seed and return a batch."""

        if isinstance(seeds, (str, bytes, Mapping)):
            raise ValueError("seeds must be a sequence with one seed per environment")
        try:
            seed_list = list(seeds)
        except TypeError as error:
            raise ValueError(
                "seeds must be a sequence with one seed per environment"
            ) from error
        if len(seed_list) != self.num_envs:
            raise ValueError(
                f"expected {self.num_envs} seed(s), one per environment, "
                f"got {len(seed_list)}"
            )

        raw_observations: list[list[dict[str, Any]]] = []
        infos: list[dict[str, Any]] = []
        for env, seed in zip(self.envs, seed_list):
            observations, info = env.reset(seed=seed)
            raw_observations.append(observations)
            infos.append(info)
        return self._build_batch(
            raw_observations,
            infos,
            rewards=[0.0] * self.num_envs,
        )

    def _validate_action_sets(
        self, actions: Any
    ) -> list[list[str]]:
        if isinstance(actions, (str, bytes, Mapping)):
            raise ValueError(
                "actions must be a sequence with one action set per environment"
            )
        try:
            action_sets = list(actions)
        except TypeError as error:
            raise ValueError(
                "actions must be a sequence with one action set per environment"
            ) from error
        if len(action_sets) != self.num_envs:
            raise ValueError(
                f"expected {self.num_envs} action set(s), one per environment, "
                f"got {len(action_sets)}"
            )
        validated: list[list[str]] = []
        for env_index, (env, action_set) in enumerate(
            zip(self.envs, action_sets)
        ):
            if isinstance(action_set, (str, bytes, Mapping)):
                raise ValueError(
                    f"action set for environment {env_index} must be a "
                    "sequence of drone actions"
                )
            try:
                action_list = list(action_set)
            except TypeError as error:
                raise ValueError(
                    f"action set for environment {env_index} must be a "
                    "sequence of drone actions"
                ) from error
            if len(action_list) != len(env.drone_positions):
                raise ValueError(
                    f"expected {len(env.drone_positions)} action(s), one per "
                    f"drone, got {len(action_list)} for environment {env_index}"
                )
            for drone_index, action in enumerate(action_list):
                if not isinstance(action, str) or action not in ACTION_DELTAS:
                    raise ValueError(
                        f"invalid action {action!r} for drone {drone_index} "
                        f"in environment {env_index}"
                    )
            validated.append(action_list)
        return validated

    def step(self, actions: Sequence[Sequence[str]]) -> AdapterBatch:
        """Apply one simultaneous step per environment and return a batch."""

        action_sets = self._validate_action_sets(actions)
        raw_observations: list[list[dict[str, Any]]] = []
        infos: list[dict[str, Any]] = []
        rewards: list[float] = []
        for env, action_set in zip(self.envs, action_sets):
            observations, env_rewards, _, info = env.step(action_set)
            raw_observations.append(observations)
            infos.append(info)
            rewards.append(float(env_rewards[0]) if env_rewards else 0.0)
        return self._build_batch(raw_observations, infos, rewards)
