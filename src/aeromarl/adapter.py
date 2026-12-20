"""Training-facing batched adapter over seeded in-process AeroMARL worlds.

The adapter owns multiple independent :class:`~aeromarl.env.AeroMARLEnv`
instances and turns their raw observations into fixed-shape actor and critic
tensors. It returns raw team rewards, done flags, and explicit
terminated/truncated flags while preserving the Part 1 environment rules and
outcomes. Environments reset and finish independently: a partial reset can
re-seed finished environments while preserving active ones, and a done
environment can be skipped until it is reset.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping, Sequence

import torch

from aeromarl.config import Config, load_config
from aeromarl.encoding import (
    ActorEncoding,
    CriticEncoding,
    ObservationEncoder,
)
from aeromarl.env import ACTION_DELTAS, AeroMARLEnv
from aeromarl.validation import validate_positive_int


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

    @classmethod
    def from_encodings(
        cls, encodings: Sequence[ActorEncoding]
    ) -> "ActorBatch":
        """Stack per-drone encodings along a new leading dimension."""

        items = list(encodings)
        if not items:
            raise ValueError("at least one actor encoding is required")
        return cls(
            memory=torch.stack([item.memory for item in items]),
            sensor=torch.stack([item.sensor for item in items]),
            position=torch.stack([item.position for item in items]),
            step_progress=torch.stack(
                [item.step_progress for item in items]
            ),
        )

    @classmethod
    def stack(
        cls, batches: Sequence["ActorBatch"], dim: int = 0
    ) -> "ActorBatch":
        """Field-wise ``torch.stack`` of actor batches along ``dim``."""

        items = list(batches)
        if not items:
            raise ValueError("at least one ActorBatch is required")
        return cls(
            **{
                field.name: torch.stack(
                    [getattr(batch, field.name) for batch in items], dim=dim
                )
                for field in fields(cls)
            }
        )

    @classmethod
    def concat(
        cls, batches: Sequence["ActorBatch"], dim: int = 0
    ) -> "ActorBatch":
        """Field-wise ``torch.cat`` of actor batches along ``dim``."""

        items = list(batches)
        if not items:
            raise ValueError("at least one ActorBatch is required")
        return cls(
            **{
                field.name: torch.cat(
                    [getattr(batch, field.name) for batch in items], dim=dim
                )
                for field in fields(cls)
            }
        )


@dataclass(frozen=True)
class CriticBatch:
    """Batched critic inputs for every environment.

    Shapes are ``grid (N, 6, 32, 32)`` and ``step_progress (N,)``.
    """

    grid: torch.Tensor
    step_progress: torch.Tensor

    @classmethod
    def from_encodings(
        cls, encodings: Sequence[CriticEncoding]
    ) -> "CriticBatch":
        """Stack per-environment critic encodings along a new dimension."""

        items = list(encodings)
        if not items:
            raise ValueError("at least one critic encoding is required")
        return cls(
            grid=torch.stack([item.grid for item in items]),
            step_progress=torch.stack(
                [item.step_progress for item in items]
            ),
        )

    @classmethod
    def stack(
        cls, batches: Sequence["CriticBatch"], dim: int = 0
    ) -> "CriticBatch":
        """Field-wise ``torch.stack`` of critic batches along ``dim``."""

        items = list(batches)
        if not items:
            raise ValueError("at least one CriticBatch is required")
        return cls(
            **{
                field.name: torch.stack(
                    [getattr(batch, field.name) for batch in items], dim=dim
                )
                for field in fields(cls)
            }
        )

    @classmethod
    def concat(
        cls, batches: Sequence["CriticBatch"], dim: int = 0
    ) -> "CriticBatch":
        """Field-wise ``torch.cat`` of critic batches along ``dim``."""

        items = list(batches)
        if not items:
            raise ValueError("at least one CriticBatch is required")
        return cls(
            **{
                field.name: torch.cat(
                    [getattr(batch, field.name) for batch in items], dim=dim
                )
                for field in fields(cls)
            }
        )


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
    return ActorBatch.stack(
        [
            ActorBatch.from_encodings(env_encodings)
            for env_encodings in encodings
        ]
    )


def _stack_critic_batch(encodings: list[CriticEncoding]) -> CriticBatch:
    return CriticBatch.from_encodings(encodings)


def _snapshot_env(env: AeroMARLEnv) -> dict[str, Any]:
    return {
        "size": env.size,
        "sensor_radius": env.sensor_radius,
        "walls": env.walls.copy(),
        "drone_positions": list(env.drone_positions),
        "survivors": set(env.survivors),
        "found_survivors": set(env.found_survivors),
        "covered": env.covered.copy(),
        "memories": [memory.copy() for memory in env.memories],
        "open_cell_observations": env.open_cell_observations,
        "steps": env.steps,
        "collisions": env.collisions,
        "drone_collisions": list(env.drone_collisions),
        "done": env.done,
        "seed": env.seed,
    }


def _restore_env(env: AeroMARLEnv, snapshot: Mapping[str, Any]) -> None:
    for name, value in snapshot.items():
        setattr(env, name, value)


class TrainingEnvAdapter:
    """Run several seeded :class:`AeroMARLEnv` instances in process.

    Instances are independent and receive explicit per-environment seeds on
    :meth:`reset`; passing ``None`` for an already-initialized environment
    preserves it, so finished environments can be reset individually. Steps
    accept one action sequence per environment using the same five action
    names as the Part 1 environment, or ``None`` to skip an environment that
    has already finished. Batch steps validate every environment before any
    environment advances and roll back on unexpected errors. Episode
    completion is reported both as the environment ``done`` flag and as
    ``terminated`` (all survivors found, including zero-survivor episodes)
    versus ``truncated`` (step limit reached with survivors remaining).
    """

    def __init__(
        self,
        config: Config | None = None,
        num_envs: int = 1,
        *,
        encoder: ObservationEncoder | None = None,
    ) -> None:
        self.num_envs = validate_positive_int(num_envs, "num_envs")
        self.config = config if config is not None else load_config()
        self.encoder = (
            encoder if encoder is not None else ObservationEncoder(self.config)
        )
        self.envs = [AeroMARLEnv(self.config) for _ in range(self.num_envs)]
        self._observations: list[list[dict[str, Any]] | None] = [
            None
        ] * self.num_envs
        self._infos: list[dict[str, Any] | None] = [None] * self.num_envs
        self._rewards: list[float] = [0.0] * self.num_envs

    def _build_batch(
        self,
        raw_observations: list[Any],
        infos: list[Any],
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

    def _current_batch(self) -> AdapterBatch:
        if any(item is None for item in self._observations) or any(
            item is None for item in self._infos
        ):
            raise RuntimeError(
                "reset() must provide a seed for every environment before "
                "building a batch"
            )
        return self._build_batch(
            list(self._observations),
            list(self._infos),
            list(self._rewards),
        )

    def _validate_seeds(
        self, seeds: Sequence[int | None]
    ) -> list[int | None]:
        if isinstance(seeds, (str, bytes, Mapping)):
            raise ValueError(
                "seeds must be a sequence with one seed per environment"
            )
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
        for index, seed in enumerate(seed_list):
            if seed is None and self._observations[index] is None:
                raise ValueError(
                    f"environment {index} has not been reset yet; provide a "
                    "seed for every environment on the first reset"
                )
        return seed_list

    def reset(self, seeds: Sequence[int | None]) -> AdapterBatch:
        """Reset seeded environments and return the updated batch.

        Entries may be seeds or ``None``; ``None`` preserves an already
        initialized environment unchanged. The reset is rolled back if any
        environment fails to reset.
        """

        seed_list = self._validate_seeds(seeds)
        snapshots = {
            index: _snapshot_env(self.envs[index])
            for index, seed in enumerate(seed_list)
            if seed is not None
        }
        observations = list(self._observations)
        infos = list(self._infos)
        rewards = list(self._rewards)
        try:
            for index, seed in enumerate(seed_list):
                if seed is None:
                    continue
                raw_observations, info = self.envs[index].reset(seed=seed)
                observations[index] = raw_observations
                infos[index] = info
                rewards[index] = 0.0
        except Exception:
            for index, snapshot in snapshots.items():
                _restore_env(self.envs[index], snapshot)
            raise

        self._observations = observations
        self._infos = infos
        self._rewards = rewards
        return self._current_batch()

    def reset_env(self, index: int, seed: int) -> AdapterBatch:
        """Reset one environment with ``seed`` while preserving the others."""

        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < self.num_envs
        ):
            raise ValueError(
                f"environment index must be between 0 and {self.num_envs - 1}"
            )
        seeds: list[int | None] = [None] * self.num_envs
        seeds[index] = seed
        return self.reset(seeds)

    def _validate_action_sets(
        self, actions: Any
    ) -> list[list[str] | None]:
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
        validated: list[list[str] | None] = []
        for env_index, (env, action_set) in enumerate(
            zip(self.envs, action_sets)
        ):
            if self._observations[env_index] is None:
                raise RuntimeError(
                    f"reset() must be called before step() for environment "
                    f"{env_index}"
                )
            if action_set is None:
                if not env.done:
                    raise ValueError(
                        f"cannot skip active environment {env_index}; provide "
                        "an action set for every active environment"
                    )
                validated.append(None)
                continue
            if env.done:
                raise RuntimeError(
                    f"episode is done for environment {env_index}; reset it "
                    "before stepping"
                )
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

    def step(self, actions: Sequence[Sequence[str] | None]) -> AdapterBatch:
        """Apply one simultaneous step per active environment.

        All action sets are validated before any environment advances. A
        ``None`` entry skips an environment that is already done (returning
        zero reward for it while preserving its terminal state); stepping a
        done environment or skipping an active one is rejected. Earlier
        environments are rolled back if a later environment step fails.
        """

        action_sets = self._validate_action_sets(actions)
        snapshots = {
            index: _snapshot_env(self.envs[index])
            for index, action_set in enumerate(action_sets)
            if action_set is not None
        }
        observations = list(self._observations)
        infos = list(self._infos)
        rewards = list(self._rewards)
        try:
            for index, (env, action_set) in enumerate(
                zip(self.envs, action_sets)
            ):
                if action_set is None:
                    rewards[index] = 0.0
                    continue
                raw_observations, env_rewards, _, info = env.step(action_set)
                observations[index] = raw_observations
                infos[index] = info
                rewards[index] = (
                    float(env_rewards[0]) if env_rewards else 0.0
                )
        except Exception:
            for index, snapshot in snapshots.items():
                _restore_env(self.envs[index], snapshot)
            raise

        self._observations = observations
        self._infos = infos
        self._rewards = rewards
        return self._current_batch()
