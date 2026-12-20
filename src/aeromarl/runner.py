"""Episode runner and recorded episode results.

A policy is a callable that maps the current list of per-drone observations
to one action per drone. :func:`run_episode` resets the environment, drives
the policy until the environment reports the episode is done, and returns a
recorded :class:`EpisodeResult` containing the transitions, per-drone team
rewards, and summary statistics needed by metrics and playback.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np


def _snapshot(value: Any) -> Any:
    """Recursively copy recorded values away from caller-owned objects."""

    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_snapshot(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)
    return copy.deepcopy(value)


def _values_equal(left: Any, right: Any) -> bool:
    """Compare nested observation/info values, including NumPy arrays."""

    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return np.array_equal(left, right)
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return False
        return all(_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(_values_equal(a, b) for a, b in zip(left, right))
    return bool(left == right)


Policy = Callable[[Sequence[dict[str, Any]]], Sequence[str]]


@dataclass(frozen=True)
class Transition:
    """One recorded step of an episode."""

    observations: list[dict[str, Any]]
    actions: list[str]
    rewards: list[float]
    next_observations: list[dict[str, Any]]
    done: bool
    info: dict[str, Any]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Transition):
            return NotImplemented
        return _values_equal(self.__dict__, other.__dict__)


@dataclass(frozen=True)
class EpisodeResult:
    """Recorded result of a complete episode.

    ``summary`` mirrors ``final_info`` plus ``total_rewards``; it is kept as a
    compatibility convenience because metrics and tests read it directly.
    ``rewards`` is a compatibility alias for ``total_rewards``.
    """

    seed: int
    initial_observations: list[dict[str, Any]]
    initial_info: dict[str, Any]
    transitions: list[Transition]
    final_info: dict[str, Any]
    total_rewards: list[float]
    summary: dict[str, Any] = field(default_factory=dict)

    @property
    def rewards(self) -> list[float]:
        """Compatibility alias for :attr:`total_rewards`."""

        return self.total_rewards

    @property
    def steps(self) -> int:
        return int(self.summary["steps"])

    @property
    def done(self) -> bool:
        return bool(self.summary["done"])

    @property
    def actions(self) -> list[list[str]]:
        return [transition.actions for transition in self.transitions]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, EpisodeResult):
            return NotImplemented
        return _values_equal(self.__dict__, other.__dict__)


def run_episode(
    environment: Any, policy: Policy, seed: int
) -> EpisodeResult:
    """Reset ``environment`` with ``seed`` and run until the episode is done.

    If ``policy`` exposes a callable ``reset_episode`` hook (as
    :class:`~aeromarl.policy.LearnedPolicy` does), it is called once after the
    environment reset so stateful policies can restart per-episode tracking
    such as step progress. Part 1 policy callables are unaffected.
    """

    observations, info = environment.reset(seed=seed)
    reset_episode = getattr(policy, "reset_episode", None)
    if callable(reset_episode):
        reset_episode()
    initial_observations = _snapshot(observations)
    initial_info = _snapshot(info)
    transitions: list[Transition] = []
    total_rewards = [0.0] * len(observations)
    done = bool(info.get("done", False))

    while not done:
        step_observations = _snapshot(observations)
        actions = [str(action) for action in policy(observations)]
        next_observations, rewards, done, info = environment.step(actions)
        transitions.append(
            Transition(
                observations=step_observations,
                actions=actions,
                rewards=[float(reward) for reward in rewards],
                next_observations=_snapshot(next_observations),
                done=bool(done),
                info=_snapshot(info),
            )
        )
        total_rewards = [
            total + float(reward)
            for total, reward in zip(total_rewards, rewards)
        ]
        observations = next_observations

    final_info = _snapshot(info)
    summary = _snapshot(final_info)
    summary["total_rewards"] = list(total_rewards)
    return EpisodeResult(
        seed=seed,
        initial_observations=initial_observations,
        initial_info=initial_info,
        transitions=transitions,
        final_info=final_info,
        total_rewards=total_rewards,
        summary=summary,
    )
