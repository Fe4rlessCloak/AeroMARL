"""Fixed Part 2 evaluation presets and disjoint scenario seed splits.

The three evaluation presets and the training/validation/test seed ranges are
defined once here so training, evaluation, and learned playback all share the
same world settings and scenario protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from aeromarl.config import Config, RewardWeights


@dataclass(frozen=True)
class SeedRange:
    """Inclusive scenario seed range for one evaluation split."""

    name: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("seed range name must be a non-empty string")
        for label, value in (("start", self.start), ("end", self.end)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(
                    f"seed range {label} must be a non-negative integer"
                )
        if self.end < self.start:
            raise ValueError("seed range end must be at least its start")

    @property
    def seeds(self) -> tuple[int, ...]:
        """Return every seed in this inclusive range, in ascending order."""

        return tuple(range(self.start, self.end + 1))

    def __len__(self) -> int:
        return self.end - self.start + 1

    def __contains__(self, seed: object) -> bool:
        return (
            not isinstance(seed, bool)
            and isinstance(seed, int)
            and self.start <= seed <= self.end
        )


def _make_presets() -> dict[str, Config]:
    rewards = RewardWeights()
    return {
        "default": Config(
            size=16,
            wall_density=0.15,
            drones=3,
            survivors=3,
            sensor_radius=3,
            step_limit=200,
            rewards=rewards,
        ),
        "hard_medium": Config(
            size=20,
            wall_density=0.15,
            drones=4,
            survivors=5,
            sensor_radius=2,
            step_limit=100,
            rewards=rewards,
        ),
        "hard_large": Config(
            size=24,
            wall_density=0.20,
            drones=4,
            survivors=6,
            sensor_radius=2,
            step_limit=150,
            rewards=rewards,
        ),
    }


_RAW_PRESETS = _make_presets()
PRESET_NAMES: tuple[str, ...] = tuple(_RAW_PRESETS)
EVALUATION_PRESETS: Mapping[str, Config] = MappingProxyType(_RAW_PRESETS)

SCENARIO_SEED_RANGES: Mapping[str, SeedRange] = MappingProxyType(
    {
        "training": SeedRange("training", 0, 999),
        "validation": SeedRange("validation", 5000, 5029),
        "test": SeedRange("test", 10000, 10099),
    }
)
SPLIT_NAMES: tuple[str, ...] = tuple(SCENARIO_SEED_RANGES)


def _assert_disjoint_seed_ranges() -> None:
    ranges = list(SCENARIO_SEED_RANGES.values())
    for index, left in enumerate(ranges):
        for right in ranges[index + 1 :]:
            if not (left.end < right.start or right.end < left.start):
                raise RuntimeError(
                    f"scenario seed ranges {left.name!r} and {right.name!r} "
                    "must be disjoint"
                )


_assert_disjoint_seed_ranges()


def preset_config(preset: str) -> Config:
    """Return the shared :class:`Config` for a named evaluation preset."""

    if not isinstance(preset, str) or preset not in EVALUATION_PRESETS:
        raise ValueError(
            f"unknown evaluation preset {preset!r}; expected one of "
            + ", ".join(PRESET_NAMES)
        )
    return EVALUATION_PRESETS[preset]


def split_seed_range(split: str) -> SeedRange:
    """Return the fixed inclusive seed range for ``split``."""

    if not isinstance(split, str) or split not in SCENARIO_SEED_RANGES:
        raise ValueError(
            f"unknown scenario split {split!r}; expected one of "
            + ", ".join(SPLIT_NAMES)
        )
    return SCENARIO_SEED_RANGES[split]


def seeds_for_split(split: str, count: int | None = None) -> tuple[int, ...]:
    """Return all seeds in ``split`` or the first deterministic ``count``."""

    seed_range = split_seed_range(split)
    seeds = seed_range.seeds
    if count is None:
        return seeds
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count must be a positive integer")
    if count < 1 or count > len(seeds):
        raise ValueError(
            f"count must be between 1 and {len(seeds)} for split {split!r}"
        )
    return seeds[:count]


def validate_scenario_seeds(
    split: str, seeds: Sequence[int]
) -> tuple[int, ...]:
    """Validate that ``seeds`` are unique and inside ``split``'s seed range.

    Returns the seeds as a sorted canonical tuple so repeated evaluations of
    the same scenario set are order-independent and deterministic.
    """

    seed_range = split_seed_range(split)
    if isinstance(seeds, (str, bytes, Mapping)):
        raise ValueError("seeds must be a sequence of integers")
    try:
        raw_seeds = list(seeds)
    except TypeError as error:
        raise ValueError("seeds must be a sequence of integers") from error
    validated: list[int] = []
    seen: set[int] = set()
    for seed in raw_seeds:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("scenario seeds must be integers")
        if seed not in seed_range:
            raise ValueError(
                f"seed {seed} is outside the {split!r} range "
                f"[{seed_range.start}, {seed_range.end}]"
            )
        if seed in seen:
            raise ValueError(f"duplicate scenario seed {seed} for {split!r}")
        seen.add(seed)
        validated.append(seed)
    return tuple(sorted(validated))
