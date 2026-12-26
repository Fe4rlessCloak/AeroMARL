"""Training configuration and CLI argument handling for Part 2 MAPPO."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Mapping

import yaml

from aeromarl.networks import ACTOR_ARCHITECTURES, CRITIC_ARCHITECTURES
from aeromarl.ppo import PPOConfig
from aeromarl.presets import PRESET_NAMES, seeds_for_split
from aeromarl.validation import (
    validate_non_negative_int,
    validate_positive_int,
)

DEFAULT_TRAINING_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "training_default.yaml"
)

# ADR-0002 device/budget requirements: budgets above the smoke threshold are
# full training and require a CUDA GPU with at least 16 GB nominal VRAM
# (16e9 bytes, so a nominal 16 GB card reporting ~15.6 GiB qualifies).
# CPU/MPS training is limited to smoke budgets at or below this threshold.
SMOKE_TRAINING_MAX_ENVIRONMENT_STEPS = 10_000
FULL_TRAINING_MIN_CUDA_MEMORY_BYTES = 16_000_000_000

_PPO_DEFAULTS = PPOConfig()
_PPO_FIELD_NAMES = tuple(field.name for field in fields(PPOConfig))


@dataclass(frozen=True)
class TrainingConfig:
    """All tunable settings for one Part 2 training run.

    PPO/GAE hyperparameters are owned and validated by
    :class:`~aeromarl.ppo.PPOConfig`; their defaults are inherited from it.
    The environment-step budget is ``total_environment_steps`` measured in
    per-environment transitions. Each rollout collects ``num_envs *
    rollout_steps`` transitions (capped to reach the budget with at most
    ``num_envs - 1`` final overshoot). Training always uses the canonical
    environment config for ``preset``.
    """

    preset: str = "default"
    seed: int = 0
    total_environment_steps: int = 300_000
    num_envs: int = 8
    rollout_steps: int = 64
    learning_rate: float = _PPO_DEFAULTS.learning_rate
    discount: float = _PPO_DEFAULTS.discount
    gae_lambda: float = _PPO_DEFAULTS.gae_lambda
    clip_range: float = _PPO_DEFAULTS.clip_range
    epochs: int = _PPO_DEFAULTS.epochs
    minibatches: int = _PPO_DEFAULTS.minibatches
    entropy_coef: float = _PPO_DEFAULTS.entropy_coef
    value_coef: float = _PPO_DEFAULTS.value_coef
    max_grad_norm: float = _PPO_DEFAULTS.max_grad_norm
    normalize_advantages: bool = _PPO_DEFAULTS.normalize_advantages
    separate_grad_clipping: bool = _PPO_DEFAULTS.separate_grad_clipping
    validation_interval_steps: int = 20_000
    validation_scenario_count: int = 30
    validate_at_start: bool = True
    legal_move_masking: bool = False
    actor_architecture: str = "legacy"
    critic_architecture: str = "legacy"

    def __post_init__(self) -> None:
        if not isinstance(self.preset, str) or self.preset not in PRESET_NAMES:
            raise ValueError(
                f"unknown evaluation preset {self.preset!r}; expected one of "
                + ", ".join(PRESET_NAMES)
            )
        object.__setattr__(
            self,
            "seed",
            validate_non_negative_int(self.seed, "seed"),
        )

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
                self,
                name,
                validate_positive_int(getattr(self, name), name),
            )
        # Validate the count against the fixed validation split size.
        seeds_for_split("validation", count=self.validation_scenario_count)
        if not isinstance(self.validate_at_start, bool):
            raise ValueError("validate_at_start must be a boolean")
        if not isinstance(self.legal_move_masking, bool):
            raise ValueError("legal_move_masking must be a boolean")
        # normalize_advantages/separate_grad_clipping are validated by the
        # PPOConfig construction above (same ValueError/message).
        if (
            not isinstance(self.actor_architecture, str)
            or self.actor_architecture not in ACTOR_ARCHITECTURES
        ):
            raise ValueError(
                f"unsupported actor_architecture "
                f"{self.actor_architecture!r}; expected one of "
                + ", ".join(ACTOR_ARCHITECTURES)
            )
        if (
            not isinstance(self.critic_architecture, str)
            or self.critic_architecture not in CRITIC_ARCHITECTURES
        ):
            raise ValueError(
                f"unsupported critic_architecture "
                f"{self.critic_architecture!r}; expected one of "
                + ", ".join(CRITIC_ARCHITECTURES)
            )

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
        """Rebuild training settings.

        Rejects unknown keys and missing required keys. The fields
        ``actor_architecture``, ``critic_architecture``,
        ``normalize_advantages``, ``separate_grad_clipping`` and
        ``legal_move_masking`` are legacy-optional: when absent their
        dataclass defaults apply.
        """

        if not isinstance(data, Mapping):
            raise ValueError("training config must be a mapping")
        expected = {field.name for field in fields(cls)}
        keys = set(data)
        # Legacy schemas predate these opt-in fields; their defaults apply.
        optional = {
            "actor_architecture",
            "critic_architecture",
            "normalize_advantages",
            "separate_grad_clipping",
            "legal_move_masking",
        }
        missing = expected - keys - optional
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
        return cls(**{name: data[name] for name in expected if name in data})


_TRAINING_CONFIG_FIELDS = tuple(
    field.name for field in fields(TrainingConfig)
)


def load_training_config(
    path: Path | str | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> TrainingConfig:
    """Load training settings from flat YAML, then apply non-None overrides."""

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
        help="environment-step budget (budgets above 10000 are full training "
        "and require CUDA with >=16 GB VRAM; CPU/MPS are smoke-only)",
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
    parser.add_argument(
        "--actor-architecture",
        dest="actor_architecture",
        choices=ACTOR_ARCHITECTURES,
        default=None,
        help="actor architecture identifier",
    )
    parser.add_argument(
        "--critic-architecture",
        dest="critic_architecture",
        choices=CRITIC_ARCHITECTURES,
        default=None,
        help="critic architecture identifier",
    )
    parser.add_argument(
        "--normalize-advantages",
        dest="normalize_advantages",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="normalize advantages before PPO minibatch updates",
    )
    parser.add_argument(
        "--separate-grad-clipping",
        dest="separate_grad_clipping",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="clip actor and critic gradients separately",
    )
    parser.add_argument(
        "--legal-move-masking",
        dest="legal_move_masking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="exclude moves illegal in the current sensor window "
        "(originally outside the contract in #25; approved by ADR-0003 "
        "as an opt-in variant, default off)",
    )
    return parser


def training_config_from_args(args: argparse.Namespace) -> TrainingConfig:
    """Build a :class:`TrainingConfig` from parsed CLI arguments."""

    overrides = {
        name: getattr(args, name, None)
        for name in _TRAINING_CONFIG_FIELDS
    }
    return load_training_config(
        getattr(args, "config", None), overrides=overrides
    )
