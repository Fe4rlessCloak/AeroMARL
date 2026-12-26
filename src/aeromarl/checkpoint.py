"""Checkpoint save/load with architecture and metadata validation for Part 2.

A checkpoint stores actor and critic weights, the network architecture and
environment configuration needed to rebuild the policy, and audit metadata
(evaluation preset, training seed, configuration, code commit, training
device, environment steps, and wall-clock time). Loading reconstructs the
networks, validates format/architecture/config compatibility, and transfers
the weights to an explicitly requested device.
"""

from __future__ import annotations

import copy
import math
import subprocess
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch

from aeromarl.config import (
    Config,
    config_from_dict,
    config_to_dict,
)
from aeromarl.encoding import MAX_MAP_SIZE, MAX_SENSOR_RADIUS
from aeromarl.networks import ActorNetwork, CriticNetwork, NetworkConfig
from aeromarl.policy import LearnedPolicy, resolve_device

CHECKPOINT_FORMAT = "aeromarl-checkpoint"
CHECKPOINT_VERSION = 2
_SUPPORTED_CHECKPOINT_VERSIONS = (1, 2)
# Exact historical (v1) architecture key set, before actor/critic
# architecture identifiers were added in format v2.
_V1_ARCHITECTURE_KEYS = (
    "memory_channels",
    "sensor_channels",
    "critic_channels",
    "map_size",
    "sensor_window",
    "action_count",
    "actor_conv_channels",
    "sensor_conv_channels",
    "critic_conv_channels",
    "actor_hidden_dim",
    "critic_hidden_dim",
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOP_LEVEL_KEYS = (
    "format",
    "format_version",
    "architecture",
    "env_config",
    "actor_state_dict",
    "critic_state_dict",
    "metadata",
)


class CheckpointError(ValueError):
    """Raised when a checkpoint is corrupt, incompatible, or invalid."""


@dataclass(frozen=True)
class CheckpointMetadata:
    """Audit metadata stored alongside every saved learned policy.

    ``config`` records the environment configuration; ``training_config``
    records the full training configuration (PPO hyperparameters, rollout and
    validation cadence, budget, preset, and seed) when produced by a training
    run so a standalone checkpoint can reproduce its training settings.
    """

    preset: str
    training_seed: int
    config: Mapping[str, Any]
    code_commit: str
    device: str
    environment_steps: int
    wall_clock_seconds: float
    timestamp: str | None = None
    training_config: Mapping[str, Any] | None = None
    legal_move_masking: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.preset, str) or not self.preset.strip():
            raise ValueError("preset must be a non-empty string")
        if isinstance(self.training_seed, bool) or not isinstance(
            self.training_seed, int
        ):
            raise ValueError("training_seed must be an integer")
        if isinstance(self.config, Config):
            normalized_config: dict[str, Any] = config_to_dict(self.config)
        elif isinstance(self.config, Mapping):
            normalized_config = copy.deepcopy(dict(self.config))
        else:
            raise ValueError("config metadata must be a Config or mapping")
        if self.training_config is None:
            normalized_training_config: dict[str, Any] | None = None
        elif isinstance(self.training_config, Mapping):
            normalized_training_config = copy.deepcopy(
                dict(self.training_config)
            )
        else:
            raise ValueError(
                "training_config metadata must be a mapping or None"
            )
        if not isinstance(self.legal_move_masking, bool):
            raise ValueError("legal_move_masking must be a boolean")
        if not isinstance(self.code_commit, str) or not self.code_commit:
            raise ValueError("code_commit must be a non-empty string")
        if isinstance(self.device, torch.device):
            normalized_device = str(self.device)
        elif isinstance(self.device, str) and self.device.strip():
            normalized_device = self.device
        else:
            raise ValueError("device metadata must be a non-empty string")
        if isinstance(self.environment_steps, bool) or not isinstance(
            self.environment_steps, int
        ):
            raise ValueError("environment_steps must be a non-negative integer")
        if self.environment_steps < 0:
            raise ValueError("environment_steps must be a non-negative integer")
        if (
            isinstance(self.wall_clock_seconds, bool)
            or not isinstance(self.wall_clock_seconds, (int, float))
            or not math.isfinite(float(self.wall_clock_seconds))
            or float(self.wall_clock_seconds) < 0.0
        ):
            raise ValueError(
                "wall_clock_seconds must be a non-negative finite number"
            )
        if self.timestamp is None:
            resolved_timestamp = datetime.now(timezone.utc).isoformat()
        elif isinstance(self.timestamp, str) and self.timestamp:
            resolved_timestamp = self.timestamp
        else:
            raise ValueError("timestamp must be a non-empty string")

        object.__setattr__(self, "config", normalized_config)
        object.__setattr__(
            self, "training_config", normalized_training_config
        )
        object.__setattr__(self, "device", normalized_device)
        object.__setattr__(
            self, "wall_clock_seconds", float(self.wall_clock_seconds)
        )
        object.__setattr__(self, "timestamp", resolved_timestamp)

    def to_dict(self) -> dict[str, Any]:
        """Return a checkpoint-safe mapping of all metadata fields."""

        return {
            "preset": self.preset,
            "training_seed": self.training_seed,
            "config": copy.deepcopy(dict(self.config)),
            "training_config": (
                copy.deepcopy(dict(self.training_config))
                if self.training_config is not None
                else None
            ),
            "code_commit": self.code_commit,
            "device": self.device,
            "environment_steps": self.environment_steps,
            "wall_clock_seconds": self.wall_clock_seconds,
            "timestamp": self.timestamp,
            "legal_move_masking": self.legal_move_masking,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "CheckpointMetadata":
        """Validate and rebuild metadata from a checkpoint mapping."""

        if not isinstance(data, Mapping):
            raise ValueError("checkpoint metadata must be a mapping")
        expected_keys = {field.name for field in fields(cls)}
        missing = expected_keys - set(data) - {
            "training_config",
            "legal_move_masking",
        }
        if missing:
            raise ValueError(
                "checkpoint metadata is missing key(s): "
                + ", ".join(sorted(missing))
            )
        unknown = set(data) - expected_keys
        if unknown:
            raise ValueError(
                "checkpoint metadata has unknown key(s): "
                + ", ".join(sorted(unknown))
            )
        return cls(
            **{key: data[key] for key in expected_keys if key in data}
        )


def current_code_commit(cwd: Path | str | None = None) -> str:
    """Return the current git commit hash, or ``"unknown"`` outside git."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(cwd) if cwd is not None else _REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    commit = result.stdout.strip()
    return commit if commit else "unknown"


def state_dict_to_cpu(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a detached CPU clone snapshot of ``module``'s state dict.

    Shared by checkpoint saving and training-time best-parameter snapshots so
    both store identical, mutation-isolated CPU tensors.
    """

    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
    }


_state_dict_to_cpu = state_dict_to_cpu


def save_checkpoint(
    path: Path | str,
    policy: LearnedPolicy,
    metadata: CheckpointMetadata | Mapping[str, Any] | None = None,
) -> Path:
    """Save ``policy`` weights, architecture, env config, and metadata.

    ``metadata`` may be a :class:`CheckpointMetadata`, a mapping with the same
    fields, or omitted to use ``policy.metadata``. Tensors are stored on CPU so
    checkpoints trained on CUDA or MPS reload on any supported device.
    """

    if not isinstance(policy, LearnedPolicy):
        raise TypeError("policy must be a LearnedPolicy")
    if metadata is None:
        metadata = policy.metadata
    if isinstance(metadata, CheckpointMetadata):
        resolved_metadata = metadata
    elif isinstance(metadata, Mapping):
        try:
            resolved_metadata = CheckpointMetadata.from_dict(metadata)
        except (TypeError, ValueError) as error:
            raise CheckpointError(
                f"invalid checkpoint metadata: {error}"
            ) from error
    else:
        raise TypeError(
            "metadata must be CheckpointMetadata, a mapping, or set on policy"
        )
    if resolved_metadata.legal_move_masking != policy.legal_move_masking:
        raise CheckpointError(
            "checkpoint metadata legal_move_masking="
            f"{resolved_metadata.legal_move_masking!r} does not match "
            f"policy legal_move_masking={policy.legal_move_masking!r}"
        )
    training_config = resolved_metadata.training_config
    if training_config is not None and "legal_move_masking" in training_config:
        if training_config["legal_move_masking"] != (
            resolved_metadata.legal_move_masking
        ):
            raise CheckpointError(
                "checkpoint metadata legal_move_masking="
                f"{resolved_metadata.legal_move_masking!r} does not match "
                "training_config legal_move_masking="
                f"{training_config['legal_move_masking']!r}"
            )
    payload = {
        "format": CHECKPOINT_FORMAT,
        "format_version": CHECKPOINT_VERSION,
        "architecture": policy.network_config.to_dict(),
        "env_config": config_to_dict(policy.env_config),
        "actor_state_dict": state_dict_to_cpu(policy.actor),
        "critic_state_dict": state_dict_to_cpu(policy.critic),
        "metadata": resolved_metadata.to_dict(),
    }
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(payload, checkpoint_path)
    except OSError as error:
        raise CheckpointError(
            f"could not write checkpoint {checkpoint_path}: {error}"
        ) from error
    return checkpoint_path


def _validate_expected_config(
    actual: Config, expected: Config | Mapping[str, Any]
) -> None:
    if isinstance(expected, Config):
        expected_dict = config_to_dict(expected)
    elif isinstance(expected, Mapping):
        expected_dict = dict(expected)
    else:
        raise TypeError("expected_config must be a Config or mapping")
    actual_dict = config_to_dict(actual)
    unknown = set(expected_dict) - set(actual_dict)
    if unknown:
        raise CheckpointError(
            "expected_config has unknown environment setting(s): "
            + ", ".join(sorted(unknown))
        )
    for key, expected_value in expected_dict.items():
        actual_value = actual_dict[key]
        if key == "rewards" and isinstance(expected_value, Mapping):
            unknown_rewards = set(expected_value) - set(actual_value)
            if unknown_rewards:
                raise CheckpointError(
                    "expected_config has unknown reward setting(s): "
                    + ", ".join(sorted(unknown_rewards))
                )
            for reward_key, reward_value in expected_value.items():
                if actual_value[reward_key] != reward_value:
                    raise CheckpointError(
                        f"checkpoint config {key}.{reward_key}="
                        f"{actual_value[reward_key]!r} does not match expected "
                        f"{reward_value!r}"
                    )
        elif actual_value != expected_value:
            raise CheckpointError(
                f"checkpoint config {key}={actual_value!r} does not match "
                f"expected {expected_value!r}"
            )


CheckpointInput = Path | str | LearnedPolicy


def _validate_expected_legal_move_masking(
    actual: bool, expected: bool | None
) -> None:
    if expected is None:
        return
    if not isinstance(expected, bool):
        raise TypeError("expected_legal_move_masking must be a boolean or None")
    if actual != expected:
        raise CheckpointError(
            f"checkpoint legal_move_masking={actual!r} does not match "
            f"expected legal_move_masking={expected!r}"
        )


def _validate_training_config_legal_move_masking_agreement(
    metadata: CheckpointMetadata, raw_metadata: Any
) -> None:
    """Fail when stored metadata and training_config disagree on masking.

    Cross-validation applies only when both the raw payload metadata and
    the embedded training_config carry ``legal_move_masking``; legacy
    payloads missing the metadata key keep the default-False tolerance.
    """

    if not isinstance(raw_metadata, Mapping):
        return
    if "legal_move_masking" not in raw_metadata:
        return
    training_config = metadata.training_config
    if training_config is None or "legal_move_masking" not in training_config:
        return
    training_value = training_config["legal_move_masking"]
    if not isinstance(training_value, bool) or training_value != (
        metadata.legal_move_masking
    ):
        raise CheckpointError(
            "checkpoint metadata legal_move_masking="
            f"{metadata.legal_move_masking!r} does not match "
            "training_config legal_move_masking="
            f"{training_value!r}"
        )


def validate_policy_config(
    policy: Any,
    config: Config,
    *,
    preset: str,
    expected_legal_move_masking: bool | None = None,
) -> None:
    """Ensure an in-memory learned policy matches the requested preset."""

    if isinstance(policy, LearnedPolicy) and policy.env_config != config:
        raise ValueError(
            f"learned policy environment config does not match preset "
            f"{preset!r}"
        )
    if isinstance(policy, LearnedPolicy):
        _validate_expected_legal_move_masking(
            policy.legal_move_masking, expected_legal_move_masking
        )


def resolve_checkpoint(
    checkpoint: CheckpointInput,
    *,
    preset: str,
    config: Config,
    device: str | torch.device = "cpu",
    label: str | None = None,
    expected_legal_move_masking: bool | None = None,
) -> LearnedPolicy:
    """Resolve a checkpoint path or LearnedPolicy with preset compatibility.

    Paths are loaded with ``expected_preset`` and ``expected_config`` checks;
    existing policies are validated in memory so evaluation and playback share
    identical compatibility behavior. A checkpoint's masking variant is
    recovered from its own metadata; ``expected_legal_move_masking`` (when
    given) must match it, otherwise :class:`CheckpointError` is raised.
    """

    if isinstance(checkpoint, LearnedPolicy):
        validate_policy_config(
            checkpoint,
            config,
            preset=preset,
            expected_legal_move_masking=expected_legal_move_masking,
        )
        return checkpoint
    if isinstance(checkpoint, (str, Path)):
        return load_checkpoint(
            checkpoint,
            device=device,
            expected_preset=preset,
            expected_config=config,
            expected_legal_move_masking=expected_legal_move_masking,
        )
    subject = (
        f"checkpoint {label!r}" if label is not None else "checkpoint"
    )
    raise TypeError(f"{subject} must be a path or LearnedPolicy")


def _load_payload(path: Path) -> Mapping[str, Any]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise CheckpointError(
            f"could not load checkpoint {path}: {error}"
        ) from error
    if not isinstance(payload, Mapping):
        raise CheckpointError(
            f"checkpoint {path} must contain a mapping payload"
        )
    missing = set(_TOP_LEVEL_KEYS) - set(payload)
    if missing:
        raise CheckpointError(
            "checkpoint is missing key(s): " + ", ".join(sorted(missing))
        )
    unknown = set(payload) - set(_TOP_LEVEL_KEYS)
    if unknown:
        raise CheckpointError(
            "checkpoint has unknown key(s): " + ", ".join(sorted(unknown))
        )
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(
            f"unsupported checkpoint format {payload.get('format')!r}; "
            f"expected {CHECKPOINT_FORMAT!r}"
        )
    version = payload.get("format_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in _SUPPORTED_CHECKPOINT_VERSIONS
    ):
        raise CheckpointError(
            f"unsupported checkpoint format version {version!r}; "
            f"expected one of {_SUPPORTED_CHECKPOINT_VERSIONS}"
        )
    return payload


def _network_config_from_payload(
    payload: Mapping[str, Any],
) -> NetworkConfig:
    """Rebuild the network config, expanding genuine v1 payloads to legacy.

    V1 architectures must match the exact historical key set; the legacy
    architecture identifiers are then supplied. V2 requires the complete
    current schema (enforced by ``NetworkConfig.from_dict``).
    """

    architecture = payload["architecture"]
    if payload.get("format_version") == 1:
        if not isinstance(architecture, Mapping):
            raise ValueError("architecture must be a mapping")
        keys = set(architecture)
        missing = set(_V1_ARCHITECTURE_KEYS) - keys
        if missing:
            raise ValueError(
                "architecture is missing key(s): "
                + ", ".join(sorted(missing))
            )
        unknown = keys - set(_V1_ARCHITECTURE_KEYS)
        if unknown:
            raise ValueError(
                "architecture has unknown key(s): "
                + ", ".join(sorted(unknown))
            )
        architecture = {
            **architecture,
            "actor_architecture": "legacy",
            "critic_architecture": "legacy",
        }
    return NetworkConfig.from_dict(architecture)


def _validate_finite_weights(
    module: torch.nn.Module, label: str, checkpoint_path: Path
) -> None:
    for name, tensor in module.state_dict().items():
        if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
            raise CheckpointError(
                f"checkpoint {checkpoint_path} contains non-finite {label} "
                f"weights in {name!r}; the checkpoint is corrupt or was saved "
                "from a diverged training run, so retrain or restore a valid "
                "checkpoint"
            )


def load_checkpoint(
    path: Path | str,
    *,
    device: str | torch.device = "cpu",
    expected_preset: str | None = None,
    expected_config: Config | Mapping[str, Any] | None = None,
    expected_legal_move_masking: bool | None = None,
) -> LearnedPolicy:
    """Load a checkpoint onto ``device`` after validating compatibility.

    Raises :class:`CheckpointError` for corrupt/incompatible payloads,
    architectures, weight shapes, or mismatched ``expected_preset`` /
    ``expected_config`` / ``expected_legal_move_masking`` values. Raises
    ``ValueError`` when the requested device is unsupported or unavailable.
    The loaded policy's masking variant follows the checkpoint metadata
    (pre-existing checkpoints without the key load as unmasked).
    """

    resolved_device = resolve_device(device)
    checkpoint_path = Path(path)
    payload = _load_payload(checkpoint_path)

    try:
        network_config = _network_config_from_payload(payload)
    except (TypeError, ValueError) as error:
        raise CheckpointError(
            f"incompatible checkpoint architecture: {error}"
        ) from error

    raw_env_config = payload["env_config"]
    if not isinstance(raw_env_config, Mapping):
        raise CheckpointError("checkpoint env_config must be a mapping")
    required_config = set(config_to_dict(Config()))
    missing_config = required_config - set(raw_env_config)
    if missing_config:
        raise CheckpointError(
            "checkpoint env_config is missing key(s): "
            + ", ".join(sorted(missing_config))
        )
    try:
        env_config = config_from_dict(raw_env_config)
    except (TypeError, ValueError) as error:
        raise CheckpointError(
            f"invalid checkpoint environment config: {error}"
        ) from error
    if env_config.size > MAX_MAP_SIZE:
        raise CheckpointError(
            f"incompatible checkpoint environment size {env_config.size}; "
            f"maximum supported map size is {MAX_MAP_SIZE}"
        )
    if env_config.sensor_radius > MAX_SENSOR_RADIUS:
        raise CheckpointError(
            "incompatible checkpoint sensor_radius "
            f"{env_config.sensor_radius}; maximum supported radius is "
            f"{MAX_SENSOR_RADIUS}"
        )

    try:
        metadata = CheckpointMetadata.from_dict(payload["metadata"])
    except (TypeError, ValueError) as error:
        raise CheckpointError(
            f"invalid checkpoint metadata: {error}"
        ) from error
    _validate_training_config_legal_move_masking_agreement(
        metadata, payload["metadata"]
    )

    if expected_preset is not None:
        if not isinstance(expected_preset, str):
            raise TypeError("expected_preset must be a string")
        if metadata.preset != expected_preset:
            raise CheckpointError(
                f"checkpoint preset {metadata.preset!r} does not match "
                f"expected preset {expected_preset!r}"
            )
    if expected_config is not None:
        _validate_expected_config(env_config, expected_config)
    _validate_expected_legal_move_masking(
        metadata.legal_move_masking, expected_legal_move_masking
    )

    actor = ActorNetwork(network_config)
    critic = CriticNetwork(network_config)
    actor_state = payload["actor_state_dict"]
    critic_state = payload["critic_state_dict"]
    if not isinstance(actor_state, Mapping) or not isinstance(
        critic_state, Mapping
    ):
        raise CheckpointError("checkpoint model weights must be mappings")
    try:
        actor.load_state_dict(actor_state, strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise CheckpointError(
            f"incompatible actor weights for checkpoint architecture: {error}"
        ) from error
    try:
        critic.load_state_dict(critic_state, strict=True)
    except (RuntimeError, TypeError, ValueError) as error:
        raise CheckpointError(
            f"incompatible critic weights for checkpoint architecture: {error}"
        ) from error
    _validate_finite_weights(actor, "actor", checkpoint_path)
    _validate_finite_weights(critic, "critic", checkpoint_path)

    return LearnedPolicy(
        actor=actor,
        critic=critic,
        env_config=env_config,
        network_config=network_config,
        metadata=metadata,
        device=resolved_device,
        legal_move_masking=metadata.legal_move_masking,
    )
