"""Learned-policy playback built on the Part 1 runner, metrics, and renderer.

Learned playback loads a validated checkpoint, uses the shared evaluation
preset configuration and scenario seed, runs the checkpoint's greedy
deterministic policy through the existing episode runner, renders an animated
GIF without the baseline-only frontier-path overlay, and writes a matching
metrics JSON file under the git-ignored results area.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from aeromarl.checkpoint import CheckpointMetadata, load_checkpoint
from aeromarl.config import Config
from aeromarl.env import AeroMARLEnv
from aeromarl.metrics import EpisodeMetrics, compute_episode_metrics
from aeromarl.policy import LearnedPolicy
from aeromarl.presets import preset_config
from aeromarl.render import DEFAULT_FPS, DEFAULT_RESULTS_DIR, render_gif
from aeromarl.runner import EpisodeResult, run_episode

LEARNED_PLAYBACK_FORMAT = "aeromarl-learned-playback"
LEARNED_PLAYBACK_FORMAT_VERSION = 1
DEFAULT_PLAYBACK_RESULTS_DIR = DEFAULT_RESULTS_DIR


@dataclass(frozen=True)
class LearnedPlaybackResult:
    """Recorded learned-policy playback episode and written artifact paths."""

    preset: str
    seed: int
    config: Config
    device: str
    episode: EpisodeResult
    metrics: EpisodeMetrics
    gif_path: Path
    metrics_path: Path
    checkpoint_metadata: Any = None


def _validate_seed(seed: Any) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("scenario seed must be a non-negative integer")
    return int(seed)


def learned_playback_output_path(
    preset: str,
    seed: int,
    *,
    results_dir: Path | str = DEFAULT_PLAYBACK_RESULTS_DIR,
) -> Path:
    """Default GIF path for a preset/seed under the results area."""

    preset_config(preset)
    resolved_seed = _validate_seed(seed)
    return (
        Path(results_dir)
        / f"learned_playback_{preset}_seed_{resolved_seed}.gif"
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _metadata_payload(
    metadata: CheckpointMetadata | Mapping[str, Any] | None,
) -> Any:
    if metadata is None:
        return None
    if isinstance(metadata, CheckpointMetadata):
        return metadata.to_dict()
    if isinstance(metadata, Mapping):
        return _jsonable(metadata)
    return None


def _metrics_payload(
    result: LearnedPlaybackResult,
) -> dict[str, Any]:
    config = result.config
    return {
        "format": LEARNED_PLAYBACK_FORMAT,
        "format_version": LEARNED_PLAYBACK_FORMAT_VERSION,
        "preset": result.preset,
        "seed": result.seed,
        "device": result.device,
        "checkpoint_metadata": _metadata_payload(result.checkpoint_metadata),
        "settings": {
            "size": config.size,
            "wall_density": config.wall_density,
            "drones": config.drones,
            "survivors": config.survivors,
            "sensor_radius": config.sensor_radius,
            "step_limit": config.step_limit,
            "rewards": {
                "survivor": config.rewards.survivor,
                "new_coverage": config.rewards.new_coverage,
                "step": config.rewards.step,
                "collision": config.rewards.collision,
            },
        },
        "outcome": {
            "steps": result.episode.steps,
            "done": result.episode.done,
            "found_count": result.episode.summary["found_count"],
            "total_survivors": result.episode.summary["total_survivors"],
            "collisions": result.episode.summary["collisions"],
            "total_rewards": list(result.episode.total_rewards),
        },
        "metrics": {
            "survivor_detection_rate": result.metrics.survivor_detection_rate,
            "exploration_coverage": result.metrics.exploration_coverage,
            "mission_efficiency": result.metrics.mission_efficiency,
            "redundant_exploration": result.metrics.redundant_exploration,
            "collision_frequency": result.metrics.collision_frequency,
        },
        "playback": {
            "frontier_paths": False,
        },
    }


def run_learned_playback(
    checkpoint: Path | str | LearnedPolicy,
    *,
    preset: str,
    seed: int,
    device: str = "cpu",
    output_path: Path | str | None = None,
    results_dir: Path | str = DEFAULT_PLAYBACK_RESULTS_DIR,
    fps: float = DEFAULT_FPS,
) -> LearnedPlaybackResult:
    """Run greedy learned-policy playback and write GIF plus metrics JSON."""

    config = preset_config(preset)
    resolved_seed = _validate_seed(seed)
    if isinstance(checkpoint, LearnedPolicy):
        if checkpoint.env_config != config:
            raise ValueError(
                f"learned policy environment config does not match preset "
                f"{preset!r}"
            )
        policy = checkpoint
        metadata = policy.metadata
    elif isinstance(checkpoint, (str, Path)):
        policy = load_checkpoint(
            checkpoint,
            device=device,
            expected_preset=preset,
            expected_config=config,
        )
        metadata = policy.metadata
    else:
        raise TypeError("checkpoint must be a path or LearnedPolicy")

    if output_path is None:
        path = learned_playback_output_path(
            preset, resolved_seed, results_dir=results_dir
        )
    else:
        path = Path(output_path)

    episode = run_episode(
        AeroMARLEnv(config),
        policy,
        seed=resolved_seed,
    )
    metrics = compute_episode_metrics(episode)
    # Learned playback never overlays the baseline-only frontier paths.
    render_gif(
        episode,
        path,
        fps=fps,
        show_frontier_paths=False,
    )
    result = LearnedPlaybackResult(
        preset=preset,
        seed=resolved_seed,
        config=config,
        device=str(policy.device),
        episode=episode,
        metrics=metrics,
        gif_path=path,
        metrics_path=path.with_suffix(".json"),
        checkpoint_metadata=metadata,
    )
    result.metrics_path.parent.mkdir(parents=True, exist_ok=True)
    result.metrics_path.write_text(
        json.dumps(
            _metrics_payload(result),
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return result
