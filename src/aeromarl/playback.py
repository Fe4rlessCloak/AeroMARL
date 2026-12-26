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
from typing import Any

from aeromarl.checkpoint import (
    CheckpointInput,
    resolve_checkpoint,
)
from aeromarl.config import Config, config_to_dict
from aeromarl.env import AeroMARLEnv
from aeromarl.metrics import (
    METRIC_NAMES,
    EpisodeMetrics,
    compute_episode_metrics,
)
from aeromarl.presets import preset_config
from aeromarl.render import DEFAULT_FPS, DEFAULT_RESULTS_DIR, render_gif
from aeromarl.runner import EpisodeResult, run_episode
from aeromarl.serialization import metadata_payload
from aeromarl.validation import validate_non_negative_int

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
    return validate_non_negative_int(seed, "scenario seed")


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


def _metrics_payload(
    result: LearnedPlaybackResult,
) -> dict[str, Any]:
    settings = config_to_dict(result.config)
    # The scenario seed is reported separately at the top level.
    settings.pop("seed", None)
    return {
        "format": LEARNED_PLAYBACK_FORMAT,
        "format_version": LEARNED_PLAYBACK_FORMAT_VERSION,
        "preset": result.preset,
        "seed": result.seed,
        "device": result.device,
        "checkpoint_metadata": metadata_payload(result.checkpoint_metadata),
        "settings": settings,
        "outcome": {
            "steps": result.episode.steps,
            "done": result.episode.done,
            "found_count": result.episode.summary["found_count"],
            "total_survivors": result.episode.summary["total_survivors"],
            "collisions": result.episode.summary["collisions"],
            "total_rewards": list(result.episode.total_rewards),
        },
        "metrics": {
            name: getattr(result.metrics, name) for name in METRIC_NAMES
        },
        "playback": {
            "frontier_paths": False,
        },
    }


def run_learned_playback(
    checkpoint: CheckpointInput,
    *,
    preset: str,
    seed: int,
    device: str = "cpu",
    output_path: Path | str | None = None,
    results_dir: Path | str = DEFAULT_PLAYBACK_RESULTS_DIR,
    fps: float = DEFAULT_FPS,
    expected_legal_move_masking: bool | None = None,
) -> LearnedPlaybackResult:
    """Run greedy learned-policy playback and write GIF plus metrics JSON.

    ``expected_legal_move_masking``, when given, is forwarded to checkpoint
    resolution so a mismatched-variant checkpoint fails before any playback.
    """

    config = preset_config(preset)
    resolved_seed = _validate_seed(seed)
    policy = resolve_checkpoint(
        checkpoint,
        preset=preset,
        config=config,
        device=device,
        expected_legal_move_masking=expected_legal_move_masking,
    )
    metadata = policy.metadata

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
