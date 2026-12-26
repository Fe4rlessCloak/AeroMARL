import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

from aeromarl import (
    AeroMARLEnv,
    CheckpointMetadata,
    LearnedPolicy,
    config_to_dict,
    compute_episode_metrics,
    load_checkpoint,
    preset_config,
    run_episode,
    run_learned_playback,
    save_checkpoint,
)
from aeromarl.metrics import METRIC_NAMES
from support import make_test_checkpoint


def make_checkpoint(tmp_path, preset="default", seed=0, name="policy.pt"):
    return make_test_checkpoint(
        tmp_path, preset=preset, seed=seed, name=name
    )


def reject_json_constant(token):
    raise AssertionError(f"non-standard JSON constant {token}")


def test_learned_playback_writes_gif_and_metrics_json_with_greedy_deterministic_actions(
    tmp_path: Path,
):
    checkpoint, config, metadata = make_checkpoint(tmp_path)
    output_path = tmp_path / "results" / "learned.gif"
    seed = 10000

    playback = run_learned_playback(
        checkpoint,
        preset="default",
        seed=seed,
        device="cpu",
        output_path=output_path,
    )

    assert playback.preset == "default"
    assert playback.seed == seed
    assert playback.config == config
    assert playback.gif_path == output_path
    assert playback.metrics_path == output_path.with_suffix(".json")

    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert output_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    with Image.open(output_path) as gif:
        assert gif.n_frames == len(playback.episode.transitions) + 1

    metrics_path = output_path.with_suffix(".json")
    assert metrics_path.is_file()
    raw = metrics_path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert "Infinity" not in raw
    data = json.loads(raw, parse_constant=reject_json_constant)
    assert data["format"] == "aeromarl-learned-playback"
    assert data["format_version"] == 1
    assert data["preset"] == "default"
    assert data["seed"] == seed
    assert data["device"] == "cpu"
    assert data["checkpoint_metadata"] == metadata.to_dict()
    assert "seed" not in data["settings"]
    assert data["settings"] == {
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
    }
    assert data["outcome"]["steps"] == playback.episode.steps
    assert data["outcome"]["done"] is playback.episode.done
    assert data["outcome"]["found_count"] == playback.episode.summary["found_count"]
    assert (
        data["outcome"]["total_survivors"]
        == playback.episode.summary["total_survivors"]
    )
    assert data["outcome"]["collisions"] == playback.episode.summary["collisions"]
    assert data["outcome"]["total_rewards"] == playback.episode.total_rewards
    expected_metrics = compute_episode_metrics(playback.episode)
    assert playback.metrics == expected_metrics
    assert set(data["metrics"]) == set(METRIC_NAMES)
    for name in METRIC_NAMES:
        assert data["metrics"][name] == getattr(expected_metrics, name)

    # Recorded actions reproduce an independent greedy run of the loaded
    # checkpoint on the same preset/seed and are the argmax of each frame's
    # actor logits.
    loaded = load_checkpoint(
        checkpoint,
        device="cpu",
        expected_preset="default",
        expected_config=config,
    )
    expected_episode = run_episode(AeroMARLEnv(config), loaded, seed=seed)
    assert playback.episode == expected_episode

    greedy_policy = load_checkpoint(
        checkpoint,
        device="cpu",
        expected_preset="default",
        expected_config=config,
    )
    for step_index, transition in enumerate(playback.episode.transitions):
        assert transition.actions == greedy_policy.deterministic_actions_for_observations(
            transition.observations, step=step_index
        )

    repeated = run_learned_playback(
        checkpoint,
        preset="default",
        seed=seed,
        device="cpu",
        output_path=tmp_path / "results" / "learned_repeated.gif",
    )
    assert repeated.episode == playback.episode


def test_learned_playback_disables_baseline_frontier_path_overlay(
    tmp_path: Path, monkeypatch
):
    import aeromarl.playback as playback_module
    import aeromarl.render as render_module

    checkpoint, _, _ = make_checkpoint(tmp_path)
    real_render_gif = playback_module.render_gif
    recorded_kwargs = {}

    def spy_render_gif(result, path, **kwargs):
        recorded_kwargs.update(kwargs)
        return real_render_gif(result, path, **kwargs)

    def fail_if_frontier_path_called(observation):
        raise AssertionError(
            "learned playback must not draw baseline frontier paths"
        )

    monkeypatch.setattr(playback_module, "render_gif", spy_render_gif)
    monkeypatch.setattr(
        render_module, "planned_frontier_path", fail_if_frontier_path_called
    )

    playback = run_learned_playback(
        checkpoint,
        preset="default",
        seed=10001,
        device="cpu",
        output_path=tmp_path / "no_frontier.gif",
    )

    assert recorded_kwargs["show_frontier_paths"] is False
    assert playback.gif_path.is_file() and playback.gif_path.stat().st_size > 0
    data = json.loads(playback.metrics_path.read_text(encoding="utf-8"))
    assert data["playback"]["frontier_paths"] is False


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_learned_playback.py"


def run_playback_cli(*args):
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_learned_playback_format_metrics_is_the_shared_formatter():
    from aeromarl.metrics import format_metrics

    module = runpy.run_path(str(SCRIPT), run_name="run_learned_playback_test")
    assert module["format_metrics"] is format_metrics


def test_learned_playback_default_output_path_is_under_results_area(tmp_path, monkeypatch):
    from aeromarl import learned_playback_output_path

    monkeypatch.chdir(tmp_path)

    path = learned_playback_output_path(
        "hard_medium", 123, results_dir="results"
    )

    assert path == Path("results") / "learned_playback_hard_medium_seed_123.gif"
    assert learned_playback_output_path("default", 7) == (
        Path("results") / "learned_playback_default_seed_7.gif"
    )


def test_learned_playback_rejects_invalid_and_incompatible_checkpoints_clearly(
    tmp_path, monkeypatch
):
    from aeromarl import CheckpointError

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_text("not a checkpoint", encoding="utf-8")
    output_path = tmp_path / "should_not_exist.gif"

    with pytest.raises(CheckpointError, match="could not load checkpoint"):
        run_learned_playback(
            tmp_path / "missing.pt",
            preset="default",
            seed=0,
            output_path=output_path,
        )
    with pytest.raises(CheckpointError):
        run_learned_playback(
            corrupt,
            preset="default",
            seed=0,
            output_path=output_path,
        )
    assert not output_path.exists()
    assert not output_path.with_suffix(".json").exists()

    wrong_preset_checkpoint, _, _ = make_checkpoint(
        tmp_path, preset="hard_medium", name="hard_medium.pt"
    )
    with pytest.raises(CheckpointError, match="preset"):
        run_learned_playback(
            wrong_preset_checkpoint,
            preset="default",
            seed=0,
            output_path=output_path,
        )
    with pytest.raises(ValueError, match="unknown evaluation preset"):
        run_learned_playback(
            wrong_preset_checkpoint,
            preset="unknown",
            seed=0,
            output_path=output_path,
        )

    hard_medium = preset_config("hard_medium")
    mismatched_config_policy = LearnedPolicy(env_config=hard_medium)
    metadata = CheckpointMetadata(
        preset="default",
        training_seed=0,
        config=config_to_dict(hard_medium),
        code_commit="test-commit",
        device="cpu",
        environment_steps=0,
        wall_clock_seconds=1.0,
        timestamp="2026-01-01T00:00:00+00:00",
    )
    mismatched_config_path = save_checkpoint(
        tmp_path / "mismatched_config.pt",
        mismatched_config_policy,
        metadata,
    )
    with pytest.raises(CheckpointError, match="does not match"):
        run_learned_playback(
            mismatched_config_path,
            preset="default",
            seed=0,
            output_path=output_path,
        )

    with pytest.raises(ValueError, match="non-negative integer"):
        run_learned_playback(
            wrong_preset_checkpoint,
            preset="hard_medium",
            seed=-1,
            output_path=output_path,
        )
    with pytest.raises(ValueError, match="non-negative integer"):
        run_learned_playback(
            wrong_preset_checkpoint,
            preset="hard_medium",
            seed=True,
            output_path=output_path,
        )
    assert not output_path.exists()
    assert not output_path.with_suffix(".json").exists()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        run_learned_playback(
            wrong_preset_checkpoint,
            preset="hard_medium",
            seed=0,
            device="cuda",
            output_path=output_path,
        )
    assert not output_path.exists()


def test_learned_playback_rejects_mismatched_masking_variant(tmp_path: Path):
    from aeromarl import CheckpointError

    checkpoint, _, _ = make_test_checkpoint(
        tmp_path, preset="default", legal_move_masking=True
    )
    output_path = tmp_path / "should_not_exist.gif"

    with pytest.raises(CheckpointError, match="legal_move_masking"):
        run_learned_playback(
            checkpoint,
            preset="default",
            seed=5000,
            device="cpu",
            output_path=output_path,
            expected_legal_move_masking=False,
        )
    assert not output_path.exists()
    assert not output_path.with_suffix(".json").exists()


def test_learned_playback_cli_writes_gif_metrics_and_reports_run(tmp_path: Path):
    checkpoint, config, metadata = make_checkpoint(
        tmp_path, preset="hard_medium", name="hard_medium.pt"
    )
    output_path = tmp_path / "results" / "learned_cli.gif"

    completed = run_playback_cli(
        "--checkpoint",
        str(checkpoint),
        "--preset",
        "hard_medium",
        "--seed",
        "5000",
        "--device",
        "cpu",
        "--fps",
        "4",
        "--output",
        str(output_path),
    )

    assert completed.returncode == 0, completed.stderr
    assert output_path.is_file()
    assert output_path.stat().st_size > 0
    assert output_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    metrics_path = output_path.with_suffix(".json")
    assert metrics_path.is_file()
    data = json.loads(
        metrics_path.read_text(encoding="utf-8"),
        parse_constant=reject_json_constant,
    )
    assert data["preset"] == "hard_medium"
    assert data["seed"] == 5000
    assert data["checkpoint_metadata"] == metadata.to_dict()
    assert data["settings"]["size"] == config.size
    assert data["settings"]["step_limit"] == config.step_limit
    assert data["playback"]["frontier_paths"] is False
    assert set(data["metrics"]) == set(METRIC_NAMES)

    for label in (
        "Survivor detection rate",
        "Exploration coverage",
        "Mission efficiency",
        "Redundant exploration",
        "Collision frequency",
    ):
        assert label in completed.stdout
    assert "preset hard_medium" in completed.stdout
    assert "seed 5000" in completed.stdout
    assert str(checkpoint) in completed.stdout
    assert str(output_path) in completed.stdout
    assert str(metrics_path) in completed.stdout


def test_learned_playback_cli_fails_clearly_for_invalid_checkpoint(
    tmp_path: Path,
):
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_text("not a checkpoint", encoding="utf-8")
    output_path = tmp_path / "bad.gif"

    completed = run_playback_cli(
        "--checkpoint",
        str(corrupt),
        "--preset",
        "default",
        "--seed",
        "0",
        "--output",
        str(output_path),
    )

    assert completed.returncode != 0
    assert "checkpoint" in completed.stderr.lower()
    assert "Traceback" not in completed.stderr
    assert not output_path.exists()
    assert not output_path.with_suffix(".json").exists()


def test_learned_playback_cli_fails_clearly_for_incompatible_preset(
    tmp_path: Path,
):
    checkpoint, _, _ = make_checkpoint(
        tmp_path, preset="hard_medium", name="hard_medium.pt"
    )
    output_path = tmp_path / "mismatch.gif"

    completed = run_playback_cli(
        "--checkpoint",
        str(checkpoint),
        "--preset",
        "default",
        "--seed",
        "0",
        "--output",
        str(output_path),
    )

    assert completed.returncode != 0
    assert "preset" in completed.stderr.lower()
    assert "Traceback" not in completed.stderr
    assert not output_path.exists()
    assert not output_path.with_suffix(".json").exists()
