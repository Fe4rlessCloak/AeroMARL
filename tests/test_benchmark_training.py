"""Tests for scripts/benchmark_training.py checkpoint loading."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import aeromarl
from aeromarl import CheckpointError
from support import make_test_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "benchmark_training.py"


@pytest.mark.parametrize("masked", [False, True])
def test_benchmark_rejects_checkpoint_from_opposite_variant(
    monkeypatch, tmp_path, masked
):
    checkpoint, _, _ = make_test_checkpoint(tmp_path, legal_move_masking=not masked)
    config = "p1_masked.yaml" if masked else "p1_ego.yaml"
    config_path = REPO_ROOT / "configs" / "experiments" / config
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda device: SimpleNamespace(total_memory=16 * 1024**3),
    )

    def train(config, **kwargs):
        return SimpleNamespace(
            updates=[SimpleNamespace(wall_clock_seconds=1.0)],
            environment_steps=config.total_environment_steps,
            checkpoint_path=checkpoint,
        )

    monkeypatch.setattr(aeromarl, "run_training", train)
    benchmark = runpy.run_path(str(SCRIPT), run_name="benchmark_training_test")
    with pytest.raises(CheckpointError, match="legal_move_masking"):
        benchmark["main"]([
            "--device", "cuda:0", "--config", str(config_path),
            "--results-dir", str(tmp_path),
        ])
