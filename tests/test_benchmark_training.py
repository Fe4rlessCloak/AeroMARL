"""Tests for scripts/benchmark_training.py checkpoint loading."""

import runpy
from pathlib import Path

import pytest

from aeromarl import CheckpointError, TrainingConfig
from support import make_test_checkpoint

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "benchmark_training.py"


@pytest.fixture(scope="module")
def benchmark():
    return runpy.run_path(str(SCRIPT), run_name="benchmark_training_test")


def test_benchmark_checkpoint_load_rejects_mismatched_masking_variant(
    benchmark, tmp_path
):
    checkpoint, _, _ = make_test_checkpoint(
        tmp_path, preset="default", legal_move_masking=True
    )
    config = TrainingConfig(preset="default", legal_move_masking=False)

    with pytest.raises(CheckpointError, match="legal_move_masking"):
        benchmark["_load_benchmark_checkpoint"](
            checkpoint,
            preset="default",
            training_config=config,
            device="cpu",
        )

    loaded = benchmark["_load_benchmark_checkpoint"](
        checkpoint,
        preset="default",
        training_config=TrainingConfig(
            preset="default", legal_move_masking=True
        ),
        device="cpu",
    )
    assert loaded.legal_move_masking is True
