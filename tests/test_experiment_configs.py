"""Issue #22 Part E experiment configs (P0 control + single-change variants).

Each file under ``configs/experiments/`` must load through the same loader
``scripts/train.py`` uses (``load_training_config``) and resolve to the P0
control except for its declared variable(s). The committed defaults in
``configs/training_default.yaml`` must stay untouched.
"""

from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from aeromarl.training_config import TrainingConfig, load_training_config

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = REPO_ROOT / "configs" / "experiments"
P0_PATH = EXPERIMENTS_DIR / "p0_control.yaml"

# filename -> exact fields that differ from the resolved P0 control.
EXPECTED_DIFFS = {
    "p0_control.yaml": {},
    "p1_ego.yaml": {"actor_architecture": "ego"},
    "p2_ego_directional.yaml": {"actor_architecture": "ego_directional"},
    "p3_advnorm.yaml": {
        "normalize_advantages": True,
        "separate_grad_clipping": True,
    },
    "p4_gae.yaml": {"discount": 0.995, "gae_lambda": 0.975},
    "p5_rollout.yaml": {"num_envs": 4, "rollout_steps": 128},
    "p6_critic_summary.yaml": {"critic_architecture": "summary"},
    # Round-2 stack of the two changes accepted vs P0 (ego + adv-norm/clipping).
    "p13_ego_advnorm.yaml": {
        "actor_architecture": "ego",
        "normalize_advantages": True,
        "separate_grad_clipping": True,
    },
    # Originally outside the contract (#25); now opt-in under ADR-0003, default off.
    "p1_masked.yaml": {
        "actor_architecture": "ego",
        "legal_move_masking": True,
    },
}


def load_experiment(filename: str) -> TrainingConfig:
    return load_training_config(EXPERIMENTS_DIR / filename)


def test_experiment_file_set_is_exactly_p0_to_p6_plus_round2_stack():
    on_disk = {path.name for path in EXPERIMENTS_DIR.glob("*.yaml")}
    assert on_disk == set(EXPECTED_DIFFS)


def test_every_experiment_uses_full_flat_key_set():
    expected_keys = {field.name for field in fields(TrainingConfig)}
    for filename in EXPECTED_DIFFS:
        raw = yaml.safe_load((EXPERIMENTS_DIR / filename).read_text())
        assert set(raw) == expected_keys, filename


@pytest.mark.parametrize("filename", sorted(EXPECTED_DIFFS))
def test_experiment_loads_and_differs_from_p0_only_by_declared_variables(filename):
    p0 = load_training_config(P0_PATH).to_dict()
    resolved = load_experiment(filename).to_dict()
    expected = {**p0, **EXPECTED_DIFFS[filename]}
    assert resolved == expected


@pytest.mark.parametrize("filename", sorted(EXPECTED_DIFFS))
def test_every_experiment_keeps_matched_300k_budget(filename):
    assert load_experiment(filename).total_environment_steps == 300_000


def test_p0_control_resolved_values():
    p0 = load_training_config(P0_PATH)

    assert p0.total_environment_steps == 300_000
    assert p0.learning_rate == pytest.approx(0.0006)
    assert p0.actor_architecture == "legacy"
    assert p0.critic_architecture == "legacy"
    assert p0.normalize_advantages is False
    assert p0.separate_grad_clipping is False
    assert p0.legal_move_masking is False
    # Everything else mirrors configs/training_default.yaml.
    assert p0.preset == "default"
    assert p0.seed == 0
    assert p0.num_envs == 8
    assert p0.rollout_steps == 64
    assert p0.discount == pytest.approx(0.99)
    assert p0.gae_lambda == pytest.approx(0.95)
    assert p0.clip_range == pytest.approx(0.2)
    assert p0.epochs == 4
    assert p0.minibatches == 4
    assert p0.entropy_coef == pytest.approx(0.01)
    assert p0.value_coef == pytest.approx(0.5)
    assert p0.max_grad_norm == pytest.approx(0.5)
    assert p0.validation_interval_steps == 20_000
    assert p0.validation_scenario_count == 30
    assert p0.validate_at_start is True


def test_p1_masked_is_p1_ego_plus_masking_only():
    p1 = load_experiment("p1_ego.yaml").to_dict()
    masked = load_experiment("p1_masked.yaml").to_dict()

    assert p1["legal_move_masking"] is False
    assert {**p1, "legal_move_masking": True} == masked


def test_p3_keeps_legacy_actor():
    p3 = load_experiment("p3_advnorm.yaml")
    assert p3.actor_architecture == "legacy"
    assert p3.critic_architecture == "legacy"


def test_p5_preserves_512_transition_batch():
    p0 = load_training_config(P0_PATH)
    p5 = load_experiment("p5_rollout.yaml")

    assert p5.num_envs * p5.rollout_steps == 512
    assert p0.num_envs * p0.rollout_steps == 512
    assert p5.num_envs * p5.rollout_steps == p0.num_envs * p0.rollout_steps
    assert p5.epochs == p0.epochs == 4
    assert p5.minibatches == p0.minibatches == 4


def test_committed_defaults_unchanged():
    defaults = load_training_config()

    assert defaults.total_environment_steps == 300_000
    assert defaults.learning_rate == pytest.approx(0.0003)
    assert defaults.actor_architecture == "legacy"
    assert defaults.critic_architecture == "legacy"
    assert defaults.normalize_advantages is False
    assert defaults.separate_grad_clipping is False
    assert defaults.legal_move_masking is False


def test_loader_still_rejects_unknown_yaml_keys(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text((P0_PATH).read_text() + "not_a_setting: 1\n")
    with pytest.raises(ValueError, match="unknown"):
        load_training_config(bad)
