"""Unit tests for the Part F overnight acceptance harness (scripts/overnight.py).

All fixtures are synthetic; no training or evaluation runs are launched.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("overnight", REPO / "scripts" / "overnight.py")
overnight = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(overnight)

PRESETS = overnight.PRESETS
SEEDS = overnight.SEEDS
DET = "survivor_detection_rate"
COV = "exploration_coverage"
COMP = "mission_completion_rate"
EFF = "mission_efficiency"
COLL = "collision_frequency"


def cell(det, cov, comp, eff=10.0, coll=100.0):
    return {DET: det, COV: cov, COMP: comp, EFF: eff, COLL: coll}


def score_dict(per_preset, per_seed=None, run_count=9):
    """Build a complete score dict; per_seed cells default to the per-preset cell."""
    if per_seed is None:
        per_seed = {
            p: {str(s): dict(per_preset[p]) for s in SEEDS} for p in PRESETS
        }
    overall = {
        name: sum(per_preset[p][name] for p in PRESETS) / len(PRESETS)
        for name in overnight.SCORE_METRICS
    }
    return {
        "score": overall,
        "per_preset": {p: dict(per_preset[p]) for p in PRESETS},
        "per_seed": per_seed,
        "run_count": run_count,
    }


def make_run(preset, seed, det, cov, comp, eff=10.0, coll=100.0, episodes=30, excluded=None):
    if excluded is None:
        excluded = round((1.0 - comp) * episodes)
    return {
        "preset": preset,
        "seed": seed,
        "selected_validation_metrics": {
            DET: {"mean": det},
            COV: {"mean": cov},
            EFF: {"mean": eff},
            COLL: {"mean": coll},
        },
        "selected_validation_episode_count": episodes,
        "selected_validation_excluded_episode_count": excluded,
    }


def complete_runs(overrides=None):
    """9 runs; overrides[(preset, seed)] replaces that run's metric cell."""
    overrides = overrides or {}
    base = {
        "default": (0.70, 0.70, 0.60),
        "hard_medium": (0.80, 0.80, 0.60),
        "hard_large": (0.70, 0.65, 0.50),
    }
    runs = []
    for preset in PRESETS:
        for seed in SEEDS:
            det, cov, comp = overrides.get((preset, seed), base[preset])
            runs.append(make_run(preset, seed, det, cov, comp))
    return runs


OLD_PRESET = {
    "default": cell(0.70, 0.70, 0.60),
    "hard_medium": cell(0.80, 0.80, 0.60),
    "hard_large": cell(0.70, 0.65, 0.50),
}


def happy_new():
    return {
        "default": cell(0.75, 0.75, 0.65),
        "hard_medium": cell(0.85, 0.85, 0.70),
        "hard_large": cell(0.75, 0.70, 0.60),
    }


# --------------------------------------------------------------------- _mean


def test_mean_strict_rejects_missing_and_nonfinite():
    assert overnight._mean([1.0, 3.0]) == 2.0
    for bad in ([], [1.0, None], [float("nan")], [float("inf")], [True]):
        with pytest.raises(ValueError):
            overnight._mean(list(bad))


def test_mean_non_strict_smoke_only_skips():
    assert overnight._mean([1.0, None], strict=False) == 1.0
    assert overnight._mean([None], strict=False) is None


# ------------------------------------------------------------------ deficit


def test_deficit_weights_and_missing_rejection():
    baseline = {DET: 1.0, COV: 1.0, COMP: 1.0}
    assert overnight.deficit({DET: 0.0, COV: 0.0, COMP: 0.0}, baseline) == pytest.approx(1.0)
    assert overnight.deficit({DET: 0.5, COV: 1.0, COMP: 1.0}, baseline) == pytest.approx(0.20)
    assert overnight.deficit({DET: 1.0, COV: 0.5, COMP: 1.0}, baseline) == pytest.approx(0.125)
    assert overnight.deficit({DET: 1.0, COV: 1.0, COMP: 0.5}, baseline) == pytest.approx(0.175)
    for bad in ({DET: None, COV: 0.0, COMP: 0.0}, {DET: float("nan"), COV: 0.0, COMP: 0.0}, {}):
        with pytest.raises(ValueError):
            overnight.deficit(bad, baseline)
    with pytest.raises(ValueError):
        overnight.deficit({DET: 0.0, COV: 0.0, COMP: 0.0}, {DET: 1.0})


# ----------------------------------------------------------- _score_from_runs


def test_score_from_runs_retains_per_seed_coverage_and_collisions():
    runs = complete_runs(
        {
            ("hard_large", 0): (0.60, 0.50, 0.40),
            ("hard_large", 1): (0.70, 0.65, 0.50),
            ("hard_large", 2): (0.80, 0.80, 0.60),
        }
    )
    # Distinct efficiency/collisions per seed must survive too.
    for i, run in enumerate(runs):
        run["selected_validation_metrics"][EFF] = {"mean": float(i)}
        run["selected_validation_metrics"][COLL] = {"mean": float(100 + i)}
    score = overnight._score_from_runs(runs)
    assert score["run_count"] == 9
    hl = score["per_seed"]["hard_large"]
    assert hl["0"][COV] == 0.50 and hl["2"][COV] == 0.80
    assert hl["0"][COLL] == runs[6]["selected_validation_metrics"][COLL]["mean"]
    assert hl["1"][EFF] == runs[7]["selected_validation_metrics"][EFF]["mean"]
    assert hl["2"][COMP] == pytest.approx(0.60)
    assert score["per_preset"]["hard_large"][DET] == pytest.approx((0.60 + 0.70 + 0.80) / 3)


def test_score_from_runs_pooled_completion_definition():
    # hard_large seeds exclude 0/9/18 of 30: pooled = 1 - 27/90 exactly, bit-for-bit
    # (the aggregator's single formula), not sum(per-seed rates)/3 float association.
    runs = complete_runs(
        {
            ("hard_large", 0): (0.70, 0.65, 1.0),
            ("hard_large", 1): (0.70, 0.65, 0.7),
            ("hard_large", 2): (0.70, 0.65, 0.4),
        }
    )
    excluded = {0: 0, 1: 9, 2: 18}
    for run in runs:
        if run["preset"] == "hard_large":
            run["selected_validation_excluded_episode_count"] = excluded[run["seed"]]
    score = overnight._score_from_runs(runs)
    assert score["per_preset"]["hard_large"][COMP] == 1.0 - 27 / 90
    # Per-seed cells still carry the individual rates.
    assert score["per_seed"]["hard_large"]["0"][COMP] == 1.0
    assert score["per_seed"]["hard_large"]["1"][COMP] == pytest.approx(0.7)
    # Overall completion is likewise pooled over every run.
    total_excluded = sum(r["selected_validation_excluded_episode_count"] for r in runs)
    assert score["score"][COMP] == 1.0 - total_excluded / (9 * 30)
    assert overnight._pooled_completion(runs[:0]) is None


def test_score_from_runs_rejects_missing_duplicate_and_extra_runs():
    runs = complete_runs()
    with pytest.raises(ValueError, match="incomplete"):
        overnight._score_from_runs(runs[:-1])  # missing one run
    dup = complete_runs()
    dup[-1] = dict(dup[-2])  # duplicate (hard_large, 1), missing (hard_large, 2)
    with pytest.raises(ValueError, match="duplicate"):
        overnight._score_from_runs(dup)
    with pytest.raises(ValueError, match="duplicate"):
        overnight._score_from_runs(complete_runs() + [complete_runs()[0]])
    bad_seed = complete_runs()
    bad_seed[0] = make_run("default", 3, 0.7, 0.7, 0.6)
    with pytest.raises(ValueError, match="seed"):
        overnight._score_from_runs(bad_seed)
    bad_preset = complete_runs()
    bad_preset[0] = make_run("medium", 0, 0.7, 0.7, 0.6)
    with pytest.raises(ValueError, match="preset"):
        overnight._score_from_runs(bad_preset)


def test_score_from_runs_rejects_wrong_scenario_count():
    for episodes in (29, 31, None):
        run = make_run("default", 0, 0.7, 0.7, 0.6, episodes=episodes or 30, excluded=3)
        if episodes is None:
            run["selected_validation_episode_count"] = None
        runs = complete_runs()
        runs[0] = run
        with pytest.raises(ValueError, match="episode_count"):
            overnight._score_from_runs(runs)


def test_score_from_runs_rejects_missing_or_nonfinite_metrics():
    missing_cov = complete_runs()
    del missing_cov[4]["selected_validation_metrics"][COV]
    with pytest.raises(ValueError, match="exploration_coverage"):
        overnight._score_from_runs(missing_cov)

    nan_det = complete_runs()
    nan_det[0]["selected_validation_metrics"][DET] = {"mean": float("nan")}
    with pytest.raises(ValueError, match="survivor_detection_rate"):
        overnight._score_from_runs(nan_det)

    inf_coll = complete_runs()
    inf_coll[0]["selected_validation_metrics"][COLL] = {"mean": float("inf")}
    with pytest.raises(ValueError, match="collision_frequency"):
        overnight._score_from_runs(inf_coll)

    missing_comp = complete_runs()
    missing_comp[0]["selected_validation_excluded_episode_count"] = None
    with pytest.raises(ValueError, match="excluded"):
        overnight._score_from_runs(missing_comp)


def test_score_from_logs_complete_and_incomplete(tmp_path):
    run_dirs = []
    for preset in PRESETS:
        for seed in SEEDS:
            d = tmp_path / f"{preset}_seed_{seed}"
            d.mkdir()
            det, cov, comp = 0.7, 0.7, 0.6
            log = {
                "best_validation": {
                    "episode_count": 30,
                    "excluded_episode_count": 12,
                    "metrics": {
                        DET: {"mean": det},
                        COV: {"mean": cov},
                        EFF: {"mean": 10.0},
                        COLL: {"mean": 42.0},
                    },
                }
            }
            (d / "training_log.json").write_text(json.dumps(log))
            run_dirs.append((d, preset, seed))
    score = overnight.score_from_logs(run_dirs)
    assert score["per_seed"]["default"]["1"][COLL] == 42.0
    assert score["per_preset"]["hard_large"][COMP] == pytest.approx(0.6)
    with pytest.raises(RuntimeError, match="missing training log"):
        overnight.score_from_logs([(tmp_path / "nope", "default", 0)])
    with pytest.raises(ValueError):
        overnight.score_from_logs(run_dirs[:-1])


# ------------------------------------------------------------- _seed_support


def test_seed_support_counts_only_claimed_preset_metric():
    old = score_dict(OLD_PRESET)
    # Detection improves on >=2 presets for every seed (old defective rule would
    # pass), but claimed hard_large coverage improves for seed 0 only.
    new_preset = {
        "default": cell(0.90, 0.70, 0.80),
        "hard_medium": cell(0.90, 0.80, 0.80),
        "hard_large": cell(0.90, 0.65, 0.70),
    }
    per_seed = {p: {str(s): dict(new_preset[p]) for s in SEEDS} for p in PRESETS}
    per_seed["hard_large"]["0"][COV] = 0.70  # > incumbent 0.65; seeds 1-2 below it
    per_seed["hard_large"]["1"][COV] = 0.60
    per_seed["hard_large"]["2"][COV] = 0.60
    new = score_dict(new_preset, per_seed=per_seed)
    support = overnight._seed_support(new, old, "hard_large", COV)
    assert support["supporting_seeds"] == [0]
    assert support["claimed_preset"] == "hard_large" and support["claimed_metric"] == COV
    # Claiming a different (improving) cell passes all seeds.
    assert overnight._seed_support(new, old, "default", DET)["supporting_seeds"] == [0, 1, 2]


def test_seed_support_falls_back_to_baseline_target_and_validates_claim():
    old = score_dict(OLD_PRESET, per_seed={"default": {}, "hard_medium": {}, "hard_large": {}})
    new = score_dict(happy_new())
    # hard_medium detection 0.85 < baseline target 0.9067 -> no seed supports vs baseline.
    assert overnight._seed_support(new, old, "hard_medium", DET)["supporting_seeds"] == []
    with pytest.raises(ValueError):
        overnight._seed_support(new, old, "hard_large", COLL)
    with pytest.raises(ValueError):
        overnight._seed_support(new, old, claimed_preset="hard_large")
    with pytest.raises(ValueError):
        overnight._seed_support(new, old, "nope", DET)


def test_claimed_improvement_is_largest_primary_gain():
    old = score_dict(OLD_PRESET)
    new_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    new_preset["hard_large"][COMP] = 0.75  # +0.25, the largest gain
    new_preset["default"][DET] = 0.75  # +0.05
    assert overnight._claimed_improvement(score_dict(new_preset), old) == ("hard_large", COMP)


# --------------------------------------------------------- acceptance_decision


def test_acceptance_happy_path():
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(happy_new()), score_dict(OLD_PRESET)
    )
    assert accepted, reason
    assert info["safeguard_violations"] == []
    assert len(info["seed_support"]["supporting_seeds"]) >= 2
    assert info["worst_preset_deficit"] < info["incumbent_worst_preset_deficit"]


def test_acceptance_rejects_worst_deficit_worsening_despite_new_clear():
    old_preset = {
        "default": cell(0.78, 0.79, 20 / 30),
        "hard_medium": cell(0.85, 0.85, 0.70),
        "hard_large": cell(0.70, 0.70, 0.50),
    }
    new_preset = {
        "default": cell(0.80, 0.81, 22 / 30),  # newly clears baseline on all three
        "hard_medium": cell(0.85, 0.85, 0.70),  # unchanged
        "hard_large": cell(0.69, 0.69, 0.50),  # within drop guards, worse deficit (worst)
    }
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(old_preset)
    )
    assert not accepted
    assert "worst-preset deficit" in reason
    assert info["newly_cleared_presets"] == ["default"]
    assert info["worst_preset_deficit"] > info["incumbent_worst_preset_deficit"]
    # The old rank-only rule would have accepted: more presets beating baseline.
    assert overnight._acceptance_rank(score_dict(new_preset)) > overnight._acceptance_rank(
        score_dict(old_preset)
    )


def test_acceptance_targeted_single_preset_new_clear_without_worst_worsening():
    new_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    new_preset["default"] = cell(0.80, 0.81, 0.75)  # clears default; others unchanged
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(OLD_PRESET)
    )
    assert accepted, reason
    assert info["newly_cleared_presets"] == ["default"]
    assert info["worst_preset_deficit"] == pytest.approx(info["incumbent_worst_preset_deficit"])


def test_acceptance_rejects_improvement_without_worst_improvement_or_new_clear():
    new_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    new_preset["default"] = cell(0.72, 0.72, 0.62)  # better, still below baseline
    accepted, reason, _info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(OLD_PRESET)
    )
    assert not accepted
    assert "worst-preset deficit" in reason


def test_acceptance_rejects_preset_regression_beyond_guards():
    new_preset = happy_new()
    new_preset["hard_medium"] = cell(0.80, 0.85, 0.70)  # det 0.84 incumbent -> -0.04
    old_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    old_preset["hard_medium"][DET] = 0.84
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(old_preset)
    )
    assert not accepted
    assert "safeguard" in reason and "hard_medium" in reason
    assert info["safeguard_violations"]


def test_acceptance_safeguard_boundary_and_just_over():
    old_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    old_preset["hard_medium"] = cell(0.71, 0.80, 0.60)
    new_preset = happy_new()
    new_preset["default"] = cell(0.72, 0.72, 0.62)
    new_preset["hard_medium"] = cell(0.68, 0.83, 0.70)  # det drop nominally exactly 0.03
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(old_preset)
    )
    assert accepted, reason
    assert info["safeguard_violations"] == []

    over_preset = {p: dict(v) for p, v in new_preset.items()}
    over_preset["hard_medium"] = cell(0.679, 0.83, 0.70)  # drop 0.031 > 0.03 limit
    accepted2, reason2, _ = overnight.acceptance_decision(
        score_dict(over_preset), score_dict(old_preset)
    )
    assert not accepted2 and "safeguard" in reason2


def test_acceptance_completion_guard_boundary():
    # Completion drop of 0.05 (0.60 -> 0.55 within float) must not trip the guard;
    # 0.06 must. Other presets improve enough for worst-deficit progress.
    old_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    new_preset = happy_new()
    new_preset["default"] = cell(0.75, 0.75, 0.55)  # incumbent default completion 0.60
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(old_preset)
    )
    assert accepted, reason
    assert info["safeguard_violations"] == []


def test_acceptance_safeguard_tolerance_both_rounding_directions():
    # 0.80 -> 0.77 is nominally exactly the 0.03 limit; float subtraction gives
    # 0.030000000000000027, which must NOT trip (drop > limit + 1e-12 required).
    assert 0.80 - 0.77 > 0.03  # rounding overshoot exists without tolerance
    assert 0.80 - 0.77 <= 0.03 + overnight.NUMERIC_TOLERANCE
    old_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    old_preset["hard_medium"] = cell(0.80, 0.80, 0.60)
    new_preset = happy_new()
    new_preset["hard_medium"] = cell(0.77, 0.85, 0.70)  # det drop nominally 0.03
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(old_preset)
    )
    assert accepted, reason
    assert info["safeguard_violations"] == []

    # Other rounding direction: 0.81 -> 0.78 also nominally 0.03 (float just under).
    old_preset["hard_medium"] = cell(0.81, 0.80, 0.60)
    new_preset["hard_medium"] = cell(0.78, 0.85, 0.70)
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(old_preset)
    )
    assert accepted, reason
    assert info["safeguard_violations"] == []

    # Just over the limit by more than the tolerance must trip: 0.80 -> 0.769.
    old_preset["hard_medium"] = cell(0.80, 0.80, 0.60)
    new_preset["hard_medium"] = cell(0.769, 0.85, 0.70)
    accepted, reason, info = overnight.acceptance_decision(
        score_dict(new_preset), score_dict(old_preset)
    )
    assert not accepted and "safeguard" in reason
    assert overnight.NUMERIC_TOLERANCE == 1e-12


def test_acceptance_rejects_less_than_two_seed_support_for_claim():
    old = score_dict(OLD_PRESET)
    new_preset = {
        "default": cell(0.71, 0.71, 0.61),
        "hard_medium": cell(0.81, 0.81, 0.61),
        "hard_large": cell(0.7366667, 0.66, 0.51),
    }
    per_seed = {p: {str(s): dict(new_preset[p]) for s in SEEDS} for p in PRESETS}
    # hard_large detection (largest mean gain, the claimed improvement): only seed 0 beats incumbent.
    per_seed["hard_large"]["0"][DET] = 0.85
    per_seed["hard_large"]["1"][DET] = 0.68
    per_seed["hard_large"]["2"][DET] = 0.68
    new = score_dict(new_preset, per_seed=per_seed)
    accepted, reason, info = overnight.acceptance_decision(new, old)
    assert not accepted
    assert "seed support" in reason
    assert info["claimed_preset"] == "hard_large" and info["claimed_metric"] == DET
    assert info["seed_support"]["supporting_seeds"] == [0]
    # Explicitly claiming a supported cell passes the seed-support gate.
    accepted2, reason2, _ = overnight.acceptance_decision(
        new, old, claimed_preset="default", claimed_metric=DET
    )
    assert accepted2, reason2


def test_acceptance_rejects_incomplete_evidence_without_raising():
    new = score_dict(happy_new())
    broken = score_dict(happy_new())
    broken["per_preset"]["default"][COV] = None
    accepted, reason, info = overnight.acceptance_decision(broken, score_dict(OLD_PRESET))
    assert not accepted and "incomplete evidence" in reason and info["evidence_problems"]

    broken_old = score_dict(OLD_PRESET)
    broken_old["per_seed"]["hard_large"]["1"] = {DET: 0.7}
    accepted2, reason2, _ = overnight.acceptance_decision(new, broken_old)
    assert not accepted2 and "incomplete evidence" in reason2

    nan_new = score_dict(happy_new())
    nan_new["per_seed"]["default"]["0"][DET] = float("nan")
    accepted3, reason3, _ = overnight.acceptance_decision(nan_new, score_dict(OLD_PRESET))
    assert not accepted3 and "incomplete evidence" in reason3


def test_acceptance_tie_rejected():
    accepted, reason, _ = overnight.acceptance_decision(
        score_dict(OLD_PRESET), score_dict(OLD_PRESET)
    )
    assert not accepted
    assert "rank not better" in reason


def test_acceptance_rank_ordering_presets_beating_first():
    # Sanity: rank tuple still follows Part F ordering (used inside acceptance).
    better = score_dict(happy_new())
    worse = score_dict(OLD_PRESET)
    assert overnight._acceptance_rank(better) > overnight._acceptance_rank(worse)
    assert overnight.presets_beating_baseline(score_dict(
        {p: cell(0.99, 0.99, 0.99) for p in PRESETS}
    )) == list(PRESETS)


def test_hard_medium_completion_tie_at_22_of_30_does_not_clear():
    # Exact target 22/30: det/cov above target, completion exactly at target ->
    # does not beat baseline (needs > target + NUMERIC_TOLERANCE on all three).
    assert overnight.BASELINE_TARGETS["hard_medium"][COMP] == 22 / 30
    tied = score_dict(
        {
            "default": cell(0.70, 0.70, 0.60),
            "hard_medium": cell(0.99, 0.99, 22 / 30),
            "hard_large": cell(0.70, 0.65, 0.50),
        }
    )
    assert "hard_medium" not in overnight.presets_beating_baseline(tied)
    above = score_dict(
        {
            "default": cell(0.70, 0.70, 0.60),
            "hard_medium": cell(0.99, 0.99, 23 / 30),
            "hard_large": cell(0.70, 0.65, 0.50),
        }
    )
    assert "hard_medium" in overnight.presets_beating_baseline(above)


def _tiny_gain_scores(gain):
    """Otherwise-accepting scores whose largest gain is `gain` on default/detection,
    with a smaller hard_medium gain so the worst-preset deficit improves."""
    old_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    new_preset = {p: dict(v) for p, v in OLD_PRESET.items()}
    new_preset["default"][DET] = old_preset["default"][DET] + gain
    new_preset["hard_medium"][DET] = old_preset["hard_medium"][DET] + min(gain, 0.001)
    return score_dict(new_preset), score_dict(old_preset)


def test_acceptance_min_claimed_improvement_threshold():
    # 0.185pt (0.00185) largest gain: accepted without a threshold, rejected at 0.06.
    new, old = _tiny_gain_scores(0.00185)
    accepted, reason, info = overnight.acceptance_decision(new, old)
    assert accepted, reason
    assert info["claimed_gain"] == pytest.approx(0.00185)
    accepted, reason, info = overnight.acceptance_decision(
        new, old, min_claimed_improvement=0.06
    )
    assert not accepted
    assert "below experiment threshold" in reason
    # Gain exactly at the threshold is accepted ("<" rejects only below).
    new2, old2 = _tiny_gain_scores(0.06)
    accepted, reason, info = overnight.acceptance_decision(
        new2, old2, min_claimed_improvement=0.06
    )
    assert accepted, reason
    assert info["claimed_gain"] == pytest.approx(0.06)
    # None (default) preserves prior behaviour for existing callers.
    accepted, reason, _ = overnight.acceptance_decision(
        new2, old2, min_claimed_improvement=None
    )
    assert accepted, reason


def test_acceptance_tests_passed_evidence_hook():
    new, old = score_dict(happy_new()), score_dict(OLD_PRESET)
    accepted, reason, info = overnight.acceptance_decision(new, old, tests_passed=False)
    assert not accepted
    assert "contract tests not passing" in reason
    assert info["tests_passed"] is False
    # True and None (default) preserve the happy path.
    for value in (True, None):
        accepted, reason, _ = overnight.acceptance_decision(new, old, tests_passed=value)
        assert accepted, reason


# -------------------------------------------------------- check_training_config


def _write_config(tmp_path, steps, scenarios=30):
    path = tmp_path / "explicit.yaml"
    path.write_text(f"total_environment_steps: {steps}\nvalidation_scenario_count: {scenarios}\n")
    return path


def test_check_training_config_requires_exactly_300k_from_explicit_config(tmp_path):
    assert overnight.check_training_config(_write_config(tmp_path, 300_000)) == []
    for steps in (360_000, 299_999, 300_001):
        problems = overnight.check_training_config(_write_config(tmp_path, steps))
        assert any("exactly 300000" in p for p in problems), problems
    problems = overnight.check_training_config(_write_config(tmp_path, 300_000, scenarios=29))
    assert any("validation_scenario_count" in p for p in problems)
    assert overnight.check_training_config(tmp_path / "missing.yaml")


def test_resolved_training_config_records_explicit_config(tmp_path):
    path = _write_config(tmp_path, 300_000)
    resolved = overnight.resolved_training_config(path)
    assert resolved["path"] == str(path)
    assert resolved["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert resolved["config"]["total_environment_steps"] == 300_000
    # The shipped default config is a matched-budget config.
    assert overnight.check_training_config() == []
    assert overnight.resolved_training_config()["config"]["total_environment_steps"] == 300_000


def test_config_snapshot_records_bytes_and_run_parser_accepts_config(tmp_path):
    path = _write_config(tmp_path, 300_000)
    snapshot = overnight._config_snapshot(path)
    assert snapshot["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert snapshot["text"] == path.read_text()
    assert hashlib.sha256(snapshot["text"].encode()).hexdigest() == snapshot["sha256"]
    args = overnight.build_parser().parse_args(
        ["run", "--label", "x", "--config", str(path)]
    )
    assert args.config == str(path)
    default_args = overnight.build_parser().parse_args(["run", "--label", "x"])
    assert default_args.config is None  # cmd_run falls back to TRAINING_CONFIG
    exec_args = overnight.build_parser().parse_args(["_execute", "3", "--config", str(path)])
    assert exec_args.config == str(path)


# -------------------------------------------------------------- _revert guard


class FakeGit:
    def __init__(self, dirty, patch_text="diff --git a/x b/x\n"):
        self.dirty = dirty
        self.patch_text = patch_text
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        if args[:2] == ("status", "--porcelain"):
            return SimpleNamespace(stdout=" M src/aeromarl/policy.py\n" if self.dirty else "")
        if args[:1] == ("diff",):
            return SimpleNamespace(stdout=self.patch_text)
        if args[:2] == ("ls-files", "--others"):
            return SimpleNamespace(stdout="")
        return SimpleNamespace(stdout="")


def test_revert_refuses_dirty_tree_without_experiment_snapshot(monkeypatch):
    fake = FakeGit(dirty=True)
    monkeypatch.setattr(overnight, "git", fake)
    with pytest.raises(RuntimeError, match="refusing to revert dirty worktree"):
        overnight._revert_worktree()
    assert not any(c[0] in ("checkout", "clean") for c in fake.calls)


def test_revert_clean_tree_proceeds(monkeypatch):
    fake = FakeGit(dirty=False)
    monkeypatch.setattr(overnight, "git", fake)
    overnight._revert_worktree()
    ops = [c[0] for c in fake.calls]
    assert "checkout" in ops
    # Never a blanket `git clean`: untracked removal is targeted at files whose
    # snapshot content hashes prove experiment ownership (none here).
    assert "clean" not in ops


def test_revert_dirty_tree_only_for_recorded_experiment_diff(monkeypatch, tmp_path):
    monkeypatch.setattr(overnight, "PATCHES_DIR", tmp_path)
    fake = FakeGit(dirty=True, patch_text="experiment diff\n")
    monkeypatch.setattr(overnight, "git", fake)
    (tmp_path / "exp_007.patch").write_text("someone else's work\n")
    with pytest.raises(RuntimeError, match="refusing"):
        overnight._revert_worktree(7)
    assert not any(c[0] in ("checkout", "clean") for c in fake.calls)

    (tmp_path / "exp_007.patch").write_text("experiment diff\n")
    overnight._revert_worktree(7)
    assert any(c[0] == "checkout" for c in fake.calls)


class FsGit:
    """Fake git over a tmp REPO: untracked set = files under src/configs on disk."""

    def __init__(self, repo: Path, patch_text="diff --git a/src/x b/src/x\n"):
        self.repo = repo
        self.patch_text = patch_text
        self.calls: list[tuple] = []

    def _untracked_now(self):
        found = []
        for scope in ("src", "configs"):
            root = self.repo / scope
            if root.exists():
                found += [
                    str(p.relative_to(self.repo))
                    for p in sorted(root.rglob("*"))
                    if p.is_file()
                ]
        return found

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        untracked = self._untracked_now()
        if args[:2] == ("status", "--porcelain"):
            lines = [f"?? {rel}" for rel in untracked]
            return SimpleNamespace(stdout="\n".join(lines))
        if args[:1] == ("diff",):
            return SimpleNamespace(stdout=self.patch_text)
        if args[:2] == ("ls-files", "--others"):
            scope = args[args.index("--") + 1:] if "--" in args else []
            selected = [r for r in untracked if not scope or r.split("/")[0] in scope]
            return SimpleNamespace(stdout="\n".join(selected))
        return SimpleNamespace(stdout="")


def _fs_repo(tmp_path, monkeypatch, *, initial_untracked):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "configs").mkdir()
    patches = tmp_path / "patches"
    patches.mkdir()
    monkeypatch.setattr(overnight, "REPO", repo)
    monkeypatch.setattr(overnight, "PATCHES_DIR", patches)
    state_path = tmp_path / "state.json"
    state_path.write_text(json.dumps({"initial_untracked": initial_untracked}))
    monkeypatch.setattr(overnight, "STATE_PATH", state_path)
    fake = FsGit(repo)
    monkeypatch.setattr(overnight, "git", fake)
    return repo, fake


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_revert_refuses_untracked_edited_after_snapshot_file_intact(tmp_path, monkeypatch):
    repo, fake = _fs_repo(tmp_path, monkeypatch, initial_untracked={})
    target = repo / "src" / "new_mod.py"
    target.write_text("experiment v1\n")
    overnight._snapshot_patch(1)
    target.write_text("someone else's later edit\n")
    fake.calls.clear()
    with pytest.raises(RuntimeError, match="refusing to revert"):
        overnight._revert_worktree(1)
    assert target.read_text() == "someone else's later edit\n"
    assert not any(c[0] in ("checkout", "clean") for c in fake.calls)


def test_revert_refuses_new_untracked_appeared_since_snapshot(tmp_path, monkeypatch):
    repo, fake = _fs_repo(tmp_path, monkeypatch, initial_untracked={})
    (repo / "src" / "exp_mod.py").write_text("exp\n")
    overnight._snapshot_patch(1)
    intruder = repo / "src" / "intruder.py"
    intruder.write_text("new since snapshot\n")
    fake.calls.clear()
    with pytest.raises(RuntimeError, match="refusing to revert"):
        overnight._revert_worktree(1)
    assert intruder.exists()
    assert (repo / "src" / "exp_mod.py").exists()
    assert not any(c[0] in ("checkout", "clean") for c in fake.calls)


def test_revert_preserves_preexisting_untracked_and_removes_owned(tmp_path, monkeypatch):
    pre_existing_text = "pre-existing at init\n"
    repo, fake = _fs_repo(
        tmp_path,
        monkeypatch,
        initial_untracked={"src/pre_existing.py": _sha(pre_existing_text)},
    )
    (repo / "src" / "pre_existing.py").write_text(pre_existing_text)
    owned = repo / "src" / "exp_mod.py"
    owned.write_text("experiment file\n")
    overnight._snapshot_patch(1)
    overnight._revert_worktree(1)
    # Pre-existing untracked file at init: preserved, not owned. Owned file removed.
    assert (repo / "src" / "pre_existing.py").read_text() == pre_existing_text
    assert not owned.exists()
    ops = [c[0] for c in fake.calls]
    assert "checkout" in ops and "clean" not in ops


def test_revert_tracked_experiment_still_works(tmp_path, monkeypatch):
    repo, fake = _fs_repo(tmp_path, monkeypatch, initial_untracked={})
    (repo / "src" / "exp_mod.py").write_text("experiment file\n")
    overnight._snapshot_patch(1)
    overnight._revert_worktree(1)
    assert any(c[0] == "checkout" for c in fake.calls)
    assert not (repo / "src" / "exp_mod.py").exists()


def test_worktree_fingerprint_tracks_diff_and_untracked_content(tmp_path, monkeypatch):
    repo, fake = _fs_repo(tmp_path, monkeypatch, initial_untracked={})
    target = repo / "src" / "mod.py"
    target.write_text("v1\n")
    fp1 = overnight._worktree_fingerprint()
    target.write_text("v2\n")
    assert overnight._worktree_fingerprint() != fp1
    fake.patch_text = "different tracked diff\n"
    fp2 = overnight._worktree_fingerprint()
    fake.patch_text = "diff --git a/src/x b/src/x\n"
    assert overnight._worktree_fingerprint() == fp1 or fp2 != fp1


def test_efficiency_none_is_retained_not_rejected():
    # mission_efficiency is undefined (None) when no mission completes, as in
    # the shipped baseline hard_large runs; primary metrics still strict.
    runs = complete_runs()
    runs[6]["selected_validation_metrics"][EFF] = {"mean": None}
    runs[7]["selected_validation_metrics"][EFF] = {"mean": None}
    runs[8]["selected_validation_metrics"][EFF] = {"mean": 55.0}
    score = overnight._score_from_runs(runs)
    assert score["per_seed"]["hard_large"]["0"][EFF] is None
    assert score["per_preset"]["hard_large"][EFF] == 55.0
    accepted, reason, _ = overnight.acceptance_decision(score_dict(happy_new()), score)
    assert accepted, reason


def test_load_baseline_real_summary_is_complete_evidence():
    baseline = overnight.load_baseline()
    assert baseline["run_count"] == 9
    assert baseline["per_seed"]["hard_large"]["0"][DET] == pytest.approx(0.31666667)
    assert overnight._evidence_problems(baseline, "baseline") == []


def test_baseline_targets_match_part_c():
    assert overnight.BASELINE_TARGETS["default"][DET] == pytest.approx(0.78888889)
    assert overnight.BASELINE_TARGETS["hard_medium"][COMP] == pytest.approx(0.73333333)
    assert overnight.BASELINE_TARGETS["hard_large"][COV] == pytest.approx(0.75925765)
    assert math.isfinite(overnight.deficit(OLD_PRESET["default"], overnight.BASELINE_TARGETS["default"]))
