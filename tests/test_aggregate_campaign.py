"""Tests for scripts/aggregate_campaign.py.

All fixtures are synthetic ``training_log.json`` files in tmp directories,
using the real log schema (``best_validation.metrics.<name>.mean`` plus
``episode_count`` / ``excluded_episode_count``).  No checkpoints, training,
or GPU are involved.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "aggregate_campaign", REPO / "scripts" / "aggregate_campaign.py"
)
agg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(agg)

PRESETS = agg.PRESETS
SEEDS = agg.SEEDS
DET = "survivor_detection_rate"
COV = "exploration_coverage"
COMP = "mission_completion_rate"
EFF = "mission_efficiency"
COLL = "collision_frequency"


def cell(det, cov, excluded, eff=10.0, coll=100.0, episode=30, steps=300000):
    return {
        "det": det,
        "cov": cov,
        "excluded": excluded,
        "eff": eff,
        "coll": coll,
        "episode": episode,
        "steps": steps,
    }


def uniform(mapping):
    """Same cell for all 3 seeds of each preset."""
    return {p: [dict(mapping[p]) for _ in SEEDS] for p in PRESETS}


OLD = uniform(
    {
        "default": cell(0.70, 0.70, 12),
        "hard_medium": cell(0.80, 0.80, 12),
        "hard_large": cell(0.70, 0.65, 15),
    }
)


def _run_dir_name(root_style, preset, seed):
    if root_style == "seed_":
        return f"{preset}_seed_{seed}"
    if root_style == "train_seed_":
        return f"train_{preset}_seed_{seed}"
    return f"{preset}_seed{seed}"


def _write_log(run_dir, preset, seed, run):
    metrics = {
        DET: {"mean": run["det"], "std": 0.1},
        COV: {"mean": run["cov"], "std": 0.1},
        EFF: {"mean": run["eff"], "std": None if run["eff"] is None else 1.0},
        COLL: {"mean": run["coll"], "std": 10.0},
        "redundant_exploration": {"mean": 0.9, "std": 0.05},
    }
    inflated = {
        DET: {"mean": 0.99, "std": 0.0},
        COV: {"mean": 0.99, "std": 0.0},
        EFF: {"mean": 999.0, "std": 0.0},
        COLL: {"mean": 1.0, "std": 0.0},
    }
    log = {
        "format": "aeromarl-training",
        "preset": preset,
        "seed": seed,
        "environment_steps": run.get("steps", 300000),
        "total_environment_steps": run.get("steps", 300000),
        "validation_seeds": list(range(5000, 5030)),
        "config": {
            "preset": preset,
            "seed": seed,
            "validation_scenario_count": 30,
            "total_environment_steps": run.get("steps", 300000),
            "learning_rate": 0.0006,
            "actor_architecture": "legacy",
            "critic_architecture": "legacy",
            "normalize_advantages": False,
            "separate_grad_clipping": False,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
        },
        "best_validation": {
            "validation": 12,
            "environment_steps": 220160,
            "episode_count": run["episode"],
            "excluded_episode_count": run["excluded"],
            "metrics": metrics,
            "seeds": list(range(5000, 5000 + run["episode"])),
            "wall_clock_seconds": 1.0,
        },
        # A history entry whose per-field maxima must never be used.
        "validations": [
            {
                "validation": 1,
                "environment_steps": 0,
                "episode_count": run["episode"],
                "excluded_episode_count": 0,
                "metrics": inflated,
                "seeds": list(range(5000, 5000 + run["episode"])),
            }
        ],
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "training_log.json").write_text(json.dumps(log))
    (run_dir / "checkpoint.pt").write_bytes(b"not a real checkpoint")


def write_campaign(root: Path, cells, style: str = "seed") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for preset in PRESETS:
        for seed, run in zip(SEEDS, cells[preset]):
            _write_log(root / _run_dir_name(style, preset, seed), preset, seed, run)
    return root


def expected_deficit(preset, det, cov, comp):
    b = agg.BASELINE_TARGETS[preset]
    return (
        0.40 * max(0.0, b[DET] - det)
        + 0.25 * max(0.0, b[COV] - cov)
        + 0.35 * max(0.0, b[COMP] - comp)
    )


def mutate_best(root, preset, seed, mutate, style="seed"):
    path = root / _run_dir_name(style, preset, seed) / "training_log.json"
    log = json.loads(path.read_text())
    mutate(log)
    path.write_text(json.dumps(log))
    return path


# --------------------------------------------------------------- aggregation


def test_aggregation_math_pooled_completion_and_efficiency_none(tmp_path):
    cells = {
        "default": [
            cell(0.6, 0.7, 3, eff=10.0, coll=100.0),
            cell(0.8, 0.8, 6, eff=20.0, coll=200.0),
            cell(1.0, 0.9, 9, eff=30.0, coll=300.0),
        ],
        "hard_medium": [
            cell(0.9, 0.9, 0, eff=None, coll=50.0),
            cell(0.9, 0.9, 0, eff=None, coll=50.0),
            cell(0.9, 0.9, 30, eff=15.0, coll=50.0),
        ],
        "hard_large": [cell(0.5, 0.4, 15, eff=None, coll=80.0) for _ in SEEDS],
    }
    root = write_campaign(tmp_path / "exp", cells)
    payload = agg.aggregate_campaign(root)

    default = payload["per_preset"]["default"]
    assert default[DET] == pytest.approx(0.8)
    assert default[COV] == pytest.approx(0.8)
    # Pooled equally across seeds: 1 - (3+6+9)/90 = 0.8, over 90 episodes.
    assert default[COMP] == pytest.approx(1 - 18 / 90)
    assert default["completed_episode_count"] == 72
    assert default["excluded_episode_count"] == 18
    assert default["episode_count"] == 90
    assert default[EFF] == pytest.approx(20.0)
    assert default[COLL] == pytest.approx(200.0)
    assert default["per_seed"]["1"][DET] == pytest.approx(0.8)
    assert default["per_seed"]["1"]["completed_episode_count"] == 24

    hm = payload["per_preset"]["hard_medium"]
    assert hm[COMP] == pytest.approx(1 - 30 / 90)
    # Efficiency: mean over the finite per-seed values only.
    assert hm[EFF] == pytest.approx(15.0)

    hl = payload["per_preset"]["hard_large"]
    assert hl[EFF] is None
    assert hl["per_seed"]["0"][EFF] is None
    # Overall efficiency skips the all-None preset (overnight semantics).
    assert payload["score"][EFF] == pytest.approx((20.0 + 15.0) / 2)
    assert payload["run_count"] == 9


def test_deficit_weights_clearing_worst_and_total(tmp_path):
    cells = uniform(
        {
            # Clears default baseline (0.7889 / 0.8010 / 0.70) on all three.
            "default": cell(0.90, 0.90, 3),
            # Below hard_medium baseline (0.9067 / 0.8837 / 0.7333) on all three.
            "hard_medium": cell(0.80, 0.80, 15),
            # Detection/completion above hard_large baseline, coverage below.
            "hard_large": cell(0.80, 0.70, 6),
        }
    )
    payload = agg.aggregate_campaign(write_campaign(tmp_path / "exp", cells))

    assert payload["presets_clearing_baseline_all_three"] == ["default"]
    assert payload["per_preset"]["default"]["clears_baseline_all_three"] is True
    assert payload["per_preset"]["hard_large"]["clears_baseline_all_three"] is False
    assert payload["per_preset"]["default"]["deficit"] == pytest.approx(0.0)
    assert payload["per_preset"]["hard_medium"]["deficit"] == pytest.approx(
        expected_deficit("hard_medium", 0.80, 0.80, 0.5)
    )
    assert payload["per_preset"]["hard_large"]["deficit"] == pytest.approx(
        expected_deficit("hard_large", 0.80, 0.70, 0.8)
    )
    assert payload["worst_preset"] == "hard_medium"
    assert payload["worst_preset_deficit"] == pytest.approx(
        payload["per_preset"]["hard_medium"]["deficit"]
    )
    assert payload["total_deficit"] == pytest.approx(sum(payload["per_preset_deficits"].values()))


def test_deficit_function_weights_and_missing_rejection():
    baseline = {DET: 1.0, COV: 1.0, COMP: 1.0}
    assert agg.deficit({DET: 0.0, COV: 0.0, COMP: 0.0}, baseline) == pytest.approx(1.0)
    assert agg.deficit({DET: 0.5, COV: 1.0, COMP: 1.0}, baseline) == pytest.approx(0.20)
    assert agg.deficit({DET: 1.0, COV: 0.5, COMP: 1.0}, baseline) == pytest.approx(0.125)
    assert agg.deficit({DET: 1.0, COV: 1.0, COMP: 0.5}, baseline) == pytest.approx(0.175)
    with pytest.raises(ValueError):
        agg.deficit({DET: None, COV: 0.0, COMP: 0.0}, baseline)


def test_best_validation_record_wins_over_validations_history(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)
    log = json.loads((root / "default_seed0" / "training_log.json").read_text())
    run = agg.extract_best_validation(log, preset="default", seed=0)
    # best_validation (0.70/0.70), not the inflated validations[0] entry.
    assert run[DET] == pytest.approx(0.70)
    assert run[COV] == pytest.approx(0.70)
    assert run[COLL] == pytest.approx(100.0)
    assert run["metrics_source"] == "best_validation.metrics"
    assert run["best_validation_id"] == 12


def test_scalar_metrics_and_selected_validation_shape():
    scalar_log = {
        "best_validation": {
            "episode_count": 30,
            "excluded_episode_count": 6,
            "metrics": {DET: 0.8, COV: 0.7, EFF: None, COLL: 42.0},
        }
    }
    run = agg.extract_best_validation(scalar_log, preset="default", seed=1)
    assert run[DET] == pytest.approx(0.8)
    assert run[EFF] is None
    assert run[COMP] == pytest.approx(0.8)

    selected_log = {
        "selected_validation_metrics": {
            DET: {"mean": 0.6},
            COV: {"mean": 0.6},
            EFF: {"mean": 5.0},
            COLL: {"mean": 10.0},
        },
        "selected_validation_episode_count": 30,
        "selected_validation_excluded_episode_count": 15,
    }
    run2 = agg.extract_best_validation(selected_log, preset="hard_large", seed=2)
    assert run2[COMP] == pytest.approx(0.5)
    assert run2["metrics_source"] == "selected_validation_metrics"


@pytest.mark.parametrize("style", ["seed", "seed_", "train_seed_"])
def test_run_directory_spellings(tmp_path, style):
    payload = agg.aggregate_campaign(write_campaign(tmp_path / "exp", OLD, style=style))
    assert payload["run_count"] == 9
    assert payload["per_preset"]["default"][DET] == pytest.approx(0.70)


# ---------------------------------------------------------------- acceptance


def test_acceptance_happy_path(tmp_path):
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    new = uniform(
        {
            "default": cell(0.75, 0.75, 10),
            "hard_medium": cell(0.85, 0.85, 9),
            "hard_large": cell(0.75, 0.70, 12),
        }
    )
    candidate = write_campaign(tmp_path / "candidate", new)
    payload = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)
    acc = payload["acceptance"]
    assert acc["accepted"], acc["reason"]
    assert acc["safeguard_violations"] == []
    assert len(acc["seed_support"]["supporting_seeds"]) >= 2
    assert acc["worst_preset_deficit"] < acc["incumbent_worst_preset_deficit"]
    assert tuple(acc["rank_new"]) > tuple(acc["rank_incumbent"])
    assert "rank candidate" in payload["table"]


def test_acceptance_rejects_safeguard_drop(tmp_path):
    old_cells = uniform(
        {
            "default": cell(0.70, 0.70, 12),
            "hard_medium": cell(0.84, 0.80, 12),  # incumbent detection 0.84
            "hard_large": cell(0.70, 0.65, 15),
        }
    )
    incumbent = write_campaign(tmp_path / "incumbent", old_cells)
    new = uniform(
        {
            "default": cell(0.75, 0.75, 10),
            "hard_medium": cell(0.80, 0.85, 9),  # detection -0.04 > 0.03 limit
            "hard_large": cell(0.75, 0.70, 12),
        }
    )
    candidate = write_campaign(tmp_path / "candidate", new)
    acc = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)["acceptance"]
    assert not acc["accepted"]
    assert "safeguard" in acc["reason"]
    assert any("hard_medium" in v and DET in v for v in acc["safeguard_violations"])


def test_acceptance_rejects_worst_worsening_despite_new_clear(tmp_path):
    old_cells = uniform(
        {
            "default": cell(0.78, 0.79, 10),
            "hard_medium": cell(0.85, 0.85, 9),
            "hard_large": cell(0.70, 0.70, 15),
        }
    )
    new = uniform(
        {
            "default": cell(0.80, 0.81, 8),  # newly clears default baseline
            "hard_medium": cell(0.85, 0.85, 9),
            "hard_large": cell(0.69, 0.69, 15),  # within guards, worse deficit
        }
    )
    incumbent = write_campaign(tmp_path / "incumbent", old_cells)
    candidate = write_campaign(tmp_path / "candidate", new)
    acc = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)["acceptance"]
    assert not acc["accepted"]
    assert "worst-preset deficit" in acc["reason"]
    assert acc["newly_cleared_presets"] == ["default"]
    assert acc["worst_preset_deficit"] > acc["incumbent_worst_preset_deficit"]
    assert tuple(acc["rank_new"]) > tuple(acc["rank_incumbent"])


def test_acceptance_rejects_no_worst_improvement_or_new_clear(tmp_path):
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    new = uniform(
        {
            "default": cell(0.72, 0.72, 11),  # better, still below baseline
            "hard_medium": cell(0.80, 0.80, 12),
            "hard_large": cell(0.70, 0.65, 15),
        }
    )
    candidate = write_campaign(tmp_path / "candidate", new)
    acc = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)["acceptance"]
    assert not acc["accepted"]
    assert "worst-preset deficit" in acc["reason"]


def test_acceptance_rejects_less_than_two_seed_support(tmp_path):
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    new = {
        "default": [cell(0.71, 0.71, 12) for _ in SEEDS],
        "hard_medium": [cell(0.81, 0.81, 12) for _ in SEEDS],
        "hard_large": [
            cell(0.85, 0.66, 15),
            cell(0.68, 0.66, 15),
            cell(0.68, 0.66, 14),
        ],
    }
    candidate = write_campaign(tmp_path / "candidate", new)
    acc = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)["acceptance"]
    assert not acc["accepted"]
    assert "seed support" in acc["reason"]
    assert acc["claimed_preset"] == "hard_large"
    assert acc["claimed_metric"] == DET
    assert acc["seed_support"]["supporting_seeds"] == [0]


def test_acceptance_rejects_tie(tmp_path):
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    candidate = write_campaign(tmp_path / "candidate", OLD)
    acc = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)["acceptance"]
    assert not acc["accepted"]
    assert "rank not better" in acc["reason"]


def test_acceptance_new_clear_without_worst_worsening(tmp_path):
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    new = uniform(
        {
            "default": cell(0.80, 0.81, 8),  # clears default; others unchanged
            "hard_medium": cell(0.80, 0.80, 12),
            "hard_large": cell(0.70, 0.65, 15),
        }
    )
    candidate = write_campaign(tmp_path / "candidate", new)
    acc = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)["acceptance"]
    assert acc["accepted"], acc["reason"]
    assert acc["newly_cleared_presets"] == ["default"]
    assert acc["worst_preset_deficit"] == pytest.approx(acc["incumbent_worst_preset_deficit"])


# ------------------------------------------------------- incomplete evidence


def test_missing_run_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)
    (root / "hard_large_seed2").rename(tmp_path / "moved")
    with pytest.raises(ValueError, match="missing runs"):
        agg.aggregate_campaign(root)


def test_missing_training_log_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)
    (root / "default_seed1" / "training_log.json").unlink()
    with pytest.raises(FileNotFoundError, match="missing training log"):
        agg.aggregate_campaign(root)


def test_wrong_scenario_count_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)

    def shrink(log):
        log["best_validation"]["episode_count"] = 29
        log["best_validation"]["seeds"] = list(range(5000, 5029))

    mutate_best(root, "default", 0, shrink)
    with pytest.raises(ValueError, match=r"episode_count must be 30"):
        agg.aggregate_campaign(root)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda log: log["best_validation"]["metrics"][DET].update(mean=None),
        lambda log: log["best_validation"]["metrics"][DET].update(mean=float("nan")),
        lambda log: log["best_validation"]["metrics"][COLL].update(mean=float("inf")),
        lambda log: log["best_validation"]["metrics"].pop(COV),
        lambda log: log["best_validation"].update(excluded_episode_count=31),
        lambda log: log["best_validation"].update(excluded_episode_count=None),
    ],
)
def test_nonfinite_or_invalid_primary_metrics_rejected(tmp_path, mutate):
    root = write_campaign(tmp_path / "exp", OLD)
    mutate_best(root, "hard_medium", 1, mutate)
    with pytest.raises(ValueError):
        agg.aggregate_campaign(root)


def test_missing_best_validation_record_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)

    def drop_best(log):
        log.pop("best_validation")
        log.pop("validations")

    mutate_best(root, "default", 2, drop_best)
    with pytest.raises(ValueError, match="no best-validation"):
        agg.aggregate_campaign(root)


def test_duplicate_and_unrecognised_run_dirs_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)
    # Same (preset, seed) under the other accepted spelling.
    _write_log(root / "default_seed_0", "default", 0, cell(0.7, 0.7, 12))
    with pytest.raises(ValueError, match="duplicate run"):
        agg.aggregate_campaign(root)

    (root / "default_seed_0").rename(tmp_path / "dup")
    stray = tmp_path / "extra"
    write_campaign(stray, OLD)
    (stray / "default_seed3").mkdir()
    with pytest.raises(ValueError, match="unrecognised run directory"):
        agg.aggregate_campaign(stray)


def test_incomplete_incumbent_rejected(tmp_path):
    candidate = write_campaign(tmp_path / "candidate", OLD)
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    (incumbent / "hard_medium_seed0").rename(tmp_path / "moved")
    with pytest.raises(ValueError, match="missing runs"):
        agg.aggregate_campaign(candidate, incumbent_dir=incumbent)


def test_preset_seed_mismatch_in_log_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)

    def lie(log):
        log["preset"] = "hard_large"

    mutate_best(root, "default", 0, lie)
    with pytest.raises(ValueError, match="disagrees"):
        agg.aggregate_campaign(root)


# ------------------------------------------------------------------------- CLI


def test_cli_stdout_is_pure_json_table_on_stderr_and_output_file(tmp_path, capsys):
    root = write_campaign(tmp_path / "exp", OLD)
    out = tmp_path / "summary.json"
    rc = agg.main([str(root), "--output", str(out)])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)  # stdout must be parseable JSON alone
    assert payload["per_preset"]["default"][DET] == pytest.approx(0.70)
    assert json.loads(out.read_text()) == payload
    assert "worst-preset deficit" in captured.err
    assert "worst-preset deficit" in payload["table"]


def test_cli_incumbent_acceptance(tmp_path, capsys):
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    new = uniform(
        {
            "default": cell(0.75, 0.75, 10),
            "hard_medium": cell(0.85, 0.85, 9),
            "hard_large": cell(0.75, 0.70, 12),
        }
    )
    candidate = write_campaign(tmp_path / "candidate", new)
    rc = agg.main([str(candidate), "--incumbent-dir", str(incumbent), "--no-table"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["acceptance"]["accepted"] is True
    assert payload["acceptance"]["rank_new"] is not None


def test_cli_incomplete_evidence_exits_nonzero(tmp_path, capsys):
    root = write_campaign(tmp_path / "exp", OLD)
    (root / "default_seed0").rename(tmp_path / "moved")
    rc = agg.main([str(root)])
    assert rc != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ERROR" in captured.err
    assert "missing runs" in captured.err


def test_cli_missing_directory_exits_nonzero(tmp_path, capsys):
    rc = agg.main([str(tmp_path / "does-not-exist")])
    assert rc != 0
    assert "ERROR" in capsys.readouterr().err


def test_cli_help(capsys):
    with pytest.raises(SystemExit) as excinfo:
        agg.main(["--help"])
    assert excinfo.value.code == 0
    assert "incumbent-dir" in capsys.readouterr().out


def test_nan_is_not_emitted_in_json(tmp_path):
    # Efficiency NaN normalises to None rather than leaking non-finite JSON.
    cells = uniform(
        {
            "default": cell(0.7, 0.7, 12, eff=float("nan")),
            "hard_medium": cell(0.8, 0.8, 12, eff=float("inf")),
            "hard_large": cell(0.7, 0.65, 15, eff=None),
        }
    )
    payload = agg.aggregate_campaign(write_campaign(tmp_path / "exp", cells))
    assert payload["per_preset"]["default"][EFF] is None
    assert payload["score"][EFF] is None
    text = json.dumps(payload, allow_nan=False)  # must not raise
    assert "NaN" not in text and "Infinity" not in text
    assert math.isfinite(payload["total_deficit"])


# ------------------------------------------- overnight sole source / thresholds


def test_no_local_scoring_or_acceptance_fallback():
    for name in (
        "_local_acceptance_decision",
        "_local_deficit",
        "_local_presets_beating",
        "_local_per_preset_deficits",
        "_local_acceptance_rank",
        "_local_claimed_improvement",
        "_local_seed_support",
        "_local_evidence_problems",
        "_score_from_runs_local",
        "_FALLBACK_BASELINE_TARGETS",
    ):
        assert not hasattr(agg, name), name
    # Delegates are overnight's own functions.
    assert agg.OVERNIGHT.acceptance_decision.__module__ is not None
    import inspect

    sig = inspect.signature(agg.acceptance_decision)
    assert "min_claimed_improvement" in sig.parameters
    assert "tests_passed" in sig.parameters
    assert agg.PRESETS == agg.OVERNIGHT.PRESETS
    assert agg.BASELINE_TARGETS == {p: dict(agg.OVERNIGHT.BASELINE_TARGETS[p]) for p in agg.PRESETS}


def test_experiment_threshold_table_lookup():
    det, cov, comp = DET, COV, COMP
    assert agg.experiment_threshold_for("x/p1_ego", "hard_large", det) == (0.06, agg.experiment_threshold_for("x/p1_ego", "hard_large", det)[1])
    assert agg.experiment_threshold_for("p1_ego", "hard_large", cov)[0] == 0.05
    assert agg.experiment_threshold_for("x/p1_masked", "hard_large", det)[0] == 0.06
    assert agg.experiment_threshold_for("p2_ego_directional", "hard_large", det)[0] == 0.05
    assert agg.experiment_threshold_for("p2_ego_directional", "hard_large", comp)[0] == 0.06
    for preset in ("hard_medium", "hard_large"):
        assert agg.experiment_threshold_for("p3_advnorm", preset, det)[0] == 0.03
        assert agg.experiment_threshold_for("p3_advnorm", preset, comp)[0] == 0.05
        assert agg.experiment_threshold_for("p4_gae", preset, comp)[0] == 0.05
        assert agg.experiment_threshold_for("p4_gae", preset, cov)[0] == 0.03
        assert agg.experiment_threshold_for("p6_critic_summary", preset, det)[0] == 0.03
        assert agg.experiment_threshold_for("p6_critic_summary", preset, comp)[0] == 0.05
    # Unknown experiment / unlisted pair -> None + explanatory note.
    thr, note = agg.experiment_threshold_for("p9_unknown", "hard_large", det)
    assert thr is None and "no experiment threshold table" in note
    thr, note = agg.experiment_threshold_for("p1_ego", "default", det)
    assert thr is None and "no threshold" in note


def _happy_new_cells():
    return uniform(
        {
            "default": cell(0.75, 0.75, 10),
            "hard_medium": cell(0.85, 0.85, 9),
            "hard_large": cell(0.75, 0.70, 12),
        }
    )


def test_unknown_experiment_threshold_none_in_payload(tmp_path):
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    candidate = write_campaign(tmp_path / "candidate", _happy_new_cells())
    payload = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)
    acc = payload["acceptance"]
    assert acc["accepted"], acc["reason"]
    assert acc["experiment_threshold"] is None
    assert acc["min_claimed_improvement"] is None
    assert "no experiment threshold table" in acc["threshold_note"]
    assert payload["experiment_threshold"] is None
    assert payload["min_claimed_improvement"] is None
    assert payload["threshold_note"] == acc["threshold_note"]


def test_known_experiment_threshold_applied_and_fields_present(tmp_path):
    incumbent = write_campaign(tmp_path / "p0_control", OLD)
    candidate = write_campaign(tmp_path / "p3_advnorm", _happy_new_cells())
    payload = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)
    acc = payload["acceptance"]
    # Claimed improvement is hard_medium/mission_completion_rate (+0.10).
    assert acc["claimed_preset"] == "hard_medium"
    assert acc["claimed_metric"] == COMP
    assert acc["experiment_threshold"] == 0.05
    assert acc["min_claimed_improvement"] == 0.05
    assert payload["experiment_threshold"] == 0.05
    assert payload["min_claimed_improvement"] == 0.05
    assert acc["accepted"], acc["reason"]


def test_below_experiment_threshold_rejected(tmp_path):
    incumbent = write_campaign(tmp_path / "p0_control", OLD)
    # Largest gain is hard_medium completion (+1/30 ~= 0.033 < 0.05 for
    # p3_advnorm); every other gain is smaller, yet the worst-preset
    # deficit improves, so only the threshold gate can reject this.
    new = uniform(
        {
            "default": cell(0.72, 0.72, 12),
            "hard_medium": cell(0.82, 0.82, 11),
            "hard_large": cell(0.72, 0.67, 15),
        }
    )
    candidate = write_campaign(tmp_path / "p3_advnorm", new)
    acc = agg.aggregate_campaign(candidate, incumbent_dir=incumbent)["acceptance"]
    assert not acc["accepted"]
    assert "below experiment threshold" in acc["reason"]
    assert acc["claimed_preset"] == "hard_medium"
    assert acc["claimed_metric"] == COMP
    assert acc["min_claimed_improvement"] == 0.05
    assert acc["claimed_gain"] == pytest.approx(1 / 30)


def test_tests_passed_false_rejected_and_cli_flag(tmp_path, capsys):
    incumbent = write_campaign(tmp_path / "incumbent", OLD)
    candidate = write_campaign(tmp_path / "candidate", _happy_new_cells())
    acc = agg.aggregate_campaign(candidate, incumbent_dir=incumbent, tests_passed=False)["acceptance"]
    assert not acc["accepted"]
    assert "contract tests not passing" in acc["reason"]
    assert acc["tests_passed"] is False

    rc = agg.main([str(candidate), "--incumbent-dir", str(incumbent), "--no-tests-passed", "--no-table"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["acceptance"]["accepted"] is False
    assert payload["tests_passed"] is False

    rc = agg.main([str(candidate), "--incumbent-dir", str(incumbent), "--tests-passed", "--no-table"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["acceptance"]["accepted"] is True
    assert payload["tests_passed"] is True


def test_claimed_override_selects_threshold(tmp_path):
    incumbent = write_campaign(tmp_path / "p0_control", OLD)
    cells = _happy_new_cells()
    cells = {p: [dict(c) for c in cells[p]] for p in PRESETS}
    cells["hard_large"] = [cell(0.78, 0.70, 12) for _ in SEEDS]
    candidate = write_campaign(tmp_path / "p1_ego", cells)
    # Explicit claim hard_large/detection: gain = 0.78-0.70 = 0.08 >= the
    # p1_ego threshold (0.06) for that pair.
    payload = agg.aggregate_campaign(
        candidate,
        incumbent_dir=incumbent,
        claimed_preset="hard_large",
        claimed_metric=DET,
    )
    acc = payload["acceptance"]
    assert acc["claimed_preset"] == "hard_large"
    assert acc["experiment_threshold"] == 0.06
    assert acc["accepted"], acc["reason"]


# ------------------------------------------------ matched-budget provenance


def test_short_run_completed_steps_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)

    def shorten(log):
        log["environment_steps"] = 1000
        log["total_environment_steps"] = 1000

    mutate_best(root, "default", 0, shorten)
    with pytest.raises(ValueError, match=r"completed environment_steps must equal 300000"):
        agg.aggregate_campaign(root)


def test_missing_completed_steps_provenance_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)

    def drop(log):
        log.pop("environment_steps")
        log.pop("total_environment_steps")

    mutate_best(root, "hard_medium", 1, drop)
    with pytest.raises(ValueError, match="missing completed-steps provenance"):
        agg.aggregate_campaign(root)


def test_missing_validation_seeds_provenance_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)

    def drop(log):
        log.pop("validation_seeds")
        log["best_validation"].pop("seeds")

    mutate_best(root, "hard_large", 2, drop)
    with pytest.raises(ValueError, match="missing validation-seeds provenance"):
        agg.aggregate_campaign(root)


def test_wrong_validation_seeds_rejected(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)

    def wrong(log):
        log["validation_seeds"] = list(range(6000, 6030))

    mutate_best(root, "default", 2, wrong)
    with pytest.raises(ValueError, match="validation seeds must be"):
        agg.aggregate_campaign(root)


def test_expected_steps_override(tmp_path):
    cells = uniform(
        {
            "default": cell(0.70, 0.70, 12, steps=1000),
            "hard_medium": cell(0.80, 0.80, 12, steps=1000),
            "hard_large": cell(0.70, 0.65, 15, steps=1000),
        }
    )
    root = write_campaign(tmp_path / "exp", cells)
    with pytest.raises(ValueError, match=r"must equal 300000"):
        agg.aggregate_campaign(root)
    payload = agg.aggregate_campaign(root, expected_steps=1000)
    assert payload["expected_steps"] == 1000
    assert payload["per_preset"]["default"]["per_seed"]["0"]["completed_environment_steps"] == 1000


def _write_yaml(path, **overrides):
    values = {
        "total_environment_steps": 300000,
        "learning_rate": 0.0006,
        "actor_architecture": "legacy",
        "critic_architecture": "legacy",
        "normalize_advantages": False,
        "separate_grad_clipping": False,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
    }
    values.update(overrides)
    lines = [f"{k}: {str(v).lower() if isinstance(v, bool) else v}" for k, v in values.items()]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_config_match_and_mismatch(tmp_path):
    root = write_campaign(tmp_path / "exp", OLD)
    good = _write_yaml(tmp_path / "good.yaml")
    payload = agg.aggregate_campaign(root, config_path=good)
    assert payload["config_path"] == str(good)

    bad = _write_yaml(tmp_path / "bad.yaml", learning_rate=0.0003)
    with pytest.raises(ValueError, match=r"training config mismatch.*learning_rate"):
        agg.aggregate_campaign(root, config_path=bad)


def test_cli_provenance_and_config_exit_nonzero(tmp_path, capsys):
    root = write_campaign(tmp_path / "exp", OLD)
    bad = _write_yaml(tmp_path / "bad.yaml", actor_architecture="ego")
    rc = agg.main([str(root), "--config", str(bad)])
    assert rc == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "training config mismatch" in captured.err

    rc = agg.main([str(root), "--expected-steps", "12345"])
    assert rc == 2
    assert "completed environment_steps must equal 12345" in capsys.readouterr().err
