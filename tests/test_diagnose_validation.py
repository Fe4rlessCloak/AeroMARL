"""Tests for scripts/diagnose_validation.py behavioral diagnostics."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest

from aeromarl.runner import EpisodeResult, Transition

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "diagnose_validation.py"


def load_module():
    return runpy.run_path(str(SCRIPT), run_name="diagnose_validation_test")


@pytest.fixture(scope="module")
def diag():
    return load_module()


def make_episode(
    *,
    seed=5000,
    positions,
    actions_list,
    coverages,
    initial_coverage=0.0,
    total_survivors=2,
    found_count=0,
    step_budget=8,
    collisions=0,
):
    """Build an EpisodeResult from a realized position series.

    ``positions`` is ``[initial, after step 1, ...]`` (one list per timestep,
    one ``(row, col)`` per drone); ``coverages[i]`` is coverage after step i+1.
    """
    assert len(positions) == len(actions_list) + 1 == len(coverages) + 1
    # Canonical summary fields required by aeromarl.metrics
    # .compute_episode_metrics (total_open_cells=100 makes covered counts
    # equal coverage * 100, consistent with the per-step info coverage).
    total_open_cells = 100

    def _covered(coverage):
        return int(round(coverage * total_open_cells))

    transitions = []
    for index, actions in enumerate(actions_list):
        transitions.append(
            Transition(
                observations=[{"position": p} for p in positions[index]],
                actions=list(actions),
                rewards=[0.0] * len(actions),
                next_observations=[{"position": p} for p in positions[index + 1]],
                done=index == len(actions_list) - 1,
                info={
                    "coverage": coverages[index],
                    "covered_open_cells": _covered(coverages[index]),
                    "total_open_cells": total_open_cells,
                    "open_cell_observations": max(_covered(coverages[index]), 1),
                    "step_limit": step_budget,
                    "steps": index + 1,
                    "total_survivors": total_survivors,
                    "found_count": found_count if index == len(actions_list) - 1 else 0,
                    "collisions": collisions,
                },
            )
        )
    final_info = (
        dict(transitions[-1].info)
        if transitions
        else {
            "coverage": initial_coverage,
            "covered_open_cells": _covered(initial_coverage),
            "total_open_cells": total_open_cells,
            "open_cell_observations": max(_covered(initial_coverage), 1),
            "step_limit": step_budget,
            "steps": 0,
            "total_survivors": total_survivors,
            "found_count": found_count,
            "collisions": collisions,
        }
    )
    summary = dict(final_info)
    summary["steps"] = len(transitions)
    summary["total_rewards"] = [0.0] * len(positions[0])
    return EpisodeResult(
        seed=seed,
        initial_observations=[{"position": p} for p in positions[0]],
        initial_info={
            "coverage": initial_coverage,
            "covered_open_cells": int(round(initial_coverage * 100)),
            "total_open_cells": 100,
            "open_cell_observations": 0,
            "step_limit": step_budget,
            "total_survivors": total_survivors,
            "found_count": 0,
        },
        transitions=transitions,
        final_info=final_info,
        total_rewards=[0.0] * len(positions[0]),
        summary=summary,
    )


def conflict_episode():
    # Step 1: both drones target (0, 1) -> conflict, both blocked.
    # Step 2: drone 0 moves right successfully, drone 1 stays.
    # Step 3: drone 0 targets drone 1's start cell (occupied at start) while
    #         drone 1 moves right -> occupancy block, distinct targets.
    return make_episode(
        positions=[
            [(0, 0), (0, 2)],
            [(0, 0), (0, 2)],
            [(0, 1), (0, 2)],
            [(0, 1), (0, 3)],
        ],
        actions_list=[
            ["right", "left"],
            ["right", "stay"],
            ["right", "right"],
        ],
        coverages=[0.1, 0.2, 0.3],
        initial_coverage=0.05,
        total_survivors=2,
        found_count=1,
        step_budget=4,
        collisions=3,
    )


def test_stay_blocked_conflict_and_occupancy_distinction(diag):
    result = diag["diagnose_episode"](conflict_episode())

    assert result["drone_steps"] == 6
    assert result["stay_count"] == 1
    assert result["stay_fraction"] == pytest.approx(1 / 6)
    # Blocked: 2 in the conflict step + 1 occupancy block in step 3.
    assert result["blocked_move_attempt_count"] == 3
    assert result["blocked_move_attempt_fraction"] == pytest.approx(3 / 6)
    assert result["blocked_move_attempt_rate_among_non_stay"] == pytest.approx(3 / 5)
    # Stationary counts unchanged positions regardless of action: the 3
    # blocked moves plus drone 1's "stay" in step 2.
    assert result["stationary_drone_steps"] == 4
    assert result["stationary_fraction"] == pytest.approx(4 / 6)
    assert result["stationary_steps_any_drone"] == 3
    # Drone 1 is stationary in steps 1 and 2 (stay included).
    assert result["two_consecutive_stationary_drone_steps"] == 1
    assert result["same_target_conflict_events"] == 1
    assert result["same_target_conflict_steps"] == 1
    assert result["same_target_conflict_drone_steps"] == 2
    assert result["same_target_conflict_blocked_drone_steps"] == 2
    assert result["same_target_conflict_successful_drone_steps"] == 0
    assert result["two_step_reversal_count"] == 0
    assert result["remaining_survivors"] == 1
    assert result["completed"] is False
    assert result["excluded"] is True
    assert result["collisions"] == 3


def test_coverage_checkpoints_before_end_and_carry_forward(diag):
    result = diag["diagnose_episode"](conflict_episode())
    assert result["coverage_checkpoint_steps"] == {
        "25%": 1, "50%": 2, "75%": 3, "100%": 4,
    }
    # 100% checkpoint is past the early end: final coverage carried forward.
    assert result["coverage_at_budget_percent"] == {
        "25%": 0.1, "50%": 0.2, "75%": 0.3, "100%": 0.3,
    }


def test_same_target_conflict_subset_split_by_realized_outcome(diag):
    # Synthetic (non-env) outcome: one conflicting mover reaches the target.
    episode = make_episode(
        positions=[[(0, 0), (0, 2)], [(0, 1), (0, 2)]],
        actions_list=[["right", "left"]],
        coverages=[0.1],
        step_budget=4,
    )
    result = diag["diagnose_episode"](episode)
    assert result["same_target_conflict_events"] == 1
    assert result["same_target_conflict_drone_steps"] == 2
    assert result["same_target_conflict_successful_drone_steps"] == 1
    assert result["same_target_conflict_blocked_drone_steps"] == 1
    assert result["blocked_move_attempt_count"] == 1


def test_actual_two_step_reversals_and_consecutive_stationary(diag):
    episode = make_episode(
        positions=[[p] for p in [(1, 1), (1, 2), (1, 1), (1, 1), (1, 1)]],
        actions_list=[["right"], ["left"], ["up"], ["down"]],
        coverages=[0.1, 0.2, 0.2, 0.2],
        initial_coverage=0.0,
        step_budget=4,
    )
    result = diag["diagnose_episode"](episode)
    assert result["two_step_reversal_count"] == 1
    assert result["two_step_reversal_eligible_windows"] == 3
    assert result["two_step_reversal_fraction"] == pytest.approx(1 / 3)
    assert result["blocked_move_attempt_count"] == 2
    assert result["stationary_drone_steps"] == 2
    assert result["stationary_fraction"] == pytest.approx(2 / 4)
    assert result["two_consecutive_stationary_drone_steps"] == 1
    # A reversal requires actual movement both steps; the blocked "down"
    # after a blocked "up" adds no further reversal above.


def test_final_20_no_growth_fraction(diag):
    coverages = []
    for step in range(1, 26):
        if step <= 5:
            coverages.append(0.05 * step)
        elif step <= 15:
            coverages.append(0.25)
        else:
            coverages.append(0.25 + 0.01 * (step - 15))
    episode = make_episode(
        positions=[[(0, i)] for i in range(26)],
        actions_list=[["right"]] * 25,
        coverages=coverages,
        initial_coverage=0.0,
        step_budget=25,
        total_survivors=1,
        found_count=0,
    )
    result = diag["diagnose_episode"](episode)
    assert result["final_window_steps"] == 20
    assert result["final_20_no_coverage_growth_count"] == 10
    assert result["final_20_no_coverage_growth_fraction"] == pytest.approx(0.5)
    assert diag["final_window_no_growth_fraction"](episode) == pytest.approx(0.5)


def test_all_stay_episode_zero_survivors_found(diag):
    episode = make_episode(
        positions=[[(0, 0), (1, 1)], [(0, 0), (1, 1)], [(0, 0), (1, 1)]],
        actions_list=[["stay", "stay"], ["stay", "stay"]],
        coverages=[0.1, 0.1],
        initial_coverage=0.1,
        total_survivors=3,
        found_count=0,
        step_budget=2,
    )
    result = diag["diagnose_episode"](episode)
    assert result["stay_fraction"] == 1.0
    assert result["blocked_move_attempt_count"] == 0
    # Stays are stationary positions even though nothing was blocked.
    assert result["stationary_drone_steps"] == 4
    assert result["stationary_fraction"] == 1.0
    assert result["stationary_steps_any_drone"] == 2
    assert result["two_consecutive_stationary_drone_steps"] == 2
    assert result["two_step_reversal_count"] == 0
    assert result["final_20_no_coverage_growth_fraction"] == 1.0
    assert result["remaining_survivors"] == 3
    assert result["completed"] is False
    assert result["excluded"] is True


def test_zero_step_and_zero_survivor_edge_cases(diag):
    empty = make_episode(
        positions=[[(2, 2)]],
        actions_list=[],
        coverages=[],
        initial_coverage=0.2,
        total_survivors=2,
        found_count=0,
        step_budget=4,
    )
    result = diag["diagnose_episode"](empty)
    assert result["steps"] == 0
    assert result["drone_steps"] == 0
    assert result["stay_fraction"] == 0.0
    assert result["blocked_move_attempt_fraction"] == 0.0
    assert result["final_window_steps"] == 0
    assert result["final_20_no_coverage_growth_fraction"] == 0.0
    assert result["coverage_at_budget_percent"] == {
        "25%": 0.2, "50%": 0.2, "75%": 0.2, "100%": 0.2,
    }
    assert result["remaining_survivors"] == 2

    vacuous = make_episode(
        positions=[[(2, 2)]],
        actions_list=[],
        coverages=[],
        initial_coverage=0.0,
        total_survivors=0,
        found_count=0,
        step_budget=4,
    )
    vacuous_result = diag["diagnose_episode"](vacuous)
    assert vacuous_result["completed"] is True
    assert vacuous_result["excluded"] is False
    assert vacuous_result["remaining_survivors"] == 0


def test_early_completion_carries_final_coverage(diag):
    episode = make_episode(
        positions=[[(0, 0)], [(0, 1)], [(0, 2)]],
        actions_list=[["right"], ["right"]],
        coverages=[0.2, 0.4],
        initial_coverage=0.1,
        total_survivors=1,
        found_count=1,
        step_budget=8,
    )
    result = diag["diagnose_episode"](episode)
    assert result["completed"] is True
    assert result["coverage_checkpoint_steps"] == {
        "25%": 2, "50%": 4, "75%": 6, "100%": 8,
    }
    assert all(value == 0.4 for value in result["coverage_at_budget_percent"].values())


def test_coverage_falls_back_to_covered_over_total_open(diag):
    episode = conflict_episode()
    for index, transition in enumerate(episode.transitions):
        transition.info.pop("coverage")
        transition.info["covered_open_cells"] = (index + 1) * 10
        transition.info["total_open_cells"] = 100
    episode.initial_info.pop("coverage")
    episode.initial_info["covered_open_cells"] = 5
    episode.initial_info["total_open_cells"] = 100
    result = diag["diagnose_episode"](episode)
    assert result["coverage_at_budget_percent"]["75%"] == pytest.approx(0.3)
    assert result["final_coverage"] == pytest.approx(0.3)


def test_unknown_action_raises(diag):
    episode = make_episode(
        positions=[[(0, 0)], [(0, 1)]],
        actions_list=[["warp"]],
        coverages=[0.1],
        step_budget=4,
    )
    with pytest.raises(ValueError, match="unknown action"):
        diag["diagnose_episode"](episode)


def test_summarize_episodes_aggregation(diag):
    completed = make_episode(
        seed=5001,
        positions=[[(0, 0)], [(0, 1)]],
        actions_list=[["right"]],
        coverages=[0.5],
        initial_coverage=0.0,
        total_survivors=1,
        found_count=1,
        step_budget=4,
    )
    summary = diag["summarize_episodes"](
        [conflict_episode(), completed], preset="default", checkpoint="ckpt.pt"
    )
    assert summary["episode_count"] == 2
    assert summary["seeds"] == [5000, 5001]
    assert summary["completed_count"] == 1
    assert summary["excluded_episode_count"] == 1
    assert summary["completion_rate"] == pytest.approx(0.5)
    assert summary["remaining_survivors_total"] == 1
    assert summary["step_budget"] == 4
    assert summary["aggregate_mean"]["stay_fraction"] == pytest.approx((1 / 6 + 0.0) / 2)
    assert summary["coverage_at_budget_percent_mean"]["25%"] == pytest.approx(
        (0.1 + 0.5) / 2
    )
    assert summary["pooled"]["blocked_move_attempt_count"] == 3
    json.dumps(summary)  # must be JSON-serializable


def test_run_validation_diagnostics_with_injected_stay_policy(diag):
    payload = diag["run_validation_diagnostics"](
        preset="default",
        seeds=(5000,),
        policy=lambda observations: ["stay"] * len(observations),
    )
    assert payload["split"] == "validation"
    assert payload["seeds"] == [5000]
    per_seed = payload["per_seed"][0]
    assert per_seed["steps"] == 200  # default preset step budget
    assert per_seed["stay_fraction"] == 1.0
    assert per_seed["blocked_move_attempt_count"] == 0
    assert per_seed["stationary_fraction"] == 1.0


def test_blocked_move_is_both_blocked_and_stationary(diag):
    episode = make_episode(
        positions=[[(0, 0)], [(0, 0)]],
        actions_list=[["right"]],
        coverages=[0.1],
        step_budget=4,
    )
    result = diag["diagnose_episode"](episode)
    assert result["blocked_move_attempt_count"] == 1
    assert result["blocked_move_attempt_rate_among_non_stay"] == pytest.approx(1.0)
    assert result["stationary_drone_steps"] == 1
    assert result["stationary_fraction"] == 1.0
    assert result["stationary_steps_any_drone"] == 1


def test_successful_move_is_neither_blocked_nor_stationary(diag):
    episode = make_episode(
        positions=[[(0, 0)], [(0, 1)]],
        actions_list=[["right"]],
        coverages=[0.1],
        step_budget=4,
    )
    result = diag["diagnose_episode"](episode)
    assert result["blocked_move_attempt_count"] == 0
    assert result["stationary_drone_steps"] == 0
    assert result["stationary_fraction"] == 0.0
    assert result["stationary_steps_any_drone"] == 0
    assert result["two_consecutive_stationary_drone_steps"] == 0


def test_shared_destination_targeting_occupied_cell(diag):
    # Drones 0 and 1 both intend (0, 1), which drone 2 occupies at step
    # start and stays on: a shared intended destination (legacy
    # same_target_conflict_* fields), even though it is also an occupancy
    # block for both movers.
    episode = make_episode(
        positions=[
            [(0, 0), (0, 2), (0, 1)],
            [(0, 0), (0, 2), (0, 1)],
        ],
        actions_list=[["right", "left", "stay"]],
        coverages=[0.1],
        step_budget=4,
    )
    result = diag["diagnose_episode"](episode)
    assert result["same_target_conflict_events"] == 1
    assert result["same_target_conflict_steps"] == 1
    assert result["same_target_conflict_drone_steps"] == 2
    assert result["same_target_conflict_blocked_drone_steps"] == 2
    assert result["same_target_conflict_successful_drone_steps"] == 0
    assert result["blocked_move_attempt_count"] == 2
    # The staying third drone is stationary but not blocked/shared.
    assert result["stationary_drone_steps"] == 3


def test_canonical_metrics_supply_completion_coverage_and_collisions(diag):
    episode = conflict_episode()
    episode.summary["covered_open_cells"] = 45
    episode.summary["collisions"] = 7
    episode.summary["found_count"] = 2
    result = diag["diagnose_episode"](episode)
    # Derived via aeromarl.metrics.compute_episode_metrics(summary).
    assert result["final_coverage"] == pytest.approx(0.45)
    assert result["collisions"] == 7
    assert result["completed"] is True
    assert result["excluded"] is False
    assert result["found_survivors"] == 2
    assert result["remaining_survivors"] == 0
    # Coverage checkpoints remain derived from the per-step info series.
    assert result["coverage_at_budget_percent"]["75%"] == pytest.approx(0.3)


def test_missing_survivor_data_on_canonical_result_raises(diag):
    episode = make_episode(
        positions=[[(0, 0)], [(0, 1)]],
        actions_list=[["right"]],
        coverages=[0.1],
        step_budget=4,
    )
    episode.summary.pop("total_survivors")
    episode.summary.pop("found_count")
    with pytest.raises(ValueError, match="missing required metrics field"):
        diag["diagnose_episode"](episode)


def test_missing_survivor_data_on_noncanonical_episode_raises(diag):
    from types import SimpleNamespace

    episode = make_episode(
        positions=[[(0, 0)], [(0, 1)]],
        actions_list=[["right"]],
        coverages=[0.1],
        step_budget=4,
    )
    fake = SimpleNamespace(
        seed=episode.seed,
        initial_observations=episode.initial_observations,
        initial_info={},
        transitions=episode.transitions,
        final_info={},
        summary={},
    )
    with pytest.raises(ValueError, match="survivor data is missing"):
        diag["diagnose_episode"](fake)


def test_run_validation_diagnostics_refuses_non_validation_split(diag):
    with pytest.raises(ValueError, match="split='validation'"):
        diag["run_validation_diagnostics"](
            preset="default",
            split="test",
            seeds=(10000,),
            policy=lambda observations: ["stay"] * len(observations),
        )


def test_run_validation_diagnostics_refuses_non_validation_seeds(diag):
    with pytest.raises(ValueError, match="outside the 'validation' split"):
        diag["run_validation_diagnostics"](
            preset="default",
            seeds=(10000,),
            policy=lambda observations: ["stay"] * len(observations),
        )
    with pytest.raises(ValueError, match="outside the 'validation' split"):
        diag["run_validation_diagnostics"](
            preset="default",
            seeds=(5000, 10000),
            policy=lambda observations: ["stay"] * len(observations),
        )


def test_run_validation_diagnostics_validation_seed_subset_works(diag):
    payload = diag["run_validation_diagnostics"](
        preset="default",
        seeds=(5000, 5001),
        policy=lambda observations: ["stay"] * len(observations),
    )
    assert payload["split"] == "validation"
    assert payload["seeds"] == [5000, 5001]
    assert payload["episode_count"] == 2


def test_run_validation_diagnostics_rejects_mismatched_masking_variant(
    diag, tmp_path
):
    from aeromarl import CheckpointError
    from support import make_test_checkpoint

    checkpoint, _, _ = make_test_checkpoint(
        tmp_path, preset="default", legal_move_masking=True
    )

    with pytest.raises(CheckpointError, match="legal_move_masking"):
        diag["run_validation_diagnostics"](
            checkpoint,
            preset="default",
            seeds=(5000,),
            expected_legal_move_masking=False,
        )


def test_parser_defaults(diag):
    parser = diag["build_parser"]()
    args = parser.parse_args(["--checkpoint", "ckpt.pt"])
    assert args.preset == "default"
    assert args.device == "cpu"
    assert args.output is None
    assert args.legal_move_masking is None
    assert (
        parser.parse_args(
            ["--checkpoint", "ckpt.pt", "--legal-move-masking"]
        ).legal_move_masking
        is True
    )
    assert (
        parser.parse_args(
            ["--checkpoint", "ckpt.pt", "--no-legal-move-masking"]
        ).legal_move_masking
        is False
    )
    with pytest.raises(SystemExit):
        parser.parse_args([])


def test_main_prints_json_and_writes_output(tmp_path, capsys, diag):
    sentinel = {"episode_count": 30, "seeds": [5000]}
    diag["main"].__globals__["run_validation_diagnostics"] = lambda *a, **k: sentinel
    output = tmp_path / "nested" / "diag.json"
    assert diag["main"](["--checkpoint", "ckpt.pt", "--output", str(output)]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == sentinel
    assert json.loads(output.read_text(encoding="utf-8")) == sentinel
