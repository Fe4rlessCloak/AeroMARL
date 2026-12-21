import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SUMMARY_SCRIPT = REPO_ROOT / "scripts" / "summarize_training_runs.py"

ARTIFACT_NAMES = (
    "checkpoint.pt",
    "learning_curves.png",
    "training_log.json",
    "updates.csv",
    "validation_metrics.csv",
)

METRIC_NAMES = (
    "collision_frequency",
    "exploration_coverage",
    "mission_efficiency",
    "redundant_exploration",
    "survivor_detection_rate",
)


def run_summary_cli(results_dir):
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    return subprocess.run(
        [sys.executable, str(SUMMARY_SCRIPT), "--results-dir", str(results_dir)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def validation_entry(number, environment_steps, metric_means, *, excluded=3):
    return {
        "validation": number,
        "environment_steps": environment_steps,
        "wall_clock_seconds": float(environment_steps) / 10.0,
        "seeds": [5000, 5001],
        "episode_count": 30,
        "excluded_episode_count": excluded,
        "metrics": {
            name: {"mean": metric_means[name], "std": 0.25}
            for name in METRIC_NAMES
        },
    }


def write_run(
    results_dir,
    preset,
    seed,
    *,
    selected_metrics,
    budget=300_000,
    device="cuda:0",
    code_commit="abc123",
    missing_artifacts=(),
    log_preset=None,
):
    run_dir = results_dir / f"train_{preset}_seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    initial_metrics = {
        name: 0.0 if name != "collision_frequency" else 10.0
        for name in METRIC_NAMES
    }
    initial_metrics["mission_efficiency"] = 5.0
    validations = [
        validation_entry(1, 0, initial_metrics, excluded=1),
        validation_entry(
            2, budget // 2, selected_metrics, excluded=7
        ),
    ]
    log = {
        "format": "aeromarl-training",
        "format_version": 1,
        "preset": log_preset if log_preset is not None else preset,
        "seed": seed,
        "device": device,
        "code_commit": code_commit,
        "environment_steps": budget,
        "total_environment_steps": budget,
        "wall_clock_seconds": 42.5,
        "config": {
            "preset": preset,
            "seed": seed,
            "total_environment_steps": budget,
        },
        "updates": [
            {"update": 1, "environment_steps": budget // 4},
            {"update": 2, "environment_steps": budget},
        ],
        "validations": validations,
        "best_validation": validations[1],
    }
    for name in ARTIFACT_NAMES:
        if name in missing_artifacts:
            continue
        path = run_dir / name
        if name == "training_log.json":
            path.write_text(json.dumps(log), encoding="utf-8")
        else:
            path.write_bytes(b"synthetic-artifact")
    return run_dir


def selected_metrics(**overrides):
    metrics = {
        "collision_frequency": 20.0,
        "exploration_coverage": 0.5,
        "mission_efficiency": 10.0,
        "redundant_exploration": 0.9,
        "survivor_detection_rate": 0.5,
    }
    metrics.update(overrides)
    return metrics


def test_summarize_training_runs_writes_summary_matching_recorded_schema(tmp_path):
    results_dir = tmp_path / "results"
    write_run(
        results_dir,
        "default",
        0,
        selected_metrics=selected_metrics(),
    )
    write_run(
        results_dir,
        "default",
        1,
        selected_metrics=selected_metrics(
            collision_frequency=40.0,
            exploration_coverage=0.7,
            mission_efficiency=20.0,
            survivor_detection_rate=0.7,
        ),
    )
    write_run(
        results_dir,
        "hard_large",
        0,
        selected_metrics=selected_metrics(mission_efficiency=None),
    )
    # Unrelated results areas are ignored.
    (results_dir / "final_evaluation").mkdir(parents=True)
    (results_dir / "final_evaluation" / "summary.json").write_text(
        "{}", encoding="utf-8"
    )
    (results_dir / "benchmark_training_runs").mkdir(parents=True)

    completed = run_summary_cli(results_dir)

    assert completed.returncode == 0, completed.stderr
    summary_path = results_dir / "training_runs_summary.json"
    assert summary_path.is_file()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))

    assert set(payload) == {
        "budget_environment_steps",
        "code_commit",
        "format",
        "format_version",
        "per_preset_aggregates",
        "presets",
        "results_root",
        "runs",
        "seeds",
        "verification_errors",
        "verification_passed",
        "verified_run_count",
    }
    assert payload["format"] == "aeromarl-training-runs-summary"
    assert payload["format_version"] == 1
    assert payload["budget_environment_steps"] == 300_000
    assert payload["code_commit"] == "abc123"
    assert payload["results_root"] == str(results_dir.resolve())
    assert payload["presets"] == ["default", "hard_large"]
    assert payload["seeds"] == [0, 1]
    assert payload["verification_errors"] == []
    assert payload["verification_passed"] is True
    assert payload["verified_run_count"] == 3

    assert [(run["preset"], run["seed"]) for run in payload["runs"]] == [
        ("default", 0),
        ("default", 1),
        ("hard_large", 0),
    ]
    first = payload["runs"][0]
    assert set(first) == {
        "artifacts",
        "budget_environment_steps",
        "checkpoint_path",
        "code_commit",
        "device",
        "environment_steps",
        "preset",
        "seed",
        "selected_environment_steps",
        "selected_validation_episode_count",
        "selected_validation_excluded_episode_count",
        "selected_validation_metrics",
        "selected_wall_clock_seconds",
        "update_count",
        "validation_count",
        "wall_clock_seconds",
    }
    run_dir = (results_dir / "train_default_seed_0").resolve()
    assert first["checkpoint_path"] == str(run_dir / "checkpoint.pt")
    assert first["artifacts"] == {
        name: str(run_dir / name) for name in ARTIFACT_NAMES
    }
    assert first["budget_environment_steps"] == 300_000
    assert first["environment_steps"] == 300_000
    assert first["selected_environment_steps"] == 150_000
    assert first["selected_validation_episode_count"] == 30
    assert first["selected_validation_excluded_episode_count"] == 7
    assert first["selected_validation_metrics"] == selected_metrics()
    assert first["selected_wall_clock_seconds"] == 15_000.0
    assert first["update_count"] == 2
    assert first["validation_count"] == 2
    assert first["wall_clock_seconds"] == 42.5

    assert payload["runs"][2]["selected_validation_metrics"][
        "mission_efficiency"
    ] is None

    aggregates = payload["per_preset_aggregates"]
    assert set(aggregates) == {"default", "hard_large"}
    assert aggregates["default"]["seeds"] == [0, 1]
    default_metrics = aggregates["default"][
        "selected_validation_metric_mean_std_across_seeds"
    ]
    # Population mean/std across seeds: 0.5 and 0.7 -> 0.6 +/- 0.1.
    assert default_metrics["survivor_detection_rate"]["count"] == 2
    assert default_metrics["survivor_detection_rate"]["mean"] == 0.6
    assert default_metrics["survivor_detection_rate"]["std"] == (
        0.09999999999999998
    )
    assert default_metrics["collision_frequency"] == {
        "count": 2,
        "mean": 30.0,
        "std": 10.0,
    }
    hard_large_metrics = aggregates["hard_large"][
        "selected_validation_metric_mean_std_across_seeds"
    ]
    assert hard_large_metrics["mission_efficiency"] == {
        "count": 0,
        "mean": None,
        "std": None,
    }
    assert hard_large_metrics["survivor_detection_rate"] == {
        "count": 1,
        "mean": 0.5,
        "std": 0.0,
    }


def test_summarize_training_runs_reports_missing_artifacts(tmp_path):
    results_dir = tmp_path / "results"
    write_run(
        results_dir,
        "default",
        0,
        selected_metrics=selected_metrics(),
        missing_artifacts=("checkpoint.pt",),
    )

    completed = run_summary_cli(results_dir)

    assert completed.returncode != 0
    payload = json.loads(
        (results_dir / "training_runs_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["verification_passed"] is False
    assert payload["verified_run_count"] == 0
    assert len(payload["runs"]) == 1
    assert any(
        "checkpoint.pt" in error for error in payload["verification_errors"]
    )


def test_summarize_training_runs_reports_no_runs_found(tmp_path):
    results_dir = tmp_path / "empty_results"
    results_dir.mkdir()

    completed = run_summary_cli(results_dir)

    assert completed.returncode != 0
    payload = json.loads(
        (results_dir / "training_runs_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert payload["runs"] == []
    assert payload["presets"] == []
    assert payload["seeds"] == []
    assert payload["per_preset_aggregates"] == {}
    assert payload["verification_passed"] is False
    assert payload["verified_run_count"] == 0
    assert any(
        "no training runs" in error
        for error in payload["verification_errors"]
    )
