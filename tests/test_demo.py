import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

from PIL import Image

from aeromarl.config import config_from_args

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "run_demo.py"

METRIC_LABELS = (
    "Survivor detection rate",
    "Exploration coverage",
    "Mission efficiency",
    "Redundant exploration",
    "Collision frequency",
)


def run_demo_cli(*args):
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


def test_demo_runs_small_scenario_writes_gif_and_prints_five_metrics(tmp_path: Path):
    output_path = tmp_path / "results" / "demo.gif"

    completed = run_demo_cli(
        "--size",
        "8",
        "--wall-density",
        "0.0",
        "--drones",
        "2",
        "--survivors",
        "1",
        "--sensor-radius",
        "1",
        "--steps",
        "4",
        "--seed",
        "5",
        "--output",
        str(output_path),
    )

    assert completed.returncode == 0, completed.stderr
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert output_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    with Image.open(output_path) as gif:
        assert 2 <= gif.n_frames <= 5
    for label in METRIC_LABELS:
        assert label in completed.stdout
    assert "seed 5" in completed.stdout
    assert "8x8 map" in completed.stdout
    assert "2 drones" in completed.stdout
    assert "step limit 4" in completed.stdout
    assert str(output_path) in completed.stdout

    metrics_path = output_path.with_suffix(".json")
    assert metrics_path.exists()
    assert str(metrics_path) in completed.stdout
    data = json.loads(metrics_path.read_text())
    assert data["seed"] == 5
    assert data["settings"]["size"] == 8
    assert data["settings"]["wall_density"] == 0.0
    assert data["settings"]["drones"] == 2
    assert data["settings"]["survivors"] == 1
    assert data["settings"]["sensor_radius"] == 1
    assert data["settings"]["step_limit"] == 4
    assert data["outcome"]["steps"] <= 4
    assert data["outcome"]["done"] is True
    metrics = data["metrics"]
    assert set(metrics) == {
        "survivor_detection_rate",
        "exploration_coverage",
        "mission_efficiency",
        "redundant_exploration",
        "collision_frequency",
    }
    assert 0.0 <= metrics["survivor_detection_rate"] <= 1.0
    assert 0.0 <= metrics["exploration_coverage"] <= 1.0
    assert metrics["mission_efficiency"] is None or metrics["mission_efficiency"] >= 0
    assert metrics["redundant_exploration"] >= 0.0
    assert metrics["collision_frequency"] >= 0
    # The printed lines agree with the persisted metrics.
    assert (
        f"Survivor detection rate: {metrics['survivor_detection_rate']:.3f}"
        in completed.stdout
    )
    assert (
        f"Exploration coverage: {metrics['exploration_coverage']:.3f}"
        in completed.stdout
    )
    assert (
        f"Redundant exploration: {metrics['redundant_exploration']:.3f}"
        in completed.stdout
    )
    assert (
        f"Collision frequency: {float(metrics['collision_frequency']):.3f}"
        in completed.stdout
    )


def test_demo_format_metrics_is_the_shared_metrics_formatter():
    from aeromarl.metrics import format_metrics

    module = runpy.run_path(str(SCRIPT), run_name="run_demo_format_test")
    assert module["format_metrics"] is format_metrics


def test_demo_metrics_json_is_strict_and_rejects_nan_constants(tmp_path: Path):
    output_path = tmp_path / "strict.gif"

    completed = run_demo_cli(
        "--size",
        "8",
        "--wall-density",
        "0.0",
        "--drones",
        "2",
        "--survivors",
        "1",
        "--sensor-radius",
        "1",
        "--steps",
        "4",
        "--seed",
        "5",
        "--output",
        str(output_path),
    )

    assert completed.returncode == 0, completed.stderr
    metrics_path = output_path.with_suffix(".json")
    raw = metrics_path.read_text()

    def reject_constant(token):
        raise AssertionError(f"non-standard JSON constant {token}")

    data = json.loads(raw, parse_constant=reject_constant)
    assert data["seed"] == 5
    assert "NaN" not in raw
    assert "Infinity" not in raw


def test_demo_cli_rejects_non_finite_settings_cleanly(tmp_path: Path):
    output_path = tmp_path / "bad.gif"

    completed = run_demo_cli(
        "--step-cost",
        "nan",
        "--output",
        str(output_path),
    )

    assert completed.returncode != 0
    assert "finite" in completed.stderr
    assert "Traceback" not in completed.stderr
    assert not output_path.exists()
    assert not output_path.with_suffix(".json").exists()


def test_demo_uses_default_seed_when_unspecified(tmp_path: Path):
    output_path = tmp_path / "demo_default_seed.gif"

    completed = run_demo_cli(
        "--size",
        "8",
        "--wall-density",
        "0.0",
        "--drones",
        "2",
        "--survivors",
        "1",
        "--sensor-radius",
        "1",
        "--steps",
        "2",
        "--output",
        str(output_path),
    )

    assert completed.returncode == 0, completed.stderr
    assert "seed 0" in completed.stdout
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    metrics_path = output_path.with_suffix(".json")
    assert metrics_path.exists()
    assert json.loads(metrics_path.read_text())["seed"] == 0


def test_demo_cli_overrides_yaml_config(tmp_path: Path):
    config_path = tmp_path / "custom.yaml"
    config_path.write_text("size: 10\nstep_limit: 40\ndrones: 2\n")
    module = runpy.run_path(str(SCRIPT), run_name="run_demo_test_module")
    parser = module["build_demo_parser"]()

    args = parser.parse_args(
        [
            "--config",
            str(config_path),
            "--size",
            "12",
            "--seed",
            "9",
            "--steps",
            "25",
            "--out",
            str(tmp_path / "out.gif"),
        ]
    )
    config = config_from_args(args)

    assert config.size == 12
    assert config.step_limit == 25
    assert config.seed == 9
    assert config.drones == 2
    assert args.output == tmp_path / "out.gif"


def test_demo_cli_frontier_path_overlay_defaults_on_and_can_be_disabled(tmp_path: Path):
    module = runpy.run_path(str(SCRIPT), run_name="run_demo_test_module")
    parser = module["build_demo_parser"]()

    default_args = parser.parse_args([])
    disabled_args = parser.parse_args(["--no-frontier-paths"])

    assert default_args.show_frontier_paths is True
    assert disabled_args.show_frontier_paths is False

    output_path = tmp_path / "no_overlay.gif"
    completed = run_demo_cli(
        "--size",
        "8",
        "--wall-density",
        "0.0",
        "--drones",
        "2",
        "--survivors",
        "1",
        "--sensor-radius",
        "1",
        "--steps",
        "3",
        "--seed",
        "5",
        "--no-frontier-paths",
        "--output",
        str(output_path),
    )

    assert completed.returncode == 0, completed.stderr
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert output_path.with_suffix(".json").exists()
