import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aeromarl import Scenario, load_config, run_episode
from aeromarl.render import DRONE_COLORS, drone_colors, render_gif
from support import ScenarioEnv


def small_episode():
    scenario = Scenario(
        map=np.zeros((5, 5), dtype=bool),
        drone_starts=[(0, 0), (4, 4)],
        survivor_cells=[(1, 2), (3, 0)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 1, "step_limit": 2}), scenario
    )
    actions = iter([["right", "stay"], ["stay", "left"]])
    return run_episode(env, lambda observations: next(actions), seed=11)


def test_render_gif_writes_non_empty_animated_gif_in_results_folder(tmp_path: Path):
    result = small_episode()
    output_path = tmp_path / "results" / "playback.gif"

    returned_path = render_gif(result, output_path)

    assert returned_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert output_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    with Image.open(output_path) as gif:
        assert gif.n_frames == len(result.transitions) + 1


def test_drone_colors_are_distinct_beyond_the_base_palette():
    colors = drone_colors(14)

    assert tuple(colors[: len(DRONE_COLORS)]) == DRONE_COLORS
    assert len(colors) == 14
    assert len(set(colors)) == 14


def test_drone_colors_supports_twelve_drones():
    colors = drone_colors(12)

    assert len(colors) == 12
    assert len(set(colors)) == 12


def test_drone_colors_rejects_exhausted_palette_promptly():
    start = time.monotonic()

    with pytest.raises(ValueError, match="distinct drone colours"):
        drone_colors(987)

    assert time.monotonic() - start < 5.0


def test_render_gif_rejects_invalid_fps(tmp_path: Path):
    result = small_episode()

    for invalid_fps in (0, -1.0, float("nan"), float("inf")):
        output_path = tmp_path / "invalid_fps.gif"
        with pytest.raises(ValueError, match="fps"):
            render_gif(result, output_path, fps=invalid_fps)
        assert not output_path.exists()


def test_render_gif_supports_more_than_eight_drones(tmp_path: Path):
    starts = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4),
              (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]
    scenario = Scenario(
        map=np.zeros((5, 5), dtype=bool),
        drone_starts=starts,
        survivor_cells=[(4, 4)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 0, "step_limit": 1}), scenario
    )
    result = run_episode(
        env, lambda observations: ["stay"] * len(observations), seed=11
    )
    output_path = tmp_path / "many_drones.gif"

    returned_path = render_gif(result, output_path)

    assert returned_path == output_path
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    with Image.open(output_path) as gif:
        assert gif.n_frames == len(result.transitions) + 1


def test_render_gif_defaults_to_results_folder(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = small_episode()

    returned_path = render_gif(result)

    assert returned_path == Path("results") / f"playback_seed_{result.seed}.gif"
    assert returned_path.exists()
    assert returned_path.stat().st_size > 0
