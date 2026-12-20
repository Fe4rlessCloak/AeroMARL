import time
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes
from PIL import Image

import aeromarl.render as render_module
from aeromarl import BaselineExplorer, Scenario, load_config, run_episode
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


def baseline_episode(size=5, steps=2, seed=11):
    scenario = Scenario(
        map=np.zeros((size, size), dtype=bool),
        drone_starts=[(0, 0), (size - 1, size - 1)],
        survivor_cells=[(size - 1, 0)],
    )
    env = ScenarioEnv(
        load_config(overrides={"sensor_radius": 1, "step_limit": steps}),
        scenario,
    )
    return run_episode(env, BaselineExplorer(), seed=seed)


def test_render_gif_recalculates_frontier_paths_from_each_frames_observations(
    tmp_path: Path, monkeypatch
):
    result = baseline_episode()
    seen_observations = []

    def fake_planned_path(observation):
        seen_observations.append(observation)
        return []

    monkeypatch.setattr(
        render_module, "planned_frontier_path", fake_planned_path
    )
    output_path = tmp_path / "observed.gif"

    render_gif(result, output_path)

    expected_frame_observations = [
        result.initial_observations,
        *(transition.next_observations for transition in result.transitions),
    ]
    expected_blocks = [
        [id(observation) for observation in observations]
        for observations in expected_frame_observations
    ]
    expected = [observation_id for block in expected_blocks for observation_id in block]
    seen_ids = [id(observation) for observation in seen_observations]
    # Matplotlib's animation init draw may render frame 0 once before the
    # per-frame loop, so accept either exact order or a leading frame-0 draw.
    assert seen_ids in (expected, expected_blocks[0] + expected)
    assert len(expected_blocks) == len(result.transitions) + 1
    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_render_gif_draws_dashed_frontier_path_line_and_marker_only_for_real_paths(
    tmp_path: Path, monkeypatch
):
    result = baseline_episode(steps=1)
    frames = len(result.transitions) + 1
    drone_count = len(result.initial_observations)
    line_calls = []
    marker_calls = []
    original_plot = Axes.plot
    original_scatter = Axes.scatter

    def recording_plot(self, *args, **kwargs):
        line_calls.append((args, kwargs))
        return original_plot(self, *args, **kwargs)

    def recording_scatter(self, *args, **kwargs):
        if kwargs.get("marker") == "D":
            marker_calls.append((args, kwargs))
        return original_scatter(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", recording_plot)
    monkeypatch.setattr(Axes, "scatter", recording_scatter)

    monkeypatch.setattr(
        render_module,
        "planned_frontier_path",
        lambda observation: [],
    )
    render_gif(
        result,
        tmp_path / "no_frontier.gif",
        show_trails=False,
        show_frontier_paths=True,
    )
    assert line_calls == []
    assert marker_calls == []

    monkeypatch.setattr(
        render_module,
        "planned_frontier_path",
        lambda observation: [tuple(observation["position"])],
    )
    render_gif(
        result,
        tmp_path / "zero_length.gif",
        show_trails=False,
        show_frontier_paths=True,
    )
    assert line_calls == []
    assert marker_calls
    assert {kwargs["edgecolors"] for _, kwargs in marker_calls} == set(
        DRONE_COLORS[:drone_count]
    )
    marker_calls.clear()

    def move_left_path(observation):
        row, col = observation["position"]
        return [(row, col), (row, max(0, col - 1))]

    monkeypatch.setattr(
        render_module, "planned_frontier_path", move_left_path
    )
    render_gif(
        result,
        tmp_path / "with_paths.gif",
        show_trails=False,
        show_frontier_paths=True,
    )
    assert line_calls
    assert len(line_calls) % drone_count == 0
    assert len(line_calls) >= frames * drone_count
    for _, kwargs in line_calls:
        assert kwargs["linestyle"] == "--"
    assert {kwargs["color"] for _, kwargs in line_calls} == set(
        DRONE_COLORS[:drone_count]
    )
    assert {kwargs["edgecolors"] for _, kwargs in marker_calls} == set(
        DRONE_COLORS[:drone_count]
    )

    line_calls.clear()
    marker_calls.clear()
    render_gif(
        result,
        tmp_path / "paths_disabled.gif",
        show_trails=False,
        show_frontier_paths=False,
    )
    assert line_calls == []
    assert marker_calls == []


def test_render_gif_frontier_overlay_is_visible_and_toggleable(tmp_path: Path):
    result = baseline_episode()
    with_overlay = tmp_path / "with_overlay.gif"
    without_overlay = tmp_path / "without_overlay.gif"

    assert render_gif(result, with_overlay) == with_overlay
    assert (
        render_gif(result, without_overlay, show_frontier_paths=False)
        == without_overlay
    )

    for output_path in (with_overlay, without_overlay):
        assert output_path.exists()
        assert output_path.stat().st_size > 0
        assert output_path.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
        with Image.open(output_path) as gif:
            assert gif.n_frames == len(result.transitions) + 1

    def frame_rgb(gif, index):
        gif.seek(index)
        return np.asarray(gif.convert("RGB"))

    with Image.open(with_overlay) as overlay_gif, Image.open(
        without_overlay
    ) as plain_gif:
        frames_differ = any(
            not np.array_equal(
                frame_rgb(overlay_gif, index), frame_rgb(plain_gif, index)
            )
            for index in range(len(result.transitions) + 1)
        )
    assert frames_differ
