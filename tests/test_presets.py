import pytest

from aeromarl import (
    EVALUATION_PRESETS,
    PRESET_NAMES,
    SCENARIO_SEED_RANGES,
    SPLIT_NAMES,
    SeedRange,
    load_config,
    preset_config,
    seeds_for_split,
    split_seed_range,
    validate_scenario_seeds,
)


def test_three_fixed_evaluation_presets_match_the_agreed_spec():
    assert PRESET_NAMES == ("default", "hard_medium", "hard_large")
    assert set(EVALUATION_PRESETS) == set(PRESET_NAMES)

    expected = {
        "default": (16, 0.15, 3, 3, 3, 200),
        "hard_medium": (20, 0.15, 4, 5, 2, 100),
        "hard_large": (24, 0.20, 4, 6, 2, 150),
    }
    for name, (size, density, drones, survivors, radius, steps) in expected.items():
        config = preset_config(name)
        assert config == EVALUATION_PRESETS[name]
        assert config.size == size
        assert config.wall_density == pytest.approx(density)
        assert config.drones == drones
        assert config.survivors == survivors
        assert config.sensor_radius == radius
        assert config.step_limit == steps
        assert config.seed is None
        assert config.rewards.survivor == 10.0
        assert config.rewards.new_coverage == 0.1
        assert config.rewards.step == -0.01
        assert config.rewards.collision == -0.5

    # The default preset is directly comparable with the Part 1 YAML defaults.
    assert preset_config("default") == load_config()


def test_unknown_preset_is_rejected_clearly():
    with pytest.raises(ValueError, match="unknown evaluation preset"):
        preset_config("unknown")
    with pytest.raises(ValueError, match="unknown evaluation preset"):
        preset_config("")


def test_fixed_disjoint_scenario_seed_ranges_match_the_agreed_protocol():
    expected = {
        "training": (0, 999, 1000),
        "validation": (5000, 5029, 30),
        "test": (10000, 10099, 100),
    }
    assert SPLIT_NAMES == ("training", "validation", "test")
    assert set(SCENARIO_SEED_RANGES) == set(SPLIT_NAMES)

    ranges = []
    for name, (start, end, length) in expected.items():
        seed_range = split_seed_range(name)
        assert seed_range == SCENARIO_SEED_RANGES[name]
        assert isinstance(seed_range, SeedRange)
        assert (seed_range.start, seed_range.end) == (start, end)
        assert len(seed_range) == length
        assert seed_range.seeds == tuple(range(start, end + 1))
        assert start in seed_range
        assert end in seed_range
        assert start - 1 not in seed_range
        assert end + 1 not in seed_range
        ranges.append(seed_range)

    for index, left in enumerate(ranges):
        for right in ranges[index + 1 :]:
            assert set(left.seeds).isdisjoint(right.seeds)


def test_seeds_for_split_returns_deterministic_prefix_or_full_range():
    assert seeds_for_split("validation") == tuple(range(5000, 5030))
    assert seeds_for_split("test", count=3) == (10000, 10001, 10002)
    assert seeds_for_split("training", count=1) == (0,)

    with pytest.raises(ValueError):
        seeds_for_split("test", count=0)
    with pytest.raises(ValueError):
        seeds_for_split("test", count=101)
    with pytest.raises(ValueError):
        seeds_for_split("test", count=True)
    with pytest.raises(ValueError, match="unknown scenario split"):
        seeds_for_split("train")


def test_validate_scenario_seeds_enforces_the_requested_split_and_uniqueness():
    assert validate_scenario_seeds(
        "test", [10001, 10000]
    ) == (10000, 10001)
    assert validate_scenario_seeds("validation", (5000, 5029)) == (5000, 5029)
    assert validate_scenario_seeds("training", [0, 999]) == (0, 999)

    with pytest.raises(ValueError, match="outside"):
        validate_scenario_seeds("test", [9999])
    with pytest.raises(ValueError, match="outside"):
        validate_scenario_seeds("validation", [10000])
    with pytest.raises(ValueError, match="outside"):
        validate_scenario_seeds("training", [1000])
    with pytest.raises(ValueError, match="duplicate"):
        validate_scenario_seeds("test", [10000, 10000])
    with pytest.raises(ValueError):
        validate_scenario_seeds("test", [True])
    with pytest.raises(ValueError):
        validate_scenario_seeds("test", "10000")
    with pytest.raises(ValueError, match="unknown scenario split"):
        validate_scenario_seeds("unknown", [10000])
