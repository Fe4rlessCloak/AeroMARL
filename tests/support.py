"""Shared helpers for AeroMARL tests."""

import numpy as np

from aeromarl import AeroMARLEnv


class ScenarioEnv(AeroMARLEnv):
    """Environment that resets onto a fixed scenario unless overridden."""

    def __init__(self, config, scenario):
        super().__init__(config)
        self._scenario = scenario

    def reset(self, seed=None, scenario=None):
        return super().reset(
            seed=seed,
            scenario=scenario if scenario is not None else self._scenario,
        )


def open_map(size):
    return np.zeros((size, size), dtype=bool)
