import numpy as np
import pytest
import torch

from aeromarl import AeroMARLEnv, load_config
from aeromarl.adapter import (
    AdapterBatch,
    ActorBatch,
    CriticBatch,
    TrainingEnvAdapter,
)
from aeromarl.encoding import MAX_MAP_SIZE, MAX_SENSOR_WINDOW, ObservationEncoder
from support import make_test_config


def assert_observations_match(left, right):
    assert len(left) == len(right)
    for left_obs, right_obs in zip(left, right):
        assert left_obs["position"] == right_obs["position"]
        assert np.array_equal(left_obs["memory"], right_obs["memory"])
        assert np.array_equal(left_obs["sensor"], right_obs["sensor"])


def test_adapter_reset_and_step_match_direct_environment_outcomes():
    config = make_test_config()
    seeds = [4, 7]
    adapter = TrainingEnvAdapter(config, num_envs=2)
    direct = [AeroMARLEnv(config) for _ in seeds]

    reset_batch = adapter.reset(seeds)

    assert isinstance(reset_batch, AdapterBatch)
    assert isinstance(reset_batch.actor, ActorBatch)
    assert isinstance(reset_batch.critic, CriticBatch)
    assert reset_batch.actor.memory.shape == (
        2,
        3,
        3,
        MAX_MAP_SIZE,
        MAX_MAP_SIZE,
    )
    assert reset_batch.actor.sensor.shape == (
        2,
        3,
        4,
        MAX_SENSOR_WINDOW,
        MAX_SENSOR_WINDOW,
    )
    assert reset_batch.actor.position.shape == (2, 3, 2)
    assert reset_batch.actor.step_progress.shape == (2, 3)
    assert reset_batch.critic.grid.shape == (
        2,
        6,
        MAX_MAP_SIZE,
        MAX_MAP_SIZE,
    )
    assert reset_batch.critic.step_progress.shape == (2,)
    assert torch.equal(
        reset_batch.rewards, torch.zeros(2, dtype=torch.float32)
    )
    assert torch.equal(reset_batch.done, torch.zeros(2, dtype=torch.bool))
    assert torch.equal(
        reset_batch.terminated, torch.zeros(2, dtype=torch.bool)
    )
    assert torch.equal(reset_batch.truncated, torch.zeros(2, dtype=torch.bool))
    assert torch.equal(
        reset_batch.actor.step_progress, torch.zeros((2, 3), dtype=torch.float32)
    )
    assert torch.equal(
        reset_batch.critic.step_progress, torch.zeros(2, dtype=torch.float32)
    )

    encoder = ObservationEncoder(config)
    for index, seed in enumerate(seeds):
        direct_obs, direct_info = direct[index].reset(seed=seed)
        assert adapter.envs[index].seed == seed
        assert_observations_match(reset_batch.observations[index], direct_obs)
        assert np.array_equal(
            reset_batch.infos[index]["walls"], direct_info["walls"]
        )
        assert np.array_equal(
            reset_batch.infos[index]["covered"], direct_info["covered"]
        )
        expected_worker = [encoder.encode_actor(obs, step=0) for obs in direct_obs]
        for drone_index, encoded in enumerate(expected_worker):
            assert torch.equal(
                reset_batch.actor.memory[index, drone_index], encoded.memory
            )
            assert torch.equal(
                reset_batch.actor.sensor[index, drone_index], encoded.sensor
            )
            assert torch.equal(
                reset_batch.actor.position[index, drone_index], encoded.position
            )
            assert torch.equal(
                reset_batch.actor.step_progress[index, drone_index],
                encoded.step_progress,
            )
        expected_critic = encoder.encode_critic(direct_info)
        assert torch.equal(reset_batch.critic.grid[index], expected_critic.grid)

    actions = [
        ["up", "stay", "right"],
        ["left", "down", "stay"],
    ]
    step_batch = adapter.step(actions)

    for index, seed in enumerate(seeds):
        direct_next_obs, direct_rewards, direct_done, direct_info = direct[
            index
        ].step(actions[index])
        assert_observations_match(step_batch.observations[index], direct_next_obs)
        assert float(step_batch.rewards[index]) == pytest.approx(
            direct_rewards[0]
        )
        assert bool(step_batch.done[index]) == direct_done
        assert bool(step_batch.done[index]) == direct_info["done"]
        assert bool(step_batch.terminated[index]) is False
        assert bool(step_batch.truncated[index]) is False
        assert step_batch.infos[index]["steps"] == direct_info["steps"]
        assert step_batch.infos[index]["collisions"] == direct_info["collisions"]
        assert np.array_equal(
            step_batch.infos[index]["walls"], direct_info["walls"]
        )
        expected_worker = [
            encoder.encode_actor(obs, step=direct_info["steps"])
            for obs in direct_next_obs
        ]
        for drone_index, encoded in enumerate(expected_worker):
            assert torch.equal(
                step_batch.actor.memory[index, drone_index], encoded.memory
            )
            assert torch.equal(
                step_batch.actor.sensor[index, drone_index], encoded.sensor
            )
            assert torch.equal(
                step_batch.actor.position[index, drone_index], encoded.position
            )
            assert torch.equal(
                step_batch.actor.step_progress[index, drone_index],
                encoded.step_progress,
            )
        expected_critic = encoder.encode_critic(direct_info)
        assert torch.equal(step_batch.critic.grid[index], expected_critic.grid)
        assert torch.allclose(
            step_batch.critic.step_progress[index],
            torch.tensor(direct_info["steps"] / config.step_limit),
        )
        assert torch.allclose(
            step_batch.actor.step_progress[index],
            torch.full(
                (len(direct_next_obs),),
                direct_info["steps"] / config.step_limit,
            ),
        )


def test_adapter_seeded_rollouts_are_reproducible_and_independent():
    config = load_config(
        overrides={
            "size": 16,
            "drones": 2,
            "survivors": 2,
            "sensor_radius": 2,
            "step_limit": 4,
        }
    )
    seeds = [1, 2]
    first = TrainingEnvAdapter(config, num_envs=2)
    second = TrainingEnvAdapter(config, num_envs=2)

    first_batch = first.reset(seeds)
    second_batch = second.reset(seeds)

    assert not np.array_equal(first.envs[0].walls, first.envs[1].walls)
    for field in ("memory", "sensor", "position", "step_progress"):
        assert torch.equal(
            getattr(first_batch.actor, field),
            getattr(second_batch.actor, field),
        )
    assert torch.equal(first_batch.critic.grid, second_batch.critic.grid)
    assert torch.equal(
        first_batch.critic.step_progress, second_batch.critic.step_progress
    )

    actions = [["up", "down"], ["left", "stay"]]
    first_step = first.step(actions)
    second_step = second.step(actions)
    for field in ("memory", "sensor", "position", "step_progress"):
        assert torch.equal(
            getattr(first_step.actor, field), getattr(second_step.actor, field)
        )
    assert torch.equal(first_step.critic.grid, second_step.critic.grid)
    assert torch.equal(first_step.rewards, second_step.rewards)
    assert torch.equal(first_step.done, second_step.done)
    assert torch.equal(first_step.truncated, second_step.truncated)


def test_adapter_marks_step_limit_done_as_truncation():
    config = load_config(
        overrides={
            "size": 4,
            "wall_density": 0.0,
            "drones": 1,
            "survivors": 1,
            "sensor_radius": 0,
            "step_limit": 2,
        }
    )
    adapter = TrainingEnvAdapter(config, num_envs=1)
    direct = AeroMARLEnv(config)

    reset_batch = adapter.reset([5])
    direct.reset(seed=5)
    assert bool(reset_batch.done[0]) is False
    assert bool(reset_batch.truncated[0]) is False
    assert bool(reset_batch.terminated[0]) is False

    direct_obs, direct_rewards, direct_done, direct_info = direct.step(["stay"])
    first = adapter.step([["stay"]])
    assert bool(first.done[0]) == direct_done is False
    assert bool(first.truncated[0]) is False
    assert bool(first.terminated[0]) is False
    assert float(first.rewards[0]) == pytest.approx(direct_rewards[0])

    direct_obs, direct_rewards, direct_done, direct_info = direct.step(["stay"])
    second = adapter.step([["stay"]])
    assert direct_done is True
    assert direct_info["found_count"] < direct_info["total_survivors"]
    assert bool(second.done[0]) is True
    assert bool(second.truncated[0]) is True
    assert bool(second.terminated[0]) is False
    assert float(second.rewards[0]) == pytest.approx(direct_rewards[0])
    assert_observations_match(second.observations[0], direct_obs)


def test_adapter_marks_all_survivors_found_as_termination():
    config = load_config(
        overrides={
            "size": 4,
            "wall_density": 0.0,
            "drones": 1,
            "survivors": 1,
            "sensor_radius": 0,
            "step_limit": 10,
        }
    )
    adapter = TrainingEnvAdapter(config, num_envs=1)
    adapter.reset([0])
    env = adapter.envs[0]
    start = env.drone_positions[0]
    survivor = sorted(env.survivors)[0]

    current = start
    final_batch = None
    for _ in range(config.step_limit):
        row, col = current
        if row < survivor[0]:
            action = "down"
        elif row > survivor[0]:
            action = "up"
        elif col < survivor[1]:
            action = "right"
        elif col > survivor[1]:
            action = "left"
        else:
            action = "stay"
        final_batch = adapter.step([[action]])
        current = adapter.envs[0].drone_positions[0]
        if bool(final_batch.done[0]):
            break

    assert final_batch is not None
    assert current == survivor
    assert bool(final_batch.done[0]) is True
    assert bool(final_batch.terminated[0]) is True
    assert bool(final_batch.truncated[0]) is False
    assert final_batch.infos[0]["found_count"] == 1
    assert final_batch.infos[0]["found_survivors"] == [survivor]


def test_adapter_zero_survivor_reset_is_already_terminated():
    config = load_config(
        overrides={
            "size": 4,
            "wall_density": 0.0,
            "drones": 1,
            "survivors": 0,
            "sensor_radius": 0,
            "step_limit": 5,
        }
    )
    adapter = TrainingEnvAdapter(config, num_envs=1)

    batch = adapter.reset([3])

    assert bool(batch.done[0]) is True
    assert bool(batch.terminated[0]) is True
    assert bool(batch.truncated[0]) is False
    assert float(batch.rewards[0]) == 0.0
    assert torch.allclose(batch.actor.step_progress[0], torch.tensor([0.0]))
    assert torch.allclose(batch.critic.step_progress[0], torch.tensor(0.0))


@pytest.mark.parametrize("bad_actions", [[["up"]], [["up"], ["up"]], "up"])
def test_adapter_step_rejects_wrong_number_of_action_sets(bad_actions):
    config = load_config(
        overrides={
            "size": 4,
            "wall_density": 0.0,
            "drones": 2,
            "survivors": 1,
            "sensor_radius": 0,
            "step_limit": 5,
        }
    )
    adapter = TrainingEnvAdapter(config, num_envs=1)
    adapter.reset([0])

    with pytest.raises(ValueError):
        adapter.step(bad_actions)
    assert adapter.envs[0].steps == 0


def test_adapter_handles_independent_episode_endings_and_atomic_steps():
    config = load_config(
        overrides={
            "size": 5,
            "wall_density": 0.0,
            "drones": 2,
            "survivors": 1,
            "sensor_radius": 1,
            "step_limit": 5,
        }
    )
    adapter = TrainingEnvAdapter(config, num_envs=2)
    adapter.reset([1, 0])

    first = adapter.step([["up", "up"], ["up", "up"]])
    assert [bool(flag) for flag in first.done] == [False, True]
    assert [bool(flag) for flag in first.terminated] == [False, True]
    assert [env.steps for env in adapter.envs] == [1, 1]

    # Stepping an environment that already ended fails before any earlier
    # environment is advanced.
    with pytest.raises(RuntimeError, match="done"):
        adapter.step([["stay", "stay"], ["stay", "stay"]])
    assert [env.steps for env in adapter.envs] == [1, 1]

    # A finished environment can be skipped while the others keep stepping.
    continued = adapter.step([["stay", "stay"], None])
    assert [env.steps for env in adapter.envs] == [2, 1]
    assert bool(continued.done[0]) is False
    assert bool(continued.done[1]) is True
    assert torch.equal(continued.rewards[1], torch.tensor(0.0))

    # Resetting only the finished environment leaves the active one intact.
    reset_batch = adapter.reset([None, 2])
    assert [env.steps for env in adapter.envs] == [2, 0]
    assert [env.seed for env in adapter.envs] == [1, 2]
    assert bool(reset_batch.done[0]) is False
    assert bool(reset_batch.done[1]) is False
    assert torch.equal(reset_batch.actor.memory[0], continued.actor.memory[0])

    # reset_env updates one environment's seeded episode in the batched view.
    reset_one = adapter.reset_env(1, 3)
    assert adapter.envs[1].seed == 3
    assert adapter.envs[1].steps == 0
    assert adapter.envs[0].steps == 2
    assert bool(reset_one.done[0]) is False

    # An error while stepping a later environment rolls back earlier ones.
    real_step = adapter.envs[1].step

    def failing_step(actions):
        raise RuntimeError("simulated environment failure")

    adapter.envs[0].reset(seed=1)
    adapter.envs[1].reset(seed=0)
    env0_before = (
        list(adapter.envs[0].drone_positions),
        adapter.envs[0].covered.copy(),
        [memory.copy() for memory in adapter.envs[0].memories],
        adapter.envs[0].open_cell_observations,
        adapter.envs[0].seed,
    )
    adapter.envs[1].step = failing_step
    with pytest.raises(RuntimeError, match="simulated"):
        adapter.step([["stay", "stay"], ["stay", "stay"]])
    assert adapter.envs[0].steps == 0
    assert adapter.envs[1].steps == 0
    # Rollback restores the full env-owned snapshot, not just the clock.
    assert adapter.envs[0].drone_positions == env0_before[0]
    assert np.array_equal(adapter.envs[0].covered, env0_before[1])
    for memory, expected in zip(adapter.envs[0].memories, env0_before[2]):
        assert np.array_equal(memory, expected)
    assert (
        adapter.envs[0].open_cell_observations == env0_before[3]
    )
    assert adapter.envs[0].seed == env0_before[4]
    adapter.envs[1].step = real_step


def test_adapter_rejects_skipping_active_environment_without_advancing():
    config = load_config(
        overrides={
            "size": 4,
            "wall_density": 0.0,
            "drones": 2,
            "survivors": 1,
            "sensor_radius": 0,
            "step_limit": 5,
        }
    )
    adapter = TrainingEnvAdapter(config, num_envs=2)
    adapter.reset([0, 1])

    with pytest.raises(ValueError, match="active"):
        adapter.step([["stay", "stay"], None])
    assert [env.steps for env in adapter.envs] == [0, 0]


def test_batch_types_stack_and_concat_fields_addressably():
    actor_batches = [
        ActorBatch(
            memory=torch.zeros(1, 2, 3, 4, 4),
            sensor=torch.zeros(1, 2, 4, 7, 7),
            position=torch.zeros(1, 2, 2),
            step_progress=torch.zeros(1, 2),
        )
        for _ in range(2)
    ]
    critic_batches = [
        CriticBatch(
            grid=torch.zeros(1, 6, 4, 4),
            step_progress=torch.zeros(1),
        )
        for _ in range(2)
    ]

    stacked_actor = ActorBatch.stack(actor_batches)
    concat_actor = ActorBatch.concat(actor_batches)
    stacked_critic = CriticBatch.stack(critic_batches)
    concat_critic = CriticBatch.concat(critic_batches)

    assert stacked_actor.memory.shape == (2, 1, 2, 3, 4, 4)
    assert stacked_actor.sensor.shape == (2, 1, 2, 4, 7, 7)
    assert stacked_actor.position.shape == (2, 1, 2, 2)
    assert stacked_actor.step_progress.shape == (2, 1, 2)
    assert concat_actor.memory.shape == (2, 2, 3, 4, 4)
    assert stacked_critic.grid.shape == (2, 1, 6, 4, 4)
    assert stacked_critic.step_progress.shape == (2, 1)
    assert concat_critic.grid.shape == (2, 6, 4, 4)
    assert concat_critic.step_progress.shape == (2,)
