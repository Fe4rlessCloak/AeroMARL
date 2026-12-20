import math

import numpy as np
import pytest
import torch

from aeromarl import (
    AeroMARLEnv,
    EpisodeResult,
    Scenario,
    compute_episode_metrics,
    run_episode,
    summarize_episodes,
)
from aeromarl.adapter import TrainingEnvAdapter
from aeromarl.encoding import ActorEncoding, CriticEncoding
from aeromarl.policy import (
    ActionSample,
    action_names,
    action_log_probs_and_entropies,
    deterministic_actions,
    resolve_device,
    sample_actions,
)
from support import ScenarioEnv, make_test_policy, open_map

make_policy = make_test_policy


def test_sample_actions_returns_per_drone_log_probs_and_entropies():
    probabilities = torch.tensor([0.5, 0.3, 0.15, 0.04, 0.01])
    logits = torch.log(probabilities).reshape(1, 1, 5).expand(2, 3, 5).clone()
    generator = torch.Generator().manual_seed(11)

    sample = sample_actions(logits, generator=generator)

    assert isinstance(sample, ActionSample)
    assert sample.actions.shape == (2, 3)
    assert sample.actions.dtype == torch.long
    assert sample.log_probs.shape == (2, 3)
    assert sample.entropies.shape == (2, 3)
    assert torch.all((sample.actions >= 0) & (sample.actions < 5))

    expected_entropy = -sum(
        float(probability) * math.log(float(probability))
        for probability in probabilities
    )
    assert torch.allclose(
        sample.entropies,
        torch.full((2, 3), expected_entropy, dtype=torch.float32),
    )
    expected_log_probs = torch.log(
        probabilities[sample.actions.reshape(-1)]
    ).reshape(2, 3)
    assert torch.allclose(sample.log_probs, expected_log_probs)


def test_sample_actions_is_reproducible_for_same_generator_seed():
    logits = torch.zeros(4, 3, 5)
    first = sample_actions(logits, generator=torch.Generator().manual_seed(5))
    second = sample_actions(logits, generator=torch.Generator().manual_seed(5))
    shifted = sample_actions(logits, generator=torch.Generator().manual_seed(5))

    assert torch.equal(first.actions, second.actions)
    assert torch.equal(first.log_probs, second.log_probs)
    assert torch.equal(first.entropies, second.entropies)
    assert torch.equal(first.actions, shifted.actions)
    assert torch.allclose(
        first.entropies, torch.full((4, 3), math.log(5.0))
    )


def test_action_log_probs_and_entropies_match_hand_calculation():
    probabilities = torch.tensor([0.4, 0.25, 0.2, 0.1, 0.05])
    logits = torch.log(probabilities).reshape(1, 1, 5)
    actions = torch.tensor([[4]])

    log_probs, entropies = action_log_probs_and_entropies(logits, actions)

    assert torch.allclose(log_probs, torch.log(torch.tensor([[0.05]])))
    expected_entropy = -sum(
        float(probability) * math.log(float(probability))
        for probability in probabilities
    )
    assert torch.allclose(
        entropies,
        torch.tensor([[expected_entropy]], dtype=torch.float32),
    )


def test_entropy_and_gradients_are_finite_for_extreme_finite_logits():
    logits = torch.tensor([120.0, 0.0, 0.0, 0.0, 0.0], requires_grad=True)

    log_probs, entropies = action_log_probs_and_entropies(
        logits, torch.tensor(0)
    )

    assert torch.isfinite(log_probs).all()
    assert torch.isfinite(entropies).all()
    assert torch.allclose(entropies, torch.zeros(()), atol=1e-6)
    entropies.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    sample_logits = torch.tensor(
        [120.0, 0.0, 0.0, 0.0, 0.0], requires_grad=True
    )
    sample = sample_actions(
        sample_logits, generator=torch.Generator().manual_seed(3)
    )
    assert torch.isfinite(sample.entropies).all()
    sample.entropies.sum().backward()
    assert sample_logits.grad is not None
    assert torch.isfinite(sample_logits.grad).all()


def test_deterministic_actions_are_reproducible_argmax_with_ties():
    logits = torch.tensor(
        [
            [[0.0, 2.0, 2.0, 0.0, 1.0], [3.0, 0.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0, 0.0, 5.0], [1.0, 0.0, 4.0, 0.0, 0.0]],
        ]
    )

    first = deterministic_actions(logits)
    second = deterministic_actions(logits)

    assert torch.equal(first, torch.tensor([[1, 0], [4, 2]]))
    assert torch.equal(first, second)


def test_action_names_convert_indices_to_drone_action_names():
    names = action_names(torch.tensor([0, 1, 2, 3, 4]))
    assert names == ["up", "down", "left", "right", "stay"]
    with pytest.raises(ValueError):
        action_names(torch.tensor([5]))


def test_learned_policy_batch_apis_have_expected_shapes_and_are_differentiable():
    policy = make_policy()
    config = policy.env_config
    adapter = TrainingEnvAdapter(config, num_envs=2)
    batch = adapter.reset([1, 2])

    logits = policy.actor_logits(batch.actor)
    values = policy.critic_values(batch.critic)
    sample = policy.stochastic_actions(
        batch.actor, generator=torch.Generator().manual_seed(3)
    )
    greedy = policy.deterministic_action_indices(batch.actor)

    assert logits.shape == (2, 3, 5)
    assert values.shape == (2,)
    assert sample.actions.shape == (2, 3)
    assert sample.log_probs.shape == (2, 3)
    assert sample.entropies.shape == (2, 3)
    assert greedy.shape == (2, 3)
    assert torch.equal(
        policy.deterministic_action_indices(batch.actor), greedy
    )

    logits.sum().backward()
    assert policy.actor.action_head[0].weight.grad is not None


def test_learned_policy_callable_returns_legal_deterministic_actions():
    policy = make_policy()
    config = policy.env_config
    env = AeroMARLEnv(config)
    observations, _ = env.reset(seed=4)

    first = policy(observations)
    policy.reset()
    second = policy(observations)

    assert len(first) == config.drones
    assert all(isinstance(action, str) for action in first)
    assert first == second
    assert policy.current_step == 1


def test_learned_policy_tracks_step_progress_and_resets_between_episodes():
    policy = make_policy(step_limit=4)
    config = policy.env_config
    env = AeroMARLEnv(config)
    observations, _ = env.reset(seed=6)

    policy(observations)
    assert policy.current_step == 1
    observations, _, _, _ = env.step(["stay"] * config.drones)
    policy(observations)
    assert policy.current_step == 2
    policy(observations)
    assert policy.current_step == 3
    policy(observations)
    assert policy.current_step == 4
    # Reaching the step limit means the next call starts a fresh episode.
    policy(observations)
    assert policy.current_step == 1
    policy.reset()
    assert policy.current_step == 0

    # A memory regression also signals a fresh episode.
    other_scenario = Scenario(
        map=open_map(16),
        drone_starts=[(1, 1), (1, 2), (1, 3)],
        survivor_cells=[(14, 14), (14, 12), (12, 14)],
    )
    other_env = ScenarioEnv(config, other_scenario)
    other_observations, _ = other_env.reset(seed=9)
    policy(other_observations)
    assert policy.current_step == 1
    other_observations, _, _, _ = other_env.step(
        ["right"] * config.drones
    )
    policy(other_observations)
    assert policy.current_step == 2
    replay_observations, _ = ScenarioEnv(config, other_scenario).reset(seed=9)
    policy(replay_observations)
    assert policy.current_step == 1


def test_learned_policy_explicit_step_selection_does_not_advance_tracker():
    policy = make_policy()
    env = AeroMARLEnv(policy.env_config)
    observations, _ = env.reset(seed=4)

    first = policy.deterministic_actions_for_observations(
        observations, step=0
    )
    at_limit = policy.deterministic_actions_for_observations(
        observations, step=policy.env_config.step_limit
    )

    assert len(first) == len(observations)
    assert len(at_limit) == len(observations)
    assert policy.current_step == 0


def test_untrained_loaded_policy_runs_through_existing_runner_and_metrics():
    policy = make_policy(seed=8, step_limit=3, sensor_radius=1)
    env = ScenarioEnv(
        policy.env_config,
        Scenario(
            map=open_map(5),
            drone_starts=[(0, 0), (4, 4), (0, 4)],
            survivor_cells=[(2, 2)],
        ),
    )

    result = run_episode(env, policy, seed=7)

    assert isinstance(result, EpisodeResult)
    assert result.done
    for transition in result.transitions:
        assert len(transition.actions) == 3
        assert all(
            action in ("up", "down", "left", "right", "stay")
            for action in transition.actions
        )
    metrics = compute_episode_metrics(result)
    summary = summarize_episodes([result])
    assert summary.episode_count == 1
    assert 0.0 <= metrics.exploration_coverage <= 1.0


def test_runner_episodes_with_same_policy_are_reproducible():
    policy = make_policy(seed=9, step_limit=4, sensor_radius=1)
    env = ScenarioEnv(
        policy.env_config,
        Scenario(
            map=open_map(5),
            drone_starts=[(0, 0), (4, 4), (0, 4)],
            survivor_cells=[(2, 2)],
        ),
    )

    first = run_episode(env, policy, seed=3)
    second = run_episode(env, policy, seed=3)

    assert first == second
    assert policy.current_step == len(first.transitions) or (
        policy.current_step == policy.env_config.step_limit
    )


def test_resolve_device_returns_cpu_and_rejects_unavailable_or_unknown_devices(
    monkeypatch,
):
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")
    with pytest.raises(ValueError):
        resolve_device("not-a-device")
    with pytest.raises(ValueError):
        resolve_device("tpu")
    with pytest.raises(ValueError):
        resolve_device("")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        resolve_device("cuda")
    monkeypatch.setattr(
        torch.backends.mps, "is_available", lambda: False, raising=False
    )
    with pytest.raises(ValueError, match="MPS"):
        resolve_device("mps")


def test_learned_policy_can_transfer_requested_available_devices():
    policy = make_policy()
    batch = TrainingEnvAdapter(policy.env_config, num_envs=1).reset([0])
    expected = policy.deterministic_action_indices(batch.actor)

    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices.append("mps")
    for device in devices:
        policy.to(device)
        assert policy.device.type == torch.device(device).type
        assert all(
            parameter.device.type == torch.device(device).type
            for parameter in policy.actor.parameters()
        )
        assert torch.equal(
            policy.deterministic_action_indices(batch.actor).cpu(), expected
        )
