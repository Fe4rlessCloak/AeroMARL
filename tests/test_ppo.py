import math

import pytest
import torch

from aeromarl.adapter import ActorBatch, CriticBatch, TrainingEnvAdapter
from aeromarl.config import load_config
from aeromarl.networks import NetworkConfig
from aeromarl.policy import (
    LearnedPolicy,
    action_log_probs_and_entropies,
    action_names,
)
from aeromarl.ppo import (
    _normalize_advantages,
    PPOConfig,
    broadcast_advantages,
    clipped_surrogate_loss,
    compute_gae,
    compute_ppo_loss,
    entropy_bonus,
    make_ppo_optimizer,
    ppo_update_step,
    value_loss,
)


def test_gae_matches_hand_checked_terminal_episode():
    # discount=0.5, gae_lambda=0.5.
    # t=2 terminal: delta=3 + 0.5*0 - 0.1 = 2.9; A2=2.9
    # t=1: delta=2 + 0.5*0.1 - 0.25 = 1.8; A1=1.8 + 0.25*2.9 = 2.525
    # t=0: delta=1 + 0.5*0.25 - 0.5 = 0.625; A0=0.625 + 0.25*2.525 = 1.25625
    rewards = torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([0.5, 0.25, 0.1])
    next_values = torch.tensor([0.25, 0.1, 99.0])
    terminated = torch.tensor([False, False, True])

    result = compute_gae(
        rewards,
        values,
        next_values,
        terminated=terminated,
        discount=0.5,
        gae_lambda=0.5,
    )

    assert torch.allclose(
        result.advantages,
        torch.tensor([1.25625, 2.525, 2.9]),
    )
    assert torch.allclose(
        result.returns,
        torch.tensor([1.75625, 2.775, 3.0]),
    )


def test_gae_bootstraps_from_critic_value_at_step_limit_truncation():
    # Same as the terminal example except t=2 is truncated with V(next)=4.0.
    # t=2: delta=3 + 0.5*4.0 - 0.1 = 4.9; A2=4.9
    # t=1: delta=1.8; A1=1.8 + 0.25*4.9 = 3.025
    # t=0: delta=0.625; A0=0.625 + 0.25*3.025 = 1.38125
    rewards = torch.tensor([1.0, 2.0, 3.0])
    values = torch.tensor([0.5, 0.25, 0.1])
    next_values = torch.tensor([0.25, 0.1, 4.0])
    truncated = torch.tensor([False, False, True])

    result = compute_gae(
        rewards,
        values,
        next_values,
        truncated=truncated,
        discount=0.5,
        gae_lambda=0.5,
    )

    assert torch.allclose(
        result.advantages,
        torch.tensor([1.38125, 3.025, 4.9]),
    )
    assert torch.allclose(
        result.returns,
        torch.tensor([1.88125, 3.275, 5.0]),
    )


def test_gae_cuts_continuation_at_batched_episode_boundaries():
    # discount=1, lambda=1, values/next_values=0.
    # Env B step 0 is truncated, so its advantage must not include the next
    # step's reward from the next episode (which would give 110 otherwise).
    rewards = torch.tensor([[1.0, 10.0], [2.0, 100.0]])
    values = torch.zeros_like(rewards)
    next_values = torch.zeros_like(rewards)
    truncated = torch.tensor([[False, True], [False, False]])

    result = compute_gae(
        rewards,
        values,
        next_values,
        truncated=truncated,
        discount=1.0,
        gae_lambda=1.0,
    )

    assert torch.allclose(
        result.advantages,
        torch.tensor([[3.0, 10.0], [2.0, 100.0]]),
    )
    assert torch.allclose(result.returns, result.advantages)


def test_shared_advantages_broadcast_to_all_drones():
    advantages = torch.tensor([[1.5, -2.0], [0.25, 0.75]])

    broadcast = broadcast_advantages(advantages, 3)

    assert broadcast.shape == (2, 2, 3)
    for drone in range(3):
        assert torch.equal(broadcast[..., drone], advantages)
    result = compute_gae(
        torch.zeros(2, 2),
        torch.zeros(2, 2),
        torch.zeros(2, 2),
    )
    assert torch.equal(result.broadcast_advantages(3), torch.zeros(2, 2, 3))


def test_clipped_surrogate_loss_matches_hand_checked_values():
    # ratio=[1.5, 0.5], advantages=[1.0, -2.0], clip_range=0.2:
    # row 0: min(1.5, 1.2)*1 = 1.2 -> loss -1.2
    # row 1: min(0.5*-2, 0.8*-2) = -1.6 -> loss +1.6
    # mean = (-1.2 + 1.6) / 2 = 0.2
    old_log_probs = torch.zeros(2, 1)
    new_log_probs = torch.log(torch.tensor([[1.5], [0.5]]))
    advantages = torch.tensor([[1.0], [-2.0]])

    loss = clipped_surrogate_loss(
        new_log_probs, old_log_probs, advantages, clip_range=0.2
    )

    assert torch.allclose(loss, torch.tensor(0.2))


def test_value_loss_and_entropy_bonus_match_hand_checked_values():
    values = torch.tensor([1.0, 2.0])
    returns = torch.tensor([2.0, 0.0])
    # squared errors [1, 4], mean = 2.5
    assert torch.allclose(value_loss(values, returns), torch.tensor(2.5))

    entropies = torch.tensor([[0.5, 1.5], [1.0, 2.0]])
    # sum 5.0 over 4 per-drone entries = 1.25
    assert torch.allclose(entropy_bonus(entropies), torch.tensor(1.25))


def test_compute_ppo_loss_combines_actor_value_and_entropy_terms():
    old_log_probs = torch.zeros(2, 1)
    new_log_probs = torch.log(torch.tensor([[1.5], [0.5]]))
    advantages = torch.tensor([[1.0], [-2.0]])
    values = torch.tensor([1.0, 2.0])
    returns = torch.tensor([2.0, 0.0])
    entropies = torch.tensor([[0.5, 1.5], [1.0, 2.0]])

    losses = compute_ppo_loss(
        new_log_probs,
        old_log_probs,
        advantages,
        values,
        returns,
        entropies,
        clip_range=0.2,
        entropy_coef=0.1,
        value_coef=0.5,
    )

    # actor=0.2, value=2.5, entropy=1.25
    # total = 0.2 + 0.5*2.5 - 0.1*1.25 = 1.325
    assert torch.allclose(losses.actor_loss, torch.tensor(0.2))
    assert torch.allclose(losses.value_loss, torch.tensor(2.5))
    assert torch.allclose(losses.entropy_bonus, torch.tensor(1.25))
    assert torch.allclose(losses.total_loss, torch.tensor(1.325))


def test_ppo_config_exposes_configurable_defaults_and_round_trips():
    default = PPOConfig()
    assert default.discount == 0.99
    assert default.gae_lambda == 0.95
    assert default.clip_range == 0.2
    assert default.epochs == 4
    assert default.minibatches == 4
    assert default.entropy_coef == 0.01
    assert default.value_coef == 0.5
    assert default.learning_rate == pytest.approx(3e-4)
    assert default.max_grad_norm == 0.5
    assert default.normalize_advantages is False
    assert default.separate_grad_clipping is False

    custom = PPOConfig(
        discount=0.9,
        gae_lambda=0.8,
        clip_range=0.15,
        epochs=2,
        minibatches=3,
        entropy_coef=0.05,
        value_coef=0.7,
        learning_rate=1e-3,
        max_grad_norm=1.0,
    )
    assert PPOConfig.from_dict(custom.to_dict()) == custom


@pytest.mark.parametrize(
    "overrides",
    [
        {"discount": -0.1},
        {"discount": 1.1},
        {"gae_lambda": 1.1},
        {"clip_range": -0.2},
        {"epochs": 0},
        {"epochs": 1.5},
        {"epochs": True},
        {"minibatches": 0},
        {"entropy_coef": -0.1},
        {"value_coef": -0.1},
        {"learning_rate": 0.0},
        {"max_grad_norm": 0.0},
        {"normalize_advantages": 1},
        {"normalize_advantages": "yes"},
        {"separate_grad_clipping": 0},
        {"separate_grad_clipping": "no"},
    ],
)
def test_ppo_config_rejects_invalid_hyperparameters(overrides):
    with pytest.raises(ValueError):
        PPOConfig(**overrides)


def make_small_policy(
    seed=0, *, legal_move_masking=False, sensor_radius=0, wall_density=0.0
):
    env_config = load_config(
        overrides={
            "size": 4,
            "wall_density": wall_density,
            "drones": 2,
            "survivors": 1,
            "sensor_radius": sensor_radius,
            "step_limit": 3,
        }
    )
    network_config = NetworkConfig(
        actor_conv_channels=(4, 4),
        sensor_conv_channels=(4, 4),
        critic_conv_channels=(4, 4),
        actor_hidden_dim=8,
        critic_hidden_dim=8,
    )
    torch.manual_seed(seed)
    return LearnedPolicy(
        env_config=env_config,
        network_config=network_config,
        device="cpu",
        legal_move_masking=legal_move_masking,
    )


def collect_rollout(policy, *, steps=2, seed=0, discount=0.99, gae_lambda=0.95):
    adapter = TrainingEnvAdapter(policy.env_config, num_envs=1)
    batch = adapter.reset([seed])
    generator = torch.Generator().manual_seed(seed + 100)
    actor_batches = []
    critic_batches = []
    actions = []
    old_log_probs = []
    rewards = []
    values = []
    next_values = []
    terminated = []
    truncated = []
    for _ in range(steps):
        actor_batches.append(batch.actor)
        critic_batches.append(batch.critic)
        with torch.no_grad():
            sample = policy.stochastic_actions(
                batch.actor, generator=generator
            )
            current_values = policy.critic_values(batch.critic)
        actions.append(sample.actions)
        old_log_probs.append(sample.log_probs)
        values.append(current_values)
        action_sets = [action_names(row) for row in sample.actions]
        batch = adapter.step(action_sets)
        rewards.append(batch.rewards)
        terminated.append(batch.terminated)
        truncated.append(batch.truncated)
        with torch.no_grad():
            next_values.append(policy.critic_values(batch.critic))
    rollout_actor = ActorBatch(
        memory=torch.stack([item.memory for item in actor_batches]),
        sensor=torch.stack([item.sensor for item in actor_batches]),
        position=torch.stack([item.position for item in actor_batches]),
        step_progress=torch.stack(
            [item.step_progress for item in actor_batches]
        ),
    )
    rollout_critic = CriticBatch(
        grid=torch.stack([item.grid for item in critic_batches]),
        step_progress=torch.stack(
            [item.step_progress for item in critic_batches]
        ),
    )
    gae = compute_gae(
        torch.stack(rewards),
        torch.stack(values),
        torch.stack(next_values),
        terminated=torch.stack(terminated),
        truncated=torch.stack(truncated),
        discount=discount,
        gae_lambda=gae_lambda,
    )
    return {
        "actor": rollout_actor,
        "critic": rollout_critic,
        "actions": torch.stack(actions),
        "old_log_probs": torch.stack(old_log_probs),
        "advantages": gae.advantages,
        "returns": gae.returns,
    }


def snapshot(policy):
    return {
        "actor": {
            name: tensor.detach().clone()
            for name, tensor in policy.actor.state_dict().items()
        },
        "critic": {
            name: tensor.detach().clone()
            for name, tensor in policy.critic.state_dict().items()
        },
    }


def assert_snapshots_equal(left, right):
    for module in ("actor", "critic"):
        assert left[module].keys() == right[module].keys()
        for name in left[module]:
            assert torch.equal(left[module][name], right[module][name])


def test_ppo_update_step_changes_parameters_with_finite_losses_and_gradients():
    policy = make_small_policy(seed=0)
    rollout = collect_rollout(policy, steps=2, seed=0)
    before = snapshot(policy)
    config = PPOConfig(
        discount=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        epochs=2,
        minibatches=2,
        entropy_coef=0.01,
        value_coef=0.5,
        learning_rate=1e-3,
        max_grad_norm=0.5,
    )

    result = ppo_update_step(policy, **rollout, config=config, seed=123)

    assert result.epochs == 2
    assert result.minibatches == 2
    assert result.minibatch_updates == 4
    assert result.samples == 2
    for value in (
        result.actor_loss,
        result.value_loss,
        result.entropy_bonus,
        result.total_loss,
        result.grad_norm,
    ):
        assert math.isfinite(value)
    assert result.grad_norm > 0.0
    after = snapshot(policy)
    changed = any(
        not torch.equal(before[module][name], after[module][name])
        for module in ("actor", "critic")
        for name in before[module]
    )
    assert changed
    for parameter in list(policy.actor.parameters()) + list(
        policy.critic.parameters()
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_ppo_update_step_is_reproducible_for_same_seed():
    config = PPOConfig(
        epochs=2,
        minibatches=2,
        learning_rate=1e-3,
        max_grad_norm=0.5,
    )
    policy_a = make_small_policy(seed=11)
    rollout = collect_rollout(policy_a, steps=2, seed=1)
    policy_b = make_small_policy(seed=11)

    result_a = ppo_update_step(policy_a, **rollout, config=config, seed=42)
    result_b = ppo_update_step(policy_b, **rollout, config=config, seed=42)

    assert result_a == result_b
    assert_snapshots_equal(snapshot(policy_a), snapshot(policy_b))


def test_ppo_update_broadcasts_shared_advantages_across_drones():
    config = PPOConfig(
        epochs=2,
        minibatches=2,
        learning_rate=1e-3,
        max_grad_norm=0.5,
    )
    shared_policy = make_small_policy(seed=5)
    rollout = collect_rollout(shared_policy, steps=2, seed=2)
    broadcast_policy = make_small_policy(seed=5)
    broadcast_rollout = dict(rollout)
    broadcast_rollout["advantages"] = broadcast_advantages(
        rollout["advantages"], 2
    )

    shared_result = ppo_update_step(
        shared_policy, **rollout, config=config, seed=7
    )
    broadcast_result = ppo_update_step(
        broadcast_policy, **broadcast_rollout, config=config, seed=7
    )

    assert shared_result == broadcast_result
    assert_snapshots_equal(snapshot(shared_policy), snapshot(broadcast_policy))


def test_ppo_update_clips_gradients_to_configured_norm():
    policy = make_small_policy(seed=3)
    rollout = collect_rollout(policy, steps=2, seed=4)
    config = PPOConfig(
        epochs=1,
        minibatches=2,
        learning_rate=1e-3,
        max_grad_norm=0.01,
    )

    result = ppo_update_step(policy, **rollout, config=config, seed=9)

    parameters = list(policy.actor.parameters()) + list(
        policy.critic.parameters()
    )
    total_norm = torch.sqrt(
        sum(
            parameter.grad.detach().pow(2).sum()
            for parameter in parameters
        )
    )
    assert float(total_norm) <= config.max_grad_norm + 1e-5
    assert result.grad_norm > config.max_grad_norm


def test_ppo_optimizer_uses_configured_learning_rate_and_learning_rate_changes_steps():
    policy = make_small_policy(seed=6)
    config = PPOConfig(learning_rate=2e-4, epochs=1, minibatches=1)
    optimizer = make_ppo_optimizer(policy, config)
    assert all(
        group["lr"] == pytest.approx(2e-4)
        for group in optimizer.param_groups
    )

    rollout = collect_rollout(policy, steps=2, seed=3)
    slow_policy = make_small_policy(seed=6)
    fast_policy = make_small_policy(seed=6)
    slow_before = snapshot(slow_policy)
    fast_before = snapshot(fast_policy)
    ppo_update_step(
        slow_policy,
        **rollout,
        config=PPOConfig(epochs=1, minibatches=1, learning_rate=1e-5),
        seed=1,
    )
    ppo_update_step(
        fast_policy,
        **rollout,
        config=PPOConfig(epochs=1, minibatches=1, learning_rate=1e-2),
        seed=1,
    )
    slow_after = snapshot(slow_policy)
    fast_after = snapshot(fast_policy)
    slow_change = max(
        float((slow_after[module][name] - slow_before[module][name]).abs().max())
        for module in ("actor", "critic")
        for name in slow_before[module]
    )
    fast_change = max(
        float((fast_after[module][name] - fast_before[module][name]).abs().max())
        for module in ("actor", "critic")
        for name in fast_before[module]
    )
    assert 0.0 < slow_change < fast_change


def _network_grad_norm(parameters):
    return float(
        torch.sqrt(
            sum(
                parameter.grad.detach().pow(2).sum()
                for parameter in parameters
                if parameter.grad is not None
            )
        )
    )


def test_ppo_diagnostics_finite_deterministic_and_zero_for_identical_ratios():
    # epochs=1/minibatches=1: the sole minibatch is evaluated before any
    # step, so ratios are exactly 1 (old log-probs were recorded under the
    # unchanged policy during rollout collection).
    config = PPOConfig(epochs=1, minibatches=1, learning_rate=1e-3)
    first_policy = make_small_policy(seed=8)
    rollout = collect_rollout(first_policy, steps=3, seed=6)
    second_policy = make_small_policy(seed=8)

    first = ppo_update_step(first_policy, **rollout, config=config, seed=3)
    second = ppo_update_step(second_policy, **rollout, config=config, seed=3)

    assert first == second
    for value in (
        first.actor_grad_norm,
        first.critic_grad_norm,
        first.approx_kl,
        first.clip_fraction,
    ):
        assert math.isfinite(value)
    assert first.actor_grad_norm > 0.0
    assert first.critic_grad_norm > 0.0
    assert first.approx_kl == pytest.approx(0.0, abs=1e-6)
    assert first.clip_fraction == pytest.approx(0.0, abs=1e-6)
    # Legacy combined pre-clip norm decomposes into its components.
    assert first.grad_norm == pytest.approx(
        math.sqrt(first.actor_grad_norm**2 + first.critic_grad_norm**2),
        rel=1e-3,
    )


def test_ppo_update_separate_clipping_bounds_each_network():
    policy = make_small_policy(seed=3)
    rollout = collect_rollout(policy, steps=2, seed=4)
    config = PPOConfig(
        epochs=1,
        minibatches=2,
        learning_rate=1e-3,
        max_grad_norm=0.01,
        separate_grad_clipping=True,
    )

    result = ppo_update_step(policy, **rollout, config=config, seed=9)

    assert _network_grad_norm(list(policy.actor.parameters())) <= 0.01 + 1e-5
    assert _network_grad_norm(list(policy.critic.parameters())) <= 0.01 + 1e-5
    for value in (
        result.actor_grad_norm,
        result.critic_grad_norm,
        result.approx_kl,
        result.clip_fraction,
    ):
        assert math.isfinite(value)
    assert result.actor_grad_norm > 0.0
    assert result.critic_grad_norm > 0.0


def test_normalized_advantages_match_manual_normalization_and_keep_targets():
    collector = make_small_policy(seed=5)
    rollout = collect_rollout(collector, steps=3, seed=2)
    raw = rollout["advantages"].clone()
    # Reference formula: population normalization in float64, cast back.
    raw64 = raw.detach().to(torch.float64)
    manual = ((raw64 - raw64.mean()) / raw64.std(correction=0)).to(raw.dtype)
    assert float(manual.var(correction=0)) == pytest.approx(1.0)
    manual_rollout = dict(rollout, advantages=manual)

    normalized_policy = make_small_policy(seed=5)
    manual_policy = make_small_policy(seed=5)
    normalized = ppo_update_step(
        normalized_policy,
        **rollout,
        config=PPOConfig(
            epochs=2,
            minibatches=2,
            learning_rate=1e-3,
            normalize_advantages=True,
        ),
        seed=7,
    )
    expected = ppo_update_step(
        manual_policy,
        **manual_rollout,
        config=PPOConfig(
            epochs=2, minibatches=2, learning_rate=1e-3
        ),
        seed=7,
    )

    # Identical results prove the flag normalizes exactly once with the
    # manual population formula and leaves raw returns (critic targets)
    # untouched: value_loss depends only on returns/values.
    assert normalized == expected
    assert_snapshots_equal(
        snapshot(normalized_policy), snapshot(manual_policy)
    )


def test_normalized_advantages_identical_across_drones_for_both_input_forms():
    config = PPOConfig(
        epochs=2,
        minibatches=2,
        learning_rate=1e-3,
        normalize_advantages=True,
    )
    shared_policy = make_small_policy(seed=5)
    rollout = collect_rollout(shared_policy, steps=3, seed=2)
    broadcast_policy = make_small_policy(seed=5)
    broadcast_rollout = dict(
        rollout,
        advantages=broadcast_advantages(rollout["advantages"], 2),
    )

    shared_result = ppo_update_step(
        shared_policy, **rollout, config=config, seed=7
    )
    broadcast_result = ppo_update_step(
        broadcast_policy, **broadcast_rollout, config=config, seed=7
    )

    assert shared_result == broadcast_result
    assert_snapshots_equal(
        snapshot(shared_policy), snapshot(broadcast_policy)
    )


def test_normalized_constant_and_singleton_advantages_are_finite():
    collector = make_small_policy(seed=5)
    rollout = collect_rollout(collector, steps=3, seed=2)
    constant_rollout = dict(
        rollout,
        advantages=torch.full_like(rollout["advantages"], 2.5),
    )
    zero_policy = make_small_policy(seed=5)
    constant_policy = make_small_policy(seed=5)
    zero_rollout = dict(
        constant_rollout,
        advantages=torch.zeros_like(rollout["advantages"]),
    )
    zero_result = ppo_update_step(
        zero_policy,
        **zero_rollout,
        config=PPOConfig(epochs=1, minibatches=1, learning_rate=1e-3),
        seed=11,
    )
    constant_result = ppo_update_step(
        constant_policy,
        **constant_rollout,
        config=PPOConfig(
            epochs=1,
            minibatches=1,
            learning_rate=1e-3,
            normalize_advantages=True,
        ),
        seed=11,
    )
    # Constant advantages normalize to exactly zero.
    assert constant_result == zero_result
    assert_snapshots_equal(snapshot(constant_policy), snapshot(zero_policy))
    for parameter in list(constant_policy.actor.parameters()) + list(
        constant_policy.critic.parameters()
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    singleton_policy = make_small_policy(seed=5)
    singleton_rollout = collect_rollout(singleton_policy, steps=1, seed=2)
    singleton_result = ppo_update_step(
        singleton_policy,
        **singleton_rollout,
        config=PPOConfig(
            epochs=1,
            minibatches=1,
            learning_rate=1e-3,
            normalize_advantages=True,
            separate_grad_clipping=True,
        ),
        seed=12,
    )
    for value in (
        singleton_result.actor_loss,
        singleton_result.value_loss,
        singleton_result.total_loss,
        singleton_result.grad_norm,
        singleton_result.actor_grad_norm,
        singleton_result.critic_grad_norm,
        singleton_result.approx_kl,
        singleton_result.clip_fraction,
    ):
        assert math.isfinite(value)


def test_normalize_advantages_float32_constant_repro_is_all_zeros():
    # Regression: 512 float32 copies of 0.1 used to normalize to -1.0
    # (float32 std ~1.49e-08 exceeded the 1e-8 clamp, amplifying the
    # mean-subtraction residue).
    result = _normalize_advantages(torch.full((512,), 0.1))

    assert result.dtype == torch.float32
    assert torch.isfinite(result).all()
    assert torch.equal(result, torch.zeros(512))


@pytest.mark.parametrize("dtype", (torch.float16, torch.float32, torch.float64))
def test_normalize_advantages_constant_and_singleton_are_finite_zeros(dtype):
    # Float16 regression: clamp_min(1e-8) rounds to 0 in half precision,
    # so the old formula could produce 0/0 NaN for constant half inputs.
    constant = _normalize_advantages(torch.full((512,), 0.1, dtype=dtype))
    singleton = _normalize_advantages(torch.tensor([3.5], dtype=dtype))

    for result in (constant, singleton):
        assert result.dtype == dtype
        assert torch.isfinite(result).all()
        assert torch.equal(result, torch.zeros_like(result))


def test_normalize_advantages_tiny_variance_epsilon_behavior():
    # Float64 std ~7e-14 is at/below the documented 1e-12 epsilon, so a
    # near-constant (but not exactly constant) input still zeroes out.
    below = _normalize_advantages(
        torch.tensor(
            [1.0, 1.0 + 1e-13, 1.0 - 1e-13, 1.0], dtype=torch.float64
        )
    )
    assert torch.isfinite(below).all()
    assert torch.equal(below, torch.zeros(4, dtype=torch.float64))

    # Above the epsilon (float64 std ~4.8e-08 for this float32 pair) the
    # input is normalized normally: two points land at exactly +/-1,
    # i.e. population variance 1, rather than being zeroed.
    above = _normalize_advantages(torch.tensor([0.1, 0.1 + 1e-7]))
    assert above.dtype == torch.float32
    assert torch.isfinite(above).all()
    assert torch.allclose(above, torch.tensor([-1.0, 1.0]), atol=1e-6)
    assert float(above.double().var(correction=0)) == pytest.approx(1.0)


def test_normalize_advantages_matches_float64_reference_and_detaches():
    advantages = torch.tensor(
        [-2.0, -0.5, 0.0, 0.3, 1.7, 4.0], dtype=torch.float32
    )
    with_grad = advantages.clone().requires_grad_(True)

    result = _normalize_advantages(with_grad)

    computed = advantages.to(torch.float64)
    expected = ((computed - computed.mean()) / computed.std(correction=0)).to(
        torch.float32
    )
    assert result.dtype == torch.float32
    assert not result.requires_grad
    assert torch.allclose(result, expected, rtol=1e-6, atol=1e-7)
    assert float(result.double().var(correction=0)) == pytest.approx(1.0)


def test_separate_clipping_reports_preclip_norms():
    # clip_grad_norm_ returns the pre-clip total norm; in separate mode
    # the reported actor/critic norms must come from those returns, so
    # they exceed the cap while the retained (clipped) grads do not.
    policy = make_small_policy(seed=3)
    rollout = collect_rollout(policy, steps=2, seed=4)
    result = ppo_update_step(
        policy,
        **rollout,
        config=PPOConfig(
            epochs=1,
            minibatches=1,
            learning_rate=1e-3,
            max_grad_norm=0.01,
            separate_grad_clipping=True,
        ),
        seed=12,
    )

    # Single minibatch evaluated before any step: ratios are exactly 1,
    # so the diagnostics stay at zero regardless of clipping mode.
    assert result.approx_kl == pytest.approx(0.0, abs=1e-6)
    assert result.clip_fraction == pytest.approx(0.0, abs=1e-6)
    assert result.actor_grad_norm > 0.01
    assert result.critic_grad_norm > 0.01
    assert result.grad_norm == pytest.approx(
        math.sqrt(result.actor_grad_norm**2 + result.critic_grad_norm**2),
        rel=1e-6,
    )
    assert (
        _network_grad_norm(list(policy.actor.parameters())) <= 0.01 + 1e-5
    )
    assert (
        _network_grad_norm(list(policy.critic.parameters())) <= 0.01 + 1e-5
    )
    assert result.actor_grad_norm >= _network_grad_norm(
        list(policy.actor.parameters())
    )


def test_ppo_update_evaluates_actions_under_masked_distribution():
    # Masked rollout sampling stores masked log-probs; the PPO update must
    # re-evaluate the same actions under that same masked distribution.
    policy = make_small_policy(
        seed=0, legal_move_masking=True, sensor_radius=2, wall_density=0.25
    )
    rollout = collect_rollout(policy, steps=2, seed=0)

    assert torch.isfinite(rollout["old_log_probs"]).all()
    # Sensitivity precondition: masking actually changes at least one
    # logged log-prob in this rollout, so a consistent update is testable
    # (an unmasked update would not reproduce the stored values).
    with torch.no_grad():
        masked_log_probs, _ = policy.evaluate_actions(
            rollout["actor"], rollout["actions"]
        )
        raw_log_probs, _ = action_log_probs_and_entropies(
            policy.actor_logits(rollout["actor"]), rollout["actions"]
        )
    assert torch.allclose(masked_log_probs, rollout["old_log_probs"])
    assert float((masked_log_probs - raw_log_probs).abs().max()) > 1e-3

    result = ppo_update_step(
        policy,
        **rollout,
        config=PPOConfig(
            epochs=1,
            minibatches=1,
            learning_rate=1e-3,
            max_grad_norm=0.5,
        ),
        seed=123,
    )

    for value in (
        result.actor_loss,
        result.value_loss,
        result.entropy_bonus,
        result.total_loss,
        result.grad_norm,
    ):
        assert math.isfinite(value)
    # Single minibatch evaluated before any parameter step: ratios are
    # exactly 1 only if the update used the masked distribution that
    # produced the stored log-probs.
    assert result.approx_kl == pytest.approx(0.0, abs=1e-6)
    assert result.clip_fraction == pytest.approx(0.0, abs=1e-6)
    assert result.grad_norm > 0.0
    for parameter in policy.actor.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
