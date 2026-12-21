"""P0 policy-contract regression tests (ADR-0002, issue #22 Parts A/B/E).

The contract: greedy action is always the raw actor argmax over all five
actions, stochastic probabilities are the softmax of the raw logits, and no
action is ever masked, suppressed, or replaced -- even when the argmax faces
a wall, the map border, or an occupied cell, and even for ``stay``. There is
no fallback policy: changing the logits must change the actions accordingly.

Controlled logits are produced by replacing ``policy.actor`` (the seam
``LearnedPolicy.actor_logits`` calls) with a stub that returns deliberately
chosen per-drone logits for whatever real encoded batch it receives. The
observations themselves are real: they come from resetting a ``ScenarioEnv``
whose ground-truth layout puts each drone's argmax direction into a wall, the
map border, or another drone.
"""

import numpy as np
import torch

from aeromarl import Scenario
from aeromarl.adapter import ActorBatch
from aeromarl.policy import ACTION_COUNT
from support import ScenarioEnv, make_test_policy

# DRONE_ACTIONS order: up, down, left, right, stay.
UP, DOWN, LEFT, RIGHT, STAY = range(ACTION_COUNT)
WALL_NAMES = ["up", "left", "right"]


class ControlledActor:
    """Actor stub emitting fixed per-drone logits for any encoded batch."""

    def __init__(self, logits):
        self.logits = torch.as_tensor(logits, dtype=torch.float32)
        self.calls = []

    def __call__(self, memory, sensor, position, step_progress):
        leading = tuple(memory.shape[:-3])
        self.calls.append((leading, memory.clone()))
        if self.logits.ndim == 1:
            shape = (1,) * len(leading) + (ACTION_COUNT,)
            return self.logits.reshape(shape).expand(*leading, ACTION_COUNT).clone()
        assert tuple(self.logits.shape[:-1]) == leading, (
            f"controlled logits leading shape {tuple(self.logits.shape[:-1])} "
            f"does not match encoded batch {leading}"
        )
        return self.logits.clone()

    def to(self, device):
        return self


def _wall_scenario(*, legal_move_masking=False):
    """Real env/policy where each drone's chosen direction is blocked.

    Drone 0 at (1, 2) faces a wall at (0, 2) when moving up.
    Drone 1 at (0, 0) faces the map border when moving up or left.
    Drone 2 at (1, 1) faces drone 0's start (1, 2) when moving right.
    """
    walls = np.zeros((5, 5), dtype=bool)
    walls[0, 2] = True
    starts = [(1, 2), (0, 0), (1, 1)]
    scenario = Scenario(
        map=walls,
        drone_starts=starts,
        survivor_cells=[(4, 4)],
    )
    policy = make_test_policy(
        size=5,
        drones=3,
        survivors=1,
        sensor_radius=2,
        step_limit=5,
        legal_move_masking=legal_move_masking,
    )
    env = ScenarioEnv(policy.env_config, scenario)
    observations, _ = env.reset(seed=0)
    return policy, observations, walls, starts


def _controlled_policy(logits, *, legal_move_masking=False):
    policy, observations, walls, starts = _wall_scenario(
        legal_move_masking=legal_move_masking
    )
    # Ground-truth preconditions: the argmax directions really are blocked.
    assert walls[0, 2]  # drone 0 moving up hits this wall
    assert starts[1] == (0, 0)  # drone 1 moving left/up exits the map
    assert starts[2] == (1, 1) and starts[0] == (1, 2)  # drone 2 east = drone 0
    assert [tuple(obs["position"]) for obs in observations] == starts
    # Border check for drone 1's left move.
    assert starts[1][1] - 1 < 0
    actor = ControlledActor(logits)
    policy.actor = actor
    batch = policy.encode_observations(observations, step=0)
    return policy, actor, observations, batch


# Per-drone logits whose argmax is up (wall), left (border), right (occupied).
WALL_LOGITS = torch.tensor(
    [
        [3.0, 0.0, 1.0, -1.0, 0.5],
        [0.0, 1.0, 4.0, 2.0, -2.0],
        [-1.0, 0.5, 0.0, 2.0, 1.0],
    ]
)
WALL_ARGMAX = torch.tensor([UP, LEFT, RIGHT])


def _raw_distribution(logits):
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    return probs, log_probs, entropy


def test_greedy_entry_points_select_wall_facing_argmax_unmasked():
    policy, actor, observations, batch = _controlled_policy(WALL_LOGITS)

    # The stub actor received the real encoded batch and emitted our logits.
    logits = policy.actor_logits(batch)
    assert torch.equal(logits, WALL_LOGITS)
    assert actor.calls[-1][0] == (3,)
    assert torch.equal(actor.calls[-1][1], batch.memory)

    # Batch greedy indices: raw argmax, wall/border/occupied notwithstanding.
    indices = policy.deterministic_action_indices(batch)
    assert torch.equal(indices, WALL_ARGMAX)
    assert torch.equal(indices, WALL_LOGITS.argmax(dim=-1))

    # Observation greedy names at an explicit step.
    names = policy.deterministic_actions_for_observations(observations, step=0)
    assert names == WALL_NAMES
    assert policy.current_step == 0  # explicit-step path does not advance tracker

    # Runner-compatible callable.
    policy.reset()
    assert policy(observations) == WALL_NAMES
    policy.reset()
    assert policy(observations) == WALL_NAMES
    assert policy.current_step == 1


def test_stochastic_and_evaluate_match_raw_softmax_for_every_action():
    policy, _actor, _observations, batch = _controlled_policy(WALL_LOGITS)
    _probs, raw_log_probs, raw_entropy = _raw_distribution(WALL_LOGITS)

    # Evaluating *each* action (wall-facing argmaxes and stay included) gives
    # the raw log-softmax: nothing is masked to -inf or renormalized away.
    for action in range(ACTION_COUNT):
        actions = torch.full((3,), action, dtype=torch.long)
        log_probs, entropies = policy.evaluate_actions(batch, actions)
        assert torch.allclose(log_probs, raw_log_probs[:, action])
        assert torch.allclose(entropies, raw_entropy)
        assert torch.isfinite(log_probs).all()
        assert (log_probs.exp() > 0).all()

    # Stochastic sampling draws from exactly softmax(raw logits): replicate
    # torch.multinomial over the raw probabilities with the same seed.
    seed = 42
    expected_actions = torch.multinomial(
        _probs, 1, generator=torch.Generator().manual_seed(seed)
    ).squeeze(-1)
    sample = policy.stochastic_actions(
        batch, generator=torch.Generator().manual_seed(seed)
    )
    assert torch.equal(sample.actions, expected_actions)
    assert torch.allclose(
        sample.log_probs,
        raw_log_probs.gather(-1, sample.actions.unsqueeze(-1)).squeeze(-1),
    )
    assert torch.allclose(sample.entropies, raw_entropy)

    # Logged-action evaluation agrees with the stochastic sample's values.
    logged_log_probs, logged_entropies = policy.evaluate_actions(
        batch, sample.actions
    )
    assert torch.allclose(logged_log_probs, sample.log_probs)
    assert torch.allclose(logged_entropies, sample.entropies)


def test_stochastic_sampling_never_suppresses_wall_facing_argmax():
    extreme = torch.zeros(3, ACTION_COUNT)
    extreme[torch.arange(3), WALL_ARGMAX] = 30.0
    policy, _actor, _observations, batch = _controlled_policy(extreme)
    _probs, raw_log_probs, _entropy = _raw_distribution(extreme)

    # Wall/border/occupied actions carry ~all probability mass, stay keeps
    # its raw (tiny but finite, unmasked) log-probability.
    wall_log_probs, _ = policy.evaluate_actions(batch, WALL_ARGMAX)
    assert torch.allclose(wall_log_probs, raw_log_probs.gather(
        -1, WALL_ARGMAX.unsqueeze(-1)).squeeze(-1))
    assert (wall_log_probs.exp() > 0.999).all()
    stay_log_probs, _ = policy.evaluate_actions(
        batch, torch.full((3,), STAY, dtype=torch.long)
    )
    assert torch.isfinite(stay_log_probs).all()
    assert torch.allclose(stay_log_probs, raw_log_probs[:, STAY])

    for seed in range(20):
        sample = policy.stochastic_actions(
            batch, generator=torch.Generator().manual_seed(seed)
        )
        assert torch.equal(sample.actions, WALL_ARGMAX)


def test_greedy_and_sampling_follow_swapped_logits_no_constant_fallback():
    policy, actor, observations, batch = _controlled_policy(WALL_LOGITS)
    assert torch.equal(policy.deterministic_action_indices(batch), WALL_ARGMAX)

    # Same observations, different logits: argmax is now down / stay / left.
    swapped = torch.tensor(
        [
            [0.0, 5.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 6.0],
            [0.0, 0.0, 7.0, 0.0, 0.0],
        ]
    )
    swapped_argmax = torch.tensor([DOWN, STAY, LEFT])
    actor.logits = swapped

    assert torch.equal(
        policy.deterministic_action_indices(batch), swapped_argmax
    )
    assert policy.deterministic_actions_for_observations(
        observations, step=0
    ) == ["down", "stay", "left"]
    policy.reset()
    assert policy(observations) == ["down", "stay", "left"]

    # Stay is the argmax for drone 1 and is evaluated/sampled from raw logits.
    _probs, raw_log_probs, raw_entropy = _raw_distribution(swapped)
    log_probs, entropies = policy.evaluate_actions(batch, swapped_argmax)
    assert torch.allclose(
        log_probs,
        raw_log_probs.gather(-1, swapped_argmax.unsqueeze(-1)).squeeze(-1),
    )
    assert torch.allclose(entropies, raw_entropy)
    seed = 7
    expected_actions = torch.multinomial(
        _probs, 1, generator=torch.Generator().manual_seed(seed)
    ).squeeze(-1)
    sample = policy.stochastic_actions(
        batch, generator=torch.Generator().manual_seed(seed)
    )
    assert torch.equal(sample.actions, expected_actions)

    # Swapping back restores the original wall-facing argmaxes.
    actor.logits = WALL_LOGITS.clone()
    assert torch.equal(policy.deterministic_action_indices(batch), WALL_ARGMAX)
    policy.reset()
    assert policy(observations) == WALL_NAMES


def test_stay_argmax_is_never_suppressed_by_greedy_or_sampling():
    stay_extreme = torch.zeros(3, ACTION_COUNT)
    stay_extreme[:, STAY] = 30.0
    policy, _actor, observations, batch = _controlled_policy(stay_extreme)

    assert torch.equal(
        policy.deterministic_action_indices(batch),
        torch.full((3,), STAY, dtype=torch.long),
    )
    assert policy.deterministic_actions_for_observations(
        observations, step=0
    ) == ["stay"] * 3
    policy.reset()
    assert policy(observations) == ["stay"] * 3

    for seed in range(10):
        sample = policy.stochastic_actions(
            batch, generator=torch.Generator().manual_seed(seed)
        )
        assert torch.equal(
            sample.actions, torch.full((3,), STAY, dtype=torch.long)
        )
        # Sampled stay log-probs/entropies are the raw distribution's.
        assert torch.allclose(
            sample.log_probs,
            torch.log_softmax(stay_extreme, dim=-1)[:, STAY],
        )
        assert torch.allclose(sample.entropies, torch.zeros(3), atol=1e-5)


# --- Masked variant (issue #28) -------------------------------------------
# Ground-truth illegal moves in the wall scenario above, in DRONE_ACTIONS
# order (up, down, left, right, stay). This is the independent expectation:
# drone 0 sees a wall up and drone 2 left; drone 1 at the corner sees
# out-of-map up/left; drone 2 sees drone 0 right. Stay is always legal.
MASKED_ILLEGAL = torch.tensor(
    [
        [True, False, True, False, False],
        [True, False, True, False, False],
        [False, False, False, True, False],
    ]
)
MASKED_GREEDY = torch.tensor([STAY, RIGHT, STAY])
MASKED_GREEDY_NAMES = ["stay", "right", "stay"]


def _masked_distribution(logits):
    masked = logits.masked_fill(MASKED_ILLEGAL, float("-inf"))
    probs = torch.softmax(masked, dim=-1)
    log_probs = torch.log_softmax(masked, dim=-1)
    terms = torch.where(probs > 0, probs * log_probs, torch.zeros_like(probs))
    return probs, log_probs, -terms.sum(dim=-1)


def test_masked_greedy_never_selects_illegal_visible_move():
    policy, _actor, observations, batch = _controlled_policy(
        WALL_LOGITS, legal_move_masking=True
    )

    indices = policy.deterministic_action_indices(batch)
    assert torch.equal(indices, MASKED_GREEDY)
    assert not MASKED_ILLEGAL[torch.arange(3), indices].any()
    assert policy.deterministic_actions_for_observations(
        observations, step=0
    ) == MASKED_GREEDY_NAMES
    policy.reset()
    assert policy(observations) == MASKED_GREEDY_NAMES


def test_masked_stochastic_and_evaluate_give_illegal_moves_zero_mass():
    policy, _actor, _observations, batch = _controlled_policy(
        WALL_LOGITS, legal_move_masking=True
    )
    probs, expected_log_probs, expected_entropy = _masked_distribution(
        WALL_LOGITS
    )
    # Independent precondition: the unmasked argmaxes really are illegal.
    assert MASKED_ILLEGAL[torch.arange(3), WALL_ARGMAX].all()
    assert float(probs[MASKED_ILLEGAL].abs().max()) == 0.0

    # Every action evaluated: illegal moves have exactly zero probability
    # (log-prob -inf); legal moves match the masked softmax exactly.
    for drone in range(3):
        for action in range(ACTION_COUNT):
            actions = MASKED_GREEDY.clone()
            actions[drone] = action
            log_probs, entropies = policy.evaluate_actions(batch, actions)
            assert torch.allclose(entropies, expected_entropy)
            if MASKED_ILLEGAL[drone, action]:
                assert torch.isinf(log_probs[drone])
                assert log_probs[drone] < 0
                assert float(log_probs[drone].exp()) == 0.0
            else:
                assert torch.isfinite(log_probs[drone])
                assert torch.allclose(
                    log_probs[drone], expected_log_probs[drone, action]
                )

    # Sampling never returns an illegal move and its log-probs are exactly
    # reproduced by re-evaluating the sampled (masked-in) actions.
    for seed in range(20):
        sample = policy.stochastic_actions(
            batch, generator=torch.Generator().manual_seed(seed)
        )
        assert not MASKED_ILLEGAL[torch.arange(3), sample.actions].any()
        assert torch.isfinite(sample.log_probs).all()
        assert torch.isfinite(sample.entropies).all()
        logged_log_probs, logged_entropies = policy.evaluate_actions(
            batch, sample.actions
        )
        assert torch.allclose(logged_log_probs, sample.log_probs)
        assert torch.allclose(logged_entropies, sample.entropies)

    # Seeded sampling draws from exactly the masked softmax.
    seed = 42
    expected_actions = torch.multinomial(
        probs, 1, generator=torch.Generator().manual_seed(seed)
    ).squeeze(-1)
    sample = policy.stochastic_actions(
        batch, generator=torch.Generator().manual_seed(seed)
    )
    assert torch.equal(sample.actions, expected_actions)


def test_masked_stay_remains_selectable_when_all_moves_masked():
    walls = np.zeros((5, 5), dtype=bool)
    walls[[1, 3], 2] = True
    walls[2, [1, 3]] = True
    scenario = Scenario(
        map=walls, drone_starts=[(2, 2)], survivor_cells=[(4, 4)]
    )
    policy = make_test_policy(
        size=5,
        drones=1,
        survivors=1,
        sensor_radius=1,
        step_limit=5,
        legal_move_masking=True,
    )
    env = ScenarioEnv(policy.env_config, scenario)
    observations, _ = env.reset(seed=0)
    policy.actor = ControlledActor(
        torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0]])
    )
    batch = policy.encode_observations(observations, step=0)

    assert torch.equal(
        policy.deterministic_action_indices(batch),
        torch.tensor([STAY]),
    )
    assert policy.deterministic_actions_for_observations(
        observations, step=0
    ) == ["stay"]
    for seed in range(10):
        sample = policy.stochastic_actions(
            batch, generator=torch.Generator().manual_seed(seed)
        )
        assert torch.equal(sample.actions, torch.tensor([STAY]))
        assert torch.allclose(sample.log_probs, torch.zeros(1))
        assert torch.allclose(sample.entropies, torch.zeros(1), atol=1e-5)
    stay_log_probs, _ = policy.evaluate_actions(
        batch, torch.tensor([STAY])
    )
    assert torch.isfinite(stay_log_probs).all()


def test_masked_no_observable_neighbours_falls_back_to_unmasked_logits():
    logits = torch.tensor([[3.0, 0.0, 1.0, -1.0, 0.5]])
    policy, _actor, _observations, _batch = _controlled_policy(
        logits, legal_move_masking=True
    )
    # Synthetic batch whose sensor window observes no neighbour cell at all.
    batch = ActorBatch(
        memory=torch.zeros(1, 3, 32, 32),
        sensor=torch.zeros(1, 4, 7, 7),
        position=torch.zeros(1, 2),
        step_progress=torch.zeros(1),
    )

    assert torch.equal(
        policy.deterministic_action_indices(batch), torch.tensor([UP])
    )
    raw_log_probs = torch.log_softmax(logits, dim=-1)
    for action in range(ACTION_COUNT):
        log_probs, _ = policy.evaluate_actions(
            batch, torch.tensor([action])
        )
        assert torch.isfinite(log_probs).all()
        assert torch.allclose(log_probs, raw_log_probs[:, action])
    seed = 7
    expected_actions = torch.multinomial(
        torch.softmax(logits, dim=-1),
        1,
        generator=torch.Generator().manual_seed(seed),
    ).squeeze(-1)
    sample = policy.stochastic_actions(
        batch, generator=torch.Generator().manual_seed(seed)
    )
    assert torch.equal(sample.actions, expected_actions)


def test_masked_two_drones_can_still_select_same_legal_cell():
    walls = np.zeros((5, 5), dtype=bool)
    scenario = Scenario(
        map=walls,
        drone_starts=[(2, 1), (2, 3)],
        survivor_cells=[(4, 4)],
    )
    policy = make_test_policy(
        size=5,
        drones=2,
        survivors=1,
        sensor_radius=1,
        step_limit=5,
        legal_move_masking=True,
    )
    env = ScenarioEnv(policy.env_config, scenario)
    observations, _ = env.reset(seed=0)
    policy.actor = ControlledActor(
        torch.tensor(
            [
                [0.0, 0.0, 0.0, 5.0, 0.0],  # drone 0: right, into (2, 2)
                [0.0, 0.0, 5.0, 0.0, 0.0],  # drone 1: left, into (2, 2)
            ]
        )
    )
    batch = policy.encode_observations(observations, step=0)

    # The shared cell (2, 2) is open and unoccupied, so neither move is
    # masked: both drones simultaneously select it (the environment still
    # resolves the same-target conflict as a collision).
    assert torch.equal(
        policy.deterministic_action_indices(batch),
        torch.tensor([RIGHT, LEFT]),
    )
    assert policy.deterministic_actions_for_observations(
        observations, step=0
    ) == ["right", "left"]
    log_probs, _ = policy.evaluate_actions(
        batch, torch.tensor([RIGHT, LEFT])
    )
    assert torch.isfinite(log_probs).all()
    assert (log_probs.exp() > 0).all()


def test_masking_flag_off_is_bit_identical_to_default_unmasked():
    default_policy, _a, _obs, default_batch = _controlled_policy(WALL_LOGITS)
    explicit_policy, _b, _obs2, explicit_batch = _controlled_policy(
        WALL_LOGITS, legal_move_masking=False
    )

    assert torch.equal(
        default_policy.deterministic_action_indices(default_batch),
        explicit_policy.deterministic_action_indices(explicit_batch),
    )
    for seed in (0, 1, 42):
        default_sample = default_policy.stochastic_actions(
            default_batch, generator=torch.Generator().manual_seed(seed)
        )
        explicit_sample = explicit_policy.stochastic_actions(
            explicit_batch, generator=torch.Generator().manual_seed(seed)
        )
        assert torch.equal(default_sample.actions, explicit_sample.actions)
        assert torch.equal(default_sample.log_probs, explicit_sample.log_probs)
        assert torch.equal(
            default_sample.entropies, explicit_sample.entropies
        )
    for action in range(ACTION_COUNT):
        actions = torch.full((3,), action, dtype=torch.long)
        default_lp, default_ent = default_policy.evaluate_actions(
            default_batch, actions
        )
        explicit_lp, explicit_ent = explicit_policy.evaluate_actions(
            explicit_batch, actions
        )
        assert torch.equal(default_lp, explicit_lp)
        assert torch.equal(default_ent, explicit_ent)
