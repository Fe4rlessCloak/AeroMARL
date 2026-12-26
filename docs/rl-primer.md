# A short RL primer for AeroMARL / Part 2

This primer explains the learning method used in AeroMARL Part 2 in accessible terms. It matches the implementation in `src/aeromarl/encoding.py`, `networks.py`, `policy.py`, `adapter.py`, `ppo.py`, `training.py`, and `training_config.py`. It is a **MAPPO-style parameter-sharing PPO** method with a centralized critic trained on the custom AeroMARL simulator.

## 1. The learning problem in one paragraph

A drone sees only a small local window and has its own private memory. It chooses one of five actions every step (move up, down, left, right, or stay). The team receives a reward when a survivor is found (+10), when a new open cell is covered (+0.1), at a small cost per step (−0.01), and a penalty per collision (−0.5). Every drone receives the same team reward. The learning problem is to adjust the drones' shared decision-making policy so that, over many episodes, they find survivors and cover the map efficiently while avoiding collisions. We train one policy per evaluation preset (`default`, `hard_medium`, `hard_large`).

Key terms:

- **Observation**: what a drone is allowed to know at decision time (its local sensor snapshot, private memory, position, and elapsed step fraction).
- **Action**: one of the five moves; by default no action masking is applied, so illegal or colliding moves remain possible and are penalized by the simulator. (An opt-in, default-off masked variant — `legal_move_masking`, [ADR-0003](adr/0003-legal-move-masking.md) — is documented separately below; the default described here is unchanged.)
- **Policy**: the rule that maps a drone's observation to a probability distribution over the five actions. Here it is a small neural network (the **actor**).
- **Reward**: the score from the Part 1 world. It is unchanged from Part 1 and is not reshaped for learning.
- **Episode**: one complete search from reset until all survivors are found or the step limit is reached.
- **Value function**: the critic's estimate of how much future reward the team is likely to collect from a state. Here it is a second neural network (the **critic**).

## 2. Parameter sharing: one actor for every drone

All drones use the **same actor network weights**. Each drone's local observation is encoded into the same tensor shape and passed through the same network, producing five action logits for that drone. This is called **parameter sharing**. It has three practical benefits:

1. Every drone contributes training experience to the same policy, so the network learns faster than training separate networks per drone.
2. The policy is symmetric with respect to drones: any drone can perform the same local search behaviour.
3. The policy is small and fast to run on a single GPU and CPU.

Parameter sharing does **not** mean the drones see the same information. Each drone still feeds its own private observation into the shared network. Drone identities are not explicitly encoded in the actor input. The policy is not given the positions or memories of other drones except for other drones visible in its current sensor window (encoded as an `other_drone` channel).

The actor input contains **only local information**:

- **Private memory**, padded to a fixed 32×32 grid, with three channels: `known_open`, `known_wall`, and a `valid_cell_mask` that distinguishes real map cells from padded cells.
- **Current sensor window**, center-padded to the maximum 7×7 window (radius 3), with four channels: `wall`, `survivor`, `other_drone`, and a `valid_window_mask` for clipped map edges.
- **Normalized own position** `(row, column)` in `[0, 1]`.
- **Normalized step progress** `steps / step_limit`.

The actor is deliberately **not** given the true map, team coverage, global survivor locations or found status, a frontier mask, a distance-to-frontier map, or the baseline explorer's planned path. Those would leak information the real drone does not have and would let the policy copy the hand-written baseline instead of learning exploration from local sensing.

Padding to a fixed 32×32 map and 7×7 sensor window means the same network architecture works for all three presets (16×16 to 24×24 maps, sensor radius 2 to 3). The valid-cell and valid-window masks tell the network which padded cells are not real.

## 3. Centralized critic and CTDE

The method uses **centralized training with decentralized execution (CTDE)**:

- **During training, the critic is centralized.** It receives a global view of the episode: true wall/open map channels, team-covered cells, all drone positions, all survivor locations split into unfound/found, and step progress. It outputs one scalar value `V(global_state)` estimating the team's future return from that state. This gives the critic enough information to judge whether a team state is promising.
- **During execution, only the actor is used.** Validation, held-out test evaluation, and playback run each drone's actor on its local observation only. The critic and global state are training-only aids and never enter the actor, so deployment remains decentralized and respects the same local sensing limits as the baseline explorer.

Why a **single shared scalar value** rather than one value per drone? Every drone receives the identical team reward, and success is a team property (finding survivors, covering cells). A single centralized value estimates the value of the team state, and one advantage sequence is shared by all drones' actions at that timestep. Actor log-probabilities remain separate per drone because each drone samples its own action; entropies are likewise per-drone quantities, but in this implementation they are recomputed for the stored actions during the PPO update rather than stored from rollout sampling (see Section 5).

## 4. From rewards to learning signal: returns, discounting, and GAE

An episode is a sequence of steps `t = 0, 1, 2, ...`. The **return** from step `t` is the discounted sum of future rewards:

```
G_t = r_t + gamma * r_{t+1} + gamma^2 * r_{t+2} + ...
```

with discount factor `gamma = 0.99` in the default training config. Discounting means immediate rewards matter slightly more than distant ones. It also keeps the sum finite and encourages progress sooner within the finite step budget.

The **advantage** at step `t` measures whether the action taken was better or worse than the critic expected:

```
A_t = G_t - V(s_t)   (conceptually)
```

A positive advantage means the outcome was better than expected; PPO increases the probability of actions with positive advantage and decreases the probability of actions with negative advantage.

In practice we do not know `G_t`; we estimate it. **Generalized Advantage Estimation (GAE)** blends one-step temporal-difference errors using a parameter `lambda` (`gae_lambda = 0.95` in our config). Conceptually:

```
delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
A_t     = delta_t + gamma * lambda * A_{t+1}
```

- `lambda = 0` gives low-variance, higher-bias one-step estimates.
- `lambda = 1` gives higher-variance Monte Carlo-style estimates.
- `lambda = 0.95` is a common balance between bias and variance.

The training code implements this over time-major rollouts with `compute_gae` in `src/aeromarl/ppo.py`, which is covered by hand-checkable unit tests.

### Truncation versus termination

AeroMARL episodes can end in two different ways, and the distinction matters for value learning:

- **Termination**: all survivors were found. The mission is genuinely over, so there is no future reward after this state. The critic bootstrap for the next state is multiplied by zero.
- **Truncation**: the step limit was reached while some survivors remain. The episode was cut off by the time limit, not by the task ending. If we treated this as a true terminal state, the critic would be trained to think valuable states near the time limit are worth zero. Instead, our GAE implementation **bootstraps from the critic value** at truncation (`V(s_{t+1})` is kept for the value target) while still cutting advantage continuation into the next episode, because the next step starts a fresh episode. This is implemented with explicit `terminated` and `truncated` flags from the training adapter.

## 5. PPO: stable policy updates

**Proximal Policy Optimization (PPO)** is an actor-critic algorithm that takes rollouts of experience from the current policy and updates the actor and critic in small, controlled steps. The core idea is to avoid changing the policy too abruptly, which can destroy useful behaviour.

During rollouts, the policy samples actions **stochastically** from its softmax action distribution. The training loop (not the adapter) collects the following rollout quantities:

- the sampled action per drone,
- its log-probability under the old (rollout) policy, per drone,
- the critic value at the state and at the next state (one shared value per environment timestep).

Entropy — a measure of how spread out the action distribution is — is **not stored from rollout sampling**. The sampler computes entropies internally, but the training loop does not store those rollout entropies; for the update it stores the sampled actions and old log-probabilities instead. During each PPO minibatch update, the code re-evaluates the stored actions under the *current* policy (`action_log_probs_and_entropies` in `policy.py`) and recomputes fresh log-probabilities and entropies from the new actor logits; the entropy bonus in the loss (and the entropy logged to `updates.csv`) comes from that recomputation.

For each update, PPO computes the **probability ratio** between the new policy and the old policy:

```
ratio = exp(log_prob_new - log_prob_old)
```

and optimizes the clipped surrogate objective:

```
L_actor = -mean(min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A))
```

with `eps = clip_range = 0.2`. If an update would push the ratio too far from 1, the clip removes the incentive to move further, which keeps learning stable.

The training objective combines three terms:

```
total_loss = actor_loss + value_coef * value_loss - entropy_coef * entropy
```

with `value_coef = 0.5` and `entropy_coef = 0.01`. The value loss is mean squared error between critic predictions and GAE returns. The entropy bonus encourages some exploration early in training and prevents the policy from collapsing too quickly to one deterministic action. Gradients are clipped to a maximum norm of `0.5` (`max_grad_norm`).

A rollout contains `num_envs = 8` independent in-process environments × `rollout_steps = 64` steps = **512 transitions**. Each transition contains one action per drone. PPO then runs `epochs = 4` passes over the rollout, splitting it into `minibatches = 4` shuffled chunks each epoch. Shuffling uses an explicitly seeded generator, and Python, NumPy, and PyTorch random seeds are set from the training seed for reproducibility.

Our implementation of clipped surrogate loss, value loss, entropy bonus, and the combined loss is composed of pure functions in `src/aeromarl/ppo.py` that unit tests check on small, hand-computable inputs.

### How parameter sharing interacts with PPO

At each timestep, all drones in an environment share the same team reward and therefore the same GAE advantage `A_t`. When the stored actions are re-evaluated in a PPO minibatch, the actor produces one (recomputed) log-probability and one (recomputed) entropy per drone action. The clipped surrogate loss averages over all drone actions in the minibatch, using the broadcast shared advantage for each drone action. This matches the fact that the task is cooperative and the reward is team-level: if the team finds a survivor, every drone's action that step receives the same credit signal. The critic is trained once per environment timestep against the shared return.

Because all drones share actor parameters, one optimizer updates the same network from every drone's actions. The actor output has five logits per drone and, by default, no action mask: colliding or blocked moves remain in the action space so the policy can learn to avoid them through the collision penalty. (The opt-in masked variant instead zeroes out moves that are illegal in the current sensor window, consistently in sampling, PPO updates, and greedy selection — see [ADR-0003](adr/0003-legal-move-masking.md).)

## 6. A concrete walkthrough

Imagine a 16×16 `default` episode with three drones and three survivors:

1. **Reset**: each drone gets its starting sensor snapshot and updates its own private memory. The training adapter encodes each drone's local observation separately and encodes the global state once for the critic.
2. **Rollout step**: the actor outputs logits for each drone. Training samples actions stochastically. Suppose drone 1 moves toward an open cell, drone 2 stays, and drone 3 tries to move into a wall. The environment applies the simultaneous rules. Drone 3's move is cancelled and counts as a collision; the team reward for this step includes the step cost and collision penalty (and any newly covered cells).
3. **Record**: the adapter does not store rollout data itself. On reset/step it *returns* a batch: batched encoded actor tensors (one local encoding per drone) and critic tensors, plus reward, done, terminated, and truncated tensors (and the raw observations/infos). The training loop collects those returned batches together with the sampled action indices, old log-probabilities, and critic values computed before and after the step, and stacks them into the rollout used for the update.
4. **Episode end**: if all survivors are found, the episode terminates. If the step limit is reached first, it truncates and the critic value at the next state is retained for bootstrapping. Finished environments are reset with fresh training-split seeds while other environments continue.
5. **GAE**: after 64 rollout steps, `compute_gae` works backward over time to produce one shared advantage per environment timestep and return targets.
6. **PPO update**: the actor and critic are updated for four epochs over shuffled minibatches, recomputing log-probabilities and entropies for the stored actions under the current policy. The resulting (recomputed) entropy bonus, together with the actor and critic losses and gradient norms, is logged to `updates.csv`.
7. **Validation**: every 20,000 environment steps, the greedy deterministic actor (argmax action, no sampling) is evaluated on 30 validation-split scenarios (seeds 5000–5029). No test scenario is used.

A survivor reward of +10 is much larger than the per-step cost (−0.01) and coverage reward (+0.1), which shapes what the policy learns: finding survivors matters most, coverage helps, and collisions and wasted steps are penalized. However, the policy is never told the reward formula; it only receives scalar rewards from the simulator.

## 7. Validation, checkpoint selection, and greedy evaluation

Training produces many candidate policies along the way, and validation metrics can be noisy on only 30 scenarios. AeroMARL handles this explicitly:

- Every validation check evaluates the greedy policy on the same 30 validation scenarios (seeds 5000–5029).
- The reported checkpoint is chosen lexicographically by validation **survivor detection rate** (higher better), then **exploration coverage** (higher better), then **mission efficiency** (lower better; finite beats missing), then earlier environment steps as a deterministic tie-breaker.
- Checkpoint selection never looks at test scenarios. The held-out test split (seeds 10000–10099, 100 scenarios) is used once for the final comparison.
- Validation, final evaluation, and playback use **deterministic argmax** action selection, whereas training samples stochastically. This makes reported results and GIFs reproducible for a given checkpoint and seed.

Selected validation performance can still be optimistic because the checkpoint is picked as the best of 16 noisy checks on 30 episodes (selection noise), and because some presets have very few validation missions that complete all survivors. This is discussed in the report's limitations section.

## 8. What this method does and does not assume

- **Does assume** each drone can act from its own local observation and private memory at execution time; that is the information available in the Part 1 simulator.
- **Does assume** a shared team reward suitable for cooperative credit assignment.
- **Does not** add inter-drone communication or shared memory; drones coordinate only indirectly through the shared policy and the world (for example, seeing another drone in the sensor window and avoiding collisions).
- **Does not** use an RNN/GRU; the private memory map in the actor input already summarizes what a drone has observed so far.
- **Does not** change Part 1 rules, metrics, reward weights, or the baseline explorer.
- **Does not** mask actions by default, remove collisions, or add reward shaping. (Masking exists only as the opt-in, default-off `legal_move_masking` variant in [ADR-0003](adr/0003-legal-move-masking.md); even there, masking only excludes moves illegal in the current sensor window — it does not remove simultaneous-move collisions, and the environment's rewards are unchanged.)
- **Does not** train one generalist policy across presets; each preset has its own trained policy.

For the exact hyperparameters, hardware benchmark, reproduction commands, and recorded numbers, see [`README.md`](../README.md), [`docs/part-2-training-runs.md`](part-2-training-runs.md), [`docs/part-2-evaluation.md`](part-2-evaluation.md), and [`docs/semester-project-report.md`](semester-project-report.md).
