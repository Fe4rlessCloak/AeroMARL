# MAPPO-style PPO with a centralized critic in PyTorch

**Status:** Superseded in part by [ADR-0003](0003-legal-move-masking.md) (2026-12-27) — only the "no action masking" clause in the Decision below is superseded (legal-move masking is now permitted as an opt-in, default-off variant). All other text of this ADR remains in force.

Part 2 learns cooperative search policies with **MAPPO-style parameter-sharing PPO and a centralized critic implemented directly in PyTorch** on the custom Part 1 simulator. Every drone runs the same small feedforward CNN actor on its own local observation encoding (private memory, current sensor window, normalized position, and step progress), while a separate centralized critic sees full team state during training only. Training uses raw Part 1 team rewards with GAE, PPO clipping, entropy regularization, validation-based checkpoint selection, and deterministic greedy evaluation/playback. We implement the algorithm directly on the existing `reset`/`step` environment and runner seams rather than adopting TorchRL, BenchMARL, or another RL framework.

## Context

The Part 1 world is small, deterministic, seeded, and rule-specific. Part 2 must preserve those rules and metrics exactly, add a reproducible learning stack, and run full multi-seed training on a single CUDA GPU. We need a method that fits local per-drone observations, a shared team reward, and a centralized value function without introducing a large framework dependency or changing the simulator interface.

## Decision

- **Algorithm:** parameter-sharing PPO with a centralized scalar critic (MAPPO-style), one shared policy per evaluation preset, no recurrent layers, no action masking, and no reward shaping. The actor receives no global ground truth, coverage, frontier mask, or baseline path.
- **Library and stack:** PyTorch added to the `uv`-managed project dependencies; PPO/GAE math lives in pure testable functions (`src/aeromarl/ppo.py`), networks and encodings in `src/aeromarl/networks.py` and `src/aeromarl/encoding.py`, and orchestration in `src/aeromarl/training.py`.
- **Devices:** explicit device selection across CPU/MPS/CUDA with fail-fast errors when a requested accelerator is unavailable. CPU/MPS are for smoke tests and CI; full multi-seed training targets a CUDA GPU with at least 16 GB VRAM (for example an RTX 4060 Ti 16 GB).
- **Integration seams:** the learned policy implements the existing policy callable used by the Part 1 runner, and evaluation/playback reuse the Part 1 environment, metrics, and renderer unchanged.

## Considered Options

- **TorchRL, BenchMARL, or another MARL framework:** rejected because the grid-world rules, local observation encoding, team reward, and metrics are already implemented and tested in the custom simulator; a framework would add setup and API surface without changing the experiment. Reconsider only if the project scales to standard multi-agent benchmarks or needs algorithms beyond PPO-style actor-critic.
- **IPPO or independent per-drone critics:** rejected for the core method because the team reward is identical for every drone and the spec calls for one shared centralized scalar value function; additional algorithms and ablations are out of scope.
- **RNN/GRU actor:** rejected because each drone's private memory already encodes observed history in the fixed-shape input, keeping the policy feedforward and the training loop simple.

## Consequences

- The learning stack stays small, auditable, and fully testable against the existing simulator seams, with one dependency (`torch`) added to `uv.lock`.
- The centralized critic is training-only: execution, validation, test evaluation, and playback use only each drone's local observation encoding, preserving decentralized execution.
- The implementation is a MAPPO-style PPO variant tailored to this simulator, not a claim of reproducing every detail of the MAPPO paper; PPO hyperparameters and the 300,000-step budget are validated/documented in `docs/part-2-training-runs.md`.
- Full training requires a CUDA GPU with at least 16 GB VRAM; CPU/MPS runs are limited to smoke tests and the pytest suite, and the final held-out evaluation can run deterministically on CPU.
