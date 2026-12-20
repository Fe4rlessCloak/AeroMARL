# Custom simulator managed with uv

AeroMARL's environment is a small custom Python/NumPy simulator rather than a multi-agent RL framework such as VMAS, PettingZoo, TorchRL, or BenchMARL. Our task is small and rule-specific (seeded connected grid maps, 7×7 sensors, private memory, simultaneous grid collisions, coverage metrics, team reward), so writing the simulator ourselves gives full control, keeps dependencies light and reproducible within the two-day build window, and makes every rule easy to test and explain. The environment still exposes a simple reset/step interface so the learning algorithm can plug in cleanly in Part 2. The Python project and dependencies are managed with uv (`pyproject.toml` + committed `uv.lock`) for fast, reproducible setup.

## Considered Options

- **Standard MARL frameworks (VMAS, PettingZoo, TorchRL, BenchMARL):** rejected for Part 1 because of heavier setup and API mismatch with our custom grid rules. Worth reconsidering only if the project later scales to larger standard benchmarks.
- **uv:** accepted over a hand-managed venv + requirements.txt for lockfile reproducibility and simpler commands.
