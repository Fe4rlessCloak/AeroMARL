# AeroMARL

Simulation of cooperative drone swarm search and rescue, where simulated drones search a 2D disaster area for hidden survivors.

## Language

### World and episodes

**Map**:
A square grid of cells, each either open or a wall, generated deterministically from a seed.
_Avoid_: Board, level

**Cell**:
A single square of a map.

**Open cell**:
A cell that is not a wall. Drones may occupy it and it can be covered.
_Avoid_: Free cell

**Wall**:
A blocked cell that drones cannot enter.
_Avoid_: Obstacle, block

**Searchable area**:
The set of all open cells in a map. Coverage is measured as a fraction of it.

**Seed**:
A number that deterministically fixes the map, survivor placement, and drone starting positions of an episode. The same seed always produces the same setup.

**Step**:
One turn in which every drone chooses one action and all drones move at the same time.

**Episode**:
One complete search on one map, ending when all survivors are found or the step limit is reached.

### Drones and sensing

**Drone**:
A simulated search agent controlled either by the baseline explorer or by a learned policy.

**Drone action**:
One of five choices: move up, down, left, right, or stay.

**Sensor window**:
The 7×7 square of cells centered on a drone, extending three cells in every direction and clipped at the map edges. Walls do not block the sensor window.

**Covered cell**:
An open cell that has been inside at least one drone's sensor window at least once during the current episode.

**Coverage**:
The fraction of a map's searchable area that is covered.

**Private memory**:
A drone's own record of what it has observed: seen walls and open cells in its own memory map, plus its own position. It is updated only from that drone's own sensor window and is never shared with other drones.

**Survivor**:
A stationary hidden target located on an open cell, discovered when it enters a drone's sensor window.

**Found survivor**:
A survivor that has entered any drone's sensor window. It is counted once, credited to the whole team, and no longer appears in later sensor windows.

**Frontier**:
An open cell that a drone has already seen and that shares an edge with a cell that same drone has not seen yet.

**Collision**:
A move attempt that is cancelled because the drone tries to enter a wall or leave the map, tries to enter a cell currently occupied by another drone, or tries to enter the same empty cell as another drone. Choosing stay is never a collision.

**Legal move**:
A move up, down, left, or right whose target cell, judged from the drone's current sensor window, is inside the map, is not a visible wall, and is not visibly occupied by another drone. Stay is always a legal move. A move that is not legal is a masked-illegal move under legal-move masking. Mask-legality is judged for one drone at a time from its own sensor window, so a simultaneous same-target move can be mask-legal yet still be a Collision.

**Legal-move masking**:
The opt-in policy setting (`legal_move_masking`, default off) that excludes masked-illegal moves — moves into a visible wall, a visible occupied cell, or outside the map, judged only from the drone's current sensor window — consistently in rollout sampling, PPO updates, and greedy action selection. Cells beyond the sensor window are never masked, stay is never masked, and the environment is unchanged: masking changes only which actions the policy can select, not collision semantics or rewards.

**Masked variant**:
A learned policy with legal-move masking enabled (for example `p1_masked`, the P1 policy plus masking), as opposed to the default unmasked policy. Masked checkpoints are variant-tagged and loading with a mismatched variant fails, so the masked variant cannot be silently interchanged with the unmasked policy.

### Search strategy and scoring

**Baseline explorer**:
The non-learning search strategy used as the comparison point for learned policies. Each drone independently walks toward the nearest frontier using its own private memory.

**Team reward**:
The single reward value from an episode's events that is credited identically to every drone.

**Open-cell observation**:
An occurrence of an open cell inside a drone's sensor window at an observation point (at reset or after a step). Walls are not counted.

**Survivor detection rate**:
The share of an episode's survivors that have been found by the end of the episode. Reported as an average over test episodes.

**Mission efficiency**:
The average number of steps needed to find all survivors, taken over episodes in which every survivor was found.

**Redundant exploration**:
One minus the number of covered open cells at episode end divided by the total number of open-cell observations in the episode. Lower means less wasted looking.

**Collision frequency**:
The average number of collisions per episode across test episodes.
