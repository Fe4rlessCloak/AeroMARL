# AeroMARL viva preparation: learning drone search, step by step

Machine Learning semester project  
Abdullah Faisal (FA24-BCS-006) and Hashaam Sargaana (FA24-BCS-047)  
22nd December 2026  
COMSATS University Islamabad

*How to use this document: read it top to bottom once. Each numbered section adds one idea. Plain words come first; the formal term is glossed once, in brackets, the first time it appears. You need no reinforcement-learning knowledge to start.*

## 1. The story in one paragraph

A team of drones searches a square map for hidden survivors. No drone can see the whole map, talk to the others, or share what it has learned — each sees only a small window around itself and keeps its own notebook. Part 1 of this project built that world, plus a hand-written explorer that always walks to the edge of what it knows. Part 2 asked: can drones *learn* to search well, from trial-and-error feedback alone, instead of following hand-written rules? We trained learned policies, tested them fairly against the hand-written explorer, and found an honest mixed result: the learned policies collide far less, but they still find fewer survivors on the harder maps — and a later set of experiments found one improvement that helped a lot without closing the gap. This document walks through all of it, step by step.

## 2. The world: a seeded map with walls, drones, and hidden survivors

Think of the world as a board of squares (formal term: a **grid** of **cells**).

1. Every square is either **open** (a drone may enter it) or a **wall** (blocked).
2. Walls are placed in small blocks. Every open square can reach every other open square — the map is always fully connected, so no survivor is sealed away.
3. A few **drones** start on open squares. A few **survivors** sit still on open squares, hidden until a drone comes near.
4. Everything is fixed by one number, the **seed** (the episode's random-number setting): same seed, same map, same survivor places, same drone starts. This is what makes comparisons fair — two methods can be tested on *exactly* the same world.

We used three map sizes, called **presets** (fixed difficulty settings):

| Preset (difficulty) | Map | Walls | Drones | Survivors | Step limit |
|---|---|---:|---:|---:|---:|
| `default` (easiest) | 16×16 | 0.15 | 3 | 3 | 200 |
| `hard_medium` | 20×20 | 0.15 | 4 | 5 | 100 |
| `hard_large` (hardest) | 24×24 | 0.20 | 4 | 6 | 150 |

"Walls 0.15" means about 15% of squares are walls; "step limit" means the episode ends after that many rounds, finished or not.

## 3. What a drone sees and remembers: a small window and a private notebook

Each drone is nearly blind, on purpose. It knows only two things:

1. **Its sensor window** — the small square of cells centred on itself (formal term: **observation**). On `default` it sees 3 cells in every direction (a 7×7 window); on the hard presets, 2 cells (a 5×5 window). Walls do *not* block this view — it is a simple scanner, not eyesight. Inside the window it can tell walls, open cells, other drones, and any survivor standing there.
2. **Its private notebook** — its own record of every wall and open cell it has personally seen so far (formal term: **private memory**). It updates the notebook after every move, from its own window only.

Three limits matter for the viva:

- Each drone also knows its own position and how much of the step budget is used.
- **No shared map.** Drones never talk and never share notebooks. One drone's notebook is useless to another.
- It gets **no hints**: no true map, no survivor locations, no "distance to nearest unexplored place", and no ready-made route. A survivor counts as found the moment it appears in any drone's window; after that it disappears from all windows.

## 4. Movement, collisions, episode end, and the team reward

Follow one round (**step**, formal term: *timestep*) at a time:

1. Every drone picks one of five buttons at the same time: **up, down, left, right, stay**.
2. All drones move together, based on the positions at the start of the round.
3. A move is **cancelled** (the drone stays put) and counts as one **collision** if it tries to enter a wall or leave the map, enter a cell another drone currently occupies, or enter the same empty cell another drone also chose. Pressing **stay** never collides.
4. After moving, each drone looks again and updates its notebook.
5. The episode ends when all survivors are found, or when the step limit runs out — whichever comes first.

After each round the whole team gets one shared score (**team reward** — the same number credited to every drone):

1. **+10** the first time a particular survivor is found — the big prize.
2. **+0.1** for each newly seen open cell, first time only — a small reward for exploring somewhere new.
3. **−0.01** per step — a tiny cost for time passing, so dithering is never free.
4. **−0.5** per collision — a clear penalty for crashing.

Read it as a coach's scoring sheet: finding people matters most, exploring a little, wasting time slightly bad, crashing bad.

## 5. The hand-written Baseline explorer, step by step

The **Baseline explorer** is our Part 1 comparison method. It is *not* learned — a person wrote its rules. Each drone runs it alone, using only its own notebook.

Key idea first: a **frontier** (the edge of the known map) is a seen open cell that sits next to a cell the drone has never seen. Walk to a frontier and the unseen cell beyond it becomes visible.

Every step, each drone does exactly this:

1. Look at its notebook and find every frontier cell.
2. Find the shortest known-open route to the nearest frontier, using **breadth-first search** (BFS — check all one-step neighbours, then all two-step neighbours, and so on; the first frontier reached is via a shortest route). If two frontiers are equally near, it picks the top-left-most one, always the same way, so behaviour is predictable.
3. Take the first step along that route.
4. Look again (its window has changed), update its notebook, and re-plan from scratch. If no frontier exists, it stays still. If its move is cancelled by a collision, it re-plans next step from where it is.

**Worked mini-example (made up, just to show the steps):**

1. A drone's notebook knows a corridor: itself, then two seen open cells to the left, then a seen open cell beside a never-seen cell. That last seen cell is a frontier — the nearest one.
2. BFS checks neighbours one ring at a time and finds the route "left, left, left" to that frontier cell (3 steps). No shorter route exists in its notebook.
3. It takes the first "left" step only. Now it sees new cells, updates its notebook, and re-plans — perhaps a closer frontier has appeared, or the route changed.
4. Repeating this, it keeps expanding the edge of its known map until no frontier remains.

![Baseline explorer playback: dashed lines show each drone's planned route to its nearest frontier](viva-preparation-assets/baseline-episode-frontier.gif)

*One generated baseline episode (seed 18, 20×20 map, 4 drones, 5 survivors, sensor radius 2, step limit 100): the explorer found 5/5 survivors in 64 steps. The dashed lines are its planned routes to the nearest frontier, redrawn every step. This is a single illustrative episode, not an average result.*

## 6. The five scores, in plain words

Every episode produces five numbers (**metrics** — scores). Each has a "good direction"; more is not always better.

| Score | Plain meaning | Tiny example | Good direction |
|---|---|---|---|
| **Survivor detection rate** | Share of survivors found by the end. | Find 2 of 3 survivors → 2/3. | Higher |
| **Exploration coverage** | Share of open cells that entered some drone's window at least once. | See 80 of 100 open cells → 80%. | Higher |
| **Mission efficiency** | Average steps to finish, counted **only over episodes that found everyone**. Unfinished episodes are excluded (and counted separately). | Two finished missions taking 20 and 40 steps → average 30. | Lower |
| **Redundant exploration** | Share of looking that re-looked at already-covered cells: wasted looks. | Stand still staring at the same cells → almost every look is wasted. | Lower |
| **Collision frequency** | Average collisions per episode. | Crashes counted over many episodes, then averaged. | Lower |

Two viva traps to avoid:

1. Mission efficiency can look "good" for a method that almost never finishes, because it averages only its rare finishes. Always read it next to the excluded (unfinished) count.
2. Fewer collisions can mean *cautious*, not *coordinated*: a policy that barely explores also barely crashes.

## 7. What reinforcement learning is

**Reinforcement learning (RL)** means learning by trial and error: try a move, get feedback, and gradually favour moves that led to good feedback.

1. The feedback is the **reward** from Section 4: mostly +10s and +0.1s, minus small time costs and collision penalties.
2. The learner is the **policy** — the drone's "brain": rules that turn "what I see and remember" into "which button to press". In Part 2 the policy is a small neural network (a pattern-matching program) whose settings are adjusted by training.
3. **Training** is practice: the policy plays many practice episodes, explores different moves (it samples moves partly at random), collects rewards, and adjusts its brain settings to favour moves that preceded rewards.
4. **Playing** (formal term: *execution*) is the test: no more learning. The policy simply always presses its highest-scored button (formal term: **greedy** action) — same rules, used deterministically, which is how validation, test, and playback were run.

Two networks do the training job, and only one of them plays:

1. The **actor** picks the moves. It sees only one drone's local information (window, notebook, position, time left) — exactly as in Section 3. Every drone uses the *same* actor settings, so experience is shared across the team (formal term: **parameter sharing**).
2. The **critic** judges situations. During training only, it looks at the *whole* true board and estimates "how good is this situation for the team?" That judgement helps assign credit for rewards. At play time the critic is switched off; drones act alone.

**PPO clipping in one sentence:** PPO (the training method) caps how much it may raise or lower any button's score in a single update, so one surprising experience cannot completely rewire the brain — it learns in small, safe steps (the cap used was 0.2).

## 8. Fair testing: practice maps, mock-exam maps, final-exam maps

Think of three piles of maps, never mixed (formal term: **train / validation / test splits**):

1. **Practice maps** (training scenarios, seeds 0–999): the policy learns on these.
2. **Mock-exam maps** (validation scenarios, seeds 5000–5029 — 30 per preset): used only to choose which saved version of the brain to keep. Training repeatedly saves snapshots (**checkpoints** — saved brain versions); **checkpoint selection** means keeping the snapshot with the best mock-exam result, in this fixed order: most survivors found first, then most coverage, then fastest finishes, then earliest snapshot. Note: *finishing whole missions* was not part of this choice — keep that in mind for Section 10.
3. **Final-exam maps** (test scenarios, seeds 10000–10099 — 100 per preset): used only for the final report, on which baseline and learned methods face identical maps.

One honest disclosure, stated wherever test figures appear: the final-exam maps were **never used for training, tuning, or choosing snapshots**, but they *were* looked at historically for earlier policies during the project. So "held-out" here means held out from training and selection — not "never seen in the project's history". We say this plainly rather than claim more.

Training used 300,000 practice steps per run (three independent training runs — **training seeds** 0, 1, 2 — per preset). That budget was chosen because it fit the available computer time, not because learning had stopped.

## 9. What we tried after the first learned policy: the campaign

After the first learned policy (the **legacy** policy — see Section 10), we ran a disciplined set of experiments, called the **campaign**: change essentially *one thing at a time* from a control version, train it the same way (300,000 steps, three training seeds), and judge it only on the 30 mock-exam maps per preset. The control, **P0**, is the legacy actor retrained at a slightly higher learning rate; it exactly reproduces an earlier run, so it is a trustworthy starting line. Each cell below is detection / coverage / completion in % — "completion" means finishing a mission with *every* survivor found.

| Variant (one change vs P0) | `default` | `hard_medium` | `hard_large` |
|---|---|---|---|
| **P0 control** (legacy actor) | 75.6 / 79.0 / 52.2 | 67.8 / 72.1 / 26.7 | 33.9 / 41.6 / 0.0 |
| **P1 ego** — add a close-up square (15×15, centred on the drone, cut from its own notebook) | 81.5 / 82.1 / 58.9 | 76.7 / 77.2 / 37.8 | 54.4 / 57.8 / 8.9 |
| **P3** — steadier training updates (advantage normalisation + separate clipping, in plain words) | 73.3 / 79.3 / 47.8 | 72.2 / 74.7 / 25.6 | 46.1 / 52.1 / 1.1 |
| **P2** — P1 plus learned per-direction scoring | 83.0 / 86.5 / 65.6 | 54.4 / 64.8 / 16.7 | 31.3 / 39.6 / 1.1 |
| **P4** — longer reward horizon (GAE 0.995/0.975) | 58.9 / 74.7 / 24.4 | 59.8 / 67.6 / 16.7 | 27.6 / 37.1 / 0.0 |
| **P6** — extra summary facts given to the critic only | 77.4 / 80.1 / 53.3 | 62.2 / 68.2 / 22.2 | 41.3 / 46.7 / 3.3 |
| **P1+P3** — P1 and P3 stacked together | 80.0 / 80.6 / 62.2 | 78.4 / 80.7 / 36.7 | 60.0 / 66.8 / 2.2 |

For scale, the hand-written Baseline explorer's mock-exam targets are `default` 78.9% / 80.1% / 70.0%, `hard_medium` 90.7% / 88.4% / 73.3%, and `hard_large` 78.9% / 75.9% / 60.0%.

![Campaign results on the large map](viva-preparation-assets/campaign-hard-large-detection.png)

*Figure: survivors found on the large map (`hard_large`, mock-exam maps). P1 lifts detection from 33.9% (P0) to 54.4%, coverage from 41.6% to 57.8%, and completion from 0.0% to 8.9% — still far below the Baseline explorer target of 78.9% / 75.9% / 60.0%. Campaign percentages are as recorded for issues #22/#23 (see `docs/semester-project-report.md` section 3.3).*

What each variant taught us, in plain words:

1. **P1 ego — accepted (the campaign candidate).** Giving the actor a centred close-up of its own notebook made nearby known cells much easier to use. On `hard_large` detection rose 33.9% → 54.4%. *Candidate* is the key word: P1 is **not the documented default** policy, and the headline results in Section 10 remain the legacy policy's.
2. **P3 — accepted standalone.** Steadier training updates helped the legacy actor on its own (`hard_large` detection 46.1%). Accepting P3 alone does *not* accept the P1+P3 stack (see below).
3. **P2 — rejected: oscillation.** It had the best `default` numbers of all (83.0% detection), but on hard maps drones kept reversing back and forth: 88.8% of moves were two-step reversals, and coverage froze at 0.400 early. A drone that cannot settle on a route wastes its step budget.
4. **P4 — rejected: worse everywhere.** Looking further ahead in the reward calculation hurt every preset, including the easiest.
5. **P6 — rejected: guardrail breach on `hard_medium`.** Giving the critic extra summaries was meant to help judging, but `hard_medium` detection/coverage dropped past a pre-agreed limit (a **safeguard** — a guardrail limit promised in advance), so it was rejected despite decent `default` numbers.
6. **P1+P3 — rejected vs P1: completion guardrail breach.** Stacking the two accepted changes gave the best `hard_large` detection (60.0%) and coverage (66.8%), but completion fell from 8.9% to 2.2% — past the 5-point safeguard. Finding *more* survivors on average while finishing *fewer whole missions* fails the guardrail.
7. (A longer-rollout variant, P5, was left as a config only and never trained, under the campaign's pre-set conditional plan.)

## 10. Results: honest headline, labelled candidate, and the weak spot

On the final-exam maps (100 per preset), the **legacy documented-default learned policy is the HEADLINE result** — it is the documented default, so its numbers lead. The **P1 ego candidate is reported second and labelled**: it is **not the documented default**, and adopting it would be a separate decision. P1's test figures cover detection and coverage only — issue #23 published no P1 test completion figure, so none is shown or invented anywhere in this document.

![Held-out test detection: baseline vs legacy headline vs P1 candidate](viva-preparation-assets/test-detection-baseline-legacy-p1.png)

*Figure: survivors found on held-out final-exam maps. Legacy headline vs Baseline explorer: `default` 0.784 vs 0.797, `hard_medium` 0.509 vs 0.772, `hard_large` 0.347 vs 0.792. P1 (candidate): .791, .772, .538.*

| Preset | Baseline detection / coverage | Legacy learned (HEADLINE) detection / coverage | Legacy collisions per episode (Baseline → Legacy) | Unfinished episodes (Baseline → Legacy) |
|---|---|---|---|---|
| `default` | 0.797 / 0.797 | 0.784 / 0.799 | 195.46 → 44.72 | 32/100 → 135/300 |
| `hard_medium` | 0.772 / 0.755 | 0.509 / 0.591 | 175.48 → 41.08 | 44/100 → 267/300 |
| `hard_large` | 0.792 / 0.773 | 0.347 / 0.439 | 283.01 → 67.80 | 47/100 → 297/300 |

Second and labelled — **P1 ego candidate, held-out test (detection / coverage only; not the documented default):**

| Preset | P1 detection | P1 coverage |
|---|---:|---:|
| `default` | .791 | .803 |
| `hard_medium` | .772 | .771 |
| `hard_large` | .538 | .592 |

Read the results plainly:

1. The legacy headline policy does **not** beat the hand-written explorer overall. On `default` it is close (coverage 0.799 vs 0.797 — about parity; detection slightly behind, 0.784 vs 0.797). On the hard presets it trails clearly.
2. P1 is closer — it matches the baseline on `hard_medium` detection (.772 vs 0.772) and beats it on coverage there (.771 vs 0.755) — but the headline criteria against the baseline are still not met overall, most sharply on `hard_large` (detection .538 vs 0.792, a gap of 25.4 points).
3. The one clear learned strength is safety: collisions per episode fall to roughly a quarter of the baseline's on every preset (e.g. `hard_large` 67.80 vs 283.01). But low collisions alone did not become better searching — unfinished episodes and wasted re-looking (redundant exploration) were higher.

![The completion gap on held-out test maps](viva-preparation-assets/test-completion-gap.png)

*Figure: missions finished with every survivor found, on held-out final-exam maps, derived from the unfinished counts in the table above (finished = total − unfinished). On `hard_large` the legacy headline finished 3 of 300 episodes, versus the Baseline explorer's 53 of 100. There is no P1 bar because issue #23 does not publish P1's own test completion figure.*

**The weakest result, stated plainly: finishing missions on the large map.** Even P1's improved mock-exam completion on `hard_large` was 8.9% against a Baseline explorer target of 60.0%. Two likely causes (not proven isolated causes — no experiment separated them):

1. **Reacting versus planning.** The learned actor is reactive: it looks at its current window and notebook and picks the next move, without working out a multi-step route. The Baseline explorer plans a shortest route to the nearest frontier every step. On a small map reacting can cope; on the large map, longer routes and repeated re-looking waste the step budget, and time runs out with survivors unfound. (P2's 88.8% reversal rate is the extreme form of this symptom.)
2. **Choosing snapshots by detection, not finishing.** Snapshots were kept by mock-exam detection first (Section 8); finishing whole missions was not a selection criterion. A snapshot can therefore be kept for finding a larger share of survivors on average while rarely finishing — exactly the P1+P3 pattern in Section 9.

Other honest limits: only three training seeds per preset (so averages are coarse), only 30 mock-exam maps for choosing snapshots (early lucky snapshots sometimes won and later faded), and a fixed 300,000-step budget chosen for computer time rather than proven convergence.

## 11. Side experiment (out-of-contract): crossing out illegal buttons

One clearly labelled **out-of-contract side experiment** ran *outside* the original rules of Parts 1–2. That contract forbade **action masking** — crossing out illegal buttons (into known walls, off the map, or into occupied cells) before the policy chooses. Everything in Sections 9–10 obeyed that contract; this side experiment did not. ADR-0003 later permitted consistent legal-move masking as an opt-in variant. The headline results are unchanged.

The historical comparison (mock-exam maps, older **legacy** architecture — before P1 existed):

1. **exp-002:** illegal buttons crossed out only when *acting* (greedy-only masking).
2. **exp-003:** illegal buttons crossed out the same way during training practice, during training updates, *and* when acting (consistent masking).
3. Result on `hard_large` detection: **36.3% → 63.1% (+26.8 points)** from exp-002 to exp-003.

Say the caveats in the same breath, every time:

1. This isolates *where* the mask is applied (acting-only versus everywhere), **not** masking versus no masking.
2. Confounds travel with it: the older legacy architecture, an earlier learning-rate change (3e-4 → 6e-4) in its lineage, and the greedy-only predecessor (exp-002 itself).
3. **Collision caveat:** under masking, fewer collisions are partly *by construction* — illegal moves are crossed out before choosing, so the drop does not by itself prove learned collision avoidance.
4. Even so, a later masked run (exp-004) finished only 13.3% of `hard_large` mock-exam missions versus the Baseline explorer's 60.0% — masking alone did not solve finishing.

## 12. What we would do next, ranked

Highest value first. Each item says plainly whether it needs a formal spec change first — anything marked **needs approval** changes the Part 2 contract and must not be smuggled in.

1. **Consistent legal-move masking** (cross out illegal buttons the same way in practice, updates, and acting) — **approved as opt-in only (ADR-0003), default off.** Ranked first in #23 because the Baseline explorer already gets one-step legality for free (Section 13, question 10).
2. **Cheap memory first** — tell the drone where it just came from and which cells it visited recently — **needs approval.** This attacks P2-style back-and-forth oscillation for little cost.
3. **A remembering brain afterwards** (a GRU recurrent actor — a policy that carries a memory of visit order over time) — **needs approval**, and only after item 2, not instead of it.
4. **Learn by copying first** (imitation pretraining: practise copying the Baseline explorer on practice maps, then fine-tune with RL; never call the explorer when acting) — **needs approval.**
5. **Extra training bonuses** (reward shaping) — **needs approval**, and riskier: a novelty bonus can reward the team for re-looking at the same cells.
6. **Choosing snapshots by finishing, too** (completion-aware checkpoint selection) — **needs approval**, revising the detection-first rule of Section 8.

Within the current rules, without any approval, we would next:

1. Split P3 on top of P1 into its two halves (P1 + steadier updates only; P1 + separate clipping only), because stacking them changed two things at once.
2. Try a wider P1 close-up (21×21) before widening further.
3. Try gentler learning rates (3e-4 / 4.5e-4 versus the campaign's 6e-4), changing at most one other setting.
4. Run a longer-budget study (450,000 steps), reporting timing honestly.
5. Pre-declare extra matched training seeds *before* running them when a candidate narrowly fails a guardrail — never promote a result after the fact or weaken a guardrail after seeing numbers.

## 13. Examiner Q&A drills

Answer calmly, in this shape: short answer first, one piece of evidence, done. Roughly ten questions cover most of the ground.

**Q1. Did your learned policy beat the hand-written baseline?**
No — not overall on the held-out final-exam maps. The legacy headline policy trails the Baseline explorer on detection on every preset (e.g. `hard_large` 0.347 vs 0.792) and the P1 candidate, while closer (.538 vs 0.792), still does not meet the headline criteria. We report that plainly rather than redefining success.

**Q2. Then what did learning achieve?**
Two things. First, collisions fell to roughly a quarter of the baseline's on every preset (e.g. 67.80 vs 283.01 per episode on `hard_large`) while `default` stayed close to parity (coverage 0.799 vs 0.797). Second, training signals genuinely improved — rewards rose and the policy sharpened — and the campaign found a single change (P1's close-up) that lifted `hard_large` mock-exam detection from 33.9% to 54.4%.

**Q3. If collisions are so low, why is searching still worse?**
Because low collisions can mean cautious, not coordinated. The reward penalises collisions (−0.5) and every step (−0.01), so a policy can look safe by exploring timidly and re-looking at covered cells — redundant exploration stayed high (0.982 aggregate on `hard_large`). Logs even show early phases with zero collisions, flat coverage, and zero detections: moving little, finding nothing.

**Q4. Why is the hand-written baseline so strong?**
Because it plans. Every step it runs breadth-first search over cells its own notebook knows are open, finds the shortest route to the nearest frontier (the edge of its known map), and takes the first step of that route, re-planning after every new look. The learned actor, by contrast, reacts to its current window and notebook without an explicit multi-step route — fine on small maps, costly on the large one.

**Q5. What exactly can a learned drone see? Is that fair?**
Exactly its own sensor window, its own private notebook of seen walls/open cells, its own position, and how much of the step budget remains — no shared map, no teammate positions beyond its window, no true survivor locations, and no frontier or route hints. The limits are identical for the baseline explorer, which also uses only its own notebook and window.

**Q6. Why did P1 help so much on the large map?**
P1 gives the actor an extra 15×15 close-up, centred on the drone and cut from its own notebook, so nearby known walls and openings are presented in one detailed local square instead of being buried in the full padded map. On mock-exam maps that lifted `hard_large` detection 33.9% → 54.4%, coverage 41.6% → 57.8%, and completion 0.0% → 8.9% over the P0 control. It helped a lot; it did not close the gap to the baseline (78.9% / 75.9% / 60.0%).

**Q7. P1+P3 had better detection and coverage than P1. Why reject it?**
Because it finished far fewer whole missions: `hard_large` completion fell from 8.9% (P1) to 2.2%, breaching the pre-agreed 5-point completion safeguard. The campaign's rule, set before seeing results, was that a candidate must not trade away finishing for average detection — so the combination was rejected even though its deficit score (.301) was better than P1's (.322).

**Q8. P2 had the best `default` numbers. Why reject it?**
Because the rejection was on the hard presets, where it failed diagnostically: 88.8% of its moves were two-step reversals and its coverage froze at 0.400 from early in the episode — the drone kept going back and forth instead of settling on a route. Best-on-easiest-map does not excuse broken behaviour where it matters.

**Q9. Is your test set really untouched?**
It was never used for training, tuning, or choosing snapshots — that part is strict. But earlier policies *were* evaluated on it historically during the project, and we disclose that wherever test figures appear. So we call it held-out from training and selection, not pristine or never-seen, and we do not claim stronger hygiene than that.

**Q10. Isn't it unfair that the baseline never walks into known walls, while your policy must learn that? (Masking parity — say this word for word if challenged.)**

"The Baseline explorer's planner only steps on known-open cells, so one-step legality is already implicit for it — it never has to learn not to walk into a wall it knows about. Under the original contract, the learned policy was denied that same legality and had to learn it from collision penalties. Masking parity would only give the learned policy the same one-step legality the baseline already gets by construction; it would not give it extra map knowledge, a shared map, or the baseline's planner. And any collision reduction under masking is partly by construction, because illegal moves are crossed out."

Then stop. If pressed on the side experiment: it is out of contract, on the legacy architecture, and mixes confounds (Section 11) — cite 36.3% → 63.1% only with those labels attached.

## 14. One-page glossary (plain definitions)

| Term | Plain meaning |
|---|---|
| **Seed** | The number fixing one episode's map, survivor places, and drone starts. Same seed = same world. |
| **Preset** | A fixed difficulty setting: map size, wall share, drones, survivors, sensor size, step limit. |
| **Episode / step** | One complete search, made of rounds. In each step every drone picks a button and all move together. |
| **Sensor window** | The small square a drone can currently see around itself (7×7 on `default`, 5×5 on the hard presets). |
| **Private memory** | A drone's own notebook of walls/open cells it has personally seen. Never shared. |
| **Frontier** | A seen open cell next to a never-seen cell — the edge of one drone's known map. |
| **Breadth-first search (BFS)** | Checking neighbours ring by ring (1 step away, then 2, then 3…); the first target found is via a shortest route. |
| **Baseline explorer** | Our hand-written Part 1 method: always walk the shortest known route to the nearest frontier. |
| **Reward / team reward** | The shared score for a round: +10 survivor, +0.1 new cell, −0.01 per step, −0.5 per collision. Same value for every drone. |
| **Policy** | The "brain": rules mapping what a drone sees/remembers to which button to press. |
| **Actor** | The part of the brain that picks moves, from local information only. One shared actor for all drones. |
| **Critic** | A training-only judge that scores whole-board situations to help assign credit. Switched off during play. |
| **Reinforcement learning (RL)** | Learning by trial and error: try moves, collect reward, adjust the brain to favour what worked. |
| **PPO** | Our training method; its clipping caps each update so the brain changes only in small steps. |
| **Checkpoint selection** | Keeping the saved brain snapshot with the best mock-exam result, by a fixed order (detection, then coverage, then speed). |
| **Greedy** | Always pressing the highest-scored button. How policies play during validation, test, and playback. |
| **Masking** | Crossing out illegal buttons before choosing. Forbidden under the original contract; opt-in only under ADR-0003, default off. |
| **Egocentric crop (P1)** | A 15×15 close-up centred on the drone, cut from its own notebook and given to the actor. |
| **Detection / coverage / completion** | Share of survivors found / share of open cells seen / finishing a mission with everyone found. |
| **Held-out test** | Final-exam maps (seeds 10000–10099) never used for training or selection; historically evaluated, disclosed. |

*Every figure in this document is taken from `docs/semester-project-report.md` and `docs/viva-presentation-slides.md` on this branch (campaign and P1 figures as recorded in issues #22/#23, as flagged there); Part 1 facts are from `docs/specs/part-1-world-and-baseline.md` and `README.md`. Completion percentages marked "derived" are computed as 1 − (unfinished ÷ total) from the report's excluded counts.*
