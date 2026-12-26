# AeroMARL viva presentation slides (plain-language outline)

> **Frozen viva artifact:** `docs/viva-presentation-slides.pptx` is the original presentation. This Markdown outline includes post-freeze ADR-0003 annotations and source clarifications that do not appear in the deck.

The outline follows the 16 slides (16:9) from ticket #36: visible text, visual, then speaker notes.

## Assets and sources

- GIF 1 (slides 3): `docs/viva-slides-assets/baseline-episode-16x16-frontier.gif` — a real Baseline episode rendered with the repo runner/render pattern (`AeroMARLEnv` + `BaselineExplorer` + `render_gif`, frontier overlay on, 7 fps): 16×16 map, wall density 0.15, **2 drones, 4 survivors, sensor radius 2** (5×5 window), step limit 200, seed 85 → 88 steps, 4/4 survivors found, coverage 100%, 1 collision, 89 frames. It is labelled **default-like, not the exact default preset**: scanning true-default seeds 0–599 found no episode of 80–199 steps (episodes finish by about 62 steps or run to the 200 cap), so the smaller sensor and the 2-drone/4-survivor counts were chosen for a clean, watchable long search. The slide caption and speaker notes say this openly.
- GIF 2 (slide 6): `docs/viva-slides-assets/baseline-episode-hard-large-frontier.gif` — same rendering pattern, `hard_large` preset (24×24, wall density 0.20, 4 drones, 6 survivors, sensor radius 2, step limit 150), seed 99 → 101 steps, 6/6 found, coverage 96.3%, 8 collisions, 102 frames.
- Chart 1 (slide 10, campaign validation detection on `hard_large` + 78.9% baseline target), chart 2 (slide 12, held-out test detection: baseline vs legacy learned vs P1 candidate) and chart 3 (slide 13, `hard_large` completion, validation + test-derived): generated with matplotlib from the tables in `docs/semester-project-report.md` (§3.3 campaign recorded in issues #22/#23; §5 held-out tables and §5.5 P1 candidate; §5.3/§6.3 excluded counts for test-derived completion). Each chart carries its own source note. No figures were invented: P1 is labelled an accepted **candidate, not the documented default** everywhere, and no P1 test completion figure is shown because issue #23 did not publish one before the presentation freeze.
- Numbers source for everything else: `docs/semester-project-report.md`, with Part 1 facts from `docs/specs/part-1-world-and-baseline.md` and `configs/default.yaml`.
- Side-experiment numbers (slide 14) are validation-split, legacy-architecture figures recorded in issue #22 Part C / restated in #23, labelled out-of-contract on the slide with the collision caveat.

---

## Slide 1 — AeroMARL: Cooperative Drone Search and Rescue

**On the slide:**

- Part 2 — teaching drones to search by trial and error
- Lab assignment · Machine Learning (Semester Project) / Abdullah Faisal (FA24-BCS-006) / Hashaam Sargaana (FA24-BCS-047)
- 22 December 2026  ·  COMSATS University Islamabad

**Visual:** title text only (large type).

**Speaker notes:** Hello. We built a simulated map where drones search for hidden survivors. Part 1 was a hand-written searcher. Part 2 asks: can drones learn to search by trial and error instead? A policy is just the learned rule-book that decides each drone's next move from what it can see. We will show the world first, then what learning achieved — honestly, including where it still loses.

---

## Slide 2 — The big idea

**On the slide:**

- •  A few drones search a walled map for hidden survivors.
- •  Each drone sees only nearby squares — never the whole map.
- •  We score survivors found, ground covered, time, repeated looking, and bumps.
- •  Part 1: a hand-written explorer.  Part 2: drones that learn by trial and error.
- ● Drone   ● Drone   ● Drone      searching for      ✕ survivors

**Visual:** one strip of coloured-symbol text at the bottom (in the slide text below).

**Speaker notes:** In plain words: this is search and rescue in a computer game-like world. No drone has a full map, so the team has to spread out and cover ground. Everything later is measured with the same five scores on the same maps, so the comparison is fair.

---

## Slide 3 — Part 1: the world the drones search

**On the slide:**

- •  Square map: walls and open squares.
- •  Survivors stay still, hidden until a drone comes near.
- •  Green = already looked at.
- •  Dashed lines = routes planned right now.
- Real Baseline episode: 16×16 map, 2 drones, 4 survivors, small 5×5 sensor (radius 2), seed 85 — 88 steps, all 4 survivors found. Dashed lines = planned routes. Generated with the repo runner/render pattern (frontier overlay on).

**Visual:** embedded GIF `docs/viva-slides-assets/baseline-episode-16x16-frontier.gif` (89 frames, 88 steps, frontier-path overlay on, ~7 fps).

**Speaker notes:** Watch the drones spread out. This is a real Baseline episode, not a drawing: 16x16, wall density 0.15, 2 drones, 4 survivors, sensor radius 2 (5x5 window), step limit 200, seed 85, 88 steps, 4/4 survivors found, coverage 100%, 1 collision. Notes and markdown state plainly why this is default-like rather than the exact default preset. Why not the exact default preset? We scanned true-default seeds 0-599 and found no episode lasting 80-199 steps: they finish by about 62 steps or run to the 200 cap. So this default-like 16x16 film uses the smaller 5x5 sensor from the harder presets and 2 drones / 4 survivors, chosen for a clean long search you can actually watch. The legend is in the film itself.

---

## Slide 4 — What each drone can see and remember

**On the slide:**

- •  Now: a small window around the drone — its sensor (what it can detect nearby).
- •  Memory: each drone keeps its own notebook of squares it has seen — walls, open squares, its own place.
- •  Its notebook is private: teammates never see it. There is no shared map.
- •  It does not know where unfound survivors are.
- NOW / sensor window / nearby squares
- →
- REMEMBER / own notebook / seen open / wall
- →
- CHOOSE / next move

**Visual:** three diagram boxes at the bottom — NOW → REMEMBER → CHOOSE (in the slide text below).

**Speaker notes:** Private memory in one line: each drone's own notebook of what it has personally seen. It records that a square was seen, not when. The learned drones in Part 2 get exactly this notebook plus the current sensor window and their own position — no true map, no teammates' notebooks, no survivor locations.

---

## Slide 5 — Rules: moving, walls, and bumps

**On the slide:**

- •  Each step, every drone moves up, down, left, right, or stays — all at once.
- •  A move into a wall, off the map, or into another drone is cancelled: the drone stays put and counts one bump.
- •  Two drones choosing the same square both stay, and both count a bump.
- •  Staying still never counts as a bump.
- Wall / off map / → stay put, +1 bump
- Same square / → both stay, +1 bump each
- Stay / → always allowed

**Visual:** three diagram boxes at the bottom, one per rule (in the slide text below).

**Speaker notes:** Collision is just our word for a bump: a wasted move that costs points in training. These rules never change between Part 1 and Part 2 — the learned drones face exactly the same walls, bumps, and step limit as the hand-written planner. That sameness is what makes the comparison fair.

---

## Slide 6 — The Baseline explorer: a hand-written planner

**On the slide:**

- •  Frontier = a seen open square next to an unseen square: the edge of the known map.
- •  Plan the shortest route over known-open squares to the nearest frontier.
- •  Take one step, look again, plan again.
- Real Baseline episode: big map (hard_large) 24×24, 4 drones, 6 survivors, 5×5 sensor, seed 99 — 101 steps, all 6 survivors found. Dashed lines and diamond markers = planned routes to frontiers.

**Visual:** embedded GIF `docs/viva-slides-assets/baseline-episode-hard-large-frontier.gif` (102 frames, 101 steps, frontier-path overlay on, ~7 fps).

**Speaker notes:** Frontier in plain words: the edge of the known map — the drone has seen the square but not what lies just beyond it, so walking there reveals new ground. The planner checks routes layer by layer (breadth-first search) over squares that drone knows are open, in its own notebook only, then takes the first step. This big-map film is a real episode: hard_large preset: 24x24, wall density 0.20, 4 drones, 6 survivors, sensor radius 2, step limit 150, seed 99, 101 steps, 6/6 found, coverage 96.3%, 8 collisions. Remember these dashed routes — Part 2 drones must search without ever being given a planner like this.

---

## Slide 7 — The 5 scores: how we judge a search

**On the slide:**

- •  Survivors found — share of all survivors found. Higher is better.
- •  Map covered — share of open squares looked at at least once. Higher is better.
- •  Time to finish — steps to find everyone, averaged only over missions that finished. Lower is better.
- •  Repeated looking — share of looks at squares already covered. Lower is better.
- •  Bumps — average collisions (crashes) per mission. Lower is better.

**Visual:** the five score lines themselves (large type).

**Speaker notes:** Redundant exploration is the formal name for repeated looking: retracing or standing still makes it worse. Two cautions: time-to-finish leaves out unfinished missions, so we always also report how many were left out; and every score is an average over many maps, reported with its spread, because single maps vary a lot.

---

## Slide 8 — Part 2: teaching by trial and error

**On the slide:**

- •  Policy = the learned rule-book: turns what a drone sees into its next move.
- •  Reward = points for good behaviour: +10 survivor, +0.1 new square, −0.01 per step, −0.5 bump.
- •  Reinforcement learning = learning from rewards: try moves, collect points, keep what worked better.
- •  The headline runs got no extra tweaks and no crossing out of illegal buttons in these recorded runs / by default (opt-in masked variant only, per `docs/adr/0003-legal-move-masking.md`).
- SEE / notebook + sensor
- →
- ACT / pick a move
- →
- POINTS / reward
- →
- LEARN / adjust rule-book
- →
- REPEAT / 300,000 steps

**Visual:** five-box training-loop diagram at the bottom — SEE → ACT → POINTS → LEARN → REPEAT (in the slide text below).

**Speaker notes:** The formal method is MAPPO-style PPO: every drone shares one rule-book, and a coach (the critic) that only exists during training estimates how good a situation is. At test time there is no coach and no planner — each drone runs the rule-book on its own notebook. In these recorded runs / by default no action mask is used, so the policy can still collide and must learn to avoid the bump penalty; the later opt-in masked variant (`legal_move_masking`, default off, ADR-0003) is variant-tagged in checkpoint metadata so it cannot be silently interchanged with the unmasked policy. Masking parity, if asked: crossing out illegal buttons would only give the learner the one-step legality the planner already gets by construction, never extra map knowledge.

---

## Slide 9 — How we trained and tested fairly

**On the slide:**

- •  Three map sizes: small 16×16, medium 20×20, big 24×24 — drones learned separately for each size.
- •  We kept the saved rule-book that scored best on mock-exam maps (checkpoint selection: choosing which saved snapshot to keep).
- PRACTICE / (training maps) / drones learn here
- MOCK EXAM / (validation: 30 maps) / pick the saved version
- FINAL EXAM / (test: 100 maps) / final score only
- Test maps were never used for training or for picking the saved version. They were evaluated historically for earlier versions — disclosed, not hidden.  ·  Source: docs/semester-project-report.md §4.

**Visual:** three diagram boxes — PRACTICE / MOCK EXAM / FINAL EXAM (in the slide text below), plus the small-print disclosure line.

**Speaker notes:** Split hygiene in one line: test maps were never used for training, tuning, or picking the saved version; they were evaluated historically for earlier policies, and we disclose that instead of calling them pristine. Checkpoint selection in plain words: training saves snapshots of the rule-book many times, and we kept the snapshot that scored best on mock-exam maps first — order: most survivors found, then most ground covered, then fastest finish, then earliest snapshot. Finishing whole missions was not part of that pick — remember that on slide 13.

---

## Slide 10 — Campaign: what we tried on the big map

**On the slide:**

- P1 (close-up view) rose 33.9% → 54.4% — still well below the 78.9% baseline target.

**Visual:** embedded chart `docs/viva-slides-assets/chart-campaign-hard-large-detection.png`.

**Speaker notes:** Validation means mock-exam maps only: 30 maps, three training runs each, 300,000 steps per run, one change at a time from the P0 control. P1 adds a 15x15 close-up cut from the drone's own notebook, centred on the drone. P1 is the accepted candidate, not the documented default. Source: report section 3.3, recorded in issues 22 and 23. The best bar, P1+P3 at 60.0%, was still rejected — slide 11 says why.

---

## Slide 11 — What worked, what failed — and why

**On the slide:**

- •  P1 close-up view — ACCEPTED candidate: big-map survivors found 33.9% → 54.4%, finished missions 0% → 8.9%.
- •  P3 steadier learning updates — ACCEPTED on its own (big map: 46.1%).
- •  P2 close-up + direction scoring — rejected: drones kept reversing, 88.8% back-and-forth moves.
- •  P4 longer look-ahead learning — rejected: worse everywhere.
- •  P6 extra coach summaries, and the P1+P3 combo — rejected: combo broke a guardrail, big-map finishes fell 8.9% → 2.2%.

**Visual:** the five verdict lines themselves (large type).

**Speaker notes:** A guardrail (safeguard) is a limit we promised not to cross. Formal names if asked: P3 is advantage normalization plus separate clipping; P4 lengthens the learning look-ahead (discount 0.995, GAE lambda 0.975); P6 gave the training-only coach extra summaries of the remaining search. P1+P3 found more survivors on average but finished fewer whole missions, so the combo was rejected even though its parts were each accepted alone. P2 even had the best small-map numbers; it was rejected for the hard maps, where the reversing wasted the mission. Rejections are findings, not omissions.

---

## Slide 12 — Final exam: survivors found on held-out maps

**On the slide:**

- Legacy learned matches the planner only on the small map. P1 candidate is closer, still behind on the big map.

**Visual:** embedded chart `docs/viva-slides-assets/chart-heldout-test-detection.png` (disclosure printed on the chart).

**Speaker notes:** Held-out means final-exam maps the training never used: 100 maps per size. Detection only on this chart: small map baseline 79.7%, legacy learned 78.4%, P1 candidate 79.1%; medium 77.2%, 50.9%, 77.2%; big 79.2%, 34.7%, 53.8%. Legacy learned is the headline (the documented default); P1 is second and labelled a candidate, not the default. For coverage, P1 scored 80.3%, 77.1%, 59.2% against baseline 79.7%, 75.5%, 77.3% — at or above baseline on small and medium maps, well below on the big map. The historical-use disclosure is printed on the chart and slide 9.

---

## Slide 13 — The honest weakness: finishing big missions

**On the slide:**

- •  Finding most survivors is not finishing — everyone must be found.
- •  Our snapshot-picking rule never rewarded finishing whole missions.

**Visual:** embedded chart `docs/viva-slides-assets/chart-hard-large-completion-gap.png`.

**Speaker notes:** Two likely causes, stated plainly. One: the learned rule-book reacts step-by-step, while the planner works out a whole route to the frontier — on a big map reacting wastes steps. Two: snapshots are picked by survivors-found first, so a snapshot can win while rarely finishing. Issue #23 did not publish P1 test completion at the presentation freeze, so the original chart shows none — the validation bars on the left already show the gap honestly.

---

## Slide 14 — Side experiment — outside the rules

**On the slide:**

- OUTSIDE THE CONTRACT — side experiment only, not a headline result
- •  Crossing out illegal buttons = action masking: hiding moves that are illegal before choosing.
- •  Validation maps, legacy (pre-P1) rule-book style: big-map survivors found 36.3% → 63.1% when crossing-out was used consistently.
- •  Not masking-vs-nothing: v1 crossed out only when acting; v2 also during training.
- •  Caveat: bumps fell partly by construction — illegal moves were already crossed out.
- 36.3% / greedy-only
- →
- 63.1% / consistent
- validation only

**Visual:** amber OUTSIDE-THE-CONTRACT banner at the top, and 36.3% → 63.1% boxes at the bottom (in the slide text below).

**Speaker notes:** Keep every label on this slide if challenged: outside the contract, validation only, legacy (pre-P1) architecture, and the older learning-rate change is in its history. Masking parity spoken answer: the planner only ever steps on known-open squares, so one-step legality is already built in for it; masking would give the learner that same legality, not extra knowledge or a planner — and bump reductions under masking are partly by construction. Since that historical experiment, spec #25 / ADR-0003 has permitted crossing out only as an opt-in, default-off variant (`docs/adr/0003-legal-move-masking.md`); its campaign numbers are in `docs/issue25-masked-campaign-results.md` and are not headline results on this slide.

---

## Slide 15 — What we would do next (in order)

**On the slide:**

- •  1. Cross out illegal buttons the same way in training and acting — now permitted only as the opt-in, default-off masked variant (ADR-0003, spec #25), not in the headline runs.
- •  2. Give the notebook a short memory — where it just came from, recent visits — cheap first; a bigger order-remembering memory only after.
- •  3. Learn by copying the planner on practice maps first, then train as now (needs permission).
- •  4. Add extra individual bonus points in training — last, because they can reward pointless wandering (needs permission).
- •  5. When picking the saved rule-book, also reward finishing whole missions (needs permission).

**Visual:** the five ranked lines themselves (large type).

**Speaker notes:** The ranking follows issue 23 exactly: masking, cheap memory then recurrent (GRU) memory, imitation pretraining, reward bonuses, completion-aware picking. Within the current rules we would also split P3 into its two pieces on top of P1, try a larger 21x21 close-up, try gentler learning rates, and run a longer-budget study. Since issue 23, masking permission was granted only in the bounded ADR-0003 / spec #25 form (opt-in, default off; see slide 14 notes); the other items are not claimed as done.

---

## Slide 16 — Takeaways

**On the slide:**

- •  The hand-written planner is still strongest overall — especially on big maps.
- •  Learning works: bumps fell sharply and the small map is near parity, but it does not yet beat the planner.
- •  Biggest single gain: a close-up of the drone's own notebook (P1 candidate — not the new default).
- •  Weak spots, plainly: finishing big missions, and picking snapshots from only 30 mock-exam maps.
- •  Reproduce: uv run pytest  ·  uv run python scripts/run_demo.py  ·  full commands in README.md  ·  opt-in masked variant: `docs/adr/0003-legal-move-masking.md` (headline unmasked results unchanged)

**Visual:** the takeaway lines themselves (large type).

**Speaker notes:** Close honestly: the learning pipeline, evaluation, and comparisons are complete and reproducible, and the evidence says the hand-written planner still wins overall. The campaign shows which single change helped most, and what to try next. Thank you — questions welcome, including on the disclosures: test maps were historically evaluated before, P1 is a candidate not the default, and the side experiment sits outside the contract.

