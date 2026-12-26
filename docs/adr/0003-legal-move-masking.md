# Legal-move masking as an opt-in variant

**Date:** 2026-12-27

**Status:** Accepted. Supersedes ADR-0002 in part — only its "no action masking" clause. All other parts of [ADR-0002](0002-mappo-pytorch.md) remain in force.

Legal-move masking is permitted as an opt-in, default-off variant of the learned policy (`legal_move_masking`). Unmasked P1 is the accepted campaign candidate and the incumbent for this comparison. The committed defaults (legacy actor, `legal_move_masking: false`) and all prior results are unchanged.

## Context

Spec #25 ran a side experiment — P1 plus legal-move masking (`p1_masked`) — to measure what ADR-0002's "no action masking" rule and the Part 2 specification (#11, story 13) cost the learned policy. The experiment began explicitly out-of-contract: it changed neither ADR-0002, the Part 2 specification, nor any committed default. The maintainer has since approved the full formal supersession path tracked in #23, and this ADR records that decision.

The masking definition is consistent and sensor-window-only. A move is masked only when its target cell, judged from the drone's current sensor window, is a visible wall, is occupied by a visible other drone, or falls outside the map. Cells beyond the sensor window are never masked, stay is always legal, and masking is applied consistently in stochastic rollout sampling, PPO log-probability evaluation during updates, and deterministic greedy action selection. The environment is unchanged: collision, sensing, reward, and termination semantics are exactly as before, and simultaneous same-target conflicts remain possible.

## Evidence

The masked campaign followed the existing P1 protocol: 300,000 completed environment steps per run, training seeds 0–2, all three presets (nine runs), checkpoint selection on the validation split only (seeds 5000–5029, lexicographic best-validation selection as for P1), judged against the existing P1 campaign runs as incumbent by the existing Part F aggregation and acceptance machinery. The masked configuration (`configs/experiments/p1_masked.yaml`, `legal_move_masking: true`, ego actor) is otherwise identical to `p1_ego.yaml`.

Verdict: **accepted** against the P1 incumbent, with seed support [0, 1, 2] for the claimed improvement. The predeclared claimed improvement — `hard_large` survivor detection ≥ 0.06 over P1, recorded on #25 before launch — measured **+0.275926** (masked 0.8204 vs P1 0.5444, all three seeds supporting).

Per-preset validation means (masked vs P1 incumbent; full numbers, including collisions and the aggregator output, are in [`docs/issue25-masked-campaign-results.md`](../issue25-masked-campaign-results.md)):

| Preset | Survivor detection | Exploration coverage | Mission completion |
|---|---|---|---|
| `default` | 0.9000 vs 0.8148 (+0.0852) | 0.8670 vs 0.8214 (+0.0456) | 0.7778 vs 0.5889 (+0.1889) |
| `hard_medium` | 0.9311 vs 0.7667 (+0.1644) | 0.8482 vs 0.7716 (+0.0767) | 0.7333 vs 0.3778 (+0.3556) |
| `hard_large` | 0.8204 vs 0.5444 (+0.2759) | 0.8117 vs 0.5780 (+0.2337) | 0.3889 vs 0.0889 (+0.3000) |

## Caveat

Collision-frequency reduction is partly attributable to the mask by construction: the masked policy cannot select moves into visible walls, visible occupied cells, or out of the map, so one major collision source is removed by design rather than learned away. The detection, coverage, and completion gains are therefore the effect of consistent legality information — the same one-step legality the Baseline explorer's planner has by construction — not learned collision avoidance. Simultaneous same-target moves remain mask-legal and remain Collisions, so the mask does not eliminate collisions.

## Decision

- **Supersession scope:** ADR-0002 is superseded in part only. Its "no action masking" clause (Decision, Algorithm bullet) no longer applies to the opt-in masked variant. Everything else in ADR-0002 — MAPPO-style parameter-sharing PPO with a centralized critic, no reward shaping, no recurrent layers in the default contract, and the rest of the Part 2 method — remains in force.
- **Opt-in variant:** Masking is permitted only as the opt-in variant `legal_move_masking`, default OFF, using the sensor-window-only definition above. The masked variant is configured by `configs/experiments/p1_masked.yaml` (`legal_move_masking: true`).
- **Default unchanged:** The default actor remains `legacy`, with masking off. [`configs/training_default.yaml`](../../configs/training_default.yaml) and the other committed defaults are unchanged, unmasked behaviour is unchanged, and all prior results — including the unmasked P1 candidate and headline Part 2 numbers — are unchanged.
- **Checkpoint tagging:** Masked checkpoints are variant-tagged in their metadata (`legal_move_masking`), and loading with a mismatched variant fails clearly, so masked and unmasked policies cannot be silently interchanged.

## Consequences

- Defaults and headline results are unchanged: legal-move masking is an explicitly labelled opt-in variant, never a replacement for, or silent addition to, the default unmasked contract. Masked numbers must not be quoted as contract-clean headline results.
- The Part 2 specification extension (#11) is recorded by comment on #11, referencing this ADR and the numbers package.
- Test-split numbers for the masked variant, if reported, come only from a one-time frozen final evaluation disclosed as final evaluation only — never from tuning or checkpoint selection — and are appended to the numbers package ([`docs/issue25-masked-campaign-results.md`](../issue25-masked-campaign-results.md)).
- Masked checkpoints stay variant-tagged with mismatched loads failing, preserving the separation between the default unmasked contract and the masked variant.
