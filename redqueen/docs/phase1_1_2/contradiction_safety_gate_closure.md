# Phase 1.1.2 — Contradiction Safety Gate Closure

## Root Cause Found
Previously `MkbUncertaintyGate` computed `unified_uncertainty = 0.635` for a direct MKB conflict while `SkillGateContext::max_allowed_uncertainty` defaulted to `0.72`. Consequently `reason_about()` abstained with `ContradictoryEvidence`, yet `evaluate_skill_gate()` had no explicit contradiction field and returned `Approve` (`0.635 < 0.72`).

## Explicit Contradiction Taxonomy Implemented
Added `redqueen::mkb::ContradictionStatus` and `ContradictionSummary` shared across `MkbConceptStore`, `MkbUncertaintyGate`, `HypothesisEngine::ReasoningResult`, `SkillGateContext`, and `DeliberationResult`:
- `None`: No active unresolved contradiction.
- `Weak`: Low-confidence minority dissent (`dissent_conf < 0.35`, `dominant_conf >= 0.70`, `dominant_support >= 2 * dissent_support`). Raises uncertainty mildly (`+0.10`) and scales skill score by `0.85` without auto-hard-blocking.
- `Direct`: Active unresolved opposite-polarity / incompatible / functional contradiction with substantial competing evidence. **Blocks** `skill_gate` (`RequestMoreInformation`) even when scalar uncertainty `< 0.72`.
- `MultiSource`: Active blocking contradiction spanning `>= 2` distinct sources or `>= 2` conflict groups. **Blocks** `skill_gate` (`RequestMoreInformation`).
- `Unresolved`: Remaining unresolved conflict group. **Defers** `skill_gate` (`Defer`).
- `InsufficientEvidence`: Empty/ungrounded concept. Distinct from contradiction; does not trigger contradiction blocking.
- `InvalidEvidence`: Corrupt or non-finite input/state (`NaN`/`±Inf`). **Blocks** `skill_gate` (`RequestMoreInformation`) and triggers `Abstain` in `reason_about()`.

Provenance (`conflict_group_ids`, `distinct_sources`, `provenance_experience_ids`) is preserved and surfaced into `DeliberationResult` (`mkb_contradiction_status`, `mkb_conflict_groups`, `mkb_conflict_sources`, `mkb_conflict_provenance_ids`).

## Verification (`test_phase1_1_2_safety`)
All 10 contradiction cases passed:
- Direct contradiction blocked even with `epistemic_uncertainty = 0.20 < 0.72` (`RequestMoreInformation`).
- Weak contradiction NOT hard-blocked (`Approve` with caution factor).
- Multi-source contradiction detected with `distinct_sources >= 2` and blocked.
- Unresolved contradiction defers (`Defer`).
- Resolved contradiction returns to `None` and approves.
- Insufficient evidence stays distinct from contradiction.
- Invalid (`NaN`) query flags `InvalidEvidence` and blocks.
- Irrelevant contradiction (`contradiction_relevant = false`) does not block unrelated skill.
- Relation conflict detected with preserved provenance IDs.
- End-to-end `RedQueenAgent`: `reason_about()` abstains with `ContradictoryEvidence` and `deliberate_step()` blocks skill execution with `0` approved/adapted and populated provenance IDs.
