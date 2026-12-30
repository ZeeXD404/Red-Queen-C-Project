# Phase 1.1.4 — Rule Revision & Distribution Shift Adaptation

## Shift Experiment Design
1. In Domain 1, `(r_c, r_d) -> r_c2_tgt` is discovered natively and installed in `MkbConceptStore`.
2. In Domain 3 (shift regime), 6 consecutive triples present `(A -r_c-> B -r_d-> C)` paired with **`Negated(A -r_c2_tgt-> C)`**, **`Affirmed(A -r_shift_tgt-> C)`**, and explicit online outcome feedback `record_rule_outcome(k1, false, step)`.
3. `run_discovery_cycle()` executes again.

## Verified Outcome (all 5 seeds)
- `old_rule_uninstalled = true` (`(r_c, r_d) -> r_c2_tgt` transitioned `Active -> Revised -> Rejected`, removed from `BinaryRelationType::compositions`).
- `new_rule_installed = true` (`(r_c, r_d) -> r_shift_tgt` promoted `Proposed -> Active`, installed into `BinaryRelationType::compositions`).
- `shift_adapted = true`.
- Contrast: `FixedRule` baseline cannot uninstall the stale rule or learn `r_shift_tgt` (`shift_adapted = false`).
