# Phase 1.1 — MKB Compositional Generalization & 2-Hop Composition Repair Report

**Source Fingerprint:** `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc`  
**Raw Evidence Log:** `redqueen/logs/phase1_1/compositional_generalization.json`  
**Code Under Test:** `SemanticDecoder::reason_multi_hop()` in `src/mkb/mkb_decoders.cpp`

---

## 1. Root Cause Fixed in `reason_multi_hop()`

In Phase 1, `SemanticDecoder::reason_multi_hop()` suffered from two structural bugs when evaluating 2-hop composition rules `(R1, R2) -> R_comp` for query `(src, query_rel, target)`:
1. Non-transitive `R1` or `R2` was blocked immediately on hop 1 unless `edge_rt == query_rt`, preventing valid 2-hop compositions such as `(PARENT_OF, SIBLING_OF) -> AUNT_UNCLE_OF`.
2. Partial 1-hop hits reaching `target` directly via `R1` could be accepted even when `R1 != query_rt`, and `confidence_decay` from the `BinaryCompositionRule` was not applied properly to the 2-hop path score.

**Phase 1.1 Fix (`src/mkb/mkb_decoders.cpp`):**
- Track explicit composition traversal state (`has_pending_comp` and `pending_first_rel`) in BFS queue entries.
- On hop 1 (`!cur.has_pending_comp`), traverse either matching `query_rt` (`is_transitive`) OR any relation `R1` that initiates a registered `BinaryCompositionRule(R1, *, query_rt)`, without allowing a 1-hop `v == target` shortcut when `edge_rt != query_rt`.
- On hop 2 (`cur.has_pending_comp`), require `edge_rt == R2` for `(cur.pending_first_rel, R2) -> query_rt` and apply `rule.confidence_decay`, resetting pending composition state once completed (`has_pending_comp = false`).

---

## 2. Zero-Leakage Multi-Seed Compositional Evaluation (`compositional_generalization.json`)

Evaluated across **5 seeds** (`[101, 202, 303, 404, 505]`) with strict train/test separation (`zero_target_leakage = true` — test targets, inherited attributes, and held-out relation combinations are never inserted into the store prior to inference):

| Metric | Result (5 Seeds) | Notes |
|---|---|---|
| `seen_pair_acc` | **`1.000000 ± 0.000000`** | Direct observed training relations |
| `unseen_pair_same_rel_acc` | **`1.000000 ± 0.000000`** | Held-out transitive entity pairs (`A -> B -> C` via unseen `A, C`) |
| `unseen_relation_combo_acc` | **`1.000000 ± 0.000000`** | Novel `(R1, R2) -> R_comp` compositions on unseen entity pairs |
| `compositional_attr_inherit_acc` | **`1.000000 ± 0.000000`** | Inherited `IS_A` + property composition without explicit child copy |
| `compositional_target_mse_ok` | **`1.000000`** | Zero target leakage continuous composition check |
| `conflict_abstention_acc` | **`1.000000`** | Conflicting evidence & unknown queries abstain cleanly |
| `novel_vs_memorized_acc` | **`1.000000`** | Distinguishes novel unlinked pairs (`false` / no path) from valid compositions |
| `total_abstentions` / `total_failures` | **`20` / `0`** | Calibrated abstention across all 5 seeds |
