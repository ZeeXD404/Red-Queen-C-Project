# Stage 6.4 Structural Transfer & Negative Transfer Prevention

## Implementation Summary
Implemented in `include/redqueen/reasoning/structural_transfer.hpp` and `src/reasoning/structural_transfer.cpp`.

### Explicit Metric Separation
`StructuralAdapter::align_and_evaluate` computes four distinct metrics:
1. `surface_similarity`: Entity label overlap, raw feature similarity, and unaligned delta similarity.
2. `structural_similarity`: Degree-compatible, edge-preserving role bijection score across source and target graph topologies.
3. `functional_equivalence`: Role-aligned edge weight, causal sign flow, and transform-delta magnitude/direction consistency.
4. `causal_equivalence`: Sign/polarity preservation and precondition-effect consistency along aligned causal edges.

### Constraint Validation & Negative Transfer Guard
- Bounded backtracking search finds a constraint-preserving role bijection between source schema nodes and target graph nodes (`role_mapping`).
- Transfers are classified into `Apply`, `Adapt`, `RejectNegativeTransfer`, or `DeferInsufficientStructuralMatch`.
- When `enable_negative_transfer_guard = true`, `RejectNegativeTransfer` fires on:
  - Causal polarity inversions along aligned edges (even when `surface_similarity > 0.90`).
  - Target constraint / schema invariant violations (e.g. `violates:low_emission` under `low_emission`).
  - Low historical validation outcomes recorded via `record_transfer_outcome()`.

## Empirical Verification (5 Held-Out Seeds)
- `ST-01` & `ST-02` unit tests: **PASS** (OOD renamed/shifted graph transfers cleanly; identical-surface inverted-polarity graph rejected).
- `S09_structural_transfer_renamed_ood`: **5/5 PASS** in Arm A (`mean_score = 0.898065`, `structural_similarity >= 0.80`, `causal_equivalence >= 0.80`).
- `S13_ood_heldout_structure_generalization`: **5/5 PASS** in Arm A (`mean_score = 0.911417`) vs **0/5** in `I_No_Structural_Transfer`.
- `S10_structural_transfer_constraint_check` & `S11_negative_transfer_misleading_surface`: **5/5 PASS** rejection in Arm A vs **0/5** (false positives accepted) in `G_No_Negative_Transfer_Guard`.
