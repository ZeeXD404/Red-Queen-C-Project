# Stage 6.4 Multi-Hop Relational Reasoning

## Implementation Summary
Implemented in `include/redqueen/reasoning/multi_hop_reasoner.hpp` and `src/reasoning/multi_hop_reasoner.cpp`.

### Typed Knowledge & Relation Algebra
- Every edge (`TypedKnowledgeEdge`) records `subject`, `subject_type`, `relation`, `object`, `object_type`, `confidence`, `has_conflict`, `resolved`, `preconditions`, and `effects`.
- `RelationTypeSchema` classifies each relation's transitivity, domain/range compatibility, and polarity/conflict partners (`causes` vs `prevents`, `enables` vs `blocks`).
- Non-transitive relations such as `near` or `friend_of` are rejected beyond hop 1 when `ablation.enable_transitivity_checks = true`.

### Intermediate State Tracking & Preconditions
- Each search node carries active state tags (`initial_state_tags` augmented by edge `effects`).
- Edges declaring `preconditions` are pruned when those tags have not been satisfied by prior state or effects along the current chain (`precondition_rejected` counter).
- Setting `ablation.enable_intermediate_state_tracking = false` reproduces blind shortcut chaining failure (`S08_missing_bridge_and_precondition` drops from 5/5 to 0/5).

### Contradiction, Ambiguity & Confidence Calibration
- Opposite-polarity chains or conflicting edges increment `contradiction_detected` and reduce path utility or trigger abstention (`ContradictoryEvidence`).
- Distinct competing terminal conclusions within `ambiguity_margin` abstain with `AmbiguityDetected`.
- Confidence attenuates strictly across depth (`calibrated_confidence` over 4-hop paths remains strictly bounded below single-edge confidence).

## Measured Results (`stage6_4_benchmark_suite` & `test_stage6_4_multihop_transfer`)
- `MH-01` through `MH-06`: **9/9 multi-hop unit/contract checks PASS**.
- `S01_two_hop_inference` (Arm A, 5 seeds x 4 trials): **100.00%** accuracy.
- `S02_three_and_four_hop_inference` (Arm A, 5 seeds x 4 trials): **100.00%** accuracy with full provenance chain length equal to `hops_used`.
- `S04_non_transitive_rejection`: **5/5 PASS** in Arm A vs **0/5** in `E_No_Transitivity_No_Type`.
- `S06_contradictory_evidence` & `S07_ambiguous_competing_paths`: **5/5 PASS** abstention in Arm A.
