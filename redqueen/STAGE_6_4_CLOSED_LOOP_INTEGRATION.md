# Stage 6.4 Closed-Loop Integration

## Integration inside `RedQueenAgent`
Stage 6.4 connects multi-hop reasoning, structural transfer, and procedural skill gating directly into `RedQueenAgent::deliberate_step()` and `RedQueenAgent::plan_autonomous_subgoals()` (`include/redqueen/engine/red_queen_agent.hpp`, `src/engine/red_queen_agent.cpp`):

1. **Pre-Outcome Deliberation (`deliberate_step`)**:
   - **Stage 4b (Multi-Hop Relational Search)**: When `reasoning_query_subject` / `reasoning_query_goal` are supplied (or active relational context exists), `MultiHopReasoner` evaluates candidate multi-hop paths using the configured `multi_hop_mode` and ablation flags, updating `multi_hop_invoked`, `multi_hop_found`, `multi_hop_hops_used`, `multi_hop_conclusion`, `multi_hop_confidence`, and `DecisionTrace`.
   - **Stage 6b.2 (Structural Transfer & Skill Gating)**: When `has_target_structure` and `allow_structural_transfer` are enabled, `StructuralAdapter::find_best_transfer()` aligns stored source schemas against `target_structure`. Registered `ProceduralSkill` candidates are then evaluated through `evaluate_skill_gate()`, rejecting unsafe/mismatched skills and selecting or adapting validated ones into `planned_action` / subgoal planning (`plan_autonomous_subgoals()`).
   - **Zero Future-Target Leakage**: Prediction (`output_prediction`) and action planning (`planned_action`) complete strictly before `input.target` is inspected.

2. **Post-Outcome Revision**:
   - After outcome prediction error is observed against `input.target`, `StructuralAdapter::record_transfer_outcome()` and `record_skill_validation_outcome()` update the historical transfer ledger and procedural skill validation EMA (`post_outcome_transfer_updated`, `post_outcome_skill_updated`).

## Verification
- `CL-64-01a/b` (`test_stage6_4_multihop_transfer`): Identical pre-outcome `output_prediction` and `planned_action` (`|diff| < 1e-12`) across divergent future targets; post-outcome transfer & skill updates verified.
- `S14_closed_loop_agent_learning` & `S15_zero_leakage_and_budget`: **5/5 PASS** across seeds `6401..6405`.
- Stage 6.3.2 closed-loop regressions (`stage6_3_2_closed_loop` in release, scalar, debug, sanitize): **ALL PASS**.
