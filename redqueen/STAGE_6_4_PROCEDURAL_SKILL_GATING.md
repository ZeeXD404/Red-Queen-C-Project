# Stage 6.4 Procedural Skill Gating

## Implementation Summary
Implemented in `include/redqueen/engine/procedural_gating.hpp` and `src/engine/procedural_gating.cpp`.

### Enriched `ProceduralSkill` Contract
Preserves all existing `ProceduralSkill` fields (`id`, `rel_goal_dir`, `rel_subgoal`, `first_action`, etc.) and adds:
- `name`, `source_domain_id`
- `preconditions`, `required_context`, `constraints`, `known_failure_conditions`
- `required_budget`, `confidence`, `validation_ema`, `success_count`, `failure_count`, `active`

### Six-Check Skill Gate (`evaluate_skill_gate`)
Every candidate procedural skill undergoes six explicit checks against `SkillGateContext`:
1. **Preconditions check**: Required tags must be present in `context_tags` or `observed_intermediate_states`.
2. **Context alignment check**: `required_context` tags and goal-delta cosine direction match.
3. **Resource budget check**: `available_budget >= skill.required_budget` (defers cleanly if insufficient).
4. **Known failure & constraint check**: Blocks skills whose `known_failure_conditions` match active tags or violate `active_constraints` (`Reject`).
5. **Cross-domain structural transfer validation**: Cross-domain skills require a validated `TransferCandidate` (`Apply` or `Adapt`) and adapt `rel_subgoal` via `adapted_subgoal_rel`.
6. **Epistemic uncertainty check**: High uncertainty (`epistemic_uncertainty`) triggers `RequestMoreInformation` rather than blind skill execution.

Online post-outcome feedback updates `validation_ema`, `confidence`, `success_count`, and `failure_count` via `record_skill_validation_outcome()`.

## Verification Results
- `PG-01a..e`: **5/5 PASS** covering `Approve`, `Reject`, `Defer`, `RequestMoreInformation`, and `Adapt`.
- `S12_procedural_skill_gating`: **5/5 PASS** across all seeds in Arm A vs **0/5** in `H_No_Skill_Gating`.
- `CL-64-01a/b`: Inside `RedQueenAgent::deliberate_step()`, gated rejection of unsafe skill `id=10` (`hazard_zone`) and selection of safe skill `id=11` with post-outcome skill update verified.
