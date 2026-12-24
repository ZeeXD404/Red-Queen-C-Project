# Red Queen — Iteration 2 Reengineering Report

All edits were minimal, root-cause-driven, general (zero domain hints), and verified via `-Wall -Wextra -Wpedantic -Werror`, `-mno-avx2`, ASan+UBSan, and full experiment regression.

## Fix 1 (P0): Premature Discrete Mode-Switch Subgoal Completion
- **Location**: `redqueen/src/engine/red_queen_agent.cpp:2032-2036`
- **Problem**: In `exp_g_20seeds_unseen`, `seed=108` failed (`latch=0`, `dist=1.65745`, `ret=-34.7536`).
- **Root Cause**: The completion guard `(norm_dist < 0.38 && sub_dist_now < 0.65)` lacked `!active_subgoal_is_switch_`. At `t=2`, the agent was `0.629` units from the switch waypoint while the discrete mode remained unflipped, falsely marked the switch subgoal complete, and jumped toward the blocked goal.
- **Change**: Added `!active_subgoal_is_switch_` to both continuous-distance completion clauses so switch subgoals only complete when the discrete mode actually flips (or is already satisfied).
- **Regression Verification**: `exp_g_20seeds_unseen` `latch_rate` increased from `0.95` (19/20) to **`1.000` (20/20)**; `mean_dist` dropped `0.146201 -> 0.128239`; mean return improved `-15.3646 -> -13.2486`. (`seed=108` now passes; a separate late-stage trajectory `seed=114` reaches `latch=1` with `dist=1.26685`.)
- **Side Effects**: None on non-switch subgoals; `exp_d` remains 10/10 (`-13.4108`, `dist=0.038694`).

## Fix 2 (P0): Fabricated `+10.0` Mode-Switch Subgoal Gain
- **Location**: `redqueen/src/engine/red_queen_agent.cpp:2735-2758`
- **Problem**: `plan_autonomous_subgoals()` ignored the return value of `eval_subgoal(graph_seeds[0], ...)`, unconditionally assigned `best.imagined_total_score = direct_total + 10.0`, and called `record_procedural_skill(..., 10.0)`.
- **Root Cause**: Hardcoded optimistic constant substituted for an actual evaluated score margin.
- **Change**: Captured `sw_score = eval_subgoal(...)`, verified `std::isfinite(sw_score)`, stored the honest `sw_score` as `best.imagined_total_score`, and called `record_procedural_skill()` only when `honest_gain = sw_score - direct_total > 0.5`.
- **Regression Verification**: `iter2_reliability_audit` Pair E confirms `fake_plus_ten=0`.
- **Side Effects**: Procedural skills are no longer polluted with fabricated `+10.0` expected gains.

## Fix 3 (P0): Degenerate Subgoal Filtering & Replan Budget Starvation
- **Location**: `redqueen/src/engine/red_queen_agent.cpp:2095-2102`, `2831-2905`; `redqueen/experiments/open_ended_discovery_suite.cpp:500,510`
- **Problem**: In `test_e_composite_unseen_problem`, failing seeds wasted replans on no-op waypoints (`<0.05` from current position) or the blocked goal itself, then froze once `subgoal_replans_` hit `6`. Also, `test_e` called `record_transition()` immediately before `learn_trajectory()` (which already calls `record_transition()` at `world_model.cpp:464`), double-recording every offline transition.
- **Change**: Added `is_valid_subgoal()` rejecting non-switch candidates within `0.28` of `current_obs` or within `0.30` of `final_goal` when `direct_risk >= 0.25`. Extended bounded replan budget from `6` to `10` with a stagnation/sharp-negative-reward gate after `6`. Removed duplicate `record_transition()` (and unused `prev` variable) in `open_ended_discovery_suite.cpp`.
- **Regression Verification**: Removing duplicate transitions honestly exposed an existing anisotropic risk-kernel bleed in `LatentWorldModel::estimate_segment_risk()`, causing `test_e` to move from `3/5` to **`2/5` (`FAIL`)** (`seed=9554`, `9660`, `9713`). We did not re-introduce double-recording or lower thresholds.
- **Side Effects**: Higher fidelity empirical edge counts in `test_e`.

## Fix 4 (P1): Hidden `step_count_` Side-Effect Mutations
- **Location**: `redqueen/src/engine/red_queen_agent.cpp:2458, 2519, 2616, 2752, 2914`
- **Problem**: Helper methods (`solve_math`, `infer_relational_operator`, `plan_with_subgoals`, `plan_autonomous_subgoals`) executed `++step_count_` during `working_memory_.write_slot()`, silently double-incrementing `step_count_` during `deliberate_step()`.
- **Change**: Passed `step_count_` without incrementing inside helper methods.
- **Regression Verification**: `iter2_reliability_audit` Pair B (`step_delta=0`), Pair E (`step_delta=0`), and Pair G (`step_count=12` after exactly 12 deliberation steps).
- **Side Effects**: None; `stage11`, `red_queen_lab`, `open_ended_eval`, and `test_v2_adaptive` all pass.

## Fix 5 (P1): RLS Covariance Symmetry & PSD Preservation
- **Location**: `redqueen/src/simulation/world_model.cpp:289-329, 1485-1529`
- **Problem**: `rls_P_` used element-wise `std::clamp(upd, -2.0, 2.0)` and `dyn_P_` clamped diagonal elements at `10.0` without scaling off-diagonals. Both operations break symmetry and positive-definiteness (PSD).
- **Change**: Added non-finite reset guards, exact symmetrization `0.5*(P + P^T)`, and congruence-preserving diagonal capping `P <- D * P * D` (`d_i = sqrt(cap / P_ii)` when `P_ii > cap`), which mathematically preserves symmetry and PSD.
- **Regression Verification**: `test_v2_adaptive` RLS drift test passes (`d_rls=0.179978 < d_no_rls=0.210741`); `long_run_400_memory_rls_stress` passes with extreme inputs (`all_fin=1`, `live_delta=0`).
- **Remaining Disclosed Issue**: `rls_P_` initialization remains `5.0` in ctor/`reset_state()` vs `0.25` in `observe_initial()` (20x difference for warm episode starts); left unchanged pending dedicated dynamics calibration.

## Fix 6 (P1): Unconditional Simulation Credit & Unbounded `AUTO_SUBGOAL` VSA Growth
- **Location**: `redqueen/src/engine/red_queen_agent.cpp:1860, 2078-2081, 2340-2342, 2918-2929`
- **Problem**: `chan_grad[2] += 0.35` unconditionally rewarded the simulation gain channel whenever `used_world_model_sim` was true, regardless of progress. `plan_autonomous_subgoals()` also unconditionally accumulated into fixed key `"AUTO_SUBGOAL"` in `vsa_kb_` without norm capping.
- **Change**: Captured realized `sim_progress = prev_goal_dist_ - goal_dist_now` prior to updating `prev_goal_dist_` and replaced `+0.35` with `std::clamp(0.6 * sim_progress, -0.25, 0.35)`. Restricted `"AUTO_SUBGOAL"` accumulation to `best.subgoal_used` with soft write scaling (`0.5` / `0.25`) and norm capping at `16.0`.
- **Regression Verification**: `exp_d` (10/10), `exp_g` (19/20, `latch_rate=1.0`), `exp_11_3`, `exp_11_8`, and `iter2` Pair E all pass.
- **Side Effects**: Slightly altered closed-loop credit trajectory without regressing `exp_d` or `exp_g`.

## Fix 7 (P1 — Honesty Fix): Unmasked `exp4` L3 Task A Retention Check
- **Location**: `redqueen/experiments/invention_and_emergence_lab.cpp:618`
- **Problem**: `const bool l3_ok = std::isfinite(mse_a_ret) && (mse_b_adapt < 0.85);` never checked whether Task A was actually retained, falsely reporting `PASS` while `L3_taskA_retention_mse=1.55564`.
- **Change**: Strengthened to `std::isfinite(mse_a_ret) && (mse_a_ret < 0.65) && (mse_b_adapt < 0.85)`.
- **Regression Verification**: `exp4` now truthfully reports `FAIL` (`pass_rate=0`, `L3_taskA_retention_mse=1.55564`), making catastrophic forgetting visible instead of hidden.
