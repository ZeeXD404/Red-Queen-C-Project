# Stage 6.4.2 — Cross-Component Interaction Report

**Source Fingerprint:** `0ef4c24d3be633a33a9bf6a26b9ed62566db72c91e657c0357e1ed44e99028e8` (`93` files)  
**README SHA-256:** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (unchanged)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`-std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`)

---

## 1. Stage 6.4.1 Root-Cause Defects Repaired

Audit of Stage 6.4.1 (`experiments/stage6_4_1_emergence_lab.cpp` and `src/engine/red_queen_agent.cpp`) confirmed four methodological flaws:

1. **E-7 unsevered memory paths:** `NoCrossComponentInteraction` failed to block `wm -> prediction` and `dam -> prediction`, leaving scores identical to `FullArchitecture`.
2. **E-8 presence-only metrics:** `triad1_ok`, `triad2_ok`, and `triad3_ok` checked invocation flags (`dam_familiarity > 0`, `reasoning_invoked`, `!planned_action.empty()`, `multi_hop_found`, `transfer_validation_passed`, `wm_retrieval_hit`) instead of downstream task success.
3. **Incomplete isolation:** `IsolatedComponents` left `multi_hop_reasoner`, post-outcome `feedback`, and `cl_bank -> hypothesis_engine` active.
4. **Hidden `cl_bank_` leakage:** `cl_bank_` injected context into `HypothesisEngine` even when WM and DAM hints were disabled.

---

## 2. Runtime Edge Controls (`CausalEdgeControls`)

Added `DeliberationInput::CausalEdgeControls` in `include/redqueen/engine/red_queen_agent.hpp` and gated all 13 live cross-component edges in `src/engine/red_queen_agent.cpp` via `ec.allow(flag)` (where `isolate_all_internal_edges = true` forces every internal edge off):

| # | Edge Flag | Source | Destination | Gated Signal |
|---|---|---|---|---|
| 1 | `wm_to_hyp` | `working_memory` | `hypothesis_engine` | WM prior/hint |
| 2 | `dam_to_hyp` | `episodic_dam` | `hypothesis_engine` | DAM episodic prior/hint |
| 3 | `cl_to_hyp` | `cl_bank` | `hypothesis_engine` | Continual-learning bank context (previously leaked) |
| 4 | `vsa_to_multihop` | `vsa_kb` | `multi_hop_reasoner` | VSA symbolic store pointer (`nullptr` when cut) |
| 5 | `multihop_to_hyp` | `multi_hop_reasoner` | `hypothesis_engine` | Contradiction propagation |
| 6 | `dam_to_pred` | `episodic_dam` | `prediction` | Retrieved DAM target blend |
| 7 | `wm_to_pred` | `working_memory` | `prediction` | Retrieved WM target blend |
| 8 | `vsa_to_pred` | `vsa_kb` | `prediction` | VSA unbinding prediction blend |
| 9 | `hyp_to_pred` | `hypothesis_engine` | `prediction` | Hypothesis-modulated prediction |
| 10 | `multihop_to_planner` | `multi_hop_reasoner` | `planner_skill_gate` | Derived intermediate precondition states |
| 11 | `transfer_to_planner` | `structural_transfer` | `planner_skill_gate` | Active structural transfer candidate & subgoal |
| 12 | `hyp_to_planner` | `hypothesis_engine` | `planner_skill_gate` | `reasoning_epistemic_uncertainty` |
| 13 | `feedback_to_models` | `outcome_feedback` | `structural_transfer` & `procedural_skill_gate` | Post-outcome transfer ledger & skill EMA updates |

Counterfactual output substitution hooks added to `DeliberationInput`:
- `override_dam_output` / `substituted_dam_value` / `substituted_dam_tag` / `override_dam_conflict` / `substituted_dam_conflict`
- `override_wm_output` / `substituted_wm_value` / `substituted_wm_tag` (evaluated even when WM occupancy is 0)
- `override_hyp_output` / `substituted_hyp_value` / `substituted_hyp_tag`
- `override_multihop_states` / `substituted_multihop_states` / `substituted_multihop_tag`
- `override_transfer_subgoal` / `substituted_transfer_subgoal` / `substituted_transfer_tag`

---

## 3. Runtime Information-Flow Tracing (`InformationFlowRecord`)

Every enabled and blocked internal edge emits an `InformationFlowRecord` onto both `DeliberationResult::info_flows` and `DecisionTrace::info_flows` with fields: `source_component`, `destination_component`, `input_fingerprint` (FNV-1a 64-bit hex), `output_fingerprint` (FNV-1a 64-bit hex), `causal_dep_id`, `decision_impact`, `step`, `provenance`, `edge_enabled`, and `intervention_mode` (`normal`, `edge_cut`, or `counterfactual`).

Sample runtime trace from `logs/emergence_causal_lab/causal_traces.json` (Full Architecture, seed `64200`):

```text
working_memory -> hypothesis_engine | dep=e_wm_hyp_1   | impact=0.9500 | en=true | mode=normal | in=78afa4acf6c032c5 | out=78afa4acf6c032c5
episodic_dam   -> hypothesis_engine | dep=e_dam_hyp_1  | impact=1.0000 | en=true | mode=normal | in=c0f364613c956055 | out=c0f364613c956055
vsa_kb         -> multi_hop_reasoner| dep=e_vsa_mh_1   | impact=0.9200 | en=true | mode=normal | in=4310831c9538f335 | out=08950607b53f1062
episodic_dam   -> prediction        | dep=e_dam_pred_1 | impact=0.4919 | en=true | mode=normal | in=c0f364613c956055 | out=4e0d16a82fc107a3
working_memory -> prediction        | dep=e_wm_pred_1  | impact=0.3836 | en=true | mode=normal | in=78afa4acf6c032c5 | out=d60e42b05b95dda2
```

---

## 4. Causal Validation Unit Tests (`test_stage6_4_2_causal_validation`)

Result: **7/7 PASS** (`logs/stage6_4_2/causal_validation_tests.json`).

| Test ID | Status | Measured Evidence |
|---|---|---|
| `CV-1_isolated_zero_internal_flows` | PASS | `active=0 blocked=9` |
| `CV-2_no_shared_state_leakage_when_isolated` | PASS | `pred_diff=0.000000 act_diff=0.000000` (opposite DAM/WM memories yield bit-identical outputs) |
| `CV-3_info_flow_provenance_complete` | PASS | `flows=5` (all fields non-empty, synced with `decision_trace.info_flows`) |
| `CV-4_paired_output_substitution_causal_impact` | PASS | `dam_diff=1.639011 wm_diff=1.389243 hyp_diff=1.444991` |
| `CV-5_multihop_to_planner_edge_cut_and_substitution` | PASS | `on_app=2 cut_app=1 sub_app=1 on_def=0 cut_def=1 sub_def=1` (registered gated skill flips cleanly between `Approve` and `Defer`) |
| `CV-6_feedback_to_models_edge_gate` | PASS | `on_attempts=1 off_attempts=0` |
| `CV-7_counterfactual_dam_replay_separation` | PASS | `d_empty=0.574215 d_alt=0.872797 d_conf=0.622080` |

Note discovered during CV-5 verification: `ProceduralSkill` gates intermediate state requirements via `skill.preconditions` (not `expected_intermediate_states`). During `CV-5`, the agent also autonomously registered 1 subgoal skill (`autonomous_subgoal`), which is why `on_app=2` drops to `cut_app=1` / `sub_app=1` while `deferred` flips from `0` to `1`.

---

## 5. E-8 Cross-Component Triads × 7 Causal Interventions (20 Paired Seeds)

Raw JSON: `logs/emergence_causal_lab/summary_stats.json` (seeds `64200..64219`, 1,000 bootstrap resamples for 95% CI).  
Note: `allow_autonomous_subgoals = false` disables the ~1.07s spatial subgoal planner during non-spatial causal ablation steps without affecting DAM, WM, VSA, Hypothesis Engine, Multi-Hop, Structural Transfer, Skill Gate, or Feedback. For `E-8_B` and `E-8_C`, an identical 3-step epistemic warm-up precedes gating across all 7 intervention arms because on a cold agent `reasoning_epistemic_uncertainty = 0.7696 > 0.72` correctly triggers `RequestMoreInformation` before skill execution.

| Triad | Full | CutEdge1 | CutEdge2 | CutAll | SubComp1 | SubComp2 | Isolated | Grade | Paired $d$ (iso / noint) |
|---|---|---|---|---|---|---|---|---|---|
| `A_DAM_Hyp_Plan` | **0.850** (acc 0.901) | 0.000 (0.651) | 0.850 (0.901) | 0.000 (0.651) | 0.000 (0.273) | 0.000 (0.558) | 0.000 (0.651) | **E2** | 2.32 / 2.32 |
| `B_WM_MultiHop_Plan` | **1.000** (acc 0.993) | 1.000 (0.959) | 0.000 (0.993) | 0.000 (0.706) | 0.000 (0.637) | 0.000 (0.993) | 0.000 (0.706) | **E2** | 9.99 / 9.99 |
| `C_Transfer_Hyp_Pred` | **1.000** (acc 0.959) | 0.000 (0.959) | 1.000 (0.959) | 0.000 (0.706) | 1.000 (0.959) | 1.000 (0.959) | 0.000 (0.706) | **E2** | 9.99 / 9.99 |
| `D_DAM_WM_Hyp` | **1.000** (acc 0.979) | 1.000 (0.932) | 0.550 (0.900) | 0.000 (0.651) | 0.000 (0.864) | 0.000 (0.401) | 0.000 (0.651) | **E2** | 9.99 / 9.99 |
| `E_MultiHop_Transfer_Feedback` | **1.000** | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | **E2** | 9.99 / 9.99 |

Key honest edge-level findings:
- **Necessary single edges proved:** `dam_to_pred` (Triad A), `multihop_to_planner` (Triad B), `transfer_to_planner` (Triad C), `feedback_to_models` (Triad E).
- **Redundant / inactive edges exposed:** `hyp_to_pred` in Triad A (`CutEdge2 = 0.850`, no hypotheses supplied) and Triad C (`CutEdge2 = 1.000`, warm-up already satisfied prediction), `vsa_to_multihop` in Triad E (`CutEdge1 = 1.000`, typed edges supplied directly), and `SubstituteComp1` (subgoal flip) in Triad C (`1.000`, gate approves structural mapping regardless of negated subgoal direction).
- **Strongest causal flips:** Flipping DAM/WM/Hyp outputs (`SubstituteComp1/2`) drops accuracy severely (`0.901 -> 0.273` in A, `0.993 -> 0.637` in B, `0.979 -> 0.401` in D).

*(Note: Paired Cohen's $d$ is capped at `9.99` when paired difference variance is identically zero across all 20 deterministic seeds.)*
