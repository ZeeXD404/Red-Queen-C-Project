# Red Queen — Iteration 3 Cognitive Architecture & Causal Integration Audit

## 1. Actual Module Dependency Graph (From `#include` & Call Sites)

```
                         ┌─────────────────────────────────────┐
                         │         RedQueenAgent (3,001L)      │
                         │  (concrete members, NO interfaces)  │
                         └─┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬────┘
         ┌─────────────────┘  │  │  │  │  │  │  │  │  │  │
         ▼                    ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼  ▼
AdaptiveRep  PC_Net   CfC  e-prop  WM  CLS  VSA  MathProc  WorldModel  DynGraph  PbwmCtrl  SelfEval
                                        │           │          │
                              ┌─────────┴──┐        ▼          └──► CfC (det_core_)
                              ▼            ▼     MechSynth
                            DAM     [cls_.pc_!]
                                    (ORPHANED!)

Circular Coupling (F-12, P2):
  engine/red_queen_agent.cpp  ──► diag/state_inspector.hpp & diag/diagnostics.hpp
  diag/state_inspector.cpp    ──► engine/red_queen_agent.hpp
  diag/replay.hpp             ──► engine/red_queen_agent.hpp
```

### Coupling Classification Table

| Subsystem Link | Coupling Type | Affects State / Decisions? | Audit Verdict |
|---|---|---|---|
| `AdaptiveRep` -> `RedQueenAgent` | Active, stateful | Yes (latent dims & online whitening) | **Active** (but growth hurts `exp_b` utility `-0.0301`) |
| `PC_Net` + `CfC` + `e-prop` -> `final_pred` | Active, 3-way precision weighted | Yes (`delta_vs_full`: spiking `0.0172`, CfC `0.0078`) | **Active** (but spiking/CfC slightly hurt smooth static regression) |
| `cls_.hippocampus()` (DAM) -> `final_pred` | Active, gated by `g_mem > 0.25` | Yes (blends target on hit) | **Active** (vulnerable to clustered distractors) |
| `cls_.pc_` (CLS Neocortex) -> `RedQueenAgent` | **Write-Only / Orphaned (`F-01`, P0)** | **NO — NEVER READ** | **DISCONNECTED** (`consolidate()` has 0.0000 effect on predictions!) |
| `MathProcessor` / `active_hyp_` -> `final_pred[0]` | Active, **hard global override** | Yes (`NO_HYP_RESET` delta `0.1677`) | **Active & Over-dominant** (overrides all tasks globally) |
| `VSA` -> `vsa_kb_` / `query_relation` | Partial | Writes `AUTO_SUBGOAL`/`REVISED_TO`; rarely read back into control | **Mostly One-Way** (`write-heavy`) |
| `WorkingMemory` -> `RedQueenAgent` | Partial | Holds slots & salience; `solve_math` writes slot | **Limited Decision Leverage** |
| `LatentWorldModel` -> `plan_autonomous_subgoals` | Active | Yes (CEM-MPC, graph waypoints, risk) | **Active** (distorted by unnormalized risk kernel) |
| `DynamicCognitiveGraph` -> `PbwmController` | Active | Yes (modulates hub signals) | **Active** (but `test_c` dynamic channels trail static6) |
| `SelfEvaluator` -> Plasticity | Active | Yes (scales LR, gates consolidation) | **Active with Bug** (2x LR boost on corrupt NaN state!) |
| `diag/` <-> `engine/` | **Circular** | No behavior impact when OFF/null | **Architecture Violation (`F-12`)** |

## 2. Answering the 10 Fundamental Integration Questions

1. **Is there an internal representation actually used in decisions?** **Yes, partially.** `AdaptiveRepresentation` feeds latent features to `PbwmController` and `ConceptPrototype` matching. However, `exp_b` shows growing from 2D -> 4D yields **lower utility** (`0.3328` vs fixed 2D `0.3630`).
2. **Does past experience affect subsequent decisions?** **Yes.** Through `DAM`, `world_model_` episodic graph/RLS weights, `active_hyp_`, `procedural_skills_`, and `PbwmController` weights. **Exception:** `cls_.pc_` replay does not.
3. **Do predictions produce consequences for learning?** **Yes.** Prediction error drives `SelfEvaluator` surprise spikes, plasticity boosting, hypothesis falsification/revision, and `DynamicObjective` spawning.
4. **Do prediction errors update representations?** **Yes.** Via `outcome_td_signal` into `AdaptiveRepresentation::adapt()` and residual-error triggers in `PC_Net`.
5. **Does memory influence strategy, not just store data?** **Partially.** `dam_familiarity` feeds `PbwmController`'s context vector and `g_mem` blends recalled targets. However, `vsa_kb_` and `WorkingMemory` slots rarely gate planning strategies directly.
6. **Does planning use predictions and memory?** **Yes.** `plan_autonomous_subgoals()` combines `world_model_` RSSM/RLS rollouts, episodic transition graph Dijkstra waypoints, empirical hazard points, and `procedural_skills_`.
7. **Can the system compare alternatives?** **Yes.** CEM evaluates candidate action sequences; `plan_autonomous_subgoals()` scores direct vs waypoint candidates; `MathProcessor` compares symbolic/polynomial hypotheses via BIC/CV.
8. **Can the system evaluate hypothesis quality?** **Yes, locally.** Uses rolling MSE, falsification streaks, BIC, and 4-fold CV. **Weakness:** single global `active_hyp_` lacks domain-applicability gating (it applies its rolling MSE trust globally across unrelated inputs).
9. **Do cognitive processes causally influence one another?** **Yes for core loop, NO for `cls_.pc_`.** Causal ablations (Probe 2, 10 seeds) prove removing `active_hyp_` shifts MSE by `0.1677`, spiking by `0.0172`, CfC by `0.0078`, concept memory by `0.0057`. Conversely, running `consolidate(40, 0.03)` shifts MSE by **`0.0000`**.
10. **Are any mechanisms merely sequential pipeline steps without substantive integration?** **Yes:** `cls_.consolidate_replay()` (`F-01`), `WorkingMemory` slot writes in `solve_math()` (`red_queen_agent.cpp:2470`, written as `tanh(out_result * 0.01)` and never retrieved by symbolic reasoning), and `vsa_kb_` `REVISED_TO` writes (`red_queen_agent.cpp:1817-1820`).

## 3. Causal Ablation Results (Probe 2, 10 Seeds, Unmodified Source)

Task: 80-step non-stationary 4D->1D regression switching at `t=40` from `sin(x0)+0.3*x1*x2` to `-cos(x0*x2)+0.6*x3`.

| Configuration | Tail MSE (`t>=50`, mean +- sd) | Prediction Delta vs FULL | Interpretation |
|---|---|---|---|
| `FULL` | `0.1077 +- 0.0525` | `0.0000` | Baseline integrated agent |
| `NO_SPIKING` | `0.1042 +- 0.0428` | `0.0172` | Causally active, slight net MSE cost on smooth static task |
| `NO_CFC` | `0.0876 +- 0.0458` | `0.0078` | Causally active, net MSE cost on i.i.d. static task |
| `NO_CONCEPT_MEM` | `0.1135 +- 0.0530` | `0.0057` | Modest positive causal contribution |
| `NO_HYP_RESET` | `0.3254 +- 0.1655` | **`0.1677`** | **Dominant causal driver** (+202% error without hypothesis synthesis) |

## 4. Critical Finding: `F-01` — Disconnected CLS Neocortex (`P0`, CONFIRMED)

- **Locations:** `redqueen/src/engine/red_queen_agent.cpp:686, 689, 810, 1300, 1304, 2456`; `redqueen/include/redqueen/memory/associative_memory.hpp`.
- **Evidence:** `grep -n "cls_\." redqueen/src/engine/red_queen_agent.cpp` finds **7 call sites**, zero of which call `cls_.predict()` or `cls_.neocortex()`. `RedQueenAgent::consolidate()` solely calls `cls_.consolidate_replay()`.
- **Impact:** All hippocampal-neocortical replay consolidation claimed at the `RedQueenAgent` level trains an isolated, unread `PredictiveCodingNetwork` (`cls_.pc_`). Only the standalone unit test `test_stage4_memory` and `iter2` `CLS_Direct` probe measure `cls_.pc_`.
- **Recommendation:** Either (a) route `cls_.predict()` into the precision-weighted neural fusion ensemble in `deliberate_step()`, OR (b) eliminate the duplicate `cls_.pc_` inside `RedQueenAgent` and run replay directly against the live `pc_net_` (and/or `cfc_core_` / `eprop_core_`).
- **Validation Required:** Re-run Probe 1 `disjoint_AB` with and without `consolidate(40, 0.03)` and verify replay strictly lowers Task A retention MSE while keeping Task B MSE bounded.

## 5. Long-Term Readiness vs. Unified Cognitive Architecture

- **Strengths:** Clean folder separation (`math/`, `neural/`, `memory/`, `reasoning/`, `simulation/`, `control/`, `engine/`, `diag/`), pure virtual contracts exist in `arch/cognitive_contracts.hpp`, zero external dependencies (offline-ready C++20).
- **Gaps Before Expansion (Language/Vision/Audio/Android):**
  - `RedQueenAgent` violates the deep-module/DIP principle by owning concrete types directly instead of `arch::I*` interfaces (`F-11`).
  - `red_queen_agent.cpp` (3,001 lines) is a "God Object" mixing orchestration, planning heuristics, hypothesis lifecycle, VSA writes, and diagnostics.
  - Hardcoded `-mavx2`, per-step heap allocations, and lack of persistent serialization (no checkpoint save/load for weights, memories, or `sub_mechanisms_`).
