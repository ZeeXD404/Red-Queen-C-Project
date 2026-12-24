# Red Queen — Cognitive Integration Report (Iteration 2)

## 1. Subsystem Data Flow & Causal Dependencies

```
Observation (+ optional prev_action, prev_reward, goal_obs)
   │
   ▼
AdaptiveRepresentation ──► LatentWorldModel (RSSM + RLS + Episodic Graph)
   │                              │
   ├──► WorkingMemory             ├──► plan_graph_waypoints / plan_autonomous_subgoals
   │                              └──► plan_cem_toward_goal (anchored closed-loop MPC)
   ├──► ComplementaryLearningSystem (DAM p=6/8 + Neocortical PC replay)
   │
   ├──► Neural Ensemble: PredictiveCoding + CfC (continuous-time) + e-prop ALIF
   │         │ (3-way precision-weighted fusion)
   │         ▼
   ├──► MathProcessor / MechanismSynthesizer ──► active_hyp_ (global override!)
   │
   └──► PbwmController (continuous 6D gains + DynamicCognitiveGraph + DynamicObjectives)
             │
             └──► Temporal TD(lambda) + pathwise channel gradients + SelfEvaluator
```

## 2. Verified Integration Pairs (A–G)

| Pair | Subsystems | Mechanism Tested | Status | Measured Evidence |
|---|---|---|---|---|
| **A** | Learning <-> Memory | Online learning -> `consolidate()` -> DAM recall & familiarity | **PASS** | `ep_cnt=24`, `mean_fam=0.404038`, post-consol MSE `0.033024`, replay loss `0.022336`. |
| **B** | Memory <-> Reasoning | VSA relation bind/query, relational operator analogy, math AST -> WM slot write | **PASS** | `alpha->beta` exact, `one->two` exact, `2*(3+4)=14.0`, `step_delta=0`. |
| **C** | Reasoning <-> Prediction | Hypothesis synthesis reduces prediction error & falsifies on shift | **PASS** | `full_mse=0.094643` vs `neural_only=1.12397`; `falsified=1`, `revised=1`. |
| **D** | Prediction <-> Learning | Surprise drives plasticity vs frozen ablation | **PASS** | Adaptive tail MSE `0.042504` vs frozen `0.353678` (`ratio=0.1202`). |
| **E** | Reasoning <-> Planning | Graph/subgoal planning -> WM/VSA write, no fake gain, no step leak | **PASS** | `fake_plus_ten=0`, `step_delta=0`, `AUTO_SUBGOAL` norm capped at `16.0`. |
| **F** | Metacognition <-> Self-Correction | Error spike -> hypothesis falsification/revision + dynamic objective spawn | **PASS** | `hyp_revs=3`, `dyn_objs=7`, `events=458` (DEBUG JSONL trace). |
| **G** | End-to-End 12-Step Closed Loop | Perception -> Memory -> Reasoning -> Prediction -> Planning -> Control -> Consolidation | **PASS** | Exact `step_count=12`, `errors=0`, `log_valid=1`, `state_hash=24ef0f02217b5cc1`. |

## 3. Primary Integration Bottlenecks & Fragmentation

1. **Global Single-Hypothesis Override (`active_hyp_`) vs. Continual Memory**:
   - In `red_queen_agent.cpp:1836-1844`, a single global `active_hyp_` fitted on the latest task (`rolling_mse < 0.05`) overrides `final_pred[0]` with `hyp_w = 1.0` for *all* observations, bypassing both `ComplementaryLearningSystem` replay and `PredictiveCodingNetwork` retention. This causes `exp4` L3 catastrophic forgetting (`1.55564`) even when CLS replay itself halves forgetting (`0.236` vs `0.445`).
   - *Future architectural direction*: scope hypotheses per-context/concept prototype (or gate `hyp_w` by hypothesis-domain applicability / familiarity) rather than a single global override.
2. **Test-Time Hazard Blindness When `enable_plasticity=false`**:
   - In `open_ended_discovery_suite.cpp` `test_e`, collisions during evaluation are not recorded into the episodic graph because `enable_plasticity=false`. Even when the agent hits the barrier repeatedly, `world_model_` retains the sparse offline graph.
3. **Anisotropic Hazard-Kernel Bleed in `estimate_segment_risk()`**:
   - Summing isotropic point proximity risk across `samples` penalizes motion *parallel* to a thin barrier (`16.88–19.24`) far more than cutting *perpendicular* across it (`6.10–15.56`), misdirecting `plan_autonomous_subgoals()` on `test_e` `seed=9660` and `9713`.
4. **Disconnected `MechanismSynthesizer` Library in `exp1`**:
   - `exp1` instantiates a fresh `MechanismSynthesizer` per task, preventing cross-task reuse (`submech_reuses=0`), whereas `exp2` reuses a persistent synthesizer and achieves `t3_submech_reuses=7` with improved MSE (`0.0616` vs `0.0980`).
5. **Unbounded vs. Capped Symbolic Memory Coupling**:
   - `AUTO_SUBGOAL` VSA writes are now norm-capped (`<= 16.0`) and gated on `best.subgoal_used`, eliminating gradual superposition saturation during long planning episodes. However, registered relations (`register_relation`) remain additive without capacity decay.
