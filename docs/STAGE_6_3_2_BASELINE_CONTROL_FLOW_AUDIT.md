# Stage 6.3.2 — Baseline Control Flow & Verification Infrastructure Audit

**Audit Date (UTC)**: `2026-12-27`  
**Initial Source Fingerprint**: `2efde25ac4a5d323 (71 files)`  
**`README.md` SHA-256**: `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (must remain untouched)  
**Compiler**: `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`ccache`: not installed)  
**Host Resources**: 4 vCPUs (`x86_64`), 4096 MiB RAM (~2488 MiB available, 0 MiB swap)

---

## 1. Directory & Build Configuration Snapshot

- `redqueen/include/redqueen/`: `arch/`, `control/`, `core/`, `diag/`, `engine/`, `learning/`, `math/`, `memory/`, `neural/`, `reasoning/`, `simulation/`
- `redqueen/src/`: 17 translation units (largest: `src/engine/red_queen_agent.cpp` at 4,747 lines / 221,241 bytes; `src/reasoning/hypothesis_engine.cpp` at 1,838 lines / 76,884 bytes)
- `redqueen/tests/`: 14 unit/stage test suites (`test_stage1_math` .. `test_stage6_3_1_hardening`)
- `redqueen/experiments/`: 9 laboratory/audit suites (`red_queen_lab`, `generalization_suite_12cat`, `iter2_reliability_audit`, `reengineering_lab`, `stage11_cognitive_audit`, etc.)
- `redqueen/scripts/`: `run_full_audit.sh`, `verify_lab_logs.py`
- Default AVX2 release flags: `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`
- Default Sanitizer flags: `-std=c++20 -O1 -g1 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address,undefined -fno-omit-frame-pointer` + `ASAN_OPTIONS=detect_leaks=1:symbolize=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`

---

## 2. Actual Call Graph & Execution Sequence in `RedQueenAgent::deliberate_step()`

Line-by-line inspection of `redqueen/src/engine/red_queen_agent.cpp` reveals the **exact current execution order**:

1. **Observation Ingestion & Online Bounds** (`lines 1020–1082`): Dimension checks (`cfg_.obs_dim`, `cfg_.target_dim`), `++step_count_`, Welford online bounds `obs_min_`, `obs_max_`, `obs_mean_`, `obs_m2_`.
2. **Targetless Self-Supervision** (`lines 1087–1101`): When `!has_ext_target && enable_plasticity && has_prev_obs_`, trains `pc_net_`, `eprop_core_`, `cfc_core_`, `cls_` on `prev_obs_ -> input.observation`.
3. **3-Way Neural Forward Pass & Precision Fusion** (`lines 1104–1141`): Runs `cfc_core_`, `eprop_core_`, `pc_net_` -> fuses `neural_pred` using inverse-variance weights `w_pc`, `w_sp`, `w_cf`.
4. **DAM Episodic Retrieval** (`lines 1144–1218`): Calls `cls_.hippocampus().recall_detailed(input.observation)` -> `dam_det`, `out.dam_familiarity`, `out.dam_conflict_detected`.
5. **World Model State Update & Uncertainty** (`lines 1220–1241`): Updates RSSM state (`observe_and_learn` / `observe` / `observe_initial`), computes `prior_std`, `ep_kl`, baseline `out.epistemic_uncertainty`.
6. **Concept Resonance / Minting** (`lines 1243–1269`): `match_or_form_concept(...)`.
7. **Legacy Preliminary Hypothesis Prediction & Self-Evaluation** (`lines 1271–1373`): Uses `active_hyp_` (`PolynomialHypothesis` / `SymbolicHypothesis`), computes `initial_pred`, `pre_mse`, `SelfEvaluator`, and legacy falsification check (`hyp_obs_`, `hyp_ys_`).
8. **Working Memory Retrieval & Representation Encoding** (`lines 1375–1557`): Calls `working_memory_.retrieve_relevant(...)` -> `wm_keyed`, `wm_all`; runs `cognitive_graph_.forward(hub_signals)` and `rep_encoder_` -> `meta_feat`.
9. **Continuous Strategy Selection** (`lines 1561–1685`): Updates temporal TD(`controller_.learn_temporal_continuous`), updates `DynamicObjective`, calls **`controller_.select_continuous_strategy(meta_feat, eff_std, step_count_)`** -> sets `out.strategy_gains`, `out.chosen_strategy`, `g_mem..g_explore`.
10. **Plasticity, Consolidation, & Final Prediction Blending** (`lines 1687–2504`):
    - Trains neural cores & ingests `cl_bank_` (`lines 1703–1850`).
    - Runs structural plasticity & `revise_hypothesis_open_ended()` (`lines 1852–2399`).
    - Blends DAM / Concepts (`lines 2401–2419`), Working Memory (`lines 2421–2432`), and VSA KB (`lines 2434–2504`) into `final_pred`.
11. **Planning & Action Selection** (`lines 2506–2869`): Runs `plan_graph_waypoints()`, `plan_autonomous_subgoals()`, and `world_model_.plan_cem_toward_goal()` / `plan_cem()` -> **`out.planned_action`**.
12. **Outcome Error & Neural Calibration** (`lines 2870–2925`): Computes `post_mse`, commits `out.output_prediction = final_pred`, updates `neural_acc_ema_`, `mem_*_ema_`, `pc/eprop/cfc_err_ema_`, saves `prev_obs_`.
13. **Utility Calculation** (`lines 2927–3026`): Computes `utility` & `chan_grad` -> stores `prev_utility_` for next TD step.
14. **Diagnostic Emission** (`lines 3034–3115`): Emits `prediction.fused`, `controller.gains_selected`, etc.
15. **`HypothesisEngine` Invocation — POST-DECISION DEAD-END** (`lines 3121–3253`):
    - Only AFTER steps 9, 10, 11, 12, 13, and 14 have already locked in `out.chosen_strategy`, `out.output_prediction`, `out.planned_action`, and `out.metacognitive_utility` does `deliberate_step()` invoke `hyp_engine_.reason(rq)`!
    - The outputs `rres.predicted_outcome`, `rres.decision`, `rres.calibrated_confidence`, and `rres.explored_branches` are **never consumed** by prediction fusion, strategy allocation, planning/action selection, or abstention policy.
    - Immediately at lines 3232–3247, `hyp_engine_.observe_outcome(...)` is called directly without registering/resolving a `PendingPrediction` ID (`predict_and_record()` / `resolve_prediction()`).

### Baseline Findings Checklist (Questions 1–8)

1. **Observation formation**: Line 1020 (`input.observation`), manifold stats at 1065–1082.
2. **Memory retrieval**: DAM at 1144, WM at 1386–1389, VSA at 2449 (note: VSA runs *after* WM/DAM/strategy/initial prediction; CL bank isn't even passed into `deliberate_step()`'s `rq`!).
3. **Prediction formation**: Neural (`1104–1141`), Legacy Poly/Symbolic (`1272–1285`, `2388–2398`), DAM/WM/VSA blend (`2411–2504`), committed to `out.output_prediction` at line 2883.
4. **Hypothesis evaluation (`HypothesisEngine`)**: Line **3205** — completely disconnected from prediction/strategy/action decisions.
5. **Strategy decision**: Line **1625** (`controller_.select_continuous_strategy`) — executes *before* `HypothesisEngine` and *before* VSA retrieval!
6. **Action selection**: Lines **2818 / 2851 / 2866** (`out.planned_action`) — executes with zero awareness of `HypothesisEngine` abstention, epistemic uncertainty, OOD distance, or contradiction state.
7. **Outcome observation**: Targets processed at lines `1289`, `1706`, `2870`, and `3232` — `hyp_engine_.observe_outcome()` is not tied to a pre-outcome `PendingPrediction` record in `deliberate_step()`.
8. **Model & hypothesis update**: Neural/CL updates run at `1706–1849`; `hyp_engine_.observe_outcome()` runs at `3233` with zero causal feedback into strategy/prediction/utility attribution.

---

## 3. Root Cause Audit of Build & Verification Reliability

Inspection of `redqueen/Makefile` and `redqueen/scripts/run_full_audit.sh` shows:
1. **No isolated configuration directories for scalar vs AVX2 / release flags**: Only `obj/` (AVX2 release) and `obj_san/` exist. Changing flags without `make clean` silently mixes incompatible `.o` files; scalar `-mno-avx2` builds require ad-hoc shell scripts.
2. **No compiler/flag fingerprint tracking**: `Makefile` does not rebuild objects if `CXXFLAGS` or `SAN_LDFLAGS` change unless files are manually cleaned.
3. **Monolithic targets with no timeout budget or resume**:
   - `make sanitize` runs 5 binaries sequentially without per-shard isolation, timeout guards, or JSON manifest updates; timing out loses all results.
   - `scripts/run_full_audit.sh` runs `make sanitize`, `reengineering_lab_full`, etc., serially in a single loop with zero resume logic and writes `audit_manifest.json` only after all targets finish.
4. **Heavy translation unit + tight RAM budget**: `src/engine/red_queen_agent.cpp` (221 KB) under `-fsanitize=address,undefined` consumes substantial compile time and RAM on a 4-CPU, 4 GiB / 0-swap machine without `ccache`. Unbounded `-j` causes memory pressure; `-j2` (sanitizers) / `-j3` (release) is safe and predictable.
5. **Missing ConsolidationBank (`cl_bank_`) integration into `deliberate_step()` `ReasoningQuery`**: `reason_about()` pulls `cl_bank_` (`lines 4612–4633`), whereas `deliberate_step()` (`lines 3147–3196`) omitted `cl_bank_` hints.

---

## 4. Required Stage 6.3.2 Corrective Architecture

1. **Closed-Loop Pre-Decision Placement**: Move VSA KB retrieval + `HypothesisEngine::reason()` **before** final prediction selection, continuous strategy modulation, planning/action selection, and decision locking — while keeping `input.target` strictly **hidden** until AFTER prediction selection and action selection (`predict-before-observe`).
2. **Causal Decision Attribution & Safe Abstention Policy**: Record explicit baseline decisions (`baseline_prediction`, `baseline_strategy_gains`, `baseline_action`) alongside reasoning-informed final decisions, change reasons, hypothesis/evidence/memory IDs, and explicit abstention policies (safe risk-averse action damping / exploratory info-request flag / avoiding unsupported high-gain commitments).
3. **Pre-Outcome `PendingPrediction` -> Post-Outcome `resolve_prediction()` + Hypothesis Revision Loop**: Register `PendingPrediction` before revealing `input.target`, then resolve and feed back prediction error + evidence quality to `HypothesisEngine` and metacognitive credit assignment.
4. **Incremental, Sharded, Resumable Verification Harness**: Upgrade `Makefile` with config-fingerprinted build dirs (`build/rel_avx2`, `build/scalar`, `build/san_avx2`), explicit modular build/test targets (`build-core`, `build-tests`, `test-unit`, `test-stage6-3-2`, `test-sanitize`, etc.), and create `redqueen/scripts/verify_runner.py` providing per-shard timeout enforcement, persistent incremental JSON manifest (`logs/verification_manifest.json`), fingerprint-safe resume after timeout, and RAM-conscious job control.
