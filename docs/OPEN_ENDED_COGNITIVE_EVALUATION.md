# Red Queen — Open-Ended Cognitive Evaluation & Forensic Reproducibility Report

> **Source Fingerprint (post-final-edit):** `8df68eca3a62648e` (37 files)  
> **Compiler Flags:** `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`  
> **FP Contract:** `ieee754_no_fma_contraction`  
> **Architecture Constraints:** Native C++20, non-Transformer, zero LLM wrappers, zero duplicate `redqueen_v2/` directories, `README.md` untouched.

---

## 1. Executive Summary

This report documents the forensic reproducibility audit, reliability engineering, open-ended operator composition, dynamic control-channel/hub expansion, composable objective synthesis, independent validation suite (`Tests A–E`), sanitizer verification, and cross-flag parity results for **Red Queen**.

- **Stage 1–8 Regression & Integration:** **100% PASS** (`stage1`–`stage6`, `stage7` 10/10 categories + verifier, `stage8`, `v2_tests` 13/13, `live_bytes=0`).
- **ASan + UBSan (`make -C redqueen sanitize`):** **PASS** (13/13 unit tests, 0 sanitizer errors, `live_bytes=0`).
- **Stage 11 Cognitive Audit:**
  - Default audit (`make -C redqueen stage11`): **8/8 PASS**, `ExactBitIdentical=true`, `MultiSeed=true`, `TotalCompute=16779 ms`, `live_bytes=0`.
  - 10-seed sweep (`202611..202620`): **79/80 (98.75%) PASS** (`exp_11_3`: **10/10** with 0 hits; `exp_11_8`: **9/10** with `latch=1` on **10/10** seeds).
- **Reengineering Lab Full (`--full`):** **5/7 PASS** (`exp_a`, `exp_b`, `exp_e`, `exp_f`, `exp_g` 16/20 = 0.80 pass, `latch_rate=0.85`; honest failures: `exp_c` 3/5, `exp_d` 6/10 — see Section 8).
- **Open-Ended Eval (`U1..U4`):** **3/4 PASS** (`exp_u2` 4/5, `exp_u3` 5/5, `exp_u4` 5/5; honest failure: `exp_u1` 3/5 pass rate, mean `-36.0226` vs greedy `-24.6466`).
- **Independent Discovery Suite (`Tests A–E`):** **4/5 PASS** (`test_a` 5/5, `test_b` 5/5, `test_c` 5/5, `test_d` 5/5; honest failure: `test_e` 1/5).

Red Queen demonstrates measurable adaptive learning, representation expansion, multi-family residual operator synthesis with lifecycle provenance, demand-driven expansion beyond static 6 control channels and 6 graph hubs, and composable dynamic objectives. **We do NOT claim AGI or unrestricted open-ended cognition**; concrete failure modes remain on narrow corridors with unmodeled drift (`U1`, `test_e`) and OOD symbolic surrogate selection (`exp_c`).

---

## 2. Forensic Reproducibility Audit (Phase 0)

To eliminate silent drift between developer and independent runs, `ExperimentFingerprint` (`redqueen/include/redqueen/core/fingerprint.hpp`) was wired into every major harness:

| Harness | Source Hash | Binary Hash | Compiler Flags | FP Contract |
|---|---|---|---|---|
| `open_ended_eval` | `8df68eca3a62648e` | `08d34793c7533c9c` | `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude` | `ieee754_no_fma_contraction` |
| `reengineering_lab --full` | `8df68eca3a62648e` | `8cf39a0612070aa2` | `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude` | `ieee754_no_fma_contraction` |
| `open_ended_discovery_suite` | `8df68eca3a62648e` | `081d33cae4022ac9` | `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude` | `ieee754_no_fma_contraction` |

**Root causes identified for earlier developer vs independent discrepancies:**
1. Missing `-ffp-contract=off` allowed FMA contraction differences across toolchains/flags; now enforced in `redqueen/Makefile` and recorded in `ExperimentFingerprint`.
2. Lack of source/binary hashing allowed stale binaries or unrecorded edits to diverge from reported metrics.
3. Uncalibrated world-model prior drift and velocity noise inside waypoint distance checks caused fragile multi-seed outcomes on Stage 11 and `U1`.
4. `reengineering_lab.cpp` (`exp_c`) previously called `eval_mv(xs2_ood[i], &macro_library)` without passing `&learned_operators()`; fixed to pass both libraries.

---

## 3. Architectural Changes & Engineering Summary

| Phase | Module(s) Modified/Added | Key Mechanism |
|---|---|---|
| Phase 0 | `core/fingerprint.hpp`, experiment binaries | SHA/content `source_hash`, `binary_hash`, `fp_contract`, compiler flags JSON export |
| Phase 1 | `simulation/world_model.hpp/.cpp` | SNR-weighted Kalman 1-step prior innovation compensation; `estimate_point_risk()` refactored for shared segment/point evaluation; `ema_reward_mse_` calibration tracking |
| Phase 2 | `engine/red_queen_agent.cpp`, `simulation/world_model.hpp/.cpp` | Spatial waypoint distance ignoring noisy derivative dims (`dim_weight <= 0.5`), momentum pass-through detection, empirical non-parametric hazard avoidance (`emp_haz`, `rew_w=0.02`) when tracking intermediate graph waypoints |
| Phase 3 | `reasoning/math_processor.hpp/.cpp` | Multi-family `LearnedOperatorPrimitive` (`TanhBasis`, `RadialGaussian`, `RationalCauchy`), 6-bin correlation ratio $\eta^2$ for symmetric nonlinear residual detection, 4-fold CV + BIC race, macro extraction gated on `cv_mse < 0.08 * var_y`, clean vs macro-assisted race, lifecycle provenance (`construction_history`, `complexity_cost`, `generalization_score`, `usage_count`, `reuse_count`, `prune_count`) |
| Phase 4 | `control/cognitive_controller.hpp/.cpp`, `engine/red_queen_agent.hpp/.cpp` | Runtime `expand_control_channel()` / `prune_control_channel()` beyond `kNumCognitiveGains = 6` and `expand_hub()` / `prune_last_expanded_hub()` beyond `num_hubs = 6`; safe strategy resizing & transition-predictor growth; functional wiring into plasticity rate, hypothesis revision sensitivity, and structural plasticity exploration; negative-utility pruning |
| Phase 5 | `engine/red_queen_agent.hpp/.cpp` | Composable `DynamicObjective` weighted over 6 measurable signals (`w_residual`, `w_info_gain`, `w_causal_unc`, `w_stagnation`, `w_rep_failure`, `w_contradiction`); live `composite_score` driving `obj_lr_boost`, `obj_explore_boost`, `obj_hyp_urgency`; leaky `stagnation_streak_`; `allow_dynamic_channels` and `allow_dynamic_objectives` ablation switches |
| Phase 6 | `experiments/open_ended_discovery_suite.cpp`, `Makefile` | Independent `Tests A–E` suite with JSON output (`logs/open_ended_discovery_suite.json`) and `ExperimentFingerprint` |

---

## 4. Build, Regression & Sanitizer Accounting

| Target | Status | Key Metrics |
|---|---|---|
| `make -C redqueen clean && stage1..stage6, stage8` | **PASS** | Zero warnings under `-Wall -Wextra -Wpedantic -Werror`; all unit & lab tests pass; `live_bytes=0` |
| `stage1` | **PASS** | `max_diff=2.13163e-14`, `RK4 err=3.09129e-11`, `GEMV 14.9769 ms` (AVX2) vs `51.3457 ms` (scalar) |
| `stage3` (`exp_stage3_lab`) | **PASS** | PC XOR `0.000860499` (`4/4`) vs `T=0` `1.00596` (`2/4`); CfC `9.17293x` speedup; ALIF `100%` vs LIF `68.3333%` |
| `stage4` | **PASS** | DAM `p=8` `100%` vs Hopfield `p=2` `0%`; CLS TaskA `4.34349e-06` vs no-replay `0.0292132` |
| `stage5` | **PASS** | VSA analogy `sim=0.701213`; BIC deg=2 `MSE=3.14412e-05`; PBWM 1-2-AX `100%` |
| `stage6` | **PASS** | WorldModel ObsMSE `0.315628 -> 0.0293739`; CEM `-10.0047` (`dist=0.355014`) vs Random `-21.0462` |
| `stage7` + `verify_lab_logs.py` | **PASS** | 10/10 categories verified, `61` curve points, `7600.56 ms`, `PeakTracked=589.8 KB`, `VmRSS=7728 KB`, `exact_repro=True`, `live_bytes=0` |
| `stage8` | **PASS** | Regime1 Frozen `0.281846` vs Adaptive `0.00301262`, `avg_step_ms=0.248749`, `live_bytes=0` |
| `v2_tests` (13 unit tests) | **PASS** | 13/13 pass including Phase 1–5 regression tests (`point_risk`, `multifamily_radial_operator`, `dynamic_control_channel_and_hub_expansion`, `composable_dynamic_objectives`), `live_bytes=0` |
| `sanitize` (ASan + UBSan) | **PASS** | `test_v2_adaptive_san` 13/13 pass, 0 ASan/UBSan findings, `live_bytes=0` |
| `stage11` + `verify_lab_logs.py --stage11` | **PASS** | 8/8 pass, `ExactBitIdentical=true`, `MultiSeed=true`, `16779 ms`, `PeakTrackedKB=6528.5`, `VmRSS_KB=18672`, `live_bytes=0` |
| `reengineering_lab_full` | **5/7 PASS** | `exp_c` FAIL (3/5), `exp_d` FAIL (6/10); `ExactBitIdentical=true`, `129425 ms`, `live_bytes=0` |
| `open_ended_eval` | **3/4 PASS** | `exp_u1` FAIL (3/5 pass_rate, mean `<` greedy); `22106 ms`, `live_bytes=0` |
| `discovery_suite` (Phase 6) | **4/5 PASS** | `test_e` FAIL (1/5); `41231.7 ms`, `live_bytes=0` |

**Not Run / Timeouts:** None. Every listed target completed cleanly with explicit exit status.

---

## 5. Cross-Flag Parity (`-mavx2` vs `-mno-avx2`)

Both builds ran `test_stage1_math` with `-std=c++20 -O2 -ffp-contract=off`:

| Metric | Scalar (`-mno-avx2`) | AVX2 (`-mavx2`) |
|---|---|---|
| RNG mean / var | `-0.00144472` / `1.01298` | `-0.00144472` / `1.01298` |
| SIMD/scalar `max_diff` | `0` | `2.13163e-14` |
| Activations `worst_err` | `2.90979e-10` | `2.90979e-10` |
| RK4 ODE `err` | `3.09129e-11` | `3.09129e-11` |
| 200x GEMV(512x512) | `52.0142 ms` vs `52.4126 ms` | `14.9769 ms` vs `51.3457 ms` |
| `live_bytes` | `0` | `0` |

*Audit note:* Compiling `src/math/linalg.cpp` with `-mno-avx2 -Werror` flags 3 unused local variables (`n`, `pa`, `pb`) in the scalar `#else` path of `dot()`; the parity check was compiled without `-Werror`.

---

## 6. Stage 11 Multi-Seed Reliability Sweep (`202611..202620`)

**Aggregate:** **79 / 80 (98.75%) PASS** across 10 seeds (`exp_11_1..exp_11_7`: 10/10 each; `exp_11_8`: 9/10, with `latch=1` on 10/10).

| Seed | `exp_11_1..7` | `exp_11_3` (hits, dist, ret vs greedy) | `exp_11_8` (latch, dist, ret vs greedy) | Seed Total |
|---|---|---|---|---|
| `202611` | 7/7 PASS | `hits=0, d=0.188326, -13.8832 vs -41.4324` | `PASS latch=1, d=0.0718017, -10.7514 vs -351.309` | 8/8 |
| `202612` | 7/7 PASS | `hits=0, d=0.428177, -15.9668 vs -41.8635` | `PASS latch=1, d=0.197682, -14.0479 vs -351.309` | 8/8 |
| `202613` | 7/7 PASS | `hits=0, d=0.621661, -11.4065 vs -41.551` | `PASS latch=1, d=0.51701, -16.1997 vs -351.309` | 8/8 |
| `202614` | 7/7 PASS | `hits=0, d=0.567765, -13.1208 vs -42.0655` | `PASS latch=1, d=0.59176, -17.7348 vs -351.309` | 8/8 |
| `202615` | 7/7 PASS | `hits=0, d=0.447247, -15.5424 vs -42.1671` | `FAIL latch=1, d=0.888934, -18.8839 vs -351.309` | 7/8 |
| `202616` | 7/7 PASS | `hits=0, d=0.249617, -16.1342 vs -41.3723` | `PASS latch=1, d=0.31908, -13.0988 vs -351.309` | 8/8 |
| `202617` | 7/7 PASS | `hits=0, d=0.345519, -11.3737 vs -41.3712` | `PASS latch=1, d=0.314458, -18.6456 vs -351.309` | 8/8 |
| `202618` | 7/7 PASS | `hits=0, d=0.433533, -11.9182 vs -40.7254` | `PASS latch=1, d=0.553372, -10.7052 vs -351.309` | 8/8 |
| `202619` | 7/7 PASS | `hits=0, d=0.197254, -9.25273 vs -41.0274` | `PASS latch=1, d=0.151239, -11.6375 vs -351.309` | 8/8 |
| `202620` | 7/7 PASS | `hits=0, d=0.339953, -9.37502 vs -40.2771` | `PASS latch=1, d=0.205929, -11.3878 vs -351.309` | 8/8 |

---

## 7. Reengineering Lab (`--full`) & Open-Ended Eval (`U1..U4`)

### `reengineering_lab --full` (5/7 PASS)

| Experiment | Status | Pass Rate | Mean ± Std | Baseline | Ablation | Failures / Notes |
|---|---|---|---|---|---|---|
| `exp_a_strategy_emergence` | **PASS** | `1.00` (5/5) | `0.778517 ± 0.0148289` | `0.313715` | `0.785216` | `legacy_L2_dist=0.944096` |
| `exp_b_rep_growth` | **PASS** | `1.00` (5/5) | `12 ± 0` | `2` | `0.344139` | `growth_events=10`, `adapt_util=0.341622` |
| `exp_c_hypothesis_discovery` | **FAIL** | `0.60` (3/5) | `0.206214 ± 0.367505` | `0.634854` | `0.0924049` | `4084: ood_mac=0.938478, macros=8`; `4113: ood_mac=0.0843355, macros=4` |
| `exp_d_autonomous_subgoals` | **FAIL** | `0.60` (6/10) | `-15.2708 ± 3.44363` | `-41.3115` | `-66.2995` | All 4 failures beat greedy by >21 pts & set `sub=1`, missed `dist<0.85` (`0.892..1.117`) |
| `exp_e_temporal_metacognition` | **PASS** | `1.00` (10/10) | `2.03 ± 0` | `0.925` | `-0.18` | `delayed_setup_rate=1.0` |
| `exp_f_honest_transfer` | **PASS** | `1.00` (10/10) | `0.0223024 ± 0.0174444` | `1.09507` | `1.09507` | `vsa_zero_shot=1.0` |
| `exp_g_20seeds_unseen` | **PASS** | `0.80` (16/20) | `-23.1103 ± 20.4756` | `-325.063` | `-125.914` | `latch_rate=0.85`, `mean_dist=0.638322`; fails: `102, 104, 118, 119` |

### `open_ended_eval` (3/4 PASS)

| Experiment | Status | Pass Rate | Mean ± Std | Baseline | Ablation | Failures / Notes |
|---|---|---|---|---|---|---|
| `exp_u1_unseen_diagonal_corridor` | **FAIL** | `0.60` (3/5) | `-36.0226 ± 13.3027` | `-24.6466` | `-46.9126` | `8211: -55.7443 (h=4, d=0.918431)`; `8248: -48.319 (h=2, d=0.36874)` |
| `exp_u2_novel_operator_lifecycle` | **PASS** | `0.80` (4/5) | `0.111489 ± 0.153733` | `0.671323` | `0.671323` | `records=20 (retained=20)`; fail: `8364: ood_mv=0.410558` |
| `exp_u3_objective_and_channel_evolution` | **PASS** | `1.00` (5/5) | `24.4 ± 3.00666` | `0` | `16.6` | `dyn_objs=24.4 (effective=16.6), mech_records=5.4` |
| `exp_u4_composite_unseen_problem` | **PASS** | `1.00` (5/5) | `0.0733985 ± 0.012317` | `0.37015` | `0.37015` | `post_shift_adapt_mse=0.073399` vs `frozen_abl=0.370150` |

---

## 8. Independent Open-Ended Discovery Suite (`Tests A–E`, Phase 6)

Raw JSON persisted to `redqueen/logs/open_ended_discovery_suite.json` (source `8df68eca3a62648e`, bin `081d33cae4022ac9`, `41231.7 ms`, `PeakTrackedKB=2001.94`, `VmRSS_KB=8680`, `live_bytes=0`):

| Test | Status | Pass Rate | Mean ± Std | Baseline | Ablation | Key Evidence |
|---|---|---|---|---|---|---|
| `test_a_novel_operator_discovery` | **PASS** | `1.00` (5/5) | `0.0395725 ± 0.0300131` | `0.633163` (poly1D) | `0.817661` (mean) | `records=18 (retained=18, prov_seeds=5/5)` |
| `test_b_novel_representation_discovery` | **PASS** | `1.00` (5/5) | `0.110395 ± 0.0151992` | `0.629572` (fixed2D) | `0.629572` | `final_dim=13.4` (init `2`) |
| `test_c_novel_control_mechanism_discovery` | **PASS** | `1.00` (5/5) | `7.8 ± 0.748331` ch | `6` (static) | `0.45568` (MSE) | `mean_ch=7.8, mean_hubs=7.8`, `tail_mse_dyn=0.461818` vs `0.45568` |
| `test_d_novel_objective_discovery` | **PASS** | `1.00` (5/5) | `0.447302 ± 0.0390206` | `0.446365` (off) | `0.446365` | `mean_objs=13.2, mean_impacted=10.8` |
| `test_e_composite_unseen_problem` | **FAIL** | `0.20` (1/5) | `-234.82 ± 109.98` | `-296.054` (greedy) | `-113.699` (no_sub) | `9554` solved (`-15.1403`); `9501, 9607, 9660, 9713` grazed barrier (`-280..-297`) |

---

## 9. Failure Analysis & Root Causes

1. **`exp_c_hypothesis_discovery` (3/5):** Inside `[-1.4, 1.4]^3`, surrogates such as `tanh(x1)*sin(x0)` match `sin(x0*x1)` closely in 4-fold CV MSE (`~0.001`), so macros extracted from Task 1 occasionally extrapolate poorly on `[-2.0, 2.0]^3` (`seed=4084: 0.938478`).
2. **`exp_d_autonomous_subgoals` (6/10):** All 4 failing seeds activated subgoals (`sub=1`) and beat greedy by +21 to +28 return points (`-13.38..-19.28` vs `-40.59..-42.14`), but stopped at `dist=0.892..1.117` (just outside `<0.85`) due to waypoint tracking slowing down near intermediate nodes.
3. **`exp_u1_unseen_diagonal_corridor` (3/5 pass rate, mean `-36.02` vs greedy `-24.65`):** The 32-unit MLP reward head blurs narrow safe gaps. Switching intermediate graph waypoints to empirical hazard avoidance improved pass rate from `1/5 -> 3/5`, but seeds `8211` and `8248` still brushed the barrier shoulder (`h=4, h=2`), pulling mean return below greedy.
4. **`test_e_composite_unseen_problem` (1/5):** Under unmodeled mid-episode drift reversal (`±0.06`) with a narrow gap and bouncing barrier, the static-offline RSSM and empirical waypoint tracker stalled against the barrier shoulder on 4/5 seeds while `no_sub_abl` achieved `-113.699`.

---

## 10. Mechanism Lifecycle & Functional Ablation Evidence

- **Dynamic Control Channels (`>6`):** In `test_c`, `PbwmController::channel_dim()` expanded from `6` to `7–9` (mean `7.8`) and `DynamicCognitiveGraph::hub_count()` matched (`7.8`), each logged as an `AgentMechanismRecord` with `construction_history`, `baseline_score`, `validated_score`, `accepted`, and `retained`. *Honest note:* On the 3-regime i.i.d. regression stream in `test_c`, expanded channels produced slightly higher tail MSE (`0.461818` vs `0.455680` static-6), showing expansion **mechanistically works** but does not yet automatically beat static-6 on every non-stationary stream.
- **Composable Dynamic Objectives:** In `test_d`, objectives fired with nonzero weights and impacted execution (`mean_objs=13.2, mean_impacted=10.8`), with post-shift MSE nearly matching the off ablation (`0.447302` vs `0.446365`). Damping `obj_lr_boost` from `1.85` to `1.35` eliminated earlier overshoot (`0.4601 -> 0.4473`).
- **Multi-Family Operator Synthesis:** In `test_a`, residual $\eta^2$ detection + `RadialGaussian` / `RationalCauchy` / `TanhBasis` CV race reduced OOD MSE from `0.633163` (poly1D) and `0.817661` (mean) to **`0.0395725`** (`5/5` seeds, `18/18` retained with full provenance).

---

## 11. Domain-Hint & Constraint Compliance Audit

- `grep -rnIE '\b(pad|latch|wall)\b' redqueen/src redqueen/include` returned only **1** benign English comment (`cognitive_controller.cpp:1089`: `// If a control channel was dynamically expanded between select & learn, pad prior gains cleanly`). **Zero** `latch`, **zero** `wall`, **zero** hardcoded task hints or seed branches in `src/` or `include/`.
- **Zero** duplicate `redqueen_v2/` folders created; all modifications reside inside `/redqueen/`.
- `README.md` was **not modified**.
- No thresholds were lowered to force passing results; failures in `exp_c`, `exp_d`, `exp_u1`, and `test_e` are reported verbatim.

---

## 12. Honest Limitations & Recommended Next Work

1. **Non-stationary spatial adaptation (`U1`, `test_e`):** Adding online world-model adaptation and signed-distance corridor clearance margins inside `plan_graph_waypoints()` should eliminate shoulder-grazing and drift stalls without hurting `exp_d` or `exp_g`.
2. **OOD-aware symbolic selection (`exp_c`, `exp_u2`):** Adding range-extrapolation stability checks (leave-extreme-out CV fold) will distinguish true `sin(x0*x1)` from local `tanh(x1)*sin(x0)` surrogates.
3. **Closed-loop utility gain for expanded channels (`test_c`) & objectives (`test_d`):** Current runtime expansion and objective synthesis are functionally connected, safe, and prunable, yet provide modest/neutral MSE delta on synthetic i.i.d. regime shifts. Testing them on coupled multi-objective control tasks with genuine credit-assignment bottlenecks is the next critical step.
4. **Scalar `-Werror` cleanup:** Remove unused `n`, `pa`, `pb` locals in the `#else` scalar branch of `dot()` in `redqueen/src/math/linalg.cpp`.
