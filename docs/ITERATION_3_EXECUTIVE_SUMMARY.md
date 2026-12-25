# Red Queen — Iteration 3 Executive Summary

**Audit Role:** Independent Principal AI Systems Architect, Cognitive Architecture Researcher, C++ Systems Engineer, Computational Neuroscience Researcher, and Software Auditor  
**Source Fingerprint (Frozen, Unmodified):** `aecf5cfabb09a656 (58 files)` (SHA-256 impl/headers/Makefile prefix: `c2776b860c5938b0`)  
**Compiler / Platform:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`, Linux `x86_64` (gVisor 4.19, 4 CPUs), `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`  
**Audit Date (UTC):** `2026-12-25`  
**Source Preservation:** Zero edits made to `redqueen/include/`, `redqueen/src/`, `redqueen/tests/`, `redqueen/experiments/`, `redqueen/Makefile`, or `README.md`. All custom isolation probes ran strictly from `/tmp/` and were deleted after execution.

---

## 1. Bottom-Line Verdict

Red Queen is a **well-engineered, deterministic, warning-free C++20 neuro-symbolic laboratory prototype** (~28,384 lines across 55 C/C++ files) with genuine online adaptation, closed-loop MPC/graph planning, AST/VSA symbolic reasoning, and reproducible diagnostics. However, **this forensic audit uncovered critical architectural disconnections, flawed benchmark PASS gates, and mathematical bugs that were masked by prior summaries:**

1. **Orphaned Consolidation Pathway (`P0`, CONFIRMED):** `RedQueenAgent::consolidate()` and all `cls_.consolidate_replay()` calls train `cls_.pc_`, an **internal `PredictiveCodingNetwork` that is never queried anywhere in `RedQueenAgent`**. Predictions use the separate `pc_net_` member (plus `cfc_core_`, `eprop_core_`, `active_hyp_`, and `cls_.hippocampus()` DAM). Calling `consolidate(40, 0.03)` produced **0.0000 change** in `exp4` L3 (`1.5556 -> 1.5556` and `disjoint_AB: 0.6943 -> 0.6943`).
2. **Ill-Posed `exp4` L3 Test + Global Hypothesis Override (`P0`, CONFIRMED):** Task A (`sin(x0)+0.4*x1`) and Task B (`1.5*cos(x0*x2)-0.7*tanh(x1-x3)`) share the **exact same input distribution `U[-1.4, 1.4]^4` with zero task/context cue**. The theoretical Bayes-optimal irreducible conflict floor is `E[(fA - fB)^2] = 2.6349`, yielding a minimum joint MSE of `0.6587`—**above the test threshold of `0.65`**. Resetting `active_hyp_` lowers `A->B` MSE from `1.5556` to `1.1612` (`-0.3944`), proving `active_hyp_` is a genuine *contributing* amplifier, not the sole root cause.
3. **PASS Labels Masking Negative Ablations (`P0`, OBSERVED & EXPERIMENTALLY SUPPORTED):** Five suites marked `[PASS]` perform **worse** than their own ablations because their pass gates check structural existence (`ch > 6`, `objs >= 1`, `crystallizations >= 1`) rather than beating the ablation:
   - `exp1_genuine_mechanism_invention` (`[PASS]`): `full_ood=0.3493` vs `no_gate_ood=0.2997` (**+16.5% worse**).
   - `test_c_novel_control_mechanism_discovery` (`[PASS]`): `tail_mse_dyn=0.2376` vs `static6=0.2339` (**+1.6% worse**).
   - `test_d_novel_objective_discovery` (`[PASS]`): `post_shift_mse_on=0.4191` vs `off_abl=0.4184` (**+0.17% worse**).
   - `exp_a_strategy_emergence` (`[PASS]`): `v2_util=0.7673` vs `no_disc_abl=0.7846` (**-0.0173 lower utility**).
   - `exp_b_rep_growth` (`[PASS]`): `adapt_util=0.3328` vs `fixed2D_abl_util=0.3630` (**-0.0301 lower utility**).
4. **Anisotropic Barrier Risk Kernel (`P1`, CONFIRMED):** `LatentWorldModel::estimate_segment_risk()` sums unnormalized isotropic point risks across `samples`, making a **non-crossing parallel slide** (`y=0.22`) score **41%–53% higher risk** than a **straight-through barrier crossing** (`2.8163 vs 1.9968` at 17 samples; `1.5378 vs 1.0018` at 9 samples). Combined with `enable_plasticity=false` suppressing hazard recording during evaluation, `test_e` fails (`2/5`, `rq_ret=-168.408` worse than `no_sub_abl=-148.326`) and `exp_g` `seed=114` misses its goal (`latch=1, dist=1.26685`).
5. **DAM Near-Duplicate Interference Is Fundamental, Not Just Dimension (`P1`, CONFIRMED):** Prior Iteration 2 claims implied raising dimension to 64D fixes interference. Our sensitivity sweep proves clustered noisy distractors (`target + N(0, 0.45)`) produce **`0/10` hits even at `dim=64, p=8`** (`dam_mse=0.3099`, `max_cos=0.9423`), and even `exp(16*cos)` softmax yields only `0–2/10` hits. `cat_03` passes (`100%`) solely because its 80 keys are orthogonal-like independent vectors.
6. **Memory Safety & Numerical Blind Spots (`P1`, CONFIRMED):**
   - `MemoryTracker` tracks **only `AlignedBuffer`**; a 2 MB `std::vector<double>` allocation registers **`0` bytes** delta. Thus `live_bytes=0` does NOT cover STL containers. (However, full LeakSanitizer `detect_leaks=1` + ASan + UBSan passed with exit 0 on `test_stage1_math` and `test_stage4_memory`.)
   - `SelfEvaluator::suggest_plasticity()` **doubles the learning rate (`2x`)** when `anomaly_detected` fires due to a **NaN/corrupt `CognitiveState`**.
   - `PredictiveCodingNetwork`, `ContinuousTimeModel`, `EpropRecurrentNetwork`, and `DenseAssociativeMemory` lack `std::isfinite` input guards; e-prop's Heaviside spike silently converts NaN to `0` spikes, killing the neuron pool (`fr_after=0.0000`) while emitting finite outputs.
   - `ContinuousTimeModel` CfC sets `time_gate = sigmoid(-softplus(f_raw)*dt)`, which converges to **`0.5` (not `1.0`) as `dt -> 0+`**.

---

## 2. Priority Findings Summary

| Priority | Count | Key IDs |
|---|---|---|
| **P0 — Critical** | 3 | `F-01` Orphaned `cls_.pc_` replay, `F-02` `exp4` L3 ill-posed Bayes conflict + `active_hyp_` override, `F-03` Misleading structural PASS gates masking negative ablations |
| **P1 — High** | 7 | `F-04` Unnormalized isotropic `estimate_segment_risk`, `F-05` `enable_plasticity=false` hazard blindness, `F-06` DAM clustered-distractor interference, `F-07` `SelfEvaluator` 2x LR boost on NaN + missing neural NaN guards, `F-08` `MemoryTracker` STL blind spot, `F-09` Stale/mixed provenance (`audit_manifest.json`, `/logs/`, missing fingerprint in `red_queen_lab`), `F-10` CfC `dt->0` gate inconsistency & unimplemented LTC-RK4 backbone learning |
| **P2 — Medium** | 6 | `F-11` Concrete coupling (contracts unused polymorphically; `IPlasticityRule` unimplemented), `F-12` Circular `diag/` <-> `engine/` include coupling & zero subsystem-level tracing, `F-13` Per-step heap allocations in `rk4_step`/`cfc_cell`/`eprop_rnn`, `F-14` `linalg` NaN/overflow/underflow gaps & DAM unsigned `step` underflow, `F-15` Monolithic files (`red_queen_agent.cpp` 3,001 lines), `F-16` High `MechanismSynthesizer` extrapolation variance (`far_ood=0.54+-1.00`) & fixed 17-`CompOp` ceiling |
| **P3 — Low** | 2 | `F-17` `BumpArena` unused by production `src/`, `F-18` `hash_source_tree()` lacks extension filter & delimiter between path and file bytes |

---

## 3. Honest Capability Classification

| Capability Claim | Verdict | Basis |
|---|---|---|
| Deterministic C++20 runtime, zero warnings, clean ASan/UBSan/LSan (tested targets) | **CONFIRMED** | 17 binaries clean; `ExactBitIdentical=true`; `test_stage1_math` & `test_stage4_memory` LSan exit 0 |
| Online adaptation to non-stationary numerical shifts | **EXPERIMENTALLY SUPPORTED** | 10-seed shifts: adaptive beats frozen 9–10/10 across all 5 severities |
| Hierarchical subgoal planning with discrete mode switch | **PARTIAL** | `exp_g` 19/20 (`latch=1.0`, `seed=114` fails); `test_e` 2/5 fails (`rq < no_sub_abl`) |
| Continual learning without catastrophic forgetting | **FAIL / NOT PROVEN** | `cls_.pc_` replay is disconnected from `RedQueenAgent` predictions; `exp4` L3 fails `0/5` |
| Associative memory under near-duplicate distractors | **FAIL** | `0/10` hits at `dim=8,16,32,64` under `N(0,0.45)` distractors |
| True operator/primitive invention (emergence beyond `CompOp`) | **NOT PROVEN** | Strictly bounded to 17 programmer-defined `CompOp` primitives + 3 `OpFamily` kernels |
| General intelligence / real-world perception / Android readiness | **NOT ACHIEVED** | Low-D synthetic vectors only; no vision/audio/language; heavy per-step heap allocs & 4–6s/episode planning latency |

---

## 4. Deliverable Index
1. `docs/ITERATION_3_EXECUTIVE_SUMMARY.md`
2. `docs/ITERATION_3_FORENSIC_SOURCE_AUDIT.md`
3. `docs/ITERATION_3_COGNITIVE_ARCHITECTURE_AUDIT.md`
4. `docs/ITERATION_3_MEMORY_LEARNING_AUDIT.md`
5. `docs/ITERATION_3_REASONING_PLANNING_AUDIT.md`
6. `docs/ITERATION_3_MECHANISM_SYNTHESIS_AUDIT.md`
7. `docs/ITERATION_3_MATHEMATICAL_AUDIT.md`
8. `docs/ITERATION_3_SOFTWARE_RELIABILITY_AUDIT.md`
9. `docs/ITERATION_3_GENERALIZATION_REPORT.md`
10. `docs/ITERATION_3_DIAGNOSTIC_AUDIT.md`
11. `docs/ITERATION_3_REENGINEERING_ROADMAP.md`
12. `docs/ITERATION_3_VALIDATION_MATRIX.md`
13. `logs/iteration_3_audit_manifest.json`
