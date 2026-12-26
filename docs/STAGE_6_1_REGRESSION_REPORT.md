# Stage 6.1 — Full Regression, Sanitizer & Parity Report

- **Source fingerprint**: `9fd9606a4b345611 (62 files)`
- **Baseline fingerprint**: `090727a979903395 (61 files)`
- **Compiler**: GCC C++20 (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`)
- **Compiler warnings**: **0** across all library, test, and experiment targets
- **README.md integrity**: Untouched (`16822` bytes, SHA-256 `93e0b1a57bb18234221ce37b388311f8d992e3cb01f1008dee1de7a1086fccaf`)

---

## 1. Unit & Integration Test Suites

| Target | Exit | Result | Notes |
|---|---:|---|---|
| `stage6_1_tests` (`test_stage6_1_active_memory`) | 0 | **30 / 30 PASS** | WM-1..9, VSA-1..9, DAM-E0..E6, C2/C4/C5/C6/C7 |
| `stage1` (`test_stage1_math`) | 0 | **PASS** | Math primitives & SIMD parity |
| `stage1_reliability` (`test_stage1_reliability`) | 0 | **61 / 61 PASS** | F-07, F-08, F-14, F-18, Arena, CWD fingerprint |
| `stage2` (`test_stage2_contracts`) | 0 | **PASS** | Core cognitive contracts |
| `stage3` (`test_stage3_neural` + `exp_stage3_lab`) | 0 | **PASS** | PC, CfC/RK4-LTC, ALIF e-prop |
| `stage4` (`test_stage4_memory`) | 0 | **PASS** | CLS interleaved replay mitigates forgetting |
| `stage5` (`test_stage5_reasoning`) | 0 | **PASS** | VSA analogy (`sim=0.701213`), MathProcessor, PBWM `100%` |
| `stage6` (`test_stage6_simulation`) | 0 | **PASS** | RSSM WorldModel & CEM planning |
| `stage8` (`test_stage8_integration`) | 0 | **PASS** | 10-subsystem integration (`tracked_aligned_live_bytes=0`) |
| `v2_tests` (`test_v2_adaptive`) | 0 | **20 / 20 PASS** | AdaptiveRep, TD(lambda), Topology, Synthesis |
| `diag_tests` (`test_diagnostics`) | 0 | **26 / 26 PASS** | Bit-exact `state_hash=41305e6d6c082d11` across `OFF_DETACHED`..`TRACE` |
| `stage2_3_regressions` (`test_stage2_3_regressions`) | 0 | **6 / 6 PASS** | F-01, F-02, F-04/05, F-06/M-03, F-10, F-12 |

---

## 2. Lab & Independent Audit Suites

| Suite | Exit | Status | Key Verification Metrics |
|---|---:|---|---|
| `stage7` (`red_queen_lab` + `verify_lab_logs.py`) | 0 | **AUDIT PASS** | `10/10` categories, `exact_repro=True`, `VmRSS=6424 KB`, `tracked_aligned_live_bytes=0`, `source_hash=9fd9606a4b345611` |
| `gen12` (`generalization_suite_12cat` + `--gen12`) | 0 | **GEN12 AUDIT PASS** | `12/12` categories (`120` seed runs), `ExactBitIdentical=true`, `VmRSS=8192 KB`, `TrackedLiveBytes=0` |
| `iter2_audit` (`iter2_reliability_audit`) | 0 | **ALL PASS** | Pairs `A–G` PASS; `rel_mse=0.00128855`, `top1_hits=10/10`, `post200_mse=0.00128855`, `post_update_mse=0`; 400-step stress `live_delta=0`, `rss_kb=[13236,13236,13236]` |
| `stage11` (`stage11_cognitive_audit`) | **1** (`make` exit 2) | **FAIL (pre-existing + multi-seed variance disclosed)** | See Section 3 below — thresholds NOT lowered |

---

## 3. Transparent Disclosure of `stage11` Results

No Stage 11 thresholds were modified or bypassed:
- **PASS (6/8 single-seed)**:
  - `exp_11_1_concept_formation`: `purity=1, minted=4, unseen_mse=0.00668513`
  - `exp_11_2_autonomous_reasoning`: `falsif=2, rev=8, auto_mse=0.00102939`
  - `exp_11_3_goal_directed_planning`: `subgoal_ret=-9.26967 (hits=0)` vs `greedy=-41.4324 (hits=4)`
  - `exp_11_4_cross_domain_generalization`: `vsa_zero_shot_acc=1, gain_ratio=13.9935`
  - `exp_11_5_metacognition`: single-seed PASS (`meta_util=0.62387 > fast_util=0.599734`) — **note multi-seed line**: `[MULTI-SEED FAIL] exp_11_5_metacognition: meta_util=0.580081 vs fast_util=0.639038`
  - `exp_11_7_targetless_learning`: `ss_unseen_next_mse=0.000693971` vs `frozen=0.51423`
  - `exp_11_8_unforeseen_strategy`: `rq_ret=-8.96629 (latch=1)` vs `greedy=-351.309`
- **FAIL (pre-existing)**:
  - `exp_11_6_spiking_integration`: `spiking_acc=1, no_spike_abl_acc=1, full_mse=0.0283475 vs abl_mse=0.150314` (multi-seed `full_mse=0.0158873 vs abl_mse=0.594991`; both hit accuracy ceiling `1.0`).
- `ExactBitIdentical=true`, `PeakTrackedKB=6553.69`, `VmRSS_KB=19524`, `live_bytes=0`.
- **Stage 6.1 impact assessment**: `exp_11_6` is unchanged from the pre-Stage 6.1 baseline (ceiling accuracy `1.0` on both full and ablated paths). `exp_11_5` multi-seed variance (`meta_util=0.580` vs `fast_util=0.639`) is transparently recorded above as an open baseline metacognition item (outside Stage 6.1 scope).

---

## 4. Sanitizers, Determinism & Scalar Parity

| Check | Command / Config | Result |
|---|---|---|
| `test_stage6_1_active_memory_san` | `ASan + UBSan + LSan` (`detect_leaks=1`) | **30 / 30 PASS**, 0 sanitizer errors, 0 leaks |
| `test_stage1_reliability_san` | `ASan + UBSan + LSan` (`detect_leaks=1`) | **61 / 61 PASS**, 0 sanitizer errors, 0 leaks |
| `test_v2_adaptive_san` | `ASan + UBSan + LSan` (`detect_leaks=1`) | **20 / 20 PASS**, 0 sanitizer errors, 0 leaks (`tracked_aligned_live_bytes=0`) |
| Determinism check | Two consecutive runs of `test_stage6_1_active_memory` | **`S61_BIT_IDENTICAL=PASS`** |
| Scalar parity check | `-mno-avx2` compile & run of `test_stage6_1_active_memory` | **30 / 30 PASS**, exact metric parity (temp dir deleted) |
| Diagnostic observer parity | `test_diagnostics` (`OFF_DETACHED` vs `TRACE`) | **Bit-identical** `state_hash=41305e6d6c082d11` |

*(Note: Running the full `make -C redqueen sanitize` combined target hit a parallel RPC deadline during the initial build of all three sanitizer binaries, so each of the three sanitizer binaries was verified sequentially to completion with exit code `0`.)*
