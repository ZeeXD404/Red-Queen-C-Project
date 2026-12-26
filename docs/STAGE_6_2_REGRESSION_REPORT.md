# Stage 6.2 — Regression, Sanitizer & Parity Report

**Source Fingerprint:** `e826b4d0a6a56e4e` (`66` files; final `cognitive_step()` runtime source verified at `eeacc50065fb4cc1`, only the duplicate JSON key line in `test_stage6_2_continual_learning.cpp` changed afterward)  
**README.md SHA-256:** `93e0b1a57bb18234221ce37b388311f8d992e3cb01f1008dee1de7a1086fccaf` (`16822` bytes — untouched)

## 1. Release Build & Regression Suite (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`)

| Target | Result | Key Evidence |
|---|---|---|
| `stage6_2_tests` | **PASS (16/16)** | `logs/stage6_2_continual_results.json` valid, `OFF == TRACE` exact |
| `stage1_reliability` | **PASS (61/61)** | F-07/F-08/F-14/F-18/S1.1 all pass, `fail=0` |
| `stage2_3_regressions` | **PASS (6/6)** | `F-01`: `pre=0.149096 -> post=0.0297008 vs no_consol=0.149096`; `live_bytes=0` |
| `stage3` + `exp_stage3_lab` | **PASS** | PC/CfC/RK4-LTC/e-prop ALIF all pass |
| `stage4` | **PASS** | DAM `p=8` 100%, CLS interleaved replay mitigated forgetting |
| `stage5` | **PASS** | VSA analogy, MathProcessor BIC, PBWM 1-2-AX 100% |
| `stage6` | **PASS** | RSSM imagination & CEM planning verified |
| `stage7` + `verify_lab_logs.py` | **PASS (10/10)** | `[AUDIT PASS]`, `cat_08` `0.306817 -> 0.003907`, `ExactBitIdentical=true`, `MultiSeedOK=true` |
| `stage8` | **PASS** | `Regime1 AdaptiveMSE=0.003067 vs FrozenMSE=0.227611`, `avg_step_ms=0.2015ms` |
| `v2_tests` | **PASS** | All adaptive v2 unit tests passed, `tracked_aligned_live_bytes=0` |
| `diag_tests` | **PASS (26/26)** | Exact bit-level determinism across all diag levels (`OFF_DETACHED..TRACE`) |
| `stage6_1_tests` | **PASS (30/30)** | WM, VSA KB, DAM `energy()`/`log_abs_energy()`, causal C2/C4/C5/C6/C7 |
| `stage6_1_hardening` | **PASS (24/24)** | DAM-R1..R10, VSA-C1..C10, LRS-1..LRS-4 (10k-step plateau & bit-identical replay) |
| `gen12` + `verify_lab_logs.py --gen12` | **PASS (12/12)** | `[GEN12 AUDIT PASS]`, 120 seed runs, `cat12` `0.011033 vs 0.060597` |
| `iter2_audit` | **PASS** | Pairs A–G pass, shift wins 10/10, `Interleaved` 10/10 (`0.450766`), numerical safety pass |
| `reengineering_lab` (quick) | **5/7 PASS, 2 PARTIAL** | `exp_a_strategy_emergence` & `exp_b_rep_growth`: structural PASS, functional vs ablation FAIL (pre-existing) |
| `stage11` | **7/8 PASS, 1 FAIL** | Pre-existing `[MULTI-SEED FAIL]` / `[FAIL] exp_11_6_spiking_integration` (`spiking_acc=1, no_spike_abl_acc=1, full_mse=0.0309712 < abl_mse=0.150394`). Note: `exp_11_5_metacognition` passed in this run (`meta_util=0.639167 > fast_util=0.599734`). |

Legacy test thresholds were **never** lowered, and pre-existing `stage11` / `reengineering_lab` baseline findings are disclosed verbatim above.

## 2. Sanitizer Verification (`ASan + UBSan + LSan`)

Built via `make -C redqueen -j3 sanitize-build` and executed individually with `ASAN_OPTIONS=detect_leaks=1:symbolize=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`:

| Binary | Result | Errors / Leaks / UB |
|---|---|---|
| `test_stage1_reliability_san` | **PASS (61/61)** | 0 |
| `test_stage6_1_active_memory_san` | **PASS (30/30)** | 0 |
| `test_stage6_1_hardening_san` | **PASS (24/24)** | 0 (`heap_uordblks_delta=0`) |
| `test_stage6_2_continual_learning_san` | **PASS (16/16)** | 0 (exact numeric match vs release) |
| `test_v2_adaptive_san` | **PASS** | 0 |

## 3. Scalar (`-mno-avx2`) Parity Verification

Compiled in temporary `redqueen/build_scalar` with `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude` and deleted after verification:
- `test_stage6_2_continual_learning`: **PASS (16/16)** with identical numeric outputs to AVX2 release (`cl1_overlapping`, `cl2_collinear`, `cl3_disjoint_4task`, `cl5_ablations`, `cl6_subsystems`, `cl7_routing`, `cl8_validation`, `cl9_bounded_horizon`, `cl10_determinism`).
