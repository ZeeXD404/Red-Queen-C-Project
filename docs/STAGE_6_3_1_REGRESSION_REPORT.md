# Stage 6.3.1 — Regression, Sanitizer, Scalar Parity & Resource Report

**Source Fingerprint**: `2efde25ac4a5d323 (71 files)`  
**Compiler**: `g++ 12.2.0` (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`)  
**`README.md` SHA-256**: `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (unchanged)  
**Historical Snapshot**: `stage6_1_hardening_results.json` byte-identical to `stage6_1_hardening_results.historical_stage6_2.json` (`cmp` exit 0)

---

## 1. Normal AVX2 Regression Suite

| Suite / Target | Status | Details |
|---|---|---|
| `stage1` | PASS | Baseline core checks passed |
| `stage1_reliability` | **61/61 PASS** | Zero failures, zero tracked leaks |
| `stage2`, `stage3`, `stage4`, `stage5`, `stage6`, `stage8` | PASS | All passed (`tracked_aligned_live_bytes=0`) |
| `v2_tests` | PASS | All adaptive unit tests passed (`tracked_aligned_live_bytes=0`) |
| `diag_tests` | **26/26 PASS** | Bit-exact `state_hash=52ffc8ef5efc0961` across `OFF_DETACHED..TRACE` |
| `stage2_3_regressions` | **6/6 PASS** | All Stage 2 & 3 regressions passed (`live_bytes=0`) |
| `stage6_1_tests` | **30/30 PASS** | Active memory C1–C7, DAM prec/rec=1.0/1.0 fpr=0.0, zero OFF/TRACE divergence |
| `stage6_1_hardening` | **24/24 PASS** | LRS-3 10k horizon bounded (`aligned_delta_5k_10k=139008`, `heap_uordblks_delta=204864`, `fordblks=4002192`); historical JSON restored immediately |
| `stage6_2_tests` | **16/16 PASS** | Continual learning CL-1..CL-10, exact OFF == TRACE |
| `stage6_2_repair_tests` | **40/40 PASS** | CR-1..10, EI-1..10, RS-1..10, BA-1..10 |
| `stage6_3_tests` | **18/18 PASS** | HYP-1..10, CORR-1 (`1.27 vs 9.00`), DUP-1, DIAG-1 (10/10 events + OFF==TRACE), ABL-1..5 |
| `stage6_3_1_tests` | **69/69 PASS** | H31-SELF/GEN/INTEG/TRACE/BRANCH/REV/ABL |
| `stage7` (`red_queen_lab`) | **10/10 PASS** | `exact_repro=True`, `peak_tracked_aligned=1160.4 KB`, `VmRSS=10188 KB` (`verify_lab_logs.py` PASS) |
| `gen12` (`generalization_suite_12cat`) | **12/12 PASS** | 120 seed runs, `ExactBitIdentical=true`, `VmRSS_KB=13000` (`verify_lab_logs.py --gen12` PASS) |
| `iter2_audit` | PASS | Pairs A–G PASS, all numerical safety & 400-step RLS stress PASS (`live_delta=0`, `rss_kb=[16604,16604,16604]`) |
| `reengineering_lab` | **6/7** *(pre-existing)* | `ExactBitIdentical=true`, `PeakTrackedKB=5506.75`, `MaxVmRSS_KB=14628`, `tracked_live_bytes=0`; `[PARTIAL] exp_a_strategy_emergence` |
| `stage11` (`stage11_cognitive_audit`) | **6/8** *(pre-existing)* | `ExactBitIdentical=true`, `PeakTrackedKB=6844.69`, `VmRSS_KB=20900`, `live_bytes=0`; `[FAIL] exp_11_5_metacognition`, `[FAIL] exp_11_6_spiking_integration` |

Zero regressions were introduced by Stage 6.3.1.

---

## 2. Pre-Existing Open Failures (Unmodified, Root-Cause Documented)

| Failure | Measured Result | Root Cause Summary |
|---|---|---|
| `reengineering_lab: exp_a_strategy_emergence` | `v2_util=0.699363 < no_disc_abl=0.745624` (vs `untrained_base=0.299890`) | Crystallization/library selection overhead over `t>=200` slightly trails the non-crystallizing ablation despite beating the untrained baseline by >2.3×. |
| `stage11: exp_11_5_metacognition` | Single-seed `meta_util=0.481287 < fast_util=0.599734`; multi-seed `0.607739 < 0.640879` (`fast_on_fam=1.0`, `fast_on_nov=0.0886/0.2381`) | Heavy `COST_WEIGHT=0.45` penalizes `DeliberateSimulation` exploration overhead on novel inputs enough that constant `FastAssociativeRecall` edges out aggregate utility. |
| `stage11: exp_11_6_spiking_integration` | `spiking_acc=1.0 == no_spike_abl_acc=1.0` (while `full_mse=0.022238 << abl_mse=0.170598`; multi-seed `0.021763 << 0.621111`) | The ablated agent retains `use_cfc_pathway=true`, and CfC recurrent state alone suffices to hold binary cue sign across 6 distractor steps despite much higher MSE. |

---

## 3. Sanitizer Suite (`-fsanitize=address,undefined` + LSan)

All **8/8** sanitizer binaries compiled cleanly (`-Wall -Wextra -Wpedantic -Werror`) and exited with **0 ASan errors, 0 UBSan errors, 0 LSan leaks**:

| Binary | Result |
|---|---|
| `test_stage6_3_1_hardening_san` | **69/69 PASS** |
| `test_stage6_3_reasoning_san` | **18/18 PASS** |
| `test_stage6_2_integrity_repair_san` | **40/40 PASS** |
| `test_stage6_2_continual_learning_san` | **16/16 PASS** |
| `test_stage6_1_hardening_san` | **24/24 PASS** |
| `test_stage6_1_active_memory_san` | **30/30 PASS** |
| `test_stage1_reliability_san` | **61/61 PASS** |
| `test_v2_adaptive_san` | **PASS** (`tracked_aligned_live_bytes=0`) |

All saved non-ASan JSON logs (`stage6_2_repair_memory_audit.json`, `stage6_3_reasoning_results.json`, `stage6_3_1_results.json`) were backed up prior to sanitizer runs and restored afterwards (`"asan": false`).

---

## 4. Scalar (`-mno-avx2`) Parity Verification

Compiled cleanly into temporary `redqueen/build_scalar` with `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude`:

| Binary | Scalar Result | AVX2 Parity |
|---|---|---|
| `test_stage6_3_1_hardening` | **69/69 PASS** | Exact parity |
| `test_stage6_3_reasoning` | **18/18 PASS** | Exact parity |
| `test_stage6_2_integrity_repair` | **40/40 PASS** (`aligned=3315968, uord=4224752`) | Exact parity |

Temporary `redqueen/build_scalar` was removed after verification.

---

## 5. Resource & Memory Accounting (`stage6_2_repair_memory_audit.json`)

Measured cleanly with `"asan": false`, `seed=1001`, `vsa_max_facts=64`, `dam_max_patterns=64`, `cl_max_experiences=384`:

| Horizon | Est. VSA Bytes | Est. CL Bank Bytes | Tracked `AlignedBuffer` (end) | `mallinfo2` `uordblks` (end) | `fordblks` (end) | OS `VmRSS` (KB) | `vsa_kb_norm` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1,000` | `2,572,704` | `314,760` | `3,071,936` | `3,517,088` | `3,560,800` | `15,304` | `6.505804` |
| `5,000` | `2,638,624` | `317,608` | `3,176,320` | `4,013,408` | `3,289,760` | `15,284` | `6.495944` |
| `10,000` | `2,753,984` | `320,727` | `3,315,968` | `4,224,752` | `2,971,920` | `15,180` | `6.541685` |

- `5k -> 10k` growth: `aligned_bytes = 139,648` (< 512 KiB), `uordblks_bytes = 211,344` (< 512 KiB), `VmRSS` flat/declining (`15,304 -> 15,180 KB`).
- Stage 6.3.1 test binary (`stage6_3_1_results.json`): `tracked_live_bytes=0`, `tracked_peak_bytes=1,150,400`, `os_vm_rss_kb=8,648`.
- All losses and `vsa_kb_norm` remained strictly finite across all horizons.
