# STAGE 5 — BUILD PARITY, SANITIZER & FINALIZATION REPORT

**Mission Phase:** First Stable Cognitive Core — Stage 5 (Verification & Hardening)  
**Target Directory:** `/redqueen/`  
**Final Source Fingerprint:** `090727a979903395 (61 files)`  
**Compiler:** `g++ 12.2.0` (`x86_64`)  
**Strict Flags:** `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`  
**README.md Modified:** **No** (`Size: 16822`, original birth/mtime `2026-12-26 07:57:49 UTC` untouched)

---

## 1. Clean Strict-Flag Build Verification

Executed `make -C redqueen clean` followed by clean compilation of all 20 unit test and empirical laboratory binaries under `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`:
- **Compiler Warnings:** **0** (`-Werror` active on all core objects, unit tests, and labs).
- **Unit Test Suite Execution (`11/11` targets PASS, `tracked_live_bytes = 0`):**
  - `test_stage1_math` (AVX2 math invariants): **PASS**
  - `test_stage1_reliability` (`F-07, F-08, F-14, F-18`, Stage 1.1 guards): **PASS (`61/61`)**
  - `test_stage2_contracts`: **PASS**
  - `test_stage3_neural` & `exp_stage3_lab`: **PASS** (`PC 6.95e-2->2.12e-2`, `CfC 0.003624`, `8.39x` vs RK4-LTC, `ALIF 100%` vs `LIF 68.3%`)
  - `test_stage4_memory`: **PASS** (`DAM p=8 100% vs Hopfield 0%`, `CLS_WithReplay 2.48e-6 vs 0.0292`)
  - `test_stage5_reasoning`: **PASS** (`VSA Peso sim=0.7012`, `MathProcessor deg=2 MSE=3.14e-5`, `1-2-AX 100%`)
  - `test_stage6_simulation`: **PASS** (`WorldModel ObsMSE 0.00232`, `CEM Return -6.18 vs -21.05`)
  - `test_stage8_integration`: **PASS** (`Regime0 0.00218 -> Self-Corrected 0.00310` vs Frozen `0.2276`, `0.136 ms/step`)
  - `test_v2_adaptive`: **PASS (`20/20`)**
  - `test_diagnostics`: **PASS (`26/26`)** (`state_hash=e1858126a72ce959` across `OFF_DETACHED..TRACE`)
  - `test_stage2_3_regressions`: **PASS (`6/6`)** (`F-01`, `F-02`, `F-04`, `F-05`, `F-06`, `F-10`, `F-12`, `M-03`)

---

## 2. Scalar Parity Check (`-mno-avx2` vs `-mavx2`)

Built and executed `test_v2_adaptive`, `test_stage2_3_regressions`, and `test_diagnostics` in a clean temporary build directory (`BUILD_DIR=build_noavx2`, subsequently removed) with `-mno-avx2` and `-ffp-contract=off`:

| Suite | `-mno-avx2` Outcome | Cross-ISA Comparison vs `-mavx2` |
| :--- | :---: | :--- |
| `test_v2_adaptive` | **PASS (`20/20`, `live_bytes=0`)** | Identical printed metrics (`g0=0.939033`, `MSE=1.0972e-09`, `ood_mse=0.00654547`, `d_rls=0.0982075`). |
| `test_stage2_3_regressions` | **PASS (`6/6`, `live_bytes=0`)** | Identical metrics (`inf0=0`, `tiny=6.94778e-12`, `F-01 pre=0.136002 -> post=0.0155836`, `F-02 err=1.41798e-07`), sub-`1e-10` finite-difference AD rounding (`9.0422e-11` vs `6.94705e-11`). |
| `test_diagnostics` | **PASS (`26/26`, `live_bytes=0`)** | Identical event counts (`0, 0, 124, 369, 489`), intra-target bit-exact parity (`exact_parity=true`). Note: scalar summation order (`((a+b)+c)+d`) produces distinct IEEE-754 reduction LSBs vs AVX2 4-lane tree reduction (`state_hash = 2bad72303c5052a6` vs `e1858126a72ce959`). |

---

## 3. Memory Safety & Undefined Behavior Verification (`ASan + UBSan + LSan`)

Compiled incrementally with `-std=c++20 -O1 -g -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address,undefined -fno-omit-frame-pointer` and executed with `ASAN_OPTIONS=detect_leaks=1`:
- `test_v2_adaptive_san`: **PASS (`20/20`)** — 0 ASan errors, 0 UBSan errors, 0 memory leaks.
- `test_stage1_reliability_san`: **PASS (`61/61`)** — 0 ASan errors, 0 UBSan errors, 0 memory leaks.
- `test_stage2_3_regressions_san`: **PASS (`6/6`)** — 0 ASan errors, 0 UBSan errors, 0 memory leaks.

---

## 4. Provenance, Log Integrity & Constraints Check

- `python3 scripts/verify_lab_logs.py` -> **Exit `0`** (`[AUDIT PASS] All 10 categories verified`, `source_hash=090727a979903395 (61 files)`, `exact_repro=True`).
- `python3 scripts/verify_lab_logs.py --gen12` -> **Exit `0`** (`[GEN12 AUDIT PASS] All 12 generalization categories verified`, `120 seed runs`, `source_hash=090727a979903395 (61 files)`).
- `python3 scripts/verify_lab_logs.py --stage11` -> **Exit `1` (honest)** (`7/8` pass; flags `exp_11_6_spiking_integration` threshold failure transparently without suppression).
- All active JSON logs under `redqueen/logs/` stamp the identical unified `source_hash = 090727a979903395 (61 files)`.
- `README.md` integrity confirmed (`16822` bytes, unmodified). No duplicate `/redqueen/` workspace created.
