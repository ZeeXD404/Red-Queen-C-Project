# Task F — Regression, Verification & Sanitizer Test Report

**Important Fingerprint Attribution:**
- Zero files under `src/`, `include/`, or `tests/` were modified in Phase 1.1.1.
- The source fingerprint changed from **`f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc` (`115` files)** to **`10136369f0d329d5edcf4771520688452c0cb204f20154457102487efb965902` (`116` files)** solely because `experiments/phase1_1_1_causal_lab.cpp` was added and registered in `Makefile` (`EXP_NAMES`).
- Results freshly executed in **this Phase 1.1.1 session** are strictly separated below from preserved manifest runs recorded against `f81cfe23...`.

---

## 1. Freshly Executed in Phase 1.1.1

| Target / Binary | Profile / Flags | Command | Exit | Result | Key Evidence |
|---|---|---|---:|---|---|
| `phase0_validation_lab` | Release AVX2 (`-O2 -ffp-contract=off -mavx2`) | `./redqueen/build/bin/phase0_validation_lab redqueen/logs/phase1_1_1/parity` | `0` | `PARTIAL` | `225,801.36 ms`; `cross_interactions`, `e9_cohen_d`, `P0.1`, `P0.2`, `NoReplay` exact match; **`P0_4.SelectivePriority` differs** (`0.684499/0.163405` → `0.685488/0.173379`) |
| `phase1_1_1_causal_lab` | Release AVX2 (`-O2 -ffp-contract=off -mavx2 -Wall -Wextra -Wpedantic -Werror`) | `make -C redqueen -j2 build/bin/phase1_1_1_causal_lab && ./redqueen/build/bin/phase1_1_1_causal_lab redqueen/logs/phase1_1_1` | `0` | `PASS` (harness) | `25,343.31 ms`; all 5 JSON logs valid; surfaced **B2 `skill_gate` defect (`0/5` blocked)** and **`update_prototype_state` `NaN` gap** |
| `test_phase1_mkb` | Release AVX2 | `make -C redqueen -j2 build/bin/test_phase1_mkb && ./redqueen/build/bin/test_phase1_mkb` | `0` | **`PASS`** | All Phase 1 / 1.1 unit, sync, isolation, and 7.5k plateau checks passed |
| `test_phase0_p0_closure` | Release AVX2 | `make -C redqueen -j2 build/bin/test_phase0_p0_closure && ./redqueen/build/bin/test_phase0_p0_closure` | `0` | **`PASS`** | `30 passed, 0 failed` |
| `test_stage6_1_hardening` | Release AVX2 (`-mavx2`) | `./redqueen/build/bin/test_stage6_1_hardening` *(isolated `/tmp` cwd)* | `0` | **`PASS`** | `LRS-3`: `aligned=150,528`, `uordblks=251,120 <= 262,144` |
| `test_stage6_1_hardening` | Scalar (`-mno-avx2`) | `./redqueen/build/scalar/bin/test_stage6_1_hardening` *(isolated `/tmp` cwd)* | `1` | **`FAIL`** | `LRS-3`: `aligned=157,056`, **`uordblks=283,440 > 262,144`** (root cause proven; threshold untouched) |

---

## 2. Manifest Shards Recorded Against Unmodified Core FP `f81cfe23...` (NOT Re-Run on `10136369...`)

Source: `redqueen/logs/verification_manifest.json` (`76` shards, `71 PASS`, `5 FAIL`, `372` history entries). Because `src/`, `include/`, and `tests/` are byte-identical to `f81cfe23...`, these results remain informative for the unmodified core, but are explicitly flagged as **prior-FP manifest records** (not freshly re-run under `10136369...`):

| Suite | Total | PASS | FAIL | Matching `f81cfe23...` | Notes |
|---|---:|---:|---:|---:|---|
| `unit` (Release AVX2) | `12` | `12` | `0` | `12` | All unit checks pass |
| `stage6` + `stage6_3` + `stage6_3_2` + `stage6_4` + `stage6_5` + `phase0` + `phase1` (Release AVX2) | `14` | `14` | `0` | `14` | Total Release AVX2 regression = **`26/26 PASS`** |
| `debug` (`-O0 -g3`) | `9` | `9` | `0` | `9` | Prebuilt `build/debug_avx2/bin/test_phase1_mkb` absent on disk |
| `sanitize` (`ASan+UBSan+LSan`) | `16` | `16` | `0` | `16` | Prebuilt `build/san_avx2/bin/test_phase1_mkb` absent on disk; heavy sanitize rebuilds avoided in this session to prevent container timeouts |
| `scalar` (`-O2 -mno-avx2`) | `17` | `16` | `1` | `17` | `scalar_stage6_1_hardening` `FAIL` (`LRS-3`) |
| `experiments` | `8` | `4` | `4` | `0` | Stale historical records preserved (`exp_stage11_audit`, `exp_reengineering_lab`, `exp_invention_lab`, `exp_gen12` failed historically) |

---

## 3. JSON Validation & Preservation Checks

- All 9 JSON outputs in `redqueen/logs/phase1_1_1/` and `redqueen/logs/phase1_1_1/parity/` passed `python3 -m json.tool` (plus `scalar_lrs3_decomposition.json` created from verified probe outputs).
- `/README.md` SHA-256 verified unmodified: `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`.
- All historical log directories (`logs/phase0/`, `logs/phase1/`, `logs/phase1_1/`, `logs/stage6_5/`, `logs/stage6_4*/`, `logs/stage6_1_hardening_results.historical_stage6_2.json`) intact and unmodified.
