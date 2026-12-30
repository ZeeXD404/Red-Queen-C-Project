# Phase 1.1 — Multi-Profile Verification & Regression Report

**Source Fingerprint:** `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc` (`115` tracked files)  
**Verification Runner:** `redqueen/scripts/verify_runner.py v2.1.0` (`redqueen/logs/verification_manifest.json`)  
**`/README.md` SHA-256 (unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Profile Verification Matrix (Current Fingerprint)

| Profile / Suite | Build Flags | Passed / Total | Current Status | Notes |
|---|---|---:|---|---|
| **Release AVX2 (`regression`)** | `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2` | **`26 / 26`** | **PASS** | `unit` `12/12`, `stage6` `4/4`, `stage6_3` `2/2`, `stage6_3_2` `1/1`, `stage6_4` `4/4`, `stage6_5` `1/1`, `phase0` `1/1`, `phase1` `1/1` |
| **Debug (`debug`)** | `-std=c++20 -O0 -g3 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2` | **`9 / 9`** | **PASS** | Includes `debug_phase0_p0_closure` (`12.7s`) and `debug_phase1_mkb` (`290.3s`) |
| **Sanitize (`sanitize`)** | `-std=c++20 -O1 -g1 ... -fsanitize=address,undefined` (`ASan+UBSan+LSan`) | **`16 / 16`** | **PASS** | All 16 ASan+UBSan+LSan shards including `san_phase0_p0_closure` (`5.4s`), `san_phase1_mkb` (`233.4s`), `san_stage6_1_hardening` (`249.8s`, `1.24 GB` RSS) passed with zero leaks/UB |
| **Scalar (`scalar`)** | `-std=c++20 -O2 -ffp-contract=off ... -mno-avx2` | **`16 / 17`** | **1 FAIL** | `scalar_phase0_p0_closure`, `scalar_phase1_mkb`, and 14 other shards `PASS`; **`scalar_stage6_1_hardening` failed `LRS-3`** (`heap_uordblks_delta=283440 > 262144` bytes, `+21,296 B` over cap; `aligned_delta_5k_10k=157056 <= 262144`) |

---

## 2. Historical & Separate Verification Tiers (Kept Distinct)

1. **`experiments` suite (`8` legacy experiment binaries):** Not re-run on the Phase 1.1 fingerprint (`0/8` matching current FP; manifest preserves historical baseline records: `4` PASS / `4` historical FAIL [`exp_stage11_audit`, `exp_reengineering_lab`, `exp_invention_lab`, `exp_gen12`]).
2. **Phase 1.1 Scientific Validation Lab (`phase1_mkb_validation_lab`):** Executed on current source state (`exit 0`); emitted all 6 JSONs under `redqueen/logs/phase1_1/`.
3. **Preserved Historical Logs:** `redqueen/logs/phase1/`, `redqueen/logs/phase0/`, and `redqueen/logs/stage6_*/` remain preserved on disk without deletion or overwriting.

---

## 3. Honest Analysis of `scalar_stage6_1_hardening` (`LRS-3`)

- In Release AVX2 (`stage6_1_hardening`), `test_stage6_1_hardening` passes (`run=43.7s`).
- In Scalar (`-mno-avx2`, `scalar_stage6_1_hardening`), 23/24 checks pass (`DAM-R1..R10`, `VSA-C1..C10`, `LRS-1`, `LRS-2`, `LRS-4`), and **`LRS-3` fails solely on `heap_uordblks_delta = 283440` vs `262144` (`+21.3 KB` over threshold)** with `fordblks = 3030544` while `aligned_delta_5k_10k = 157056` remains strictly below `262144`.
- The Stage 6.1 threshold (`262144`) was intentionally **not relaxed** so historical benchmarks remain unmanipulated. Tightening STL heap bucket growth (`P2.2` memory-bounded allocator) remains part of Phase 2.
