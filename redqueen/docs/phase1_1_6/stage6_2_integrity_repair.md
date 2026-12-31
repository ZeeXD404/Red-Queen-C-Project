# Phase 1.1.6 Stage 6.2 Integrity Repair Report (D)

**Raw Artifacts:**
- `redqueen/logs/phase1_1_6/stage6_2_repair_root.txt`
- `redqueen/logs/phase1_1_6/stage6_2_repair_tmp_default.txt`
- `redqueen/logs/phase1_1_6/stage6_2_repair_tmp_explicit.txt`
- `redqueen/logs/phase1_1_6/test_stage1_reliability_recheck.txt`
- `redqueen/logs/phase1_1_6/test_stage1_reliability_scalar.txt`
- `redqueen/logs/phase1_1_6/regression_scalar.txt`
- `redqueen/logs/phase1_1_6/sanitizers.txt`

## Problem Diagnosed
1. Prior to Phase 1.1.6, `test_stage6_2_integrity_repair` failed **`37/40`** when executed from `/tmp` (`BA-1`, `BA-9`, `BA-10`) because relative `logs/` resolution and `find_project_root()` assumed the working directory was `redqueen/`.
2. During Phase 1.1.6 regression testing, an initial unconditional `/proc/self/exe` fallback inside `find_project_root()` fixed Stage 6.2 from `/tmp` but broke Stage 1.1's `F18_fingerprint_outside_repo_returns_unavailable` check in `test_stage1_reliability` (which requires `hash_source_tree()` to return `"unavailable"` when invoked from `/tmp` with no override).

## Clean Root-Cause Fix (Zero Assertion Relaxations)
1. **`include/redqueen/core/fingerprint.hpp`**:
   - Added `bool allow_exe_fallback = true` parameter to `ExperimentFingerprint::find_project_root(bool allow_exe_fallback = true)`.
   - Kept explicit override (`set_project_root_override`), `RQ_PROJECT_ROOT` env var, and CWD ancestor walk active in all modes.
   - Updated `hash_source_tree()` to call `find_project_root(false)`, preserving the strict Stage 1.1 F18 out-of-repo contract.
2. **`tests/test_stage6_2_integrity_repair.cpp`**:
   - Added CLI flags `--project-root`, `--logs-dir`, and `--workdir`.
   - Added portable `resolve_read_logs_path()` / `resolve_logs_path()`.
   - In `main()`, when `--project-root` is not explicitly provided, resolved `detected = ExperimentFingerprint::find_project_root(true)` and called `set_project_root_override(detected.generic_string())` locally for that test binary so `BA-9` captures the real 64-bit source hash even when launched from `/tmp` with zero CLI arguments.

## Verification Matrix (All 40 Assertions Intact)

| Binary | Working Directory / Mode | Result | Source Hash (`BA-9` / `F18`) |
|--------|--------------------------|--------|-------------------------------|
| AVX2 `test_stage6_2_integrity_repair` | `redqueen/` (`--logs-dir /tmp/rq_s62_root/logs --workdir /tmp/rq_s62_root`) | **`40/40 passed, 0 failed`** | Real 64-bit hash (126 files) |
| AVX2 `test_stage6_2_integrity_repair` | `/tmp` default (no CLI args) | **`40/40 passed, 0 failed`** | Real 64-bit hash (126 files) |
| AVX2 `test_stage6_2_integrity_repair` | `/tmp` explicit (`--project-root --logs-dir --workdir`) | **`40/40 passed, 0 failed`** | Real 64-bit hash (126 files) |
| Scalar `test_stage6_2_integrity_repair` | `/tmp` default (no CLI args) | **`40/40 passed, 0 failed`** | `3444dbe9765296dc (126 files)` |
| Scalar `test_stage6_2_integrity_repair` | `/tmp` explicit CLI flags | **`40/40 passed, 0 failed`** | `3444dbe9765296dc (126 files)` |
| Sanitizer `test_stage6_2_integrity_repair` | `/tmp` explicit CLI flags (ASan+UBSan+LSan) | **`40/40 passed, 0 failed`** | `3444dbe9765296dc (126 files)` |
| AVX2 `test_stage1_reliability` | repo root | **`61 passed, 0 failed`** | `F18 from_tmp=unavailable` |
| Scalar `test_stage1_reliability` | `redqueen/` | **`61 passed, 0 failed`** | `F18 from_tmp=unavailable` |
| Sanitizer `test_stage1_reliability` | `redqueen/` (ASan+UBSan+LSan) | **`61 passed, 0 failed`** | `F18 from_tmp=unavailable` |

## Conclusion
Audit item **D** is **CLOSED (VERIFIED)** without weakening any Stage 6.2 or Stage 1.1 F18 assertion.
