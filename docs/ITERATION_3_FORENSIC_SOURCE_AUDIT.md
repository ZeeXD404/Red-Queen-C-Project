# Red Queen — Iteration 3 Forensic Source & Build Audit

## 1. Directory Structure & Active Build Inventory

- **Total C/C++ files in `redqueen/`:** `55` files totaling **`28,384` lines** (+ `2` scripts under `redqueen/scripts/` + `1` `redqueen/Makefile` = **`58` fingerprinted files**).
- **Documentation files in `docs/` (pre-Iteration-3):** `24` files (`FNV_DOCS=f5d302b3922dafc0`).
- **Active Core Build (`CORE_SRCS` in `redqueen/Makefile:9-24`):** `15` `.cpp` files compiled into `build/obj/*.o`:
  - `src/math/linalg.cpp` (222 lines)
  - `src/neural/predictive_coding.cpp` (265), `cfc_cell.cpp` (358), `eprop_rnn.cpp` (303)
  - `src/memory/working_memory.cpp` (120), `associative_memory.cpp` (235)
  - `src/reasoning/vsa_reasoning.cpp` (138), `math_processor.cpp` (2,293), `mechanism_synthesizer.cpp` (1,572)
  - `src/control/cognitive_controller.cpp` (1,509)
  - `src/simulation/world_model.cpp` (2,084)
  - `src/diag/diagnostics.cpp` (1,132), `state_inspector.cpp` (444), `replay.cpp` (550)
  - `src/engine/red_queen_agent.cpp` (3,001)
- **Observation (`F-15`, P2, OBSERVED):** 5 monolithic `.cpp` files account for **10,459 lines** (~73% of `src/`): `red_queen_agent.cpp` (3,001), `math_processor.cpp` (2,293), `world_model.cpp` (2,084), `mechanism_synthesizer.cpp` (1,572), and `cognitive_controller.cpp` (1,509).
- **Tests (`9` files):** `test_stage1_math`, `test_stage2_contracts`, `test_stage3_neural`, `test_stage4_memory`, `test_stage5_reasoning`, `test_stage6_simulation`, `test_stage8_integration`, `test_v2_adaptive`, `test_diagnostics`. All 9 are registered in `Makefile`.
- **Experiments (`8` files):** `exp_stage3_lab`, `red_queen_lab`, `stage11_cognitive_audit`, `reengineering_lab`, `open_ended_eval`, `open_ended_discovery_suite`, `invention_and_emergence_lab`, `iter2_reliability_audit`. All 8 are registered in `Makefile`.
- **Domain-Hint & Placeholder Hygiene (`OBSERVED`):** `grep -rnIE '\b(TODO|FIXME|HACK|XXX|placeholder|stub|pad|latch|wall|corridor)\b' redqueen/include redqueen/src` returned **`CLEAN` (0 hits)**.

## 2. Unused, Dead, or Disconnected Code

| Symbol / File | Location | Status | Evidence |
|---|---|---|---|
| `core::BumpArena` | `include/redqueen/core/memory_arena.hpp:172` | **Unused in `src/` (`F-17`, P3, OBSERVED)** | Exercised only in `tests/test_stage1_math.cpp`; zero production allocations use it. |
| `arch::IPlasticityRule` | `include/redqueen/arch/cognitive_contracts.hpp:119` | **Unimplemented (`F-11`, P2, OBSERVED)** | Zero classes inherit from `IPlasticityRule`. |
| `cls_.pc_` (neocortical PC inside `ComplementaryLearningSystem`) | `src/memory/associative_memory.cpp:184`, `src/engine/red_queen_agent.cpp:686,689,810,1300,1304,2456` | **Write-only / Orphaned (`F-01`, P0, CONFIRMED)** | Trained & replayed via `cls_.learn_experience()` and `cls_.consolidate_replay()`, **never read** via `cls_.predict()` or `cls_.neocortex()` anywhere in `RedQueenAgent`. |
| `RedQueenAgent` contract polymorphism | `include/redqueen/engine/red_queen_agent.hpp:401-412` | **Unused (`F-11`, P2, OBSERVED)** | All 10 subsystems are held as concrete value members rather than abstract `arch::I*` interfaces. |

## 3. Build Configuration, Compiler Flags, and Macros

- **Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`
- **Flags (`Makefile:2-3`):** `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude -MMD -MP -DRQ_COMPILER_FLAGS='...'`
- **Build Result:** All `17` binaries compile with **`0` warnings** under `-Wall -Wextra -Wpedantic -Werror`.
- **Platform/SIMD Conditional Compilation:**
  - `src/math/linalg.cpp:7-9, 28, 37, 82, 88`: `__AVX2__` and `__FMA__` paths with scalar fallback (`-mno-avx2` scalar check verified `SCALAR_OK` in Iter 2; not re-run in Iter 3).
  - `core/fingerprint.hpp:15, 117, 129, 134, 139, 144, 147, 150, 153`: Linux-specific `/proc/self/exe` readlink and compiler macro detection.
  - `core/memory_arena.hpp:53`: Linux-specific `/proc/self/status` (`VmRSS`/`VmHWM`) parser (silently returns 0 on non-Linux).
  - `diag/diagnostics.hpp` + `test_diagnostics`/`iter2_reliability_audit`: `-pthread` linked only for those 2 binaries.
- **Note on Android Portability (`OBSERVED`):** `-mavx2` is hardcoded in `BASE_CXXFLAGS` (`Makefile:2`). ARM64 (`aarch64` / Android NDK) requires replacing `-mavx2` with NEON or portable scalar paths and providing non-glibc fallbacks if needed.

## 4. Source Fingerprints & Provenance Reconciliation

### 4.1 Current Live Fingerprints (Iteration 3)
Computed directly on the unmodified workspace:
- **Exact internal `ExperimentFingerprint::hash_source_tree()` (cwd=`redqueen/`):** **`aecf5cfabb09a656 (58 files)`**
- **SHA-256 prefix (impl/headers/Makefile, 39 files):** `c2776b860c5938b0`
- **FNV-1a-64 (impl/headers/Makefile, 39 files, null-delimited):** `1c84686f6d6a4881`
- **FNV-1a-64 (tests/experiments/scripts, 19 files, null-delimited):** `d53f004e3f314e2c`
- **FNV-1a-64 (all 58 files, null-delimited):** `0a70dee0d1d87496`

### 4.2 Forensic Explanation of Historical Provenance Mismatches (`F-09`, P1, CONFIRMED)

| Hash Observed | File Count | Location | Root Cause |
|---|---|---|---|
| `aecf5cfabb09a656` | `58` | Live source, `redqueen/logs/*.json` (except `red_queen_lab` & `audit_manifest.json`), `redqueen/logs/iter2/` | **Current frozen source tree** (Iteration 2 & Iteration 3). |
| `0cb10e4301ea9566` | `57` | `redqueen/logs/iter2_baseline/*.json` | Pre-Iteration-2 baseline before adding `iter2_reliability_audit.cpp` (57 -> 58 files). |
| `790cb9b488fc550e` | `50` | `redqueen/logs/audit_manifest.json` (`2026-12-24T11:50:57Z`), `docs/COMPREHENSIVE_ARCHITECTURAL_AUDIT.md`, copied into `iter2_baseline/audit_manifest.json` | **Stale pre-diagnostics manifest.** `scripts/run_full_audit.sh` was never re-run after adding `diag/` (and `iter2_reliability_audit.cpp`), and `run_full_audit.sh` itself does not even write `source_hash` into `audit_manifest.json` (`run_full_audit.sh:32-67`) or invoke `diag_tests`/`iter2_audit`! |
| `6dbc1105c43eb6c2` | `60` | `docs/DIAGNOSTIC_VALIDATION_REPORT.md` | **Diagnostics-iteration snapshot.** `hash_source_tree()` (`fingerprint.hpp:62-96`) walks ALL regular files under `include/src/experiments/tests/scripts` with **no extension filter**, so any 2 temporary files/extra scripts present during that session changed both count (`60`) and hash. |
| `a90fa252eed17267` | `53` | Root `/logs/open_ended_discovery_suite.json` (`2026-12-24T11:35:50Z`) | **Orphaned stale snapshot** in top-level `/logs/`, which duplicates `redqueen/logs/`. Other 4 files in `/logs/` lack `source_hash` altogether. |
| *(missing)* | — | `redqueen/logs/red_queen_lab_report.json` | `redqueen/experiments/red_queen_lab.cpp` never calls `ExperimentFingerprint::capture()`. |

### 4.3 `ExperimentFingerprint::hash_source_tree()` Defects (`F-18`, P3, OBSERVED)
- **No extension filter (`fingerprint.hpp:74-77`):** hashes editor backups, `.pyc`, `__pycache__`, or stray temp files inside `scripts/`/`src/`.
- **No separator (`fingerprint.hpp:88-92`):** concatenates path bytes directly onto content bytes (`hash(path + content)` rather than `hash(path + '\0' + len + content)`).
- **Relative path sensitivity (`fingerprint.hpp:64-66, 87`):** hashing depends on cwd (`include/...` vs `redqueen/include/...`).

### 4.4 Prevention Recommendations
1. Add explicit `.hpp/.cpp/.h/.c/.py/.sh` + `Makefile` filtering and null+length framing in `ExperimentFingerprint::hash_source_tree()`.
2. Wire `ExperimentFingerprint::capture()` into `red_queen_lab.cpp` and `scripts/run_full_audit.sh` (and add `diag_tests` + `iter2_audit` to `run_full_audit.sh`).
3. Quarantine or remove stale top-level `/logs/` after verifying nothing reads it, and enforce a single canonical log root (`redqueen/logs/`).
4. Add a `Makefile` provenance check target comparing live `source_hash` against every JSON report.
