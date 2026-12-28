# Stage 6.3.2.1 — Build Efficiency, Timeout Root Cause & Recovery Report

**Status:** COMPLETE / PASS  
**Source Fingerprints:** `7e950ecc362b7e93` (`build_profile_results.json` & sanitizer manifests) / `9a54545636b04bbf` (final regression manifest)  
**Build Configuration Fingerprints:**  
- Release AVX2 (`-O2 -mavx2`): `72b187514315`  
- Scalar (`-O2 -mno-avx2`): `81f58f09ff69`  
- Debug (`-O0 -g3`): `20b8084a50ca`  
- Combined ASan+UBSan+LSan (`-O1 -g1 -fsanitize=address,undefined`): `e8081c18b203`  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`  
**`README.md` SHA-256 (Unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Root Cause Analysis of Historical Timeouts & Slow Builds

Profiling via `scripts/profile_build_system.py` (`logs/stage6_3_2_hardening/build_profile_results.json`) and multi-config verification manifests exposed three compounding causes for historical build/test timeouts:

1. **Monolithic Compile Unit (`src/engine/red_queen_agent.cpp`)**: Single-threaded `-j1` profiling shows `red_queen_agent.cpp` requires **`21.897s` wall / `510,192 KB` peak RSS** in Release (`-O2`) — **2.4x slower** than the next slowest TU (`math_processor.cpp` at `9.050s`). Under ASan+UBSan instrumentation, compiling a full test shard (`san_stage1_reliability`) reaches **`259.49s` build time** and **`1,066,728 KB` RSS**.
2. **GNU Make Intermediate Object Deletion**: Before adding `.SECONDARY:` (`Makefile:232`), Make treated pattern-rule test `.o` files as intermediate targets and deleted them after linking, causing a **no-op rebuild** of `build/bin/test_stage6_3_2_closed_loop` to recompile `tests/test_stage6_3_2_closed_loop.cpp` in `6.582s` (`6.26s` user). After adding `.SECONDARY:`, no-op rebuild dropped to **`0.1128s` (`0` TUs compiled)**.
3. **Runtime Inflation Under Unoptimized / Instrumented Modes**:
   - `test_stage6_1_hardening`: `36.16s` (Release AVX2) -> `47.77s` (Scalar) -> `114.85s` (UBSan) -> `127.66s` (ASan) -> **`201.41s`** (Combined ASan+UBSan+LSan).
   - `test_stage6_3_2_closed_loop`: `14.34s`–`17.44s` (Release AVX2) -> `19.44s` (Scalar) -> `63.83s` (Combined Sanitizer) -> **`89.20s`** (Debug `-O0 -g3`).

## 2. Incremental Build Profile (`build/bin/test_stage6_3_2_closed_loop`, `-j3`)

| Build Scenario | Command | Wall (s) | CPU (u/s) | Peak RSS (KB) | Compiled TUs | Result |
|---|---|---:|---:|---:|---:|---|
| `01_clean_build` | `make -j3 build/bin/test_stage6_3_2_closed_loop` | `46.703` | `127.62 / 2.17` | `510,936` | `18` | PASS (`rc=0`) |
| `02_noop_rebuild` (before `.SECONDARY:`) | `make -j3 build/bin/test_stage6_3_2_closed_loop` | `6.582` | `6.26 / 0.22` | `325,300` | `1` (spurious) | Diagnosed bug |
| `02b_noop_rebuild` (after `.SECONDARY:`) | `make -j3 build/bin/test_stage6_3_2_closed_loop` | **`0.1128`** | — | — | **`0`** | **PASS (`rc=0`)** |
| `03_one_cpp_changed` (`continual_learning.cpp`) | `make -j3 build/bin/test_stage6_3_2_closed_loop` | `4.535` | `4.36 / 0.11` | `199,744` | `1` | PASS (`rc=0`) |
| `04_one_hpp_changed` (`hypothesis_engine.hpp`) | `make -j3 build/bin/test_stage6_3_2_closed_loop` | `25.336` | `52.52 / 0.82` | `511,604` | `5` | PASS (`rc=0`) |
| `05_flags_changed` (`EXTRA_CXXFLAGS=-DRQ_FLAG_REBUILD_TEST=1`) | `make -j3 EXTRA_CXXFLAGS=...` | `47.290` | `132.36 / 2.20` | `511,112` | `18` (all via `.flags` stamp) | PASS (`rc=0`) |
| `05b_flags_restored` | `make -j3 build/bin/test_stage6_3_2_closed_loop` | `45.896` | `128.19 / 1.91` | `511,056` | `18` | PASS (`rc=0`) |
| `06_test_cpp_changed` (`test_stage6_3_2_closed_loop.cpp`) | `make -j3 build/bin/test_stage6_3_2_closed_loop` | `6.486` | `6.27 / 0.13` | `326,244` | `1` | PASS (`rc=0`) |

### Per-TU Single-Thread (`-j1`) Compile Ranking (Top 6 of 17 Core TUs)
1. `src/engine/red_queen_agent.cpp`: `21.897s`, `510,192 KB` RSS
2. `src/reasoning/math_processor.cpp`: `9.050s`, `308,596 KB` RSS
3. `src/simulation/world_model.cpp`: `8.500s`, `273,900 KB` RSS
4. `src/reasoning/hypothesis_engine.cpp`: `7.566s`, `289,616 KB` RSS
5. `src/diag/diagnostics.cpp`: `7.089s`, `283,472 KB` RSS
6. `src/reasoning/mechanism_synthesizer.cpp`: `6.927s`, `256,788 KB` RSS
*(Remaining 11 core TUs: `2.092s` – `6.384s` each.)*

## 3. Timeout Recovery Proof (Sandbox + Live Shard)

1. **Sandbox `04_resume_after_timeout` (`logs/stage6_3_2_hardening/runner_recovery_results.json`)**: `t1=TIMEOUT` (`3.0253s`, `attempt=1`) -> `t2=TIMEOUT` (`prior_status_TIMEOUT`, `attempt=2`) -> `t3=PASS` (`5.0273s`, `attempt=3`).
2. **Real Shard `stage6_1_hardening` (`logs/stage6_3_2_hardening/reproducibility_results.json`)**:
   - Forced 1s timeout -> `TIMEOUT`, `exit_code=124`, `duration=3.0249s` (child process group cleanly terminated).
   - Resumed with timeout still constrained -> refused skip (`prior_status_TIMEOUT`), returned `TIMEOUT`.
   - Resumed with full timeout -> `PASS`, `exit_code=0`, `duration=30.9926s`, manifest preserved all `history_len=3` attempts.

## 4. Known Limitations

- `src/engine/red_queen_agent.cpp` remains a large single translation unit (`21.9s` Release compile, >1GB RSS under combined sanitizer); refactoring it was intentionally out of scope to avoid altering cognitive implementation semantics during verification hardening. Running sanitizer jobs with `--san-jobs 2` prevents memory/timeout exhaustion.
