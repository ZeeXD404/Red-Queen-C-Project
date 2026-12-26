# RED QUEEN — STAGE 1.1 RELIABILITY CLOSURE REPORT

## 1. Objective & Scope
Stage 1.1 closes the remaining infrastructure, allocator, schema, exit-code, and sanitizer-verification reliability gaps identified at the end of Iteration 4 Stage 1 (`source_hash=3f8cf20869cbc42c`), strictly without modifying `README.md`, altering pass thresholds, or hiding failures.

## 2. Closures Implemented

| Item | Target File(s) | Root Cause Closed | Verification |
| :--- | :--- | :--- | :--- |
| Memory arena overflow & alignment guards | `redqueen/include/redqueen/core/memory_arena.hpp` | `AlignedBuffer::allocate` lacked multiplication (`count * sizeof(T)`) and alignment-padding (`+ Alignment - 1`) `size_t` overflow checks; `BumpArena::allocate` divided by zero on `alignment == 0`, accepted non-power-of-two alignments, and added `aligned_offset + bytes` without overflow protection. `read_proc_status` also matched `VmPeak:` without parsing it when `VmHWM:` was absent. | `test_stage1_reliability` (`61/61` PASS, including `S1_1_aligned_buffer_*` & `S1_1_bump_arena_*` under Release + ASan/UBSan/LSan). |
| Non-zero exit codes & I/O error distinction | `redqueen/experiments/reengineering_lab.cpp`, `redqueen/experiments/exp_stage3_lab.cpp`, `redqueen/experiments/open_ended_eval.cpp` | `reengineering_lab` previously returned `0` even when experiments had status `PARTIAL` (`passed_exps < results.size()`). Stream open failures were also silently ignored or returned generic failure. Now: `0` = all passed + exact repro + `tracked_live_bytes == 0`, `1` = any experiment `FAIL`/`PARTIAL` or memory/repro failure, `2` = output file I/O failure. | Verified via code review and run exit checks (`open_ended_eval` `4/4` -> `0`; `exp_stage3_lab` -> `0`). |
| Telemetry schema parity (`tracking_scope`) | `redqueen/experiments/open_ended_eval.cpp` | `logs/open_ended_eval.json` emitted `tracked_live_bytes` without `"tracking_scope": "aligned_buffer_only_excludes_stl_heap"` or `"excludes_stl_heap": true`. | Regenerated `redqueen/logs/open_ended_eval.json` (`Passed=4/4`, `source=44fa0b55a434b1de (59 files)`). |
| Out-of-repo source fingerprint boundary test | `redqueen/tests/test_stage1_reliability.cpp` | Verify `ExperimentFingerprint::hash_source_tree()` returns `"unavailable"` when `current_path()` is outside the repository (`/tmp`) instead of hashing unrelated files. | `[PASS] F18_fingerprint_outside_repo_returns_unavailable :: from_tmp=unavailable`. |
| Leak detection & incremental ASan/UBSan target | `redqueen/Makefile` | `make sanitize` previously disabled LeakSanitizer (`detect_leaks=0`) and recompiled all core sources per binary. Updated to incremental `build/obj_san/*.o`, enabled `ASAN_OPTIONS=detect_leaks=1`, and included both `test_v2_adaptive_san` and `test_stage1_reliability_san`. | `make sanitize` passed cleanly with `detect_leaks=1` (`20/20` + `61/61`, exit `0`). |

## 3. Verification Matrix (Stage 1.1 Gate)
- `make -C redqueen stage1`: PASS (AVX2 math invariants).
- `make -C redqueen stage1_reliability`: PASS (`61/61`).
- `make -C redqueen stage2 stage3 stage4 stage5 stage6 stage8 v2_tests diag_tests open_ended_eval`: PASS (`diag_tests` `26/26`, `v2_tests` `20/20`, `open_ended_eval` `4/4`, `tracked_live_bytes=0`).
- `make -C redqueen sanitize` (`ASAN_OPTIONS=detect_leaks=1`, `-fsanitize=address,undefined`): PASS (`test_v2_adaptive_san` `20/20`, `test_stage1_reliability_san` `61/61`, 0 sanitizer errors, 0 leaks).

## 4. Stage 1.1 Exit Verdict
**STAGE 1.1 CLOSURE: VERIFIED (`44fa0b55a434b1de`, 59 files)**.
