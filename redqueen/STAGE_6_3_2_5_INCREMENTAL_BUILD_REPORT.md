# Stage 6.3.2.5 — Incremental Build Consistency Report

## 1. Resolution of Historical Profile Discrepancy
The prior `logs/stage6_3_2_hardening/build_profile_results.json` file was generated before `.SECONDARY:` was added to `Makefile:232` and contained a patched post-fix entry. Per closure rules, historical evidence was preserved untouched and a fresh end-to-end profile was executed on the clean current build system into `logs/stage6_3_2_5/build_profile_results_6_3_2_5.json` via updated `scripts/profile_build_system.py`.

## 2. Profile Runner Updates (`scripts/profile_build_system.py`)
- Outputs to `--out logs/stage6_3_2_5/build_profile_results_6_3_2_5.json` by default.
- Dynamically parses `CORE_SRCS` from `Makefile` (`17` core translation units).
- Captures `source_fingerprint`, `build_fingerprint`, `timestamp_utc`, exact `cmd`, `compiled_count`, `compiled_files`, `linked_targets`, CPU/wall timings, peak RSS, and `stdout_excerpt`.

## 3. Measured Build Profile Results (`logs/stage6_3_2_5/build_profile_results_6_3_2_5.json`)
- **Snapshot**: `source_fingerprint = b928841dd81f58e0517ac61bb907fbb45a9802db3600c33f3191fb69ed3d5c3a`, `build_fingerprint = 72b187514315e8733bfb3b9d3c0d38488f201e098babcf961f4bf2b93f7ce6ae`, `target = build/bin/test_stage6_3_2_closed_loop`.
- **01 Clean Build**: `compiled_count = 18` (17 core + test TU), `wall_sec = 44.692`, `peak_rss_kb = 511096`, `exit_code = 0`.
- **02 No-op Rebuild**: `compiled_count = 0`, `linked_targets = []`, `wall_sec = 0.104`, `exit_code = 0`.
- **03 Single `.cpp` Touched (`src/learning/continual_learning.cpp`)**: `compiled_count = 1`, relinked target, `wall_sec = 4.345`.
- **04 Single `.hpp` Touched (`include/redqueen/reasoning/hypothesis_engine.hpp`)**: `compiled_count = 5` dependent TUs only, `wall_sec = 25.720`.
- **05 Flags Changed (`EXTRA_CXXFLAGS=-DRQ_FLAG_REBUILD_TEST=1`)**: `compiled_count = 18`, `wall_sec = 44.966` (`05b_flags_restored`: `compiled_count = 18`, `wall_sec = 43.758`).
- **06 Test `.cpp` Touched (`tests/test_stage6_3_2_closed_loop.cpp`)**: `compiled_count = 1`, `wall_sec = 7.267`.
- **All Checks Passed**: `true` (`clean_compiled_all`, `noop_compiled_0`, `one_cpp_compiled_1`, `one_hpp_rebuilt_subset`, `flags_rebuilt_all`, `test_cpp_compiled_only_test`).
