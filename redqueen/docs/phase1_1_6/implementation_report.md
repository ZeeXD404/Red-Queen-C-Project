# Phase 1.1.6 Implementation Report

## Summary of Code Changes

Phase 1.1.6 addressed four concrete root causes found during audit and regression testing, without rewriting the cognitive core, disabling tests, changing thresholds, or starting Phase 1.2/Phase 2.

### 1. Stage 4 Native MKB Hint Keying (`src/engine/red_queen_agent.cpp`, B1)
- **Root cause:** In `push_mkb_target_hint`, relational 1-hop and multi-hop target hints were previously stamped with the *source* observation `input.observation` (`obs_a`) even when the target concept `tgt_cid != out.active_mkb_concept_id` belonged to a different concept (`D` or `C`). `HypothesisEngine` therefore saw both the local transition (`obs_a -> local_target`) and the relational/multi-hop MKB hint (`obs_a -> target_of(a, r)`) under the same key, raised a false `rres.conflict_detected = true` even when `mkb_contradiction_status == None`, and caused Stage 6 (`active_hazard_abstain`) to blend 75% back toward `pre_mem_pred`.
- **Fix:** When `tgt_cid != out.active_mkb_concept_id` and `sf.expected_obs.size() == cfg_.obs_dim`, the hint observation key is set to `sf.expected_obs` (the target concept's own centroid). True MKB contradictions (`Direct`, `MultiSource`) and genuine local conflicts continue to raise abstention and `RequestMoreInformation` unchanged.
- **Measured effect:** 1-hop MSE dropped `0.7368 -> 0.040180` (`B`) / `0.030045` (`C/D`), 2-hop MSE dropped `0.2689 -> 0.020196` (`C/D`), Ep2 online MSE dropped `0.1961 -> 0.164586` (`D`), and `abstention_acc` remained `1.000000`.

### 2. Stage 7 Online MKB Experience Hysteresis Compaction (`src/engine/red_queen_agent.cpp`, C2)
- **Root cause:** `MkbConceptStore::compact_experiences(256)` was previously invoked only inside `consolidate_memory()`, never during `deliberate_step()` online updates. Over 10,000 steps without explicit consolidation calls, `experiences_` grew unboundedly to `9,974`–`9,998` records (`+1.64 MB` estimated MKB RAM, `+0.97 MB` to `+2.48 MB` `mallinfo2.uordblks`).
- **Fix:** After successful online updates (`ups.ok`), apply hysteresis compaction: `if (mkb_store_.experiences().size() > 384) { (void)mkb_store_.compact_experiences(256); }`.
- **Measured effect:** `experiences_` stayed strictly within `[284..354]` across 1k/2.5k/5k/10k checkpoints, and `5k->10k` plateau `uordblks` delta dropped to `-24,592` (`agent_mkb_on_10k`) and `-18,032` (`agent_high_hyp_conflict_10k`).

### 3. Portable Root Discovery vs Strict F18 Contract (`include/redqueen/core/fingerprint.hpp`, `tests/test_stage6_2_integrity_repair.cpp`, D)
- **Root cause (two-part):**
  1. `test_stage6_2_integrity_repair` originally failed `37/40` when run from `/tmp` because relative `logs/` resolution and `find_project_root()` could not locate the repository root.
  2. Adding an unconditional `/proc/self/exe` fallback inside `find_project_root()` fixed Stage 6.2 from `/tmp` but broke Stage 1.1's `F18_fingerprint_outside_repo_returns_unavailable` check in `test_stage1_reliability` (which requires `hash_source_tree()` to return `"unavailable"` when invoked from `/tmp` without an explicit override).
- **Fix:** Added `bool allow_exe_fallback = true` to `ExperimentFingerprint::find_project_root(bool allow_exe_fallback = true)` and updated `hash_source_tree()` to pass `false`. Inside `test_stage6_2_integrity_repair.cpp`'s `main()`, if `--project-root` is not explicitly supplied, it calls `find_project_root(true)` and registers `set_project_root_override(...)` locally for that test binary. Added CLI flags (`--project-root`, `--logs-dir`, `--workdir`).
- **Measured effect:** Zero assertion relaxations; `test_stage1_reliability` passes `61/61` (AVX2, Scalar, Sanitizer) and `test_stage6_2_integrity_repair` passes `40/40` from root, `/tmp` default, and `/tmp` explicit CLI flags (AVX2, Scalar, Sanitizer).

### 4. Scientific Validation Harness & Closure Tests
- `/redqueen/experiments/phase1_1_4_discovery_lab.cpp`: Added true multi-seed topology/noise variation, `eval_simple_association` comparator, exact negative-control counts by distribution, full `SummaryStats` (`mean/stddev/min/max`) for `DirectMemorization`, `FixedRule`, `MkbNoDiscovery`, and `MkbObservationalDiscovery`, and explicit `rule_type: "observational_composition_discovery_not_full_causality"`.
- `/redqueen/experiments/phase1_1_6_scientific_closure_lab.cpp`: Added 5-seed 4-arm B1 causal validation (`override_mkb_target_used: false`), populated-MKB AVX2 vs Scalar parity mode (`--mode parity`), and 10k-step multi-scope C2 memory stability workload (`init`, `warmup 0->1k`, `post-warmup 1k->2.5k->5k`, `plateau 5k->10k`).
- `/redqueen/tests/test_phase1_1_6_closure.cpp`: Added 23 automated checks covering defaults, B1 native MKB without override, `g_mem >= 0.7` guard (`FastAssociativeRecall`), B4 held-out/cross-domain/abstention, B5 misleading temporal rejection, C1 populated MKB determinism, and D `find_project_root()` from `/tmp`.
- `/redqueen/Makefile`: Wired `test_phase1_1_6_closure` into `SAN_TEST_SRCS`, `SCALAR_TEST_NAMES`, and `REL_TEST_NAMES`, and `phase1_1_6_scientific_closure_lab` into `EXP_NAMES` and `$(SCALAR_BIN_DIR)/phase1_1_6_scientific_closure_lab`.

## Preserved Defaults & Boundaries
- `RedQueenConfig::enable_mkb_cognitive_coupling` remains `false` by default.
- `g_mem < 0.7` memory protection guard remains active and verified.
- `/README.md`, `docs/RQ_UCA_IMPLEMENTATION_ROADMAP.md`, and `docs/phase1_1_1`..`docs/phase1_1_5` remain unmodified.
- All Phase 1.1.6 artifacts live strictly under `docs/phase1_1_6/` and `logs/phase1_1_6/`.
