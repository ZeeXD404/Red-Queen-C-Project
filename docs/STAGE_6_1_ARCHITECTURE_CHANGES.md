# Stage 6.1 — Architecture Changes Log

No files outside Stage 6.1 scope were modified. `README.md` was never touched. All existing public APIs remain backward compatible.

---

## Modified Source Files

| File | Nature of Change |
|---|---|
| `redqueen/include/redqueen/arch/cognitive_contracts.hpp` | Extended `WorkingMemorySlot` (`key`, `confidence`) and `EpisodicRecord` (`confidence`, `version`, `observation_count`, `provenance`, `has_conflict`) with safe defaults. |
| `redqueen/include/redqueen/memory/working_memory.hpp` | Added `WmRetrievalCandidate`, `WmRetrievalResult`, `write_slot_with_key()`, `retrieve_relevant()`, `occupied_count()`. |
| `redqueen/src/memory/working_memory.cpp` | Implemented relevance-, salience-, expiry-, ambiguity-, and conflict-aware retrieval plus input validation. |
| `redqueen/include/redqueen/memory/associative_memory.hpp` | Added `DamConflictPolicy`, `DamVersionEntry`, `DamConflictInfo`, `DamRetrievalResult`, versioning/resolution APIs, `log_abs_energy()`, `hippocampus_mut()`, and config tolerances. |
| `redqueen/src/memory/associative_memory.cpp` | Implemented non-destructive conflict detection & version history, explicit `resolve_conflict()`, legacy `UpdateIfHigherSurprise` delegation on 4-arg `store_episodic()`, and factored log-sum-exp `energy()` / `log_abs_energy()`. |
| `redqueen/include/redqueen/reasoning/vsa_reasoning.hpp` | Added `VsaQueryStatus`, `VsaFactRecord`, `VsaQueryResult`, `noise_sigma()`, `calibrated_similarity_confidence()`, and `evaluate_relation_query()`. |
| `redqueen/src/reasoning/vsa_reasoning.cpp` | Implemented read-only distributed HDV unbinding, dimension-scaled SNR floor (`sigma = 1/sqrt(D)`), margin ambiguity detection, and fact-level conflict cross-checking. |
| `redqueen/include/redqueen/engine/red_queen_agent.hpp` | Added defaulted Stage 6.1 input/output fields in `DeliberationInput`/`DeliberationResult`, structured VSA fact APIs, `bind_symbol_effect()`, `store_working_memory_context()`, `vsa_nonfact_kb_`, `vsa_facts_`, and `symbol_effects_`. |
| `redqueen/src/engine/red_queen_agent.cpp` | Integrated active WM/VSA/DAM retrieval, conflict guards, and epistemic uncertainty modulation into `deliberate_step()`; unified VSA KB norm capping (`cap_vsa_kb_norm(16.0)`) and fact-based rebuild; added `wm.*`, `dam.*`, `vsa.*`, `Controller`, `WorldModel`, and `Replay` diagnostics. |
| `redqueen/Makefile` | Added `stage6_1_tests`, `test_stage6_1_active_memory`, and `test_stage6_1_active_memory_san` targets. |

## New Files Created

| File | Purpose |
|---|---|
| `redqueen/tests/test_stage6_1_active_memory.cpp` | Unit scenarios (`WM-1..9`, `VSA-1..9`, `DAM-E0..E6`), SNR calibration sweep, and multi-seed causal experiments (`C2`, `C4`, `C5`, `C6`, `C7`). |
| `redqueen/logs/stage6_1_causal_results.json` | Machine-readable JSON results from Stage 6.1 suite. |
| `docs/STAGE_6_1_IMPLEMENTATION_REPORT.md` | Subtask status and implementation summary. |
| `docs/STAGE_6_1_CAUSAL_EXPERIMENTS.md` | Quantitative evidence for `WM`, `VSA`, `DAM`, and `C2/C4/C5/C6/C7`. |
| `docs/STAGE_6_1_REGRESSION_REPORT.md` | Full test, audit, sanitizer, determinism, and scalar parity report. |
| `docs/STAGE_6_1_ARCHITECTURE_CHANGES.md` | This file-level architectural changelog. |
| `docs/STAGE_6_1_FINAL_STATUS.md` | Exit criteria assessment and Stage 6.1 stop marker. |

---

## Key Architectural Flow Change (Before vs After)

### Before (Baseline `090727a979903395`)
- `WorkingMemory`: written inside concept formation/math/subgoals, but `deliberate_step()` read **only `occupied` count** (`wm_occ_frac`).
- `VSA KB`: raw `axpy` superposition without norm cap (except subgoals) or fact metadata; `query_relation()` mutated vocabulary on unknown queries and never participated inside `deliberate_step()`.
- `DAM`: `recall_full()` returned a single vector with no conflict/version awareness; `energy()` underflowed tiny overlaps.

### After (Stage 6.1 `9fd9606a4b345611`)
```text
observation
  ├──> DAM recall_detailed()
  │      ├── conflict? ──> guard blind overwrite + epistemic_uncertainty += 0.12 + dam.conflict_detected
  │      └── clear?    ──> log_abs_energy() + familiarity + g_mem blend
  ├──> WorkingMemory retrieve_relevant()
  │      ├── irrelevant ──> zero perturbation (hub_signals[3] stays wm_occ_frac)
  │      ├── conflict/ambiguous ──> block blend + epistemic_uncertainty bump + wm.conflict_detected
  │      └── clear keyed match  ──> selective hub_signals[3] + payload blend into final_pred
  └──> VSA KB evaluate_relation_query() (read-only vocab, norm-capped kb)
         ├── NoMatch ──> zero vocab growth, no bias
         ├── UnresolvedConflict / Ambiguous ──> block bias + epistemic_uncertainty bump + vsa.conflict_detected
         └── Clear ──> calibrated confidence blend via symbol_effects_ / ConceptPrototype::expected_target
```

All diagnostic hooks emit zero events and consume zero RNG when `diag_ == nullptr` or below threshold.
