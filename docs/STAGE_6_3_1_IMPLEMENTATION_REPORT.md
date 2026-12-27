# Stage 6.3.1 — Implementation Report

**Source Fingerprint**: `2efde25ac4a5d323 (71 files)`  
**Compiler**: `g++ 12.2.0` (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`)  
**FP Contract**: `ieee754_no_fma_contraction` (`fma: false`, `avx2: true`)  
**Binary Hash (`test_stage6_3_1_hardening`)**: `0baaec734fb28b78`  
**UTC Timestamp**: `2026-12-27T09:59:19Z`

---

## 1. Summary of Changes

Stage 6.3.1 hardened the `HypothesisEngine` and integrated it directly into `RedQueenAgent::deliberate_step()` without introducing templates, hardcoded answers, lookup tables, or weakened legacy thresholds.

### Files Modified / Added

| File | Role |
|---|---|
| `redqueen/include/redqueen/reasoning/hypothesis_engine.hpp` | Added `EvidenceRole`, `EvidenceValidationStatus`, `AbstentionDecision::{Known, ContradictoryEvidence}`, `RelationalBranch`, `UncertaintyBreakdown`, `PendingPrediction`, `ReliabilityBin`; added `predict_and_record()`, `resolve_prediction()`, `validate_reasoning_trace()`, `total_self_support_blocked()`; extended `HypothesisEngineConfig` with independent switches for Phases B–I. |
| `redqueen/src/reasoning/hypothesis_engine.cpp` | Eliminated self-supporting creation evidence (`EvidenceRole::Generation` + `SelfOriginBlocked`), added cross-store `source_experience_id` deduplication, `fitting_experience_ids` exclusion, full-scan content-similarity auto-correlation (`content_correlation_group`), predict-before-observe lifecycle, DAG trace emission & validator, bounded beam search vs greedy baseline, decomposed uncertainty, and reliability bins. |
| `redqueen/include/redqueen/engine/red_queen_agent.hpp` | Extended `DeliberationInput` and `DeliberationResult` with controlled integration flags/outputs; added anti-recursion guard (`reasoning_in_progress_`), deduplication guard (`last_reasoned_obs_`, `has_last_reasoned_obs_`), and auto experience ID counter (`next_auto_exp_id_`). |
| `redqueen/src/engine/red_queen_agent.cpp` | Hooked relevance-gated, anti-recursion `HypothesisEngine` reasoning into `deliberate_step()` (predict-before-observe, then post-prediction `observe_outcome` when `has_ext_target && enable_plasticity`); extended `reason_about()` with WM, DAM, ConsolidationBank, VSA facts, and World Model uncertainty/prediction refs. |
| `redqueen/tests/test_stage6_3_1_hardening.cpp` | New 69-check verification suite (`H31-SELF-01..10`, `H31-GEN-01`, `H31-INTEG-01..15`, `H31-TRACE-01..12`, `H31-BRANCH-01..12`, `H31-REV-01..12`, `H31-ABL-B/D/E/F/G/H/J`) exporting `logs/stage6_3_1_results.json`. |
| `redqueen/tests/test_stage6_3_reasoning.cpp` | Updated `DIAG-1` (`s1b` and `s3..s5`), `HYP-10`, and `run_ablation_profile` falsification probes to submit distinct observations rather than identical copies that our strengthened auto-correlation detector legitimately collapses. Zero legacy thresholds altered. |
| `redqueen/Makefile` | Added `stage6_3_1_tests` and `sanitize-stage6_3_1` targets; added `test_stage6_3_1_hardening.cpp` to `SAN_TEST_SRCS` and `sanitize-build`. |

---

## 2. Key Bugs Caught & Fixed During Verification

1. **Auto-correlation group splitting (`hypothesis_engine.cpp`)**  
   In `recompute_hypothesis_stats()`, the initial loop broke at `&other == &ev`, causing the first identical observation to keep its caller-supplied `dependency_group` while copies `2..N` collapsed into `content_correlation_group(...)` — splitting 1 identical cluster into 2 groups (`eff_n = 2.23` instead of `1.31`). Changing `break` to `continue` collapsed all identical observations into a single group (`H31-SELF-07`: `eff_n=1.305585`, `independent_sources=1`; `CORR-1`: `1.27` vs undiscounted `9.00`).

2. **Ablation B self-origin gating (`hypothesis_engine.cpp`)**  
   The cross-store `source_experience_id` duplicate check originally ran even when `enable_independent_validation == false`, preventing Ablation B from measuring the unguarded self-supporting baseline (`self_n = 0.000`). Gating that check on `cfg_.enable_independent_validation` restored a clean causal separation (`A_full_integration: self_n=0.0000` vs `B_no_indep_validation: self_n=1.0685`).

3. **Self-supervised DAM overwrite in `H31-INTEG-05`**  
   In `deliberate_step()`, a second call with empty `target` and default `enable_plasticity = true` triggers targetless self-supervision (`prev_obs_ -> obs`), writing `(obs, obs)` onto `(obs, target)` in DAM and legitimately raising `dam_det.has_conflict = true`. Setting `in_dup.enable_plasticity = false` verifies the read-only redundant-observation skip path accurately.

4. **Test include/accessor alignment (`test_stage6_3_1_hardening.cpp`)**  
   Fixed `#include "redqueen/core/timing.hpp"` -> `"redqueen/core/profiler.hpp"` and `working_memory_mut()` -> `working_memory()`.

5. **Identical-copy falsification probes**  
   Because anti-spoofing auto-correlation collapses identical `(obs, outcome)` pairs for *both* supporting and contradicting streams (defeating copy-spam sabotage as well as self-confirmation spam), falsification tests that looped identical `(x, y_bad)` inputs were updated to supply distinct observations from the contradicting regime without modifying `contradiction_reject_ratio = 0.62`.

---

## 3. Anti-Self-Support Verification (`H31-SELF-01..10`)

All 10/10 checks passed:
- `H31-SELF-01`: Creation observation recorded as `Generation / SelfOriginBlocked` with `0` independent support.
- `H31-SELF-02`: Re-submitted creation `experience_id` blocked as self-origin.
- `H31-SELF-03`: Creation experience mirrored across WM/DAM/CL produces `0` fake support.
- `H31-SELF-04`: Independent experience mirrored across WM/DAM/CL deduplicated to 1 source (`indep=1, dup_blk=2`).
- `H31-SELF-05`: Genuinely independent observations accumulate support (`eff_n=3.800000`).
- `H31-SELF-06`: `EvidenceRole::Fitting` training data contributes `0` independent support.
- `H31-SELF-07`: Auto content correlation defeats spoofed distinct `dependency_group` names (`eff_n=1.305585`).
- `H31-SELF-08`: Provisional evidence stays unconfirmed with `0` independent support.
- `H31-SELF-09`: Contradicting independent evidence tracked and raises `contradiction_ratio`.
- `H31-SELF-10`: Low-reliability evidence excluded from independent support.

---

## 4. Main Cycle Integration (`H31-INTEG-01..15`) & Revision (`H31-REV-01..12`)

- **Integration (`15/15 PASS`)**: `HypothesisEngine` runs inside `deliberate_step()` with relevance gating, anti-recursion (`reasoning_in_progress_`), opt-out (`allow_hypothesis_reasoning=false`), WM/DAM/VSA/WorldModel context propagation, predict-before-observe abstention on unvalidated first steps, OOD detection & elevated `ood_uncertainty`, and bit-exact `OFF == TRACE` parity.
- **Revision (`12/12 PASS`)**: Pending predictions resolve and log validation error; revision history is preserved without erasure; distinct repeated contradictions reject the old hypothesis and spawn a revised one; old generation evidence remains immutable; hypothesis count, evidence logs, and revision logs stay strictly bounded across a 200-step stream.

---

## 5. Reproduction Commands

```bash
make -C redqueen -j3 stage6_3_1_tests stage6_3_tests
```

Output log: `redqueen/logs/stage6_3_1_results.json`.
