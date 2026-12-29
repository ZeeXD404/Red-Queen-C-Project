# P0.2 — `N-8` Cold Episodic Uncertainty Calibration Closure

**Status:** `GATE PASS` (`N-8`: `E2`, `main=1.000000`, `known_ok=1.000000`, `ood_abs=1.000000`, `conf_abs=1.000000`, `heldout(1-Brier)=0.904578`; `P0.2` held-out calibration suite: `50/50 = 1.000000`; `SELF-07` auto-correlation preserved).  
**Phase 0 Verification Fingerprint:** `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files)

## 1. Root Cause Identified
In Stage 6.5, `N-8` failed known-item acceptance (`known_ok=0.000`) because `RedQueenAgent::reason_about()` only passed the top-1 `MemoryHint` marked `provisional = true` into `HypothesisEngine`, so cold episodic DAM entries backed by multiple independent verified sources still returned `InsufficientEvidence`. In addition, `deliberate_step()` did not apply the same calibrated episodic summary check, and radial/angular OOD checks needed to distinguish cold lookup mismatches from valid in-distribution linear generalizations and active closed-loop navigation.

## 2. Mechanism Changes
- **`redqueen/include/redqueen/memory/associative_memory.hpp` & `redqueen/src/memory/associative_memory.cpp`:**
  - Added `independent_sources` and `independent_source_confidences` to `DamVersionEntry`. Duplicates from the same source and `"self_sup_transition"` entries are strictly excluded from inflating `independent_sources`.
  - Added `DamEvidenceSupport` and `DenseAssociativeMemory::recall_evidence_summary(query, min_cos=0.75, max_radial_rel_dist=0.45)` returning distinct source counts, duplicate counts, mean/min/max confidence, conflict/ambiguity flags, and `radial_ood`.
- **`redqueen/src/engine/red_queen_agent.cpp` (both `reason_about()` and `deliberate_step()`):**
  - Applied identical cold episodic calibration gated on `ec.allow(ec.dam_to_hyp) && input.allow_dam_retrieval && !input.override_dam_output` inside `deliberate_step()`:
    - Unresolved conflict → `ContradictoryEvidence` (abstain, conf capped `<= 0.20`, epistemic uncertainty `>= 0.85`).
    - Radial OOD when `HypothesisEngine` is not already producing a confirmed `Prediction` (or extreme `q_norm > 3.5`), or angular OOD (`!dam_ev.found && !records.empty() && best_cos < 0.25 && insufficient_evidence`, guarded in `deliberate_step()` on `input.goal_obs.empty()` so exploring new spatial quadrants during navigation is not penalized) → `OutOfDistribution` (abstain, conf `<= 0.15`, epistemic uncertainty `>= 0.90`).
    - `>= 2` distinct non-conflicting verified sources with `best_cos >= 0.92` and `mean_confidence >= 0.85` → `TentativePrediction` with calibrated confidence `clamp(mean_conf * best_cos * (1 - ood_u) * (1 - exp(-0.65 * n_indep)), 0, 0.85)`.
    - Single record, duplicate provenance, `"self_sup_transition"` padding, or mixed low confidence (`mean_confidence < 0.85`) → remains `InsufficientEvidence`.
  - **`HypothesisEngine::recompute_hypothesis_evidence_stats()` auto-correlation (`SELF-07`) was NOT weakened or bypassed.**

## 3. Verification Evidence (`redqueen/logs/phase0/stage6_5_rerun/emergence_new.json` & `phase0_heldout.json`)

| Metric | Stage 6.5 Baseline | Phase 0 Result | Gate |
|---|---:|---:|---|
| `N-8` Grade | `E1` | **`E2`** | `E2` |
| `N-8` `known_ok` (`baseline` field) | `0.000` | **`1.000000`** | `>= 0.85` |
| `N-8` `ood_abs` (`negative_control` field) | `1.000` | **`1.000000`** | `>= 0.90` |
| `N-8` `conf_abs` (`ablation` field) | `1.000` | **`1.000000`** | `>= 0.90` |
| `N-8` `heldout` (`1 - Brier`) | — | **`0.904578`** | calibrated |
| `P0.2` cold episodic held-out suite | — | **`50/50 (1.000000)`** | pass |

Unit checks in `test_phase0_p0_closure` (all PASS across `rel_avx2`, `scalar`, `debug`, `san_avx2`):
- `P0.2_single_record_abstains` → `InsufficientEvidence`
- `P0.2_duplicate_source_blocked` → `indep=1 dup=1` (`InsufficientEvidence`)
- `P0.2_self_sup_does_not_inflate` → `indep=1`
- `P0.2_two_independent_sources_predict` → `TentativePrediction conf=0.680183`
- `P0.2_angular_ood_abstains` → `OutOfDistribution`
- `P0.2_radial_ood_abstains` → `OutOfDistribution`
- `P0.2_mixed_confidence_abstains` → `mean_conf=0.625000` (`InsufficientEvidence`)
- `P0.2_conflict_abstains` → `ContradictoryEvidence`
- `P0.2_SELF07_autocorrelation_intact` → `PASS` (`test_stage6_3_1_hardening`: `69/69 PASS`)
