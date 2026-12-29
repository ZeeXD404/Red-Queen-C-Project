# P0.1 — `E-11` Cross-Task Hypothesis Interference Closure

**Status:** `GATE PASS` (`E-11 Full`: `pass=1.000000`, `imm=0.956857`, `ret=0.943378`, `interf=0.029859`; Held-out: `imm=0.951503`, `ret=0.960854`, Domain-ID held-out: `retention_acc=0.998916`, `interference=0.000000`).  
**Baseline Fingerprint (Stage 6.5):** `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`  
**Phase 0 Verification Fingerprint:** `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files)

## 1. Root Cause Identified
Prior to Phase 0, `HypothesisEngine` had no explicit `domain_id` scoping and evaluated context matching purely by Euclidean/Mahalanobis radius (`scope_distance <= context_match_radius * 1.35`). Orthogonal task clusters near the unit sphere (e.g., Task A along axis 0 vs Task B along axis 1) fell inside the same radius, so Task B outcomes falsely contradicted and overwrote Task A hypotheses, collapsing `E-11` `Full` pass rate to `0.150` while `NoHypothesisRevision` stayed at `1.000`. Additionally, a single-sample localized hypothesis could be resurrected during `reason()` competition fallback on opposite-direction queries.

## 2. Mechanism Changes
- **`redqueen/include/redqueen/reasoning/hypothesis_engine.hpp` & `redqueen/src/reasoning/hypothesis_engine.cpp`:**
  - Added `std::string domain_id` to `HypothesisEntry`, `PendingPrediction`, and `ReasoningQuery`, plus optional `domain_id` defaults on `predict_and_record`, `observe_outcome`, `create_hypothesis_from_observation`, and `update_posteriors_and_statuses`.
  - Updated `is_context_match(h, obs, domain_id)` with:
    1. Hard `domain_id` mismatch isolation (when both query and hypothesis have non-empty `domain_id`).
    2. Exception-context and Mahalanobis scope-distance enforcement (`sd <= cfg_.context_match_radius * 1.35`).
    3. Directional cosine isolation for localized clusters (`localized_cluster = (h.scope_samples < 6) || (mean_var < 0.05)`): rejects cross-quadrant orthogonal observations when `cos_s < 0.35 && l2_d > 0.70`, while preserving unified global regression across broad high-variance linear trajectories (`CL-01`, `CL-04`).
  - `observe_outcome()` skips out-of-context hypotheses instead of logging spurious contradictions; `update_posteriors_and_statuses()` applies `ctx_pen = 3.5` and skips status mutation on out-of-context hypotheses.
  - Restricted the `comp_eligible` fallback in `reason()` to either `>= 2` same-domain non-null hypotheses in radius (preserving `CL-03c` boundary ambiguity) or a single validated multi-sample hypothesis (`scope_samples >= 2 && effective_support_n >= 1.0`), preventing resurrection of unvalidated 1-sample opposite-direction hypotheses.
- **`redqueen/src/engine/red_queen_agent.cpp`:**
  - Propagated non-default `input.domain_id` into `ReasoningQuery` and `observe_outcome()`.
  - Fixed `select_or_create_hyp_scope()` orthogonal collapse (`localized_scope` + `cos_s < 0.35 && l2_d > 0.70` skip rule for `hyp_probe.size() >= 2`; single-scope `!allow_create` fallback restricted to `hyp_probe.size() == 1`).

## 3. Verification Evidence (`redqueen/logs/phase0/stage6_5_rerun/` & `phase0_heldout.json`)

| Arm / Check | Pass | Imm | Ret | Interf | Gate Requirement |
|---|---:|---:|---:|---:|---|
| `E-11 Full` (20 seeds) | **`1.000000`** | `0.956857` | **`0.943378`** | **`0.029859`** | `pass>=0.85, ret>=0.85, interf<=0.10` |
| `E-11 NoFeedback` | `0.000000` | `0.521594` | `0.528426` | `0.035548` | causal ablation control |
| `E-11 NoMemoryWrite` | `0.950000` | `0.864576` | `0.805215` | `0.064754` | causal ablation control |
| `E-11 NoMemoryRetrieval` | `0.150000` | `0.707954` | `0.542768` | `0.172120` | causal ablation control |
| `E-11 NoHypothesisRevision` | `1.000000` | `0.956855` | `0.943707` | `0.029535` | matches `Full` |
| `E-11 Isolated` | `0.000000` | `0.458892` | `0.479939` | `0.069124` | causal ablation control |
| `E-11 Full` Held-out (10 seeds) | — | **`0.951503`** | **`0.960854`** | — | passes held-out |
| `P0.1` `domain_id` Held-out (10 seeds) | — | — | **`0.998916`** | **`0.000000`** | hard domain isolation |

Unit checks in `test_phase0_p0_closure` (all PASS across `rel_avx2`, `scalar`, `debug`, `san_avx2`):
- `P0.1_ABA_unlabeled_isolation`: `a_before=0.846465 a_after=0.929143 b_after=0.970202`
- `P0.1_BA_reverse_order`: `ba_b=0.877827 ba_a=0.917009`
- `P0.1_domain_id_hard_isolation`: `qa0=0.898155 qb0=-0.898155`
- `P0.1_same_domain_conflict_triggers_revision`: `total_revised=1`
- `P0.1_broad_linear_law_heldout`: `ho_mse=0.096010`

Regressions preserved: `test_stage6_3_reasoning` (`18/18`), `test_stage6_3_1_hardening` (`69/69`), `test_stage6_3_2_closed_loop` (`28/28`, including `CL-01c`, `CL-03c`, `CL-04a`, `CL-04b`, `CL-05`).
