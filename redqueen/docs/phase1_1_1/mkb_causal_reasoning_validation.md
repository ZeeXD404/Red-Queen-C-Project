# Task B — Causal MKB Integration Validation Report

**Status:** **`PARTIAL`** *(causal MKB→prediction fallback is strongly proven on live `RedQueenAgent::deliberate_step()` with zero target leakage; MKB→`reason_about()` contradiction abstention works `5/5`; **HOWEVER**, MKB→`skill_gate` fails to block execution `0/5` because `mg.unified_uncertainty = 0.635 < 0.72`, and attributes/relations/multi-hop/composition are not yet natively consumed inside `deliberate_step()`).*

Raw artifacts: `redqueen/logs/phase1_1_1/causal_integration_ablation.json`, `redqueen/logs/phase1_1_1/causal_interventions_trace.json` (5 seeds: `[1101, 1202, 1303, 1404, 1505]`, `zero_target_leakage = true`).

---

## 1. B1 — Native `RedQueenAgent::deliberate_step()` Causal Interventions

When DAM and WM are cleared (simulating evicted/absent episodic recall while prototypes and MKB remain), `deliberate_step()` enters its native MKB semantic-decoding fallback (`src/engine/red_queen_agent.cpp:2521-2533`). All 6 causal interventions were run on the **same trained agent checkpoint** per seed (`6` prototypes, `5` seeds, zero target input at inference):

| Intervention | MSE vs True Target (mean ± sd) | L2 Delta vs Intact | `mkb_decoded_prediction_used` Rate | Latency (us/query) |
|---|---:|---:|---:|---:|
| `off_legacy_no_mkb` | `0.062825 ± 0.008170` | `0.227291` | `0.000` | `62.491` |
| `on_intact_mkb` | **`0.000406 ± 0.000036`** | `0.000000` | `1.000` | `83.680` |
| `neutral_substitution` (zero vec in MKB only) | `0.207302 ± 0.000733` | `0.436400` | `1.000` | `87.646` |
| `wrong_substitution` (negated vec in MKB only) | **`0.795478 ± 0.002199`** | `0.873012` | `1.000` | `77.340` |
| `sever_mkb_to_reasoning_decoder_off` | `0.062662 ± 0.008234` | `0.226955` | `0.000` | `69.416` |
| `sever_mkb_to_deliberation_dam_pred_cut` | `0.157191 ± 0.017522` | `0.370781` | `0.000` | `81.108` |
| `restore_mkb` | **`0.000397 ± 0.000038`** | `0.002679`* | `1.000` | `75.510` |

*\*Note: Small `0.002679` residual L2 delta on `restore_mkb` is from reusing the same live agent across sequential probes (`step_count_`/latent state drift), not failure to restore MKB decoding. Paired Cohen's `d` (`wrong_substitution` vs `on_intact_mkb` MSE) = **`367.32`**.*

This proves **causal necessity and sufficiency** of the MKB semantic-decode fallback path inside `RedQueenAgent::deliberate_step()`: substituting MKB contents directly moves the agent's output prediction (`[0.8243, -0.3240]` intact → `[0.0170, 0.0134]` neutral → `[-0.7931, 0.3427]` negated → `[0.8214, -0.3235]` restored) without touching `concepts_`, DAM, or WM.

### Sample 6-Stage Information-Flow Trace (Seed `1101`, Concept `0`)

Full machine-readable trace is preserved in `causal_interventions_trace.json`:
- `on_intact_mkb`: `mkb_gate_used=true (id=2305843009213693953, Known, u=0.1648)` → `reconstructed=[0.85,-0.35,0,0]` → `mkb_decoded_prediction_used=true` → `g_mem=0.95 (FastAssociativeRecall)` → `output=[0.8243,-0.3240,-0.0043,0.0010]` → `mse=0.000338`.
- `wrong_substitution`: same concept ID retrieved (`u=0.1428`) → `reconstructed=[-0.85,0.35,0,0]` → `output=[-0.7931,0.3427,-0.0021,0.0044]` → `mse=0.794906`.
- `sever_mkb_to_reasoning_decoder_off`: `mkb_gate_used=true` → `decoder_enabled=false, found=false` → `mkb_decoded_prediction_used=false` → `output=[0.3678,-0.1389,-0.0037,0.0096]` → `mse=0.069296`.

---

## 2. B2 — Native MKB Binary Contradiction → `reason_about()` & `skill_gate` (REAL DEFECT FOUND)

Holding `obs`, `goal`, `concepts_`, DAM, WM, `HypothesisEngine`, and registered `ProceduralSkill` strictly identical across 5 seeds, a conflicting Boolean attribute (`true` + `false`) was injected **only** into `mkb_store_`:

| State (5 seeds) | `reason_about()` Contradictory Abstain | `skill_gate` Blocked (`Defer`/`Reject`/`RequestMoreInfo`) | Sample `reason_about()` Uncertainty | Sample `skill_gate` Outcome |
|---|---:|---:|---:|---|
| `OFF` baseline | `0/5` | N/A | — | — |
| `ON` clean | `0/5` | `0/5` (`5/5` executed) | `0.553995` (`conf=0.684`) | `Approve` |
| **`ON` MKB contradiction injected** | **`5/5`** (`rationale="mkb_binary_concept_conflict"`) | **`0/5` (DEFECT!)** | `0.635000` (`conf=0.200`) | **`Approve` (`all_six_skill_gate_checks_passed`)** |
| `ON` MKB contradiction resolved | `0/5` | `0/5` (`5/5` executed) | `0.553995` (`conf=0.684`) | `Approve` |

**Exact Root Cause of B2 Defect:**  
In `src/engine/red_queen_agent.cpp:3194-3197`, `skill_gate` takes `std::max(sctx.epistemic_uncertainty, out.mkb_unified_uncertainty)`. Because `MkbUncertaintyGate` computed `unified_uncertainty = 0.635000` for this contradiction while `SkillGateContext::max_allowed_uncertainty` defaults to **`0.72`** (`procedural_gating.hpp:76`), the `Contradictory` state **failed to cross the skill-gate block threshold**! By contrast, Phase 0's DAM conflict handler (`red_queen_agent.cpp:6108`) floors `epistemic_uncertainty` at **`0.85`** (above `0.72`).

---

## 3. B3 — Four-Arm Comparison & 10-Capability Scope Matrix

*Honest integration boundary:* `Arm A`–`Arm D` evaluate **caller-side** `MkbConceptStore` + `SemanticDecoder` + `MkbUncertaintyGate` orchestration (`12` concepts incl. `2` contradictory + `8` OOD queries, 5 seeds), because `RedQueenAgent::deliberate_step()` does **not** yet natively read MKB attributes, relations, multi-hop paths, or compositions during deliberation.

| Arm | Acc | Recon MSE | Ret Prec | Ret Rec | Reason Succ | Delib Outcome Acc | Brier | ECE | Abstain Rate | Latency (us/q) | MKB RAM (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_legacy_no_mkb` | `0.000` | `0.211875` | `0.000` | `0.000` | `0.000` | `0.000` | `0.250000` | `0.500000` | `0.000` | `0.249` | `0` |
| `B_mkb_active_retrieval_unapplied` | `0.000` | `0.211875` | `1.000` | `1.000` | `0.000` | `0.000` | `0.250000` | `0.500000` | `0.000` | `0.926` | `20,144` |
| `C_mkb_retrieval_to_reasoning` | `1.000` | `0.000000` | `1.000` | `1.000` | `1.000` | `0.500` | `0.045403` | `0.161250` | `0.500` | `1.460` | `20,144` |
| `D_mkb_retrieval_to_reasoning_and_deliberation` | `1.000` | `0.000000` | `1.000` | `1.000` | `1.000` | `1.000` | `0.045403` | `0.161250` | `0.500` | `1.981` | `20,144` |

| # | Capability | Seed Pass | Integration Scope |
|---|---|---:|---|
| 1 | Concept retrieval | `5/5` | `native_and_api` |
| 2 | Attribute reconstruction | `5/5` | `api_only_not_native_delib` |
| 3 | Relation retrieval | `5/5` | `api_only_not_native_delib` |
| 4 | Multi-relation traversal | `5/5` | `api_only_not_native_delib` |
| 5 | Concept composition | `5/5` | `api_only_not_native_delib` |
| 6 | Semantic reconstruction | `5/5` | `native_fallback_and_api` |
| 7 | Reasoning from MKB retrieval | `5/5` | `native_conflict_and_api` |
| 8 | Deliberation influenced by MKB | `5/5` *(API harness)* / **`0/5` native `skill_gate` block** | `native_skill_gate_conflict_and_api` *(threshold gap documented above)* |
| 9 | Prediction & outcome eval | `5/5` | `native_fallback_and_api` |
| 10 | Error-driven correction | `5/5` | `api_resolve_and_native_recovery` |
