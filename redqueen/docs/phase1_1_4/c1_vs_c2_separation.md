# Phase 1.1.4 — C1 vs C2 Separation Report

**Status:** `PASS` (verified via `phase1_1_4_discovery_lab`, exit `0`, log `logs/phase1_1_4/discovery_lab_results.json`).

## Definitions
- **C1 (Recombination with Known Rule):** A composition rule `(r_a, r_b) -> r_c1_tgt` is pre-registered before querying. The test evaluates generalization to unseen entity pairs `(x, y, z)`.
- **C2 (Native Composition Rule Discovery):** The `MkbConceptStore` starts with an **empty** `compositions` table for `(r_c, r_d)` and `(r_e, r_f)`. Red Queen observes raw timestamped triples via `MkbRuleDiscoveryEngine::observe_triple()`, runs `run_discovery_cycle()`, promotes passing rules into `BinaryRelationType::compositions`, and is evaluated strictly via `MkbCognitiveEngine::reason_multihop()` on held-out pairs, held-out relations, multi-level chains (1–4 hop), and cross-domain graphs (Domain 99 vs training Domain 1).

## Measured Results (5 seeds: `11, 22, 33, 44, 55`)
| Baseline | C1 Acc | C2 Held-Out Pair | C2 Held-Out Rel | C2 Cross-Domain | Rule Recall | Shift Adapted |
|---|---:|---:|---:|---:|---:|---|
| `Memorization` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `false` |
| `MKB_NoDiscovery` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `false` |
| `FixedRule` | `1.0000` | `1.0000` | `0.0000` | `1.0000` | `0.0000` | `false` |
| `MKB_FullDiscovery` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`true`** |

- Zero hardcoded benchmark rules or external induction scripts are used.
- `C2` succeeds strictly because `MkbRuleDiscoveryEngine` discovered `(r_c, r_d) -> r_c2_tgt` and `(r_e, r_f) -> r_c2_tgt2` from observed triples and installed them into `MkbConceptStore`.
