# Task C — Compositional Generalization Report (`C1` vs `C2`)

Phase 1.1.1 strictly splits compositional generalization into two distinct tasks to prevent overclaiming:
- **`C1` (`Held-out Concept-Pair Recombination`):** Known, pre-registered rule applied to strictly unseen entity pairs.
- **`C2` (`Held-out Composition-Rule Discovery`):** Zero pre-registered rule; requires inducing unknown rules from observed training triples and generalizing to disjoint test entities.

Raw artifacts: `redqueen/logs/phase1_1_1/c1_pair_recombination.json`, `redqueen/logs/phase1_1_1/c2_rule_discovery.json` (5 seeds: `[2101, 2202, 2303, 2404, 2505]`, `zero_target_leakage = true`).

---

## 1. `C1` — Held-out Concept-Pair Recombination (`PASS` within pre-registered scope)

| Metric (5 seeds) | Memorization-Only Baseline | MKB Pre-Registered Rule |
|---|---:|---:|
| Seen pair accuracy | `1.000000` | `1.000000` |
| Held-out unseen pair accuracy | `0.000000` | **`1.000000`** (`is_novel = true`) |
| Held-out pair target MSE `< 0.01` | N/A | `1.000000` |
| 2-hop rule application accuracy | N/A | `1.000000` |
| Incomplete 1-hop rejected | N/A | `1.000000` |
| Reversed direction rejected | N/A | `1.000000` |
| Contradictory modifier abstention | N/A | `1.000000` |

**Honest Scope Note:** `C1` validates recombination and execution of a **pre-registered** `BinaryCompositionRule` (`(R1, R2) -> R_comp`) and fixed blending formula (`0.6*A + 0.4*B`) on unseen entity pairs with zero target leakage at inference. It does **not** demonstrate autonomous discovery of unknown rules.

---

## 2. `C2` — Held-out Composition-Rule Discovery (`FAIL` natively / `PARTIAL` external harness)

Setup (zero pre-registered `BinaryCompositionRule` entries on any relation type; strictly disjoint Discovery and Held-out Test entity sets):
- **Discovery set:** 8 clean 2-hop chains `(a, r1, b), (b, r2, c), (a, r_tgt, c)` + 1 negative `(r1, r2)` without `r_tgt` (true precision `8/9 = 0.8889`), 3 overlapping decoy paths + 4 decoy-only negatives (decoy precision `3/7 = 0.4286`), and 8 3-hop chains `(a, r1, b), (b, r2, c), (c, r_step3, d), (a, r_3hop_tgt, d)`.
- **Held-out test set:** 12 completely unseen positive chains (no `r_tgt` or `r_3hop_tgt` stored), 12 reversed negatives, 12 decoy negatives, and 12 3-hop test queries.

| System | Status | Held-out 2-hop Prec | Held-out 2-hop Rec | Held-out 2-hop F1 | Decoy FP Rate | Held-out 3-hop Recall |
|---|---|---:|---:|---:|---:|---:|
| **Native MKB alone** (no pre-registered rule) | **`FAIL_NOT_IMPLEMENTED`** | — | **`0.000000`** | — | — | `0.000000` |
| Direct-only lookup baseline | Baseline | — | — | `0.000000` | — | `0.000000` |
| External 2-hop co-occurrence induction harness (`min_support=3, min_prec=0.75`) | **`PARTIAL_HARNESS_ONLY`** | `1.000000` | `1.000000` | `1.000000` | `0.000000` | **`0.000000`** |

**Sample Rules Discovered (Seed `2101`, purely from binary IDs — zero hardcoded IDs):**
1. `(4611686018427387905, 4611686018427387906) -> 4611686018427387907` (`support=8/9, precision=0.8889`, `target_2hop`)
2. `(4611686018427387907, 4611686018427387911) -> 4611686018427387910` (`support=8/8, precision=1.0000`, `latent_shortcut_2hop_using_r_tgt`) — a genuine 2-hop shortcut present in the training graph (unusable on test entities lacking direct `r_tgt`), not a false positive.
- `spurious_rules_induced_mean = 0.00`.

**Honest Conclusions:**
1. **`C2` as a native MKB capability is `FAIL / NOT IMPLEMENTED`:** `MkbConceptStore` and `SemanticDecoder` cannot discover composition rules on their own.
2. External frequency/precision induction separates discovery from application and rejects low-precision decoys (`3/7 = 0.429 < 0.75`), but fails completely on **3-hop rules (`recall = 0.000`)** and does not recursively chain induced rules.
