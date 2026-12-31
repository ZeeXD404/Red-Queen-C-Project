# Phase 1.1.6 Real Measured Memorization Baseline (B3)

**Raw Artifact:** `redqueen/logs/phase1_1_6/phase1_1_4_repaired_discovery.json`  
**Seeds:** `[101, 202, 303, 404, 505]`

## Audit Defect Closed
Prior Phase 1.1.4 JSON outputs discarded `eval_memorization(...)` and wrote hardcoded `0.0` values. Phase 1.1.6 actually executes all four comparators on identical train/held-out splits and records `mean`, `stddev`, `min`, `max`, plus per-seed `TP`, `FP`, `FN`, and `TN`.

## Measured 4-Baseline Comparison Across 5 Seeds

| Baseline | Metric | Mean | Stddev | Min | Max |
|----------|--------|------|--------|-----|-----|
| `DirectMemorization` | `seen_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `DirectMemorization` | `heldout_pair_acc` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `DirectMemorization` | `heldout_rel_acc` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `DirectMemorization` | `cross_domain_acc` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `DirectMemorization` | `heldout_recall` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `FixedRule` | `known_rule_recomb_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `FixedRule` | `heldout_pair_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `FixedRule` | `heldout_rel_acc` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `MkbNoDiscovery` | `known_rule_recomb_acc` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `MkbNoDiscovery` | `heldout_pair_acc` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `MkbNoDiscovery` | `heldout_rel_acc` | `0.000000` | `0.000000` | `0.000000` | `0.000000` |
| `MkbObservationalDiscovery` | `known_rule_recomb_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `MkbObservationalDiscovery` | `heldout_pair_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `MkbObservationalDiscovery` | `heldout_rel_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `MkbObservationalDiscovery` | `cross_domain_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `MkbObservationalDiscovery` | `abstention_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `MkbObservationalDiscovery` | `heldout_with_neg_acc` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `MkbObservationalDiscovery` | `heldout_precision` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |
| `MkbObservationalDiscovery` | `heldout_recall` | `1.000000` | `0.000000` | `1.000000` | `1.000000` |

## Per-Seed Memorization Confusion Counts
- Seed `101`: `mem_seen_acc=1.0`, `mem_tp=0`, `mem_fp=0`, `mem_fn=15` vs `MkbObservationalDiscovery` `tp=15, fp=0, fn=0, tn=15`.
- Seed `202`: `mem_seen_acc=1.0`, `mem_tp=0`, `mem_fp=0`, `mem_fn=14` vs `MkbObservationalDiscovery` `tp=14, fp=0, fn=0, tn=14`.
- Seed `303`: `mem_seen_acc=1.0`, `mem_tp=0`, `mem_fp=0`, `mem_fn=14` vs `MkbObservationalDiscovery` `tp=14, fp=0, fn=0, tn=14`.
- Seed `404`: `mem_seen_acc=1.0`, `mem_tp=0`, `mem_fp=0`, `mem_fn=15` vs `MkbObservationalDiscovery` `tp=15, fp=0, fn=0, tn=15`.
- Seed `505`: `mem_seen_acc=1.0`, `mem_tp=0`, `mem_fp=0`, `mem_fn=12` vs `MkbObservationalDiscovery` `tp=12, fp=0, fn=0, tn=12`.

## Interpretation
1. `DirectMemorization` achieves `1.0` on training pairs but `0.0` on all entity-disjoint held-out and cross-domain queries (`70` total held-out false negatives across 5 seeds).
2. `FixedRule` handles known-rule recombination on unseen entity pairs (`1.0`) but fails completely on unseen relation-rule discovery (`0.0`).
3. `MkbNoDiscovery` fails all three composition metrics (`0.0`), showing that rule discovery is causally required rather than mere MKB storage.
4. `MkbObservationalDiscovery` solves both known-rule recombination and unseen observational relation-rule discovery (`70` TP, `0` FP, `0` FN, `70` TN across 5 seeds).

## Conclusion
Audit item **B3** is **CLOSED (VERIFIED)**.
