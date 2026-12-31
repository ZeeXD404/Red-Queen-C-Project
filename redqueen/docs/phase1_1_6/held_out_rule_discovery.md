# Phase 1.1.6 Held-Out Recombination vs Unseen Relation-Rule Discovery (B4)

**Raw Artifact:** `redqueen/logs/phase1_1_6/phase1_1_4_repaired_discovery.json`  
**Unit/Integration Suite:** `redqueen/tests/test_phase1_1_6_closure.cpp` (`23/23` passed across AVX2, Scalar, Sanitizer)  
**Classification:** `observational_composition_discovery_not_full_causality`

## Methodological Separation
Phase 1.1.6 explicitly separates two distinct evaluation tasks on entity-disjoint train/test splits:

1. **Held-Out Concept-Pair Recombination (`known_rule_recomb_acc`, `heldout_pair_acc`)**: A known composition rule schema is applied to entity pairs never observed together during training. Both `FixedRule` and `MkbObservationalDiscovery` achieve `1.000000` (while `DirectMemorization` and `MkbNoDiscovery` score `0.000000`).
2. **Held-Out Unseen Relation-Rule Discovery (`heldout_rel_acc`, `cross_domain_acc`)**: The relation composition rule itself is never preloaded; it is inferred from noisy/decoy observational experiences with temporal ordering and support/counter evidence splits. `FixedRule`, `DirectMemorization`, and `MkbNoDiscovery` all score `0.000000`, whereas `MkbObservationalDiscovery` scores `1.000000` across all 5 seeds.

## Key Measured Results (5 Seeds, Total `70` Positives / `70` Negatives)
- `known_rule_recomb_acc`: `1.000000` (`stddev=0.000000`, `min=1.0`, `max=1.0`) — `32` held-out recombination tests (`7+6+6+7+6`).
- `heldout_rel_acc`: `1.000000` (`stddev=0.000000`, `min=1.0`, `max=1.0`) — `38` held-out relation-rule tests (`8+8+8+8+6`).
- `cross_domain_acc`: `1.000000` (`stddev=0.000000`).
- `abstention_acc`: `1.000000` (`stddev=0.000000`) — incomplete/insufficient evidence queries abstain cleanly rather than guessing.
- `heldout_with_neg_acc`: `1.000000` (`precision=1.000000`, `recall=1.000000`; aggregate `tp=70, fp=0, fn=0, tn=70`).
- Multi-hop depth sweep: `depth_1_acc=1.0`, `depth_2_acc=1.0`, `depth_3_acc=1.0`, `depth_4_acc=1.0` on all 5 seeds.
- Distribution shift adaptation: `shift_adapted=true` on `5/5` seeds.

## Honest Scientific Scope (Observational vs Causal)
The discovery mechanism (`src/mkb/mkb_rule_discovery.cpp`) infers relational composition rules from **observational** co-occurrence, temporal precedence, support/contradiction ratio, and statistical lift. It does **not** perform randomized interventional causal identification (`do()`-calculus), handle unobserved confounders, or discover arbitrary non-binary higher-order programs. Consequently, the JSON and all Phase 1.1.6 reports classify it explicitly as **`observational_composition_discovery_not_full_causality`**.

## Conclusion
Audit item **B4** is **CLOSED (VERIFIED)** with explicit observational scope qualification.
