# Phase 1.1.4 — Limitations & Scope Statement

- **Pairwise Discovery Primitive:** `MkbRuleDiscoveryEngine` natively discovers binary pairwise composition rules `(r1, r2) -> r_target`. Longer 3–4 hop inferences emerge by chaining discovered pairwise rules with transitive relation properties inside `MkbCognitiveEngine::reason_multihop()`; direct n-ary hypergraph rule discovery (`n >= 3`) is outside Phase 1.1.4 scope.
- **Causal Status:** Passing temporal precedence, non-spurious lift, and distinct-triple diversity provides *observational causal evidence* (`RuleEvidenceKind::CausalEvidence`), not full do-calculus experimental identification without active interventions.
- **Synthetic Graph Evaluation:** `phase1_1_4_discovery_lab` uses controlled synthetic binary relation graphs to separate C1/C2 and negative controls cleanly. Real-world noisy sensory-to-relation grounding remains a Phase 1.2/2 objective.
- **Status:** **COMPLETE** for Phase 1.1.4 acceptance scope (exit code `0`).
