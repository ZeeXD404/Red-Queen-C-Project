# Phase 1.1.3 — Unified Concept Representation

Implemented `redqueen::mkb::UnifiedMkbConceptView` via `MkbCognitiveEngine::build_unified_view()` and exposed `RedQueenAgent::inspect_mkb_concept(BinaryConceptId)`:
- Lexical surface form (`lexical_form`) kept strictly outside `MkbConceptStore` inside `LexicalDecoder`.
- Binary identity (`concept_id`, `vsa_symbol_hash`).
- Semantic numeric representation (`obs_centroid`, `latent_centroid`, `expected_target`).
- Versioned active attributes (`active_attributes` with polarity, essentiality, confidence, uncertainty, conflicts).
- Directed `outgoing_relations` and `incoming_relations` (never silently reversed).
- Provenance anchors (`dam_record_ids`, `experience_ids`, `activation_count`).
- Calibrated `confidence`, `uncertainty`, `epistemic_state`, and `ContradictionSummary`.

Verified in `logs/phase1_1_3/integration_lab_results.json`: `found=true`, `lexical_form="node_alpha"`, `active_attrs=2`, `outgoing_rels=2`.
