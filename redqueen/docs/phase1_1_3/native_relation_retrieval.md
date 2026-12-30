# Phase 1.1.3 — Native Relation Retrieval

Implemented `MkbCognitiveEngine::query_relations()` and `RedQueenAgent::query_mkb_relations()`, wired into `deliberate_step()` (`mkb_rel_result`) and `reason_about()` (feeding directed binary MKB outgoing edges into `HypothesisEngine`'s `q.relational_links`).
- Preserves strict directionality (`outgoing` vs `incoming`).
- Propagates unresolved relation conflicts and `provenance_experience_ids`.
- Distinguishes empty relation neighborhoods (`InsufficientEvidence`) from conflicts (`Direct`/`MultiSource`).

Verified: `outgoing_rels=2`, `incoming_rels_detected=1`.
