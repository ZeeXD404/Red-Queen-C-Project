# Phase 1.1.3 — Native Attribute Retrieval

Implemented `MkbCognitiveEngine::query_attributes()` and `RedQueenAgent::query_mkb_attributes()`, wired into `DeliberationInput` (`allow_mkb_attribute_retrieval`, `mkb_query_attr_ids`) and `DeliberationResult` (`mkb_attr_result`).
- Returns active bindings matching requested attribute IDs.
- Explicitly reports `missing_attribute_ids` with `InsufficientInfo` / `InsufficientEvidence` when requested attributes are absent.
- Propagates blocking attribute `ContradictionStatus` directly into `deliberate_step()` and `skill_gate`.

Verified: `active_attrs=2`, `missing_attrs_detected=1`.
