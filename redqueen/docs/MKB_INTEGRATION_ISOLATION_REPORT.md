# Phase 1.1 — MKB Integration Isolation & Synchronization Report

**Source Fingerprint:** `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc` (`115` files)  
**Raw Evidence Log:** `redqueen/logs/phase1_1/isolation_and_sync_audit.json`  
**Unit/Integration Tests:** `test_phase1_mkb` (`test_phase1_1_legacy_isolation_and_gmem_gate`, `test_phase1_1_vsa_mkb_bidirectional_conflict_sync`)

---

## 1. Architectural Isolation Repair

In Phase 1, `RedQueenAgent` unconditionally mutated `mkb_store_` and `mkb_lexical_decoder_` during constructor setup, `match_or_form_concept()`, `merge_or_prune_concepts()`, `deliberate_step()`, `consolidate()`, `register_relation_checked()`, `resolve_relation_conflict()`, and `reason_about()`.

Phase 1.1 adds an explicit opt-in coupling flag in `RedQueenConfig`:

```cpp
bool enable_mkb_cognitive_coupling = false;
```

- **Default Legacy Mode (`false`):** Constructor skips `ensure_mkb_schemas_initialized()`, and all Cognitive Core paths skip MKB reads/writes. `mkb_store().concepts()`, `relations()`, and `experiences()` remain empty (`0` entries). Identical multi-step runs produce bit-identical `output_prediction` sequences and zero MKB gate intervention (`mkb_gate_used = false`, `mkb_decoded_prediction_used = false`, `active_mkb_concept_id = kInvalidMkbId`).
- **Coupled Mode (`true`):** Enables bidirectional synchronization between `ConceptPrototype`, `VsaReasoningEngine`, `DenseAssociativeMemory`, and `MkbConceptStore` / `LexicalDecoder` / `MkbUncertaintyGate`.

---

## 2. `g_mem < 0.7` Gate & `expected_target` Consistency Repair

- Previously, `RedQueenAgent::deliberate_step()` (Stage 7) checked `g_mem < 0.7` for `ConceptPrototype::expected_target`, while `match_or_form_concept()` and Stage 7 could still leave MKB `expected_target` exposed to corruption under high memory-recall gain (`FastAssociativeRecall`).
- Phase 1.1 enforces identical `g_mem < 0.7` gating for both `cp.expected_target` and `mc->expected_target` in `src/engine/red_queen_agent.cpp`, verified directly by injecting adversarial flipped targets (`{-5.0, 5.0}`) under forced `FastAssociativeRecall` (`g_mem >= 0.7`): both `cp.expected_target` and `mc->expected_target` remain bit-identical before and after the adversarial step.

---

## 3. Bidirectional Provenance-Locked VSA ↔ MKB Conflict & Eviction Sync

- Added `bool is_functional_subject_rel = false;` to `BinaryRelationType` (serialized/deserialized in snapshots). VSA-mirrored dynamic relation types set `is_functional_subject_rel = true`.
- `MkbConceptStore::assert_relation()` detects functional `(src, rtid)` conflicts against active edges with different targets and links them under a shared nonzero `conflict_group_id`.
- `MkbConceptStore::remove_relation_triple(..., bool allow_evict_unresolved = false)` and `cap_relations_by_type()` refuse to silently evict unresolved conflict triples (`has_conflict && !resolved`).
- `RedQueenAgent::resolve_relation_conflict()` calls `mkb_store_.resolve_functional_relation_conflict(...)`, marking the chosen target `active=true, has_conflict=false, resolved=true` while preserving historical contradictory partners as inactive resolved provenance (`active=false, has_conflict=false, resolved=true`).
- VSA fact eviction in `register_relation_checked()` syncs triple removal (`allow_evict_unresolved=false`) and orphan concept cleanup (`erase_orphaned_vsa_concept` + `mkb_lexical_decoder_.unbind_target`).

---

## 4. Verification Summary (`isolation_and_sync_audit.json`)

| Audit Check | Verified Result |
|---|---|
| `default_coupling_is_false` | `true` |
| `legacy_off_parity_bit_identical` | `true` |
| `expected_target_gmem_gate_consistent` | `true` |
| `vsa_to_mkb_conflict_synced` | `true` |
| `mkb_to_vsa_conflict_resolution_synced` | `true` |
| `unresolved_conflict_eviction_blocked` | `true` |
| `vsa_eviction_syncs_mkb` | `true` |
| `prototype_merge_syncs_mkb` | `true` |
| `perception_ingest_ok` | `true` |
| `lexical_removal_keeps_semantic_intact` | `true` |
| **`all_passed`** | **`true`** |
