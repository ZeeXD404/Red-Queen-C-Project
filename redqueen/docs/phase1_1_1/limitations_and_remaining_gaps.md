# Limitations, Verified Defects & Remaining Gaps (Phase 1.1.1)

This document catalogs every verified limitation, real defect, and unverified claim surfaced by Phase 1.1.1 (`integrity_and_off_audit.json`, `causal_integration_ablation.json`, `c2_rule_discovery.json`, `scalar_lrs3_decomposition.json`, and Task A parity checks).

---

## 1. Real Defects Discovered in Phase 1.1.1 (Unfixed — Preserving Core FP `f81cfe23...`)

1. **`P0_4_parametric_only_CL.SelectivePriority` Regression in MKB OFF Mode (`red_queen_agent.cpp:4606`):**
   - Wrapping the entire promotion block in `if (cfg_.enable_mkb_cognitive_coupling && ...)` also silenced `cl_bank_.record_symbolic_promotion(idx)` (`symbolic_promotions = 0`), shifting `retention/forgetting` from `0.684499 / 0.163405` (Phase 0 ref) to `0.685488 / 0.173379` (`+0.009974` forgetting). Verified deterministic across `budget_ms = 25.0` and `0.0`.
2. **MKB `Contradictory` Fails to Block `skill_gate` Execution (`red_queen_agent.cpp:3196`, `procedural_gating.hpp:76`):**
   - When an MKB binary attribute conflict is injected, `reason_about()` correctly switches to `ContradictoryEvidence` (`5/5`), **but** `MkbUncertaintyGate` reports `unified_uncertainty = 0.635000`, which is **below** `SkillGateContext::max_allowed_uncertainty = 0.72`. Consequently, `skill_gate` returned **`Approve` (`0/5` blocked)** despite `mkb_epistemic_state == Contradictory` (unlike Phase 0's DAM conflict floor of `0.85`).
3. **`MkbConceptStore::update_prototype_state()` Lacks `std::isfinite` Validation (`src/mkb/mkb_concept_store.cpp:303-324`):**
   - Verified in `integrity_and_off_audit.json`: `nan_prototype_rejected_or_sanitized = false` (NaN values passed into `obs_centroid` are stored silently without rejection or sanitization).
4. **`scalar_stage6_1_hardening` `LRS-3` Threshold Exceed (`-mno-avx2`):**
   - `uordblks_growth_5k_10k = 283,440 B > 262,144 B` (`-21,296 B`). Proven to be 1-ULP FP ordering minting 1 extra `HypothesisEntry` (`9` vs `8`, cap `<= 16`), NOT a leak and NOT MKB. AVX2 margin is also tight (`+11,024 B`).

---

## 2. Task E — MKB OFF vs ON Allocation & Integrity Audit Results

The prior Phase 1.1 claim of "zero allocation" when `enable_mkb_cognitive_coupling = false` is **FALSE / REFUTED** because MKB member objects are embedded directly in `RedQueenAgent`:

| Member | `sizeof` (bytes) |
|---|---:|
| `RedQueenAgent` (total) | `17,840` |
| `mkb_store_` (`MkbConceptStore`) | `648` |
| `mkb_semantic_decoder_` (`SemanticDecoder`) | `1` |
| `mkb_lexical_decoder_` (`LexicalDecoder`) | `280` |
| `mkb_gate_` (`MkbUncertaintyGate`) | `40` |
| `mkb_rel_name_map_` (`unordered_map<u64, u32>`) | `56` |
| **Sum of direct MKB members (min, excl. padding/scalars)** | **`1,025`** |

4-state runtime distinction (`integrity_and_off_audit.json`):

| State | Coupling | Heap `uordblks` Δ (B) | Concepts | Relations | Exps | Tracked MKB RAM (B) | Gate Used | Decode Used |
|---|---|---:|---:|---:|---:|---:|---|---|
| `OFF_default_no_coupling` | `false` | `448,992` | `0` | `0` | `0` | `648` | `false` | `false` |
| `ON_empty_no_records` | `true` | `410,128` | `0` | `0` | `0` | `1,112` | `false` | `false` |
| `ON_populated_retrieval_unapplied` | `true` | `459,872` | `6` | `4` | `0` | `5,800` | `true` | `false` |
| `ON_active_coupled` | `true` | `459,200` | `6` | `4` | `0` | `5,800` | `true` | `true` |

All other Task E integrity checks passed:
- `id_collision_count_across_2000_tagged_ids = 0` (across all 8 `MkbIdNamespace` values)
- `bad_id_lookup_rejected = true`, `truncated_blob_rejected = true`, `corrupted_blob_rejected = true`, `unknown_attr_rejected = true`
- `provenance_roundtrip_ok = true`, `lexical_off_semantic_intact = true`
- `vsa_mkb_bidirectional_conflict_sync = true`, `gmem_ge_0_7_expected_target_protected = true`
- Bounded growth 5k coupled (`max_concept_prototypes = 16`): `active_concepts_1k = 16`, `active_concepts_5k = 16`, `experiences_5k = 0`, `mkb_tracked_ram_bytes_5k = 77,936 B`

---

## 3. Architectural & Verification Gaps

1. **Archived Phase 0 Source/Binary Missing (`BLOCKED`):** No git history or Phase 0 snapshot exists on disk; true rebuilt Phase 0 binary/trace parity cannot be executed.
2. **Incomplete Native Cognitive Core Coupling:** `RedQueenAgent::deliberate_step()` does **not** yet natively read MKB attributes, relations, multi-hop paths, or compositions — only `expected_target` fallback (when `!dam_usable`) and `Contradictory` abstention/uncertainty.
3. **No Native Rule Discovery (`C2`):** `MkbConceptStore` and `SemanticDecoder` only apply pre-registered `BinaryCompositionRule` entries (`heldout_2hop_recall = 0.000` natively). External 2-hop induction succeeds on 2-hop (`F1 = 1.000`, `decoy FP = 0.000`) but fails on 3-hop (`recall = 0.000`).
4. **Memory Efficiency vs Minimal Interned Dictionary:** Carried over from Phase 1.1 (`1200c`: MKB `1.97x`/`1.74x` better than raw text logs, but `0.35x` serialized / `7.90 MB` RAM vs `631 KB` stripped interned dictionary).
5. **Re-run Coverage Gap:** `debug` (`9/9`) and `sanitize` (`16/16`) were verified against `f81cfe23...` (identical `src/`/`include/`/`tests/`), **not** freshly rebuilt under `10136369...` (due to container rebuild-timeout constraints).
6. **Out of Scope (Not Started):** Phase 1.2 (unified `ConceptRecord` / richer native coupling), Phase 2 (full-state checkpointing, ARM64/NEON, pooled allocator), Phase 3 (perception, grounded NLU/NLG), Phase 4 (autonomous event loop).
