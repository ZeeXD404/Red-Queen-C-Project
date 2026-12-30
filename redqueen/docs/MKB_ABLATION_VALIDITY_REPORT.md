# Phase 1.1 — MKB Ablation & Multi-Seed Validity Report

**Source Fingerprint:** `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc`  
**Raw Evidence Log:** `redqueen/logs/phase1_1/ablation_and_generalization.json`  
**Seeds Evaluated:** `[101, 202, 303, 404, 505]` (5 independent seeds, mean ± std)

---

## 1. Validity Fixes Over Phase 1

Phase 1 evaluated only 9 single-seed arms (`without_mkb` vs `full_mkb`) without separating:
1. Legacy `RedQueenAgent` (`enable_mkb_cognitive_coupling = false`) from an active coupled agent (`enable_mkb_cognitive_coupling = true`),
2. MKB isolated core vs MKB coupled cognitive agent, and
3. Presence vs absence of compositional multi-hop rules (`12_comp_rules_off` vs `13_full_mkb`).

Phase 1.1 expands the experiment to **13 arms × 5 seeds**, keeping historical `redqueen/logs/phase1/` untouched.

---

## 2. 13-Arm 5-Seed Ablation Results (`ablation_and_generalization.json`)

| Arm | Concept Decode Acc | Attr Query Acc | Roundtrip MSE | Held-Out Rel Acc | Comp Gen Acc | OOD Rejection | Lex Realization | Semantic Indep. of Lex |
|---|---|---|---|---|---|---|---|---|
| `1_legacy_baseline_off` | `1.000 ± 0.000` | `0.000` | `0.001023 ± 0.000473` | `0.000` | `0.000` | `1.000` | `0.000` | `false` |
| `2_mkb_isolated` | `1.000 ± 0.000` | `1.000` | `0.000000 ± 0.000000` | `1.000` | `1.000 ± 0.000` | `1.000` | `1.000` | `true` |
| `3_mkb_integrated_on` *(sensory probe)* | `1.000 ± 0.000` | `0.000` | `0.000000 ± 0.000000` | `0.000` | `0.000` | `1.000` | `0.000` | `true` |
| `4_without_mkb` | `1.000 ± 0.000` | `0.000` | `0.001023 ± 0.000473` | `0.000` | `0.000` | `1.000` | `0.000` | `false` |
| `5_char_only` | `0.000 ± 0.000` | `0.000` | `1.000000 ± 0.000000` | `0.000` | `0.000` | `0.000` | `0.000` | `false` |
| `6_concept_id_only` | `0.500 ± 0.000` | `0.000` | `0.500000 ± 0.000000` | `0.000` | `0.000` | `1.000` | `0.000` | `false` |
| `7_id_plus_semantic` | `1.000 ± 0.000` | `1.000` | `0.000000 ± 0.000000` | `0.000` | `0.000` | `1.000` | `0.000` | `false` |
| `8_sem_decoder_off` | `0.000 ± 0.000` | `0.000` | `1.000000 ± 0.000000` | `0.000` | `0.000` | `1.000` | `1.000` | `false` |
| `9_lex_decoder_off` | `1.000 ± 0.000` | `1.000` | `0.000000 ± 0.000000` | `1.000` | `1.000 ± 0.000` | `1.000` | `0.000` | `true` |
| `10_relations_off` | `1.000 ± 0.000` | `1.000` | `0.000000 ± 0.000000` | `0.000` | `0.000` | `1.000` | `1.000` | `false` |
| `11_learning_off` | `0.500 ± 0.000` | `0.500` | `0.500000 ± 0.000000` | `1.000` | `0.000` | `1.000` | `1.000` | `false` |
| `12_comp_rules_off` | `1.000 ± 0.000` | `1.000` | `0.000000 ± 0.000000` | `1.000` | `0.667 ± 0.000` | `1.000` | `1.000` | `false` |
| `13_full_mkb` | `1.000 ± 0.000` | `1.000` | `0.000000 ± 0.000000` | `1.000` | `1.000 ± 0.000` | `1.000` | `1.000` | `true` |

---

## 3. Causal Attribution & Honest Methodological Notes

1. **Legacy Baseline (`1_legacy_baseline_off`) vs Coupled Agent (`3_mkb_integrated_on`):**
   - `enable_mkb_cognitive_coupling = false` already achieves `1.000` concept decode accuracy (`MSE = 0.001023`, `OOD rejection = 1.000`) via Cognitive Core `PcNetwork` + `ConceptPrototype` + `HypothesisEngine` abstention, without touching MKB.
   - Enabling coupling (`3_mkb_integrated_on`) reduces continuous sensory roundtrip MSE from `0.001023` to `0.000000` (`cognitive_core_live`: `active_mkb_concepts = 4`, `agent_decode_mse = 0.000000`, `agent_ood_rejection_rate = 1.000000`).
   - **Honest scope caveat:** `3_mkb_integrated_on` only executes the continuous sensory prototype probe (matching `1_legacy_baseline_off`), so `attribute_query_acc`, `heldout_relation_acc`, `compositional_gen_acc`, and `lexical_realization_rate` are `0.000` on that arm rather than mixed with relational dataset probes; structured relational & compositional checks are evaluated directly on `2_mkb_isolated` and `13_full_mkb` as well as in `compositional_generalization.json`.
2. **Causal Component Necessities:**
   - Removing character/semantic decoding (`5_char_only`, `8_sem_decoder_off`) drops concept decoding to `0.000` (`MSE = 1.000`).
   - Removing lexical decoding (`9_lex_decoder_off`) eliminates surface word rendering (`0.000`) while keeping all semantic, relational, and compositional accuracies at `1.000`.
   - Removing relations (`10_relations_off`) drops held-out and compositional relational reasoning from `1.000` to `0.000`.
   - Removing composition rules (`12_comp_rules_off`) drops compositional generalization from `1.000` to `0.666667`, proving causal contribution of 2-hop composition (`reason_multi_hop()`).
   - Disabling incremental updates (`11_learning_off`) drops concept/attribute decoding to `0.500` (`MSE = 0.500`).
3. **Acceptance Gate (`phase1_1_acceptance_gate`):** `decode_mse_lt_0_05 = true`, `compositional_gen_ge_0_80 = true`, `ood_rejection_ge_0_95 = true`, `isolation_sync_audit_passed = true`, `all_gates_passed = true`.
