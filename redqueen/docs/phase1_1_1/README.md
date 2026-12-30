# RED QUEEN — Phase 1.1.1: Baseline Parity & Causal Validation Closure

**Parent:** RQ-UCA Phase 1 — Memori Konsep Berkode (MKB)  
**Final Phase 1.1.1 Status:** **`PARTIAL`** *(honestly retained: independent Phase 0 source/binary parity is `BLOCKED`, 1 parity regression in `P0_4.SelectivePriority` is identified, `MKB Contradictory -> skill_gate` stays under threshold `0.635 < 0.72`, `update_prototype_state` lacks `NaN` validation, `C2` native MKB rule discovery is `NOT IMPLEMENTED`, and `scalar_stage6_1_hardening` `LRS-3` remains `FAIL` at `283,440 > 262,144 B` with root cause proven and threshold untouched).*  
**Prior Phase 1.1 Claim Note:** Phase 1.1's `PHASE_1_1_FINAL_REPORT.md` labeled Phase 1.1 `COMPLETE` and is preserved untouched as historical record; under Phase 1.1.1's stricter audit criteria, **Phase 1.1 MUST be treated as `PARTIAL`**.

---

## Fingerprints & Checksums

| Artifact | Value |
|---|---|
| Phase 0 Official Source Fingerprint | `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files; **archived source/binary absent on disk**) |
| Phase 1.1 Verified Fingerprint | `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc` (`115` files) |
| Phase 1.1.1 Source Fingerprint | `10136369f0d329d5edcf4771520688452c0cb204f20154457102487efb965902` (`116` files; **only** `experiments/phase1_1_1_causal_lab.cpp` added and registered in `Makefile`; `0` edits to `src/`, `include/`, or `tests/`) |
| `/README.md` SHA-256 (unmodified) | `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` |

---

## Phase 1.1.1 Documentation Index

1. [`phase0_vs_phase1_1_off_parity_report.md`](phase0_vs_phase1_1_off_parity_report.md) — Task A audit (Phase 0 source availability, reference-JSON comparison, `P0_4.SelectivePriority` regression root cause).
2. [`mkb_causal_reasoning_validation.md`](mkb_causal_reasoning_validation.md) — Task B causal validation (B1 live fallback interventions + 6-stage trace, B2 contradiction→skill_gate threshold gap, B3 4-arm 10-capability matrix).
3. [`compositional_generalization_report.md`](compositional_generalization_report.md) — Task C strict split: `C1` (held-out pair recombination under pre-registered rule) vs `C2` (unregistered rule discovery).
4. [`scalar_hardening_investigation.md`](scalar_hardening_investigation.md) — Task D byte-level decomposition of `scalar_stage6_1_hardening` `LRS-3` (`283,440 > 262,144 B`).
5. [`regression_test_report.md`](regression_test_report.md) — Task F test/build/sanitizer execution matrix separating fresh Phase 1.1.1 runs from `f81cfe23...` manifest records.
6. [`limitations_and_remaining_gaps.md`](limitations_and_remaining_gaps.md) — Consolidated honest inventory of every defect, gap, and scope boundary (including Task E allocation/integrity audit).
7. [`completion_matrix.md`](completion_matrix.md) — Strict Definition-of-Done matrix mapped to verified evidence.

---

## New Raw Artifacts (`redqueen/logs/phase1_1_1/`)

| File | SHA-256 |
|---|---|
| `c1_pair_recombination.json` | `928d0326f52628040214e254ac29cb310f696a518a54cb9b2dc93d696e031de2` |
| `c2_rule_discovery.json` | `0828c21da3a8fb6276175d6f9a1c5a77d8f03454ffdc707eb2220774900916f4` |
| `causal_integration_ablation.json` | `4724515addc34b99c9355f079fe703033c679cf034299e69d6ee00b48eb7f1ce` |
| `causal_interventions_trace.json` | `ed670ea2b5d73bb8f3d60220dc434906c33eec173ed7496261d57b962a2f1e09` |
| `integrity_and_off_audit.json` | `329c9ea4421d1bb7876f95e8ddf58c1e169cec417882159c3149b2e62c893f39` |
| `scalar_lrs3_decomposition.json` | `c758987fc74daf20bd5cc03a8ea19d064105e54c7a1626cbdcccfddb5755e72f` |
| `parity/phase0_cross_interactions.json` | `de60ceb6418f50d555f744cbb8c39958384ec955e7f4eeedc9b48190dd0422ea` |
| `parity/phase0_e9_cohen_d.json` | `44e47120ed712b36b59ec16b6856ff969a57f907d79afe14498774815c7bbe87` |
| `parity/phase0_heldout.json` | `dd00c13a97afb60ca892c0e14e3674f8667649d06c967a90d7317d4d52ce2e48` |
| `parity/phase0_summary.json` | `51c95222adc4beb1a2994c610b266b1a873fe7ce5973108c20adabf7799bc539` |

All historical directories (`redqueen/logs/phase0/`, `redqueen/logs/phase1/`, `redqueen/logs/phase1_1/`, `redqueen/logs/stage6_*/`, and `redqueen/logs/stage6_1_hardening_results.historical_stage6_2.json`) remain unmodified. Phase 1.2 and Phases 2–4 were **not** started.
