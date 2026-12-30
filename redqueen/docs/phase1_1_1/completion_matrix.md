# Phase 1.1.1 Completion & Definition-of-Done Matrix

**Final Verdict:** **`PARTIAL`** *(Phase 1.1 MUST remain **`PARTIAL`** until archived Phase 0 parity, `P0_4` guard fix, `B2` `skill_gate` uncertainty floor, `update_prototype_state` `NaN` validation, `C2` native rule discovery, and `scalar_stage6_1_hardening` `LRS-3` are resolved.)*

| Task | Requirement | Status | Verified Evidence / Blocker |
|---|---|---|---|
| **A** | Identify Phase 0 baseline & reference checksums | `PASS` | FP `7eb49d39...` + `redqueen/logs/phase0/*.json` verified |
| **A** | Independent rebuilt Phase 0 binary/trace parity | **`BLOCKED`** | No git repo, no Phase 0 source tree or binaries on disk |
| **A** | Reference-JSON parity comparison (`MKB OFF` vs `logs/phase0/`) | **`PARTIAL`** | Exact match on `cross_interactions`, `e9_cohen_d`, `P0.1`, `P0.2`, `NoReplay`; **1 real regression:** `P0_4.SelectivePriority` (`0.684499/0.163405` → `0.685488/0.173379`, caused by `red_queen_agent.cpp:4606` silencing `record_symbolic_promotion`) |
| **B** | B1 live `deliberate_step()` causal interventions (off, intact, neutral, wrong, sever×2, restore) + 6-stage trace | `PASS` | Zero target leakage; `mse`: intact `0.000406` vs neutral `0.207302` vs wrong `0.795478` (`d=367.32`), restore `0.000397` |
| **B** | B2 live MKB `Contradictory` → `reason_about()` abstention | `PASS` | `5/5` switched to `ContradictoryEvidence` (`mkb_binary_concept_conflict`); `0/5` after resolution |
| **B** | B2 live MKB `Contradictory` → `skill_gate` block | **`FAIL`** | `0/5` blocked (`Approve` because `mg.unified_uncertainty = 0.635 < 0.72` threshold) |
| **B** | B3 4-arm comparison & 10-capability evaluation (API vs native clearly separated) | `PASS` *(with explicit scope note)* | `Arm D` API harness `1.000` acc/reason/delib, `Brier=0.0454`; native `deliberate_step()` does not yet read MKB attributes/relations/multi-hop/composition |
| **C1** | Held-out concept-pair recombination (pre-registered rule, zero target leak) | `PASS` | `1.000` unseen pair vs `0.000` memorization baseline; 1-hop/reversed/conflict checks all `1.000` |
| **C2** | Held-out composition-rule discovery (native MKB, zero pre-registered rule) | **`FAIL`** | `NOT IMPLEMENTED` (`heldout_2hop_recall = 0.000`) |
| **C2** | External 2-hop co-occurrence induction harness (strict discovery/test split) | **`PARTIAL`** | 2-hop `F1 = 1.000`, decoy FP `0.000`, spurious `0.00`; **3-hop recall = `0.000`** |
| **D** | Scalar `stage6_1_hardening` `LRS-3` root cause investigation (threshold untouched) | **`PASS` (investigation) / `FAIL` (gate)** | `283,440 > 262,144 B` (`-21,296 B`); proven 1-ULP extra `HypothesisEntry` (`9` vs `8`), zero leak, zero MKB |
| **E** | Honest MKB OFF vs ON 4-state allocation audit (refute zero-allocation claim) | `PASS` | `>= 1,025 B` embedded member `sizeof`; `648 B` empty tracked store RAM |
| **E** | Integrity checks (ID collisions, corrupt blobs, provenance, sync, `g_mem`, growth) | **`PARTIAL`** | 9/10 PASS; **1 real defect:** `nan_prototype_rejected_or_sanitized = false` (`mkb_concept_store.cpp:303`) |
| **F** | Fresh Release AVX2 checks (`phase0_validation_lab`, `phase1_1_1_causal_lab`, `test_phase1_mkb`, `test_phase0_p0_closure`, `test_stage6_1_hardening`) + Scalar `test_stage6_1_hardening` | `PASS` *(executed; `scalar` FAIL preserved)* | All exit codes, durations, and flags logged; prior `f81cfe23...` `debug`/`sanitize` manifest runs explicitly distinguished |
| **G** | All 8 docs in `docs/phase1_1_1/` + Roadmap/Readiness updated honestly + historical logs untouched | `PASS` | Verified checksums and unmodified `README.md` (`e75a06c2...`) |
