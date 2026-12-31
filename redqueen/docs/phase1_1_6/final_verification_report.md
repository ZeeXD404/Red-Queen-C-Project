# Phase 1.1.6 Final Verification Report

**Date:** 2026-12-31  
**Baseline Fingerprint (`pre-edit`):** `7af4c825b1e714678c4af03bb0dd9cca0abc550f84ad0285617354cfd22cfb35` (124 files)  
**Final Source Fingerprint (`hash_source_tree()`):** `3444dbe9765296dc (126 files)`  
**Preserved `README.md` SHA-256:** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`  
**Phase Status:** Phase 1.1.6 closure checks **PASS / VERIFIED**; Phase 0 archived parity remains **`BLOCKED`**; Phase 1.2 & Phase 2 **NOT STARTED**.

---

## 1. Scientific Lab Verification (AVX2 & Scalar)

| Suite / Artifact | Result | Key Verified Metrics |
|------------------|--------|----------------------|
| `b1_native_mkb_causal.json` (`override_mkb_target_used: false`, 5 seeds) | **PASS** | `1-hop MSE`: `1.161396 (A) -> 0.040180 (B) -> 0.030045 (C/D)`; `2-hop MSE`: `0.414802 (A/B) -> 0.020196 (C/D)`; `Ep2 online MSE`: `0.210448 (A) / 1.545262 (C) -> 0.164586 (D)`; `abstention_acc`: `1.0` (`C/D`) vs `0.0` (`A/B`) |
| `phase1_1_4_repaired_discovery.json` (5 distinct seeds) | **PASS** | 5 unique FNV-1a dataset fingerprints; `DirectMemorization` seen `1.0` / heldout `0.0`; `FixedRule` pair `1.0` / rel `0.0`; `MkbNoDiscovery` `0.0`; `MkbObservationalDiscovery` `1.0` (`tp=70, fp=0, fn=0, tn=70`, depths 1–4 `1.0`, `shift_adapted` 5/5); negatives `0/383` vs `SimpleAssociation` `173/383` |
| `parity_comparison.txt` (`parity_populated_avx2.json` vs `scalar.json`) | **PASS** | `mismatches=0`; all 8 digests identical; `32/32` decisions identical; `16` preds & `32` uncertainties `max_abs_diff=0.000000000000e+00` (`28` concepts, `26` rels, `34` exp, `1` active rule) |
| `c2_memory_stability.json` (10k-step plateau) | **PASS** | `plateau 5k->10k uord / aligned`: churn `0 / 0`, `agent_mkb_on` `-24,592 / -128`, `agent_high_hyp_conflict` `-18,032 / 0`; `experiences` `[284..354]`; `dam_patterns=4096`; `cl_bank=384` |

## 2. Automated Test Suites

### AVX2 Release (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`)
All **28/28** regression targets exited `0` (raw log: `logs/phase1_1_6/regression_avx2.txt` + recheck logs):
- `test_stage1_math`, `test_stage1_reliability` (`61/61` after F18 fix; initial `60/1` caught & fixed), `test_stage2_contracts`, `test_stage3_neural`, `exp_stage3_lab`, `test_stage4_memory`, `test_stage5_reasoning`, `test_stage6_simulation`, `test_stage8_integration`, `test_v2_adaptive`, `test_diagnostics` (`26/26`), `test_stage2_3_regressions` (`6/6`)
- `test_stage6_1_active_memory`, `test_stage6_1_hardening`, `test_stage6_2_continual_learning`, `test_stage6_2_integrity_repair` (`40/40` root, `/tmp` default, `/tmp` explicit)
- `test_stage6_3_reasoning`, `test_stage6_3_1_hardening`, `test_stage6_3_2_closed_loop`
- `test_stage6_4_multihop_transfer`, `test_stage6_4_1_structural_transfer`, `test_stage6_4_2_causal_validation`, `test_stage6_4_2_1_validity` (`6/6`), `test_stage6_5_validation` (`10/10`)
- `test_phase0_p0_closure` (`30/30`), `test_phase1_mkb` (ALL PASSED), `test_phase1_1_2_safety` (`55/55`), `test_phase1_1_6_closure` (`23/23`)

*Note on test isolation:* Stage 6.1–6.5 and Stage 1–5/8 tests ran with cwd `/tmp/rq_reg_cwd` so historical `redqueen/logs/stage6_*` files were not overwritten.

### Scalar Release (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2`)
Raw logs: `logs/phase1_1_6/regression_scalar.txt`, `logs/phase1_1_6/test_stage1_reliability_scalar.txt`, `logs/phase1_1_6/test_phase1_1_6_closure_scalar.txt`:
- `test_phase1_mkb`: `ALL PHASE 1 / 1.1 MKB TESTS PASSED.`
- `test_phase1_1_2_safety`: `55 passed, 0 failed`
- `test_phase1_1_6_closure`: `23 passed, 0 failed`
- `test_phase0_p0_closure`: `30 passed, 0 failed`
- `test_stage1_reliability` (from `redqueen/`): `61 passed, 0 failed`
- `test_stage6_2_integrity_repair` (`/tmp` default & `/tmp` explicit): `40/40 passed, 0 failed`

### Combined Sanitizer Suite (`ASan + UBSan + LSan`, `detect_leaks=1`)
Raw log: `logs/phase1_1_6/sanitizers.txt`:
- `test_phase1_1_6_closure`: `23 passed, 0 failed`
- `test_phase1_mkb`: `ALL PHASE 1 / 1.1 MKB TESTS PASSED.`
- `test_phase1_1_2_safety`: `55 passed, 0 failed`
- `test_stage1_reliability`: `61 passed, 0 failed`
- `test_stage6_2_integrity_repair` (`/tmp` explicit): `40/40 passed, 0 failed`

## 3. Defects Caught & Fixed During Phase 1.1.6 Verification
1. **B1 false conflict under `obs_a`** in `push_mkb_target_hint` → keyed relational/multi-hop hints to `sf.expected_obs`.
2. **C2 unbounded `experiences_`** in online `deliberate_step()` → added hysteresis compaction (`> 384 -> compact_experiences(256)`).
3. **D / F18 interaction** when `/proc/self/exe` fallback ran unconditionally inside `hash_source_tree()` → gated fallback with `find_project_root(bool allow_exe_fallback = true)`, passed `false` from `hash_source_tree()`, and set binary-local override inside `test_stage6_2_integrity_repair.cpp` `main()`.

## 4. Packaging & Preservation
- `docs/phase1_1_6/` contains all 12 mandatory reports.
- `logs/phase1_1_6/` contains all raw JSON and stdout logs.
- `README.md`, `docs/RQ_UCA_IMPLEMENTATION_ROADMAP.md`, and `docs/phase1_1_1`..`docs/phase1_1_5` remain preserved untouched.
- Clean final `.zip` archive (excluding `build/`) and its SHA-256 checksum are verified in the final step.
