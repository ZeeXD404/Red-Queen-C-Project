# Red Queen C Project — Stage 6.4.1 Final Report

**Directive:** Stage 6.4.1–6.4.4 (Structural Transfer Root-Cause Repair, Novel Environment Generator, Emergent Behavior Lab, Closed-Loop Integration)  
**Architecture:** Non-Transformer C++20  
**Final Source Fingerprint (SHA-256):** `c680fce8ca9bdc5cb4f1bc7c0bde3c365cfd8d8a0e928180800c411991e50984` (`c680fce8ca9bdc5c`, `91` tracked files)  
**README.md SHA-256:** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (unchanged)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` on `Linux-x86_64`  
**Flags:** `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`  
**Scope check:** Stage 6.5 was NOT started. Historical failing experiments and `logs/stage6_3_2_hardening/` were NOT modified.

---

## 1. Executive Summary

| Workstream | Result | Key Evidence |
|---|---|---|
| Structural Transfer Repair (6.4.1) | **PASS** | `(void)mapping;` and scalar rescaling eliminated; `map_vector_with_provenance()` + separation of role alignment from causal-sign rejection; **ST-1..ST-8 + NEG-1 + CL-641 = 10/10 PASS**; Stage 6.4 tests **18/18 PASS**; Stage 6.4 benchmark `A_Full_Stage6_4` = **100%** |
| Novel Environment Generator (6.4.3) | **PASS** | 9 `EnvRegime`s and 9 `TopologyFamily` graphs with canonical isomorphism-invariant signatures; `NEG-1` verified **`distinct_heldout_topologies=6/7`** |
| Emergent Behavior Lab (6.4.2) | **COMPLETED (HONEST)** | 8 experiments × 10 control/ablation arms × 3 seeds (`64111..64113`) executed; strict rubric yields **`2× E2` (`E-7`, `E-8`), `4× E1` (`E-1`, `E-2`, `E-4`, `E-6`), `2× E0` (`E-3`, `E-5`), `0× E3/E4`** |
| Closed-Loop Integration (6.4.4) | **PASS** | `RedQueenAgent::deliberate_step()` and `DecisionTrace` expose `allow_transfer_role_mapping`, provenance flags/counts, `active_components_chain`, and `component_influence_notes` (`CL-641`: `prov_count=4`, `chain_len=7`) |
| Reproducible Sharded Verification | **29/29 executed shards PASS** | `regression` 21/21, `scalar` 3/3, `debug` 2/2, `sanitize` (ASan+UBSan+LSan) 3/3 |

---

## 2. Deliverable & Raw Artifact Paths

- Reports:
  - `docs/STRUCTURAL_TRANSFER_VALIDATION.md`
  - `docs/EMERGENT_BEHAVIOR_REPORT.md`
  - `docs/STAGE_6_4_1_REPORT.md`
- Raw JSON outputs:
  - `logs/stage6_4_1/structural_transfer_tests.json`
  - `logs/emergence_lab/emergence_lab_raw.json`
  - `logs/emergence_lab/emergence_lab_summary.json`
  - `logs/stage6_4/` (re-verified post-repair benchmark suite)
  - `logs/verification_manifest.json` (atomic manifest, schema v2, runner v2.1.0)

---

## 3. Verification Manifest Summary (Snapshot `c680fce8ca9bdc5c`)

### Executed & Passed This Snapshot (29/29 PASS)

| Suite | Shard | Status | Duration (s) | Peak RSS (KB) | Binary SHA-256 (prefix) |
|---|---|---|---:|---:|---|
| unit | `unit_stage1_math` | PASS | 0.219 | 30,652 | `68061cbced9c9ca4` |
| unit | `unit_stage1_reliability` | PASS | 0.402 | 30,700 | `1bb782bb5b937c04` |
| unit | `unit_stage2_contracts` | PASS | 0.190 | 30,768 | `9df8f6c3fc8f7157` |
| unit | `unit_stage3_neural` | PASS | 0.371 | 30,768 | `ab506c560bb37292` |
| unit | `unit_exp_stage3_lab` | PASS | 7.011 | 30,776 | `70e796b7df7719ce` |
| unit | `unit_stage4_memory` | PASS | 0.493 | 31,052 | `b117f8eb3b32d03c` |
| unit | `unit_stage5_reasoning` | PASS | 0.493 | 30,780 | `f96890b6bae3c179` |
| unit | `unit_stage6_simulation` | PASS | 3.453 | 30,784 | `e54c09aca6281e5f` |
| unit | `unit_stage8_integration` | PASS | 4.812 | 271,976 | `c208b029c7c432cb` |
| unit | `unit_v2_adaptive` | PASS | 10.631 | 290,460 | `c9007b53bf62f883` |
| unit | `unit_diagnostics` | PASS | 18.605 | 346,440 | `ad00c0f12c523a0e` |
| unit | `unit_stage2_3_regressions` | PASS | 8.575 | 335,496 | `16573d5347f1e30a` |
| stage6 | `stage6_1_active_memory` | PASS | 8.676 | 354,124 | `e7d9c72d13b52949` |
| stage6 | `stage6_1_hardening` | PASS | 41.336 | 335,652 | `243fe846cb517bfa` |
| stage6 | `stage6_2_continual_learning` | PASS | 23.218 | 357,368 | `fc9a3c2e81a708e5` |
| stage6 | `stage6_2_integrity_repair` | PASS | 19.652 | 351,940 | `89f21f0bc66969c5` |
| stage6_3 | `stage6_3_reasoning` | PASS | 9.219 | 357,360 | `7e744c1fb6390985` |
| stage6_3 | `stage6_3_1_hardening` | PASS | 12.781 | 374,228 | `c3068aa7e74cd6d9` |
| stage6_3_2 | `stage6_3_2_closed_loop` | PASS | 22.444 | 365,800 | `ed6d9f353ad4e524` |
| stage6_4 | `stage6_4_multihop_transfer` | PASS | 2.515 | 30,848 | `08f2488ca8e1a926` |
| stage6_4 | `stage6_4_1_structural_transfer` | PASS | 1.257 | 30,852 | `18f1358207fd6b7a` |
| scalar | `scalar_stage6_3_2_closed_loop` | PASS | 46.772 | 518,732 | `e598f97f152cece3` |
| scalar | `scalar_stage6_4_multihop_transfer` | PASS | 9.767 | 308,016 | `fdc3e3ed15278522` |
| scalar | `scalar_stage6_4_1_structural_transfer` | PASS | 9.679 | 340,412 | `509a54b0b348714b` |
| debug | `debug_stage6_4_multihop_transfer` | PASS | 31.381 | 523,860 | `9a2463ba57737bd8` |
| debug | `debug_stage6_4_1_structural_transfer` | PASS | 13.285 | 356,040 | `7d804279a13f4b80` |
| sanitize | `san_stage6_3_2_closed_loop` | PASS | 211.203 | 1,147,580 | `4007501291298b08` |
| sanitize | `san_stage6_4_multihop_transfer` | PASS | 33.326 | 828,020 | `2118facaa3cf18e8` |
| sanitize | `san_stage6_4_1_structural_transfer` | PASS | 27.915 | 823,348 | `1381edaadcf1882a` |

### Status Separation (`NOT_RUN_THIS_SNAPSHOT` & Historical Baseline Failures)
- **NOT_RUN_THIS_SNAPSHOT:** Remaining older scalar (`stage1`–`stage6_3_1`), older debug (`debug_stage1_math`, `debug_stage6_3_2_closed_loop`), older sanitizer (`stage1`–`stage6_3_1`), and separate single-sanitizer (`asan`/`ubsan`/`lsan`) shards were not re-executed on `c680fce8ca9bdc5c` (previous full passes remain in `verification_manifest.json` history under earlier fingerprints).
- **Historical baseline experiments (untouched, NOT claimed PASS):** `exp_stage11_audit`, `exp_reengineering_lab`, `exp_invention_lab`, `exp_gen12`.
- **Stage 6.4.1 Emergence Lab partial score (recorded honestly):** `E-8_cross_component_interaction` = `0.667` (`triad3_ok` failed across all 3 seeds); `E-3` & `E-5` = `E0`; `E-1`, `E-2`, `E-4`, `E-6` = `E1`.
- **Timeouts / crashes:** **0** across all 29 executed shards and standalone lab runs.

---

## 4. Reproducibility Commands

```bash
cd /app/applet/redqueen
make -j3 build/bin/test_stage6_4_1_structural_transfer build/bin/test_stage6_4_multihop_transfer \
  build/bin/stage6_4_1_emergence_lab build/bin/stage6_4_benchmark_suite
./build/bin/test_stage6_4_1_structural_transfer logs/stage6_4_1
./build/bin/test_stage6_4_multihop_transfer
./build/bin/stage6_4_1_emergence_lab logs/emergence_lab
./build/bin/stage6_4_benchmark_suite logs/stage6_4
python3 scripts/verify_runner.py --suite regression --rel-jobs 3
python3 scripts/verify_runner.py --suite scalar --rel-jobs 3 \
  --shards scalar_stage6_4_1_structural_transfer,scalar_stage6_4_multihop_transfer,scalar_stage6_3_2_closed_loop --resume
python3 scripts/verify_runner.py --suite debug --rel-jobs 3 \
  --shards debug_stage6_4_1_structural_transfer,debug_stage6_4_multihop_transfer --resume
python3 scripts/verify_runner.py --suite sanitize --san-jobs 2 \
  --shards san_stage6_4_1_structural_transfer,san_stage6_4_multihop_transfer,san_stage6_3_2_closed_loop --resume
```
