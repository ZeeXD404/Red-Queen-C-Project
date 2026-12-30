# Phase 1.1.5 — Global Regression Verification Report

All tests compiled cleanly with `-std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror` and executed against the final Phase 1.1.5 source tree:

| Suite | Result | Notes |
|---|---|---|
| `test_stage1_math` | `EXIT=0` | `PASS` |
| `test_stage6_1_active_memory` | `30/30` | `PASS` |
| `test_stage6_1_hardening` (AVX2/Scalar/ASan) | `24/24` | `PASS` (`251,120 / 262,144 B`) |
| `test_stage6_2_continual_learning` | `16/16` | `PASS` |
| `test_stage6_2_integrity_repair` | `37/40` | 3 cwd-relative path assertions (`BA-1`, `BA-9`, `BA-10`) when executed from `/tmp`; zero memory/cognitive failures |
| `test_stage6_3_reasoning` | `18/18` | `PASS` |
| `test_stage6_3_1_hardening` | `69/69` | `PASS` |
| `test_stage6_3_2_closed_loop` | `28/28` | `PASS` |
| `test_stage6_4_multihop_transfer` | `18/18` | `PASS` |
| `test_stage6_4_1_structural_transfer` | `10/10` | `PASS` |
| `test_stage6_4_2_causal_validation` | `7/7` | `PASS` |
| `test_stage6_4_2_1_validity` | `6/6` | `PASS` |
| `test_stage6_5_validation` | `10/10` | `PASS` |
| `test_phase0_p0_closure` (AVX2/ASan) | `30/30` | `PASS` |
| `phase0_validation_lab` | `EXIT=0` | `Selective ret=0.684499 fgt=0.163405` (exact 6-digit Phase 0 match) |
| `test_phase1_mkb` (AVX2/ASan/UBSan/LSan) | `PASS` | `ALL PASSED` |
| `test_phase1_1_2_safety` (AVX2/ASan/UBSan/LSan) | `55/55` | `PASS` |
| `phase1_1_3_integration_lab` | `EXIT=0` | `Arm D flow=3/3 blk=3/3 mh=3/3` |
| `phase1_1_4_discovery_lab` | `EXIT=0` | `C1=1.0 C2=1.0 recall=1.0 shift=YES FDR=0.0000` |
| `phase1_1_5_backend_parity_lab` | `EXIT=0` | Bitwise exact across AVX2, Scalar, Debug |
