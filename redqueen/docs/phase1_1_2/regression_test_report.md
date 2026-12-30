# Phase 1.1.2 — Regression Test Report

Executed in Release AVX2 (`-O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`):
- `test_phase1_1_2_safety`: **PASS** (`55 passed, 0 failed`, log: `logs/phase1_1_2/safety_test_results.json`)
- `test_phase1_mkb`: **PASS** (all Phase 1 / 1.1 suites passed)
- `test_phase0_p0_closure`: **PASS** (`30 passed, 0 failed`)
- `phase0_validation_lab` (run in `/tmp` cwd to preserve historical `logs/phase0/`): **PASS** (`[P0.4 Parametric-Only CL] Selective ret=0.684499 fgt=0.163405`, log: `logs/phase1_1_2/phase0_lab_off_check.txt`)

Full global regression + debug + scalar + sanitizer matrix is scheduled after Phase 1.1.5 completion.
