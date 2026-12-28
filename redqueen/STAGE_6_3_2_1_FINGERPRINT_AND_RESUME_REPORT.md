# Stage 6.3.2.1 — Fingerprint Invalidation & Safe Resume Report

**Status:** COMPLETE / PASS (`12/12` sandbox recovery scenarios + live `stage6_1_hardening` timeout recovery + cross-fingerprint invalidation)  
**Runner Version:** `2.0.0` (`scripts/verify_runner.py`)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`Linux-x86_64`)  
**Source Fingerprints Observed:**  
- Sandbox baseline: `96c20487953bbb1d` -> mutated `2c8c387941424345`  
- Hardening execution (`78` files): `7e950ecc362b7e93a25850f98e367363789b53b8c340f887d8a65616def3a1f8` (`7e950ecc362b7e93`)  
- Final canonical (`79` files): `9a54545636b04bbf706113863668083ad485203099b7da94bad69ae16560d496` (`9a54545636b04bbf`)  
**`README.md` SHA-256 (Unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Recovery Harness Results (`scripts/test_runner_recovery.py`)

Command: `python3 scripts/test_runner_recovery.py` (executed inside isolated temporary workspace sandboxes)  
Output Artifact: `logs/stage6_3_2_hardening/runner_recovery_results.json`  
Overall Result: **12 / 12 PASS**, exit code `0`.

| # | Scenario | Action & Fault Injected | Measured Outcome | Exit Code | Resume Reason Recorded |
|---:|---|---|---|---:|---|
| 1 | `01_first_run` | Fresh shard execution | `status=PASS`, `attempt=1`, `src_fp=96c20487953bbb1d`, `build_fp=dcea72f17690cb35`, `exec_fp=4b1b2e5349b4430f` | `0` | `none` / fresh |
| 2 | `02_resume_after_pass` | Re-run `--resume` unchanged | `skipped=True`, `attempt=1` (unchanged) | `0` | reused valid PASS |
| 3 | `03_resume_after_fail` | Run failing shard, then `--resume` | `rc1=1`, `rc2=1`, `status=FAIL`, `attempt=2` (did not skip) | `1` / `1` | `prior_status_FAIL` |
| 4 | `04_resume_after_timeout` | 3s forced timeout (`t1=3.0253s`), retry timeout (`t2`), relax timeout (`t3=5.0273s`) | `TIMEOUT` -> `TIMEOUT` -> `PASS`, `attempts=[1, 2, 3]` | `124`/`124`/`0` | `prior_status_TIMEOUT` |
| 5 | `05_resume_after_interruption` | Send `SIGTERM` mid-flight, then `--resume` | `i1_rc=143`, `i1_status=INTERRUPTED`, `manifest_intact=True`, `i2_status=PASS` | `143` / `0` | `prior_status_INTERRUPTED` |
| 6 | `06_resume_after_source_change` | Modify source file (`src_fp`: `96c20487953bbb1d` -> `2c8c387941424345`) | Forced rerun despite prior PASS, `attempt=2` | `0` | `source_fingerprint_changed` |
| 7 | `07_resume_after_flag_change` | Change compiler flag (`build_fp`: `dcea72f17690cb35` -> `0c07257ba6518877`) | Forced rerun, `attempt=3` | `0` | `build_fingerprint_changed` |
| 8 | `08_resume_after_compiler_version_change` | Swap compiler version string (`g++ (MockTest) 12.2.0` -> `13.1.0`) | Forced rerun via `build_fp` change | `0` | `build_fingerprint_changed` |
| 9 | `09_resume_after_command_change` | Modify test CLI/command (`exec_fp`: `4b1b2e5349b4430f` -> `89b459ae827c7e0f`) | Forced rerun, `attempt=5` | `0` | `execution_fingerprint_changed` |
| 10 | `10_resume_after_runner_change` | Bump `RUNNER_VERSION` (`2.0.0` -> `2.0.1-test`) | Forced rerun | `0` | `runner_version_changed` |
| 11 | `11_binary_hash_mismatch_invalidates_pass` | Tamper/replace compiled binary after PASS | Forced rerun, `attempt=7` | `0` | `binary_hash_mismatch` |
| 12 | `12_corrupted_manifest_recovery` | Truncate/corrupt manifest JSON on disk, then run | Corrupt file quarantined (`backups=1`), fresh valid manifest rebuilt, `status=PASS` | `0` | `corrupt_manifest_recovered` |

## 2. Live Repository Fingerprint & Real-Shard Recovery Verification

1. **Real Source Fingerprint Transition**:
   - Before adding `scripts/verify_reproducibility.py`, all suite manifests (`manifest_regression.json`, `manifest_scalar.json`, `manifest_debug.json`, `manifest_sanitize.json`, `manifest_asan.json`, `manifest_ubsan.json`, `manifest_lsan.json`, `manifest_experiments.json`) recorded `source_fingerprint = 7e950ecc362b7e93a25850f98e367363789b53b8c340f887d8a65616def3a1f8`.
   - After adding `scripts/verify_reproducibility.py` (with zero C++ or `Makefile` edits), running `python3 scripts/verify_runner.py --suite regression` updated `logs/verification_manifest.json` cleanly to `source_fingerprint = 9a54545636b04bbf706113863668083ad485203099b7da94bad69ae16560d496`, invalidating and re-verifying all `19/19` regression shards under `bfp=72b187514315`.
2. **Real Shard Forced Timeout Recovery (`stage6_1_hardening`)** (recorded in `logs/stage6_3_2_hardening/reproducibility_results.json`):
   - **Attempt 1**: Forced 1s run timeout -> `status=TIMEOUT`, `exit_code=124`, `duration=3.0249s` (includes pre-build + process-group kill).
   - **Attempt 2 (`--resume` while timeout still too short)**: Refused skip with `resume_reason=prior_status_TIMEOUT`, ended `TIMEOUT`.
   - **Attempt 3 (`--resume` with restored timeout)**: Refused skip with `resume_reason=prior_status_TIMEOUT`, completed `status=PASS`, `exit_code=0`, `duration=30.9926s`, `history_len=3`.

## 3. Known Limitations

- Sandbox Scenario 8 (`08_resume_after_compiler_version_change`) used a mock `g++` wrapper outputting `g++ (MockTest) 13.1.0` because only `g++ 12.2.0` is installed in this environment; all other 11 recovery tests and the live `stage6_1_hardening` recovery executed real toolchain/runtime behavior.
