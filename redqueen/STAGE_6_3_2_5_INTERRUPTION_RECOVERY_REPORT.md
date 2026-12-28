# Stage 6.3.2.5 — Interruption & Recovery Report

## 1. Root Cause Fixed
In the prior harness (`scripts/test_runner_recovery.py`), scenario `05_resume_after_interruption` used a blind `time.sleep(0.8)` delay before sending `SIGTERM`. Under varying CPU load, `SIGTERM` could land either before signal handlers/manifest initialization or after the shard had already exited.

## 2. Deterministic Handshake Implementation
- Updated `scripts/verify_runner.py` (`RUNNER_VERSION = "2.1.0"`):
  - Added `--ready-file <path>` supporting atomic line-flushed + `os.fsync()` state markers:
    - `handlers_installed`
    - `manifest_initialized`
    - `entering_shard:<name>`
    - `child_started:<pid>:<pgid>`
    - `shard_recorded:<name>:<status>`
  - Added initial atomic manifest save right after initialization and widened `KeyboardInterrupt` protection around shard setup/execution so `SIGINT`/`SIGTERM` at any point records `"INTERRUPTED"` cleanly with partial logs preserved and child process groups terminated (`os.killpg`).
- Updated `scripts/test_runner_recovery.py`:
  - Replaced `time.sleep(0.8)` with bounded polling (`wait_for_marker()`) and OS process/group liveness checking (`is_pid_or_pgid_alive()`).
  - Split scenario `05` into two deterministic interruption windows:
    1. `05a_resume_after_early_interruption`: interrupts right after `handlers_installed` + `manifest_initialized` (before active shard child execution), verifies clean manifest preservation and `--resume` -> `PASS`.
    2. `05b_resume_after_active_interruption`: interrupts mid-execution after `entering_shard:slow_shard` + `child_started:<pid>:<pgid>` while prior `fast_shard` already finished `PASS`; asserts `i1_rc=143`, `i1_status=INTERRUPTED`, `prior_shard_kept_pass=true`, `orphan_process_alive=false`, `partial_log_preserved=true`, and `--resume` transitions `slow_shard` to `PASS` (`prior_status_INTERRUPTED`).

## 3. Verification Results (`logs/stage6_3_2_5/runner_recovery_results_6_3_2_5.json`)
Executed `python3 redqueen/scripts/test_runner_recovery.py`:
- **Total Scenarios**: `13/13 PASS` (`0 failed`)
- Scenarios verified: `01_first_run`, `02_resume_after_pass`, `03_resume_after_fail`, `04_resume_after_timeout`, `05a_resume_after_early_interruption`, `05b_resume_after_active_interruption`, `06_resume_after_source_change`, `07_resume_after_flag_change`, `08_resume_after_compiler_version_change`, `09_resume_after_command_change`, `10_resume_after_runner_change`, `11_binary_hash_mismatch_invalidates_pass`, `12_corrupted_manifest_recovery`.
