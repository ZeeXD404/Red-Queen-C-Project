# Stage 6.3.2.1 — Verification Runner & Build System Audit

**Status:** COMPLETE / PASS  
**Runner Version:** `2.0.0` (`MANIFEST_SCHEMA_VERSION = 2`)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`Linux-x86_64`)  
**Canonical Source Fingerprint (`79` files):** `9a54545636b04bbf706113863668083ad485203099b7da94bad69ae16560d496` (`9a54545636b04bbf`)  
**Primary Execution Source Fingerprint (`78` files, pre-`verify_reproducibility.py`):** `7e950ecc362b7e93a25850f98e367363789b53b8c340f887d8a65616def3a1f8` (`7e950ecc362b7e93`)  
**Release AVX2 Build Configuration Fingerprint:** `72b187514315...` (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`)  
**`README.md` SHA-256 (Unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Purpose & Audit Scope

This report audits the verification infrastructure (`scripts/verify_runner.py`, `Makefile`, shard definitions, build configuration isolation, manifest persistence, timeout handling, and resume safety) following the Stage 6.3.2 independent audit.

## 2. Weaknesses Identified in the Prior Verification Infrastructure

1. **Under-specified source & build fingerprinting**: Earlier manifests lacked full isolation between source changes, compiler/flag changes, and test command/seed/parameter changes, creating risk of stale `PASS` reuse.
2. **Unsafe or partial `--resume` semantics**: Prior checks did not jointly enforce all 5 validity conditions (`status == PASS`, `runner_version`, 3 independent fingerprints, `binary_sha256`, and log integrity sentinel `[exit=0 `).
3. **Build directory collisions & stamp ambiguity**: Object directories across Release/Scalar/Debug/Sanitizer configurations risked cross-configuration pollution or missed rebuilds when compiler flags or compiler versions changed; GNU Make also removed intermediate test `.o` files on pattern rules, triggering spurious recompilation on no-op builds (`6.582s`, `1` TU).
4. **Timeout process leaks & non-atomic manifest writes**: Child subprocesses could outlive parent timeouts without process-group termination, and partial writes during interruption could corrupt manifest JSON.

## 3. Implemented Repairs (`scripts/verify_runner.py` v2.0.0 & `Makefile`)

### 3.1 Three Independent Deterministic SHA-256 Fingerprints
1. **Source Fingerprint**: Hashes all verification-relevant files deterministically across `include/`, `src/`, `tests/`, `experiments/`, `scripts/`, `config/`, `configs/`, `Makefile`, and root source/config extensions (excluding `logs/`, `build/`, `__pycache__/`, and `.md` reports). Note: adding `scripts/verify_reproducibility.py` deterministically transitioned `source_fingerprint` from `7e950ecc362b7e93` (78 files) to `9a54545636b04bbf` (79 files).
2. **Build Configuration Fingerprint**: Hashes `compiler_executable`, `compiler_version`, `compiler_target`, `compiler_flags`, `linker_flags`, `build_type`, `architecture` (`Linux-x86_64`), `simd_mode`, `sanitizer_config`, tool dependencies (`make`, `ld`, `python`), and relevant sanitizer/toolchain environment variables (`ASAN_OPTIONS`, `LSAN_OPTIONS`, `UBSAN_OPTIONS`).
3. **Execution Fingerprint**: Hashes `test_id`, `suite`, `command`, `post_command`, `seed`, `dataset_identity`, explicit test parameters, `timeout_config`, and `runner_version`.

### 3.2 Strict Safe `--resume` Policy
`verify_runner.py` v2.0.0 reuses a previous shard result **only** if all of the following hold simultaneously:
- `status == "PASS"` (`FAIL`, `TIMEOUT`, `INTERRUPTED`, `BLOCKED`, `SKIPPED` are never treated as `PASS` and trigger rerun with explicit `resume_reason`).
- `runner_version == "2.0.0"` and schema contains all 22 required fields (`schema_version == 2`).
- `source_fingerprint`, `build_fingerprint`, and `execution_fingerprint` all match current computed values.
- `binary_sha256` matches the current compiled binary on disk.
- Referenced `log_path` exists and contains the completion sentinel `[exit=0 `.

### 3.3 Crash-Safe Atomic Manifests & Process-Group Timeout Control
- Manifest updates write via `tempfile.mkstemp` + `flush()` + `os.fsync()` + `os.replace()` + parent directory `fsync()`.
- Full execution `history` array is preserved per shard (`attempt_number` monotonically increments).
- Corrupt manifests are quarantined to `*.corrupt.<timestamp>.json` before recovery without crashing the runner.
- Subprocesses spawn with `start_new_session=True`; on timeout or `SIGINT`/`SIGTERM`, the runner kills the entire process group via `os.killpg` and records `wait4` resource stats (`ru_utime`, `ru_stime`, `ru_maxrss`).

### 3.4 Isolated Multi-Configuration `Makefile`
- Separate object and binary trees per build mode:
  - Release AVX2 (`bfp=72b187514315`): `build/rel_avx2/obj`, `build/bin`
  - Scalar `-mno-avx2` (`bfp=81f58f09ff69`): `build/scalar/obj`, `build/scalar/bin`
  - Debug `-O0 -g3` (`bfp=20b8084a50ca`): `build/debug_avx2/obj`, `build/debug_avx2/bin`
  - Combined ASan+UBSan+LSan (`bfp=e8081c18b203`): `build/san_avx2`
  - ASan-only (`bfp=4deffb759848`): `build/asan_avx2`
  - UBSan-only (`bfp=1a33c31f8ae1`): `build/ubsan_avx2`
  - LSan-only (`bfp=13ecf7b2502c`): `build/lsan_avx2`
- `.flags` stamp files embed `$(CXX)|$(CXX_VERSION)|$(BASE_CXXFLAGS)|$(LDFLAGS)`.
- `.d` dependency tracking added for `tests/` and `experiments/`; `.SECONDARY:` added at `redqueen/Makefile:232` to eliminate intermediate `.o` deletion.

## 4. Verification Results & Artifacts

| Check / Suite | Command | Result | Exit Code | Manifest / Evidence |
|---|---|---|---:|---|
| Runner Recovery Suite | `python3 scripts/test_runner_recovery.py` | **12/12 PASS** | `0` | `logs/stage6_3_2_hardening/runner_recovery_results.json` |
| Incremental Build Profiler | `python3 scripts/profile_build_system.py` | Clean `46.70s`; `.SECONDARY:` no-op `0.1128s` (`0` TUs) | `0` | `logs/stage6_3_2_hardening/build_profile_results.json` |
| Release Regression (`fp=9a54545636b04bbf`) | `python3 scripts/verify_runner.py --suite regression --resume` | **19/19 PASS** | `0` | `logs/verification_manifest.json` |
| Release Regression (`fp=7e950ecc362b7e93`) | `python3 scripts/verify_runner.py --suite regression --manifest logs/stage6_3_2_hardening/manifest_regression.json` | **19/19 PASS** | `0` | `logs/stage6_3_2_hardening/manifest_regression.json` |

## 5. Known Limitations

- The runner tracks per-shard timeouts (`--timeout` / shard defaults) and child process groups via `wait4`, whereas outer container RPC calls enforce a ~6-minute stream limit; very long sanitizer suites (`manifest_sanitize.json` total `907.67s`, `manifest_ubsan.json` total `621.23s`) must be executed sequentially or with `--san-jobs 2` + `--resume` to avoid outer tool timeouts.
- Source fingerprinting intentionally excludes `logs/`, `build/`, and `.md` files so writing audit reports does not invalidate compiled binary verification results.
