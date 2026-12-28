# Stage 6.3.2.3 — Cross-Configuration Reproducibility & Determinism Report

**Status:** COMPLETE / PASS (`6/6` summary checks pass)  
**Harness:** `python3 scripts/verify_reproducibility.py`  
**Artifact:** `logs/stage6_3_2_hardening/reproducibility_results.json`  
**Source Fingerprints:** `7e950ecc362b7e93` (`reproducibility_results.json` run) -> `9a54545636b04bbf` (canonical with `verify_reproducibility.py`)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`-std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`)  
**`README.md` SHA-256 (Unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Repeated Execution & Cross-Mode Parity (`test_stage6_3_2_closed_loop`, 22/22 PASS)

Repeated back-to-back runs were executed in three distinct compiler/ISA configurations (`-O2 -mavx2`, `-O2 -mno-avx2`, and `-O0 -g3`), comparing full stdout SHA-256 hashes and all 6 primary closed-loop numeric metrics:

| Build Mode | Build Fingerprint | Binary Path & SHA-256 (prefix) | Run 1 (s) | Run 2 (s) | Stdout SHA-256 | Bitwise Same-Mode | Bitwise Cross-Mode vs AVX2 |
|---|---|---|---:|---:|---|---|---|
| Release AVX2 (`-O2 -mavx2`) | `72b187514315` | `build/bin/test_stage6_3_2_closed_loop` (`64582d530cc1...`) | `14.0318` | `13.8350` | `8740490ef3f4e43b...bf27dc9` | **True** | Baseline |
| Scalar (`-O2 -mno-avx2`) | `81f58f09ff69` | `build/scalar/bin/test_stage6_3_2_closed_loop` (`b80b8ca88879...`) | `16.7633` | `16.5002` | `8740490ef3f4e43b...bf27dc9` | **True** | **True (`abs_diff = 0.0`)** |
| Debug (`-O0 -g3 -mavx2`) | `20b8084a50ca` | `build/debug_avx2/bin/test_stage6_3_2_closed_loop` (`8cdbcff82f21...`) | `77.8074` | `75.7324` | `8740490ef3f4e43b...bf27dc9` | **True** | **True (`abs_diff = 0.0`)** |

### Exact Bitwise-Identical Closed-Loop Metrics Across AVX2, Scalar, and Debug

| Metric | Release AVX2 | Scalar `-mno-avx2` | Debug `-O0 -g3` | Max Abs Diff |
|---|---:|---:|---:|---:|
| `cl01_reason_mse_sum` | `0.331072` | `0.331072` | `0.331072` | `0.0` |
| `cl01_baseline_mse_sum` | `0.390627` | `0.390627` | `0.390627` | `0.0` |
| `cl01_max_pred_delta_l2` | `0.589311` | `0.589311` | `0.589311` | `0.0` |
| `cl01_max_gain_delta_l2` | `0.103446` | `0.103446` | `0.103446` | `0.0` |
| `cl04_shift_mse` | `0.567119` | `0.567119` | `0.567119` | `0.0` |
| `cl04_adapted_mse` | `0.185756` | `0.185756` | `0.185756` | `0.0` |

`-ffp-contract=off` prevented FMA contraction divergence between AVX2 and Scalar/Debug codegen, preserving strict bitwise parity (`8740490ef3f4e43bc8ea32b9599d9a8df0d80564d7d440714e1ba1cb4bf27dc9`).

## 2. Same-Seed 12-Arm Causal Ablation Determinism

- **Command:** `./build/bin/stage6_3_2_causal_ablation --seed 632201` (executed twice back-to-back across all `12` arms).
- **Result:** SHA-256 across all `27` cognitive, predictive, uncertainty, hypothesis, and tracked-memory fields per arm matched identically (`5c445e7263b92ff9650334958a1972942e57e84ccab506642e407f4475dd6a59` on Run 1 and Run 2).
- **OS Variance Excluded Explicitly:** Only wall `runtime_ms` and kernel-reported `os_rss_kb_end` (~`9,336 KB` vs ~`8,704 KB` depending on OS page allocation) vary non-deterministically between processes; both fields are isolated rather than masked.

## 3. Clean Rebuild Binary Bit-Identity & Real Timeout Recovery

- **Binary Reproducibility (`build/bin/test_stage1_math`)**: Cleaning and recompiling produced the exact same ELF SHA-256 (`68061cbced9c9ca46f8bfb5e2193af1dcc31f1cf08649411e41d608e461d33b3`).
- **Live Shard Timeout Recovery (`stage6_1_hardening`)**: Attempt 1 (`TIMEOUT`, `rc=124`, `3.0249s`) -> Attempt 2 (`--resume`, `prior_status_TIMEOUT`, `TIMEOUT`) -> Attempt 3 (`--resume` restored timeout, `PASS`, `30.9926s`, `history_len=3`).

## 4. Known Limitations

- Binary identity was verified on `test_stage1_math`; larger debug/relocatable artifacts with absolute paths or timestamps if added later would require `-fdebug-prefix-map` if cross-host binary identity were required.
- OS wall time (`runtime_ms`) and OS VmRSS (`os_rss_kb_end`) are inherently non-deterministic across process invocations.
