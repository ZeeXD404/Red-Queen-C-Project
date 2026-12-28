# Stage 6.3.2.3 — Sanitizer Verification Report (Combined, ASan, UBSan, LSan)

**Status:** COMPLETE / PASS (`36 / 36` sanitizer shard runs across 4 distinct sanitizer configurations, **zero** memory/UB/leak errors)  
**Source Fingerprint:** `7e950ecc362b7e93a25850f98e367363789b53b8c340f887d8a65616def3a1f8` (`7e950ecc362b7e93`)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`Linux-x86_64`)  
**Runner:** `scripts/verify_runner.py` v2.0.0 (`--san-jobs 2`)  
**`README.md` SHA-256 (Unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Sanitizer Suite Matrix Overview

| Suite | Build Config Fingerprint | Compiler Flags (`-Iinclude`) | Result | Total Build (s) | Total Run (s) | Total Wall Sum (s) | Peak RSS (KB) | Manifest Path |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Combined `ASan+UBSan+LSan`** | `e8081c18b203` | `-std=c++20 -O1 -g1 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address,undefined -fno-omit-frame-pointer` | **9/9 PASS** | `459.73` | `447.94` | `907.67` | `1,252,948` | `logs/stage6_3_2_hardening/manifest_sanitize.json` |
| **ASan-only** (`detect_leaks=0`) | `4deffb759848` | `-std=c++20 -O1 -g1 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address -fno-omit-frame-pointer` | **9/9 PASS** | `165.46` | `260.58` | `426.05` | `1,068,828` | `logs/stage6_3_2_hardening/manifest_asan.json` |
| **UBSan-only** | `1a33c31f8ae1` | `-std=c++20 -O1 -g1 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=undefined -fno-omit-frame-pointer` | **9/9 PASS** | `356.75` | `264.48` | `621.23` | `846,000` | `logs/stage6_3_2_hardening/manifest_ubsan.json` |
| **LSan-only** (`-fsanitize=leak`) | `13ecf7b2502c` | `-std=c++20 -O1 -g1 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=leak -fno-omit-frame-pointer` | **9/9 PASS** | `102.69` | `86.64` | `189.33` | `485,276` | `logs/stage6_3_2_hardening/manifest_lsan.json` |

## 2. Per-Shard Execution Breakdown

| Shard Base (`9` Core & Stage 6 Shards) | Combined `ASan+UBSan+LSan` (`b / r / RSS`) | `ASan-only` (`b / r / RSS`) | `UBSan-only` (`b / r / RSS`) | `LSan-only` (`b / r / RSS`) | Exit Code |
|---|---|---|---|---|---:|
| `stage1_reliability` | `259.49s / 0.18s / 1066728KB` | `93.86s / 0.09s / 594640KB` | `190.13s / 0.06s / 846000KB` | `52.24s / 0.06s / 485276KB` | `0` |
| `v2_adaptive` | `14.70s / 27.93s / 1252948KB` | `6.38s / 14.70s / 1068828KB` | `11.57s / 12.80s / 353064KB` | `4.65s / 5.88s / 265712KB` | `0` |
| `stage6_1_active_memory` | `22.68s / 3.70s / 476852KB` | `9.16s / 0.55s / 379044KB` | `18.74s / 1.23s / 427100KB` | `6.25s / 0.25s / 332828KB` | `0` |
| `stage6_1_hardening` | `17.23s / 201.41s / 1178464KB` | `0.13s / 127.66s / 925236KB` | `13.29s / 114.85s / 388844KB` | `5.32s / 38.68s / 311732KB` | `0` |
| `stage6_2_continual_learning` | `26.43s / 81.47s / 966656KB` | `10.47s / 39.16s / 797196KB` | `21.94s / 50.10s / 438512KB` | `6.58s / 15.63s / 346476KB` | `0` |
| `stage6_2_integrity_repair` | `33.10s / 66.05s / 842104KB` | `10.34s / 32.00s / 716032KB` | `21.69s / 42.27s / 429616KB` | `6.30s / 11.96s / 340976KB` | `0` |
| `stage6_3_reasoning` | `30.20s / 1.47s / 544460KB` | `11.38s / 0.19s / 380744KB` | `26.30s / 0.43s / 440588KB` | `6.54s / 0.09s / 353792KB` | `0` |
| `stage6_3_1_hardening` | `38.05s / 1.90s / 604096KB` | `15.83s / 0.40s / 469208KB` | `35.50s / 0.62s / 565084KB` | `9.60s / 0.15s / 367000KB` | `0` |
| `stage6_3_2_closed_loop` | `17.84s / 63.83s / 941224KB` | `7.92s / 45.83s / 840384KB` | `17.58s / 42.13s / 393916KB` | `5.21s / 13.93s / 319224KB` | `0` |

*(Log directories: `logs/stage6_3_2_hardening/logs_sanitize/`, `logs/stage6_3_2_hardening/logs_asan/`, `logs/stage6_3_2_hardening/logs_ubsan/`, `logs/stage6_3_2_hardening/logs_lsan/`.)*

## 3. Observations & Known Limitations

- Standalone `-fsanitize=leak` (`lsan`) compiled and ran natively on Debian `g++ 12.2.0` (`189.33s` total, peak `485,276 KB`), confirming zero leaks without ASan overhead.
- Combined `ASan+UBSan+LSan` compile (`san_stage1_reliability`: `259.49s` build, `1,066,728 KB` RSS) and `san_stage6_1_hardening` runtime (`201.41s`) explain why unthrottled parallel sanitizer runs previously hit timeouts; sequential suite runs with `--san-jobs 2` complete cleanly.
- Experiment binaries (`exp_*`) were run under Release AVX2 (`manifest_experiments.json`) rather than sanitizers.
