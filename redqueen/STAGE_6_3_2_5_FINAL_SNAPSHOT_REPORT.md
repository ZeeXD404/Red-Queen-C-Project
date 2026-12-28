# Stage 6.3.2.5 — Final Snapshot Report

## 1. Snapshot Identity
- **Repository Root**: `/app/applet/redqueen`
- **README.md SHA-256**: `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (unchanged)
- **Verification Runner Version**: `2.1.0` (`scripts/verify_runner.py`)
- **Active Source Fingerprint (`source_fingerprint`)**: `b928841dd81f58e0517ac61bb907fbb45a9802db3600c33f3191fb69ed3d5c3a` (short: `b928841dd81f58e0`, `79` tracked source/header/test/script/config files)
- **Historical Baseline Preserved**: Previous snapshot `7e950ecc362b7e93a25850f98e367363789b53b8c340f887d8a65616def3a1f8` (`logs/stage6_3_2_hardening/`) was not mutated or overwritten.
- **Compiler**: `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`/usr/bin/g++`, `Linux-x86_64`)
- **Dependencies**: `GNU Make 4.3`, `GNU ld (GNU Binutils for Debian) 2.40`, `Python 3.11.2`

## 2. Build & Execution Fingerprints on Exact Snapshot
- **Release AVX2 (`build_fingerprint`)**: `72b187514315e8733bfb3b9d3c0d38488f201e098babcf961f4bf2b93f7ce6ae`
  - Flags: `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`
- **Debug AVX2 (`build_fingerprint`)**: `20b8084a50ca51381e8d149ec48f5f67e47a9071ed24fda66302e6ddbb67e5de`
  - Flags: `-std=c++20 -O0 -g3 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude -DRQ_BUILD_DEBUG=1`
- **Scalar (`build_fingerprint`)**: `81f58f09ff6969d8733a56773332e13fe69f6fbc94bc7d667b64f74ae1923a58`
  - Flags: `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude`
- **Sanitize ASan+UBSan+LSan (`build_fingerprint`)**: `e8081c18b2033d8fb8e596e021b217a806e303f0adbc424f3fd690077c763c10`
  - Flags: `-std=c++20 -O1 -g1 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude`

## 3. Closure Verification Matrix (`logs/stage6_3_2_5/manifest_closure.json`)
All 9 closure shards executed on the identical `b928841dd81f58e0517ac61bb907fbb45a9802db3600c33f3191fb69ed3d5c3a` snapshot:

| Shard | Status | Build (s) | Run (s) | Peak RSS (KB) | Execution Fingerprint | Binary SHA-256 (prefix) |
|---|---|---:|---:|---:|---|---|
| `unit_stage1_math` | PASS | 2.8246 | 0.0940 | 184740 | `2dfc00c31c4d4d25...` | `68061cbced9c9ca4...` |
| `unit_diagnostics` | PASS | 7.7569 | 9.6026 | 349364 | `1e9ce05c5f7fd1ce...` | `0d40e51ac402397d...` |
| `stage6_2_integrity_repair` | PASS | 8.7030 | 10.5955 | 346272 | `67344a092a7af3a3...` | `1bb42fccc57ffb3c...` |
| `stage6_3_reasoning` | PASS | 9.3178 | 0.0629 | 355764 | `63d280fa6613d0ad...` | `142a9dca29959c21...` |
| `stage6_3_1_hardening` | PASS | 12.3088 | 0.1239 | 370596 | `c1f17b2caa8c269b...` | `54a8b5f15a2e90f0...` |
| `stage6_3_2_closed_loop` | PASS | 0.1236 | 14.2570 | 28192 | `1eafbe5cbe00c15b...` | `f5feb1c817441f9e...` |
| `debug_stage6_3_2_closed_loop` | PASS | 14.9644 | 79.6751 | 492300 | `e8fee1034868f009...` | `53f48394bdd18a2c...` |
| `scalar_stage6_3_2_closed_loop` | PASS | 25.6883 | 17.6550 | 510344 | `39b32d1b14294eab...` | `0c3ce9943e0818ce...` |
| `san_stage6_3_2_closed_loop` | PASS | 0.1261 | 80.2767 | 940332 | `e79df5e80ae0420d...` | `a67597b22eb1c648...` |

## 4. Artifact Inventory
- `logs/stage6_3_2_5/manifest_closure.json`
- `logs/stage6_3_2_5/logs/*.attempt1.log`
- `logs/stage6_3_2_5/runner_recovery_results_6_3_2_5.json`
- `logs/stage6_3_2_5/build_profile_results_6_3_2_5.json`
- `logs/stage6_3_2_5/trace_resource_audit_6_3_2_5.json`
