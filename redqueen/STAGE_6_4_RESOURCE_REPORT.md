# Stage 6.4 Resource & Build Audit Report

## Benchmark & Search Resource Bounds
From `logs/stage6_4/stage6_4_resource_audit.json`:
- Total benchmark arms evaluated: `9`
- Scenarios per arm: `15` (`5` deterministic seeds per arm = `675` scenario evaluations total)
- Total benchmark wall time across all 9 arms x 5 seeds: `49,339.02 ms` (`~1.09 s` per full 15-scenario seed)
- Maximum nodes expanded in a single multi-hop query: `14` (budget cap: `48`)
- Cycle & canonical deduplication bounded all searches strictly below `max_expansions`.

## Verification Runner Memory & Runtime Measurements (`fp = dcd0834aa7269a8a`)
From `logs/verification_manifest.json` (`verify_runner.py` v2.1.0, `87` tracked files):
- `stage6_4_multihop_transfer` (Release AVX2 `-O2`): total `9.14 s` (run `2.4 s`), peak RSS `305,032 KB`, binary SHA-256 prefix `a333b44fcf06b647`.
- `scalar_stage6_4_multihop_transfer` (Scalar `-mno-avx2`): total `8.94 s` (run `3.0 s`), peak RSS `302,136 KB`, binary SHA-256 prefix `8b032938009efb96`.
- `debug_stage6_4_multihop_transfer` (Debug `-O0 -g`): total `18.88 s` (run `13.2 s`), peak RSS `339,160 KB`, binary SHA-256 prefix `2a6b56c2c41908b5`.
- `san_stage6_4_multihop_transfer` (ASan + UBSan + LSan): total `176.73 s` (cold compile `161.4 s` + run `15.3 s`), peak RSS `821,000 KB`, binary SHA-256 prefix `001213a01984cd82`.

Note on Sanitizer Build Parallelism: compiling all 20 ASan+UBSan translation units with `-j1` hit the 300s single-shard build timeout during `san_stage1_reliability`, and `--san-jobs 3` induced excessive container I/O pressure; building & running sanitizer shards with `--san-jobs 2` completed all `10/10` sanitizer shards cleanly with `0` errors and `0` leaks.
