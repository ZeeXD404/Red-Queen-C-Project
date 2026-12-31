# Phase 1.1.6 Memory Stability & Post-Warmup Plateau Report (C2)

**Raw Artifacts:**
- `redqueen/logs/phase1_1_6/c2_memory_stability.json`
- `redqueen/logs/phase1_1_6/sanitizers.txt`

## Measurement Scopes
To avoid conflating distinct allocators or warm-up phases, Phase 1.1.6 reports four independent memory metrics across `t = 0` (init), `0 -> 1k` (warmup), `1k -> 2.5k -> 5k` (post-warmup fill), and `5k -> 10k` (long plateau):
1. **`MemoryTracker` (`aligned`)**: Tracks `AlignedBuffer` allocations only (excludes STL heap).
2. **`glibc mallinfo2` (`uordblks` / `fordblks`)**: Tracks active/free glibc heap blocks (note: under ASan's custom allocator, `mallinfo2` returns `0` — documented explicitly).
3. **OS `VmRSS` (`vmrss_kb`)**: Resident process memory from `/proc/self/status` (includes ASan shadow memory during sanitizer runs).
4. **Logical container counts + `compute_stats().estimated_ram_bytes`**: `concepts`, `experiences`, `relations`, `mkb_ram_bytes`, `vsa_facts`, `dam_patterns`, `cl_bank`, `mech_recs`, `hyp_count`, `dyn_objs`.

## Root Cause Identified & Fixed
Before the Stage 7 fix, `MkbConceptStore::compact_experiences(256)` was called only inside `consolidate_memory()`, never inside `deliberate_step()`. Over 10k online steps without explicit consolidation calls, `experiences_` grew to `9,974`–`9,998` records (`+1.64 MB` estimated RAM; `5k -> 10k` `uordblks` delta `+976 KB` on `agent_mkb_on_10k` and `+2.48 MB` on `agent_high_hyp_conflict_10k`).

Adding hysteresis compaction in `src/engine/red_queen_agent.cpp` (`if (mkb_store_.experiences().size() > 384) { (void)mkb_store_.compact_experiences(256); }`) immediately stabilized all three 10k-step workloads.

## Measured 10k-Step Plateau Results (After Fix)

| Workload | `warmup 0->1k uord` | `post 1k->2.5k uord` | `post 2.5k->5k uord` | **`plateau 5k->10k uord`** | **`plateau 5k->10k aligned`** | `plateau_bounded` | Final `VmRSS` (KiB) |
|----------|--------------------:|---------------------:|---------------------:|---------------------------:|------------------------------:|:-----------------:|--------------------:|
| `mkb_conflict_churn_10k` | `+2,160` | `0` | `0` | **`0`** | **`0`** | `true` | `8,876` |
| `agent_mkb_on_10k` | `+1,763,088` | `+1,289,120` | `+1,195,072` | **`-24,592`** | **`-128`** | `true` | `16,392` |
| `agent_high_hyp_conflict_10k` | `+1,878,544` | `+1,755,936` | `+1,227,168` | **`-18,032`** | **`0`** | `true` | `16,404` |

### Container Counts Across Checkpoints (`1k / 2.5k / 5k / 10k`)
- **`mkb_conflict_churn_10k`**: `concepts=2`, `experiences=0`, `relations=1`, `mkb_ram_bytes=4280` (flat from `1k` to `10k`).
- **`agent_mkb_on_10k`**: `concepts=8`, `relations=8`, `experiences={334, 284, 333, 299}`, `mkb_ram_bytes={119496, 103096, 119168, 108016}`, `dam_patterns={1000, 2500, 4096, 4096}`, `cl_bank=384`, `mech_recs=21`, `hyp_count=16`, `dyn_objs=64`.
- **`agent_high_hyp_conflict_10k`**: `concepts=8`, `relations=8`, `experiences={353, 305, 354, 323}`, `mkb_ram_bytes={125728, 109984, 126056, 115888}`, `dam_patterns={1000, 2500, 4096, 4096}`, `cl_bank=384`, `mech_recs=21`, `hyp_count=9`, `dyn_objs=64`.

Notice that `1k->2.5k` and `2.5k->5k` growth on the two agent workloads is explained by `dam_patterns` filling its fixed 4096-pattern ring/capacity (`1000 -> 2500 -> 4096`). Once `dam_patterns` saturates at `4096`, `5k -> 10k` exhibits true plateau behavior (`uordblks` `-24,592` and `-18,032`; `aligned` `-128` and `0`; `VmRSS` `16,256 -> 16,392` and `16,404 -> 16,404` KiB).

## Sanitizer Verification (ASan + UBSan + LSan)
All 5 combined sanitizer binaries ran with `ASAN_OPTIONS=detect_leaks=1:symbolize=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` and exited with **zero** memory errors, **zero** UB reports, and **zero** leaks:
- `build/san_avx2/bin/test_phase1_1_6_closure`: `passed=23 failed=0`
- `build/san_avx2/bin/test_phase1_mkb`: `ALL PHASE 1 / 1.1 MKB TESTS PASSED.`
- `build/san_avx2/bin/test_phase1_1_2_safety`: `SUMMARY passed=55 failed=0`
- `build/san_avx2/bin/test_stage1_reliability`: `SUMMARY: pass=61 fail=0`
- `build/san_avx2/bin/test_stage6_2_integrity_repair` (`/tmp` explicit): `40/40 passed, 0 failed` (`aligned_d=175104`, `uord=0` under ASan allocator, `vmrss_kb=854352` including ASan shadow memory).

## Conclusion
Audit item **C2** is **CLOSED (VERIFIED)**.
