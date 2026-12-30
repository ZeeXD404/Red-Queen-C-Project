# Phase 1.1.2 — Legacy Behavior & MKB OFF Closure

## Root Cause Found
In `src/engine/red_queen_agent.cpp` inside `consolidate_budgeted()` (previously line 4606), the MKB consolidation coupling guard `if (cfg_.enable_mkb_cognitive_coupling && !rec_copy.vsa_promoted && ...)` accidentally wrapped the legacy `cl_bank_.record_symbolic_promotion(idx); ++vsa_promoted;` call. When `enable_mkb_cognitive_coupling` was `false`, legacy symbolic promotion stopped firing (`symbolic_promotions = 0`), altering `ConsolidationBank` priority scoring and shifting `P0.4` SelectivePriority retention/forgetting from `0.684499 / 0.163405` to `0.685488 / 0.173379`.

## Surgical Audit of All 19 `enable_mkb_cognitive_coupling` Guards
Every remaining guard in `src/engine/red_queen_agent.cpp` (`306, 431, 479, 498, 560, 599, 642, 1763, 2521, 3194, 3583, 3691, 4647, 4933, 5170, 5273, 5367, 6067`) guards pure MKB mirroring, compaction, or coupling operations. Only line `4606` silenced a legacy Cognitive Core state transition.

## Fix Applied
Separated the `cfg_.enable_mkb_cognitive_coupling` branch inside the symbolic promotion eligibility check:
- When **ON**: runs MKB consolidation anchor mirroring + `assert_attribute(mkb_attr_consolidated_stability_)` + `cl_bank_.record_symbolic_promotion(idx)`.
- When **OFF**: executes legacy `cl_bank_.record_symbolic_promotion(idx); ++vsa_promoted;` directly without initializing, mutating, or coupling `mkb_store_`.

## Verification Results
| Configuration | `P0.4 Selective ret` | `P0.4 Selective fgt` | `off_mkb_concepts` | `off_sym_promos` |
| --- | ---: | ---: | ---: | ---: |
| Phase 0 Historical Reference | `0.684499` | `0.163405` | N/A | > 0 |
| Phase 1.1 (before fix) | `0.685488` | `0.173379` | `0` | `0` |
| Phase 1.1.2 (MKB OFF, after fix) | **`0.684499`** | **`0.163405`** | **`0`** | **`1`** (in targeted safety test) |

`test_phase0_p0_closure` passed `30/30`. Full `phase0_validation_lab` ran in `/tmp` (preserving `logs/phase0/`) and reproduced `0.684499 / 0.163405` exactly.

## Honest Parity Boundary
Rebuilt binary-level comparison against an archived standalone Phase 0 source tree or binary remains **`BLOCKED`**, because no git repository or archived Phase 0 source snapshot exists on disk.
