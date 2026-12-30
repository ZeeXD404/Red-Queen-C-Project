# Task A — Phase 0 Baseline vs Phase 1.1 MKB OFF Parity Report

**Independent Source/Binary Parity Status:** **`BLOCKED`** *(archived Phase 0 source tree and binaries are unavailable on disk; workspace is not a git repository).*  
**Reference-Output JSON Parity Status:** **`PARTIAL — 1 REAL DIFFERENCE FOUND`** (`P0_4_parametric_only_CL.SelectivePriority`).

---

## 1. Phase 0 Baseline Identification & Availability

| Item | Status | Detail |
|---|---|---|
| Official Phase 0 Source Fingerprint | Recorded | `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files) |
| Archived Phase 0 Source Tree / Git Commit | **Unavailable** | `git status` reports `fatal: not a git repository`; no Phase 0 tarball/snapshot exists on disk |
| Archived Phase 0 Compiled Binaries | **Unavailable** | Only current Phase 1.1 build exists |
| Preserved Phase 0 Reference JSON Outputs | **Available** | `redqueen/logs/phase0/*.json` + manifest history entries for `7eb49d393975723b` |

Because Phase 1.1's `legacy_off_parity_bit_identical` test only compared **two executions of Phase 1.1 with `enable_mkb_cognitive_coupling = false`**, it verified **determinism**, not **true Phase 0 baseline parity**. Rebuilt Phase 0 binary/trace parity **cannot** be fabricated and is therefore recorded honestly as **`BLOCKED`**.

---

## 2. Reference-Output Comparison (`phase0_validation_lab`)

Command executed (MKB OFF default, outputs written separately to `redqueen/logs/phase1_1_1/parity/`):
```bash
./redqueen/build/bin/phase0_validation_lab redqueen/logs/phase1_1_1/parity
```
Exit code: `0`. Elapsed: `225,801.360066 ms` (reference: `215,549.393532 ms`).

| Artifact | Comparison vs `redqueen/logs/phase0/` | Diff Summary |
|---|---|---|
| `phase0_cross_interactions.json` | **EXACT MATCH** | All 6 flags (`X1`–`X6`) `true` |
| `phase0_e9_cohen_d.json` | **EXACT MATCH** | All 42 lines identical (20 main + 10 held-out seeds; all Cohen's `d` diffs = `0.000000`) |
| `phase0_summary.json` | **LOGIC MATCH** | All 5 boolean gates identical; only wall-clock `elapsed_ms` differs (`215549.393532` vs `225801.360066`) |
| `phase0_heldout.json` — `P0_1_domain_id_heldout` | **EXACT MATCH** | `retention_acc = 0.998916`, `interference = 0.000000` |
| `phase0_heldout.json` — `P0_2_cold_episodic_calibration` | **EXACT MATCH** | `pass_rate = 1.000000` (`50/50`) |
| `phase0_heldout.json` — `P0_4_parametric_only_CL.NoReplay` | **EXACT MATCH** | `retention = 0.574349`, `forgetting = 0.246461` |
| `phase0_heldout.json` — **`P0_4_parametric_only_CL.SelectivePriority`** | **MISMATCH (REAL DIFF)** | Reference Phase 0: `retention = 0.684499`, `forgetting = 0.163405`<br>Phase 1.1 MKB OFF: `retention = 0.685488` (`+0.000989`), `forgetting = 0.173379` (`+0.009974`) |

---

## 3. Root Cause Proof for `P0_4_parametric_only_CL.SelectivePriority`

Two hypotheses were tested directly with a standalone probe linking the compiled `rel_avx2` core objects:
1. **Wall-clock early exit (`consolidation_budget_ms = 25.0` at `src/engine/red_queen_agent.cpp:4575`):** **Disproven.** Repeating `P0_4` with `budget=25.0` (run 1, run 2) and `budget=0.0` (no time limit, run 3) all produced the **exact same** values: `ret = 0.685488`, `fgt = 0.173379`.
2. **Over-broad MKB isolation guard at `src/engine/red_queen_agent.cpp:4606`:** **Proven.** In Phase 0 (see `STAGE_6_5_CAUSAL_AUDIT.md:42`), consolidation promoted stable concepts by emitting a legacy VSA triple (`CONSOLIDATED_AS`, `STABLE_ANCHOR`) and calling `cl_bank_.record_symbolic_promotion(idx)` (which sets `vsa_promoted = true`, `anchor_protected = true`, recomputes `priority_score`, and increments `stats_.symbolic_promotions`). In Phase 1.1, wrapping the entire block at line 4606 behind `if (cfg_.enable_mkb_cognitive_coupling && ...)` also silenced `cl_bank_.record_symbolic_promotion(idx)` in OFF mode.

| Probe Run | `budget_ms` | `enable_mkb_cognitive_coupling` | `retention` | `forgetting` | `symbolic_promotions` | `mkb_concepts` |
|---|---:|---|---:|---:|---:|---:|
| Phase 0 Reference JSON | `25.0` | N/A (pre-MKB) | `0.684499` | `0.163405` | *(legacy path)* | N/A |
| Phase 1.1 OFF run 1 | `25.0` | `false` | `0.685488` | `0.173379` | **`0`** | `0` |
| Phase 1.1 OFF run 2 | `25.0` | `false` | `0.685488` | `0.173379` | **`0`** | `0` |
| Phase 1.1 OFF run 3 | `0.0` | `false` | `0.685488` | `0.173379` | **`0`** | `0` |
| Phase 1.1 ON run 4 | `25.0` | `true` | `0.675029` | `0.169407` | `41` | `15` |

---

## 4. Intentional vs Unintentional Differences

- **Intentional (expected by Phase 1.1 design):**
  - `RedQueenAgent` embeds empty MKB member objects (`>= 1,025 B` direct `sizeof`) even when OFF; see Task E audit.
  - `elapsed_ms` variation (`215.5s` vs `225.8s`).
- **Unintentional regression (must be tracked for future fix):**
  - `red_queen_agent.cpp:4606` disables `cl_bank_.record_symbolic_promotion(idx)` (and the Phase 0 legacy `CONSOLIDATED_AS` promotion path) when `enable_mkb_cognitive_coupling == false`, shifting `SelectivePriority` forgetting from `0.163405` to `0.173379` (`+0.009974`).
- **Not modified in Phase 1.1.1:** Core `src/engine/red_queen_agent.cpp` was left untouched so that `src/`/`include/`/`tests/` remain at verified FP `f81cfe23...` and because Phase 0 source is unavailable for true bit-exact re-verification of any fix.

---

## 5. Acceptance Criteria Assessment (Task A)

- Phase 0 baseline identified (fingerprint + reference JSON checksums): **PASS**
- Independent rebuilt Phase 0 binary/trace parity: **`BLOCKED`** (source/binary absent)
- Reference JSON comparison completed with raw outputs & checksums: **PASS**
- Intentional vs unintentional differences separated: **PASS** (`1` unintentional regression found and proven)
