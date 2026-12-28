# Red Queen C Project — Stage 6.4.2.1 Master Report

**Stage:** 6.4.2.1 — Emergence Validity, Causal Repair & Experimental Hardening  
**Baseline Fingerprint (Stage 6.4.2):** `0ef4c24d3be633a33a9bf6a26b9ed62566db72c91e657c0357e1ed44e99028e8` (`93` files)  
**Final Source Fingerprint:** `38fe7f4bf686f9f4e0c8532fc1e7771d4982a83a72058b59b8b6d90ed324f8cb` (`95` files)  
**`README.md` SHA-256:** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (unchanged)  
**Compiler / Arch:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`-std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`), `Linux-x86_64`  
**Stage 6.5 Started:** **No**  
**Stage 6.4.2.1 Decision:** **PARTIAL (scientific emergence)** / **COMPLETE (validity repairs, profiling & verification hardening)** — see Section 6 for exact breakdown.

**Companion Reports:**
- `docs/E9_STRATEGY_VALIDITY_REPORT.md`
- `docs/E7_MEMORY_INTERFERENCE_REPORT.md`
- `docs/E10_COMPOSITIONAL_TRANSFER_REPORT.md`
- `docs/E11_ONLINE_ADAPTATION_REPORT.md`
- `docs/STAGE_6_4_2_1_LIMITATIONS.md`

---

## 1. Epistemic Status Summary

- All Stage 6.4.2.1 code, unit checks, 20-seed + 5-seed experiments, planner profiling, and 34 final-fingerprint verification shards are **`independently reproducible within the project`**.
- External third-party reproduction: **`not independently verified`**.
- Historical Stage 6.4.1 & Stage 6.4.2 docs/JSONs and the 4 historical `FAIL` entries remain untouched and preserved.

---

## 2. Summary of Repairs & Optimizations

1. **E-9 Construct-Validity Repair (`experiments/stage6_4_2_1_emergence_validity_lab.cpp`):** Separated environment oracle from agent channel (zero pre-decision `target_p1`/`target_p2` exposure), replaced output-drift heuristic with behavioral switching (`chosen_strategy`, `matched_strategy_id`, `strategy_gains`, `planned_action`), added unseen held-out topologies (`LadderDAG`, `AsymmetricMerge`, `BottleneckHub`) and 3 single-edge ablations. Result: honestly downgraded **`E3 → E1`**.
2. **E-7 Memory Interference Root-Cause Fix (`src/engine/red_queen_agent.cpp`):** Guarded targetless `self_sup_active` writes into `episodic_dam` under provenance `"self_sup_transition"` so they cannot conflict-poison verified supervised records (`best_cos >= 0.92 && provenance != "self_sup_transition"`), while keeping neural learning and real contradiction detection intact (`V-1`: `s5_conflict=0 real_conflict=1`). Result: **`E0 → E2`**.
3. **E-8_C Direction Gating & E-10 Coupled Transfer (`src/engine/procedural_gating.cpp`, `experiments/stage6_4_2_1_emergence_validity_lab.cpp`):** Added missing-role (`Defer`), reversed-direction (`Reject`), and incompatible-direction (`Defer`) checks inside `evaluate_skill_gate()` (`V-2`). Required both Multi-Hop and Structural Transfer invoked/applied/adapted with provenance and skill-gate execution in `E-10` (`V-5`). Result: **`E-8_C: E2`**, **`E-10: E1 → E2`** (main `1.000`, unseen non-isomorphic held-out `0.000`).
4. **E-11 Online Adaptation Repair (`experiments/stage6_4_2_1_emergence_validity_lab.cpp`):** Removed pre-populated Task B memory (`V-6`: `cos=-0.514496`), standardized 4-step Task A baseline, introduced Task B sequentially over 5 steps, and used a targetless Task A retention probe. Result: **`E1 → E3`** (held-out confirmed).
5. **Autonomous Subgoal Planner Optimization (`src/simulation/world_model.cpp`, `include/redqueen/simulation/world_model.hpp`, `src/engine/red_queen_agent.cpp`):** Profiled first (99.5% of 1.18s resided in `plan_cem_toward_goal()`). Added zero-allocation `compute_prior_mu_inplace()` (skipping unused `W_prior_std_` GEMV/`softplus`) and `decode_obs_and_reward_inplace()`, pre-allocated scratch buffers, reused scratch `LatentWorldModel` instances, and applied two-stage screening + full-precision top-4 refinement.

---

## 3. Planner Profile (Before vs After)

Raw artifact: `redqueen/logs/stage6_4_2_1/planner_profile.json`

| Metric | Before | After | Change |
|---|---|---|---|
| Empty-memory planner (`empty_ms`) | 1171.874 ms | **285.629 ms** | **4.10× faster** |
| Populated-memory planner (`pop_ms`) | 1180.530 ms | **274.833 ms** | **4.30× faster** |
| Peak RSS (`rss_kb`) | 9,100 KB | 11,072 KB | +1,972 KB |
| Bit-identical determinism (`V-3`) | — | `diff=0.000000` | Preserved |
| `score_empty` / `score_pop` | — | `-34.449` / `-34.378` | `sub_used_empty=false`, `sub_used_pop=true` |

Side-effect speedups on release verification runs vs Stage 6.4.2 baseline: `stage6_4_2_causal_validation` `6.7s → 1.59s`, `stage6_4_1_structural_transfer` `1.1s → 0.25s`, `stage6_4_multihop_transfer` `2.2s → 0.55s`.

---

## 4. Per-Experiment Honest E0–E4 Summary

Raw artifacts: `redqueen/logs/emergence_validity_lab/{per_seed_results,summary_stats,heldout_confirmation}.json` (`760` main rows, `20` paired seeds `64210..64229` + `5` disjoint held-out seeds `99200..99204`).

| Experiment | Stage 6.4.2 | Stage 6.4.2.1 | Full (Main) | Isolated | NoInt / NoFB | `d_iso` / `d_noint` | Held-Out Confirmed |
|---|---|---|---|---|---|---|---|
| `E-7_memory_consolidation` | E0 | **E2** | 1.000 (`imm=0.975, ret=0.968, gen=0.977`) | 0.000 | 0.000 | 9.99 / 9.99 | `NOT_RUN` (`false`) |
| `E-8_C_Transfer_Direction_Gate` | — | **E2** | 1.000 (`rev=0.000, inc=0.000`) | 0.000 | 0.000 (`CutEdge1`) | 9.99 / 9.99 | `NOT_RUN` (`false`) |
| `E-9_strategy_formation_valid` | E3 *(invalid)* | **E1** | 0.400 (`sw=5.90`) | 0.600 | 0.400 / 0.600 | -0.382 / 0.000 | `true` *(small n=5; main fails)* |
| `E-10_coupled_compositional` | E1 | **E2** | 1.000 | 0.000 | 0.000 | 9.99 / 9.99 | `false` *(0.000 unseen)* |
| `E-11_online_adaptation` | E1 | **E3** | 1.000 (`imm=0.988, ret=0.986, int=0.002`) | 0.050 | 0.000 (`NoFB`) | 4.249 / 9.99 | `true` (`Full=1.00, Iso=0.00, NoFB=0.20`) |

**Aggregate distribution:** **`1× E3, 3× E2, 1× E1, 0× E0, 0× E4`**.

---

## 5. Verification Status & Manifest Audit

### 5.1 Unit Test Suites Executed on Final Fingerprint (`38fe7f4bf686f9f4`)

| Suite | Status | Counts | Notes |
|---|---|---|---|
| `test_stage6_4_2_1_validity` | **PASS** | 6/6 | `V-1..V-6` (`validity_unit_tests.json`) |
| `test_stage6_4_2_causal_validation` | **PASS** | 7/7 | `CV-1..CV-7` |
| `test_stage6_4_1_structural_transfer` | **PASS** | 10/10 | Role-aware mapping & negative transfer |
| `test_stage6_4_multihop_transfer` | **PASS** | 18/18 | Multi-hop, transfer, skill gate, closed loop |

### 5.2 Manifest Shards Executed on `38fe7f4bf686f9f4` (**34/34 PASS**, 0 FP mismatches)

- `regression`: **23/23 PASS** (`stage6_3_reasoning`, `stage6_3_1_hardening`, `stage6_3_2_closed_loop`, `stage6_1_active_memory`, `stage6_1_hardening`, `stage6_2_continual_learning`, `stage6_2_integrity_repair`, `unit_stage1_math`, `unit_stage1_reliability`, `unit_stage2_contracts`, `unit_stage3_neural`, `unit_exp_stage3_lab`, `unit_stage4_memory`, `unit_stage5_reasoning`, `unit_stage6_simulation`, `unit_stage8_integration`, `unit_v2_adaptive`, `unit_diagnostics`, `unit_stage2_3_regressions`, plus the 4 Stage 6.4+ release shards below).
- `scalar` (Stage 6.4+): **4/4 PASS**
- `debug` (Stage 6.4.1+): **3/3 PASS**
- `sanitize` (Stage 6.4+): **4/4 PASS**

Selected Stage 6.4–6.4.2.1 shard details (`redqueen/logs/verification_manifest.json`, `0` fingerprint mismatches):

| Shard | Status | Build (s) | Run (s) | Peak RSS (KB) | Binary SHA-256 (prefix) |
|---|---|---|---|---|---|
| `stage6_4_2_1_validity` | PASS | 0.155 | 0.552 | 31,988 | `b0e46df0e07f` |
| `scalar_stage6_4_2_1_validity` | PASS | 5.326 | 0.735 | 296,320 | `c93fd108a711` |
| `debug_stage6_4_2_1_validity` | PASS | 5.629 | 3.305 | 329,048 | `c8209917cc72` |
| `san_stage6_4_2_1_validity` | PASS | 22.526 | 3.456 | 552,364 | `7095d06f5bad` |
| `stage6_4_2_causal_validation` | PASS | 0.154 | 1.593 | 31,988 | `3993ac291019` |
| `scalar_stage6_4_2_causal_validation` | PASS | 6.165 | 2.268 | 323,072 | `ee5349a29d02` |
| `debug_stage6_4_2_causal_validation` | PASS | 6.088 | 10.060 | 342,744 | `2a4502cba76e` |
| `san_stage6_4_2_causal_validation` | PASS | 20.537 | 8.821 | 829,228 | `951556441970` |
| `stage6_4_1_structural_transfer` | PASS | 0.155 | 0.246 | 31,948 | `e66aae11b0ac` |
| `scalar_stage6_4_1_structural_transfer` | PASS | 7.378 | 0.369 | 340,588 | `e4f82739ac00` |
| `debug_stage6_4_1_structural_transfer` | PASS | 16.477 | 1.501 | 527,532 | `a0d9c5b78b9f` |
| `san_stage6_4_1_structural_transfer` | PASS | 24.441 | 1.581 | 456,368 | `967ddc22e807` |
| `stage6_4_multihop_transfer` | PASS | 0.307 | 0.551 | 31,948 | `e4738fa32a4b` |
| `scalar_stage6_4_multihop_transfer` | PASS | 29.761 | 0.859 | 527,604 | `e987817a2538` |
| `san_stage6_4_multihop_transfer` | PASS | 165.559 | 3.284 | 1,224,176 | `4bca6330c625` |

### 5.3 Entries Not Re-Run & Historical Failures (Explicit Separation)

- **`debug_stage6_4_multihop_transfer`:** **`NOT_RUN`** on `38fe7f4bf686f9f4` (last run `PASS` on `c680fce8ca9bdc5c`).
- **25 other legacy scalar/debug/sanitize/experiment PASS entries:** preserved at prior fingerprints (`dcd0834aa7269a8a`, `c680fce8ca9bdc5c`, `acf8185e447c0d5d`).
- **4 historical `FAIL` entries (preserved unmodified, fingerprint `acf8185e447c0d5d`, `exit=1`):** `exp_stage11_audit`, `exp_reengineering_lab`, `exp_invention_lab`, `exp_gen12`.
- **`TIMEOUT` / `INTERRUPTED` on final fingerprint:** **0**.

---

## 6. Explicit Stage Decision

- **Engineering, Construct-Validity Repairs, Profiling & Verification:** **COMPLETE** (all 5 experiments repaired and re-run with clean provenance, planner `4.10×–4.30×` faster with `diff=0.000000`, `34/34` final-fingerprint shards `PASS`, 6 reports delivered, `README.md` untouched, Stage 6.5 not started).
- **Scientific Emergence Claim Status:** **PARTIAL** — online adaptive plasticity (`E-11`) is confirmed at **`E3`**, memory consolidation (`E-7`), transfer direction gating (`E-8_C`), and renamed isomorphic compositional transfer (`E-10`) stand at **`E2`**, while targetless closed-loop strategy formation (`E-9`) honestly dropped to **`E1`**, and unseen non-isomorphic transfer (`E-10` held-out) scored **`0.000`**. Do **not** begin Stage 6.5 claiming emergent `E-9` strategy formation or general non-isomorphic transfer until those mechanisms are solved.
