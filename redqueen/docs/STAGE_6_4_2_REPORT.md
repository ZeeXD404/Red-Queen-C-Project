# Red Queen C Project — Stage 6.4.2 Final Report

**Stage:** 6.4.2 — Emergent Behavior Causal Validation & Cross-Component Interaction Repair  
**Source Fingerprint:** `0ef4c24d3be633a33a9bf6a26b9ed62566db72c91e657c0357e1ed44e99028e8` (`93` files)  
**README SHA-256:** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (unchanged)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`-std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`)  
**Companion Reports:**
- `docs/CROSS_COMPONENT_INTERACTION_REPORT.md`
- `docs/EMERGENCE_CAUSAL_VALIDATION.md`

---

## 1. What Was Repaired & Built

1. **Runtime Causal Edge Gating (`red_queen_agent.hpp`, `red_queen_agent.cpp`):** Gated all 13 live cross-component edges (including the previously leaking `cl_bank -> hypothesis_engine` edge) via `DeliberationInput::CausalEdgeControls` and added counterfactual output substitution hooks for DAM, WM, Hypothesis Engine, Multi-Hop states, and Structural Transfer subgoal.
2. **Runtime Flow Tracing (`InformationFlowRecord`):** Every enabled and blocked edge logs source, destination, FNV-1a input/output fingerprints, `causal_dep_id`, `decision_impact`, `step`, `provenance`, `edge_enabled`, and `intervention_mode` to both `DeliberationResult::info_flows` and `DecisionTrace::info_flows`.
3. **Causal Validation Unit Suite (`tests/test_stage6_4_2_causal_validation.cpp`):** 7 checks (`CV-1..CV-7`) covering isolation, zero shared-state leakage, trace completeness, output substitution, skill-gate causal flip, feedback edge gate, and counterfactual DAM replay.
4. **Causal Emergence Lab (`experiments/stage6_4_2_emergence_causal_lab.cpp`):** Rebuilt E-7 (10 conditions + delayed shifted-key probe), rebuilt E-8 (5 triads A–E × 7 interventions using real task success), and added E-9 (strategy formation), E-10 (compositional topologies), and E-11 (adaptive learning) across **20 deterministic paired main seeds (`64200..64219`)** + **5 disjoint frozen held-out seeds (`99100..99104`)**.
5. **Verification Wiring (`Makefile`, `scripts/verify_runner.py`):** Added `test_stage6_4_2_causal_validation` to release, scalar, debug, and sanitizer shards.

---

## 2. Verification Status (Explicit Separation)

| Suite / Check | Result | Counts | Notes |
|---|---|---|---|
| `test_stage6_4_2_causal_validation` | **PASS** | 7/7 | `CV-1..CV-7` all pass; `CV-2` proves `0.000000` leakage |
| `test_stage6_4_1_structural_transfer` | **PASS** | 10/10 | Role-aware mapping & negative-transfer checks intact |
| `test_stage6_4_multihop_transfer` | **PASS** | 18/18 | Multi-hop, transfer, skill gate, closed loop intact |
| `verify_runner.py --suite regression` | **PASS** | 22/22 | Zero warnings, zero errors, zero timeouts |
| `verify_runner.py --suite scalar` (6.4/6.4.1/6.4.2) | **PASS** | 3/3 | Scalar non-AVX2 parity clean |
| `verify_runner.py --suite debug` (6.4.1/6.4.2) | **PASS** | 2/2 | Debug build clean |
| `verify_runner.py --suite sanitize` (`--san-jobs 2`) | **PASS** | 3/3 | ASan+UBSan+LSan clean (no UB/leaks) |
| `stage6_4_2_emergence_causal_lab` (20 + 5 seeds) | **PASS** | 1,310/1,310 runs | Finished in ~10s, 0% timeout rate |
| Historical failing labs (`reengineering_lab`, `stage11`) | **NOT_RUN** | — | Unmodified and preserved per scope boundaries |

Selected shard manifest metrics (`logs/verification_manifest.json`):

| Shard | Status | Build | Run | Peak RSS | Binary SHA-256 (prefix) |
|---|---|---|---|---|---|
| `stage6_4_2_causal_validation` | PASS | 0.2s | 6.7s | 30,180 KB | `e3dc8d7fb658aca7` |
| `stage6_4_1_structural_transfer` | PASS | 0.2s | 1.1s | 30,180 KB | `854a6ef7f59f8253` |
| `stage6_4_multihop_transfer` | PASS | 0.1s | 2.2s | 30,180 KB | `fbbe7786fe589323` |
| `scalar_stage6_4_2_causal_validation` | PASS | 5.4s | 8.7s | 322,428 KB | `b86737b6a7a8bcb1` |
| `debug_stage6_4_2_causal_validation` | PASS | 6.4s | 38.7s | 343,520 KB | `a20dea777e7886a0` |
| `san_stage6_4_2_causal_validation` | PASS | 16.8s | 30.0s | 842,260 KB | `0a2987b6923105aa` |
| `san_stage6_4_1_structural_transfer` | PASS | 18.7s | 5.6s | 824,404 KB | `2296e914e779dd11` |
| `san_stage6_4_multihop_transfer` | PASS | 133.2s | 11.1s | 1,201,392 KB | `cba695cf426adecb` |

---

## 3. Causal Proof & Honest Classification

- **Cross-component interaction causally proved:** **Yes** for `E-9` (**E3**, held-out confirmed: `Full=1.00`, `NoCrossComponentInteraction=0.05`, `NoFeedback=0.00`, `Isolated=0.00`, $d_{\text{noint}} = 4.25$, $d_{\text{iso}} = 9.99$) and all 5 E-8 triads (**E2**, `Full=0.85..1.00` vs `CutAll=0.00`, `Isolated=0.00`).
- **Not proved / honest limitations:**
  - `E-7`: **E0** on combined immediate+delayed metric (`DAM+WM` dominates immediate recall `0.972` vs `NoInteraction=0.588`, while `WorkingMemoryOnly` beats `Full` on delayed shifted-key retention `0.919` vs `0.726`).
  - `E-10`: **E1** (standalone `multi_hop_reasoner` solves graphs without cross-component edges; transfer arm permits safe abstention).
  - `E-11`: **E1** (`NoFeedback` achieves `1.000` via pre-populated memory lookup, preventing an E2/E3 claim).
  - **E4 (open-ended novelty):** **Not claimed (0/9)**.
- **Historical Stage 6.4.1 artifacts:** Preserved untouched under `docs/` and `logs/stage6_4_1/`, `logs/emergence_lab/`.

---

## 4. Reproduction Commands

```bash
# 1. Build and run Stage 6.4.2 causal unit suite
make -C redqueen build/bin/test_stage6_4_2_causal_validation
./redqueen/build/bin/test_stage6_4_2_causal_validation redqueen/logs/stage6_4_2

# 2. Run 20-seed + 5 held-out causal emergence lab
make -C redqueen build/bin/stage6_4_2_emergence_causal_lab
./redqueen/build/bin/stage6_4_2_emergence_causal_lab redqueen/logs/emergence_causal_lab

# 3. Run sharded verification (regression, scalar, debug, sanitize)
python3 redqueen/scripts/verify_runner.py --suite regression --rel-jobs 3
python3 redqueen/scripts/verify_runner.py --suite scalar --rel-jobs 3 --shards scalar_stage6_4_2_causal_validation,scalar_stage6_4_1_structural_transfer,scalar_stage6_4_multihop_transfer --resume
python3 redqueen/scripts/verify_runner.py --suite debug --rel-jobs 3 --shards debug_stage6_4_2_causal_validation,debug_stage6_4_1_structural_transfer --resume
python3 redqueen/scripts/verify_runner.py --suite sanitize --san-jobs 2 --shards san_stage6_4_2_causal_validation,san_stage6_4_1_structural_transfer,san_stage6_4_multihop_transfer --resume
```

---

## 5. Next Required Work (Do Not Start Stage 6.5 Yet)

1. Resolve the **DAM/WM delayed consolidation tradeoff** exposed by `E-7` so `DAM+WM` retains shifted-key accuracy without degrading below `WorkingMemoryOnly`.
2. Redesign `E-11` without pre-populated Task B episodic entries so `NoFeedback` truly tests online plasticity and cross-component revision.
3. Make `E-10` require **coupled** Multi-Hop + Structural Transfer execution (not allowing uninvoked transfer to pass) and wire `subgoal_rel_delta` direction checks into `E-8_C` so `SubstituteComp1` (negated subgoal) is caught by the gate.
4. Profile and optimize `plan_autonomous_subgoals` (currently ~1.07s per single step when `goal_obs` is provided).
