# Stage 6.4.2.1 — E-7 Memory Consolidation & Interference Report

**Experiment ID:** `E-7_memory_consolidation`  
**Source Fingerprint:** `38fe7f4bf686f9f4e0c8532fc1e7771d4982a83a72058b59b8b6d90ed324f8cb` (`95` files)  
**Previous Stage 6.4.2 Grade:** `E0` (`DAM+WM` failed delayed shifted-key retention vs `WorkingMemoryOnly`)  
**Stage 6.4.2.1 Honest Grade:** **`E2`** (main 20-seed verified; held-out confirmation not yet run for E-7)  
**Epistemic Status:** `independently reproducible within the project` (`redqueen/logs/emergence_validity_lab/summary_stats.json`, `redqueen/logs/stage6_4_2_1/validity_unit_tests.json`); `not independently verified` externally.

---

## 1. Root Cause of Delayed Shifted-Key Failure in Stage 6.4.2

In Stage 6.4.2, `DAM+WM` led immediate recall (`0.972` vs `NoInteraction=0.588`) yet trailed `WorkingMemoryOnly` on delayed shifted-key retention (`0.726` vs `0.919`). Tracing the runtime execution in `src/engine/red_queen_agent.cpp` isolated the exact cause:

- During targetless self-supervised next-observation learning (`self_sup_active`, `cls_.learn_experience(prev_obs_, input.observation, ...)` near line 3314), distractor transitions were written directly into `episodic_dam` under provenance `"direct"`.
- Those targetless transitions collided with previously stored, explicitly verified `(key -> target_true)` records (`dam_version_count = 2`), producing a spurious `has_conflict = true` flag.
- The conflict flag triggered `safe_abstention`, damped memory gating (`g_mem` dropped from `0.418` to `0.188`), and overrode valid `WorkingMemory` predictions.

---

## 2. Surgical Fix (No DAM Removal, Real Contradictions Preserved)

In `src/engine/red_queen_agent.cpp`:

- Kept `pc_net_`, `eprop_core_`, `cfc_core_`, and replay updates fully active on `self_sup_active`.
- Guarded `episodic_dam` writes on targetless steps so they are tagged with provenance `"self_sup_transition"` and **cannot overwrite or conflict-poison** an existing verified supervised record (`best_cos >= 0.92 && provenance != "self_sup_transition"`).
- **Verified contradictions are preserved:** Genuine conflicting supervised updates still set `has_conflict = true` and trigger safe abstention.

Unit test verification (`V-1_dam_provenance_isolation_and_real_conflict`): **PASS**  
Detail: `mse1=0.024619 mse5=0.002864 s5_conflict=0 real_conflict=1`.

---

## 3. Experimental Results (20 Paired Seeds: `64210..64229`)

Immediate (`imm`), delayed retention (`ret`), interference (`interf`), and shifted-key generalization (`gen`) are reported separately:

| Arm | `n` | Mean | Std | 95% CI | Failure Rate | `imm_mean` | `ret_mean` | `interf_mean` | `gen_mean` |
|---|---|---|---|---|---|---|---|---|---|
| `FullArchitecture` | 20 | **1.000** | 0.000000 | [1.00, 1.00] | 0.00 | **0.975116** | **0.968310** | 0.016984 | **0.976924** |
| `DAM_WM_Interacting` | 20 | **1.000** | 0.000000 | [1.00, 1.00] | 0.00 | **0.975116** | **0.968310** | 0.016984 | **0.976924** |
| `WorkingMemoryOnly` | 20 | 1.000 | 0.000000 | [1.00, 1.00] | 0.00 | 0.925281 | 0.912779 | 0.019547 | 0.929144 |
| `DAMOnly` | 20 | 0.450 | 0.510418 | [0.25, 0.70] | 0.55 | 0.893133 | 0.865510 | 0.053467 | 0.902883 |
| `DAM_WM_RandomizedDAM` | 20 | 0.950 | 0.223607 | [0.85, 1.00] | 0.05 | 0.924864 | 0.915656 | 0.015950 | 0.924668 |
| `DAM_WM_Contradictory` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.848021 | 0.836954 | 0.014225 | 0.839837 |
| `DAM_WM_NoInteraction` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.604875 | 0.626582 | 0.015310 | 0.634912 |
| `EmptyMemory` | 20 | 0.000 | 0.000000 | [0.00, 0.00] | 1.00 | 0.608839 | 0.606076 | 0.016139 | 0.607314 |
| `IsolatedComponents` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.604875 | 0.626582 | 0.015310 | 0.634912 |
| `SimpleBaseline` | 20 | 0.000 | 0.000000 | [0.00, 0.00] | 1.00 | 0.604875 | 0.592787 | 0.031388 | 0.596506 |

Effect sizes (`FullArchitecture` vs baselines):
- Cohen's `d` vs `IsolatedComponents`: **`9.99`** (paired gain 95% CI: `[1.00, 1.00]`)
- Cohen's `d` vs `DAM_WM_NoInteraction`: **`9.99`** (paired gain 95% CI: `[1.00, 1.00]`)
- Held-out confirmation: **`heldout_tested = false`** (not yet run on disjoint held-out seeds for E-7).

---

## 4. Scientific Interpretation & Grade

- **Gain over single-memory baselines:** `DAM_WM_Interacting` (`imm=0.975`, `ret=0.968`, `interf=0.017`, `gen=0.977`) now strictly beats `WorkingMemoryOnly` (`imm=0.925`, `ret=0.913`, `interf=0.020`, `gen=0.929`) and `DAMOnly` (`mean=0.450`, `interf=0.053`) across every continuous metric.
- **Causal proof of interaction & conflict sensitivity:** Cutting interaction (`DAM_WM_NoInteraction`, `IsolatedComponents`) collapses score to `0.000`; injecting genuinely contradictory DAM records (`DAM_WM_Contradictory`) also cleanly triggers failure/abstention (`0.000`), showing that the provenance fix did **not** disable conflict detection.
- **Caveat explaining `E2` (not `E3`):** `WorkingMemoryOnly` still hits `1.000` on the binary pass threshold (even though continuous margins favor `DAM+WM` by `+0.050` imm / `+0.056` ret / `+0.048` gen), `DAM_WM_RandomizedDAM` scores `0.950`, and E-7 was not run on a disjoint held-out seed set (`heldout_tested = false`). Therefore E-7 is honestly classified **`E2`**.
