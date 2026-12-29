# P0.4 — `N-5` Self-Correction Generalization & `CL-6.5` Continual Learning Stability

**Status:** `GATE PASS` (`N-5`: `E2`, `main=1.000000`, `abl=0.100000 < 0.20`, `heldout=0.833677 >= 0.80`; `CL-6.5` `SelectivePriority`: mean forgetting **`0.018576 <= 0.25`**, down from `0.415–0.512`; `conflict_resolution=1.000000`; `provenance_exact_match_rate=1.000000`).  
**Phase 0 Verification Fingerprint:** `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files)

## 1. Root Causes Identified
1. **`N-5` frozen-plasticity ablation leakage (`abl=0.200`):** `red_queen_agent.cpp` previously updated `pc_err_ema_`, `eprop_err_ema_`, and `cfc_err_ema_` (and related accuracy EMAs) even when `input.enable_plasticity == false`, shifting the neural ensemble weight `sp_w` (`0.19 -> 0.78`) during frozen probes.
2. **Multi-dim `hyp_law_active` masking in `CL-6.5`:** `active_hyp_` predicts only scalar dimension `d = 0`, yet `!hyp_law_active` blocked `DAM`, `WM`, `VSA`, and clamped `HypothesisEngine` fusion on *all* dimensions `1..target_dim-1`.
3. **Orthogonal collapse in `select_or_create_hyp_scope()`:** Using `z_sq /= dim` with `scale_sq >= 0.25` and permissive thresholds collapsed all 3 orthogonal tasks A/B/C into `hyp_bank_[0]`, overwriting `d = 0` with Task C.
4. **Contradicting replay interference:** Contradictory ground-truth updates (`out.dam_conflict_detected && pre_mse > 0.12`) under `enable_plasticity` needed contradiction-aware LR boost and `shift_shock` exclusion so stale contradicting memory is not replayed over new observations.

## 2. Mechanism Changes (`redqueen/src/engine/red_queen_agent.cpp`)
- Gated `neural_acc_ema_`, `mem_fam_acc_ema_`, `mem_nov_acc_ema_`, `pc_err_ema_`, `eprop_err_ema_`, and `cfc_err_ema_` on `if (has_ext_target && input.enable_plasticity)`.
- Scoped `hyp_law_active` masking strictly to `d = 0` via `hyp_d_start = (hyp_law_active && cfg_.target_dim > 1) ? 1 : 0` and `allow_multidim_mem = !hyp_law_active || (cfg_.target_dim > 1)`.
- Added localized orthogonal directional separation (`s.sample_count < 6 || mean_var < 0.05` with `cos_s < 0.35 && l2_d > 0.70`) inside `select_or_create_hyp_scope()`, and restricted the single-scope `!allow_create` fallback to `hyp_probe.size() == 1`.
- Applied `conflict_lr_boost = 2.5` and added `direct_mem_conflict` to `shift_shock` when `out.dam_conflict_detected && (pre_mse > 0.12)` under `enable_plasticity`.

## 3. Verification Evidence

### A. `N-5` Self-Correction (`redqueen/logs/phase0/stage6_5_rerun/emergence_new.json`)
- Grade: **`E2`**
- `main`: **`1.000000`**, `baseline`: `0.180712`, `negative_control`: `0.235802`, `ablation` (frozen plasticity): **`0.100000`** (`< 0.20`), `heldout`: **`0.833677`** (`>= 0.80`).
- `test_phase0_p0_closure` `P0.4_N5_self_correction_and_frozen_invariance`: `pass=10/10 froz=1/10 mean_acc=0.712458`.

### B. Full-System `CL-6.5` Matrix (`redqueen/logs/phase0/stage6_5_rerun/continual_learning.json`)

| Condition | `SelectivePriority` Ret | `SelectivePriority` Fgt | `NoReplay` Ret | `NoReplay` Fgt | Conflict Res | Provenance |
|---|---:|---:|---:|---:|---:|---:|
| `Order_ABC_Clean` | `0.994538` | `0.004134` | `0.993035` | `0.004787` | `1.000000` | `1.000000` |
| `Order_CBA_Reverse` | `0.992046` | `0.007585` | `0.990591` | `0.008721` | `1.000000` | `1.000000` |
| `DomainShift` | `0.995233` | `0.003370` | `0.992385` | `0.006678` | `1.000000` | `1.000000` |
| `GaussianNoise` | `0.998317` | `0.000880` | `0.998039` | `0.001014` | `1.000000` | `1.000000` |
| `KnowledgeConflict` | `0.936378` | `0.090093` | `0.926936` | `0.102781` | `1.000000` | `1.000000` |
| `IncompleteInfo` | `0.993650` | `0.005396` | `0.991618` | `0.006969` | `1.000000` | `1.000000` |
| **Mean (6 conds)** | **`0.985027`** | **`0.018576`** | `0.982101` | `0.021825` | **`1.000000`** | **`1.000000`** |

`SelectivePriority` outperforms `NoReplay` on **all 6/6 conditions** (mean forgetting dropped from `~0.467` in Stage 6.5 to **`0.018576`**).

### C. Honest Scientific Separation: Parametric-Only CL (`redqueen/logs/phase0/phase0_heldout.json`)
Because full-system `NoReplay` also achieves `0.927–0.998` retention via episodic DAM + scoped hypotheses isolating orthogonal tasks, `phase0_validation_lab` isolates the **neural/parametric substrate only** (`allow_dam_retrieval=false, allow_wm_retrieval=false, allow_vsa_retrieval=false, allow_hypothesis_reasoning=false`, 5 seeds):

| Parametric-Only Mode | Mean Retention | Mean Forgetting |
|---|---:|---:|
| **`SelectivePriority` (replay + stabilization)** | **`0.684499`** | **`0.163405`** |
| `NoReplay` | `0.574349` | `0.246461` |
| **Replay/Stabilization Delta** | **`+0.110150`** | **`-0.083056`** |

This honestly separates episodic/scope isolation (`0.985` full system) from genuine parametric continual learning benefit (`+0.110` retention, `-0.083` forgetting).
