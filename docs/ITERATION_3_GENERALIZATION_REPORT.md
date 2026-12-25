# Red Queen — Iteration 3 Generalization & Robustness Report

All statistics below come from real executed multi-seed runs on frozen source `aecf5cfabb09a656 (58 files)` (no single-seed claims; failures explicitly disclosed alongside averages).

## 1. Non-Stationary Shift Severity Generalization (10 seeds, Iter 2 `iter2_reliability_audit.json`)

| Regime | Adaptive MSE (mean +- sd) | Median [min, max] | Frozen MSE (mean) | Adaptive Wins | Verdict |
|---|---:|---:|---:|---:|---|
| `small_shift_0.15` | `0.0067 +- 0.0032` | `0.0063 [0.0029, 0.0138]` | `0.0130` | 9/10 | **PASS** |
| `moderate_shift_0.45` | `0.0032 +- 0.0015` | `0.0034 [0.0010, 0.0053]` | `0.0138` | 9/10 | **PASS** |
| `severe_shift_1.0` | `0.0103 +- 0.0108` | `0.0085 [0.0000, 0.0381]` | `0.2041` | 10/10 | **PASS** |
| `abrupt_sign_flip` | `0.0169 +- 0.0172` | `0.0106 [0.0006, 0.0433]` | `0.1450` | 10/10 | **PASS** |
| `gradual_drift` | `0.1701 +- 0.0572` | `0.1689 [0.0947, 0.3091]` | `0.4706` | 10/10 | **PASS** |

*Assessment:* Online adaptation under shift is Red Queen's strongest, best-replicated capability.

## 2. Out-of-Distribution & Held-Out Tasks

| Test / Probe | Seeds | Primary Metric (mean +- sd) | Baseline / Ablation | Pass / Failure Notes |
|---|---:|---|---|---|
| `open_ended_eval` `exp_u1` (diagonal corridor) | 5 | `ret=-15.1705 +- 1.0260` | `greedy=-24.65`, `no_sub=-45.41` | 5/5 PASS |
| `open_ended_eval` `exp_u2` (novel operator) | 5 | `ood_mse=0.0336 +- 0.0392` | `poly1D=0.6713` | 5/5 PASS |
| `open_ended_eval` `exp_u4` (composite shift) | 5 | `adapt=0.0688 +- 0.0117` | `frozen=0.3773` | 5/5 PASS |
| `reengineering_lab` `exp_f` (blind transfer) | 10 | `mse=0.0223 +- 0.0174` | `scratch=1.0951` | 10/10 PASS |
| `reengineering_lab` `exp_g` (20 unseen mode-switch) | 20 | `ret=-13.2486 +- 8.3674` | `greedy=-325.06`, `no_sub=-170.63` | 19/20 (`latch=1.0`, **`seed=114` dist `1.267`**) |
| `discovery_suite` `test_e` (unseen barrier) | 5 | `ret=-168.408 +- 125.595` | `greedy=-296.05`, **`no_sub=-148.33`** | **FAIL 2/5** (`9554`, `9660`, `9713` failed) |
| **Probe 6** `sin(x0^2)+0.5*x1*tanh(x2)` far-OOD | 5 | `interior_cv=0.0010 +- 0.0015`, **`far_ood=0.5399 +- 1.0038`** | `const_mean=2.3215` | High extrapolation variance (`sd > mean`!) |

## 3. Hidden Regressions Masked by Structural `[PASS]` Gates (`F-03`, P0)

| Suite (Printed Status) | Enabled Mechanism | Ablation (Mechanism OFF) | Delta (Enabled - Ablation) | Why It Falsely Passed |
|---|---|---|---:|---|
| `exp1_genuine_mechanism_invention` (**`[PASS]`**) | `full_ood=0.3493` | `no_gate_ood=0.2997` | **+0.0496 worse (+16.5%)** | Pass gate compares against linear baseline, not `no_gate` ablation |
| `test_c_novel_control_mechanism_discovery` (**`[PASS]`**) | `tail_mse_dyn=0.2376` | `static6=0.2339` | **+0.0037 worse (+1.6%)** | `open_ended_discovery_suite.cpp:324` checks `ch > 6 && hubs > 6` + loose MSE margin |
| `test_d_novel_objective_discovery` (**`[PASS]`**) | `post_shift_mse_on=0.4191` | `off_abl=0.4184` | **+0.0007 worse (+0.17%)** | `open_ended_discovery_suite.cpp:408` checks `objs >= 1 && imp >= 1` |
| `exp_a_strategy_emergence` (**`[PASS]`**) | `v2_util=0.7673` | `no_disc_abl=0.7846` | **-0.0173 worse** | `reengineering_lab.cpp:258` compares vs untrained baseline, not `no_disc_abl` |
| `exp_b_rep_growth` (**`[PASS]`**) | `adapt_util=0.3328` | `fixed2D_abl=0.3630` | **-0.0301 worse** | `reengineering_lab.cpp:384` checks `dim > 2.5 && growth >= 1.0`, not utility > ablation |

## 4. Noise, Distractor & Continual Interference Robustness
- **Clustered Distractors (`Probe 3`, 10 seeds each):** `DAM` fails **`0/10` hits** across `dim=8, 16, 32, 64` and `p=6, 8, 16` (`mse = 0.273–0.348`).
- **Sequential Continual Tasks (`Probe 1`, 5 seeds):** `A->B` gives `A_mse=1.5556` (raw), `1.1612` (`reset_hyp`), `1.5556` (`replay40` — zero effect due to `F-01`); `disjoint_AB` gives `0.6943` (raw) vs `0.5392` (`reset_hyp`).
- **Adversarial Edge Cases (`Probe 5`):** `MathProcessor` rejects `1/0`, `log(-1)`, `exp(1000)`; neural modules (`PC`, `CfC`, `e-prop`), `DAM`, `WorkingMemory`, `AdaptiveRep`, and `SelfEvaluator` exhibit NaN propagation/poisoning or 2x LR boost.

## 5. Overall Generalization Ceiling
Red Queen generalizes **well** within low-dimensional synthetic dynamics shifts and smooth interpolative domains, **partially** on unseen topological planning (sensitive to barrier geometry and sparse hazards), and **poorly / unreliably** on far-OOD algebraic extrapolation (high variance), clustered associative distractors, conflicting continual tasks, and non-finite inputs.
