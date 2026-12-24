# Red Queen — Iteration 2 Experimental Validation

All runs use `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`. Baseline pre-change logs are preserved at `/redqueen/logs/iter2_baseline/`; Iteration 2 evidence is written to `/redqueen/logs/iter2/iter2_reliability_audit.json` and `/redqueen/logs/iter2/diag/*.jsonl`.

## 1. Before vs. After Core Suites

| Suite / Experiment | Baseline (`0cb10e4301ea9566`) | Post-Change (`aecf5cfabb09a656`) | Notes |
|---|---|---|---|
| `test_diagnostics` | 26/26 PASS (`live_bytes=0`) | 26/26 PASS (`live_bytes=0`, `state_hash=2a213a44459d608d`) | Bit-exact across all 6 diag levels. |
| `test_v2_adaptive` | ALL PASS (`live_bytes=0`) | ALL PASS (`live_bytes=0`) | Also clean under ASan+UBSan. |
| `red_queen_lab` (10-cat) | 10/10 PASS (`ExactBitIdentical=true`) | 10/10 PASS (`ExactBitIdentical=true`, `7193.72 ms`) | `verify_lab_logs.py` PASS. |
| `stage11_cognitive_audit` | 8/8 PASS | 8/8 PASS (`ExactBitIdentical=true`, `21924.32 ms`) | `verify_lab_logs.py --stage11` PASS. |
| `open_ended_eval` | 4/4 PASS | 4/4 PASS (`22826.3 ms`) | `U1=-15.1705`, `U2=0.033551`, `U3=20.4`, `U4=0.068804`. |
| `reengineering_lab --full` | 7/7 PASS (`129783 ms`) | 7/7 PASS (`123214 ms`, `ExactBitIdentical=true`) | All 7 pass; see `exp_g` delta below. |
| `exp_g_20seeds_unseen` | 19/20, `latch=0.95`, `dist=0.146201`, `ret=-15.3646 +- 8.4924` (`seed=108` failed) | 19/20, **`latch=1.000`**, **`dist=0.128239`**, **`ret=-13.2486 +- 8.3674`** (`seed=114` dist `1.26685`) | P0-1 fixed `seed=108`; late-stage routing issue remains on `seed=114`. |
| `invention_lab` `exp1` | 0.8 (12/15), `full=0.3493` vs `no_gate=0.2997` | 0.8 (12/15), `full=0.3493` vs `no_gate=0.2997` | `submech_reuses=0` (single-task fresh synthesizer). |
| `invention_lab` `exp2` | 1.0 (5/5), `0.0616` vs `0.0980`, `reuses=7` | 1.0 (5/5), `0.0616` vs `0.0980`, `reuses=7` | Continual submechanism transfer verified. |
| `invention_lab` `exp3` | 1.0 (5/5), `0.1412` vs `0.1682` | 1.0 (5/5), `0.1412` vs `0.1682` | Dynamic objectives beat ablation. |
| `invention_lab` `exp4` | Reported PASS (0.8) — **masked** `L3_taskA_ret=1.55564` | **FAIL** (0/5) — honest check `mse_a_ret < 0.65` | Catastrophic forgetting now properly surfaced. |
| `open_ended_discovery` `test_a..d` | 4/4 PASS | 4/4 PASS | Unchanged metrics. |
| `open_ended_discovery` `test_e` | 3/5 (0.6), `mean=-117.466` (`9554`, `9713` failed) | **FAIL** 2/5 (0.4), `mean=-168.408` (`9554`, `9660`, `9713` failed) | Dedup exposed `estimate_segment_risk` parallel-wall bleed. |

## 2. Multi-Seed Validation (`iter2_reliability_audit`, 10 seeds each)

### 2.1 Continual Learning (Task A -> Task B -> Task C)
- `A_before`: mean `0.005403 +- 0.003847`
- `Seq A_after_B`: mean `0.397882 +- 0.122944` (`pass<0.65 = 9/10`), `B = 0.227491`, `A_after_BC = 0.321113`
- `Seq+Consol A_after_B`: mean `0.381922 +- 0.114602` (`10/10`), `B = 0.218355`
- `Interleaved A_after_B`: mean `0.286258 +- 0.088165` (`10/10`), `B = 0.257372`
- `CLS_Direct` (isolated from `active_hyp_` global override): **Replay ON `0.236132` vs Replay OFF `0.444913`** (replay reduces forgetting by ~46.9%).

*Interpretation*: Under gentler target shifts (`iter2`), CLS replay helps substantially; under stronger regime overwrite (`exp4`), the single global `active_hyp_` law revised on Task B overrides `final_pred[0]` during Task A re-probing, driving `mse_a_ret` to `1.55564`.

### 2.2 Fair Same-Seed `MechanismSynthesizer` Ablations (10 seeds)
Previously `exp1` compared `seed` vs `seed + 17`. Running **exact same seeds**:
- **Gated `T0` (2D piecewise switch)**: Full `0.240968` < No-Gate `0.266109` < Linear `0.531174` (`rand_cv=0.248790`).
- **Non-Gated `T1` (4D smooth+bilinear)**: Full `0.461860`, No-Gate `0.459347`, Linear `0.495628` (`rand_cv=0.448274`).

*Interpretation*: Gate nodes help on genuinely regime-switching tasks (`T0`) and impose mild search-budget overhead on non-gated tasks (`T1`).

### 2.3 Non-Stationary Shift Severities (10 seeds)

| Regime | Adaptive MSE (mean +- std) | Frozen MSE | Adaptive Wins |
|---|---|---|---|
| `small_shift_0.15` | `0.006696 +- 0.003238` | `0.013013` | 9/10 |
| `moderate_shift_0.45` | `0.003169 +- 0.001467` | `0.013814` | 9/10 |
| `severe_shift_1.0` | `0.010347 +- 0.010792` | `0.204052` | 10/10 |
| `abrupt_sign_flip` | `0.016860 +- 0.017238` | `0.145024` | 10/10 |
| `gradual_drift` | `0.170088 +- 0.057163` | `0.470606` | 10/10 |

### 2.4 Memory Retrieval Quality Under Interference (10 seeds, 8D DAM `p=6`)
- `relevant_mse`: `0.262898` (`top1_hits=0/10` at `<0.05` MSE)
- `post_200_decay_mse`: `0.267446` (after 200 intervening evictions with `max_patterns=128`)
- `post_update_mse`: `0.390620`
- **Root-Cause Diagnostic**: In 8D with Gaussian distractor noise `std=0.45`, distractor cosine similarity reaches `0.9806` (`0.9806^5 = 0.907`), so low-order `p=6` polynomial weighting averages random distractor values into the readout. By contrast, in 64D (`cat_03`, `p=8`), recall accuracy is `1.000`.

### 2.5 Numerical Edge-Value & Long-Run Stress Audit
- `invalid_dim_throws`: **PASS** (`std::invalid_argument` thrown cleanly).
- `math_proc_edge_values`: **PASS** (`1/0`, `log(-1)`, `exp(1000)` rejected; `1e-12 * 1e-12` finite).
- `pc_numerical_edges`: **PARTIAL** (zero/tiny/huge finite; `nan_propagates=1`, `inf_propagates=0`).
- `cfc_eprop_numerical_edges`: **PARTIAL** (huge finite; `cfc_nan_prop=1`, `ep_nan_prop=0`).
- `long_run_400_memory_rls_stress`: **PASS** (`all_fin=1`, `live_delta=0`, flat RSS `[13100, 13100, 13100]` KB).

### 2.6 Failure Cases Disclosed
- `exp_g` `seed=114`: `pad=(-0.659905, 0.984803)`, `latch=1`, `dist=1.26685`, `ret_v2=-48.1985` vs `greedy=-325.036`.
- `open_ended_discovery_suite` `test_e`: `seed=9554` (0 offline hazard samples along barrier), `seed=9660` (anisotropic parallel-wall kernel bleed: `r(cur,gap)=16.88 > r(cur,goal)=6.10`), `seed=9713` (`r(cur,gap)=19.24 > r(cur,goal)=15.56`).
- `exp4` L3: `L3_taskA_retention_mse=1.55564` across 5 seeds.

## 3. Reproducibility
- `make -C redqueen iter2_audit` regenerates `/redqueen/logs/iter2/iter2_reliability_audit.json` and `/redqueen/logs/iter2/diag/pair_{f,g}.jsonl`.
- `python3 redqueen/scripts/verify_lab_logs.py` and `--stage11` both PASS.
- `redqueen/build/san_obj` ASan+UBSan binaries pass `test_stage8_san`, `test_v2_adaptive_san`, and `test_diagnostics_san` with `live_bytes=0`.
