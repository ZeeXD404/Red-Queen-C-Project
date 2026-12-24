# Red Queen — Reliability & Cognitive Integration Audit (Iteration 2)

- **Baseline source fingerprints (pre-change)**: `impl_headers_makefile=25a1b962dcef924d` (39 files), `tests_experiments_scripts=17670e8fb24163a1` (18 files), `docs=54a1ca742cff452b` (19 files), internal `ExperimentFingerprint=0cb10e4301ea9566` (57 files).
- **Post-change source fingerprints**: `impl_headers_makefile=86c966ca98914b39` (39 files), `tests_experiments_scripts=eb63285851841603` (19 files), internal `ExperimentFingerprint=aecf5cfabb09a656` (58 files).
- **Compiler**: `g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2` (`0` warnings), isolated scalar `-mno-avx2 -Werror` check (`SCALAR_OK`), and parallelized ASan+UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`) across `test_stage8_integration`, `test_v2_adaptive`, and `test_diagnostics` (all PASS, `live_bytes=0`).
- **Domain-hint hygiene check**: `grep -rnIE '\b(pad|latch|wall|corridor|TODO|FIXME|HACK)\b' redqueen/include redqueen/src` -> `CLEAN`.
- **Log provenance**: `/logs/` is a stale earlier snapshot (`source_hash=a90fa252eed17267`). Canonical live logs reside under `/redqueen/logs/`, pre-change baseline is preserved at `/redqueen/logs/iter2_baseline/`, and Iteration 2 evidence resides under `/redqueen/logs/iter2/`.

## Core Verdict

Iteration 2 fixed concrete P0/P1 reliability defects (premature discrete mode-switch completion, fabricated `+10.0` mode-switch planning gain, hidden `step_count_` mutations, element-wise RLS covariance clamping that violated symmetry/PSD, unconditional `+0.35` simulation credit, unbounded `AUTO_SUBGOAL` VSA accumulation, duplicate `record_transition` calls in `test_e`, and an `exp4` L3 check that masked catastrophic forgetting).

It also honestly surfaces **four unresolved limitations** that remain `PARTIAL` or `FAIL`:
1. **`exp4_three_level_emergence_suite` L3 (`FAIL`, 0/5)**: Strengthening the broken L3 check to require `mse_a_ret < 0.65` reveals severe Task A forgetting (`L3_taskA_retention_mse=1.55564`) without replay because a single global `active_hyp_` fitted on Task B overrides `final_pred[0]` during Task A re-probing.
2. **`test_e_composite_unseen_problem` (`FAIL`, 2/5; previously 3/5 with duplicate transition recording)**: Removing the duplicate `record_transition` bug exposed an anisotropic hazard-kernel bleed in `LatentWorldModel::estimate_segment_risk()`, where summing point proximity along a segment parallel to a barrier inflates parallel-slide risk (`16.88–19.24`) above straight-through crossing risk (`6.10–15.56`). Combined with `enable_plasticity=false` during test-time collisions and sparse offline coverage on `seed=9554`, `seed=9554/9660/9713` fail.
3. **Low-order polynomial DAM interference (`PARTIAL`)**: Under 20 surface-similar 8D distractors (`max_distractor_cos=0.9806`), `DenseAssociativeMemory` (`p=6`) blends distractor values during readout (`rel_mse=0.262898`, `top1_hits=0/10` at `<0.05` MSE).
4. **Raw NaN/Inf input sanitization in neural modules (`PARTIAL`)**: `PredictiveCodingNetwork`, `ContinuousTimeModel`, and `EpropRecurrentNetwork` lack explicit `std::isfinite` input guards and propagate NaN inputs (`MathProcessor` and RLS covariance updates do reject/reset non-finite values).

## 20-Category Validation Matrix

| # | Category | Status | Evidence Summary |
|---|----------|--------|------------------|
| 1 | Build Hygiene & Warnings | PASS | `-Wall -Wextra -Wpedantic -Werror` across all 17 binaries: `0` warnings; `-mno-avx2` scalar check `SCALAR_OK`. |
| 2 | Memory Safety & Leaks (ASan/UBSan + Tracker) | PASS | `test_stage8_san`, `test_v2_adaptive_san`, `test_diagnostics_san` clean (`ASAN_OPTIONS=detect_leaks=0`, `UBSAN_OPTIONS=halt_on_error=1`). All runs report `tracked_live_bytes=0`. |
| 3 | Determinism & Reproducibility | PASS | `ExactBitIdentical=true` on `red_queen_lab`, `stage11`, `reengineering_lab --full`, and across all 6 diagnostic levels (`state_hash=2a213a44459d608d`). |
| 4 | Diagnostic & Observability Infrastructure | PASS | `test_diagnostics` 26/26 PASS (tracing, snapshot immutability, bounded caps, checksum chain, 6-thread concurrency, replay divergence). |
| 5 | Domain-Hint & Shortcut Hygiene | PASS | Zero domain hints (`pad`/`latch`/`wall`/`corridor`/`TODO`/`FIXME`/`HACK`) in `redqueen/include` and `redqueen/src`. |
| 6 | Core Math, AST & Symbolic Evaluation | PASS | `test_stage1_math`, `test_stage5_reasoning`, `cat_01` (`sqrt(5)` err `0.0`), `MathProcessor` rejects `1/0`, `log(-1)`, `exp(1000)`. |
| 7 | Neural Subsystems (PC / CfC / e-prop) | PASS | `test_stage3_neural`, `cat_02` (`0.01896`), `cat_04` (`0.00297`, `8.26x`), `cat_07` (`0.9667`), `exp_11_6` (`1.0`). |
| 8 | Working & Associative Memory | PARTIAL | `cat_03` (`DAM p=8: 1.0 vs Hopfield p=2: 0.0`) passes on 64D orthogonal-like patterns; 10-seed 8D near-duplicate distractor audit (`cos=0.9806`) shows `p=6` value blending (`rel_mse=0.262898`, `top1_hits=0/10`). |
| 9 | Learning <-> Memory Integration (Pair A) | PASS | `ep_cnt=24`, `mean_fam=0.404038`, post-consolidation MSE `0.033024`, replay loss `0.022336`. |
| 10 | Memory <-> Reasoning Integration (Pair B) | PASS | VSA query (`alpha->beta`), relational operator analogy (`one->two`), math eval (`14.0`), `step_delta=0`. |
| 11 | Reasoning <-> Prediction Integration (Pair C) | PASS | Hypothesis-enabled MSE `0.094643` vs neural-only `1.12397`; falsification & revision both triggered (`1`/`1`). |
| 12 | Prediction <-> Learning Integration (Pair D) | PASS | Online adaptive tail MSE `0.042504` vs frozen `0.353678` (`ratio=0.1202`). |
| 13 | Reasoning <-> Planning Integration (Pair E) | PASS | Zero `step_count_` leak (`step_delta=0`), zero fabricated `+10.0` gain (`fake_plus_ten=0`), `AUTO_SUBGOAL` VSA norm capped. |
| 14 | Metacognition <-> Self-Correction (Pair F) | PASS | `hyp_revs=3`, `dyn_objs=7`, `events=458` under DEBUG JSONL logging. |
| 15 | End-to-End 12-Step Closed Loop (Pair G) | PASS | Exact `step_count=12`, `errors=0`, `log_valid=1` (checksum chain valid), `state_hash=24ef0f02217b5cc1`. |
| 16 | Hierarchical Planning & Discrete Mode Switches | PARTIAL | `exp_g` `latch_rate` rose `0.95 -> 1.000` (20/20, `seed=108` fixed), `mean_dist` `0.1462 -> 0.1282`, `ret` `-15.36 -> -13.25` (19/20 pass; `seed=114` dist `1.267`). `test_e` regressed `3/5 -> 2/5` after removing duplicate transition logging (exposed anisotropic `estimate_segment_risk` bleed). |
| 17 | Continual Learning & Retention | FAIL | `exp4` L3 honestly reports `FAIL` (0/5, `L3_taskA_retention_mse=1.55564`, no replay). 10-seed `iter2` continual benchmark with smaller shifts shows Seq `A_after_B=0.3979` (9/10 `<0.65`), Consol `0.3819` (10/10), Interleaved `0.2863` (10/10), and direct CLS Replay ON `0.2361` vs OFF `0.4449`. |
| 18 | MechanismSynthesizer Generalization & Ablations | PARTIAL | `exp2` continual transfer passes (`0.0616` vs `0.0980`, `t3_submech_reuses=7`). Fair same-seed 10-seed ablation: Gated `T0` Full `0.2410` beats No-Gate `0.2661` and Linear `0.5312`; Non-Gated `T1` Full `0.4619` slightly trails No-Gate `0.4593` and `rand_cv` `0.4483`. `exp1` reports `submech_reuses=0` because tasks use fresh synthesizers. |
| 19 | Non-Stationary Shift Generalization | PASS | 10-seed shifts: adaptive beats frozen on `small_0.15` (9/10), `moderate_0.45` (9/10), `severe_1.0` (10/10, `0.0103 vs 0.2041`), `abrupt_sign_flip` (10/10, `0.0169 vs 0.1450`), `gradual_drift` (10/10, `0.1701 vs 0.4706`). |
| 20 | Numerical Edge-Value Safety & Long-Run Stability | PARTIAL | `long_run_400_memory_rls_stress` PASS (`all_fin=1`, `live_delta=0`, flat RSS `[13100,13100,13100]` KB). `invalid_dim_throws` PASS. `pc_numerical_edges` and `cfc_eprop_numerical_edges` are `PARTIAL` due to missing NaN input guards. |
