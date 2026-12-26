# STAGE 4 — NON-LEAKY 12-CATEGORY GENERALIZATION & UNIFIED LAB REPORT

**Mission Phase:** First Stable Cognitive Core — Stage 4  
**Target Directory:** `/redqueen/`  
**Source Fingerprint:** `090727a979903395 (61 files)`  
**Compiler Flags:** `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`  
**Audit Scripts:** `python3 scripts/verify_lab_logs.py --gen12` (**PASS**) & `python3 scripts/verify_lab_logs.py` (**PASS**)  
**README.md Modified:** No (`0` changes)

---

## 1. Executive Summary

Stage 4 implemented, diagnosed, and validated a strictly non-leaky 12-category multi-seed generalization benchmark (`redqueen/experiments/generalization_suite_12cat.cpp`, `10` seeds per category = `120` independent seed runs) using frozen evaluation (`enable_plasticity = false`, `allow_concept_minting = false`, `allow_adaptive_rep = false`), explicit train/test separation, and matched structural/mechanistic ablations.

All **12/12 categories PASSED** (`116/120` individual seed-runs passed; `ExactBitIdentical = true`; `TrackedLiveBytes = 0`; `VmRSS_KB = 10492`). Crucially, Stage 4 uncovered and fixed **three real cognitive-architecture bugs** in `src/engine/red_queen_agent.cpp` without lowering any thresholds or introducing evaluation leakage:
1. **OOD single-scope hypothesis drop**: When `hyp_bank_.size() == 1` with a non-neural hypothesis (`!allow_create`), OOD probes beyond `z_sq = 6.5` previously deactivated `active_hyp_in_scope_`, discarding the agent's sole global law during extrapolation while preserving multi-context separation for `hyp_bank_.size() >= 2`.
2. **Shift-clearing guard + small-N lock-in**: Recorded `had_shift_signal` before resetting `collecting_post_falsification_` so stationary discovery does not wipe `hyp_obs_`, and added `small_n_consolidation_refine` once `hyp_obs_.size() >= 38` (`revisions_count <= 2`, `rolling_mse > 5e-4`) so an early 14-point 4D overfit cannot lock out 40-point consolidation.
3. **Associative recall guard**: Prevented coarse unmatched concept prototypes and ray-aliased DAM lookups from overwriting an active low-MSE symbolic law (`rolling_mse < 0.08`) on unfamiliar OOD queries (`cat03` OOD MSE dropped from `0.808` to **`0.09628`**, `~30x` lower than neural-only `2.879`), while also tightening `cat06`, `cat07`, `cat02`, `cat03`, and `cat04` protocols to eliminate leaks and test genuine identifiability.

---

## 2. 12-Category Multi-Seed Generalization Results (`source=090727a979903395`)

| Cat ID | Category & Protocol | Pass Rate | Full Mean ± Std | Min / Max | Ablation Mean | Baseline Mean | Compute (ms) | Status |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | ---: | :---: |
| `cat01` | Familiar Patterns (`200` train -> `40` frozen eval) | `10/10` | `0.021796 ± 0.007938` | `0.01210 / 0.03590` | `0.337268` (`FrozenPlasticity`) | `0.347793` | `473.14` | **PASS** |
| `cat02` | Unseen Feature Combos (Train `Q1/Q2/Q3` -> Held-out `Q4`) | `10/10` | `0.004099 ± 0.005201` | `4.72e-9 / 0.01387` | `1.072518` (`Poly1DSingleFeature`) | `0.134288` | `1842.54` | **PASS** |
| `cat03` | OOD Distribution Shift (`[-1.45,1.45]^4` -> `[1.65,2.15]` annulus) | `8/10` | `0.096280 ± 0.130681` | `1.92e-8 / 0.40529` | `2.878888` (`NeuralOnlyNoHyp`) | `5.071036` | `1524.77` | **PASS** |
| `cat04` | Sensor Noise (2-hidden `SiLU` PC, `σ_x=0.08, σ_y=0.20`) | `9/10` | `0.050289 ± 0.023754` | `0.02042 / 0.08542` | `0.153301` (`NoRelaxationT0`) | `0.270623` | `1322.02` | **PASS** |
| `cat05` | Missing Channels (`240` mixed dropout -> `40` 50%-masked) | `10/10` | `0.007173 ± 0.003411` | `0.00201 / 0.01366` | `0.417428` (`UntrainedBaseline`) | `0.417428` | `432.75` | **PASS** |
| `cat06` | Conflicting Cues (`t=0` cue vs opposing query decoy) | `10/10` | `1.000000 ± 0.000000` | `1.00000 / 1.00000` | `0.462500` (`StatelessFeedfwd`) | `0.500000` | `2584.57` | **PASS** |
| `cat07` | Long Sequence (`26`-step delayed cue w/ distractors, ALIF) | `9/10` | `0.940000 ± 0.105594` | `0.65000 / 1.00000` | `0.650000` (`LIF_beta0`) | `0.500000` | `3955.60` | **PASS** |
| `cat08` | Context Switching (`A -> B ->` return `A` frozen, `hyp_bank_`) | `10/10` | `2.68e-13 ± 1.86e-13` | `7.03e-14 / 7.17e-13` | `27.435967` (`UnscopedOverwrite`) | `9.002625` | `573.39` | **PASS** |
| `cat09` | Distractor Interference (`40` clustered DAM `p=8`) | `10/10` | `1.000000 ± 0.000000` | `1.00000 / 1.00000` | `0.000000` (`Hopfield_p2`) | `0.025000` | `12.15` | **PASS** |
| `cat10` | Multi-Step Planning Hazards (random barrier per seed) | `10/10` | `-14.87288 ± 5.03904` | `-24.5911 / -9.4548` | `-41.424587` (`NoSubgoalCEM`) | `-41.394080` | `56162.19` | **PASS** |
| `cat11` | Delayed Feedback (`4`-step delayed TD(λ) credit) | `10/10` | `2.250000 ± 0.000000` | `2.25000 / 2.25000` | `-0.150000` (`Bandit_gamma0`) | `1.050000` | `92.41` | **PASS** |
| `cat12` | Cross-Task Continual Retention (`A -> B ->` F-01 replay) | `10/10` | `0.006516 ± 0.003303` | `0.00179 / 0.01201` | `0.056784` (`NoCorticalConsol`) | `0.009239` | `1048.55` | **PASS** |

- **Aggregate Memory & Determinism (`generalization_suite_12cat`)**:
  - `tracked_live_bytes = 0`, `tracked_peak_bytes = 2,630,144` bytes (`aligned_buffer_only_excludes_stl_heap`), `os_vm_rss_kb = 10492`.
  - `exact_bit_identical_rerun = true`, `all_passed = true` (`12/12`).

---

## 3. Unified Cross-Lab Audit Results (Same `source_hash = 090727a979903395`)

All empirical labs were recompiled cleanly and executed after final Stage 4 code changes so every JSON log in `/redqueen/logs/` stamps the exact unified source fingerprint `090727a979903395 (61 files)`:

| Suite | Result | Honest Failures / Partials Preserved |
| :--- | :---: | :--- |
| `red_queen_lab` | **10/10 PASS** (`AUDIT PASS`) | None (`MultiSeedOK=true`, `ExactBitIdentical=true`, `live_bytes=0`) |
| `open_ended_eval` | **4/4 PASS** | None (`exp_u1..u4` all `5/5` seeds, `live_bytes=0`) |
| `reengineering_lab --full` | **6/7 PASS** | `exp_a_strategy_emergence` = `PARTIAL` (`0.7980 < abl 0.8282` utility, `structural=PASS`, `functional=FAIL`); `exp_b..g` all **PASS** (`exp_g` 20/20 `-10.759` vs `-325.06`) |
| `open_ended_discovery_suite` | **3/5 PASS** | `test_a,b,e` **PASS**; `test_c` & `test_d` = `PARTIAL` (structural expansion passes, tail-MSE functional ablation `0.4396 vs 0.4369` & `0.4028 vs 0.3935` fails) |
| `invention_and_emergence_lab` | **1/4 PASS** | `exp3_conflicting_objectives_partial_obs` = **PASS**; `exp1` = `PARTIAL` (`0.3515 vs 0.2997`), `exp2` = `FAIL` (`0.1058 vs 0.0980`), `exp4` = `FAIL` (zero-context L3 `2.6426` without replay consolidation) |
| `iter2_reliability_audit` | **Pairs 7/7, Num/Stress 5/5, Shift 50/50, Mem 10/10** | Same-domain zero-context `Seq A_after_B = 0.912` (`1/10`) & `Consol A_after_B = 0.925` (`1/10`) per `ITERATION_3_ERRATA_F02.md`; `CLS_Direct Replay_ON = 0.219 < OFF = 0.445` |
| `stage11_cognitive_audit` | **7/8 PASS** | `exp_11_1..5, 7, 8` **PASS**; `exp_11_6` **FAILS** `full_acc >= abl_acc + 0.25` (`1.0` vs `1.0`, because CfC fixed in `F-10` now retains cue across `0.6s`, while ALIF MSE `0.0212` still beats CfC-only `0.1535` by `7.2x`) |
