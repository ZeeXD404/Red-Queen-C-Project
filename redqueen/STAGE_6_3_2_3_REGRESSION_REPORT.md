# Stage 6.3.2.3 — Cross-Config Regression & Experiment Audit Report

**Status:** COMPLETE / PASS on all Mandatory Unit & Stage 6.x Suites (`19/19` Release AVX2, `10/10` Scalar, `2/2` Debug); **Honest Historical Failures Preserved** on Experiment Benchmarks (`4/8` PASS, `4/8` FAIL non-blocking)  
**Source Fingerprints:**  
- Canonical (`logs/verification_manifest.json`): `9a54545636b04bbf706113863668083ad485203099b7da94bad69ae16560d496` (`9a54545636b04bbf`)  
- Hardening Snapshot (`logs/stage6_3_2_hardening/manifest_*.json`): `7e950ecc362b7e93a25850f98e367363789b53b8c340f887d8a65616def3a1f8` (`7e950ecc362b7e93`)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`-std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`)  
**`README.md` SHA-256 (Unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Mandatory Release AVX2 Regression (`19 / 19 PASS` at `fp=9a54545636b04bbf`, `bfp=72b187514315`)

Verified twice: under `fp=7e950ecc362b7e93` (`logs/stage6_3_2_hardening/manifest_regression.json`, `build=136.75s`, `run=117.27s`, `total=254.03s`, `max_rss=372,224 KB`) and again at canonical `fp=9a54545636b04bbf` (`logs/verification_manifest.json`):

| Suite | Shard IDs Verified (`exit_code = 0`, `PASS`) | Canonical Manifest Duration (`build + run`) |
|---|---|---:|
| `unit` (`12`) | `unit_stage1_math`, `unit_stage1_reliability`, `unit_stage2_contracts`, `unit_stage3_neural`, `unit_exp_stage3_lab`, `unit_stage4_memory`, `unit_stage5_reasoning`, `unit_stage6_simulation`, `unit_stage8_integration`, `unit_v2_adaptive`, `unit_diagnostics`, `unit_stage2_3_regressions` | `0.22s`–`17.49s` per shard (`logs/verify_shards/`) |
| `stage6` (`4`) | `stage6_1_active_memory` (`8.28s`), `stage6_1_hardening` (`33.03s`), `stage6_2_continual_learning` (`21.54s`), `stage6_2_integrity_repair` (`19.16s`) | `82.01s` total |
| `stage6_3` (`2`) | `stage6_3_reasoning` (`9.52s`), `stage6_3_1_hardening` (`13.16s`) | `22.68s` total |
| `stage6_3_2` (`1`) | `stage6_3_2_closed_loop` (`14.71s`, `22/22` checks PASS) | `14.71s` |

## 2. Scalar (`-mno-avx2`) & Debug (`-O0 -g3`) Regression

- **Scalar (`manifest_scalar.json`, `bfp=81f58f09ff69`)**: **10 / 10 PASS** (`scalar_stage1_math`, `scalar_stage1_reliability`, `scalar_v2_adaptive`, `scalar_stage6_1_active_memory`, `scalar_stage6_1_hardening`, `scalar_stage6_2_continual_learning`, `scalar_stage6_2_integrity_repair`, `scalar_stage6_3_reasoning`, `scalar_stage6_3_1_hardening`, `scalar_stage6_3_2_closed_loop`). Sum: `build=163.78s`, `run=102.68s`, `total=266.46s`, peak RSS `510,696 KB`.
- **Debug (`manifest_debug.json`, `bfp=20b8084a50ca`)**: **2 / 2 PASS**: `debug_stage1_math` (`b=4.69s, r=1.23s, rss=287,608 KB`) and `debug_stage6_3_2_closed_loop` (`b=61.64s, r=89.20s, rss=491,708 KB`).

## 3. Experimental Benchmark Audit (`manifest_experiments.json`, `bfp=72b187514315`, Honest Failures Preserved)

In compliance with project non-falsification rules, all 8 experiment executables were run unchanged (`build=101.80s`, `run=368.48s`, `total=470.28s`, logs under `logs/stage6_3_2_hardening/logs_experiments/`):

| Experiment Shard | Status | Exit | Duration (`b / r`) | Measured Outcome & Preserved Failures |
|---|---|---:|---:|---|
| `exp_red_queen_lab` | **PASS** | `0` | `43.93s / 9.15s` | `10/10` laboratory categories PASS, `exact_repro=true` |
| `exp_open_ended_eval` | **PASS** | `0` | `7.61s / 48.82s` | `4/4` PASS (`exp_u1..exp_u4`) |
| `exp_open_ended_discovery` | **PASS** | `0` | `6.69s / 15.05s` | `5/5` PASS (`test_a..test_e`) |
| `exp_iter2_audit` | **PASS** | `0` | `10.14s / 20.37s` | All edge & 400-step RLS stress checks PASS |
| `exp_stage11_audit` | **FAIL** | `1` | `7.97s / 100.23s` | **6/8 PASS**: `exp_11_5_metacognition` FAIL (`meta_util=0.382192 vs fast_util=0.5634`); `exp_11_6_spiking_integration` FAIL (`spiking_acc=1 vs no_spike=1`) |
| `exp_reengineering_lab` | **FAIL** | `1` | `10.03s / 88.61s` | **6/7 PASS**: `exp_a` now PASS; `exp_b_rep_growth` PARTIAL/FAIL (`adapt_util=0.319160 vs fixed2D_abl_util=0.342580`) |
| `exp_invention_lab` | **FAIL** | `1` | `7.39s / 6.38s` | **1/4 PASS**: `exp1` PARTIAL (`pass_rate=0.8`, `functional_vs_ablation=FAIL`), `exp2` FAIL (`0.6`), `exp3` PASS (`1.0`), `exp4` FAIL (`0`) |
| `exp_gen12` | **FAIL** | `1` | `8.04s / 79.86s` | **10/12 PASS**: `cat01_familiar_patterns` FAIL (`6/10`, `mean=0.050625`), `cat03_ood_distribution_shift` FAIL (`3/10`, `mean=0.767528 vs nn_only=3.0173`) |

## 4. Known Limitations

- The 4 historical research/experiment failures (`exp_stage11_audit`, `exp_reengineering_lab`, `exp_invention_lab`, `exp_gen12`) remain unresolved by design because modifying thresholds or benchmark definitions to force green runs is prohibited, and Stages 6.4/6.5 were out of scope.
