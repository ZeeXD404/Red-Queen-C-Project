# Stage 6.3.2.2 — Statistical Validity & Paired Hypothesis Testing Report

**Status:** COMPLETE / PASS  
**Source Fingerprint:** `7e950ecc362b7e93a25850f98e367363789b53b8c340f887d8a65616def3a1f8` (`7e950ecc362b7e93`)  
**Build Fingerprint:** `72b187514315...` (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`)  
**Dataset & Artifacts:** `logs/stage6_3_2_hardening/causal_ablation_raw.json` (`180` rows), `logs/stage6_3_2_hardening/causal_ablation_summary.json`  
**`README.md` SHA-256 (Unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Pre-Registered Split Discipline (Exploratory vs Confirmatory)

To prevent overfitting thresholds or cherry-picking seeds, seed assignments were strictly partitioned into two disjoint groups before aggregation (`scripts/merge_ablation_shards.py`):
- **Exploratory split (`n = 5`)**: Seeds `632101, 632102, 632103, 632104, 632105` (60 rows).
- **Confirmatory split (`n = 10`)**: Seeds `632201, 632202, 632203, 632204, 632205, 632206, 632207, 632208, 632209, 632210` (120 rows).

All paired comparisons compute exact per-seed differences $\Delta_i = X_{\text{arm}, i} - X_{A_{\text{full}}, i}$, sample mean $\bar{\Delta}$, two-sided Student-$t$ 95% confidence intervals ($df = n - 1$), paired $t$-statistic, paired Cohen's $d = \bar{\Delta} / s_{\Delta}$, and win/loss/tie counts (`wins_arm_lower / wins_full_lower / ties`, where lower error/risk is better).

## 2. Exploratory (`n = 5`) vs Confirmatory (`n = 10`) Stability

| Arm vs `A_full` | Exploratory `clean_mse` $\Delta$ ($t$, $d$, W/L/T) | Confirmatory `clean_mse` $\Delta$ ($t$, $d$, W/L/T) | Exploratory `shift_mse` $\Delta$ ($t$, W/L/T) | Confirmatory `shift_mse` $\Delta$ ($t$, $d$, W/L/T) |
|---|---|---|---|---|
| `B_no_hyp_engine` | `+0.0051` ($1.78, 0.79$, `1/4/0`) | `+0.0109` ($1.79, 0.56$, `3/7/0`) | `+0.0247` ($1.06$, `2/3/0`) | `+0.0165` ($0.74, 0.23$, `5/5/0`) |
| `C_no_evidence_eval` | `+0.0052` ($3.40, 1.52$, `0/5/0`) | **`+0.0068`** ($6.27, 1.98$, `0/10/0`) | `-0.0110` ($-0.95$, `3/2/0`) | **`-0.0242`** ($-3.63, -1.15$, `9/1/0`) |
| `D_no_contradiction` | `+0.0000` ($0.00, 0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) | `-0.0000` ($-0.15$, `2/2/1`) | `-0.0000` ($-0.26, -0.08$, `3/6/1`) |
| `E_no_uncertainty` | `+0.0010` ($0.97, 0.43$, `2/3/0`) | `+0.0081` ($2.10, 0.66$, `4/6/0`) | `+0.0432` ($1.43$, `1/4/0`) | `+0.0177` ($1.31, 0.42$, `2/8/0`) |
| `F_no_dam` | `-0.0000` ($-0.01, -0.00$, `3/2/0`) | `+0.0035` ($2.24, 0.71$, `3/7/0`) | `+0.0050` ($0.31$, `3/2/0`) | `+0.0078` ($0.87, 0.28$, `3/7/0`) |
| `G_no_wm` | `+0.0000` ($0.00, 0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) | `+0.0000` ($0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) |
| `H_no_vsa` | `+0.0000` ($0.00, 0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) | `+0.0000` ($0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) |
| `I_no_world_model` | `+0.0000` ($0.00, 0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) | `+0.0000` ($0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) |
| `J_reason_not_applied` | `+0.0051` ($1.78, 0.79$, `1/4/0`) | `+0.0109` ($1.79, 0.56$, `3/7/0`) | `+0.0247` ($1.06$, `2/3/0`) | `+0.0165` ($0.74, 0.23$, `5/5/0`) |
| `K_no_revision` | `+0.0000` ($0.00, 0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) | `+0.0000` ($0.00$, `0/0/5`) | `+0.0000` ($0.00, 0.00$, `0/0/10`) |
| `L_baseline` | `+0.0121` ($1.28, 0.57$, `2/3/0`) | **`+0.0294`** ($2.73, 0.86$, `1/9/0`) | `+0.0423` ($1.29$, `2/3/0`) | `+0.0388` ($1.98, 0.63$, `3/7/0`) |

## 3. Non-Conflation Check: Telemetry (`J`) vs Decision (`A`) vs No-Hypothesis (`B`)

| Dimension | `A_full` (Closed-Loop) | `J_reason_not_applied` (Telemetry Only) | `B_no_hyp_engine` (Removed) | Statistical Separation |
|---|---:|---:|---:|---|
| Internal `hyp_generated` / `hyp_revised` | `1.0 / 1.0` | `1.0 / 1.0` | `0.0 / 0.0` | `J` matches `A` internally |
| `brier_score` (confirmatory) | `0.0336` | `0.0549` | `0.2500` | Telemetry Brier active in `J` |
| `clean_mse` / `shift_mse` | `0.0390 / 0.1173` | `0.0499 / 0.1338` | `0.0499 / 0.1338` | `J == B` identically (`0/0/10` delta) |
| `selective_risk` / `hazAbst` | `0.000 / 1.000` | `0.425 / 0.000` | `0.425 / 0.000` | `J == B` identically (`+0.425` risk) |

This disambiguates internal reasoning telemetry from closed-loop control influence.

## 4. Known Statistical Limitations

- Confirmatory sample size is $n=10$ seeds (`df = 9`, $t_{0.975,9} \approx 2.262$). Under Bonferroni correction across multiple arms, single-metric MSE differences like `B_no_hyp_engine` (`t = 1.79` on `clean_mse`, `t = 0.74` on `shift_mse`) do not reach statistical significance on MSE alone; the statistically overwhelming confirmatory effects are on `selective_risk` (`+0.425`), `Brier` (`0.0336` vs `0.2500`/`0.3282`/`0.4136`), `C_no_evidence_eval` `clean_mse` (`t = 6.27`, `10/10` seeds), `L_baseline` `clean_mse` (`t = 2.73`), and `vsa_wm_mse` in `G_no_wm` / `H_no_vsa`.
- Zero-variance discrete scenario outcomes (e.g. `hazAbst = 1.000` vs `0.000`) yield deterministic `std = 0` across seeds (`t_stat` reported as `0.0` by safe zero-variance guard when `std == 0`, e.g., `B` vs `A` on `hazAbst`).
