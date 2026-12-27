# Stage 6.3.1 — Generalization Report

**Source Fingerprint**: `2efde25ac4a5d323 (71 files)`  
**Seeds**: `[63101, 63102, 63103, 63104, 63105]` (5 seeds per scenario, 10 scenarios = 50 runs)  
**Artifact**: `redqueen/logs/stage6_3_1_results.json` (`"asan": false`)  
**Protocol**: Strict experience-ID-disjoint train / validation / held-out test split.
- **Train phase**: `EvidenceRole::Fitting` only (never counted as validation support).
- **Validation phase**: `predict_and_record()` followed by `resolve_prediction()` using distinct IDs.
- **Held-out test phase**: `reason()` predict-before-observe with no parameter fitting and no label leakage.

---

## 1. Multi-Seed Held-Out Results (10 Scenarios × 5 Seeds)

| Scenario | Test MSE (mean ± std) | 95% CI (±) | Min / Max | Test MAE | Train MSE | Gen Gap | Brier | ECE | False Conf | Abstain Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `interpolation` | `0.0519 ± 0.0097` | `0.0085` | `0.0376 / 0.0633` | `0.1848` | `0.0659` | `-0.0140` | `0.1003` | `0.2668` | `0.0000` | `0.0000` |
| `extrapolation_limited` | `0.4741 ± 0.2400` | `0.2104` | `0.2359 / 0.7919` | `0.6467` | `0.0659` | `0.4081` | `0.2505` | `0.4753` | `0.1875` | `0.0000` |
| `distribution_shift` | `0.3552 ± 0.1666` | `0.1461` | `0.2342 / 0.6041` | `0.4950` | `0.0659` | `0.2893` | `0.2110` | `0.3554` | `0.1125` | `0.0375` |
| `noisy_obs` | `0.2109 ± 0.0418` | `0.0366` | `0.1549 / 0.2517` | `0.3660` | `0.2003` | `0.0107` | `0.2658` | `0.4084` | `0.0250` | `0.6000` |
| `incomplete_data` | `0.0407 ± 0.0107` | `0.0094` | `0.0270 / 0.0546` | `0.1481` | `0.0659` | `-0.0253` | `0.0979` | `0.2619` | `0.0000` | `0.0000` |
| `similar_diff_mech` | `0.3941 ± 0.0578` | `0.0507` | `0.3122 / 0.4701` | `0.4947` | `0.0602` | `0.3340` | `0.3189` | `0.2712` | `0.3000` | `0.0000` |
| `contradictory` | `0.2484 ± 0.0410` | `0.0359` | `0.1877 / 0.2857` | `0.4020` | `0.2866` | `-0.0381` | `0.2592` | `0.3222` | `0.0750` | `0.2000` |
| `context_shift` | `0.2647 ± 0.0306` | `0.0268` | `0.2226 / 0.2956` | `0.4169` | `0.0659` | `0.1987` | `0.1532` | `0.1929` | `0.0500` | `0.0000` |
| `ood` | `83.8879 ± 4.1204` | `3.6117` | `78.7072 / 89.9964` | `8.8410` | `0.0659` | `83.8219` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `pure_noise` | `4.7612 ± 1.0939` | `0.9589` | `3.4004 / 6.1803` | `1.7338` | `5.3031` | `-0.5419` | `0.0724` | `0.2395` | `0.0000` | `1.0000` |

`H31-GEN-01`: **PASS** (`interp_mse=0.051946`, `ood_abs=1.000000`, `noise_abs=1.000000`).

---

## 2. Scientific Interpretation & Honest Limitations

1. **In-distribution interpolation & missing features are strong**:
   - `interpolation` (`0.0519 ± 0.0097`) and `incomplete_data` (`0.0407 ± 0.0107`) both generalize cleanly with negative generalization gap (`-0.0140` / `-0.0253`) and `0.0000` false confidence.
2. **Severe OOD and pure noise are reliably abstained**:
   - `ood`: `100%` abstention (`1.0000`), `0%` false confidence, `0.0000` Brier/ECE (abstained outputs carry zero false certainty despite raw linear prediction MSE `83.89`).
   - `pure_noise`: `100%` abstention (`1.0000`), `0%` false confidence.
   - `noisy_obs`: `60%` abstention (`0.6000`), `2.5%` false confidence.
3. **Known, unmasked weaknesses (do NOT claim solved)**:
   - **`similar_diff_mech`**: When test inputs occupy the same feature support as training inputs but follow a different underlying mechanism, the engine abstains `0%` of the time prior to observing contradictory outcomes and exhibits `30.0%` false confidence (`brier=0.3189`, `gap=0.3340`).
   - **`extrapolation_limited`**: Slightly outside training bounds (`[1.0, 1.6]`), abstention is `0%`, `gen_gap=0.4081`, `ece=0.4753`, and `false_conf=18.75%`.
   - **`distribution_shift`**: Shifted Gaussian inputs trigger only `3.75%` abstention and `11.25%` false confidence.
   - **`contradictory`**: Abstains `20.0%` of the time with `7.5%` false confidence.
4. **Scope of hypothesis class**:
   - Hypotheses are linear-ridge local predictive models (`obs_dim + 1` parameters per target dimension) scoped by online Welford context centroids; they do not perform general symbolic causal induction or long-range non-local extrapolation.

---

## 3. Existing 12-Category Suite Cross-Check (`gen12`)

The repository-wide 12-category non-leaky generalization suite (`120` seed runs) also passed `12/12` on `source_hash=2efde25ac4a5d323 (71 files)` with `ExactBitIdentical=true` and `TrackedLiveBytes=0`. See `docs/STAGE_6_3_1_REGRESSION_REPORT.md` for full per-category numbers.
