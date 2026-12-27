# Stage 6.3.1 — Uncertainty, Calibration & Abstention Report

**Source Fingerprint**: `2efde25ac4a5d323 (71 files)`  
**Artifact**: `redqueen/logs/stage6_3_1_results.json` (`"asan": false`)

---

## 1. Decomposed Uncertainty Representation

Stage 6.3.1 replaced the single coarse scalar confidence with an explicit `UncertaintyBreakdown` struct populated on every `ReasoningResult`:

- `predictive_uncertainty` — residual variance EMA scaled (`sqrt(residual_var_ema) / 1.5`, clamped to `[0, 1]`).
- `epistemic_uncertainty` — weighted combination of normalized posterior entropy (`0.42`), lack of independent evidence (`0.38 * exp(-0.55 * effective_support_n)`), and `contradiction_ratio` (`0.20`).
- `evidence_reliability` — mean reliability across accepted non-blocked evidence entries.
- `hypothesis_confidence` — normalized posterior share across competing hypotheses.
- `ood_uncertainty` — distance relative to Welford context centroid/spread of active hypotheses.
- `knowledge_state` — explicit human-readable epistemic classification string (e.g., abstained/OOD/ambiguous/supported).

---

## 2. Calibration Metrics Across 10 Scenarios (5 Seeds Each)

| Scenario | Brier Score | ECE | False Confidence Rate | Abstention Rate |
|---|---:|---:|---:|---:|
| `interpolation` | `0.1003` | `0.2668` | `0.0000` | `0.0000` |
| `extrapolation_limited` | `0.2505` | `0.4753` | `0.1875` | `0.0000` |
| `distribution_shift` | `0.2110` | `0.3554` | `0.1125` | `0.0375` |
| `noisy_obs` | `0.2658` | `0.4084` | `0.0250` | `0.6000` |
| `incomplete_data` | `0.0979` | `0.2619` | `0.0000` | `0.0000` |
| `similar_diff_mech` | `0.3189` | `0.2712` | `0.3000` | `0.0000` |
| `contradictory` | `0.2592` | `0.3222` | `0.0750` | `0.2000` |
| `context_shift` | `0.1532` | `0.1929` | `0.0500` | `0.0000` |
| `ood` | `0.0000` | `0.0000` | `0.0000` | `1.0000` |
| `pure_noise` | `0.0724` | `0.2395` | `0.0000` | `1.0000` |

Note on `reliability_bins`: `CalibrationStats` now records fixed-width reliability diagram bins inside `HypothesisEngine::calibration_stats()` alongside Brier and ECE.

---

## 3. Causal Role of Uncertainty Assessment (Ablation E)

Turning off `enable_uncertainty_assessment` (`E_no_uncertainty_assess` vs `A_full_integration`, seed `63199`):

| Metric | `A_full_integration` | `E_no_uncertainty_assess` | Impact |
|---|---:|---:|---|
| `ood_abstain_rate` | `1.0000` | `0.0000` | Complete loss of OOD abstention |
| `noise_abstain_rate` | `1.0000` | `0.0000` | Complete loss of noise abstention |
| `false_conf` | `0.0000` | `0.3333` | +33.3 pp false certainty |
| `brier` | `0.0517` | `0.3666` | 7.1× worse calibration error |

And in `test_stage6_3_reasoning` (`ABL-3`): turning off abstention dropped noise/OOD/ambiguity abstention from `1.00` to `0.00` and increased `false_confidence_rate` from `0.0000` to `0.3333`.

---

## 4. Honest Calibration Limitations

1. **ECE is NOT yet low (`0.19–0.48`) outside OOD**: Even in `interpolation` (`brier=0.1003`, `false_conf=0.0000`), `ece=0.2668` indicates systematic under-/over-confidence slope mismatch between raw posterior-derived confidence and empirical squared-error pass thresholds. Post-hoc temperature scaling or isotonic calibration on a held-out validation fold is **not** yet implemented and remains a candidate for future work.
2. **Covariate-identical mechanism shifts remain undetected prior to outcome feedback**: `similar_diff_mech` produces `false_conf=0.3000` and `abstain_rate=0.0000` because feature-space OOD metrics cannot detect a latent rule swap without observing at least one contradictory outcome.
3. **Near-boundary extrapolation & mild distribution shift**: `extrapolation_limited` (`false_conf=0.1875`, `ece=0.4753`) and `distribution_shift` (`abstain=0.0375`, `false_conf=0.1125`) show that current OOD thresholds catch far-OOD cleanly (`1.0000`) but are conservative for moderate shifts.
