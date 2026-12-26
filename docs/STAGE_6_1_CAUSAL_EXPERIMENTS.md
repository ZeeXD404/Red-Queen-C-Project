# Stage 6.1 — Causal Experiments & Quantitative Verification

- **Artifact source**: `redqueen/logs/stage6_1_causal_results.json`
- **Test binary**: `redqueen/build/bin/test_stage6_1_active_memory` (`30 passed, 0 failed`)
- **Source fingerprint**: `9fd9606a4b345611 (62 files)`
- **Multi-seed protocol**: 5 deterministic seeds per causal experiment (`202611`, `202622`, `202633`, `202644`, `202655`)
- **Reproducibility**: Two consecutive runs diffed bit-identically (`S61_BIT_IDENTICAL=PASS`); `-mno-avx2` scalar build matched `30/30 PASS` with identical metrics.

---

## 1. Working Memory Unit Scenarios (`WM-1..WM-9`)

| ID | Scenario | Result | Observed Verification |
|---|---|---|---|
| WM-1 | Empty WM retrieval | PASS | `found=false`, `occupied_count()==0`, no ambiguity/conflict |
| WM-2 | Relevant keyed retrieval | PASS | Exact payload match (`L2 < 1e-12`), `sim > 0.99`, `conf = 0.92` |
| WM-3 | Irrelevant orthogonal query | PASS | Cleanly rejected (`found=false`) |
| WM-4 | High-salience distractor | PASS | Salience=10 distractor ignored; relevant slot 1 retrieved |
| WM-5 | Conflicting identical-key slots | PASS | `has_conflict=true`, `ambiguous=true` |
| WM-6 | Capacity saturation & eviction | PASS | `occupied=3`, high-salience slot 0 preserved across 6 writes |
| WM-7 | Memory update | PASS | Content, timestamp, and confidence replaced cleanly |
| WM-8 | Context change & expiry | PASS | Expired slot rejected (`max_age_steps=10`), fresh slot retrieved |
| WM-9 | Invalid decay & NaN input | PASS | Both throw `std::invalid_argument` |

---

## 2. VSA KB Scenarios (`VSA-1..VSA-9`) & SNR/Margin Calibration

| ID | Scenario | Result | Key Observation |
|---|---|---|---|
| VSA-1 | Single fact | PASS | `Clear`, `sim=1.000000`, `snr_z=45.254834` |
| VSA-2 | Repeated fact | PASS | `support_count=2`, `version=2`, `conf>0.95`, no duplicate vector blowup |
| VSA-3 | Same subject, distinct relations | PASS | Both relations resolve independently to `Clear` |
| VSA-4 | Same `(subj, rel)`, different object | PASS | `UnresolvedConflict`, 2 matching facts preserved |
| VSA-5 | Explicit conflict resolution | PASS | Restores `Clear`, `vsa_conflict_count()==0`, 3 total fact records retained |
| VSA-6 | Unknown subject/relation | PASS | `NoMatch`, **0** vocab entries added |
| VSA-7 | Asymmetric confidence (`0.99` vs `0.25`) | PASS | Still flagged `UnresolvedConflict` (no silent discard) |
| VSA-8 | Equal-weight interference (no fact meta) | PASS | Flagged `Ambiguous`/`Conflict` (`sim1=0.696672, sim2=0.696672, margin=0.000000`) |
| VSA-9 | Calibration sweep `K={1,5,10,20}` | PASS | 100% `Clear` top-1 at every `K` |

### Measured VSA SNR & Margin Calibration (`D = 2048`, `sigma = 0.022097`)

| Bundle Size `K` | Top-1 `Clear` Acc | Avg `top_sim` | Avg `margin` | Avg `snr_z` | Avg `calibrated_conf` |
|---:|---:|---:|---:|---:|---:|
| 1 | `1.0000` | `1.000000` | `0.966797` | `45.2548` | `0.900000` |
| 5 | `1.0000` | `0.435711` | `0.399222` | `19.7180` | `0.883269` |
| 10 | `1.0000` | `0.313779` | `0.270829` | `14.2000` | `0.885582` |
| 20 | `1.0000` | `0.228756` | `0.178808` | `10.3523` | `0.875609` |

---

## 3. DAM `energy()` & `log_abs_energy()` Numerical Stability (`p = 8`)

| Test | Input Overlap | `energy()` | `log_abs_energy()` | Result |
|---|---|---:|---:|---|
| DAM-E0 | Empty memory | `0.0` | `-inf` | PASS |
| DAM-E1 | `0.8` (normal) | `-0.02097152` | finite exact (`rel_err = 0.0`) | PASS |
| DAM-E2 | `1e-10` (tiny) | `-1.25e-81` (`rel_err = 0.0`) | `-186.28624898` | PASS |
| DAM-E3 | `1e-100` (extreme tiny) | `0.0` (IEEE underflow) | `-1844.14751594` (exact ordering `> -inf`) | PASS |
| DAM-E4 | `1e100` (huge) | `-DBL_MAX` (finite, no NaN/Inf) | `+1839.98863285` | PASS |
| DAM-E5 | `0.0` / `-0.9` | `0.0` | `-inf` | PASS |
| DAM-E6 | `NaN` | throws `std::invalid_argument` | — | PASS |

---

## 4. Causal Experiments (5 Seeds Each)

| Exp | Hypothesis Tested | Primary Quantitative Metrics | Result |
|---|---|---|---|
| **C4** | Working Memory actively drives `deliberate_step()` prediction, ignores irrelevant distractors, and guards conflicts | `normal_mse = 0.212888` vs `corrupt_rel_mse = 2.893844` (`rel_delta = 2.483292`); **`irr_delta = 0.000000`**; conflict guarded `5/5` seeds | **PASS** |
| **C5** | VSA KB actively steers `deliberate_step()` prediction via distributed unbinding with minimal background interference | `normal_mse = 1.020805` vs `removed_mse = 3.114524` (`delta = 1.508451`); 10 irrelevant facts `irr_delta = 0.009420` | **PASS** |
| **C2** | DAM detects conflicting updates, avoids silent overwrites, preserves versions, and supports explicit resolution | `TP=25, FP=0, FN=0, TN=75` (**`precision=1.000000`, `recall=1.000000`, `fpr=0.000000`**); agent guarded `5/5`; resolved `5/5` | **PASS** |
| **C6** | VSA conflict blocks blind bias before resolution and steers accurately after explicit resolution | Blocked before resolution `5/5`; resolved to `MODE_B` `5/5`; `post_mse = 1.617131` vs `wrong_mse = 3.579127` | **PASS** |
| **C7** | End-to-end closed loop (`input → store → retrieve → deliberate → conflict → resolve → consolidate → re-eval`) emits complete traces with zero observer divergence | `diag_complete = 5/5` (all 10 trace event types observed); **`zero_divergence = 5/5`** (bit-identical `OFF` vs `TRACE`) | **PASS** |

---

## Causal Conclusion
All five causal experiments establish measurable, non-zero, selective causal participation of Working Memory, VSA KB, and DAM inside `RedQueenAgent::deliberate_step()`, with explicit conflict guards and zero diagnostic perturbation.
