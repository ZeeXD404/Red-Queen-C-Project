# Red Queen — Iteration 3 Memory, Learning, Retention & Interference Audit

## 1. Associative Memory (`DenseAssociativeMemory`) Sensitivity Sweep (`F-06`, P1, CONFIRMED)

Iteration 2 noted `8D, p=6` failed (`0/10` hits) while `cat_03` (`64D, p=8`) achieved `1.000`, implicitly suggesting dimensionality explained the gap. **Probe 3 refutes that oversimplification.**

Exact experimental setup (10 seeds per row, unmodified source): 1 target key `k ~ N(0, I_d)` with random value `v ~ U[-1,1]^4`, plus `n_dist` near-duplicate distractors `k + N(0, noise_std^2 I_d)` with random values. Hit criterion: `MSE < 0.05`.

| `dim` | `p` | `n_dist` | `noise_std` | `max_cos` (mean) | DAM `mse` | DAM Hits | Exp Softmax `β=16` `mse` | Exp Hits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6 | 20 | 0.45 | 0.9766 | 0.3120 | **0/10** | 0.2520 | 1/10 |
| 8 | 16 | 20 | 0.45 | 0.9766 | 0.2731 | **0/10** | 0.2520 | 1/10 |
| 8 | 6 | 5 | 0.45 | 0.9421 | 0.3042 | **0/10** | — | — |
| 8 | 6 | 50 | 0.45 | 0.9832 | 0.3321 | **0/10** | — | — |
| 8 | 6 | 20 | 0.15 | 0.9969 | 0.3242 | **0/10** | 0.3178 | 0/10 |
| 8 | 6 | 20 | 0.70 | 0.9500 | 0.2968 | **0/10** | 0.1747 | 2/10 |
| 16 | 6 | 20 | 0.45 | 0.9516 | 0.3064 | **0/10** | 0.2364 | 0/10 |
| 32 | 6 | 20 | 0.45 | 0.9497 | 0.3478 | **0/10** | 0.2947 | 0/10 |
| **64** | **6** | **20** | **0.45** | **0.9423** | **0.3170** | **0/10** | **0.2615** | **0/10** |
| **64** | **8** | **20** | **0.45** | **0.9423** | **0.3099** | **0/10** | **0.2615** | **0/10** |

### Root-Cause Analysis
1. **Why `cat_03` passes (`100%`) while Probe 3 fails (`0/10`) even at `64D, p=8`:** `cat_03` stores **independent random vectors** (`cos ≈ 0`, so `cos^7 ≈ 0`), whereas Probe 3 stores **clustered near-duplicate distractors** (`cos ≈ 0.94–0.997`).
2. **Mathematical Mechanism (`associative_memory.cpp:147-150`):** Hetero-associative value readout computes a weighted average over *all* patterns using weight $w_\mu = \max(0, \xi_\mu \cdot s)^{p-1}$. At `cos = 0.9423` and `p = 8`, each distractor carries weight $0.9423^7 = 0.660$ vs $1.0$ for the exact target. With `20` distractors, distractors outweigh the target by roughly **13:1**. Raising `p` to 16 or switching to `exp(16 * cos)` only mildly sharpens the ratio (`exp(16 * 0.942) / exp(16) = 0.398`, still ~8:1 distractor dominance!).
3. **Additional DAM Defects:**
   - **Unsigned underflow (`associative_memory.cpp:74`):** `step - records_[i].timestamp_step` wraps to `~1.84e19` if `step < timestamp_step`.
   - **Uniform replay ignores surprise (`associative_memory.cpp:218`):** `consolidate_replay()` uses `rng_.next_u64() % count` despite storing `surprise_score`.
   - **Silent NaN key corruption (`associative_memory.cpp:60-61`):** `normalize_copy(NaN)` returns an all-zero vector (`norm > 1e-12` is false) while retaining `NaN` in `raw_key_pattern` (confirmed by Probe 5: `DAM_NAN_KEY_STORED_HIT=0, out_finite=1`).
   - **Fixed-step normalized gradient (`associative_memory.cpp:124`):** No diminishing step size or line search; can oscillate around attractor basins.
   - **Cost:** Linear `O(N * D)` scan per recall step (`recall_steps * max_patterns * key_dim`).
4. **Recommendation:** Add an inverse-temperature/top-k sparse readout mode (e.g., adaptive $\beta$ scaled to margin or top-1/top-k winner-take-all when `best_cos - second_cos` is small), guard `step >= timestamp_step`, validate `isfinite`, and implement prioritized surprise-weighted replay.

## 2. `exp4` L3 & Continual Learning Root-Cause Isolation (`F-02`, P0, CONFIRMED)

Prior Iteration 2 attributed `exp4` L3 failure (`0/5`, `L3_taskA_retention_mse=1.55564`) solely to global `active_hyp_`. **Probe 1 proves there are THREE interacting causes—starting with an ill-posed test design.**

- Task A: $f_A(x) = \sin(x_0) + 0.4 x_1$, $x \in [-1.4, 1.4]^4$
- Task B: $f_B(x) = 1.5\cos(x_0 x_2) - 0.7\tanh(x_1 - x_3)$, $x \in [-1.4, 1.4]^4$
- **Theoretical Oracle Conflict (50,000 Monte Carlo samples):**
  - $\mathbb{E}[(f_A - f_B)^2] = \mathbf{2.6349}$
  - $\mathbb{E}[f_A^2] = 0.5445$, $\mathbb{E}[f_B^2] = 1.8633$
  - **Minimum Bayes-optimal joint MSE (predicting $\frac{f_A+f_B}{2}$):** **`0.6587` > threshold `0.65`**!

| Experimental Condition (5 seeds) | Task A MSE (mean +- sd) | Task B MSE (mean +- sd) | Key Diagnostic Finding |
|---|---:|---:|---|
| `A_only` | `0.0094 +- 0.0075` | `1.8167 +- 0.3663` | Model learns A cleanly alone |
| `B_only` | `1.9409 +- 0.5726` | `0.1920 +- 0.0874` | Model learns B cleanly alone |
| `A->B (raw, same dist)` | **`1.5556 +- 0.5394`** | `0.3150 +- 0.0909` | Matches `exp4` L3 exactly |
| `A->B (reset_hyp)` | `1.1612 +- 0.4541` | `0.3524 +- 0.1392` | `active_hyp_` adds **`+0.3944`** error |
| `A->B (replay40)` | **`1.5556 +- 0.5394`** | `0.3150 +- 0.0909` | **IDENTICAL (0.0000 delta!) — proves `F-01`!** |
| `B->A (raw, same dist)` | `0.0094 +- 0.0170` | `1.0574 +- 0.2648` | Symmetric overwrite |
| `interleaved (same dist)` | `0.5632 +- 0.2324` | `0.6529 +- 0.1357` | Hits Bayes conflict floor (`~0.6587`) |
| `disjoint_AB (raw)` | `0.6943 +- 0.0661` | `0.3303 +- 0.0709` | Even on disjoint $x_0$, global `active_hyp_` hurts |
| `disjoint_AB (reset_hyp)` | **`0.5392 +- 0.1516`** | `0.4000 +- 0.1668` | Removing global override drops A MSE below `0.65` |
| `disjoint_AB (replay40)` | `0.6943 +- 0.0661` | `0.3303 +- 0.0709` | **IDENTICAL — `F-01` confirmed on disjoint domains!** |

### Conclusions
1. **Test Design Defect (`exp4` L3):** Evaluating Task A and Task B on identical `U[-1.4, 1.4]^4` inputs without any task/context identifier is mathematically impossible for any single-valued function $f(x)$ to pass `< 0.65` on both tasks simultaneously.
2. **Orphaned Consolidation (`F-01`):** `consolidate(40, 0.03)` has **zero effect** on `RedQueenAgent` predictions (see `ITERATION_3_COGNITIVE_ARCHITECTURE_AUDIT.md`).
3. **Global Single-Hypothesis Override (`F-02`):** Even on **disjoint** input domains (`x0 < -0.1` vs `x0 > 0.1`), `active_hyp_` (`red_queen_agent.cpp:1836-1844`) fitted on Task B overrides `final_pred[0]` during Task A probing (`0.6943` vs `0.5392`). Furthermore, `red_queen_agent.cpp:1805` drops all but the last 4 samples when post-revision MSE > 0.25, erasing older hypothesis evidence.

## 3. Working Memory, Representation & Online Learning

- **Working Memory (`working_memory.cpp:30, 41, 56`):** Gated Go/NoGo works cleanly (`test_stage4_memory` PASS). Defects: `std::clamp(NaN, 0.0, 1.0)` propagates NaN; `0 * Inf = NaN` in blend; `decay_step(active_maintain_boost)` allows unbounded salience growth if `boost > 0`.
- **Adaptive Representation (`cognitive_controller.cpp:81, 106-118`):** No `std::isfinite` guard; a NaN on `obs_count_==0` poisons `raw_mean_` permanently. Also `exp_b_rep_growth` passes only on dimension growth while utility is **lower** (`0.3328` vs fixed 2D `0.3630`), indicating post-growth weight initialization/warmup destabilizes `PbwmController`.
- **VSA Symbolic Memory (`vsa_reasoning.cpp:75-88, 108-126`):** `symbol()` grows unboundedly with no eviction policy; `cleanup()` is `O(|S| * d)` linear scan + full sort per query; `encode_relation()`/`AUTO_SUBGOAL` uses additive superposition (capped to norm `16.0` for `AUTO_SUBGOAL`, uncapped for `register_relation()`).
- **Isolated CLS (`test_stage4_memory` & `iter2`):** When directly probed (bypassing `RedQueenAgent`), `ComplementaryLearningSystem` replay *does* strongly reduce forgetting (`4.34e-6` vs `0.0292` in `test_stage4_memory`; `0.2361` vs `0.4449` over 10 seeds in `iter2`). The bug is integration (`F-01`), not the isolated CLS math.
- **Non-Stationary Adaptation (Iter 2, 10 seeds):** Strong online adaptation across 5 shift severities (beats frozen 9/10 on small/moderate, 10/10 on severe/sign-flip/gradual drift).
