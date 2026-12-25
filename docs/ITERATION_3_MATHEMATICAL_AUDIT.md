# Red Queen — Iteration 3 Mathematical & Algorithmic Audit

This audit inspects actual implemented equations against numerical stability, mathematical consistency, and edge-case failure behavior. All defects below are verified directly in source and reproduced in Probe 4 / Probe 5.

---

## `M-01`: CfC Closed-Form Gate Violates $dt \to 0^+$ Initial-Condition Continuity (`F-10`, P1, CONFIRMED)
- **Location:** `redqueen/src/neural/cfc_cell.cpp:59-63`
- **Actual Equation:**
  $$r_i = \text{softplus}(f_{\text{raw},i}) \ge 0,\quad g_t = \sigma(-r_i \cdot \Delta t) \in (0, 0.5],\quad h_{\text{out}} = g_t \tanh(g_{\text{raw}}) + (1 - g_t)\tanh(h_{\text{raw}})$$
- **Problem:** Because $r_i \ge 0$ and $\Delta t > 0$, $-r_i \Delta t \le 0$, so **$g_t$ can never exceed `0.5`**. As $\Delta t \to 0^+$, $g_t \to \sigma(0) = 0.5$ instead of $1.0$ (or $0.0$), causing an **instantaneous discontinuous jump** to $\frac{1}{2}(\tanh(g_{\text{raw}}) + \tanh(h_{\text{raw}}))$ rather than preserving $h_{\text{in}}$!
- **Observed Proof (Probe 5):** `CFC_dt_1e-12_h0 = -0.1139` despite `h_in = [0,0,0,0]`.
- **Related Defect (`cfc_cell.cpp:156, 216`):** `ExactRK4LTC` mode silently skips backbone training (`if (cfg_.mode != ClosedFormCfC) return;`). Only the linear readout trains in LTC-RK4 mode.
- **Alternative:** Standard Hasani et al. (2022) interpolation $h_{\text{out}} = (1 - \alpha) h_{\text{in}} + \alpha \tanh(g_{\text{raw}})$ with $\alpha = 1 - e^{-r \Delta t} \in [0, 1)$, guaranteeing $h_{\text{out}}(\Delta t \to 0^+) = h_{\text{in}}$ and continuous semigroup consistency.

---

## `M-02`: `estimate_segment_risk()` Unnormalized Isotropic Sum (`F-04`, P1, CONFIRMED)
- **Location:** `redqueen/src/simulation/world_model.cpp:1730-1763`
- **Actual Equation:**
  $$R_{\text{seg}}(a, b; S) = \sum_{s=0}^{S-1} \max_{h:\, m(p_s)=m(h)} \mathbb{I}[d(p_s, h) < 0.42]\cdot \text{pen}_h \cdot \exp\!\left(-\frac{d(p_s, h)^2}{2 \cdot 0.16^2}\right)$$
- **Mathematical Flaw:** Discrete Riemann sum **omits both $\Delta \alpha = 1/S$ and arc-length element $\|b - a\|$** and lacks normal/directional barrier geometry. Consequently, parallel proximity inflates risk linearly with sample count and dwell time near the barrier.
- **Observed Proof (Probe 4):** Parallel non-crossing slide (`y=0.22`): `2.8163` (17 samples) / `1.5378` (9 samples) vs perpendicular wall crossing (`x=0`): `1.9968` (17 samples) / `1.0018` (9 samples) — **+41% to +53% error inversion**.
- **Alternative:** Normalize by sample count and test empirical line-segment intersections against recorded high-penalty crossing edges (`prev_obs -> next_obs`), separating clearance margin penalty from actual crossing probability.

---

## `M-03`: DAM Polynomial Value Readout Lacks Selectivity Under High Cosine Overlap (`F-06`, P1, CONFIRMED)
- **Location:** `redqueen/src/memory/associative_memory.cpp:109-152`
- **Actual Equation:**
  $$\hat{v}(s) = \frac{\sum_{\mu=1}^M \max(0, \xi_\mu \cdot s)^{p-1} v_\mu}{\sum_{\mu=1}^M \max(0, \xi_\mu \cdot s)^{p-1}}$$
- **Analysis:** For $K$ noisy distractors at cosine similarity $\rho = 0.94$–$0.997$, signal-to-distractor ratio is $\frac{1}{K \rho^{p-1}} \ll 1$ for $p \in [6, 16]$ and $K = 20$. Even exponential softmax $\beta = 16$ gives $K e^{-\beta(1-\rho)} \approx 20 e^{-0.92} \approx 8.0$ (Probe 3: `0/10` hits across `8D, 16D, 32D, 64D`).
- **Additional Defect (`associative_memory.cpp:124`):** Normalized gradient ascent $s \leftarrow \text{norm}(s + \frac{\eta}{\|g\|} g)$ uses fixed step size $\eta$ with no diminishing schedule or Armijo check, risking limit-cycle oscillation around attractors.
- **Alternative:** Sparse top-$k$ / margin-adaptive inverse temperature $\beta = \beta_0 / \max(\epsilon, 1 - \rho_{(2)})$ or learned contrastive key projection to enforce angular separation.

---

## `M-04`: `linalg` NaN / Overflow / Underflow Gaps (`F-14`, P2, CONFIRMED)
- **Location:** `redqueen/src/math/linalg.cpp:63-72, 205-214`; `include/redqueen/math/activations.hpp:105-120`
- **Defects Verified in Probe 5:**
  - `clip_norm`: `if (norm > max_norm && norm > 0.0)` skips `NaN` (`NaN` remains `NaN`).
  - `l2_norm(1e200)` overflows to `Inf`; `cosine_similarity(1e200, 1e200)` returns `Inf / Inf = -NaN`.
  - `l2_norm(1e-200)` underflows to `0.0`.
  - `log_sum_exp`: all-`-Inf` input computes `-Inf - (-Inf) = NaN`; `NaN` input is silently dropped unless it appears first.
- **Alternative:** Max-abs scaling inside `l2_norm` / `cosine_similarity` (BLAS `dnrm2` style) and explicit `!std::isfinite(norm)` guard in `clip_norm`.

---

## `M-05`: `SelfEvaluator`, `PredictiveCoding`, `CfC`, `e-prop` NaN Dynamics (`F-07`, P1, CONFIRMED)
- **`SelfEvaluator` (`cognitive_controller.cpp:42, 49-50`):** Flags `!state.is_valid()` as `anomaly_detected`, then computes `boost = 2.0`, **doubling LR on NaN/Inf corruption** (`0.05 -> 0.10`). Should set `learning_rate = 0.0` when `!state.is_valid()`.
- **`e-prop` (`eprop_rnn.cpp:104, 119, 135`):** `diff >= 0.0 ? 1.0 : 0.0` silently swallows `NaN` into spike `0.0`, leaving `out_pred` finite while poisoning `eps_v_in_` and `e_in_` and driving `fr_after` to **`0.0000`** (Probe 5).
- **`PredictiveCoding` (`predictive_coding.cpp:83, 182-263`):** Hardcodes unit isotropic precision $\Pi_l = I$ (no learned precision weighting despite "free-energy" terminology); `structural_reorganize()` only handles `layer_dims[1]` (ignores depth > 3) and perturbs `weights_[0]` with non-zero noise immediately on growth.
- **`CfC Adam` (`cfc_cell.cpp:338`):** Computes `gi = std::clamp(g[i], -5.0, 5.0) + wd * w[i]` (coupled L2 after clamping instead of decoupled AdamW; `std::clamp` UB/NaN risk if `g[i]` is `NaN`).

---

## `M-06`: `WorldModel` RLS Initialization Inconsistency & Covariance Bounds (`OBSERVED`)
- **Location:** `redqueen/src/simulation/world_model.cpp:81, 86, 101, 183, 303, 1536`
- Iteration 2 correctly fixed element-wise clamping to exact symmetrization + congruence scaling $P \leftarrow DPD$ (preserving PSD). However:
  - Cold `reset_state()` initializes `rls_P_ = 5.0 * I`, whereas warm `observe_initial()` and non-finite reset initialize `rls_P_ = 0.25 * I` (a 20x jump in initial gain!).
  - `dyn_P_` resets to `5.0 * I` with cap `10.0`, while `rls_P_` caps at `2.0`.
  - No `std::isfinite` guard exists on `record_transition()` inputs (`prev_obs`, `action`, `next_obs`, `reward`) before updating `obs_mean_`/`rew_mean_`/`dyn_W_`.

---

## `M-07`: Computational & Memory Complexity Hotspots
- `DenseAssociativeMemory::recall_full`: $O(S_{\text{recall}} \cdot N_{\text{pat}} \cdot D)$ linear scan (no ANN/KD/HNSW index).
- `VsaReasoningEngine::cleanup`: $O(|V| \cdot D + |V| \log |V|)$ per query (full sort over unbounded vocabulary).
- `LatentWorldModel` `dyn_P_` / `rls_P_`: $O(F^2)$ per transition step (`F = 1 + 2*obs_dim + action_dim`), acceptable at `obs_dim=4..32`, prohibitive at raw high-D sensory inputs (vision/audio) without low-rank/diagonal approximation or encoder bottleneck.
- `math::rk4_step` (`calculus.hpp:36`): `5` heap allocations per substep; with `substeps` clamped up to `4096` (`cfc_cell.cpp:90`), a single stiff LTC call can perform up to **`20,480` aligned heap allocations**.
