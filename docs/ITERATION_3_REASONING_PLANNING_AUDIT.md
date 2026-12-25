# Red Queen — Iteration 3 Reasoning, Hypothesis, Prediction & Planning Audit

## 1. Prediction & Uncertainty Assessment

- **3-Way Neural Fusion (`PC_Net`, `CfC`, `e-prop`):** Weights adapt smoothly by inverse EMA error. On `stage11` `exp_11_6`, spiking pathway contributes decisively (`acc=1.0` vs `0.479` without spiking), and on `cat_04` CfC tracks Duffing dynamics accurately (`MSE=0.00297`, `8.87x` speedup vs RK4). On non-temporal smooth regression (Probe 2), however, spiking and CfC add slight noise compared to PC + `active_hyp_`.
- **Uncertainty Estimation:** `LatentWorldModel::estimate_prior_uncertainty()` uses prior latent variance + prior-posterior KL; `SelfEvaluator` tracks z-score surprise spikes. **Defect (`F-07`, P1):** `SelfEvaluator::evaluate()` flags `!state.is_valid()` as `anomaly_detected=true`, and `suggest_plasticity()` (`cognitive_controller.cpp:49-50`) converts *any* anomaly into a **`2.0x` learning rate boost**—doubling weight updates on corrupt NaN states (confirmed by Probe 5: `base=0.05 -> SUGGESTED_LR=0.1000`).
- **Predictive Coding Precision Assumption:** `predictive_coding.cpp:83` uses hardcoded isotropic unit precision (`0.5 * ||eps||^2`) rather than learned precision matrices $\Pi_l$.

## 2. Hypothesis Generation, Evaluation & Falsification

- **Single Global Hypothesis Limitation (`F-02`, P0, CONFIRMED):** `RedQueenAgent` maintains only one `active_hyp_` (`red_queen_agent.hpp:435`). When `active_hyp_.rolling_mse < 0.08` (or `has_scalar_probe`), lines `1836-1844` overwrite `final_pred[0]` with weight `1.0` (if `rolling_mse < 0.05` or `g_hyp > 0.35`) for **all** observations—even from a completely different task regime or disjoint input region (`disjoint_AB`: `0.6943` raw vs `0.5392` with `reset_hypothesis_state()`).
- **Multi-Hypothesis Comparison:** `MathProcessor` evaluates candidates internally using BIC and 4-fold CV, but `RedQueenAgent` does **not** maintain a context-indexed bank/ensemble of competing hypotheses across tasks.
- **Symbolic Destruction on Revision (`red_queen_agent.cpp:1805`):** When post-revision MSE > `0.25`, `hyp_obs_` and `hyp_ys_` drop all but the last 4 samples, causing abrupt loss of prior-regime context.
- **Formal Math & VSA Reasoning:** `MathProcessor` AST evaluation (`2*(3+4)=14`, `sqrt(5)` err `0.0`), root bisection, and finite-difference calculus pass cleanly and reject `1/0`, `log(-1)`, `exp(1000)`. `VsaReasoningEngine` passes zero-shot analogies (`Peso`, `alpha->beta`, `one->two`). Note that symbolic AST parsing and VSA binding are classic algorithmic primitives—not emergent reasoning.

## 3. Audit of Known Planning & Navigation Failures

### 3.1 `LatentWorldModel::estimate_segment_risk()` Anisotropic Kernel Bleed (`F-04`, P1, CONFIRMED)
- **Location:** `redqueen/src/simulation/world_model.cpp:1730-1763` (called with `samples=17` at `red_queen_agent.cpp:1894`).
- **Actual Equation:**
  $$R_{\text{seg}}(a, b; S) = \sum_{s=0}^{S-1} \max_{h \in \mathcal{H}:\, m(p_s)=m(h)} \mathbb{I}[d(p_s, h) < 0.42]\cdot \text{pen}_h \cdot \exp\!\left(-\frac{d(p_s, h)^2}{2 \cdot 0.16^2}\right)$$
- **Problems:**
  1. **Not normalized by sample count $S$:** Risk scales linearly with `samples` (`9` vs `17` samples nearly doubles risk for the exact same segment!).
  2. **Not weighted by segment length / arc-length integral $\int_0^1 \rho(p(\alpha)) \|b-a\|\,d\alpha$** and **ignores obstacle normal/directionality**.
  3. **Hardcoded spatial constants:** `0.42` cutoff and `0.16` Gaussian width are fixed regardless of observation scale.
- **Probe 4 Controlled Reproduction (thin horizontal wall at `y=0`, `x in [-0.6, 0.6]`, penalty `-10`):**

| Trajectory | Crosses Wall? | `samples=9` Risk | `samples=17` Risk |
|---|---|---:|---:|
| Parallel slide (`y=0.22`, `x: -0.8 -> +0.8`) | **NO** | **`1.5378`** | **`2.8163`** |
| Perpendicular crossing (`x=0`, `y: -0.8 -> +0.8`) | **YES** | `1.0018` | `1.9968` |

  Parallel non-crossing motion is penalized **+41% (`17` samples) to +53% (`9` samples) more heavily** than punching straight through the wall!

### 3.2 `enable_plasticity=false` Hazard Blindness (`F-05`, P1, CONFIRMED)
- **Location:** `redqueen/src/engine/red_queen_agent.cpp` (`deliberate_step()` skips `world_model_.record_transition()` when `enable_plasticity=false`).
- **Probe 4 Verification:** Feeding `prev_reward = -10.0` with `enable_plasticity=false` yields `has_hazard_samples() == 0`; with `enable_plasticity=true` yields `1`.
- **Impact:** During evaluation (`test_e`), repeated collisions cannot update the episodic hazard map or trigger replanning around newly discovered obstacles.

### 3.3 Re-Verification of `test_e` and `exp_g` Failures
- **`open_ended_discovery_suite` `test_e` (`FAIL`, 2/5, exit 2):** Reproduced verbatim. `rq_ret=-168.408 +- 125.595` vs `greedy=-296.054` vs **`no_sub_abl=-148.326`** (autonomous subgoals underperform no-subgoal ablation by `20.08` points!). Failed seeds:
  - `seed=9554`: `rq=-296.279 (d=1.4657)` (0 offline hazard samples along barrier).
  - `seed=9660`: `rq=-290.172 (d=1.42711)` (parallel-wall risk bleed).
  - `seed=9713`: `rq=-218.769 (d=1.43545)` (parallel-wall risk bleed).
- **`reengineering_lab --full` `exp_g` (`PASS` 19/20, `latch_rate=1.000`):** Reproduced verbatim. `mean_dist=0.128239`, `v2_ret=-13.2486 +- 8.3674` vs `no_sub_abl=-170.635` vs `greedy=-325.063`. Remaining failure: **`seed=114`** (`latch=1, dist=1.26685, ret_v2=-48.1985`). As required by scientific rigor, `latch=1` confirms discrete mode switching succeeded, **NOT** task completion.

### 3.4 Planning Runtime Cost
`test_e` required `31,960 ms` (5 seeds, ~6.4s/seed), `exp_d` `44,378 ms` (10 seeds, ~4.4s/seed), and `exp_g` `82,518 ms` (20 seeds, ~4.1s/seed). This is acceptable for desktop lab evaluation but too heavy for real-time closed-loop control on mid-range mobile CPUs without optimizing CEM/RK4/allocations.

## 4. Recommendations
1. Separate **online episodic observation/hazard recording** from **parametric weight plasticity** (e.g., `allow_world_graph_update` distinct from `enable_plasticity`) so test-time collisions inform replanning when desired.
2. Replace `estimate_segment_risk()` with a scale-normalized directional barrier/line-crossing estimator (e.g., check empirical transition edge crossings + normalized average risk scaled by segment length and local observation variance rather than unnormalized sum over `samples`).
3. Replace single global `active_hyp_` with a small **context-scoped hypothesis bank** gated by concept/input-region applicability (prototype distance + residual confidence).
