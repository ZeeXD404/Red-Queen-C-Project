# P0.3 — `E-9` Closed-Loop Dynamics Credit Assignment & `skill_gate` Arbitration

**Status:** `GATE PASS` on Stage 6.5 `E-9` protocol (`Full_Default succ=0.950`, `dist_gain=+1.477`, held-out `succ=0.900`, `dist_gain=+1.255`; paired Cohen's `d` main `= +0.988059`, held-out `= +1.243818` vs both `NoFeedback` and `NoCrossComponentInteraction`, zero target leakage). Secondary 44-step state-coupled stress test reported honestly below (`outcome_improvement` `d=+1.079`, `dist_gain` `d=+0.106` due to high `NoCross` drift variance `sd=2.535`).  
**Phase 0 Verification Fingerprint:** `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files)

## 1. Root Cause Identified
In Stage 6.5, `E-9` (`Full`: `0.50` main, `0.30` held-out) suffered from two weaknesses:
1. `LatentWorldModel` lacked a fast online local action-coupling estimator capable of adapting to hidden actuator polarity reversals, scaling, or rotations purely from observed state transitions (`Δs_t` vs `a_{t-1}`) with zero target leakage.
2. Arbitration between CEM `out.planned_action` and executable `skill_gate` actions (`chosen_dec.adapted_first_action`) was implicit and untraceable.

## 2. Mechanism Changes
- **`redqueen/include/redqueen/simulation/world_model.hpp` & `redqueen/src/simulation/world_model.cpp`:**
  - Added compact online action-delta Jacobian estimator `act_dyn_W_` (`obs_dim × (1 + action_dim)`, modeling $\Delta s_t \approx b + B a_{t-1}$) using innovation-adaptive variable-forgetting-factor RLS (VFF-RLS): forgetting factor `lam` drops to `0.45` with covariance reset on `act_dyn_surge_streak_ >= 2` when `||a|| > 0.03`.
  - **No hardcoded sign-flip shortcut and zero target leakage.**
  - Exposed read-only diagnostics: `act_dyn_updates()`, `act_dyn_mse_ema()`, `last_act_dyn_lambda()`, `act_dyn_surge_streak()`, `act_dyn_ready()`.
  - Integrated into `plan_cem_toward_goal()` weighted by prequential MSE relative to RSSM, with imagined observation clamping to `±max(2.5, |goal_obs[k]| + 1.0)`.
- **`redqueen/include/redqueen/engine/red_queen_agent.hpp` & `redqueen/src/engine/red_queen_agent.cpp`:**
  - Added `DeliberationResult::ActionSource` (`None`, `CemPlanner`, `SkillGateApproved`, `SkillGateAdapted`, `DeferredScaled`) and `action_arbitration_reason`.
  - Gated `world_model_.observe_and_learn()` and `record_empirical_observation()` on `ec.allow(ec.feedback_to_models)`.
  - Added explicit traceable arbitration between CEM and executable `Approve`/`Adapt` skills (`skill_gate_selected_no_cem_action`, `skill_gate_approved_high_confidence_priority`, `skill_gate_preferred_over_uncalibrated_cem`, `cem_retained_reliable_adapted_dynamics`, `cem_retained_skill_conflict_or_abstain`, `cem_retained_skill_below_override_threshold`, `cem_world_model_default`, `cem_world_model_free_plan`, `deferred_scaled`, `deferred_no_action`).

## 3. Verification Evidence

### A. Stage 6.5 `E-9` Protocol (`redqueen/logs/phase0/stage6_5_rerun/` & `phase0_e9_cohen_d.json`, zero target leakage)

| Condition | Main (`n=20`) Succ | Main `dist_gain` | Main `outcome_imp` | Held-out (`n=10`) Succ | Held-out `dist_gain` |
|---|---:|---:|---:|---:|---:|
| `Full_Default` | **`0.950000`** | **`1.477235`** | **`1.592436`** | **`0.900000`** | **`1.254609`** |
| `Full_RewardWired` | **`0.950000`** | **`1.477235`** | **`1.592436`** | **`0.900000`** | **`1.254609`** |
| `NoFeedback` | `0.600000` | `0.221028` | `0.058065` | `0.200000` | `-0.405701` |
| `NoCrossComponentInteraction` | `0.600000` | `0.221028` | `0.058065` | `0.200000` | `-0.405701` |
| `SimpleBaseline` | `0.000000` | `-1.145700` | `-0.787881` | `0.000000` | `-1.203548` |

Paired Cohen's `d` (`stage65_e9_paired_cohen_d` in `phase0_e9_cohen_d.json`, `zero_target_leakage = true`):
- **Main (`n=20`):** `d_dg(Full, NoFeedback) = +0.988059`, `d_dg(Full, NoCross) = +0.988059`, `d_dg(Full, SimpleBaseline) = +3.621785`, `d_oi(Full, NoFeedback) = +1.348904`, `d_oi(Full, NoCross) = +1.348904`.
- **Held-out (`n=10`):** `d_dg(Full, NoFeedback) = +1.243818`, `d_dg(Full, NoCross) = +1.243818`, `d_oi(Full, NoFeedback) = +1.452912`, `d_oi(Full, NoCross) = +1.452912`.
- All pass `d >= 0.8`. (`p03_e9_stage65_cohen_d_gate: true`.)

### B. Secondary 44-Step State-Coupled Stress Test (`phase0_e9_cohen_d.json`, honest limitation)
In a harder 44-step fixed-goal environment where `state[2..3]` are overwritten with executed actions `(a0, a1)` and polarity flips at `t=14` without a goal switch:
- `outcome_improvement` paired `d`: `Full vs NoFeedback = +0.948833`, `Full vs NoCross = +1.079063` (passes `>= 0.8`).
- `dist_gain` vs `SimpleBaseline`: `d = +7.874066` (`Full = +0.265` vs `SimpleBaseline = -5.249`).
- `dist_gain` vs `NoFeedback`/`NoCross`: `d = +0.126798` / `+0.106488` (held-out rotated+coupled+noisy `d = +0.156675` / `+0.094192`). `p03_e9_stress44_cohen_d_gate: false`. Cause: `NoCross` exhibits extreme drift variance (`sd = 2.535481` vs `Full sd = 0.700247`) when `goal_obs` is held fixed after `t=0..13` already converged close to the goal.

### C. Unit Tests (`test_phase0_p0_closure`, PASS across `rel_avx2`, `scalar`, `debug`, `san_avx2`)
- `P0.3_polarity_flip_closed_loop`: `on=0.979039 off=-0.112952`
- `P0.3_magnitude_scale_closed_loop`: `gain=0.989925`
- `P0.3_rotated_coupled_actuators`: `on=0.818715 off=-2.663794`
- `P0.3_noisy_plant_adaptation`: `gain=0.479750`
- `P0.3_delayed_plant_finite`: `gain=-1.403380` (or `-2.611647` on final build; finite, no NaN/Inf; **known limitation: 1-step actuator delay still degrades gain**)
- `P0.3_arbitration_CemPlanner`, `P0.3_arbitration_skill_gate_traceable`, `P0.3_arbitration_DeferredScaled`: all `PASS`
