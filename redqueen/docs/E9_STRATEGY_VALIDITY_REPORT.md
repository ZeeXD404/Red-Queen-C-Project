# Stage 6.4.2.1 — E-9 Strategy Formation Validity Report

**Experiment ID:** `E-9_strategy_formation_valid`  
**Source Fingerprint:** `38fe7f4bf686f9f4e0c8532fc1e7771d4982a83a72058b59b8b6d90ed324f8cb` (`95` files)  
**Previous Stage 6.4.2 Grade:** `E3` (invalidated by construct-validity audit)  
**Stage 6.4.2.1 Honest Grade:** **`E1`** (downgraded — **no emergent E3 claim retained**)  
**Epistemic Status:** `independently reproducible within the project` (`redqueen/logs/emergence_validity_lab/{per_seed_results,summary_stats,heldout_confirmation}.json`); `not independently verified` by an external third party.

---

## 1. Construct-Validity Defects Identified in Stage 6.4.2

Auditing Stage 6.4.2's E-9 implementation revealed two fatal construct-validity defects:

1. **Target leakage before decision:** Stage 6.4.2 passed `target_p1` and `target_p2` directly inside `DeliberationInput::target` on every step, exposing the shifted hidden target before the agent acted and enabling direct supervised prediction-error adaptation rather than closed-loop strategy discovery.
2. **Invalid switch metric:** `strategy_switches` was previously computed from consecutive output vector L2 drift (`vec_l2_diff(r.output_prediction, prev) > 0.08`), which conflated numerical/weight drift with genuine behavioral strategy switching.

Because of those defects, the prior Stage 6.4.2 `E-9 = E3` result is **withdrawn** as invalid evidence for emergent strategy formation.

---

## 2. Repairs Applied in Stage 6.4.2.1

In `experiments/stage6_4_2_1_emergence_validity_lab.cpp` (verified by unit test `V-4_targetless_decision_channel_separation` in `tests/test_stage6_4_2_1_validity.cpp`):

- **Environment oracle separated from agent channel:** Zero `target_p1` / `target_p2` labels or hidden target vectors are supplied prior to the agent's decision. The environment oracle computes `next_obs`, transition outcomes, and reward only *after* the agent emits its action.
- **Authentic behavioral switch measurement:** Switching is measured from actual decision state: `chosen_strategy`, `matched_strategy_id`, `strategy_gains`, and `planned_action` (verified in `V-4`: `strat=1 strat_id=1 act_dim=2`).
- **Dynamic topology families:**
  - Main 20 paired seeds (`64210..64229`): `BypassedBridge`, `DiamondForkJoin`, `ParallelRedundant`.
  - Held-out 5 disjoint frozen seeds (`99200..99204`): unseen topology families `LadderDAG`, `AsymmetricMerge`, `BottleneckHub`.
- **Single-edge causal ablations:** Added `Cut_HypToPred`, `Cut_DamToPred`, and `Cut_MultiHopToPlanner` alongside `NoFeedback`, `NoCrossComponentInteraction`, `IsolatedComponents`, and `SimpleBaseline`.

---

## 3. Experimental Results

### 3.1 Main Suite (20 Paired Seeds: `64210..64229`)

| Arm | `n` | Mean | Median | Std | 95% CI | Failure Rate | `imm_mean` | `ret_mean` | `switches_mean` |
|---|---|---|---|---|---|---|---|---|---|
| `FullArchitecture` | 20 | **0.400** | 0.0 | 0.502625 | [0.20, 0.60] | 0.60 | 0.340516 | 0.258967 | 5.90 |
| `NoFeedback` | 20 | **0.600** | 1.0 | 0.502625 | [0.40, 0.80] | 0.40 | 0.341799 | 0.259221 | 6.00 |
| `NoCrossComponentInteraction` | 20 | 0.400 | 0.0 | 0.502625 | [0.20, 0.60] | 0.60 | 0.327972 | 0.274312 | 5.95 |
| `IsolatedComponents` | 20 | **0.600** | 1.0 | 0.502625 | [0.40, 0.80] | 0.40 | 0.341799 | 0.259221 | 6.00 |
| `SimpleBaseline` | 20 | **0.600** | 1.0 | 0.502625 | [0.35, 0.80] | 0.40 | 0.341799 | 0.259221 | 6.00 |
| `Cut_HypToPred` | 20 | 0.400 | 0.0 | 0.502625 | [0.20, 0.60] | 0.60 | 0.327972 | 0.274312 | 5.95 |
| `Cut_DamToPred` | 20 | 0.400 | 0.0 | 0.502625 | [0.20, 0.60] | 0.60 | 0.340516 | 0.258967 | 5.90 |
| `Cut_MultiHopToPlanner` | 20 | 0.400 | 0.0 | 0.502625 | [0.20, 0.60] | 0.60 | 0.340516 | 0.258967 | 5.90 |

Effect sizes (`FullArchitecture` vs baselines):
- Cohen's `d` vs `IsolatedComponents`: **`-0.382301`** (paired gain 95% CI: `[-0.40, 0.00]`)
- Cohen's `d` vs `NoCrossComponentInteraction`: **`0.000000`** (paired gain 95% CI: `[0.00, 0.00]`)

Per-topology breakdown on main seeds (`FullArchitecture` vs `IsolatedComponents`):

| Topology | `FullArchitecture` | `IsolatedComponents` |
|---|---|---|
| `BypassedBridge` | 4/6 (0.67) | 4/6 (0.67) |
| `DiamondForkJoin` | 3/7 (0.43) | 6/7 (0.86) |
| `ParallelRedundant` | 1/7 (0.14) | 2/7 (0.29) |

### 3.2 Held-Out Confirmation (5 Disjoint Seeds: `99200..99204`, Unseen Topologies)

| Arm | `n` | Mean | Std | 95% CI |
|---|---|---|---|---|
| `FullArchitecture` | 5 | 0.600 | 0.547723 | [0.20, 1.00] |
| `IsolatedComponents` | 5 | 0.200 | 0.447214 | [0.00, 0.60] |
| `NoCrossComponentInteraction` | 5 | 0.400 | 0.547723 | [0.00, 0.80] |

Although the small 5-seed held-out split happens to have `heldout_confirmed = true` (`Full=0.60` vs `Isolated=0.20`), the 20-seed main suite fails both `E2` and `E3` (`Full=0.40` < `Isolated=0.60`, `d_iso = -0.382`, `d_noint = 0.000`). The small held-out reversal has wide overlapping CIs (`[0.20, 1.00]` vs `[0.00, 0.60]`) and does **not** rescue the main result.

---

## 4. Scientific Interpretation & Grade

- **Finding:** Without leaked supervision targets, Red Queen's current closed-loop credit assignment across `HypToPred`, `DamToPred`, and `MultiHopToPlanner` does **not** outperform `IsolatedComponents` or `NoFeedback` on main dynamic strategy-switch topologies. All single-edge cuts yield `0.400`, identical to `FullArchitecture`.
- **Classification:** **`E1`** (switches occur behaviorally at `~5.90` switches/run, proving genuine switching machinery runs without target leakage, but cross-component emergence is **NOT proved** — `inconclusive / failed` for E2/E3).
- **Historical Preservation:** Prior Stage 6.4.2 raw JSONs and reports under `logs/emergence_causal_lab/` and `docs/EMERGENCE_CAUSAL_VALIDATION.md` remain untouched.
