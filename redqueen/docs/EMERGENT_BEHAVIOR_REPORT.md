# Emergent Behavior Experimental Lab Report (Stage 6.4.1)

**Snapshot source fingerprint:** `c680fce8ca9bdc5cb4f1bc7c0bde3c365cfd8d8a0e928180800c411991e50984` (`91` files)  
**Seeds tested:** `[64111, 64112, 64113]` (deterministic, `n=3` per arm per experiment)  
**Control/Ablation arms:** 10 arms (`FullArchitecture`, `NoWorkingMemory`, `NoEpisodicMemory`, `NoHypothesisEngine`, `NoMultiHopReasoning`, `NoStructuralTransfer`, `NoOutcomeFeedback`, `IsolatedComponents`, `NoCrossComponentInteraction`, `SimpleRuleBaseline`)  
**Raw artifacts:** `logs/emergence_lab/emergence_lab_raw.json`, `logs/emergence_lab/emergence_lab_summary.json`

---

## Grading Rubric (Strict Scientific Honesty)

An audit of `experiments/stage6_4_1_emergence_lab.cpp` tightened `classify_emergence()` from a lenient `||` rule to a strict `&&` rule so single-component capabilities are **never** inflated into emergence claims:

- **E0 (No evidence / baseline-equivalent):** `Full < 0.25` OR (`Full - Isolated <= 0.01` AND `Full - SimpleRule <= 0.01`).
- **E1 (Explicitly engineered / single-component capability):** Beats `SimpleRuleBaseline`, but `Full - Isolated < 0.15` (a single uncoupled component solves the task).
- **E2 (Weak / interaction-dependent emergence):** `Full >= 0.50` AND `Full - Isolated >= 0.15` AND `Full - SimpleRule >= 0.20`.
- **E3 (Strong reproducible emergence on held-out topologies):** Held-out tested, `full_std <= 0.15`, `Full - Isolated >= 0.30`, `Full - NoCrossInteract >= 0.10`, AND `Full - SimpleRule >= 0.30`.
- **E4 (Open-world uncontrolled generalization):** Not claimed; outside the scope of closed deterministic simulation.

**Overall Finding:** **ZERO experiments achieved E3 or E4.** Two experiments (`E-7`, `E-8`) met strict **E2** criteria (beating both `IsolatedComponents` and `SimpleRuleBaseline`), four (`E-1`, `E-2`, `E-4`, `E-6`) were honestly downgraded to **E1** (driven by `MultiHopReasoner` alone), and two (`E-3`, `E-5`) were honestly graded **E0** (binary task success saturated at `1.0` for `SimpleRuleBaseline` too, though secondary prediction accuracy showed measurable gains).

---

## Summary Matrix (`task_success` Mean Across 3 Seeds)

| Exp | Grade | Held-Out | Full | Std | NoWM | NoDAM | NoHyp | NoMH | NoTr | NoFB | Iso | NoInt | SimpleRule |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `E-1` | **E1** | yes | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | **0.000** | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `E-2` | **E1** | yes | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | **0.000** | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `E-3` | **E0** | no | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `E-4` | **E1** | yes | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | **0.000** | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `E-5` | **E0** | yes | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `E-6` | **E1** | no | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | **0.000** | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `E-7` | **E2** | no | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **0.000** | 1.000 | **0.000** |
| `E-8` | **E2** | yes | 0.667 | 0.000 | 0.667 | **0.333** | **0.333** | **0.333** | **0.333** | 0.667 | **0.000** | 0.667 | **0.000** |

---

## Per-Experiment Scientific Analysis

### E-1: Unprogrammed Combination (`E1`)
1. **Behavior tested:** Combining WM context, DAM episodic seed, structural schema, and multi-hop reasoning on a held-out `BypassedBridge` topology without an end-to-end scripted solution.
2. **Test conditions:** Seed-dependent held-out `BypassedBridge` (`EnvRegime::NovelTopology`).
3. **Interacting mechanisms:** WM, DAM, HypothesisEngine, MultiHopReasoner, StructuralAdapter, PC feedback (`component_count = 8` on Full vs `3` on Isolated/SimpleRule).
4. **Full architecture result:** `task_success = 1.000`, `prediction_accuracy = 0.981`, `memory_utilization = 1.00`, `feedback_changed_behavior = true`.
5. **Ablation:** Removing `MultiHopReasoning` drops `task_success` to `0.000`. All other single ablations and `IsolatedComponents` stay at `1.000` on binary `task_success`, though `IsolatedComponents` drops `prediction_accuracy` from `0.981` to `0.893` (`SimpleRuleBaseline`: `0.849`).
6. **Held-out topology:** Tested on distinct `BypassedBridge` signature.
7. **Counterfactual proof:** `NoMultiHopReasoning = 0.000` proves `MultiHopReasoner` is causally necessary for task success; WM/DAM improve secondary prediction accuracy by `+0.088` over `IsolatedComponents`.
8. **Hardcoded behavior audit:** `EXPLICITLY ENGINEERED BEHAVIOR` — beam search over typed relations solves the path metric independently of WM/DAM/Transfer.
9. **Limitations:** Binary `task_success` only checks path discovery, failing to separate memory-aided accuracy gains from path search.
10. **Honest classification:** **E1** (single-component multi-hop capability; secondary continuous accuracy gain from memory coupling warrants tighter joint-objective tasks in future work).

### E-2: Novel Composition (`E1`)
1. **Behavior tested:** Multi-hop path composition over unseen graph topology.
2. **Test conditions:** Held-out distinct graph topology via `NovelEnvironmentGenerator`.
3. **Interacting mechanisms:** MultiHopReasoner, beam search, type/precondition checks.
4. **Full architecture result:** `task_success = 1.000`, `std = 0.000`.
5. **Ablation:** `NoMultiHopReasoning = 0.000`, `SimpleRuleBaseline = 0.000`; `IsolatedComponents = 1.000`, `NoCrossComponentInteraction = 1.000`.
6. **Held-out topology:** Yes (distinct canonical topology signature).
7. **Counterfactual proof:** Disabling multi-hop drops success `1.000 -> 0.000`.
8. **Hardcoded behavior audit:** `EXPLICITLY ENGINEERED BEHAVIOR` (engineered bounded beam search).
9. **Limitations:** Secondary prediction/memory channels were not exercised in this task (`mem=0.00`, `pred=0.000`).
10. **Honest classification:** **E1**.

### E-3: Self-Organized Strategy (`E0`)
1. **Behavior tested:** Strategy adaptation across repeated environment steps.
2. **Test conditions:** Closed-loop sequential environment (non-held-out).
3. **Interacting mechanisms:** Predictive coding plasticity + outcome feedback + hypothesis weighting.
4. **Full architecture result:** `task_success = 1.000`, `prediction_accuracy = 0.994` (`feedback_changed_behavior = true`).
5. **Ablation:** All 10 arms including `SimpleRuleBaseline` achieved `task_success = 1.000`; secondary `prediction_accuracy` was `0.994` (Full) vs `0.976` (Isolated) vs `0.974` (NoInteract) vs `0.963` (SimpleRule).
6. **Held-out topology:** No.
7. **Counterfactual proof:** None on primary binary metric (`gain = 0.000`). Modest `+0.031` prediction accuracy advantage over `SimpleRuleBaseline`.
8. **Hardcoded behavior audit:** Task threshold is too easy; a simple rule saturates binary success.
9. **Limitations:** Severe ceiling effect masks potential strategy differences.
10. **Honest classification:** **E0** (no emergent advantage over baseline on primary metric).

### E-4: Adaptive Behavior (`E1`)
1. **Behavior tested:** Adaptation under dynamic mid-run shift / constraint change on held-out topology.
2. **Test conditions:** Held-out scenario with dynamic edge/constraint shift.
3. **Interacting mechanisms:** MultiHopReasoner precondition re-evaluation + feedback (`feedback_changed_behavior = true`).
4. **Full architecture result:** `task_success = 1.000`, `std = 0.000`.
5. **Ablation:** `NoMultiHopReasoning = 0.000`, `SimpleRuleBaseline = 0.000`; `IsolatedComponents = 1.000`, `NoCrossComponentInteraction = 1.000`.
6. **Held-out topology:** Yes.
7. **Counterfactual proof:** Multi-hop search is causally necessary (`1.000 -> 0.000` when disabled), while `SimpleRuleBaseline` fails.
8. **Hardcoded behavior audit:** `EXPLICITLY ENGINEERED BEHAVIOR` — replanning over updated edges is driven by the deterministic graph search algorithm.
9. **Limitations:** `IsolatedComponents` leaves `MultiHopReasoner` enabled, so single-component re-search already scores `1.000`.
10. **Honest classification:** **E1**.

### E-5: Spontaneous Relation Discovery (`E0`)
1. **Behavior tested:** Discovering latent relational structure across held-out contexts.
2. **Test conditions:** Held-out scenario.
3. **Interacting mechanisms:** Predictive coding, hypothesis evaluation, episodic traces.
4. **Full architecture result:** `task_success = 1.000`, `prediction_accuracy = 0.983` (`feedback_changed_behavior = true`).
5. **Ablation:** All 10 arms scored `task_success = 1.000` on binary metric, while `prediction_accuracy` was `0.983` (Full) vs `0.981` (Isolated/NoInteract) vs `0.825` (SimpleRule, **`+0.158` gap**).
6. **Held-out topology:** Yes.
7. **Counterfactual proof:** Primary binary metric shows zero separation (`E0`). Secondary continuous prediction accuracy shows substantial separation vs `SimpleRuleBaseline`, though `IsolatedComponents` matches `Full` (`0.981` vs `0.983`).
8. **Hardcoded behavior audit:** Binary pass threshold is overly permissive; continuous MSE separation exists between learned predictor and simple rule baseline.
9. **Limitations:** Task does not require unscripted symbolic edge induction.
10. **Honest classification:** **E0**.

### E-6: Goal Recomposition (`E1`)
1. **Behavior tested:** Discovering a 3-hop intermediate subgoal chain (`start -> key -> door -> goal`) when a direct high-confidence shortcut fails its precondition (`door_open`), with zero subgoal list supplied.
2. **Test conditions:** Procedural precondition-gated causal graph (non-held-out).
3. **Interacting mechanisms:** `MultiHopReasoner` precondition/effect state tracking + beam search.
4. **Full architecture result:** `task_success = 1.000`, `std = 0.000`.
5. **Ablation:** `NoMultiHopReasoning = 0.000`, `SimpleRuleBaseline = 0.000`; `IsolatedComponents = 1.000`, `NoCrossComponentInteraction = 1.000`.
6. **Held-out topology:** No.
7. **Counterfactual proof:** Removing multi-hop search collapses success `1.000 -> 0.000`.
8. **Hardcoded behavior audit:** `EXPLICITLY ENGINEERED BEHAVIOR` — explicit precondition/effect propagation in `MultiHopReasoner`.
9. **Limitations:** Single-mechanism solution; does not depend on WM, DAM, or structural transfer.
10. **Honest classification:** **E1**.

### E-7: Memory-Driven Behavior (`E2` — Redundant Dual Memory)
1. **Behavior tested:** Comparing pre-outcome prediction MSE under `empty`, `relevant`, `conflicting`, and `noisy` memory conditions.
2. **Test conditions:** Identical observation key with controlled memory contents across 4 conditions (non-held-out).
3. **Interacting mechanisms:** Working Memory + Dense Associative Memory (DAM) feeding Predictive Coding.
4. **Full architecture result:** `task_success = 1.000`, `memory_utilization = 1.00`, `prediction_accuracy = 0.988`.
5. **Ablation:** `NoWorkingMemory = 1.000`, `NoEpisodicMemory = 1.000`, **`IsolatedComponents = 0.000`** (`pred = 0.592`), **`SimpleRuleBaseline = 0.000`** (`pred = 0.592`).
6. **Held-out topology:** No.
7. **Counterfactual proof:** Removing *either* WM or DAM leaves the alternate memory pathway active (`1.000`); removing *both* (`IsolatedComponents`) collapses `task_success` `1.000 -> 0.000` and drops `prediction_accuracy` by **`-0.396`**.
8. **Hardcoded behavior audit:** Real memory retrieval drives prediction error deterministically; however, WM and DAM act as **redundant** rather than strictly synergistic pathways here, and `NoCrossComponentInteraction` still stayed at `1.000` because WM/DAM directly inform prediction even when reasoning-to-decision gating is disabled.
9. **Limitations:** Non-held-out single-key test; `gain_vs_no_interact = 0.000`, so cannot be upgraded to E3.
10. **Honest classification:** **E2** (real memory-driven redundant multi-pathway behavior; not E3).

### E-8: Cross-Component Interaction (`E2` — Honest Partial Success)
1. **Behavior tested:** Simultaneous evaluation of three coupled triads on a held-out `AsymmetricMerge` (`EnvRegime::OutOfDistribution`) topology:
   - Triad 1: DAM + HypothesisEngine + Planning
   - Triad 2: VSA + MultiHopReasoner + StructuralAdapter
   - Triad 3: WM + Prediction + Outcome Feedback
2. **Test conditions:** Held-out `AsymmetricMerge` OOD topology, 2 sequential `deliberate_step()` calls, 3 seeds.
3. **Interacting mechanisms:** All 8 traced components active (`component_count = 8` on Full vs `3` on Isolated/SimpleRule).
4. **Full architecture result:** `task_success = 0.667` (`2/3` triads passed), `std = 0.000`, `memory_utilization = 1.00`, `prediction_accuracy = 0.972`, `feedback_changed_behavior = true`.
5. **Ablation:**
   - `NoEpisodicMemory`: **`0.333`** (`-0.333`)
   - `NoHypothesisEngine`: **`0.333`** (`-0.333`)
   - `NoMultiHopReasoning`: **`0.333`** (`-0.333`)
   - `NoStructuralTransfer`: **`0.333`** (`-0.333`)
   - `IsolatedComponents`: **`0.000`** (`pred = 0.836`, `mem = 0.00`, `comp = 3`)
   - `SimpleRuleBaseline`: **`0.000`** (`pred = 0.768`, `mem = 0.00`, `comp = 3`)
   - `NoCrossComponentInteraction`: `0.667` (same score — Triad 3 failed in both Full and NoInteract!)
6. **Held-out topology:** Yes (`AsymmetricMerge`, OOD).
7. **Counterfactual proof:** **Four separate single-component ablations** (`NoEpisodicMemory`, `NoHypothesisEngine`, `NoMultiHopReasoning`, `NoStructuralTransfer`) each independently reduce success from `0.667` to `0.333`, and `IsolatedComponents` / `SimpleRuleBaseline` collapse to `0.000`.
8. **Hardcoded behavior audit:** Multi-component functional dependency is genuine and measured; however, `gain_vs_no_interact == 0.000` (because `triad1_ok` and `triad2_ok` evaluate internal sub-outputs even when `apply_reasoning_to_decision` is off, and `triad3_ok` did not pass in either arm).
9. **Limitations:** `triad3_ok` (requiring `r1.wm_retrieval_hit` and monotonic MSE improvement across two steps) failed consistently across all 3 seeds — reported honestly at `0.667`, never patched to pass.
10. **Honest classification:** **E2** (genuine multi-component causal dependency beating both `IsolatedComponents` and `SimpleRuleBaseline` by `+0.667`; capped below E3 because `gain_vs_no_interact = 0.000`).

---

## Overall Honest Conclusion

Red Queen **does not** demonstrate E3/E4 open-ended emergent intelligence in this lab. It **does** demonstrate:
- **Real, verified multi-component causal coupling** in `E-8` (4 independent component ablations each cut task success in half, Full `0.667` vs Isolated `0.000` vs SimpleRule `0.000`) and redundant dual-memory influence in `E-7` (Full `1.000` vs Isolated `0.000`, `pred +0.396`).
- **Explicitly engineered single-component capabilities** in `E-1`, `E-2`, `E-4`, `E-6` (`E1`), driven by `MultiHopReasoner` rather than spontaneous emergence.
- **No binary-metric advantage** over a simple rule baseline in `E-3` and `E-5` (`E0`), indicating those tasks require harder non-saturating criteria in future work.
