# Red Queen C Project — Stage 6.5 Experiment Design & Frozen Protocol

**Stage:** 6.5 — Cognitive Emergence Evaluation, Scientific Validation & RQ-UCA Readiness  
**Test & Experiment Binaries:** `tests/test_stage6_5_validation.cpp`, `experiments/stage6_5_cognitive_validation_lab.cpp`  
**Raw JSON Outputs:** `redqueen/logs/stage6_5/{unit_validation,summary,heldout,emergence_new,continual_learning,config}.json`  
**Source Fingerprint:** `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`

---

## 1. Frozen Rules, Terminology & Construct-Validity Guardrails

1. **Classification Scale (Frozen E0–E4 & Benchmark Status):**
   - `E0`: No difference from baseline/isolated or metric invalid/collapsed.
   - `E1`: Component or adaptive signal measurable, but cross-component emergence gate fails, held-out generalization fails, or negative control is not beaten.
   - `E2`: Reproducible cross-component gain over `Isolated`, `NoFeedback`, or single-module ablations on paired seeds (held-out noted separately).
   - `E3`: Strong multi-seed + held-out generalization across unseen shifts with all negative controls rejected.
   - `E4`: Open-ended autonomous transfer across unscripted domains (not claimed in Stage 6.5).
   - Overall stage deliverables use strict labels: `PASS`, `PARTIAL`, `FAIL`, `BLOCKED`, `NOT RUN`.
2. **No Metric Conflation:**
   - `chosen_strategy_switches` and `matched_strategy_id_switches` measure controller strategy changes; `planned_action_changes` is tracked separately (`Bug C` closure).
   - `E-11` is explicitly designated `supervised_online_adaptation` (never unsupervised learning).
   - Real write isolation (`allow_dam_write`, `allow_wm_write`, `allow_cl_bank_write`) is separated from retrieval gating (`allow_dam_retrieval`, `allow_wm_retrieval`).

---

## 2. Seed Allocation & Determinism (`config.json`)

| Suite / Section | Seeds | Configuration | Purpose |
|---|---|---|---|
| Unit / Regression Checks (`T1`–`T10`) | Fixed deterministic seeds per check (`T9` bit-identical diff `0.000000`) | `test_stage6_5_validation` | Write/retrieval orthogonality, DAM→CL provenance, switch separation, opt-in reward invariance, StructuralTransfer vs UnmappableHub7, NaN guard |
| Section A (`E-7`–`E-11` Main) | `20` paired seeds (`650700+s` / `6511000+s` ranges) | 4D obs, 4D target, 2D action | Statistical ablation comparison (`Full`, `NoFeedback`, `NoCrossComponentInteraction`, `NoMemoryWrite`, `NoMemoryRetrieval`, `NoHypothesisRevision`, `Isolated`) |
| Section A (`E-7`, `E-9`, `E-11` Held-Out) | `10` disjoint sign-inverted / unseen seeds | Disjoint seed + inverted topology/targets | Out-of-sample generalization check |
| Section B (`N-1`–`N-10`) | `10` seeds each | Dedicated baseline, negative control, ablation, held-out probe per capability | 10-axis emergence battery |
| Section C (`CL-6.5` Matrix) | `5` seeds × `30` cells = `150` runs | 6 conditions × 5 replay modes | Continual learning retention, forgetting, BWT, FWT, plasticity, conflict resolution, provenance match |

---

## 3. Section A — Extended Causal Experiments (`E-7` to `E-11`)

- **`E-7_memory_consolidation` (20 main + 10 held-out):**
  - *Hypothesis:* Coupled DAM + coherent WM outperforms `WorkingMemoryOnly`, `DAMOnly`, `IsolatedComponents`, and collapses if WM holds contradictory content (`DAM_WM_Contradictory`), measured on immediate recall, distractor interference, post-distractor retention, local generalization (`gen_key`), and delayed recall.
  - *Arms:* `Full`, `WorkingMemoryOnly` (`allow_dam_retrieval=false`), `DAMOnly` (`allow_wm_retrieval=false`), `DAM_WM_Contradictory`, `IsolatedComponents`.
  - *Frozen Gate (`E2`):* `Full` beats `WorkingMemoryOnly` with paired Cohen's $d \ge 0.8$ and held-out $d \ge 0.8$, while `DAM_WM_Contradictory` drops sharply.
- **`E-8_transfer_direction_gate`:**
  - *Hypothesis:* Coupled `MultiHopReasoner` + `StructuralAdapter` + `evaluate_skill_gate()` accepts valid causal chains (`ValidDir`, `MultiHopValid`) and rejects/defers structural violations (`ReversedDir`, `IncompatibleDir`, `MissingRel`, `ContradictoryRel`).
  - *Frozen Gate (`E2`):* Correct gate decision rate $\ge 0.90$ across all 6 conditions.
- **`E-9_strategy_formation_valid` (20 main + 10 held-out, zero pre-decision target leakage):**
  - *Hypothesis:* In a non-stationary 2-phase control environment (actuator polarity flip at step 12), environmental shift is signaled only via observed next-state transitions and scalar `prev_reward`. Evaluated on distance reduction success, distance gain, behavioral strategy switches (`chosen_strategy_switches`), and outcome improvement.
  - *Arms:* `Full_Default`, `Full_RewardWired` (`enable_reward_in_meta_utility=true`), `NoFeedback`, `NoCrossComponentInteraction`, `SimpleBaseline`.
  - *Frozen Gate (`E2+`):* `Full` (`Default` or `RewardWired`) must beat `NoCrossComponentInteraction` cleanly on both main and held-out seeds.
- **`E-10_coupled_compositional`:**
  - *Hypothesis:* Role-aware `StructuralAdapter` transfers across permuted isomorphic (`LinearChain3_IsoPermuted`) and subgraph-matched non-isomorphic graphs (`LadderDAG_NonIso`, `AsymmetricMerge_NonIso`, `ExtraRelation`, `MissingRelation`), while cleanly abstaining on structurally incompatible graphs (`UnmappableHub7` → `DeferInsufficientStructuralMatch`).
  - *Documented Distinction vs Stage 6.4.2.1:* Tests both structural-bridgeable non-isomorphic DAGs (different node count with mappable causal core) and genuinely unmappable mismatch (`UnmappableHub7`).
- **`E-11_supervised_online_adaptation` (20 main + 10 held-out):**
  - *Explicit Scope:* Supervised sequential task training (`k1 -> t1` for 5 steps, then `k2 -> t2` for 5 steps, targetless retention probe on `k1`).
  - *Arms:* `Full`, `NoFeedback`, `NoMemoryWrite` (`allow_*_write=false`, retrieval ON), `NoMemoryRetrieval` (`allow_*_retrieval=false`, writes ON), `NoHypothesisRevision` (`allow_hypothesis_reasoning=false`), `Isolated`.
  - *Frozen Gate (`E2`/`E3`):* `Full` satisfies joint plasticity + retention pass criteria (`a_imm > 0.72`, `a_ret > 0.65`, `a_t2 > 0.70`).

---

## 4. Section B — 10-Axis Emergence Battery (`N-1` to `N-10`)

| ID | Capability Measured | Operational Test & Held-Out | Baseline / Negative Control / Ablation | Frozen Grade Criterion |
|---|---|---|---|---|
| `N-1_novelty` | Synthesizing degree $\ge 2$ polynomial hypothesis | Fits quadratic trajectory, extrapolates to held-out $x=2.0$ | Linear baseline, random signal neg control, no-synth ablation | `E2` if main $\ge 0.8$ & held-out $\ge 0.8$ & baseline $< 0.2$ |
| `N-2_discovery` | Recovering hidden quadratic law from noisy data | Fits noisy samples without formula hint; evaluated on noiseless held-out | Linear/mean baseline, shuffled target neg control, disabled discovery | `E2` if main $\ge 0.8$ & held-out $\ge 0.8$ & baseline $< 0.2$ |
| `N-3_hypothesis_formation` | Multi-hypothesis competition under conflict | Conflicting DAM+WM hints generate $\ge 2$ hypotheses | Ambiguity abstention rate, empty-agent neg control, `allow_hypothesis_reasoning=false` | `E2` if competing hyps $\ge 2$ (`main=1.0`) & ablation $= 0$ |
| `N-4_hypothesis_revision` | Outcome-driven posterior/revision log update | Contradicting `observe_outcome` triggers revision log | No-revision baseline, matching outcome neg control, feedback-off ablation | `E2` if main $\ge 0.8$ & ablation $< 0.2$ |
| `N-5_self_correction` | Online post-shift residual error reduction | Supervised residual correction after sign shift + held-out probe | Pre-correction baseline, random shift neg control, frozen plasticity ablation | `E2` only if **both** main $\ge 0.8$ & held-out $\ge 0.8$ & ablation $< 0.3$ |
| `N-6_cross_context_transfer` | Role-permuted transfer vs causal-inversion trap | Transfers `LinearChain3` permuted roles, blocks inverted hazard | Raw unmapped cosine baseline, trap rejection neg control, guard-off ablation | `E2` if iso accept $\ge 0.8$, trap block $= 1.0$, guard-off blocked |
| `N-7_compositional_reasoning` | Coupled MultiHop + StructuralTransfer + SkillGate | Requires valid chain + valid transfer + gate approval | No-gate baseline, no-MultiHop neg control, no-Transfer ablation | `E2` if coupled $\ge 0.8$ and cutting either component $< 0.2$ |
| `N-8_uncertainty_awareness` | Separating Known vs OOD vs Conflict abstention | Tests known 2-record DAM entry vs extreme OOD vs conflicting DAM records | Known acceptance rate (`baseline`), OOD abstain (`neg`), Conflict abstain (`abl`), `1-Brier` (`heldout`) | `E2` only if **both** abstention main $\ge 0.8$ **and** `known_ok >= 0.5` |
| `N-9_goal_directed_planning` | Hazard-aware subgoal planning | Plans path around recorded `-2.5` hazard between start & goal | Direct rollout inferiority count, random action neg control, zeroed ablation | `E2` if planner matches/beats direct with valid action $\ge 0.8$ |
| `N-10_counterfactual_evaluation` | Paired-seed causal intervention delta | Identical seed counterfactual DAM substitution measures output shift | Non-zero intervention delta (`base`), identical-seed delta (`neg`), isolated edge (`abl`) | `E2` if paired delta $> 0$ on all seeds & identical-seed delta $= 0.0$ |

---

## 5. Section C — Continual Learning Matrix (`CL-6.5`, 30 Cells)

- **6 Conditions:** `Order_ABC_Clean`, `Order_CBA_Reverse`, `DomainShift`, `GaussianNoise`, `KnowledgeConflict`, `IncompleteInfo`.
- **5 Replay Modes:** `SelectivePriority`, `UniformRandom`, `FifoRecency`, `RecentOnly`, `NoReplay`.
- **7 Metrics per Cell (5 seeds each):** `retention`, `forgetting`, `bwt` (backward transfer), `fwt` (forward transfer), `plasticity`, `conflict_resolution` (clean conflict flagging on `KnowledgeConflict`), `provenance_exact_match_rate` (`cl_bank` `dam_record_id` & `dam_version_id` verified against DAM).
