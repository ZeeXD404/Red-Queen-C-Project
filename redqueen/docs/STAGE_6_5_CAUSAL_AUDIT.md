# Red Queen C Project — Stage 6.5 Causal, Shortcut & MKB Audit

**Stage:** 6.5 — Cognitive Emergence Evaluation, Scientific Validation & RQ-UCA Readiness  
**Source Fingerprint:** `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f` (`97` files)  
**Compiler / Arch:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`, `-std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`, `Linux-x86_64`

---

## 1. Epistemic Scope & Audit Methodology

Every subsystem, defect, and gap in this document was audited directly against C++20 source files (`include/redqueen/**`, `src/**`, `tests/test_stage6_5_validation.cpp`, `experiments/stage6_5_cognitive_validation_lab.cpp`) and verified through targeted ablation, write-isolation checks (`T1`–`T10`), and empirical Stage 6.5 runs (`E-7`–`E-11`, `N-1`–`N-10`, `CL-6.5`).

---

## 2. Subsystem Causal I/O & State-Mutation Map (12 Core Subsystems)

| # | Subsystem | Source Anchor | Inputs Consumed | Internal State Mutated | Downstream Readers | Causal Decision Impact | Status |
|---|---|---|---|---|---|---|---|
| 1 | **Predictive Coding (`PcNetwork`)** | `src/neural/predictive_coding.cpp`, `src/engine/red_queen_agent.cpp` | `input.observation`, `input.target`, `PbwmController` gains | Layer beliefs, error units, precision-weighted weights (`enable_plasticity`) | Fusion prediction, `HypothesisEngine` prior ref (`reason_about`) | Primary baseline predictor when memory hits are absent; drives neural adaptation in `E-11`/`N-5` | Active & Causal |
| 2 | **CfC Liquid Cell (`CfcCell`)** | `src/neural/cfc_cell.cpp`, `red_queen_agent.cpp` | Observation state, dt, `PbwmController` modulation | Hidden liquid state $h_t$, fast weights | Fusion layer, `EPropRnn`, controller telemetry | Temporal trajectory encoding | Active |
| 3 | **e-Prop Recurrent Net (`EPropRnn`)** | `src/neural/eprop_rnn.cpp`, `red_queen_agent.cpp` | CfC state, target/self-supervised error signal | Eligibility traces, recurrent weights (`enable_plasticity`) | Fusion layer, online residual updates | Sequential state prediction & residual adaptation | Active |
| 4 | **PBWM Meta-Controller (`PbwmController`)** | `src/control/cognitive_controller.cpp`, `red_queen_agent.cpp` | Observation novelty, meta-utility (`acc_score`, optional `prev_reward`), prediction error | `chosen_strategy`, `matched_strategy_id`, `strategy_gains`, `gain_profile` | Neural learning rates, WM gate, fusion weights | **PARTIAL causal limit in E-9:** alters gains (`chosen_strategy_switches=6.80/23`), NOT CEM actuator sign | Causal on gains; disconnected from world-model action sign |
| 5 | **Working Memory (`WorkingMemory`)** | `src/memory/working_memory.cpp`, `red_queen_agent.cpp` | Observation key (`wm_q`), payload target, `allow_wm_write` / `allow_wm_retrieval` | Slot content, salience, age, `last_updated_step` | Stage 2 fusion (`WMOnly` vs `Full`), `reason_about()` `MemoryHint` | Shifts prediction & supports anomaly/subgoal state; cleanly gated by `allow_wm_write` (Bug A fixed) | Active & Causal |
| 6 | **DAM / CLS (`DenseAssociativeMemory`, `ComplementaryLearningSystem`)** | `include/redqueen/memory/associative_memory.hpp`, `src/memory/associative_memory.cpp` | Key, target, provenance (`verified_*` vs `self_sup_transition`), `allow_dam_write` / `allow_dam_retrieval` | `episodic_dam_` records, version counters, semantic centroids | Fast recall (`concept_resonant` gated by `allow_dam_retrieval`), `cl_bank_`, `reason_about()` | Strongly drives `E-7` (`d=3.24` over WM-only) and `CL-6.5` provenance (`written_dam_id`, Bug B fixed) | Active & Causal |
| 7 | **Continual Learning Bank (`ContinualLearningBank`)** | `src/learning/continual_learning.cpp`, `red_queen_agent.cpp` | Replay mode (`SelectivePriority`, `UniformRandom`, `FifoRecency`, `RecentOnly`, `NoReplay`), `written_dam_id`, `allow_cl_bank_write` | Stored experience records, `dam_record_id`, `dam_version_id`, priority replay buffer | Replay training passes, `reason_about()` (`cl_bank` hints) | Replay protects retention (`0.580–0.643` vs `NoReplay` `0.526–0.586`); provenance match `1.000` | Active & Causal |
| 8 | **VSA Symbolic Engine (`VsaReasoningEngine`)** | `src/reasoning/vsa_reasoning.cpp`, `red_queen_agent.cpp` | Typed facts `(subject, relation, object)`, vector roles | Bound hypervectors, `vsa_facts_` | `MultiHopReasoner`, `HypothesisEngine::reason()`, consolidation anchor tags | Multi-hop facts work (`E-8`/`E-10`); **consolidation tagging is nominal metadata (`CONSOLIDATED_AS`, Finding E)** | Partial (nominal anchor tag) |
| 9 | **Hypothesis Engine (`HypothesisEngine`)** | `src/reasoning/hypothesis_engine.cpp`, `red_queen_agent.cpp` | `ReasoningQuery` (`observation`, `memory_hints`, `relational_links`, `world_model_prediction`), `observe_outcome` | `hypotheses_`, `effective_support_n`, `revision_history`, `AbstentionDecision` | `SelectFinalDecision` abstention/fusion, `reason_about()`, `N-1..N-4, N-8` | Drives `N-3`/`N-4` & `E-10` abstention; **over-abstains on cold `reason_about` (`N-8`: `known_ok=0.000`) & causes cross-task interference in `E-11` (`Full=0.150` vs `NoHypothesisRevision=1.000`)** | Active with 2 verified limits |
| 10 | **Multi-Hop Reasoner (`MultiHopReasoner`)** | `src/reasoning/multi_hop_reasoner.hpp`, `src/reasoning/multi_hop_reasoner.cpp` | Typed relational graph edges, subject/goal query | Ranked paths, provenance edge IDs | `StructuralAdapter`, `evaluate_skill_gate`, `E-8`, `E-10`, `N-7` | Rejects missing/reversed/contradictory chains (`1.000` in `E-8`) | Active & Causal |
| 11 | **Structural Transfer (`StructuralAdapter`)** | `src/reasoning/structural_transfer.cpp`, `red_queen_agent.cpp` | Source/target `StructureGraph`, role mappings | Role alignment, `struct_sim`, `causal_eq`, `adapt_vector_by_mapping` | `evaluate_skill_gate`, `E-10`, `N-6`, `N-7` | Role-aware permutation transfer (`1.000`), non-iso subgraph (`0.537–0.548`), clean unmappable deferral (`UnmappableHub7`: `sim=0.020`) | Active & Causal |
| 12 | **Procedural Skill Gate & Latent World Model (`evaluate_skill_gate`, `LatentWorldModel`)** | `src/engine/procedural_gating.cpp`, `src/simulation/world_model.cpp`, `red_queen_agent.cpp:3027` | Skill templates, graph mapping, transfer result, CEM planner (`plan_cem_toward_goal`) | Skill approval state, empirical hazard observations | `out.planned_action`, `out.autonomous_subgoal_active`, `E-10`, `N-7`, `N-9` | World model subgoal planner beats direct/random (`N-9`: `1.000`); **`skill_gate` `adapted_first_action` is bypassed when `out.planned_action` is non-empty (Finding F)** | Partial (CEM override in `skill_gate`) |

---

## 3. Target-Leakage, Shortcut & Heuristic/Template Audit

Grep and manual inspection across `include/` and `src/`:

1. **Benchmark / Hardcoded-Answer Branching:** **NONE FOUND.** No conditionals checking benchmark names (`E-7`, `E-9`, `N-1`, etc.) or lookup tables mapped to synthetic test inputs exist in `src/` or `include/`.
2. **Pre-Decision Oracle / Target Leakage (`E-9`):** In `experiments/stage6_5_cognitive_validation_lab.cpp`, `E-9_strategy_formation_valid` withholds `target_p1`/`target_p2` from `DeliberationInput::target` prior to `deliberate_step()`. Environmental shift (actuator polarity reversal) is communicated strictly through observed next-state transitions and `prev_reward` (for `Full_RewardWired`).
3. **E-11 Supervision Transparency:** Verified that `E-11` passes ground-truth `target` during Task A and Task B training phases. To eliminate prior terminology ambiguity, `E-11` is explicitly labeled `"supervised_online_adaptation_NOT_unsupervised"` in `stage6_5_cognitive_validation_lab.cpp` and `summary.json`.
4. **Heuristic / Nominal Mechanisms Still Present (Documented Honestly):**
   - **Finding E (`red_queen_agent.cpp:4277`):** Consolidation emits fixed VSA triple `register_relation_checked(sym, "CONSOLIDATED_AS", "STABLE_ANCHOR", ...)`. This is metadata tagging, not relational concept discovery.
   - **Finding F (`red_queen_agent.cpp:3027`):** `if (!input.goal_obs.empty() && out.planned_action.empty() && !chosen_dec.adapted_first_action.empty())` — whenever the CEM world-model planner runs first and populates `out.planned_action`, the procedural skill gate's `adapted_first_action` cannot override the action.

---

## 4. Repaired Bugs (Bugs A–C) & Audited Scientific Root Causes (Findings D, G–I)

### Bug A — `NoMemoryUpdate` Only Disabled Retrieval, Not Writes (**REPAIRED**)
- **Root Cause:** Previously, ablation configurations set `allow_dam_retrieval = false` and `allow_wm_retrieval = false`, leaving hippocampal/DAM writes, WM slot writes (`match_or_form_concept`, stage-8 anomaly write, `plan_autonomous_subgoals`), and `cl_bank_.ingest()` active. Moreover, `concept_resonant` in `red_queen_agent.cpp` could still emit `used_fast_recall = true` even when `allow_dam_retrieval == false`.
- **Fix:** Added `allow_dam_write`, `allow_wm_write`, and `allow_cl_bank_write` to `DeliberationInput` (`red_queen_agent.hpp`), enforced RAII `WmWriteGuard` for `wm_write_allowed_in_cycle_`, gated `cl_bank_.ingest()`, and added `input.allow_dam_retrieval &&` to `concept_resonant` (`red_queen_agent.cpp`).
- **Verification:** `T1`–`T4` in `test_stage6_5_validation.cpp` prove bidirectional write/retrieval independence (`10/10 PASS` across Release, Scalar, Debug, and combined ASan+UBSan+LSan).

### Bug B — DAM → `cl_bank_` Provenance Mismatch on In-Place Update (**REPAIRED**)
- **Root Cause:** `ComplementaryLearningSystem::learn_experience()` discarded the returned DAM `uint64_t` record ID, and `red_queen_agent.cpp` read `cls_.hippocampus().records().back().id`. When an experience updated an *existing* DAM record in place (reinforcement or conflict update), `.back()` pointed to an unrelated newer record rather than the updated record.
- **Fix:** Added `learn_experience_ex(..., bool allow_dam_write, std::uint64_t* out_dam_record_id)` (`associative_memory.hpp/.cpp`) and wired `written_dam_id` into `cre.dam_record_id` and `cre.dam_version_id` (`red_queen_agent.cpp:3359–3392`).
- **Verification:** `T5_exact_dam_to_cl_provenance_on_inplace_update` (`rec_a=1 rec_b=2 back=2 cl_dam_id=1 cl_ver=2 dam_ver=2`) and `30/30` cells of `CL-6.5` achieving `provenance_exact_match_rate = 1.000000`.

### Bug C — `E-9` Strategy Switch Conflation with Per-Step Action Jitter (**REPAIRED**)
- **Root Cause:** Earlier switch counting ORed `planned_action` changes (`21.95/23` steps under normal exploration/control) into `strategy_switches`.
- **Fix:** Strictly separated `chosen_strategy_switches`, `matched_strategy_id_switches`, `gain_profile_shifts`, and `planned_action_changes`. Verified in `T6` (`strat_sw=1 id_sw=1 gain_sh=1 act_ch=2`) and `E-9` telemetry.

### Finding D — `E-9` Failure Mode: Reward-to-Utility Hook Does Not Re-Sign World-Model Action Dynamics
- **Experiment:** Added opt-in `bool enable_reward_in_meta_utility = false` (`red_queen_agent.hpp:221`), preserving default invariance (`T7`: `def_diff=0.000000`, `optin_diff=0.482014`) and feeding `tanh(input.prev_reward)` into `acc_score` and `chan_grad[2]/[5]` (`red_queen_agent.cpp:3775, 3839`).
- **Empirical Outcome:** Both `Full_Default` and `Full_RewardWired` score `success=0.500` on main seeds (`0.300` held-out), trailing `NoCrossComponentInteraction` (`0.550` main, `0.300` held-out).
- **Root Cause:** `PbwmController` modulates global gain profiles and strategy selection, whereas the CEM trajectory planner rolls out `LatentWorldModel` transition matrices learned before the actuator polarity flip; without reward/transition-error backpropagation into `LatentWorldModel` action couplings, strategy switching cannot invert action polarity.

### Finding G — `N-8` Over-Abstention Root Cause (`known_ok = 0.000000`)
- **Source Proof (`red_queen_agent.cpp:5572–5588` & `hypothesis_engine.cpp:1280, 1645–1690`):** In `N-8_uncertainty_awareness`, two independent episodic records (`v1`, `v2`) for `(k, t)` are stored directly in `hippocampus_mut()`, followed by a single `ag.reason_about(k, {}, "", "")` call. `reason_about()` queries only the top-1 `recall_detailed()` entry and submits it as a single `MemoryHint` with `mh.provisional = true` (`EvidenceRole::Provisional`). Inside `HypothesisEngine::reason()`, a single provisional hint yields `winner.effective_support_n < cfg_.min_effective_evidence`, triggering `res.insufficient_evidence = true` (`AbstentionDecision::InsufficientEvidence`) even on clean in-distribution known facts. Meanwhile, OOD (`1.000`) and Conflict (`1.000`) abstentions fire cleanly, exposing an asymmetric calibration defect (over-abstention on unexercised episodic records).

### Finding H — `E-11` Catastrophic Hypothesis Interference (`Full = 0.150` vs `NoHypothesisRevision = 1.000`)
- **Source Proof (`stage6_5_cognitive_validation_lab.cpp:850–903`):** When training `k1 -> t1` then `k2 -> t2` sequentially, `Full` reaches `imm=0.957` on Task 1 but drops to `ret=0.548` (`interf=0.409`, `pass=0.150`). Disabling cross-cycle hypothesis revision (`allow_hypothesis_reasoning = false`) raises retention to `ret=0.944` (`interf=0.0295`, `pass=1.000`). Thus `HypothesisEngine` revision / `active_hyp_` bank scoping over-generalizes Task 2 outcomes back onto Task 1 priors, overriding neural + DAM recall during the retention probe.

### Finding I — `N-5` Held-Out Self-Correction Generalization Limit
- **Empirical Outcome:** `N-5_self_correction` achieves `main=1.000`, `ablation=0.200`, `heldout=0.691` (below the `0.80` gate). Online gradient/predictive-coding residual correction fits the post-shift local target reliably on seen trajectories, but only partially generalizes to novel held-out query shifts within a short adaptation window.

---

## 5. MKB (Memori Konsep Berkode / Encoded Concept Memory) Gap Audit

| MKB Capability | Current Red Queen Component(s) | Audit Category | Source Reality & Missing Contract |
|---|---|---|---|
| Continuous concept centroids & similarity | `ConceptPrototype`, `DenseAssociativeMemory` (`associative_memory.cpp`) | `PROTOTYPE` / `PARTIAL` | Stores numeric prototype keys/targets and confidence; lacks discrete symbolic concept ID table linked to prototype centroids |
| Symbolic binding & typed triples | `VsaReasoningEngine`, `vsa_facts_` | `PARTIAL` | Supports hypervector role-filler binding & triple storage, but disconnected from numeric concept centroids (`CONSOLIDATED_AS` is a fixed literal tag) |
| Provenance linking DAM ↔ CL-Bank | `written_dam_id`, `cl_bank_` (`associative_memory.cpp`, `continual_learning.cpp`) | `IMPLEMENTED AND VERIFIED` | Exact `dam_record_id` & `dam_version_id` provenance verified at `1.000` (`T5`, `CL-6.5`) |
| Unified bidirectional Concept Record (`ConceptProto ↔ VSA_ID ↔ DAM_Refs`) | None | `NOT IMPLEMENTED` | No first-class `ConceptRecord` registry bridging numeric centroids, VSA symbols, and DAM evidence IDs |
| Concept Decoder (`Concept_ID → reconstructed observation prototype`) | None | `NOT IMPLEMENTED` | Cannot decode a symbolic/discrete concept back into expected sensory/feature space without raw key lookup |
| Concept Composer (`(Concept_A, Concept_B, rel) → grounded novel Concept_C`) | `StructuralAdapter` (graph vector permutation only) | `NOT IMPLEMENTED` | `StructuralAdapter` permutes coordinates by graph role mapping (`E-10`), which is not compositional semantic concept synthesis |
| Unified Unknown / Boundary Gate | Split across `HypothesisEngine` (`reason_about`) & `evaluate_skill_gate` | `PARTIAL` | `HypothesisEngine` over-abstains on cold DAM entries (`N-8`: `known_ok=0.0`); `skill_gate` & `reason_about` do not share a single calibrated MKB boundary score |

---

## 6. Verification & Tool Coverage Limits

1. **`MemoryTracker` Scope Limit (`include/redqueen/core/memory_arena.hpp:17–28`):** Tracks explicit `AlignedBuffer` allocations only (`aligned_buffer_only_excludes_stl_heap`). Standard STL heap allocations (`std::vector`, `std::string`, `std::unordered_map`, `std::set`) are **not** measured by `MemoryTracker`; OS `VmRSS`/`VmHWM` and ASan/LSan cover process-wide heap on executed paths.
2. **Sanitizer Execution Coverage:** Combined ASan+UBSan+LSan (`san_stage6_5_validation`, `san_stage6_4_2_1_validity`, `san_stage6_4_2_causal_validation`, `san_stage6_4_1_structural_transfer`) validate **executed code paths only**, not unexecuted branches, multi-day soak stability, or non-x86_64 ARM memory models.
