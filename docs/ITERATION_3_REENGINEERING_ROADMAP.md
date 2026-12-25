# Red Queen — Iteration 3 Reengineering Roadmap

Ordered strictly by **technical dependency**, NOT by adding speculative new capabilities. Each stage must satisfy its measurable Definition of Done (DoD) before advancing.

---

## Stage 1 — Fundamental Reliability & Provenance Integrity
- **Goal:** Eliminate silent corruption, blind safety checks, false-positive benchmarks, and stale provenance.
- **Modules:** `core/memory_arena.hpp`, `core/fingerprint.hpp`, `control/cognitive_controller.cpp`, `neural/*.cpp`, `memory/associative_memory.cpp`, `math/linalg.cpp`, `scripts/run_full_audit.sh`, `experiments/{red_queen_lab,invention_and_emergence_lab,open_ended_discovery_suite,reengineering_lab}.cpp`, `Makefile`.
- **Findings Resolved:** `F-03`, `F-07`, `F-08`, `F-09`, `F-14`, `F-18`.
- **Implementation Order:**
  1. Fix `SelfEvaluator::suggest_plasticity()` to return `lr = 0.0` (not `2x`!) when `!state.is_valid()`.
  2. Add `std::isfinite` input validation guards to `PC`, `CfC`, `e-prop` (plus `has_nonfinite_state()` accessor), `DAM::store_episodic`, `WorkingMemory::write_slot`, `AdaptiveRepresentation::adapt`, `LatentWorldModel::record_transition`, and `linalg::clip_norm`; use max-abs scaling in `linalg::l2_norm`/`cosine_similarity`; fix `DAM` unsigned `step` subtraction.
  3. Enable `detect_leaks=1` (full LSan) in `Makefile`'s `sanitize` target and add explicit `aligned_buffer_bytes` labeling in `MemoryTracker` (do not imply STL coverage).
  4. Fix `ExperimentFingerprint::hash_source_tree()` (extension filter + null/length delimiter), add fingerprint output to `red_queen_lab.cpp` & `run_full_audit.sh` (include `diag_tests`, `iter2_audit`), and remove/quarantine stale root `/logs/` duplicates.
  5. Strengthen benchmark PASS gates (`exp1`, `test_c`, `test_d`, `exp_a`, `exp_b`) so mechanisms must **match or beat their ablation** (or explicitly mark `PARTIAL`/`FAIL`).
- **Risks:** Exposing honest failures will temporarily drop nominal PASS counts (expected and desirable).
- **Mandatory Tests:** Full ASan+UBSan+**LSan (`detect_leaks=1`)** across `test_stage1..8`, `test_v2_adaptive`, `test_diagnostics`; adversarial NaN/Inf/1e200/1e-200 regression test; provenance parity check across all JSON logs.
- **DoD:** Zero LSan/ASan/UBSan findings; zero NaN silent poisoning or `2x` LR boost on corrupt states; 100% of JSON reports carry the identical live `source_hash`; no test prints `[PASS]` while losing to its own ablation without explicit disclosure.

---

## Stage 2 — Cognitive Mechanism Integrity
- **Goal:** Fix mathematically broken core mechanisms before tuning integration.
- **Modules:** `neural/cfc_cell.cpp`, `memory/associative_memory.cpp`, `simulation/world_model.cpp`, `reasoning/mechanism_synthesizer.cpp`.
- **Findings Resolved:** `F-04`, `F-05`, `F-06`, `F-10`, `F-16`.
- **Implementation Order:**
  1. Fix `ContinuousTimeModel` CfC gate so `h_out(dt -> 0+) = h_in` (continuous semigroup consistency), switch Adam weight decay to decoupled AdamW, and either implement LTC-RK4 backbone gradients or explicitly throw/reject `lr_backbone > 0` in `ExactRK4LTC` mode.
  2. Fix `LatentWorldModel::estimate_segment_risk()`: normalize by sample count, account for segment length and empirical high-penalty edge crossings (eliminating parallel-slide > crossing inversion). Separate `allow_world_graph_update` from `enable_plasticity` so test-time collisions inform replanning when requested.
  3. Upgrade `DenseAssociativeMemory` readout to support adaptive high-selectivity / sparse top-$k$ attention (preventing clustered-distractor averaging) and surprise-weighted replay sampling.
  4. Constrain `MechanismSynthesizer` far-OOD divergence (e.g., tighter asymptotic/Lipschitz penalty or multi-scale shell validation) and fix `exp_b` representation growth warmup so growing dimensions never degrades utility.
  5. Standardize `rls_P_` initialization (`reset_state()` vs `observe_initial()`) and `dyn_P_` bounds.
- **Risks:** Changing CfC gate or risk kernel alters numerical trajectories, requiring baseline recalibration of `test_stage3_neural` and `test_stage6_simulation`.
- **Mandatory Tests:** Probe 3 clustered-distractor sweep (`dim=8..64`, target `>= 8/10` hits), Probe 4 risk ordering (`crossing > parallel`), CfC `dt -> 0+` continuity test, `test_e` (>= 4/5 & `rq >= no_sub`), `exp_g` (`20/20` including `seed=114`).
- **DoD:** All 4 mathematical regressions eliminated with reproducible multi-seed statistics.

---

## Stage 3 — Cognitive Integration (Closing Broken Loops)
- **Goal:** Ensure every claimed subsystem causally influences decisions and predictions.
- **Modules:** `engine/red_queen_agent.hpp/.cpp`, `memory/associative_memory.cpp`, `diag/`.
- **Findings Resolved:** `F-01`, `F-02`, `F-11`, `F-12`, `F-15`.
- **Implementation Order:**
  1. **Fix `F-01` (Orphaned `cls_.pc_`):** Remove the duplicate unread `cls_.pc_` inside `RedQueenAgent` and run hippocampal replay directly against live `pc_net_` (or fuse `cls_.predict()` into the precision-weighted ensemble).
  2. **Fix `F-02` (Global `active_hyp_` Override):** Replace single `active_hyp_` with a small context/concept-scoped hypothesis bank gated by input-region/concept similarity, and stop deleting all but 4 samples on revision spikes.
  3. Break the `diag/` <-> `engine/` include cycle (`F-12`) via a read-only `ISnapshotProvider` interface and add lightweight diagnostic hooks in `neural/`, `simulation/`, and `reasoning/`.
  4. Decompose monolithic `red_queen_agent.cpp` (3,001 lines) into deep, focused orchestrators (Fusion/Prediction, HypothesisManager, HierarchicalPlanner, MetaController).
- **Risks:** Higher regression surface during `RedQueenAgent` decomposition — mitigate with `ReplayRunner` bit-parity snapshots before/after each surgical extract.
- **Mandatory Tests:** Probe 1 redesigned with **explicit task/context cue** AND **disjoint domains** proving `replay ON` strictly beats `replay OFF` on `RedQueenAgent` predictions (not just isolated `cls_`); causal ablation verifying `consolidate()` produces measurable `delta > 0`.
- **DoD:** Zero orphaned write-only learning modules; zero circular `#include` cycles; redesigned continual learning test passes multi-seed (`>= 10` seeds).

---

## Stage 4 — Generalization & Transfer Validation
- **Goal:** Prove abilities hold on held-out, multi-seed, non-contrived tasks.
- **Modules:** `experiments/`, new held-out evaluation suite.
- **Implementation Order:** Redesign `exp4` L3 with context-conditioned tasks (removing the mathematically impossible Bayes conflict `0.6587 > 0.65`); add held-out temporal, spatial, and multi-distractor continual benchmarks; evaluate strategy discovery (`exp_a`) and dynamic channels/objectives (`test_c`, `test_d`) strictly against matched ablations with 95% CIs across >= 10 seeds.
- **DoD:** Enabled mechanisms demonstrate statistically meaningful gains over ablations on held-out tasks (no negative-delta passes).

---

## Stage 5 — Mechanism Development Research
- **Goal:** Evaluate controlled pathways beyond fixed 17-`CompOp` regression.
- **Prerequisites:** Stages 1–4 complete.
- **Direction:** Add persistent cross-run serialization for `SubMechanism` libraries; test structured compositional search with stateful/memory primitives or differentiable program modules; strictly separate *composition*, *reuse*, and *primitive discovery* in reporting.
- **DoD:** Cross-task held-out transfer strictly exceeds fixed-library and same-budget random baselines across >= 10 seeds.

---

## Stage 6 — Architecture Expansion Readiness (Offline Android Target)
- **Goal:** Prepare Cognitive Core for future multimodal/language/autonomy subsystems on mid-range Android (`aarch64`).
- **Implementation Order:** Replace hardcoded `-mavx2` with portable SIMD/NEON abstraction; eliminate per-step heap allocations in `rk4_step`, `cfc_cell`, and `eprop_rnn` using reusable scratch buffers or `BumpArena` (`F-13`, `F-17`); bind `RedQueenAgent` to `arch::I*` interfaces (`F-11`); add bounded caps to `VsaReasoningEngine::symbols_` and history logs; implement binary state checkpointing (save/load).
- **DoD:** Clean `aarch64` cross-compile, zero per-step heap allocations in inner simulation loops, `<= 10 ms` planning step budget on target CPU profile, verified cold-restart state persistence.
