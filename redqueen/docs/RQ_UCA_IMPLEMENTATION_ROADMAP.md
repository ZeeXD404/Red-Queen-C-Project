# Red Queen Unified Cognitive Architecture (RQ-UCA) — Implementation Roadmap

**Baseline:** Stage 6.5 (`PARTIAL` — `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`)  
**Principle:** Strictly ordered bottom-up engineering. **No Perception, Language, or Autonomy daemon layers may bypass or wrap a broken Cognitive Core.**

---

## Phase 0 — Cognitive Core Gate Closure (Mandatory P0 Blockers)

1. **`P0.1` Fix `E-11` Cross-Task Hypothesis Interference:**
   - *Target:* `src/engine/red_queen_agent.cpp`, `src/reasoning/hypothesis_engine.cpp`
   - *Change:* Enforce context-domain scoping on `hyp_bank_` / `HypothesisEngine` revision so conflicting Task 2 outcomes do not overwrite non-matching Task 1 priors.
   - *Acceptance Gate:* `E-11` `Full` main pass rate rises from `0.150` to $\ge 0.85$ with `ret >= 0.85` and `interf <= 0.10`, while preserving `T1`–`T10` and held-out `E-11`.
2. **`P0.2` Fix `N-8` Cold Episodic Uncertainty Calibration:**
   - *Target:* `RedQueenAgent::reason_about()` (`red_queen_agent.cpp:5572–5588`), `DenseAssociativeMemory`
   - *Change:* Propagate verified independent DAM cluster evidence counts (distinct verified experiences, not just top-1 `Provisional` `MemoryHint`) into `ReasoningQuery` so confirmed in-distribution DAM entries accept cleanly without suppressing genuine OOD/Conflict abstention.
   - *Acceptance Gate:* `N-8` `known_ok >= 0.85` while retaining `ood_abs >= 0.90` and `conf_abs >= 0.90` (promoting `N-8` `E1 → E2`).
3. **`P0.3` Close `E-9` Closed-Loop Dynamics Credit Assignment:**
   - *Target:* `LatentWorldModel`, `PbwmController`, `red_queen_agent.cpp`
   - *Change:* Wire post-action transition error and scalar `prev_reward` sign into `LatentWorldModel` action-coupling adaptation (fast local polarity/transition update when predicted vs observed next state diverges) + respect `skill_gate` action priority (`red_queen_agent.cpp:3027`) when a verified skill proposes an adaptation.
   - *Acceptance Gate:* `E-9` `Full` beats `NoCrossComponentInteraction` and `NoFeedback` cleanly on both 20 main seeds and 10 held-out seeds ($d \ge 0.8$, no target leakage).
4. **`P0.4` Improve `N-5` Held-Out Self-Correction & Continual Retention (`CL-6.5`):**
   - *Target:* `PcNetwork` / `ContinualLearningBank` / `PbwmController`
   - *Change:* Bound gradient interference via EWC/orthogonal replay projection integrated with `SelectivePriority`.
   - *Acceptance Gate:* `N-5` held-out $\ge 0.80$; `CL-6.5` average `forgetting <= 0.25` (from `0.415–0.512`) at `provenance_exact_match_rate = 1.000`.

---

## Phase 1 — Encoded Concept Memory (MKB) Completion

1. **`P1.1` Unified Bidirectional `ConceptRecord` Table:** Map `concept_id ↔ ConceptPrototype centroid ↔ VsaSymbol ↔ vector<dam_record_id>`, replacing fixed `"CONSOLIDATED_AS"/"STABLE_ANCHOR"` literal tagging (`Finding E`).
2. **`P1.2` Concept Decoder:** Implement `decode_concept(concept_id) -> ExpectedFeatureState + uncertainty` so symbolic reasoning outputs reconstruct testable numeric predictions.
3. **`P1.3` Grounded Concept Composer:** Compose `(Concept_A, Relation, Concept_B) → Concept_C` through `VsaReasoningEngine` + `StructuralAdapter` + `ConceptDecoder` verification against empirical samples.
4. **`P1.4` Unified MKB Boundary / Unknown Gate:** Share one calibrated distance + entropy + conflict score across `reason_about()`, `deliberate_step()`, and `evaluate_skill_gate()`.
- *Acceptance Gate:* Round-trip decode MSE $< 0.05$, compositional generalization on unseen `(A, R, B)` pairs $\ge 0.80$, OOD rejection $\ge 0.95$.

---

## Phase 2 — Local Runtime, Persistence & Hardware Adaptation (`Linux` + `Android ARM64`)

1. **`P2.1` Deterministic Binary Serialization & Migration:** Save/load full `RedQueenAgent` + MKB + `cl_bank_` + `episodic_dam_` with versioned header, schema check, and SHA-256 integrity.
2. **`P2.2` Memory-Bounded Allocator & STL Pool Budgets:** Enforce hard caps on `episodic_dam_`, `cl_bank_`, and `vsa_facts_` with LRU/salience eviction so peak RSS stays $\le 256\text{ MB}$ under 100k-step soak tests.
3. **`P2.3` ARMv8 NEON Backend & Android NDK Toolchain:** Add `aarch64-linux-android` CMake/Make target, NEON SIMD dot/GEMV kernels parity-tested bit-for-bit/tolerance-checked against `scalar` and `avx2` suites.
4. **`P2.4` Power/Thermal Policy & Local IPC Daemon:** Expose non-blocking local socket/C API (`rq_step`, `rq_reason`, `rq_sleep_consolidate`, `rq_shutdown`), thermal duty-cycling, and watchdog step-time bounds.
- *Acceptance Gate:* Cross-restart bit-identical state restoration, 24h zero-leak LSan/RSS-bounded soak on `x86_64`, and passing Android emulator/device `scalar` + `NEON` test suites within target latency/RAM bounds.

---

## Phase 3 — Non-Transformer Perception & Language Grounding

1. **`P3.1` Perception Encoders:** Lightweight local C++/NN visual patch, OCR feature, and audio spectral/MFCC/VAD frontends emitting calibrated `math::Vector` + epistemic uncertainty directly into MKB (`AlignedBuffer`-backed, zero external cloud calls).
2. **`P3.2` Grounded Language System (No LLM Core):** Morphology/dependency parser + intent-to-VSA semantic binder + MKB-driven planner-to-text realization, where every utterance resolves to verified MKB `ConceptRecord` IDs or triggers calibrated abstention ("unknown / conflicting evidence").
- *Acceptance Gate:* End-to-end closed-loop sensor/text → MKB → `HypothesisEngine` → action/response with zero hallucinated unsupported claims on adversarial OOD queries.

---

## Phase 4 — Safe Event-Driven Autonomy

1. **`P4.1` Hierarchical Goal Manager & Event/Schedule Loop:** Priority queue for user goals, scheduled consolidation (`sleep_consolidate`), and curiosity/information-gathering subgoals (`RequestMoreInformation`).
2. **`P4.2` Safety Monitor & Safe Termination:** Hard invariants checking abstention thresholds, thermal/battery limits, action bounds, and clean checkpointed shutdown.
- *Acceptance Gate:* Multi-episode autonomous scenario suite passes safety invariants, resource ceilings, and unscripted perturbation recovery under clean ASan/UBSan/LSan + hardware soak checks.
