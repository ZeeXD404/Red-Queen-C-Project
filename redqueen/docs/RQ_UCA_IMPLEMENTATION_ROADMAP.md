# Red Queen Unified Cognitive Architecture (RQ-UCA) — Implementation Roadmap

**Baseline History:** Stage 6.5 (`PARTIAL` — `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`) → **Phase 0 (`COMPLETE` — `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9`)** → **Phase 1 / 1.1 (`COMPLETE` — `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc`)**  
**Principle:** Strictly ordered bottom-up engineering. **No Perception, Language, or Autonomy daemon layers may bypass or wrap a broken Cognitive Core.**

---

## Phase 0 — Cognitive Core Gate Closure (`COMPLETE` — see `RQ_UCA_PHASE_0_REPORT.md`)

1. **`P0.1` Fix `E-11` Cross-Task Hypothesis Interference — `DONE` (`P0_1_E11_HYPOTHESIS_ISOLATION.md`):**
   - *Target:* `src/engine/red_queen_agent.cpp`, `src/reasoning/hypothesis_engine.cpp`
   - *Change:* Hard `domain_id` scoping + localized orthogonal cosine isolation in `HypothesisEngine` and `select_or_create_hyp_scope()`.
   - *Result:* `E-11` `Full`: `pass=1.000000`, `ret=0.943378`, `interf=0.029859`; Held-out `ret=0.960854`; `domain_id` held-out `0.998916 / 0.000000`.
2. **`P0.2` Fix `N-8` Cold Episodic Uncertainty Calibration — `DONE` (`P0_2_N8_UNCERTAINTY_CALIBRATION.md`):**
   - *Target:* `RedQueenAgent::reason_about()`, `RedQueenAgent::deliberate_step()`, `DenseAssociativeMemory`
   - *Change:* `recall_evidence_summary()` tracks distinct verified independent sources (excluding duplicates & `"self_sup_transition"`) plus radial/angular OOD calibration without weakening `SELF-07`.
   - *Result:* `N-8` promoted `E1 → E2` (`known_ok=1.000000`, `ood_abs=1.000000`, `conf_abs=1.000000`, `1-Brier=0.904578`, cold episodic held-out `50/50`).
3. **`P0.3` Close `E-9` Closed-Loop Dynamics Credit Assignment — `DONE` (`P0_3_E9_CLOSED_LOOP_LEARNING.md`):**
   - *Target:* `LatentWorldModel`, `red_queen_agent.cpp`
   - *Change:* Innovation-adaptive VFF-RLS online action-delta Jacobian `act_dyn_W_` (zero target leakage, no sign-flip shortcut) + explicit traceable `ActionSource` arbitration between CEM and `skill_gate`.
   - *Result:* Stage 6.5 `E-9`: `Full=0.950` main (`d_dg=+0.988059`), `0.900` held-out (`d_dg=+1.243818`) vs `NoCross/NoFB 0.600 / 0.200`. *(Carry-over note: 1-step actuator delay and secondary 44-step fixed-goal stress test `dist_gain` remain open research items.)*
4. **`P0.4` Improve `N-5` Held-Out Self-Correction & Continual Retention (`CL-6.5`) — `DONE` (`P0_4_CONTINUAL_LEARNING_STABILITY.md`):**
   - *Target:* `red_queen_agent.cpp` (EMA freeze gating, `hyp_d_start` multi-dim unmasking, scope separation, contradiction-aware LR/replay gating)
   - *Result:* `N-5 E2` (`main=1.000`, `abl=0.100`, `heldout=0.833677`); `CL-6.5` mean `forgetting=0.018576` (`6/6` `SelectivePriority > NoReplay`), `provenance_exact_match_rate=1.000000`; parametric-only CL `0.684 vs 0.574` (`fgt 0.163 vs 0.246`).

---

## Phase 1 / 1.1 — Complete Binary Concept Memory (MKB) (`COMPLETE` — see `PHASE_1_1_FINAL_REPORT.md`)

1. **`P1.1` Binary Codec, Identity & Provenance-Locked Store — `DONE` (`MKB_INTEGRATION_ISOLATION_REPORT.md`):**
   - Built `src/mkb/*` (`mkb_bitstream`, `mkb_char_codec`, `mkb_number`, `mkb_concept_store`) with LEB128/CRC32C/SHA-256 framing, 4 reversible character encodings (`Fixed21`, `VariableVarint`, `PrefixFreeTiered`, `HierarchicalNamespace`), arbitrary-precision binary numbers, explicit `enable_mkb_cognitive_coupling = false` isolation flag, `g_mem < 0.7` gate parity, and bidirectional VSA ↔ MKB functional conflict sync (`10/10` isolation/sync audit checks `true`).
2. **`P1.2` Text-Free `SemanticDecoder` & Reversible `LexicalDecoder` — `DONE` (`MKB_ABLATION_VALIDITY_REPORT.md`):**
   - Decoupled semantic graph/attribute/experience decoding from surface character strings (`9_lex_decoder_off` keeps `1.000` semantic/compositional accuracy; `0.000` MSE).
3. **`P1.3` Multi-Hop Composition Rules & Zero-Leakage Generalization — `DONE` (`MKB_COMPOSITIONAL_VALIDITY_REPORT.md`):**
   - Fixed 2-hop composition rules `(R1, R2) -> R_comp` in `SemanticDecoder::reason_multi_hop()`; 5-seed zero-leakage `seen/unseen/combo/inherit/conflict/novel` all `1.000000`, `total_failures = 0`.
4. **`P1.4` Unified MKB Boundary Gate & Long-Horizon Stability — `DONE` (`MKB_MEMORY_GROWTH_REPORT.md`, `MKB_MEMORY_EFFICIENCY_REPORT.md`):**
   - `MkbUncertaintyGate` achieves `ood_rejection_rate = 1.000000`; `1k -> 50k` horizon plateaus strictly at `100` concepts / `52` relations / `256` experiences / `28,656 KB` `VmRSS`. Honest tradeoffs documented: beats raw text logs `1.97x`/`1.74x` (`1200c`), larger than stripped interned dict (`0.35x` serialized, `7.90 MB` RAM), and `scalar_stage6_1_hardening` `LRS-3` (`283,440 > 262,144`) deferred to `P2.2`.
- *Acceptance Gate:* **PASSED** (`decode_mse = 0.000000 < 0.05`, `compositional_gen_acc = 1.000000 >= 0.80`, `ood_rejection_rate = 1.000000 >= 0.95`, `26/26` Release AVX2, `9/9` Debug, `16/16` ASan+UBSan+LSan).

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
