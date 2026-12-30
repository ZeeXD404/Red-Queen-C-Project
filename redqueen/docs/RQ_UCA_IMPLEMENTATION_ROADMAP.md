# Red Queen Unified Cognitive Architecture (RQ-UCA) — Implementation Roadmap

**Baseline History:** Stage 6.5 (`PARTIAL` — `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`) → **Phase 0 (`COMPLETE` — `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9`)** → **Phase 1 / 1.1 / 1.1.1 (`PARTIAL` — `f81cfe23...`)** → **Phase 1.1.2–1.1.5 (`7af4c825b1e714678c4af03bb0dd9cca0abc550f84ad0285617354cfd22cfb35`, `124` files; Phases 1.1.2–1.1.5 `COMPLETE`, overall Phase 0 archived binary parity `BLOCKED`)**  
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
   - *Result:* `N-5 E2` (`main=1.000`, `abl=0.100`, `heldout=0.833677`); `CL-6.5` mean `forgetting=0.018576` (`6/6` `SelectivePriority > NoReplay`), `provenance_exact_match_rate=1.000000`; parametric-only CL `0.684499 vs 0.574349` (`fgt 0.163405 vs 0.246461`).

---

## Phase 1 / 1.1 / 1.1.2–1.1.5 — Complete Binary Concept Memory (MKB) (`PARTIAL` due to missing archived Phase 0 binaries; Phases 1.1.2–1.1.5 `COMPLETE`)

1. **`P1.1.2` Legacy Behavior, Contradiction Safety & Numerical Integrity — `DONE` (`docs/phase1_1_2/`):**
   - Restored `cl_bank_.record_symbolic_promotion(idx)` in OFF mode (`phase0_validation_lab` exact 6-digit match `0.684499 / 0.163405`), added explicit `ContradictionStatus` gating across MKB/`SkillGate`/`HypothesisEngine`/`deliberate_step()`, and added `std::isfinite`/overflow-safe/underflow-safe validation (`test_phase1_1_2_safety`: `55/55 PASS`, AVX2/ASan/UBSan/LSan).
   - *Open blocker:* Direct rebuilt-vs-archived Phase 0 binary bit comparison remains `BLOCKED` (no git repo or archived Phase 0 source/binaries on disk).
2. **`P1.1.3` Native MKB Cognitive Integration — `DONE` (`docs/phase1_1_3/`):**
   - Added `MkbCognitiveEngine` (`UnifiedMkbConceptView`, attribute/relation retrieval, bounded multi-hop with cycle/conflict/uncertainty handling, `MkbInformationFlowTrace`) natively wired into `deliberate_step()` with `g_mem < 0.7` plateau guard (`phase1_1_3_integration_lab`: `Arm D flow=3/3 blk=3/3 mh=3/3`, causal substitutions `true=0.163670` vs `wrong=0.247661`).
3. **`P1.1.4` Native Composition Rule Discovery (`C1` vs `C2`) — `DONE` (`docs/phase1_1_4/`):**
   - Added `MkbRuleDiscoveryEngine` (`src/mkb/mkb_rule_discovery.cpp`) with evidence hierarchy (`Correlation` → `Association` → `Temporal` → `CausalEvidence` → `Compositional`), lifecycle/revision audit, provenance, lift/base-rate spurious control, and shift-epoch segmentation (`phase1_1_4_discovery_lab`: `C1=1.0`, `C2_pair=1.0`, `C2_rel=1.0`, `C2_xdom=1.0`, `recall=1.0`, `d1–d4=1.0`, `shift=YES`, negative control `FDR=0.0000` (`0/56`)).
4. **`P1.1.5` Cross-Backend Stability (`LRS-3` Fix & Parity) — `DONE` (`docs/phase1_1_5/`):**
   - Aligned Scalar `#else` reduction tree in `src/math/linalg.cpp` (`dot`, `l2_norm`, `cosine_similarity`) to the exact 4-lane AVX2 reduction tree (threshold `262,144 B` untouched).
   - `test_stage6_1_hardening`: AVX2 `24/24 PASS` (`251,120 B`) == Scalar `24/24 PASS` (`251,120 B`), `diff` = `0 bytes`, ASan `24/24 PASS`. `phase1_1_5_backend_parity_lab` bitwise identical across AVX2, Scalar, and Debug.
- *Historical reports (`PHASE_1_1_FINAL_REPORT.md`, `docs/phase1_1_1/*`) preserved unmodified.*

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
