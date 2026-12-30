# Red Queen Unified Cognitive Architecture (RQ-UCA) — Readiness Matrix

**Stage 6.5 Baseline (preserved history):** `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`  
**Phase 0 Verified Baseline:** `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files; see `RQ_UCA_PHASE_0_REPORT.md`)  
**Phase 1.1 Baseline (audited `PARTIAL` in Phase 1.1.1):** `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc` (`115` files)  
**Phase 1.1.2–1.1.5 Current Tree:** `7af4c825b1e714678c4af03bb0dd9cca0abc550f84ad0285617354cfd22cfb35` (`124` files; see `docs/phase1_1_2/`–`docs/phase1_1_5/`)  
**Scope:** Honest engineering and scientific readiness assessment across all 8 RQ-UCA layers + MKB + Android/ARM local constraints.  
**Strict Status Taxonomy:** `IMPLEMENTED AND VERIFIED`, `IMPLEMENTED BUT NOT VERIFIED`, `PARTIALLY IMPLEMENTED`, `PROTOTYPE`, `NOT IMPLEMENTED`, `BLOCKED BY DEPENDENCY`.

---

## 1. Eight-Layer RQ-UCA Readiness Matrix

| Layer | Module / Sub-Capability | Current Readiness Status | Evidence / Blocker |
|---|---|---|---|
| **1. Cognitive Core** | `PcNetwork`, `CfcCell`, `EPropRnn` neural substrate | `IMPLEMENTED AND VERIFIED` | Verified in `test_stage1_math`, `test_stage6_3_reasoning` (`18/18`), `test_stage6_3_1_hardening` (`69/69`), `test_stage6_3_2_closed_loop` (`28/28`) |
| **1. Cognitive Core** | `PbwmController`, `LatentWorldModel` (CEM + VFF-RLS `act_dyn_W_`), `MultiHopReasoner`, `StructuralAdapter`, `skill_gate` arbitration | `IMPLEMENTED AND VERIFIED` | `P0.3` intact; **Phase 1.1.2 fixed `skill_gate` contradiction bypass** (blocking `Direct`/`MultiSource`/`Unresolved`/`InvalidEvidence` regardless of `epistemic_uncertainty < 0.72`; verified `55/55` across AVX2/ASan/UBSan/LSan and `3/3` in `phase1_1_3_integration_lab`) |
| **1. Cognitive Core** | `HypothesisEngine` & safe abstention | `IMPLEMENTED AND VERIFIED` | `P0.1`, `P0.2`, `test_phase0_p0_closure` (`30/30` AVX2 & ASan), contradiction status propagated (`invalid_evidence_detected`, `contradiction_status_code`) |
| **2. Language System** | Natural language understanding (NLU), grounded semantic parser, NLG, dialogue bound to cognitive core | `NOT IMPLEMENTED` *(lexical MKB codec ready)* | Reversible MKB `LexicalDecoder` (`CharCodec`) decoupled from binary concept IDs (`lexical_form` via `realize_id`); **no** NLU parser or NLG engine yet (**target: Phase 3**) |
| **3. Perception** | Computer vision, object recognition, OCR, audio DSP, STT, TTS | `NOT IMPLEMENTED` *(MKB ingest bridge exists)* | `MkbConceptStore::ingest_perception_features()` exists; **no** image/audio frontend encoders yet (**target: Phase 3**) |
| **4. Memory** | `WorkingMemory`, `DenseAssociativeMemory`, `ComplementaryLearningSystem`, `ContinualLearningBank` provenance | `IMPLEMENTED AND VERIFIED` | `test_stage6_1_active_memory` (`30/30`), `test_stage6_1_hardening` (`24/24` AVX2/Scalar/ASan), `test_stage6_2_continual_learning` (`16/16`), `phase0_validation_lab` exact 6-digit anchor match |
| **4. Memory (MKB)** | Complete Binary Concept Memory (`MkbConceptStore`, `MkbCognitiveEngine`, `MkbRuleDiscoveryEngine`, `SemanticDecoder`, `LexicalDecoder`, `MkbUncertaintyGate`) | `IMPLEMENTED AND VERIFIED` *(Phase 0 archived binary parity `BLOCKED`)* | `test_phase1_mkb` (AVX2/ASan/UBSan/LSan), `test_phase1_1_2_safety` (`55/55`), `phase1_1_3_integration_lab` (`Arm D flow=3/3 blk=3/3 mh=3/3`), `phase1_1_4_discovery_lab` (`C1=1.0`, `C2=1.0`, `recall=1.0`, `d1–d4=1.0`, `shift=YES`, `FDR=0.0000`). **Remaining blocker:** archived Phase 0 binary absent (`BLOCKED`) |
| **5. Learning** | Supervised online residual adaptation, replay consolidation (`CL-6.5`) | `IMPLEMENTED AND VERIFIED` | `phase0_validation_lab`: `Selective ret=0.684499 fgt=0.163405 | NoReplay ret=0.574349 fgt=0.246461` (exact 6-digit Phase 0 match after `red_queen_agent.cpp:4606` fix and `linalg.cpp` alignment) |
| **6. Autonomy** | `plan_autonomous_subgoals`, empirical hazard avoidance, `DeliberationInput::goal_obs` | `PROTOTYPE` | Hazard-avoiding single-step subgoal planning; lacks multi-goal hierarchy, daemon loop, watchdog |
| **7. Local Runtime** | Deterministic RNG, `Diagnostics`, `Replay`, `StateInspector`, `VerificationRunner`, MKB binary snapshot codec | `PARTIALLY IMPLEMENTED` | Bit-exact determinism across AVX2, Scalar, Debug (`phase1_1_5_backend_parity_lab`), MKB binary snapshot codec; **missing** full agent checkpointing and IPC daemon |
| **8. Hardware Adaptation** | Scalar (`-mno-avx2`) & AVX2 build profiles (`Makefile`) | `IMPLEMENTED AND VERIFIED` *(x86_64 only; ARM64/NEON `NOT IMPLEMENTED`)* | **`LRS-3` fixed (`251,120 B <= 262,144 B` on both AVX2 & Scalar, `diff = 0 B`, threshold untouched)** via 4-lane reduction parity in `src/math/linalg.cpp`; ASan/UBSan/LSan verified; ARMv8/NEON & Android NDK remain Phase 2 targets |

---

## 2. Inter-Layer Dependency Graph

```text
[1. Cognitive Core: Fix E-9 dynamics, E-11 hyp isolation, N-8 calibration, skill_gate]
        │
        ▼
[4. MKB Closure: ConceptRecord + Decoder + Composer + Unified Unknown Gate]
   ├──► [7. Local Runtime: Binary Checkpoint Serialization + Thread/Loop Scheduler + Local IPC API]
   │         └──► [8. Hardware Adaptation: ARM64/NEON, Quantization, RAM Cap, Thermal/Battery Policy]
   ├──► [3. Perception Adapters: Vision/OCR/Audio Encoders → Fixed Vector + MKB Anchors]
   ├──► [2. Language Grounding: Symbol/Phrase Grounding ↔ MKB Concepts & MultiHop/VSA (NO LLM core)]
   └──► [6. Autonomy Engine: Persistent Goal Queue + Event/Schedule Triggers + Safe Shutdown]
```

---

## 3. Target Android / Mid-Range Device Constraints (Not Yet Built or Tested)

| Resource Axis | Target Production Envelope (Mid-Range ARMv8 Device) | Current x86_64 Desktop Baseline | Readiness Gap |
|---|---|---|---|
| **RAM Budget** | $\le 256\text{–}512\text{ MB}$ resident for RQ-UCA Core + MKB | Test binaries: `31.5 MB` RSS (AVX2), `834 MB` (ASan) | No hard heap cap; `std::vector` in `episodic_dam_` / `cl_bank_` grows unbounded without eviction budget |
| **CPU & SIMD** | ARMv8.2-A `aarch64` (`ASIMD`/NEON, `dot-prod`), big.LITTLE affinity | x86_64 AVX2 (`-mavx2`) & scalar (`-mno-avx2`) only | Scalar path works (`-mno-avx2`); zero ARM NEON intrinsics or Android NDK toolchain rules in `Makefile`/CMake |
| **Storage & Persistence** | Versioned mmap/checksummed snapshots ($\le 100\text{ MB}$ MKB+LTM) | In-memory only (process exit loses all learned state) | Binary serializer/deserializer with schema migration & CRC/SHA checks is `NOT IMPLEMENTED` |
| **Battery & Thermal** | Duty-cycled consolidation, background idle sleep, thermal throttle downshift | Tight synchronous CPU loops (`83.9s` benchmark burst) | No `ThermalState`/`PowerMode` policy hook in `DeliberationInput` or `PbwmController` |
| **Local API / Safety** | Bounded step latency SLA, deterministic watchdog & safe stop (`RequestMoreInformation` / `Abstain`) | Synchronous C++ library call (`deliberate_step`) | No async request queue, step timeout cancellation, or hardware watchdog integration |
