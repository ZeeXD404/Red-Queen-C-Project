# Red Queen Unified Cognitive Architecture (RQ-UCA) — Readiness Matrix

**Stage 6.5 Baseline (preserved history):** `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`  
**Phase 0 Verified Baseline:** `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files; see `RQ_UCA_PHASE_0_REPORT.md`)  
**Phase 1.1 Baseline (audited `PARTIAL` in Phase 1.1.1):** `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc` (`115` files); Phase 1.1.1 lab FP: `10136369f0d329d5edcf4771520688452c0cb204f20154457102487efb965902` (`116` files; see `docs/phase1_1_1/README.md`)  
**Scope:** Honest engineering and scientific readiness assessment across all 8 RQ-UCA layers + MKB + Android/ARM local constraints.  
**Strict Status Taxonomy:** `IMPLEMENTED AND VERIFIED`, `IMPLEMENTED BUT NOT VERIFIED`, `PARTIALLY IMPLEMENTED`, `PROTOTYPE`, `NOT IMPLEMENTED`, `BLOCKED BY DEPENDENCY`.

---

## 1. Eight-Layer RQ-UCA Readiness Matrix

| Layer | Module / Sub-Capability | Current Readiness Status | Evidence / Blocker |
|---|---|---|---|
| **1. Cognitive Core** | `PcNetwork`, `CfcCell`, `EPropRnn` neural substrate | `IMPLEMENTED AND VERIFIED` | Verified in `unit_stage3_neural`, `E-7`, `N-1/N-2`, `san_avx2` (`16/16 PASS` on `f81cfe23...`) |
| **1. Cognitive Core** | `PbwmController`, `LatentWorldModel` (CEM + VFF-RLS `act_dyn_W_`), `MultiHopReasoner`, `StructuralAdapter`, `skill_gate` arbitration | `IMPLEMENTED AND VERIFIED` *(Phase 0 scope)* | `P0.3`: `E-9` `Full=0.950` main (`d_dg=+0.988`), `0.900` held-out (`d_dg=+1.244`), zero target leakage, traceable `ActionSource` (`X3: 12/12`); **known limits:** 1-step actuator delay, secondary 44-step stress test, and **Phase 1.1.1 B2 defect:** MKB `Contradictory` (`u=0.635 < 0.72`) fails to block `skill_gate` (`0/5`) |
| **1. Cognitive Core** | `HypothesisEngine` & safe abstention | `IMPLEMENTED AND VERIFIED` *(Phase 0 scope)* | `P0.1` (`E-11 Full=1.000, ret=0.943, interf=0.030`, domain held-out `0.999/0.000`); `P0.2` (`N-8 E2`, `50/50` cold episodic held-out, `SELF-07` intact); `reason_about()` MKB contradiction abstention `5/5` |
| **2. Language System** | Natural language understanding (NLU), grounded semantic parser, NLG, dialogue bound to cognitive core | `NOT IMPLEMENTED` *(lexical MKB codec ready)* | Reversible MKB `LexicalDecoder` (`CharCodec`: `Fixed21`, `VariableVarint`, `PrefixFreeTiered`, `HierarchicalNamespace`) exists in `src/mkb/`; **no** NLU dependency parser, intent-to-VSA binder, or planner-to-NLG engine yet (**next target: Phase 3**) |
| **3. Perception** | Computer vision, object recognition, OCR, audio DSP, STT, TTS | `NOT IMPLEMENTED` *(MKB ingest bridge exists)* | `MkbConceptStore::ingest_perception_features()` provides MKB feature anchoring; **no** image/tensor/OCR/audio/FFT/camera/mic frontend encoders yet (**next target: Phase 3**) |
| **4. Memory** | `WorkingMemory`, `DenseAssociativeMemory` (DAM + `recall_evidence_summary`), `ComplementaryLearningSystem` (CLS), `ContinualLearningBank` provenance | `IMPLEMENTED AND VERIFIED` | `T1`–`T5`, `E-7` (`d=3.24` main, `3.27` held-out), `P0.2` provenance/duplicate/radial/angular OOD calibration (`50/50`) |
| **4. Memory (MKB)** | Complete Binary Concept Memory (`MkbBitstream`, `CharCodec`, `BinaryNumber`, `MkbConceptStore`, `SemanticDecoder`, `LexicalDecoder`, `MkbUncertaintyGate`, opt-in VSA/Core coupling) | **`PARTIALLY IMPLEMENTED`** *(audited Phase 1.1.1)* | Verified causal fallback (`mse 0.000406` vs wrong `0.795478`, `d=367.32`), `C1` pre-registered pair recombination (`1.000`), `0` ID collisions (2,000 IDs), `vsa↔mkb` conflict sync; **open gaps:** Phase 0 binary parity `BLOCKED`, `P0_4.SelectivePriority` guard regression (`red_queen_agent.cpp:4606`), `skill_gate` under-threshold (`0.635 < 0.72`), `update_prototype_state()` lacks `NaN` validation, `C2` native rule discovery `NOT IMPLEMENTED`, MKB OFF embeds `>= 1,025 B` members |
| **5. Learning** | Supervised online residual adaptation, replay consolidation (`CL-6.5`) | `IMPLEMENTED AND VERIFIED` *(supervised Phase 0 scope; `P0_4` OFF-mode diff open)* | `P0.4`: `N-5 E2` (`main=1.000, abl=0.100, heldout=0.834`); `CL-6.5` mean fgt `0.0186`. **Phase 1.1.1 note:** `P0_4.SelectivePriority` MKB OFF shifted `0.684499/0.163405` → `0.685488/0.173379` (`sym_promos=0`) |
| **6. Autonomy** | `plan_autonomous_subgoals`, empirical hazard avoidance, `DeliberationInput::goal_obs` | `PROTOTYPE` | Hazard-avoiding single-step subgoal planning (`N-9`: `1.000`); lacks multi-goal hierarchy, event/schedule daemon loop, long-horizon monitor & safety watchdog |
| **7. Local Runtime** | Deterministic RNG, `Diagnostics`, `Replay`, `StateInspector`, `VerificationRunner`, MKB binary snapshot codec | `PARTIALLY IMPLEMENTED` | Bit-exact determinism (`T9=0.000`, `26/26` `rel_avx2`, `9/9` `debug`, `16/16` `san_avx2` on `f81cfe23...`), MKB store+lexical binary serialization (`CRC32C`/`SHA-256`); **missing** full `RedQueenAgent`+`cl_bank_`+`episodic_dam_` state checkpointing, IPC/local API daemon |
| **8. Hardware Adaptation** | Scalar (`-mno-avx2`) & AVX2 build profiles (`Makefile`) | `PARTIALLY IMPLEMENTED` | `16/16` `san_avx2` & `9/9` `debug_avx2` pass (`f81cfe23...`); **`scalar_stage6_1_hardening` fails `LRS-3`** (`283,440 > 262,144 B` — proven 1-ULP extra `HypothesisEntry`, zero leak, zero MKB); **zero** Android NDK build, ARMv8/NEON kernels, INT8/FP16 quantization, battery/thermal scheduler, or global STL pool cap |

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
