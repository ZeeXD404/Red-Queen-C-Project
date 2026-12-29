# Red Queen Unified Cognitive Architecture (RQ-UCA) — Readiness Matrix

**Stage Baseline:** Stage 6.5 (`9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`)  
**Scope:** Honest engineering and scientific readiness assessment across all 8 RQ-UCA layers + MKB + Android/ARM local constraints.  
**Strict Status Taxonomy:** `IMPLEMENTED AND VERIFIED`, `IMPLEMENTED BUT NOT VERIFIED`, `PARTIALLY IMPLEMENTED`, `PROTOTYPE`, `NOT IMPLEMENTED`, `BLOCKED BY DEPENDENCY`.

---

## 1. Eight-Layer RQ-UCA Readiness Matrix

| Layer | Module / Sub-Capability | Current Readiness Status | Evidence / Blocker |
|---|---|---|---|
| **1. Cognitive Core** | `PcNetwork`, `CfcCell`, `EPropRnn` neural substrate | `IMPLEMENTED AND VERIFIED` | Verified in `unit_stage3_neural`, `E-7`, `N-1/N-2`, `san_stage6_5_validation` |
| **1. Cognitive Core** | `PbwmController`, `LatentWorldModel` (CEM planner), `MultiHopReasoner`, `StructuralAdapter` | `PARTIALLY IMPLEMENTED` | `N-9`, `E-8`, `E-10` pass on targeted checks; **`E-9` fails (`0.50` main, `0.30` held-out)** because `PbwmController` lacks dynamics-sign credit assignment into `LatentWorldModel`; `skill_gate` action bypassed when CEM outputs (`red_queen_agent.cpp:3027`) |
| **1. Cognitive Core** | `HypothesisEngine` & safe abstention | `PARTIALLY IMPLEMENTED` | `N-3`/`N-4` pass, OOD/Conflict abstain `1.000`; **fails `N-8` known acceptance (`known_ok=0.000`) & causes `E-11` interference (`Full=0.150` vs `NoHypRev=1.000`)** |
| **2. Language System** | Natural language understanding (NLU), grounded semantic parser, NLG, dialogue bound to cognitive core | `NOT IMPLEMENTED` | Zero tokenizer/parser/lexer/NLG engine in `src/` or `include/`; only ASCII string labels in `VsaReasoningEngine` / diagnostics; **`BLOCKED BY DEPENDENCY`** on unified MKB |
| **3. Perception** | Computer vision, object recognition, OCR, audio DSP, STT, TTS | `NOT IMPLEMENTED` | No image/tensor/audio/FFT/camera/mic ingestion modules; `RedQueenAgent` consumes fixed numeric `math::Vector` only |
| **4. Memory** | `WorkingMemory`, `DenseAssociativeMemory` (DAM), `ComplementaryLearningSystem` (CLS), `ContinualLearningBank` provenance | `IMPLEMENTED AND VERIFIED` | `T1`–`T5` write/retrieval isolation & DAM→CL provenance (`1.000`), `E-7` (`d=3.24` main, `3.27` held-out) |
| **4. Memory (MKB)** | Encoded Concept Memory (bidirectional `ConceptProto ↔ VSA_ID ↔ DAM`, decoder, composer, unified unknown gate) | `PROTOTYPE` / `PARTIAL` | `ConceptPrototype`, `VsaReasoningEngine`, `StructuralAdapter` exist separately; `CONSOLIDATED_AS` is a literal tag; **no decoder, no semantic composer, no unified ConceptRecord** |
| **5. Learning** | Supervised online residual adaptation, replay consolidation (`CL-6.5`) | `PARTIALLY IMPLEMENTED` | `N-1/N-2` (`0.997–1.00`), `CL-6.5` provenance (`1.000`), `SelectivePriority` > `NoReplay`; **forgetting `0.415–0.512`**, `N-5` held-out `0.691`, `E-11` Full `0.150`, true unsupervised continual discovery weak |
| **6. Autonomy** | `plan_autonomous_subgoals`, empirical hazard avoidance, `DeliberationInput::goal_obs` | `PROTOTYPE` | Hazard-avoiding single-step subgoal planning (`N-9`: `1.000`); lacks multi-goal hierarchy, event/schedule daemon loop, long-horizon monitor & safety watchdog |
| **7. Local Runtime** | Deterministic RNG, `Diagnostics`, `Replay`, `StateInspector`, `VerificationRunner` | `PARTIALLY IMPLEMENTED` | Bit-exact determinism (`T9=0.000`), structured logs, verification runner work; **missing** persistent disk checkpointing/serialization of `RedQueenAgent` state, IPC/local API daemon, live telemetry bus |
| **8. Hardware Adaptation** | Scalar (`-mno-avx2`) & AVX2 build profiles (`Makefile`) | `PARTIALLY IMPLEMENTED` | Scalar path passes (`scalar_stage6_5_validation`), `MemoryTracker` tracks `AlignedBuffer` only; **zero** Android NDK build, ARMv8/NEON kernels, INT8/FP16 quantization, battery/thermal scheduler, or RAM-budget allocator (`AlignedBuffer` excludes STL heap) |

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
