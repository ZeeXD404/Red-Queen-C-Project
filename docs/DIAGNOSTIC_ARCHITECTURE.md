# Red Queen Diagnostic & Cognitive Observability Architecture

**Source Fingerprint (with diagnostic infrastructure):** `6dbc1105c43eb6c2 (60 files)`  
**Compiler & FP Contract:** `g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude` (`ieee754_no_fma_contraction`)

---

## 1. Forensic Audit of Pre-Existing Mechanisms

Before designing new observability modules, the existing `/redqueen` codebase was audited to avoid duplication:

| Existing Facility | Location | Reused Directly? | Gaps Identified |
|---|---|---|---|
| `ExperimentFingerprint` | `include/redqueen/core/fingerprint.hpp` | **Yes** (source/binary hash, compiler flags, FP contract, FNV-1a helpers) | No event/session log pinning or tamper-evident log chain validator |
| `MemoryTracker`, `AlignedBuffer`, `BumpArena` | `include/redqueen/core/memory_arena.hpp` | **Yes** (live/peak cognitive heap bytes, `VmRSS`/`VmHWM`) | No per-subsystem alloc delta or separate diagnostic memory accounting |
| `ScopedTimer`, `Stopwatch` | `include/redqueen/core/profiler.hpp` | **Yes** (kept intact for cycle latency) | No `CLOCK_THREAD_CPUTIME_ID` CPU-time profiling or diagnostic overhead tracking |
| `std::invalid_argument` / `throw` | `src/engine/red_queen_agent.cpp` & subsystems | **Yes** (preserved verbatim, never swallowed) | No structured `ErrorRecord`, error ID, trace correlation, or epistemic status |
| Experiment JSON logs | `experiments/*.cpp`, `scripts/verify_lab_logs.py` | **Yes** (preserved verbatim) | No unified runtime event bus, hierarchical spans, state diffing, or replay runner |

---

## 2. Design Principles

1. **Zero cognitive side effects:** Diagnostic code never consumes `math::DeterministicRng`, never modifies weights/memories/hypotheses, and never alters control flow.
2. **Non-intrusive coupling:** `RedQueenAgent` holds only an optional non-owning `diag::DiagnosticSession* diag_ = nullptr` (`attach_diagnostics()` / `detach_diagnostics()`). Subsystems expose `const` accessors for read-only inspection.
3. **Reuse over duplication:** `core::ExperimentFingerprint` provides FNV-1a hashing and environment provenance; `core::MemoryTracker` provides cognitive heap tracking (diagnostic ring buffers use `std::deque` outside `AlignedBuffer` so cognitive `live_bytes` remains exact).
4. **Honest epistemology:** Trace records distinguish `COMPUTED`, `OBSERVED`, and `POST_HOC_NOTE`. Error records distinguish `ObservedFailure`, `SuspectedCause`, `ExperimentallySupportedCause`, and `ConfirmedRootCause`, and reject `ConfirmedRootCause` without non-empty supporting evidence.
5. **Bounded resources & tamper evidence:** Configurable ring cap (`max_ring_events`), file cap (`max_file_bytes`), payload cap (`max_payload_bytes`), overwrite refusal (`prevent_overwrite = true`), and separate `file_chain_checksum_` tracking so capped JSONL files remain strictly chain-valid.

---

## 3. Module Architecture

```text
redqueen/
  include/redqueen/diag/
    diagnostics.hpp       # DiagnosticSession, DiagConfig, TraceEvent, ErrorRecord,
                          # DecisionTraceRecord, MemoryOpRecord, LearningOpRecord,
                          # SubsystemProfileStats, LogValidationResult, ScopedTrace,
                          # RQ_DIAG_ERROR macro
    state_inspector.hpp   # CognitiveStateSnapshot, FieldDelta, StateDiff,
                          # StateHistoryBuffer, CognitiveStateInspector
    replay.hpp            # ReplayConfigManifest, ReplayStepRecord, ReplayTrace,
                          # ReplayReport, ReplayRecorder, ReplayRunner
  src/diag/
    diagnostics.cpp       # Thread-safe ring + JSONL writer, FNV-1a chain validator,
                          # trace-tree reconstruction, CLOCK_THREAD_CPUTIME_ID profiling
    state_inspector.cpp   # Read-only snapshot capture, canonical FNV-1a state hashing,
                          # field-level diffing and JSON serialization
    replay.cpp            # IEEE-754 exact (17-digit) JSONL replay serializer/loader,
                          # environment check, bit-exact replay verifier
  tests/
    test_diagnostics.cpp  # Unit, integration, tamper, cap, concurrency, replay,
                          # and 6-mode overhead/determinism benchmark suite
```

---

## 4. Diagnostic Levels, Filtering & Resource Controls

### Levels (`DiagLevel`)
`OFF (0) < ERROR (1) < WARN (2) < INFO (3) < DEBUG (4) < TRACE (5)`

Lock-free atomic fast-path (`global_level_atomic_`, `subsystem_levels_atomic_[17]`, `category_mask_atomic_`, `profiling_atomic_`) lets disabled calls return in a few atomic loads without acquiring `mu_`.

### Runtime Controls
- `set_global_level(DiagLevel)`
- `set_subsystem_level(Subsystem, DiagLevel)` (independent override per subsystem)
- `set_category_enabled(EventCategory, bool)` (bitmask across `Execution`, `StateTransition`, `Decision`, `MemoryOp`, `LearningUpdate`, `Error`, `Performance`, `Replay`, `Lifecycle`)
- `set_verbosity(0 | 1 | 2)` (`0` strips `state_delta` and compacts payload to 160 bytes)
- Output sinks (`OutputSink`): `None`, `MemoryRing`, `Stderr`, `JsonlFile`, `MemoryAndJsonl`

### Thread Safety
- Per-thread span stack (`thread_local std::vector<SpanStackEntry>`) preserves accurate `parent_trace_id` nesting across concurrent threads.
- Shared ring buffer, error list, profile stats, and JSONL file writes are serialized under `std::mutex mu_`.
- Verified with 6 concurrent threads emitting 720 events with zero loss and an unbroken JSONL checksum chain.

---

## 5. Subsystems Covered

`Core`, `Input`, `Representation`, `Learning`, `Memory`, `Hypothesis`, `Prediction`, `Reasoning`, `Planning`, `GoalManagement`, `Metacognition`, `SelfCorrection`, `MechanismSynthesis`, `Controller`, `WorldModel`, `Replay`, `Profiler`.

### Instrumented Agent Entry Points
- `RedQueenAgent::deliberate_step()`: root span, input event, memory CREATE/RETRIEVE, representation growth/prune, metacognition `DecisionTraceRecord`, mechanism operator spawn, hypothesis revision/falsification, 3-way neural prediction fusion, learning MSE before/after, active objective, and full read-only pre/post `StateDiff`.
- `RedQueenAgent::cognitive_step()`: root span and learning MSE before/after.
- `RedQueenAgent::consolidate()`, `solve_math()`, `discover_law()`, `register_relation()`, `imagine_plan()`, `plan_autonomous_subgoals()` (including planning `DecisionTraceRecord` comparing `direct_goal` vs `best_autonomous_subgoal`).
- Validation error capture (`RQ_DIAG_ERROR`) before every `throw` in `project_vector_to_vsa`, `cognitive_step`, `deliberate_step`, and `plan_autonomous_subgoals`.

---

## 6. JSONL Integrity & Chain Checksumming

Every JSONL session file starts with `session_header` (pinning `source_hash`, `binary_hash`, `compiler_flags`, `fp_contract`, `experiment_id`, `seed`, and `diag_config`) and ends with `session_footer` (recording drop counts and `total_errors`). Each line chains:

```text
record_checksum = FNV1a_64(prev_checksum + "|" + line_without_record_checksum + "}")
```

`DiagnosticSession::validate_jsonl_log()` rejects:
- Malformed JSON syntax
- Broken `prev_checksum` links or bit-flip/content tampering
- Mixed or mismatched `source_hash` or `experiment_id`
- Missing `session_header` or missing `session_footer` (truncation)

When `max_file_bytes` is hit, dropped events do **not** advance `file_chain_checksum_`, preserving strict chain validity across the written records and closing footer.
