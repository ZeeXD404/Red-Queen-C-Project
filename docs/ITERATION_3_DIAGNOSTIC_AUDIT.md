# Red Queen — Iteration 3 Diagnostic & Observability (RQ-DOS) Audit

## 1. Capability Checklist

| RQ-DOS Capability | Status | Evidence / Location |
|---|---|---|
| Structured logging (JSONL, checksum chain) | **PRESENT** | `src/diag/diagnostics.cpp`, `test_diagnostics` 26/26 PASS |
| Runtime levels (`OFF`, `ERROR`, `WARN`, `INFO`, `DEBUG`, `TRACE`) | **PRESENT** | Bit-exact `state_hash=2a213a44459d608d` across all 6 levels |
| Trace ID & Parent Trace ID | **PRESENT** | `ScopedTrace` spans with `trace_id`/`parent_trace_id` |
| State snapshots & diffing | **PRESENT** | `CognitiveStateInspector` (`include/redqueen/diag/state_inspector.hpp`) |
| Decision candidate tracing | **PRESENT (agent-level)** | `decision.evaluate` events for PBWM gains and autonomous subgoal selection |
| Memory operation tracing | **PARTIAL** | Agent-level `memory.CREATE` / `memory.consolidate`; no internal DAM attractor-step tracing |
| Learning / Neural internals tracing | **GAP** | Zero direct instrumentation inside `src/neural/*.cpp` (`eprop_rnn` `v_`, `e_in_`, `eps_v_in_` have no getters or events!) |
| Prediction / World Model internals tracing | **GAP** | Zero events inside `src/simulation/world_model.cpp` (RLS condition number, segment risk breakdown, Dijkstra expansions invisible) |
| Mechanism Synthesis internals tracing | **GAP** | Zero events inside `src/reasoning/mechanism_synthesizer.cpp` or `math_processor.cpp` (evolutionary generations, rejected candidates, CV folds invisible) |
| Error tracking & tamper-evident footer | **PRESENT** | `errors_snapshot()`, checksum chain, missing-footer/bit-flip detection |
| Deterministic replay & divergence detection | **PRESENT** | `ReplayRecorder` & `ReplayRunner` (`include/redqueen/diag/replay.hpp`) |
| Performance profiling | **PARTIAL** | `span.end` logs `wall_us`, `cpu_us`, `alloc_delta`, `peak_live` — **but `alloc_delta`/`peak_live` inherit `MemoryTracker`'s STL blind spot (`F-08`)!** |
| Source / config / seed provenance | **PARTIAL** | Present in JSONL headers & most logs; **missing in `red_queen_lab_report.json` and `audit_manifest.json` (`F-09`)** |
| Decoupled architecture | **VIOLATION (`F-12`)** | Circular includes: `engine/red_queen_agent.cpp` -> `diag/state_inspector.hpp`, while `diag/state_inspector.cpp` & `diag/replay.hpp` -> `engine/red_queen_agent.hpp` |

## 2. Subsystems Actually Emitting Diagnostic Events (Verified by `grep`)
- `grep -n "diag_\|Diagnostic" redqueen/src/{neural,memory,simulation,reasoning,control}/*.cpp` -> **`NO_DIRECT_DIAG_IN_SUBSYSTEMS` (0 hits)**.
- All runtime tracing originates strictly from **`redqueen/src/engine/red_queen_agent.cpp`** (`8` direct `diag_->emit_event` calls plus `ScopedTrace` spans).

## 3. Diagnostic Overhead (Measured in `test_diagnostics`)
| Level | Wall Time (ms) | Overhead vs `OFF_DETACHED` | Events | JSONL Bytes | Exact Parity |
|---|---:|---:|---:|---:|---|
| `OFF_DETACHED` | 1020.591 | 0.000% | 0 | 0 | `true` |
| `OFF` | 1087.022 | **6.509%** | 0 | 0 | `true` |
| `ERROR` | 1204.326 | 18.003% | 0 | 985 | `true` |
| `INFO` | 1131.163 | 10.834% | 122 | 68,087 | `true` |
| `DEBUG` | 1193.342 | 16.927% | 367 | 412,701 | `true` |
| `TRACE` | 1166.415 | 14.288% | 487 | 493,930 | `true` |

*Note:* Even when attached at `OFF`, overhead is `6.5%` (likely branch/clock/string-prep cost inside `ScopedTrace` or timing jitter in container); when detached (`diag_ == nullptr`), overhead is `0%`.

## 4. Can We Currently Answer Root-Cause Questions via RQ-DOS?
- **Why did `RedQueenAgent` pick subgoal X vs direct goal?** **Partially** — `decision.evaluate` logs both scores, but does **not** log the per-segment risk decomposition inside `estimate_segment_risk()` or the Dijkstra path table.
- **Why did `consolidate()` fail to retain Task A?** **No** — RQ-DOS logs `memory.consolidate` returning `replay_loss=...`, **hiding** the fact that `cls_.pc_` is never read by prediction!
- **Did `e-prop` get poisoned by a NaN?** **No** — `eprop_rnn` emits no events and exposes no public getters for `v_`, `eps_v_in_`, or `e_in_`, so silent NaN death (`fr_after=0.0000`) appears as a normal `0`-spike step.
- **Can we reproduce exact runs?** **Yes** for `ReplayRunner` + `test_diagnostics` (`exact_parity=true`), except `red_queen_lab` lacks fingerprint provenance (`F-09`).

## 5. Recommendations
1. Break the `diag/` <-> `engine/` cycle (`F-12`) by exposing a small read-only `ISnapshotProvider` interface (or struct visitor) implemented by `RedQueenAgent`.
2. Add lightweight, compile-time-optional diagnostic hooks + read-only health accessors to `EpropRecurrentNetwork` (`has_nonfinite_state()`), `LatentWorldModel` (RLS condition/risk breakdown), and `MechanismSynthesizer` (generation summary).
3. Fix `MemoryTracker` / `alloc_delta` reporting to distinguish `aligned_buffer_bytes` from total OS RSS / allocator bytes (or hook global allocator in debug/audit builds).
4. Add `ExperimentFingerprint::capture()` to `red_queen_lab.cpp` and `run_full_audit.sh`, and add `hash_source_tree()` extension filtering + delimiter framing (`F-18`).
