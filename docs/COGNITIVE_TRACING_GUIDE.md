# Red Queen Cognitive Tracing Guide

This guide describes how to attach a `DiagnosticSession`, filter cognitive events, inspect read-only state snapshots, and reconstruct execution trees without perturbing Red Queen's behavior or determinism.

---

## 1. Attaching & Configuring a Diagnostic Session

```cpp
#include "redqueen/core/fingerprint.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"

auto fp = redqueen::core::ExperimentFingerprint::capture(
    "my_experiment", "obs4_act2", "", {202642});

redqueen::diag::DiagConfig dcfg;
dcfg.global_level = redqueen::diag::DiagLevel::INFO;
dcfg.set_subsystem_level(redqueen::diag::Subsystem::Planning,
                         redqueen::diag::DiagLevel::DEBUG);
dcfg.set_category_enabled(redqueen::diag::EventCategory::MemoryOp, true);
dcfg.experiment_id = "my_experiment";
dcfg.sink = redqueen::diag::OutputSink::MemoryAndJsonl;
dcfg.jsonl_path = "logs/my_experiment_trace.jsonl";
dcfg.prevent_overwrite = true;  // refuses to clobber existing log files
dcfg.max_ring_events = 8192;
dcfg.max_file_bytes = 32u * 1024u * 1024u;
dcfg.max_payload_bytes = 4096;

redqueen::diag::DiagnosticSession diag;
if (!diag.begin_session(dcfg, fp, 202642)) {
  // Handle error (e.g., existing file blocked by prevent_overwrite)
}

redqueen::engine::RedQueenAgent agent(agent_cfg);
agent.attach_diagnostics(&diag);

// Run cognitive steps normally
auto res = agent.deliberate_step(input);

agent.detach_diagnostics();
diag.end_session("COMPLETED");
```

You can also adjust filtering live between steps:
- `diag.set_global_level(DiagLevel::TRACE);`
- `diag.set_subsystem_level(Subsystem::Metacognition, DiagLevel::DEBUG);`
- `diag.set_category_enabled(EventCategory::Decision, false);`
- `diag.set_verbosity(0);` (strips state deltas and compacts payloads to 160 bytes)

---

## 2. Reading Hierarchical Trace Events

Every `TraceEvent` carries:
- `trace_id` / `parent_trace_id`: span nesting reconstructed via `diag.reconstruct_trace_tree(root_trace_id)`
- `event_id` / `logical_seq`: strictly monotonic session-wide order
- `timestamp_us`: monotonic microseconds since session start (`steady_clock`)
- `subsystem`, `category`, `level`, `status` (`OK`, `SKIP`, `WARN`, `FAIL`)
- `evidence_origin`:
  - `COMPUTED`: values directly produced by an executed algorithm (e.g., candidate scores, prediction MSE, 3-way fusion weights)
  - `OBSERVED`: directly observed runtime inputs, errors, or measurements (e.g., `input.received`, `memory.CREATE`, span wall/CPU timings)
  - `POST_HOC_NOTE`: summary or human annotation (never mixed with computed traces)
- `state_delta`: read-only JSON diff emitted on `span.end` when `record_state_deltas` is enabled and `Core`/`DEBUG`/`StateTransition` passes filtering
- `error_id`: links directly to the corresponding `ErrorRecord` when a failure occurred
- `prev_checksum` / `record_checksum`: FNV-1a chain hash linking records sequentially

---

## 3. Decision & Reasoning Trace Records

When `Metacognition` or `Planning` executes with `DEBUG` level and `EventCategory::Decision` enabled, actual computed candidate scores are emitted verbatim:

- **Metacognition (`continuous_actor_critic_gains`):** records every continuous channel gain (`g_mem`, `g_pred`, `g_sim`, `g_hyp`, `g_replay`, `g_explore`, plus any dynamically expanded `dyn_ch_k`), constraint validity (`[0, 1]`), selected dominant channel, and confidence.
- **Planning (`imagined_total_score_vs_direct_cem`):** records `direct_goal` vs `best_autonomous_subgoal`, their real imagined scores, rejection reason (`lower_imagined_score` or `did_not_beat_direct`), `direct_risk`, `graph_seeds`, and outcome score.

---

## 4. Safe Read-Only State Inspection & Diffing

`CognitiveStateInspector` operates strictly on `const engine::RedQueenAgent&` and never mutates live cognitive state or RNG:

```cpp
#include "redqueen/diag/state_inspector.hpp"

redqueen::diag::StateHistoryBuffer history(128);
auto snap_before = redqueen::diag::CognitiveStateInspector::capture(agent, 0);
history.push(snap_before);

agent.deliberate_step(input);

auto snap_after = redqueen::diag::CognitiveStateInspector::capture(agent, 1);
history.push(snap_after);

auto diff = redqueen::diag::CognitiveStateInspector::diff(snap_before, snap_after);
std::string diff_json = redqueen::diag::CognitiveStateInspector::diff_to_json(diff);
```

Snapshots hash 60+ state observables spanning representation dimensions, working memory occupancy/salience, episodic DAM count, concept count, predictive coding free energy and L2 norms, CfC hidden norm, e-prop firing rate and synaptic counts, world-model graph size and reward stats, VSA vocabulary size, hypothesis formula/MSE/BIC, controller TD error/channels/strategies, dynamic topology, active objective, dynamic objectives, and retained mechanism records.

---

## 5. Profiling & Diagnostic Overhead Inspection

Every `ScopedTrace` captures:
- Wall time (`std::chrono::steady_clock`, microseconds)
- Thread CPU time (`CLOCK_THREAD_CPUTIME_ID`, microseconds on Linux)
- Tracked cognitive heap delta (`alloc_delta`) and `peak_live` via `core::MemoryTracker`
- Internal `diag_overhead_us` spent recording the span end event

Retrieve aggregated per-subsystem stats via `diag.profile_snapshot()` or export a complete JSON summary with `diag.export_report_json()`.
