# Red Queen Debugging, Replay & Root-Cause Investigation Guide

This guide establishes the reproducible workflow for investigating failures, verifying log integrity, and maintaining strict epistemic honesty when diagnosing root causes.

---

## 1. Unified Error Tracking & Epistemic Discipline

All structured errors are stored as `ErrorRecord` objects containing:
- `error_id`, `category`, `subsystem`, `source_file`, `source_line`, `source_func`
- `trace_id` and `logical_seq` linking directly to the active trace span
- `expected_behavior`, `actual_behavior`, `context_json`
- `repro_info` (`source_hash`, `seed`, `experiment_id`)
- `suspected_causes` (explicitly marked as hypotheses, not facts)
- `status` (`ObservedFailure`, `SuspectedCause`, `ExperimentallySupportedCause`, `ConfirmedRootCause`)
- `supporting_evidence`

### Hard Epistemic Guard
`DiagnosticSession` **refuses** to treat an error as a confirmed root cause without non-empty evidence:
- Creating an error with `ErrorStatus::ConfirmedRootCause` and empty `supporting_evidence` automatically downgrades it to `SuspectedCause`.
- Calling `update_error_status(id, ErrorStatus::ConfirmedRootCause, "")` returns `false` and leaves the record unchanged.
- `update_error_status(id, ErrorStatus::ExperimentallySupportedCause, "")` likewise returns `false`.

Validation errors inside `RedQueenAgent` call `RQ_DIAG_ERROR(...)` **before** rethrowing the original exception, so exceptions are never swallowed or masked.

---

## 2. Verifying Log Integrity Before Debugging

Always validate an experiment JSONL trace before relying on it:

```cpp
auto val = redqueen::diag::DiagnosticSession::validate_jsonl_log(
    "logs/run.jsonl",
    expected_source_hash,   // optional: pass "" to check internal consistency only
    expected_experiment_id, // optional: pass "" to check internal consistency only
    /*require_footer=*/true);

if (!val.valid) {
  // Check val.bad_checksum_line, val.parse_error_line, val.mixed_source_hash,
  // val.mixed_experiment_id, val.missing_header, val.missing_footer, val.truncated
}
```

Do not mix logs from different `source_hash` builds or different `experiment_id` values.

---

## 3. Deterministic Recording & Replay

Use `ReplayRecorder` to record inputs, full `RedQueenConfig`, seed, `ExperimentFingerprint`, `initial_state_hash`, and per-step post-state hashes/outputs:

```cpp
#include "redqueen/diag/replay.hpp"

// Record
redqueen::diag::ReplayRecorder rec;
rec.begin("exp_id", fp, agent);
for (const auto& in : inputs) {
  auto res = agent.deliberate_step(in);
  rec.record_step(in, res, agent);
}
rec.save_jsonl("logs/exp_replay.jsonl", /*prevent_overwrite=*/true);

// Load & Replay
redqueen::diag::ReplayTrace trace;
std::string err;
if (!redqueen::diag::ReplayRecorder::load_jsonl("logs/exp_replay.jsonl", trace, &err)) {
  // Corrupt or truncated replay file
}
auto rep = redqueen::diag::ReplayRunner::replay(trace, &fp, /*float_tol=*/0.0, &diag);
```

### Interpreting `ReplayReport`
- `reproduced == true && max_prediction_diff == 0.0 && max_action_diff == 0.0`: exact bit-for-bit reproduction of initial state, every step's `post_state_hash`, `output_prediction`, `planned_action`, and `chosen_strategy`.
- `initial_state_matched == false`: seed, config, or initialization code differs from recording.
- `first_divergent_step >= 0`: exact first step where state hash, prediction, action, or strategy diverged; if a `DiagnosticSession*` is passed, a `ReplayDivergence` error is automatically recorded.
- `environment_matched == false`: `source_hash` or `fp_contract` differs from the recorded build (floating-point rounding may differ if compiler optimization or FMA flags changed).

---

## 4. Recommended Investigation Workflow

1. **Validate logs:** run `DiagnosticSession::validate_jsonl_log()`.
2. **Inspect errors:** read `diag.errors_snapshot()` and locate the `trace_id` of the first `ObservedFailure`.
3. **Reconstruct trace tree:** call `diag.reconstruct_trace_tree(root_trace_id)` to inspect parent-child execution flow, decisions, memory ops, and state deltas leading into the failure.
4. **Replay deterministically:** re-run the saved `ReplayTrace` via `ReplayRunner::replay()` with `float_tol = 0.0` to confirm exact reproduction or pinpoint `first_divergent_step`.
5. **Isolate & verify cause:** test a hypothesis via targeted unit test or input perturbation; only promote an error to `ExperimentallySupportedCause` or `ConfirmedRootCause` with concrete experimental evidence attached.
6. **Verify zero regression:** run `make -C redqueen test` (including `diag_tests`, `v2_tests`, `stage7`, `stage11`).
