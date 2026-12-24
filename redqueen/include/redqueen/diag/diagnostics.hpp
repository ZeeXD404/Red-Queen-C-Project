#pragma once

#include "redqueen/core/fingerprint.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace redqueen::diag {

// Configurable diagnostic severity / verbosity levels.
// Changing diagnostic level must NEVER alter cognitive behavior or RNG consumption.
enum class DiagLevel : std::uint8_t {
  OFF = 0,
  ERROR = 1,
  WARN = 2,
  INFO = 3,
  DEBUG = 4,
  TRACE = 5
};

enum class Subsystem : std::uint8_t {
  Core = 0,
  Input,
  Representation,
  Learning,
  Memory,
  Hypothesis,
  Prediction,
  Reasoning,
  Planning,
  GoalManagement,
  Metacognition,
  SelfCorrection,
  MechanismSynthesis,
  Controller,
  WorldModel,
  Replay,
  Profiler,
  COUNT
};

inline constexpr std::size_t kNumSubsystems = static_cast<std::size_t>(Subsystem::COUNT);

enum class EventCategory : std::uint8_t {
  Execution = 0,
  StateTransition = 1,
  Decision = 2,
  MemoryOp = 3,
  LearningUpdate = 4,
  Error = 5,
  Performance = 6,
  Replay = 7,
  Lifecycle = 8
};

enum class OutputSink : std::uint8_t {
  None = 0,
  MemoryRing = 1,
  Stderr = 2,
  JsonlFile = 3,
  MemoryAndJsonl = 4
};

enum class ErrorCategory : std::uint8_t {
  InvalidInput = 0,
  NumericalInstability,
  DimensionMismatch,
  ResourceExhausted,
  InvariantViolation,
  PlanningFailure,
  HypothesisFalsification,
  LogCorruption,
  ReplayDivergence,
  SubsystemException
};

// Epistemic status strictly distinguishing observation from proven root cause.
enum class ErrorStatus : std::uint8_t {
  ObservedFailure = 0,
  SuspectedCause = 1,
  ExperimentallySupportedCause = 2,
  ConfirmedRootCause = 3
};

enum class EvidenceOrigin : std::uint8_t {
  Computed = 0,    // Directly produced by an executed algorithm
  Observed = 1,    // Measured input/output/runtime quantity
  PostHocNote = 2  // Human or summary annotation (never confused with computed trace)
};

const char* to_string(DiagLevel level) noexcept;
const char* to_string(Subsystem sub) noexcept;
const char* to_string(EventCategory cat) noexcept;
const char* to_string(ErrorCategory cat) noexcept;
const char* to_string(ErrorStatus status) noexcept;
const char* to_string(EvidenceOrigin origin) noexcept;
DiagLevel parse_diag_level(const std::string& s) noexcept;

inline constexpr std::uint32_t category_bit(EventCategory cat) noexcept {
  return 1u << static_cast<std::uint32_t>(cat);
}

struct DiagConfig {
  DiagLevel global_level = DiagLevel::OFF;
  // Per-subsystem overrides: -1 inherits global_level, otherwise cast to DiagLevel [0..5]
  std::array<std::int8_t, kNumSubsystems> subsystem_levels{};
  std::uint32_t category_mask = 0xFFFFFFFFu;
  OutputSink sink = OutputSink::MemoryRing;
  std::string jsonl_path;
  bool prevent_overwrite = true;  // Refuse to clobber pre-existing experiment log files
  std::string experiment_id = "default_exp";
  std::string runtime_config_summary;
  std::size_t max_ring_events = 8192;
  std::size_t max_file_bytes = 32u * 1024u * 1024u;
  std::size_t max_payload_bytes = 4096;
  std::uint8_t verbosity = 1;  // 0=compact, 1=standard, 2=full
  bool record_state_deltas = true;
  bool record_decision_candidates = true;
  bool record_memory_ops = true;
  bool profile_subsystems = true;
  bool thread_safe = true;
  bool emit_timestamps = true;

  DiagConfig() { subsystem_levels.fill(-1); }

  void set_subsystem_level(Subsystem sub, DiagLevel level) noexcept {
    const std::size_t idx = static_cast<std::size_t>(sub);
    if (idx < kNumSubsystems) {
      subsystem_levels[idx] = static_cast<std::int8_t>(level);
    }
  }

  void set_category_enabled(EventCategory cat, bool enabled) noexcept {
    const std::uint32_t bit = category_bit(cat);
    if (enabled) category_mask |= bit;
    else category_mask &= ~bit;
  }

  std::string to_json() const;
};

struct TraceEvent {
  std::uint64_t trace_id = 0;
  std::uint64_t parent_trace_id = 0;
  std::uint64_t event_id = 0;
  std::uint64_t logical_seq = 0;
  std::uint64_t timestamp_us = 0;
  DiagLevel level = DiagLevel::INFO;
  Subsystem subsystem = Subsystem::Core;
  EventCategory category = EventCategory::Execution;
  EvidenceOrigin evidence_origin = EvidenceOrigin::Observed;
  std::string event_type;
  std::string input_ref;
  std::string output_ref;
  std::string status = "OK";  // OK | SKIP | WARN | FAIL
  std::string state_delta_json;
  std::string payload_json;
  std::uint64_t error_id = 0;
  std::uint64_t thread_tag = 0;
  std::string prev_checksum;
  std::string record_checksum;

  std::string canonical_body() const;
  std::string to_jsonl(const std::string& source_hash,
                       const std::string& experiment_id) const;
};

struct ErrorRecord {
  std::uint64_t error_id = 0;
  ErrorCategory category = ErrorCategory::SubsystemException;
  Subsystem subsystem = Subsystem::Core;
  std::string source_file;
  std::uint32_t source_line = 0;
  std::string source_func;
  std::uint64_t trace_id = 0;
  std::string context_json;
  std::string expected_behavior;
  std::string actual_behavior;
  std::string repro_info;
  std::vector<std::string> suspected_causes;
  ErrorStatus status = ErrorStatus::ObservedFailure;
  std::string supporting_evidence;
  std::uint64_t logical_seq = 0;

  std::string to_json() const;
};

struct DecisionTraceRecord {
  std::string selection_criterion;
  std::vector<std::string> candidate_labels;
  std::vector<double> candidate_scores;
  std::vector<bool> candidate_constraints_ok;
  std::vector<std::string> rejected_reasons;
  std::size_t selected_index = 0;
  std::string selected_label;
  double confidence = 0.0;
  std::string prediction_inputs_json;
  double outcome_score = 0.0;
  bool has_outcome = false;

  std::string to_json() const;
};

struct MemoryOpRecord {
  std::string op_kind;  // CREATE | RETRIEVE | UPDATE | CONSOLIDATE | DELETE | INTERFERENCE | EVICT
  std::string store_name;
  std::string slot_or_id;
  double key_norm = 0.0;
  double similarity = 0.0;
  double salience_before = 0.0;
  double salience_after = 0.0;
  double value_delta_l2 = 0.0;
  std::string trigger_op;

  std::string to_json() const;
};

struct LearningOpRecord {
  std::string module_name;
  std::string param_group;
  double learning_rate = 0.0;
  double pred_error_before = 0.0;
  double pred_error_after = 0.0;
  double param_delta_l2 = 0.0;
  std::size_t rep_dim_before = 0;
  std::size_t rep_dim_after = 0;
  double retention_mse = -1.0;
  double forgetting_delta = 0.0;

  std::string to_json() const;
};

struct SubsystemProfileStats {
  std::uint64_t calls = 0;
  double total_wall_us = 0.0;
  double total_cpu_us = 0.0;
  double min_wall_us = 0.0;
  double max_wall_us = 0.0;
  std::int64_t net_alloc_bytes = 0;
  std::uint64_t peak_live_bytes = 0;
  std::uint64_t event_count = 0;
  double diag_overhead_us = 0.0;
};

struct LogValidationResult {
  bool valid = false;
  std::size_t total_records = 0;
  std::size_t bad_checksum_line = 0;
  std::size_t parse_error_line = 0;
  bool mixed_source_hash = false;
  bool mixed_experiment_id = false;
  bool missing_header = false;
  bool missing_footer = false;
  bool truncated = false;
  std::string observed_source_hash;
  std::string observed_experiment_id;
  std::string error_message;
};

class DiagnosticSession {
 public:
  DiagnosticSession();
  explicit DiagnosticSession(const DiagConfig& cfg);
  ~DiagnosticSession();

  DiagnosticSession(const DiagnosticSession&) = delete;
  DiagnosticSession& operator=(const DiagnosticSession&) = delete;

  // Starts/restarts session with explicit fingerprint & seed. Returns false if file sink cannot
  // open safely (e.g., prevent_overwrite blocked overwrite of an existing experiment log).
  bool begin_session(const DiagConfig& cfg,
                     const core::ExperimentFingerprint& fp,
                     std::uint64_t seed,
                     std::string* out_error = nullptr);
  void end_session(const std::string& summary_status = "COMPLETED");

  // Runtime reconfiguration (never changes RNG or cognitive state).
  void set_global_level(DiagLevel level) noexcept;
  void set_subsystem_level(Subsystem sub, DiagLevel level) noexcept;
  void set_category_enabled(EventCategory cat, bool enabled) noexcept;
  void set_verbosity(std::uint8_t verbosity) noexcept;

  DiagLevel global_level() const noexcept {
    return static_cast<DiagLevel>(global_level_atomic_.load(std::memory_order_relaxed));
  }
  const DiagConfig& config() const noexcept { return cfg_; }
  const core::ExperimentFingerprint& fingerprint() const noexcept { return fp_; }
  std::uint64_t seed() const noexcept { return seed_; }
  bool is_open() const noexcept { return session_open_.load(std::memory_order_relaxed); }

  bool is_enabled(Subsystem sub, DiagLevel level, EventCategory cat) const noexcept {
    if (level == DiagLevel::OFF) return false;
    const auto gl = global_level();
    const auto sub_ov = subsystem_levels_atomic_[static_cast<std::size_t>(sub)].load(std::memory_order_relaxed);
    const DiagLevel effective = (sub_ov >= 0) ? static_cast<DiagLevel>(sub_ov) : gl;
    if (effective == DiagLevel::OFF || static_cast<std::uint8_t>(level) > static_cast<std::uint8_t>(effective)) {
      return false;
    }
    const std::uint32_t mask = category_mask_atomic_.load(std::memory_order_relaxed);
    return (mask & category_bit(cat)) != 0u;
  }

  bool is_profiling_enabled() const noexcept {
    return profiling_atomic_.load(std::memory_order_relaxed) && global_level() != DiagLevel::OFF;
  }

  // Trace span allocation / stack access (thread-local stack keeps parent-child edges accurate).
  std::uint64_t current_trace_id() const noexcept;
  std::uint64_t begin_span(Subsystem sub,
                           DiagLevel level,
                           EventCategory cat,
                           const std::string& event_type,
                           const std::string& input_ref = "",
                           const std::string& payload_json = "");
  void end_span(std::uint64_t trace_id,
                Subsystem sub,
                DiagLevel level,
                const std::string& status = "OK",
                const std::string& output_ref = "",
                const std::string& state_delta_json = "",
                double wall_us = 0.0,
                double cpu_us = 0.0,
                std::int64_t alloc_delta = 0,
                std::uint64_t peak_live = 0,
                std::uint64_t error_id = 0);

  // Event emitters (all bounded by max_ring_events / max_file_bytes / max_payload_bytes).
  std::uint64_t emit_event(DiagLevel level,
                           Subsystem sub,
                           EventCategory cat,
                           const std::string& event_type,
                           const std::string& status = "OK",
                           const std::string& input_ref = "",
                           const std::string& output_ref = "",
                           const std::string& payload_json = "",
                           const std::string& state_delta_json = "",
                           EvidenceOrigin origin = EvidenceOrigin::Observed,
                           std::uint64_t error_id = 0);

  std::uint64_t record_decision(Subsystem sub,
                                const DecisionTraceRecord& decision,
                                DiagLevel level = DiagLevel::DEBUG);

  std::uint64_t record_memory_op(const MemoryOpRecord& op,
                                 DiagLevel level = DiagLevel::TRACE);

  std::uint64_t record_learning_op(const LearningOpRecord& op,
                                   DiagLevel level = DiagLevel::DEBUG);

  std::uint64_t record_error(ErrorCategory cat,
                             Subsystem sub,
                             const std::string& source_file,
                             std::uint32_t source_line,
                             const std::string& source_func,
                             const std::string& expected_behavior,
                             const std::string& actual_behavior,
                             const std::string& context_json = "",
                             const std::vector<std::string>& suspected_causes = {},
                             ErrorStatus initial_status = ErrorStatus::ObservedFailure,
                             const std::string& supporting_evidence = "");

  // Safely escalates an error status. Confirming root cause REQUIRES non-empty evidence.
  bool update_error_status(std::uint64_t error_id,
                           ErrorStatus new_status,
                           const std::string& evidence);

  void record_profile_sample(Subsystem sub,
                             double wall_us,
                             double cpu_us,
                             std::int64_t alloc_delta,
                             std::uint64_t peak_live,
                             double diag_overhead_us = 0.0);

  // Inspection / query helpers.
  std::vector<TraceEvent> events_snapshot() const;
  std::vector<TraceEvent> reconstruct_trace_tree(std::uint64_t root_trace_id) const;
  std::vector<ErrorRecord> errors_snapshot() const;
  bool get_error(std::uint64_t error_id, ErrorRecord& out) const;
  std::array<SubsystemProfileStats, kNumSubsystems> profile_snapshot() const;
  std::uint64_t dropped_ring_events() const noexcept {
    return dropped_ring_events_.load(std::memory_order_relaxed);
  }
  std::uint64_t dropped_file_events() const noexcept {
    return dropped_file_events_.load(std::memory_order_relaxed);
  }
  std::size_t bytes_written_to_file() const noexcept {
    return bytes_written_.load(std::memory_order_relaxed);
  }
  std::size_t approx_ring_memory_bytes() const noexcept {
    return approx_ring_bytes_.load(std::memory_order_relaxed);
  }
  std::string last_chain_checksum() const;
  std::string export_report_json() const;

  static LogValidationResult validate_jsonl_log(const std::string& path,
                                                const std::string& expected_source_hash = "",
                                                const std::string& expected_experiment_id = "",
                                                bool require_footer = true);

  static std::string json_escape(const std::string& s);
  static std::string truncate_payload(const std::string& s, std::size_t max_bytes);
  static double thread_cpu_time_us() noexcept;

 private:
  void append_event_locked(TraceEvent& ev);
  bool write_jsonl_line_locked(const std::string& line, bool count_towards_cap = true);
  std::string compute_chain_hash(const std::string& prev, const std::string& body) const;
  static std::uint64_t current_thread_tag() noexcept;

  struct SpanStackEntry {
    std::uint64_t trace_id = 0;
  };
  static std::vector<SpanStackEntry>& thread_span_stack();

  DiagConfig cfg_;
  core::ExperimentFingerprint fp_;
  std::uint64_t seed_ = 0;

  // Lock-free fast-path filters
  std::atomic<std::uint8_t> global_level_atomic_{static_cast<std::uint8_t>(DiagLevel::OFF)};
  std::array<std::atomic<std::int8_t>, kNumSubsystems> subsystem_levels_atomic_{};
  std::atomic<std::uint32_t> category_mask_atomic_{0xFFFFFFFFu};
  std::atomic<bool> profiling_atomic_{false};
  std::atomic<bool> session_open_{false};

  std::chrono::steady_clock::time_point session_start_{};
  std::atomic<std::uint64_t> next_trace_id_{1};
  std::atomic<std::uint64_t> next_event_id_{1};
  std::atomic<std::uint64_t> next_seq_{1};
  std::atomic<std::uint64_t> next_error_id_{1};
  std::atomic<std::uint64_t> dropped_ring_events_{0};
  std::atomic<std::uint64_t> dropped_file_events_{0};
  std::atomic<std::size_t> bytes_written_{0};
  std::atomic<std::size_t> approx_ring_bytes_{0};

  mutable std::mutex mu_;
  std::deque<TraceEvent> ring_;
  std::vector<ErrorRecord> errors_;
  std::array<SubsystemProfileStats, kNumSubsystems> profiles_{};
  std::ofstream file_;
  std::string chain_checksum_ = "0000000000000000";
  std::string file_chain_checksum_ = "0000000000000000";
};

// RAII span guard: zero cost when diag == nullptr or level disabled.
class ScopedTrace {
 public:
  ScopedTrace(DiagnosticSession* diag,
              Subsystem sub,
              DiagLevel level,
              EventCategory cat,
              const char* event_type,
              const std::string& input_ref = "",
              const std::string& payload_json = "");
  ~ScopedTrace();

  ScopedTrace(const ScopedTrace&) = delete;
  ScopedTrace& operator=(const ScopedTrace&) = delete;

  std::uint64_t trace_id() const noexcept { return trace_id_; }
  bool active() const noexcept { return active_; }
  void set_status(const std::string& status) { status_ = status; }
  void set_output_ref(const std::string& out_ref) { output_ref_ = out_ref; }
  void set_state_delta(const std::string& delta_json) { state_delta_ = delta_json; }
  void set_error_id(std::uint64_t err_id) noexcept { error_id_ = err_id; }

 private:
  DiagnosticSession* diag_ = nullptr;
  Subsystem sub_ = Subsystem::Core;
  DiagLevel level_ = DiagLevel::TRACE;
  std::uint64_t trace_id_ = 0;
  std::uint64_t error_id_ = 0;
  bool active_ = false;
  bool prof_ = false;
  std::chrono::steady_clock::time_point wall_start_{};
  double cpu_start_us_ = 0.0;
  std::size_t live_bytes_start_ = 0;
  std::string status_ = "OK";
  std::string output_ref_;
  std::string state_delta_;
};

}  // namespace redqueen::diag

#define RQ_DIAG_ERROR(diag_ptr, err_cat, sub, expected_str, actual_str, ctx_json, causes_vec) \
  ((diag_ptr) ? (diag_ptr)->record_error((err_cat), (sub), __FILE__, __LINE__, __func__,     \
                                         (expected_str), (actual_str), (ctx_json),           \
                                         causes_vec)                                         \
              : 0ULL)
