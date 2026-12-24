#include "redqueen/diag/diagnostics.hpp"

#include "redqueen/core/memory_arena.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <thread>
#include <unordered_set>

#if defined(__linux__)
#include <ctime>
#endif

namespace redqueen::diag {

namespace {

std::string format_double(double v) {
  if (std::isnan(v)) return "null";
  if (std::isinf(v)) return (v > 0.0) ? "1e308" : "-1e308";
  std::ostringstream oss;
  oss << std::setprecision(10) << v;
  return oss.str();
}

std::string extract_json_string_field(const std::string& line, const std::string& key) {
  const std::string pat = "\"" + key + "\":\"";
  const std::size_t pos = line.find(pat);
  if (pos == std::string::npos) return "";
  std::size_t i = pos + pat.size();
  std::string out;
  while (i < line.size()) {
    const char c = line[i++];
    if (c == '\\' && i < line.size()) {
      const char n = line[i++];
      if (n == 'n') out.push_back('\n');
      else if (n == 'r') out.push_back('\r');
      else if (n == 't') out.push_back('\t');
      else out.push_back(n);
    } else if (c == '"') {
      return out;
    } else {
      out.push_back(c);
    }
  }
  return "";
}

bool basic_json_object_syntax_ok(const std::string& line) {
  if (line.size() < 2 || line.front() != '{' || line.back() != '}') return false;
  int brace_depth = 0;
  int bracket_depth = 0;
  bool in_str = false;
  bool esc = false;
  for (char c : line) {
    if (in_str) {
      if (esc) {
        esc = false;
      } else if (c == '\\') {
        esc = true;
      } else if (c == '"') {
        in_str = false;
      }
      continue;
    }
    if (c == '"') in_str = true;
    else if (c == '{') ++brace_depth;
    else if (c == '}') {
      --brace_depth;
      if (brace_depth < 0) return false;
    } else if (c == '[') ++bracket_depth;
    else if (c == ']') {
      --bracket_depth;
      if (bracket_depth < 0) return false;
    }
  }
  return !in_str && brace_depth == 0 && bracket_depth == 0;
}

std::string strip_record_checksum_field(const std::string& line) {
  const std::string pat = ",\"record_checksum\":\"";
  const std::size_t pos = line.rfind(pat);
  if (pos == std::string::npos) return "";
  return line.substr(0, pos) + "}";
}

}  // namespace

const char* to_string(DiagLevel level) noexcept {
  switch (level) {
    case DiagLevel::OFF: return "OFF";
    case DiagLevel::ERROR: return "ERROR";
    case DiagLevel::WARN: return "WARN";
    case DiagLevel::INFO: return "INFO";
    case DiagLevel::DEBUG: return "DEBUG";
    case DiagLevel::TRACE: return "TRACE";
  }
  return "UNKNOWN";
}

const char* to_string(Subsystem sub) noexcept {
  switch (sub) {
    case Subsystem::Core: return "Core";
    case Subsystem::Input: return "Input";
    case Subsystem::Representation: return "Representation";
    case Subsystem::Learning: return "Learning";
    case Subsystem::Memory: return "Memory";
    case Subsystem::Hypothesis: return "Hypothesis";
    case Subsystem::Prediction: return "Prediction";
    case Subsystem::Reasoning: return "Reasoning";
    case Subsystem::Planning: return "Planning";
    case Subsystem::GoalManagement: return "GoalManagement";
    case Subsystem::Metacognition: return "Metacognition";
    case Subsystem::SelfCorrection: return "SelfCorrection";
    case Subsystem::MechanismSynthesis: return "MechanismSynthesis";
    case Subsystem::Controller: return "Controller";
    case Subsystem::WorldModel: return "WorldModel";
    case Subsystem::Replay: return "Replay";
    case Subsystem::Profiler: return "Profiler";
    case Subsystem::COUNT: return "COUNT";
  }
  return "Unknown";
}

const char* to_string(EventCategory cat) noexcept {
  switch (cat) {
    case EventCategory::Execution: return "Execution";
    case EventCategory::StateTransition: return "StateTransition";
    case EventCategory::Decision: return "Decision";
    case EventCategory::MemoryOp: return "MemoryOp";
    case EventCategory::LearningUpdate: return "LearningUpdate";
    case EventCategory::Error: return "Error";
    case EventCategory::Performance: return "Performance";
    case EventCategory::Replay: return "Replay";
    case EventCategory::Lifecycle: return "Lifecycle";
  }
  return "Unknown";
}

const char* to_string(ErrorCategory cat) noexcept {
  switch (cat) {
    case ErrorCategory::InvalidInput: return "InvalidInput";
    case ErrorCategory::NumericalInstability: return "NumericalInstability";
    case ErrorCategory::DimensionMismatch: return "DimensionMismatch";
    case ErrorCategory::ResourceExhausted: return "ResourceExhausted";
    case ErrorCategory::InvariantViolation: return "InvariantViolation";
    case ErrorCategory::PlanningFailure: return "PlanningFailure";
    case ErrorCategory::HypothesisFalsification: return "HypothesisFalsification";
    case ErrorCategory::LogCorruption: return "LogCorruption";
    case ErrorCategory::ReplayDivergence: return "ReplayDivergence";
    case ErrorCategory::SubsystemException: return "SubsystemException";
  }
  return "Unknown";
}

const char* to_string(ErrorStatus status) noexcept {
  switch (status) {
    case ErrorStatus::ObservedFailure: return "ObservedFailure";
    case ErrorStatus::SuspectedCause: return "SuspectedCause";
    case ErrorStatus::ExperimentallySupportedCause: return "ExperimentallySupportedCause";
    case ErrorStatus::ConfirmedRootCause: return "ConfirmedRootCause";
  }
  return "Unknown";
}

const char* to_string(EvidenceOrigin origin) noexcept {
  switch (origin) {
    case EvidenceOrigin::Computed: return "COMPUTED";
    case EvidenceOrigin::Observed: return "OBSERVED";
    case EvidenceOrigin::PostHocNote: return "POST_HOC_NOTE";
  }
  return "OBSERVED";
}

DiagLevel parse_diag_level(const std::string& s) noexcept {
  std::string up;
  up.reserve(s.size());
  for (unsigned char c : s) up.push_back(static_cast<char>(std::toupper(c)));
  if (up == "OFF") return DiagLevel::OFF;
  if (up == "ERROR") return DiagLevel::ERROR;
  if (up == "WARN" || up == "WARNING") return DiagLevel::WARN;
  if (up == "INFO") return DiagLevel::INFO;
  if (up == "DEBUG") return DiagLevel::DEBUG;
  if (up == "TRACE") return DiagLevel::TRACE;
  return DiagLevel::OFF;
}

std::string DiagnosticSession::json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (unsigned char c : s) {
    switch (c) {
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

std::string DiagnosticSession::truncate_payload(const std::string& s, std::size_t max_bytes) {
  if (max_bytes == 0 || s.size() <= max_bytes) return s;
  return s.substr(0, max_bytes) + "...[truncated]";
}

double DiagnosticSession::thread_cpu_time_us() noexcept {
#if defined(__linux__)
  struct timespec ts{};
  if (::clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
    return static_cast<double>(ts.tv_sec) * 1e6 + static_cast<double>(ts.tv_nsec) * 1e-3;
  }
#endif
  return 0.0;
}

std::string DiagConfig::to_json() const {
  std::ostringstream oss;
  oss << "{\"global_level\":\"" << to_string(global_level) << "\""
      << ",\"category_mask\":" << category_mask
      << ",\"sink\":" << static_cast<int>(sink)
      << ",\"experiment_id\":\"" << DiagnosticSession::json_escape(experiment_id) << "\""
      << ",\"max_ring_events\":" << max_ring_events
      << ",\"max_file_bytes\":" << max_file_bytes
      << ",\"max_payload_bytes\":" << max_payload_bytes
      << ",\"verbosity\":" << static_cast<int>(verbosity)
      << ",\"record_state_deltas\":" << (record_state_deltas ? "true" : "false")
      << ",\"record_decision_candidates\":" << (record_decision_candidates ? "true" : "false")
      << ",\"record_memory_ops\":" << (record_memory_ops ? "true" : "false")
      << ",\"profile_subsystems\":" << (profile_subsystems ? "true" : "false")
      << ",\"emit_timestamps\":" << (emit_timestamps ? "true" : "false")
      << "}";
  return oss.str();
}

std::string TraceEvent::canonical_body() const {
  std::ostringstream oss;
  oss << trace_id << '|' << parent_trace_id << '|' << event_id << '|' << logical_seq << '|'
      << static_cast<int>(level) << '|' << to_string(subsystem) << '|' << to_string(category)
      << '|' << to_string(evidence_origin) << '|' << event_type << '|' << input_ref << '|'
      << output_ref << '|' << status << '|' << state_delta_json << '|' << payload_json << '|'
      << error_id;
  return oss.str();
}

std::string TraceEvent::to_jsonl(const std::string& source_hash,
                                 const std::string& experiment_id) const {
  std::ostringstream oss;
  oss << "{\"record_type\":\"event\""
      << ",\"source_hash\":\"" << DiagnosticSession::json_escape(source_hash) << "\""
      << ",\"experiment_id\":\"" << DiagnosticSession::json_escape(experiment_id) << "\""
      << ",\"trace_id\":" << trace_id
      << ",\"parent_trace_id\":" << parent_trace_id
      << ",\"event_id\":" << event_id
      << ",\"logical_seq\":" << logical_seq
      << ",\"timestamp_us\":" << timestamp_us
      << ",\"level\":\"" << to_string(level) << "\""
      << ",\"subsystem\":\"" << to_string(subsystem) << "\""
      << ",\"category\":\"" << to_string(category) << "\""
      << ",\"evidence_origin\":\"" << to_string(evidence_origin) << "\""
      << ",\"event_type\":\"" << DiagnosticSession::json_escape(event_type) << "\""
      << ",\"input_ref\":\"" << DiagnosticSession::json_escape(input_ref) << "\""
      << ",\"output_ref\":\"" << DiagnosticSession::json_escape(output_ref) << "\""
      << ",\"status\":\"" << DiagnosticSession::json_escape(status) << "\""
      << ",\"state_delta\":\"" << DiagnosticSession::json_escape(state_delta_json) << "\""
      << ",\"payload\":\"" << DiagnosticSession::json_escape(payload_json) << "\""
      << ",\"error_id\":" << error_id
      << ",\"thread_tag\":" << thread_tag
      << ",\"prev_checksum\":\"" << DiagnosticSession::json_escape(prev_checksum) << "\""
      << ",\"record_checksum\":\"" << DiagnosticSession::json_escape(record_checksum) << "\"}";
  return oss.str();
}

std::string ErrorRecord::to_json() const {
  std::ostringstream oss;
  oss << "{\"error_id\":" << error_id
      << ",\"category\":\"" << to_string(category) << "\""
      << ",\"subsystem\":\"" << to_string(subsystem) << "\""
      << ",\"source_file\":\"" << DiagnosticSession::json_escape(source_file) << "\""
      << ",\"source_line\":" << source_line
      << ",\"source_func\":\"" << DiagnosticSession::json_escape(source_func) << "\""
      << ",\"trace_id\":" << trace_id
      << ",\"status\":\"" << to_string(status) << "\""
      << ",\"expected\":\"" << DiagnosticSession::json_escape(expected_behavior) << "\""
      << ",\"actual\":\"" << DiagnosticSession::json_escape(actual_behavior) << "\""
      << ",\"context\":\"" << DiagnosticSession::json_escape(context_json) << "\""
      << ",\"repro_info\":\"" << DiagnosticSession::json_escape(repro_info) << "\""
      << ",\"supporting_evidence\":\"" << DiagnosticSession::json_escape(supporting_evidence) << "\""
      << ",\"logical_seq\":" << logical_seq
      << ",\"suspected_causes\":[";
  for (std::size_t i = 0; i < suspected_causes.size(); ++i) {
    if (i > 0) oss << ',';
    oss << "\"" << DiagnosticSession::json_escape(suspected_causes[i]) << "\"";
  }
  oss << "]}";
  return oss.str();
}

std::string DecisionTraceRecord::to_json() const {
  std::ostringstream oss;
  oss << "{\"selection_criterion\":\"" << DiagnosticSession::json_escape(selection_criterion) << "\""
      << ",\"selected_index\":" << selected_index
      << ",\"selected_label\":\"" << DiagnosticSession::json_escape(selected_label) << "\""
      << ",\"confidence\":" << format_double(confidence)
      << ",\"has_outcome\":" << (has_outcome ? "true" : "false")
      << ",\"outcome_score\":" << format_double(outcome_score)
      << ",\"prediction_inputs\":\"" << DiagnosticSession::json_escape(prediction_inputs_json) << "\""
      << ",\"candidates\":[";
  const std::size_t n = candidate_labels.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (i > 0) oss << ',';
    oss << "{\"label\":\"" << DiagnosticSession::json_escape(candidate_labels[i]) << "\""
        << ",\"score\":" << ((i < candidate_scores.size()) ? format_double(candidate_scores[i]) : "null")
        << ",\"constraint_ok\":" << ((i < candidate_constraints_ok.size() && candidate_constraints_ok[i]) ? "true" : "false")
        << ",\"rejected_reason\":\""
        << ((i < rejected_reasons.size()) ? DiagnosticSession::json_escape(rejected_reasons[i]) : "")
        << "\"}";
  }
  oss << "]}";
  return oss.str();
}

std::string MemoryOpRecord::to_json() const {
  std::ostringstream oss;
  oss << "{\"op\":\"" << DiagnosticSession::json_escape(op_kind) << "\""
      << ",\"store\":\"" << DiagnosticSession::json_escape(store_name) << "\""
      << ",\"slot\":\"" << DiagnosticSession::json_escape(slot_or_id) << "\""
      << ",\"key_norm\":" << format_double(key_norm)
      << ",\"similarity\":" << format_double(similarity)
      << ",\"salience_before\":" << format_double(salience_before)
      << ",\"salience_after\":" << format_double(salience_after)
      << ",\"value_delta_l2\":" << format_double(value_delta_l2)
      << ",\"trigger\":\"" << DiagnosticSession::json_escape(trigger_op) << "\"}";
  return oss.str();
}

std::string LearningOpRecord::to_json() const {
  std::ostringstream oss;
  oss << "{\"module\":\"" << DiagnosticSession::json_escape(module_name) << "\""
      << ",\"param_group\":\"" << DiagnosticSession::json_escape(param_group) << "\""
      << ",\"lr\":" << format_double(learning_rate)
      << ",\"err_before\":" << format_double(pred_error_before)
      << ",\"err_after\":" << format_double(pred_error_after)
      << ",\"param_delta_l2\":" << format_double(param_delta_l2)
      << ",\"rep_dim_before\":" << rep_dim_before
      << ",\"rep_dim_after\":" << rep_dim_after
      << ",\"retention_mse\":" << format_double(retention_mse)
      << ",\"forgetting_delta\":" << format_double(forgetting_delta) << "}";
  return oss.str();
}

DiagnosticSession::DiagnosticSession() {
  for (auto& a : subsystem_levels_atomic_) a.store(-1, std::memory_order_relaxed);
  session_start_ = std::chrono::steady_clock::now();
}

DiagnosticSession::DiagnosticSession(const DiagConfig& cfg) : DiagnosticSession() {
  auto fp = core::ExperimentFingerprint::capture(cfg.experiment_id, cfg.runtime_config_summary, "", {});
  begin_session(cfg, fp, 0);
}

DiagnosticSession::~DiagnosticSession() {
  if (session_open_.load(std::memory_order_relaxed)) {
    end_session("CLOSED_IN_DTOR");
  }
}

std::vector<DiagnosticSession::SpanStackEntry>& DiagnosticSession::thread_span_stack() {
  thread_local std::vector<SpanStackEntry> stack;
  return stack;
}

std::uint64_t DiagnosticSession::current_thread_tag() noexcept {
  const auto id = std::this_thread::get_id();
  return static_cast<std::uint64_t>(std::hash<std::thread::id>{}(id));
}

std::string DiagnosticSession::compute_chain_hash(const std::string& prev,
                                                  const std::string& body) const {
  std::uint64_t h = 14695981039346656037ULL;
  core::ExperimentFingerprint::fnv1a_mix(h, prev.data(), prev.size());
  const char sep = '|';
  core::ExperimentFingerprint::fnv1a_mix(h, &sep, 1);
  core::ExperimentFingerprint::fnv1a_mix(h, body.data(), body.size());
  return core::ExperimentFingerprint::fnv1a_hex(h);
}

bool DiagnosticSession::begin_session(const DiagConfig& cfg,
                                      const core::ExperimentFingerprint& fp,
                                      std::uint64_t seed,
                                      std::string* out_error) {
  std::lock_guard<std::mutex> lk(mu_);
  if (file_.is_open()) {
    file_.close();
  }
  cfg_ = cfg;
  fp_ = fp;
  seed_ = seed;
  session_start_ = std::chrono::steady_clock::now();
  ring_.clear();
  errors_.clear();
  profiles_ = {};
  next_trace_id_.store(1, std::memory_order_relaxed);
  next_event_id_.store(1, std::memory_order_relaxed);
  next_seq_.store(1, std::memory_order_relaxed);
  next_error_id_.store(1, std::memory_order_relaxed);
  dropped_ring_events_.store(0, std::memory_order_relaxed);
  dropped_file_events_.store(0, std::memory_order_relaxed);
  bytes_written_.store(0, std::memory_order_relaxed);
  approx_ring_bytes_.store(0, std::memory_order_relaxed);
  chain_checksum_ = "0000000000000000";
  file_chain_checksum_ = "0000000000000000";

  global_level_atomic_.store(static_cast<std::uint8_t>(cfg_.global_level), std::memory_order_relaxed);
  for (std::size_t i = 0; i < kNumSubsystems; ++i) {
    subsystem_levels_atomic_[i].store(cfg_.subsystem_levels[i], std::memory_order_relaxed);
  }
  category_mask_atomic_.store(cfg_.category_mask, std::memory_order_relaxed);
  profiling_atomic_.store(cfg_.profile_subsystems, std::memory_order_relaxed);

  const bool needs_file =
      (cfg_.sink == OutputSink::JsonlFile || cfg_.sink == OutputSink::MemoryAndJsonl);
  if (needs_file) {
    if (cfg_.jsonl_path.empty()) {
      if (out_error) *out_error = "JSONL sink selected with empty jsonl_path";
      session_open_.store(false, std::memory_order_relaxed);
      return false;
    }
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(cfg_.jsonl_path);
    if (cfg_.prevent_overwrite && fs::exists(p, ec)) {
      if (out_error) {
        *out_error = "Refusing to overwrite existing experiment log: " + cfg_.jsonl_path;
      }
      session_open_.store(false, std::memory_order_relaxed);
      return false;
    }
    if (p.has_parent_path() && !p.parent_path().empty()) {
      fs::create_directories(p.parent_path(), ec);
    }
    file_.open(cfg_.jsonl_path, std::ios::out | std::ios::trunc | std::ios::binary);
    if (!file_.is_open()) {
      if (out_error) *out_error = "Failed to open diagnostic log file: " + cfg_.jsonl_path;
      session_open_.store(false, std::memory_order_relaxed);
      return false;
    }
    std::ostringstream hdr;
    hdr << "{\"record_type\":\"session_header\""
        << ",\"source_hash\":\"" << json_escape(fp_.source_hash) << "\""
        << ",\"binary_hash\":\"" << json_escape(fp_.binary_hash) << "\""
        << ",\"compiler_flags\":\"" << json_escape(fp_.compiler_flags) << "\""
        << ",\"fp_contract\":\"" << json_escape(fp_.fp_contract) << "\""
        << ",\"experiment_id\":\"" << json_escape(cfg_.experiment_id) << "\""
        << ",\"seed\":" << seed_
        << ",\"runtime_config\":\"" << json_escape(cfg_.runtime_config_summary) << "\""
        << ",\"diag_config\":" << cfg_.to_json()
        << ",\"prev_checksum\":\"" << chain_checksum_ << "\"";
    const std::string body = hdr.str() + "}";
    const std::string cs = compute_chain_hash(file_chain_checksum_, body);
    if (write_jsonl_line_locked(hdr.str() + ",\"record_checksum\":\"" + cs + "\"}", false)) {
      chain_checksum_ = cs;
      file_chain_checksum_ = cs;
    }
  }

  session_open_.store(true, std::memory_order_relaxed);
  return true;
}

void DiagnosticSession::end_session(const std::string& summary_status) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!session_open_.load(std::memory_order_relaxed)) return;
  if (file_.is_open()) {
    std::ostringstream ftr;
    ftr << "{\"record_type\":\"session_footer\""
        << ",\"source_hash\":\"" << json_escape(fp_.source_hash) << "\""
        << ",\"experiment_id\":\"" << json_escape(cfg_.experiment_id) << "\""
        << ",\"status\":\"" << json_escape(summary_status) << "\""
        << ",\"dropped_ring_events\":" << dropped_ring_events_.load(std::memory_order_relaxed)
        << ",\"dropped_file_events\":" << dropped_file_events_.load(std::memory_order_relaxed)
        << ",\"total_errors\":" << errors_.size()
        << ",\"prev_checksum\":\"" << file_chain_checksum_ << "\"";
    const std::string body = ftr.str() + "}";
    const std::string cs = compute_chain_hash(file_chain_checksum_, body);
    if (write_jsonl_line_locked(ftr.str() + ",\"record_checksum\":\"" + cs + "\"}", false)) {
      chain_checksum_ = cs;
      file_chain_checksum_ = cs;
    }
    file_.flush();
    file_.close();
  }
  session_open_.store(false, std::memory_order_relaxed);
}

void DiagnosticSession::set_global_level(DiagLevel level) noexcept {
  global_level_atomic_.store(static_cast<std::uint8_t>(level), std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(mu_);
  cfg_.global_level = level;
}

void DiagnosticSession::set_subsystem_level(Subsystem sub, DiagLevel level) noexcept {
  const std::size_t idx = static_cast<std::size_t>(sub);
  if (idx >= kNumSubsystems) return;
  subsystem_levels_atomic_[idx].store(static_cast<std::int8_t>(level), std::memory_order_relaxed);
  std::lock_guard<std::mutex> lk(mu_);
  cfg_.subsystem_levels[idx] = static_cast<std::int8_t>(level);
}

void DiagnosticSession::set_category_enabled(EventCategory cat, bool enabled) noexcept {
  const std::uint32_t bit = category_bit(cat);
  std::lock_guard<std::mutex> lk(mu_);
  if (enabled) cfg_.category_mask |= bit;
  else cfg_.category_mask &= ~bit;
  category_mask_atomic_.store(cfg_.category_mask, std::memory_order_relaxed);
}

void DiagnosticSession::set_verbosity(std::uint8_t verbosity) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  cfg_.verbosity = std::min<std::uint8_t>(verbosity, 2);
}

std::uint64_t DiagnosticSession::current_trace_id() const noexcept {
  auto& st = thread_span_stack();
  return st.empty() ? 0ULL : st.back().trace_id;
}

bool DiagnosticSession::write_jsonl_line_locked(const std::string& line, bool count_towards_cap) {
  if (!file_.is_open()) return false;
  const std::size_t add_bytes = line.size() + 1;
  const std::size_t cur = bytes_written_.load(std::memory_order_relaxed);
  if (count_towards_cap && cfg_.max_file_bytes > 0 && cur + add_bytes > cfg_.max_file_bytes) {
    dropped_file_events_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  file_.write(line.data(), static_cast<std::streamsize>(line.size()));
  file_.put('\n');
  bytes_written_.fetch_add(add_bytes, std::memory_order_relaxed);
  return true;
}

void DiagnosticSession::append_event_locked(TraceEvent& ev) {
  ev.event_id = next_event_id_.fetch_add(1, std::memory_order_relaxed);
  ev.logical_seq = next_seq_.fetch_add(1, std::memory_order_relaxed);
  if (cfg_.emit_timestamps) {
    const auto now = std::chrono::steady_clock::now();
    ev.timestamp_us = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(now - session_start_).count());
  } else {
    ev.timestamp_us = 0;
  }
  ev.thread_tag = current_thread_tag();
  if (cfg_.verbosity == 0) {
    ev.state_delta_json.clear();
    ev.payload_json = truncate_payload(ev.payload_json, std::min<std::size_t>(cfg_.max_payload_bytes, 160));
  } else {
    ev.payload_json = truncate_payload(ev.payload_json, cfg_.max_payload_bytes);
    ev.state_delta_json = truncate_payload(ev.state_delta_json, cfg_.max_payload_bytes);
  }
  ev.prev_checksum = chain_checksum_;
  ev.record_checksum = compute_chain_hash(chain_checksum_, ev.canonical_body());
  chain_checksum_ = ev.record_checksum;

  const std::size_t sub_idx = static_cast<std::size_t>(ev.subsystem);
  if (sub_idx < kNumSubsystems) {
    ++profiles_[sub_idx].event_count;
  }

  const bool to_ring =
      (cfg_.sink == OutputSink::MemoryRing || cfg_.sink == OutputSink::MemoryAndJsonl);
  const bool to_file =
      (cfg_.sink == OutputSink::JsonlFile || cfg_.sink == OutputSink::MemoryAndJsonl);
  const bool to_stderr = (cfg_.sink == OutputSink::Stderr);

  if (to_ring && cfg_.max_ring_events > 0) {
    const std::size_t ev_bytes =
        sizeof(TraceEvent) + ev.event_type.size() + ev.input_ref.size() + ev.output_ref.size() +
        ev.state_delta_json.size() + ev.payload_json.size();
    while (ring_.size() >= cfg_.max_ring_events) {
      const auto& front = ring_.front();
      const std::size_t drop_bytes =
          sizeof(TraceEvent) + front.event_type.size() + front.input_ref.size() +
          front.output_ref.size() + front.state_delta_json.size() + front.payload_json.size();
      ring_.pop_front();
      const std::size_t cur_b = approx_ring_bytes_.load(std::memory_order_relaxed);
      approx_ring_bytes_.store((cur_b > drop_bytes) ? (cur_b - drop_bytes) : 0, std::memory_order_relaxed);
      dropped_ring_events_.fetch_add(1, std::memory_order_relaxed);
    }
    ring_.push_back(ev);
    approx_ring_bytes_.fetch_add(ev_bytes, std::memory_order_relaxed);
  }

  if (to_file && file_.is_open()) {
    const std::string saved_prev = ev.prev_checksum;
    ev.prev_checksum = file_chain_checksum_;
    const std::string line = ev.to_jsonl(fp_.source_hash, cfg_.experiment_id);
    const std::size_t pos = line.rfind(",\"record_checksum\":\"");
    if (pos != std::string::npos) {
      const std::string body = line.substr(0, pos) + "}";
      const std::string line_cs = compute_chain_hash(file_chain_checksum_, body);
      if (write_jsonl_line_locked(line.substr(0, pos) + ",\"record_checksum\":\"" + line_cs + "\"}")) {
        file_chain_checksum_ = line_cs;
        chain_checksum_ = line_cs;
        ev.record_checksum = line_cs;
        if (to_ring && !ring_.empty()) {
          ring_.back().prev_checksum = ev.prev_checksum;
          ring_.back().record_checksum = line_cs;
        }
      } else {
        ev.prev_checksum = saved_prev;
      }
    } else if (write_jsonl_line_locked(line)) {
      file_chain_checksum_ = ev.record_checksum;
    } else {
      ev.prev_checksum = saved_prev;
    }
  }

  if (to_stderr) {
    std::cerr << ev.to_jsonl(fp_.source_hash, cfg_.experiment_id) << '\n';
  }
}

std::uint64_t DiagnosticSession::begin_span(Subsystem sub,
                                            DiagLevel level,
                                            EventCategory cat,
                                            const std::string& event_type,
                                            const std::string& input_ref,
                                            const std::string& payload_json) {
  if (!is_enabled(sub, level, cat)) return 0;
  auto& st = thread_span_stack();
  const std::uint64_t parent_id = st.empty() ? 0ULL : st.back().trace_id;
  const std::uint64_t tid = next_trace_id_.fetch_add(1, std::memory_order_relaxed);
  st.push_back(SpanStackEntry{tid});

  TraceEvent ev;
  ev.trace_id = tid;
  ev.parent_trace_id = parent_id;
  ev.level = level;
  ev.subsystem = sub;
  ev.category = cat;
  ev.evidence_origin = EvidenceOrigin::Observed;
  ev.event_type = event_type + ".begin";
  ev.input_ref = input_ref;
  ev.status = "OK";
  ev.payload_json = payload_json;

  std::lock_guard<std::mutex> lk(mu_);
  append_event_locked(ev);
  return tid;
}

void DiagnosticSession::end_span(std::uint64_t trace_id,
                                 Subsystem sub,
                                 DiagLevel level,
                                 const std::string& status,
                                 const std::string& output_ref,
                                 const std::string& state_delta_json,
                                 double wall_us,
                                 double cpu_us,
                                 std::int64_t alloc_delta,
                                 std::uint64_t peak_live,
                                 std::uint64_t error_id) {
  if (trace_id == 0) return;
  auto& st = thread_span_stack();
  std::uint64_t parent_id = 0;
  if (!st.empty() && st.back().trace_id == trace_id) {
    st.pop_back();
    parent_id = st.empty() ? 0ULL : st.back().trace_id;
  } else {
    for (std::size_t i = st.size(); i-- > 0;) {
      if (st[i].trace_id == trace_id) {
        parent_id = (i > 0) ? st[i - 1].trace_id : 0ULL;
        st.erase(st.begin() + static_cast<std::ptrdiff_t>(i));
        break;
      }
    }
  }

  const auto ov_t0 = std::chrono::steady_clock::now();
  TraceEvent ev;
  ev.trace_id = trace_id;
  ev.parent_trace_id = parent_id;
  ev.level = level;
  ev.subsystem = sub;
  ev.category = EventCategory::Execution;
  ev.evidence_origin = EvidenceOrigin::Observed;
  ev.event_type = "span.end";
  ev.output_ref = output_ref;
  ev.status = status;
  ev.state_delta_json = state_delta_json;
  ev.error_id = error_id;
  if (cfg_.profile_subsystems) {
    std::ostringstream p;
    p << "{\"wall_us\":" << format_double(wall_us)
      << ",\"cpu_us\":" << format_double(cpu_us)
      << ",\"alloc_delta\":" << alloc_delta
      << ",\"peak_live\":" << peak_live << "}";
    ev.payload_json = p.str();
  }

  std::lock_guard<std::mutex> lk(mu_);
  const std::size_t idx = static_cast<std::size_t>(sub);
  if (idx < kNumSubsystems && cfg_.profile_subsystems) {
    auto& pr = profiles_[idx];
    ++pr.calls;
    pr.total_wall_us += wall_us;
    pr.total_cpu_us += cpu_us;
    if (pr.calls == 1 || wall_us < pr.min_wall_us) pr.min_wall_us = wall_us;
    if (wall_us > pr.max_wall_us) pr.max_wall_us = wall_us;
    pr.net_alloc_bytes += alloc_delta;
    pr.peak_live_bytes = std::max(pr.peak_live_bytes, peak_live);
  }
  append_event_locked(ev);
  if (idx < kNumSubsystems) {
    const auto ov_t1 = std::chrono::steady_clock::now();
    profiles_[idx].diag_overhead_us +=
        std::chrono::duration<double, std::micro>(ov_t1 - ov_t0).count();
  }
}

std::uint64_t DiagnosticSession::emit_event(DiagLevel level,
                                            Subsystem sub,
                                            EventCategory cat,
                                            const std::string& event_type,
                                            const std::string& status,
                                            const std::string& input_ref,
                                            const std::string& output_ref,
                                            const std::string& payload_json,
                                            const std::string& state_delta_json,
                                            EvidenceOrigin origin,
                                            std::uint64_t error_id) {
  if (!is_enabled(sub, level, cat)) return 0;
  auto& st = thread_span_stack();
  const std::uint64_t parent_id = st.empty() ? 0ULL : st.back().trace_id;
  const std::uint64_t tid =
      (parent_id != 0) ? parent_id : next_trace_id_.fetch_add(1, std::memory_order_relaxed);

  TraceEvent ev;
  ev.trace_id = tid;
  ev.parent_trace_id = parent_id;
  ev.level = level;
  ev.subsystem = sub;
  ev.category = cat;
  ev.evidence_origin = origin;
  ev.event_type = event_type;
  ev.input_ref = input_ref;
  ev.output_ref = output_ref;
  ev.status = status;
  ev.payload_json = payload_json;
  ev.state_delta_json = cfg_.record_state_deltas ? state_delta_json : "";
  ev.error_id = error_id;

  std::lock_guard<std::mutex> lk(mu_);
  append_event_locked(ev);
  return ev.event_id;
}

std::uint64_t DiagnosticSession::record_decision(Subsystem sub,
                                                 const DecisionTraceRecord& decision,
                                                 DiagLevel level) {
  if (!cfg_.record_decision_candidates || !is_enabled(sub, level, EventCategory::Decision)) {
    return 0;
  }
  return emit_event(level, sub, EventCategory::Decision, "decision.evaluate", "OK",
                    decision.prediction_inputs_json, decision.selected_label,
                    decision.to_json(), "", EvidenceOrigin::Computed, 0);
}

std::uint64_t DiagnosticSession::record_memory_op(const MemoryOpRecord& op, DiagLevel level) {
  if (!cfg_.record_memory_ops || !is_enabled(Subsystem::Memory, level, EventCategory::MemoryOp)) {
    return 0;
  }
  return emit_event(level, Subsystem::Memory, EventCategory::MemoryOp,
                    "memory." + op.op_kind, "OK", op.slot_or_id, op.store_name, op.to_json(), "",
                    EvidenceOrigin::Observed, 0);
}

std::uint64_t DiagnosticSession::record_learning_op(const LearningOpRecord& op, DiagLevel level) {
  if (!is_enabled(Subsystem::Learning, level, EventCategory::LearningUpdate)) return 0;
  return emit_event(level, Subsystem::Learning, EventCategory::LearningUpdate,
                    "learning.update", "OK", op.module_name, op.param_group, op.to_json(), "",
                    EvidenceOrigin::Computed, 0);
}

std::uint64_t DiagnosticSession::record_error(ErrorCategory cat,
                                              Subsystem sub,
                                              const std::string& source_file,
                                              std::uint32_t source_line,
                                              const std::string& source_func,
                                              const std::string& expected_behavior,
                                              const std::string& actual_behavior,
                                              const std::string& context_json,
                                              const std::vector<std::string>& suspected_causes,
                                              ErrorStatus initial_status,
                                              const std::string& supporting_evidence) {
  // Never allow marking root cause confirmed without supporting experimental evidence
  ErrorStatus safe_status = initial_status;
  if (safe_status == ErrorStatus::ConfirmedRootCause && supporting_evidence.empty()) {
    safe_status = ErrorStatus::SuspectedCause;
  }
  const std::uint64_t eid = next_error_id_.fetch_add(1, std::memory_order_relaxed);
  const std::uint64_t tid = current_trace_id();

  ErrorRecord rec;
  rec.error_id = eid;
  rec.category = cat;
  rec.subsystem = sub;
  rec.source_file = source_file;
  rec.source_line = source_line;
  rec.source_func = source_func;
  rec.trace_id = (tid != 0) ? tid : next_trace_id_.fetch_add(1, std::memory_order_relaxed);
  rec.context_json = truncate_payload(context_json, cfg_.max_payload_bytes);
  rec.expected_behavior = expected_behavior;
  rec.actual_behavior = actual_behavior;
  rec.repro_info = "source_hash=" + fp_.source_hash + ";seed=" + std::to_string(seed_) +
                   ";exp=" + cfg_.experiment_id;
  rec.suspected_causes = suspected_causes;
  rec.status = safe_status;
  rec.supporting_evidence = supporting_evidence;

  {
    std::lock_guard<std::mutex> lk(mu_);
    rec.logical_seq = next_seq_.load(std::memory_order_relaxed);
    if (errors_.size() < 1024) {
      errors_.push_back(rec);
    }
    if (is_enabled(sub, DiagLevel::ERROR, EventCategory::Error)) {
      TraceEvent ev;
      ev.trace_id = rec.trace_id;
      ev.parent_trace_id = tid;
      ev.level = DiagLevel::ERROR;
      ev.subsystem = sub;
      ev.category = EventCategory::Error;
      ev.evidence_origin = EvidenceOrigin::Observed;
      ev.event_type = std::string("error.") + to_string(cat);
      ev.status = "FAIL";
      ev.payload_json = rec.to_json();
      ev.error_id = eid;
      append_event_locked(ev);
    }
  }
  return eid;
}

bool DiagnosticSession::update_error_status(std::uint64_t error_id,
                                            ErrorStatus new_status,
                                            const std::string& evidence) {
  if ((new_status == ErrorStatus::ConfirmedRootCause ||
       new_status == ErrorStatus::ExperimentallySupportedCause) &&
      evidence.empty()) {
    return false;
  }
  std::lock_guard<std::mutex> lk(mu_);
  for (auto& e : errors_) {
    if (e.error_id == error_id) {
      e.status = new_status;
      if (!evidence.empty()) e.supporting_evidence = evidence;
      return true;
    }
  }
  return false;
}

void DiagnosticSession::record_profile_sample(Subsystem sub,
                                              double wall_us,
                                              double cpu_us,
                                              std::int64_t alloc_delta,
                                              std::uint64_t peak_live,
                                              double diag_overhead_us) {
  if (!is_profiling_enabled()) return;
  const std::size_t idx = static_cast<std::size_t>(sub);
  if (idx >= kNumSubsystems) return;
  std::lock_guard<std::mutex> lk(mu_);
  auto& pr = profiles_[idx];
  ++pr.calls;
  pr.total_wall_us += wall_us;
  pr.total_cpu_us += cpu_us;
  if (pr.calls == 1 || wall_us < pr.min_wall_us) pr.min_wall_us = wall_us;
  if (wall_us > pr.max_wall_us) pr.max_wall_us = wall_us;
  pr.net_alloc_bytes += alloc_delta;
  pr.peak_live_bytes = std::max(pr.peak_live_bytes, peak_live);
  pr.diag_overhead_us += diag_overhead_us;
}

std::vector<TraceEvent> DiagnosticSession::events_snapshot() const {
  std::lock_guard<std::mutex> lk(mu_);
  return std::vector<TraceEvent>(ring_.begin(), ring_.end());
}

std::vector<TraceEvent> DiagnosticSession::reconstruct_trace_tree(std::uint64_t root_trace_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  std::unordered_set<std::uint64_t> included;
  included.insert(root_trace_id);
  bool added = true;
  while (added) {
    added = false;
    for (const auto& ev : ring_) {
      if (included.count(ev.parent_trace_id) && !included.count(ev.trace_id)) {
        included.insert(ev.trace_id);
        added = true;
      }
    }
  }
  std::vector<TraceEvent> out;
  for (const auto& ev : ring_) {
    if (included.count(ev.trace_id)) out.push_back(ev);
  }
  std::sort(out.begin(), out.end(),
            [](const TraceEvent& a, const TraceEvent& b) { return a.logical_seq < b.logical_seq; });
  return out;
}

std::vector<ErrorRecord> DiagnosticSession::errors_snapshot() const {
  std::lock_guard<std::mutex> lk(mu_);
  return errors_;
}

bool DiagnosticSession::get_error(std::uint64_t error_id, ErrorRecord& out) const {
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& e : errors_) {
    if (e.error_id == error_id) {
      out = e;
      return true;
    }
  }
  return false;
}

std::array<SubsystemProfileStats, kNumSubsystems> DiagnosticSession::profile_snapshot() const {
  std::lock_guard<std::mutex> lk(mu_);
  return profiles_;
}

std::string DiagnosticSession::last_chain_checksum() const {
  std::lock_guard<std::mutex> lk(mu_);
  return chain_checksum_;
}

std::string DiagnosticSession::export_report_json() const {
  std::lock_guard<std::mutex> lk(mu_);
  std::ostringstream oss;
  oss << "{\n"
      << "  \"experiment_id\": \"" << json_escape(cfg_.experiment_id) << "\",\n"
      << "  \"source_hash\": \"" << json_escape(fp_.source_hash) << "\",\n"
      << "  \"seed\": " << seed_ << ",\n"
      << "  \"global_level\": \"" << to_string(cfg_.global_level) << "\",\n"
      << "  \"chain_checksum\": \"" << chain_checksum_ << "\",\n"
      << "  \"ring_events\": " << ring_.size() << ",\n"
      << "  \"dropped_ring_events\": " << dropped_ring_events_.load(std::memory_order_relaxed) << ",\n"
      << "  \"dropped_file_events\": " << dropped_file_events_.load(std::memory_order_relaxed) << ",\n"
      << "  \"bytes_written\": " << bytes_written_.load(std::memory_order_relaxed) << ",\n"
      << "  \"approx_ring_memory_bytes\": " << approx_ring_bytes_.load(std::memory_order_relaxed) << ",\n"
      << "  \"errors\": [";
  for (std::size_t i = 0; i < errors_.size(); ++i) {
    if (i > 0) oss << ',';
    oss << errors_[i].to_json();
  }
  oss << "],\n  \"profiles\": {";
  bool first = true;
  for (std::size_t i = 0; i < kNumSubsystems; ++i) {
    const auto& p = profiles_[i];
    if (p.calls == 0 && p.event_count == 0) continue;
    if (!first) oss << ',';
    first = false;
    const double mean_wall = (p.calls > 0) ? (p.total_wall_us / static_cast<double>(p.calls)) : 0.0;
    oss << "\"" << to_string(static_cast<Subsystem>(i)) << "\":{"
        << "\"calls\":" << p.calls
        << ",\"total_wall_us\":" << format_double(p.total_wall_us)
        << ",\"mean_wall_us\":" << format_double(mean_wall)
        << ",\"min_wall_us\":" << format_double(p.min_wall_us)
        << ",\"max_wall_us\":" << format_double(p.max_wall_us)
        << ",\"total_cpu_us\":" << format_double(p.total_cpu_us)
        << ",\"net_alloc_bytes\":" << p.net_alloc_bytes
        << ",\"peak_live_bytes\":" << p.peak_live_bytes
        << ",\"event_count\":" << p.event_count
        << ",\"diag_overhead_us\":" << format_double(p.diag_overhead_us) << "}";
  }
  oss << "}\n}";
  return oss.str();
}

LogValidationResult DiagnosticSession::validate_jsonl_log(const std::string& path,
                                                          const std::string& expected_source_hash,
                                                          const std::string& expected_experiment_id,
                                                          bool require_footer) {
  LogValidationResult res;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    res.error_message = "Unable to open log file: " + path;
    return res;
  }
  std::string line;
  std::size_t line_no = 0;
  bool seen_header = false;
  bool seen_footer = false;
  std::string prev_cs = "0000000000000000";

  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    ++line_no;
    ++res.total_records;
    if (!basic_json_object_syntax_ok(line)) {
      res.parse_error_line = line_no;
      res.truncated = true;
      res.error_message = "Malformed JSON object at line " + std::to_string(line_no);
      return res;
    }
    const std::string rtype = extract_json_string_field(line, "record_type");
    const std::string sh = extract_json_string_field(line, "source_hash");
    const std::string exp = extract_json_string_field(line, "experiment_id");
    const std::string rec_prev = extract_json_string_field(line, "prev_checksum");
    const std::string rec_cs = extract_json_string_field(line, "record_checksum");
    const std::string body = strip_record_checksum_field(line);

    if (body.empty() || rec_cs.empty() || rec_prev != prev_cs) {
      res.bad_checksum_line = line_no;
      res.error_message = "Checksum chain break at line " + std::to_string(line_no);
      return res;
    }
    std::uint64_t h = 14695981039346656037ULL;
    core::ExperimentFingerprint::fnv1a_mix(h, prev_cs.data(), prev_cs.size());
    const char sep = '|';
    core::ExperimentFingerprint::fnv1a_mix(h, &sep, 1);
    core::ExperimentFingerprint::fnv1a_mix(h, body.data(), body.size());
    const std::string expected_cs = core::ExperimentFingerprint::fnv1a_hex(h);
    if (rec_cs != expected_cs) {
      res.bad_checksum_line = line_no;
      res.error_message = "Checksum mismatch at line " + std::to_string(line_no);
      return res;
    }
    prev_cs = rec_cs;

    if (res.observed_source_hash.empty()) res.observed_source_hash = sh;
    else if (sh != res.observed_source_hash) {
      res.mixed_source_hash = true;
      res.error_message = "Mixed source_hash detected at line " + std::to_string(line_no);
      return res;
    }
    if (!expected_source_hash.empty() && sh != expected_source_hash) {
      res.mixed_source_hash = true;
      res.error_message = "Source hash mismatch vs expected at line " + std::to_string(line_no);
      return res;
    }
    if (res.observed_experiment_id.empty()) res.observed_experiment_id = exp;
    else if (exp != res.observed_experiment_id) {
      res.mixed_experiment_id = true;
      res.error_message = "Mixed experiment_id detected at line " + std::to_string(line_no);
      return res;
    }
    if (!expected_experiment_id.empty() && exp != expected_experiment_id) {
      res.mixed_experiment_id = true;
      res.error_message = "Experiment ID mismatch vs expected at line " + std::to_string(line_no);
      return res;
    }

    if (rtype == "session_header") seen_header = true;
    if (rtype == "session_footer") seen_footer = true;
  }

  if (!seen_header) {
    res.missing_header = true;
    res.error_message = "Missing session_header record";
    return res;
  }
  if (require_footer && !seen_footer) {
    res.missing_footer = true;
    res.truncated = true;
    res.error_message = "Missing session_footer record (log may be truncated)";
    return res;
  }
  res.valid = true;
  return res;
}

ScopedTrace::ScopedTrace(DiagnosticSession* diag,
                         Subsystem sub,
                         DiagLevel level,
                         EventCategory cat,
                         const char* event_type,
                         const std::string& input_ref,
                         const std::string& payload_json)
    : diag_(diag), sub_(sub), level_(level) {
  if (!diag_ || !diag_->is_enabled(sub_, level_, cat)) return;
  active_ = true;
  prof_ = diag_->is_profiling_enabled();
  if (prof_) {
    wall_start_ = std::chrono::steady_clock::now();
    cpu_start_us_ = DiagnosticSession::thread_cpu_time_us();
    live_bytes_start_ = core::MemoryTracker::instance().snapshot().tracked_live_bytes;
  }
  trace_id_ = diag_->begin_span(sub_, level_, cat, event_type, input_ref, payload_json);
}

ScopedTrace::~ScopedTrace() {
  if (!active_ || !diag_) return;
  double wall_us = 0.0;
  double cpu_us = 0.0;
  std::int64_t alloc_delta = 0;
  std::uint64_t peak_live = 0;
  if (prof_) {
    const auto wall_end = std::chrono::steady_clock::now();
    wall_us = std::chrono::duration<double, std::micro>(wall_end - wall_start_).count();
    cpu_us = std::max(0.0, DiagnosticSession::thread_cpu_time_us() - cpu_start_us_);
    const auto mem = core::MemoryTracker::instance().snapshot();
    alloc_delta = static_cast<std::int64_t>(mem.tracked_live_bytes) -
                  static_cast<std::int64_t>(live_bytes_start_);
    peak_live = mem.tracked_peak_bytes;
  }
  diag_->end_span(trace_id_, sub_, level_, status_, output_ref_, state_delta_, wall_us, cpu_us,
                  alloc_delta, peak_live, error_id_);
}

}  // namespace redqueen::diag
