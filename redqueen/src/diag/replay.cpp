#include "redqueen/diag/replay.hpp"

#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/diag/state_inspector.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace redqueen::diag {

namespace {

std::string fmt_exact(double v) {
  if (std::isnan(v)) return "0";
  if (std::isinf(v)) return (v > 0.0) ? "1e308" : "-1e308";
  std::ostringstream oss;
  oss << std::setprecision(17) << v;
  return oss.str();
}

std::string compute_line_cs(const std::string& prev, const std::string& body) {
  std::uint64_t h = 14695981039346656037ULL;
  core::ExperimentFingerprint::fnv1a_mix(h, prev.data(), prev.size());
  const char sep = '|';
  core::ExperimentFingerprint::fnv1a_mix(h, &sep, 1);
  core::ExperimentFingerprint::fnv1a_mix(h, body.data(), body.size());
  return core::ExperimentFingerprint::fnv1a_hex(h);
}

std::string vec_to_json(const math::Vector& v) {
  std::ostringstream oss;
  oss << '[';
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (i > 0) oss << ',';
    oss << fmt_exact(v[i]);
  }
  oss << ']';
  return oss.str();
}

std::string extract_str(const std::string& line, const std::string& key) {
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

bool extract_raw_token(const std::string& line, const std::string& key, std::string& out) {
  const std::string pat = "\"" + key + "\":";
  const std::size_t pos = line.find(pat);
  if (pos == std::string::npos) return false;
  std::size_t i = pos + pat.size();
  if (i >= line.size()) return false;
  if (line[i] == '[') {
    const std::size_t end = line.find(']', i);
    if (end == std::string::npos) return false;
    out = line.substr(i, end - i + 1);
    return true;
  }
  std::size_t end = i;
  while (end < line.size() && line[end] != ',' && line[end] != '}') ++end;
  out = line.substr(i, end - i);
  return true;
}

std::uint64_t extract_u64(const std::string& line, const std::string& key, std::uint64_t def = 0) {
  std::string tok;
  if (!extract_raw_token(line, key, tok) || tok.empty()) return def;
  return static_cast<std::uint64_t>(std::strtoull(tok.c_str(), nullptr, 10));
}

double extract_double(const std::string& line, const std::string& key, double def = 0.0) {
  std::string tok;
  if (!extract_raw_token(line, key, tok) || tok.empty()) return def;
  return std::strtod(tok.c_str(), nullptr);
}

bool extract_bool(const std::string& line, const std::string& key, bool def = false) {
  std::string tok;
  if (!extract_raw_token(line, key, tok) || tok.empty()) return def;
  return (tok == "true");
}

math::Vector extract_vec(const std::string& line, const std::string& key) {
  std::string tok;
  if (!extract_raw_token(line, key, tok) || tok.size() < 2 || tok.front() != '[' ||
      tok.back() != ']') {
    return {};
  }
  const std::string inner = tok.substr(1, tok.size() - 2);
  if (inner.empty()) return {};
  std::vector<double> vals;
  std::size_t start = 0;
  while (start < inner.size()) {
    std::size_t comma = inner.find(',', start);
    if (comma == std::string::npos) comma = inner.size();
    const std::string part = inner.substr(start, comma - start);
    vals.push_back(std::strtod(part.c_str(), nullptr));
    start = comma + 1;
  }
  math::Vector v(vals.size(), 0.0);
  for (std::size_t i = 0; i < vals.size(); ++i) v[i] = vals[i];
  return v;
}

double max_abs_diff(const math::Vector& a, const math::Vector& b) {
  if (a.size() != b.size()) return 1e308;
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

std::string config_to_json_fields(const engine::RedQueenConfig& c) {
  std::ostringstream oss;
  oss << "\"obs_dim\":" << c.obs_dim
      << ",\"target_dim\":" << c.target_dim
      << ",\"latent_dim\":" << c.latent_dim
      << ",\"action_dim\":" << c.action_dim
      << ",\"vsa_dim\":" << c.vsa_dim
      << ",\"wm_slots\":" << c.wm_slots
      << ",\"wm_dim\":" << c.wm_dim
      << ",\"spike_hidden_dim\":" << c.spike_hidden_dim
      << ",\"pc_hidden_dim\":" << c.pc_hidden_dim
      << ",\"wm_det_dim\":" << c.wm_det_dim
      << ",\"wm_stoch_dim\":" << c.wm_stoch_dim
      << ",\"meta_init_rep_dim\":" << c.meta_init_rep_dim
      << ",\"meta_max_rep_dim\":" << c.meta_max_rep_dim
      << ",\"meta_max_operators\":" << c.meta_max_operators
      << ",\"meta_max_auto_raw_expansions\":" << c.meta_max_auto_raw_expansions
      << ",\"budget_max_ram_bytes\":" << c.budget.max_ram_bytes
      << ",\"budget_max_episodic\":" << c.budget.max_episodic_patterns
      << ",\"budget_max_concepts\":" << c.budget.max_concept_prototypes
      << ",\"budget_max_strategies\":" << c.budget.max_strategies
      << ",\"seed\":" << c.seed;
  return oss.str();
}

}  // namespace

std::string ReplayReport::to_json() const {
  std::ostringstream oss;
  oss << "{\"reproduced\":" << (reproduced ? "true" : "false")
      << ",\"environment_matched\":" << (environment_matched ? "true" : "false")
      << ",\"initial_state_matched\":" << (initial_state_matched ? "true" : "false")
      << ",\"total_steps\":" << total_steps
      << ",\"steps_checked\":" << steps_checked
      << ",\"first_divergent_step\":" << first_divergent_step
      << ",\"max_prediction_diff\":" << fmt_exact(max_prediction_diff)
      << ",\"max_action_diff\":" << fmt_exact(max_action_diff)
      << ",\"expected_final_hash\":\"" << DiagnosticSession::json_escape(expected_final_hash) << "\""
      << ",\"actual_final_hash\":\"" << DiagnosticSession::json_escape(actual_final_hash) << "\""
      << ",\"divergence_detail\":\"" << DiagnosticSession::json_escape(divergence_detail) << "\""
      << ",\"environment_notes\":[";
  for (std::size_t i = 0; i < environment_notes.size(); ++i) {
    if (i > 0) oss << ',';
    oss << "\"" << DiagnosticSession::json_escape(environment_notes[i]) << "\"";
  }
  oss << "]}";
  return oss.str();
}

void ReplayRecorder::begin(const std::string& experiment_id,
                           const core::ExperimentFingerprint& fp,
                           const engine::RedQueenAgent& agent) {
  trace_ = ReplayTrace{};
  trace_.manifest.experiment_id = experiment_id;
  trace_.manifest.source_hash = fp.source_hash;
  trace_.manifest.compiler_flags = fp.compiler_flags;
  trace_.manifest.fp_contract = fp.fp_contract;
  trace_.manifest.agent_config = agent.config();
  trace_.manifest.seed = agent.config().seed;
  trace_.manifest.initial_state_hash = CognitiveStateInspector::capture(agent, 0).snapshot_hash;
  begun_ = true;
}

void ReplayRecorder::record_step(const engine::DeliberationInput& input,
                                 const engine::DeliberationResult& result,
                                 const engine::RedQueenAgent& agent_after,
                                 std::uint64_t error_id) {
  if (!begun_) return;
  ReplayStepRecord rec;
  rec.step_index = trace_.steps.size();
  rec.input = input;
  rec.post_state_hash = CognitiveStateInspector::capture(agent_after, rec.step_index + 1).snapshot_hash;
  rec.output_prediction = result.output_prediction;
  rec.planned_action = result.planned_action;
  rec.chosen_strategy = static_cast<std::uint8_t>(result.chosen_strategy);
  rec.prediction_mse = result.base_cycle.prediction_mse;
  rec.post_update_mse = result.base_cycle.post_update_mse;
  rec.active_rep_dim = result.active_rep_dim;
  rec.concept_count = agent_after.discovered_concepts().size();
  rec.hypothesis_formula = result.hypothesis_formula;
  rec.error_id = error_id;
  trace_.steps.push_back(std::move(rec));
}

bool ReplayRecorder::save_jsonl(const std::string& path,
                                bool prevent_overwrite,
                                std::string* out_error) const {
  if (!begun_) {
    if (out_error) *out_error = "ReplayRecorder::begin() was not called";
    return false;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path p(path);
  if (prevent_overwrite && fs::exists(p, ec)) {
    if (out_error) *out_error = "Refusing to overwrite existing replay log: " + path;
    return false;
  }
  if (p.has_parent_path() && !p.parent_path().empty()) {
    fs::create_directories(p.parent_path(), ec);
  }
  std::ofstream ofs(path, std::ios::out | std::ios::trunc | std::ios::binary);
  if (!ofs.is_open()) {
    if (out_error) *out_error = "Failed to open replay log for writing: " + path;
    return false;
  }

  std::string prev_cs = "0000000000000000";
  auto emit_line = [&](const std::string& prefix_no_closing_brace) {
    const std::string body = prefix_no_closing_brace + "}";
    const std::string cs = compute_line_cs(prev_cs, body);
    prev_cs = cs;
    ofs << prefix_no_closing_brace << ",\"record_checksum\":\"" << cs << "\"}\n";
  };

  {
    std::ostringstream hdr;
    hdr << "{\"record_type\":\"replay_header\""
        << ",\"experiment_id\":\"" << DiagnosticSession::json_escape(trace_.manifest.experiment_id) << "\""
        << ",\"source_hash\":\"" << DiagnosticSession::json_escape(trace_.manifest.source_hash) << "\""
        << ",\"compiler_flags\":\"" << DiagnosticSession::json_escape(trace_.manifest.compiler_flags) << "\""
        << ",\"fp_contract\":\"" << DiagnosticSession::json_escape(trace_.manifest.fp_contract) << "\""
        << ",\"external_deps\":\"" << DiagnosticSession::json_escape(trace_.manifest.external_deps) << "\""
        << ",\"initial_state_hash\":\"" << DiagnosticSession::json_escape(trace_.manifest.initial_state_hash) << "\""
        << "," << config_to_json_fields(trace_.manifest.agent_config)
        << ",\"prev_checksum\":\"" << prev_cs << "\"";
    emit_line(hdr.str());
  }

  for (const auto& s : trace_.steps) {
    std::ostringstream ln;
    const auto& in = s.input;
    ln << "{\"record_type\":\"replay_step\""
       << ",\"step_index\":" << s.step_index
       << ",\"observation\":" << vec_to_json(in.observation)
       << ",\"target\":" << vec_to_json(in.target)
       << ",\"prev_action\":" << vec_to_json(in.prev_action)
       << ",\"prev_reward\":" << fmt_exact(in.prev_reward)
       << ",\"goal_obs\":" << vec_to_json(in.goal_obs)
       << ",\"action_min\":" << fmt_exact(in.action_min)
       << ",\"action_max\":" << fmt_exact(in.action_max)
       << ",\"scalar_probe\":" << fmt_exact(in.scalar_probe)
       << ",\"has_scalar_probe\":" << (in.has_scalar_probe ? "true" : "false")
       << ",\"dt\":" << fmt_exact(in.dt)
       << ",\"base_lr\":" << fmt_exact(in.base_lr)
       << ",\"enable_plasticity\":" << (in.enable_plasticity ? "true" : "false")
       << ",\"episode_done\":" << (in.episode_done ? "true" : "false")
       << ",\"use_spiking_pathway\":" << (in.use_spiking_pathway ? "true" : "false")
       << ",\"use_cfc_pathway\":" << (in.use_cfc_pathway ? "true" : "false")
       << ",\"allow_concept_minting\":" << (in.allow_concept_minting ? "true" : "false")
       << ",\"allow_adaptive_rep\":" << (in.allow_adaptive_rep ? "true" : "false")
       << ",\"allow_strategy_discovery\":" << (in.allow_strategy_discovery ? "true" : "false")
       << ",\"allow_structural_plasticity\":" << (in.allow_structural_plasticity ? "true" : "false")
       << ",\"allow_autonomous_subgoals\":" << (in.allow_autonomous_subgoals ? "true" : "false")
       << ",\"allow_dynamic_channels\":" << (in.allow_dynamic_channels ? "true" : "false")
       << ",\"allow_dynamic_objectives\":" << (in.allow_dynamic_objectives ? "true" : "false")
       << ",\"concept_resonance_threshold\":" << fmt_exact(in.concept_resonance_threshold)
       << ",\"meta_exploration\":" << fmt_exact(in.meta_exploration)
       << ",\"compute_cost_weight\":" << fmt_exact(in.compute_cost_weight)
       << ",\"force_strategy\":" << (in.force_strategy ? "true" : "false")
       << ",\"forced_strategy\":" << static_cast<int>(in.forced_strategy)
       << ",\"post_state_hash\":\"" << DiagnosticSession::json_escape(s.post_state_hash) << "\""
       << ",\"output_prediction\":" << vec_to_json(s.output_prediction)
       << ",\"planned_action\":" << vec_to_json(s.planned_action)
       << ",\"chosen_strategy\":" << static_cast<int>(s.chosen_strategy)
       << ",\"prediction_mse\":" << fmt_exact(s.prediction_mse)
       << ",\"post_update_mse\":" << fmt_exact(s.post_update_mse)
       << ",\"active_rep_dim\":" << s.active_rep_dim
       << ",\"concept_count\":" << s.concept_count
       << ",\"hypothesis_formula\":\"" << DiagnosticSession::json_escape(s.hypothesis_formula) << "\""
       << ",\"error_id\":" << s.error_id
       << ",\"prev_checksum\":\"" << prev_cs << "\"";
    emit_line(ln.str());
  }

  {
    std::ostringstream ftr;
    ftr << "{\"record_type\":\"replay_footer\""
        << ",\"step_count\":" << trace_.steps.size()
        << ",\"prev_checksum\":\"" << prev_cs << "\"";
    emit_line(ftr.str());
  }

  ofs.flush();
  return ofs.good();
}

bool ReplayRecorder::load_jsonl(const std::string& path,
                                ReplayTrace& out_trace,
                                std::string* out_error) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    if (out_error) *out_error = "Failed to open replay file: " + path;
    return false;
  }
  out_trace = ReplayTrace{};
  std::string line;
  std::size_t line_no = 0;
  std::string prev_cs = "0000000000000000";
  bool seen_header = false;
  bool seen_footer = false;

  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    ++line_no;
    const std::string rec_prev = extract_str(line, "prev_checksum");
    const std::string rec_cs = extract_str(line, "record_checksum");
    const std::string pat = ",\"record_checksum\":\"";
    const std::size_t cpos = line.rfind(pat);
    if (cpos == std::string::npos || rec_prev != prev_cs) {
      if (out_error) *out_error = "Replay checksum chain error at line " + std::to_string(line_no);
      return false;
    }
    const std::string body = line.substr(0, cpos) + "}";
    const std::string expected_cs = compute_line_cs(prev_cs, body);
    if (rec_cs != expected_cs) {
      if (out_error) *out_error = "Replay checksum mismatch at line " + std::to_string(line_no);
      return false;
    }
    prev_cs = rec_cs;

    const std::string rtype = extract_str(line, "record_type");
    if (rtype == "replay_header") {
      seen_header = true;
      auto& m = out_trace.manifest;
      m.experiment_id = extract_str(line, "experiment_id");
      m.source_hash = extract_str(line, "source_hash");
      m.compiler_flags = extract_str(line, "compiler_flags");
      m.fp_contract = extract_str(line, "fp_contract");
      m.external_deps = extract_str(line, "external_deps");
      m.initial_state_hash = extract_str(line, "initial_state_hash");
      auto& c = m.agent_config;
      c.obs_dim = static_cast<std::size_t>(extract_u64(line, "obs_dim", c.obs_dim));
      c.target_dim = static_cast<std::size_t>(extract_u64(line, "target_dim", c.target_dim));
      c.latent_dim = static_cast<std::size_t>(extract_u64(line, "latent_dim", c.latent_dim));
      c.action_dim = static_cast<std::size_t>(extract_u64(line, "action_dim", c.action_dim));
      c.vsa_dim = static_cast<std::size_t>(extract_u64(line, "vsa_dim", c.vsa_dim));
      c.wm_slots = static_cast<std::size_t>(extract_u64(line, "wm_slots", c.wm_slots));
      c.wm_dim = static_cast<std::size_t>(extract_u64(line, "wm_dim", c.wm_dim));
      c.spike_hidden_dim = static_cast<std::size_t>(extract_u64(line, "spike_hidden_dim", c.spike_hidden_dim));
      c.pc_hidden_dim = static_cast<std::size_t>(extract_u64(line, "pc_hidden_dim", c.pc_hidden_dim));
      c.wm_det_dim = static_cast<std::size_t>(extract_u64(line, "wm_det_dim", c.wm_det_dim));
      c.wm_stoch_dim = static_cast<std::size_t>(extract_u64(line, "wm_stoch_dim", c.wm_stoch_dim));
      c.meta_init_rep_dim = static_cast<std::size_t>(extract_u64(line, "meta_init_rep_dim", c.meta_init_rep_dim));
      c.meta_max_rep_dim = static_cast<std::size_t>(extract_u64(line, "meta_max_rep_dim", c.meta_max_rep_dim));
      c.meta_max_operators = static_cast<std::size_t>(extract_u64(line, "meta_max_operators", c.meta_max_operators));
      c.meta_max_auto_raw_expansions =
          static_cast<std::size_t>(extract_u64(line, "meta_max_auto_raw_expansions", c.meta_max_auto_raw_expansions));
      c.budget.max_ram_bytes = static_cast<std::size_t>(extract_u64(line, "budget_max_ram_bytes", c.budget.max_ram_bytes));
      c.budget.max_episodic_patterns =
          static_cast<std::size_t>(extract_u64(line, "budget_max_episodic", c.budget.max_episodic_patterns));
      c.budget.max_concept_prototypes =
          static_cast<std::size_t>(extract_u64(line, "budget_max_concepts", c.budget.max_concept_prototypes));
      c.budget.max_strategies =
          static_cast<std::size_t>(extract_u64(line, "budget_max_strategies", c.budget.max_strategies));
      c.seed = extract_u64(line, "seed", c.seed);
      m.seed = c.seed;
    } else if (rtype == "replay_step") {
      ReplayStepRecord s;
      s.step_index = extract_u64(line, "step_index", out_trace.steps.size());
      auto& in = s.input;
      in.observation = extract_vec(line, "observation");
      in.target = extract_vec(line, "target");
      in.prev_action = extract_vec(line, "prev_action");
      in.prev_reward = extract_double(line, "prev_reward", 0.0);
      in.goal_obs = extract_vec(line, "goal_obs");
      in.action_min = extract_double(line, "action_min", -1.0);
      in.action_max = extract_double(line, "action_max", 1.0);
      in.scalar_probe = extract_double(line, "scalar_probe", 0.0);
      in.has_scalar_probe = extract_bool(line, "has_scalar_probe", false);
      in.dt = extract_double(line, "dt", 0.1);
      in.base_lr = extract_double(line, "base_lr", 0.04);
      in.enable_plasticity = extract_bool(line, "enable_plasticity", true);
      in.episode_done = extract_bool(line, "episode_done", false);
      in.use_spiking_pathway = extract_bool(line, "use_spiking_pathway", true);
      in.use_cfc_pathway = extract_bool(line, "use_cfc_pathway", true);
      in.allow_concept_minting = extract_bool(line, "allow_concept_minting", true);
      in.allow_adaptive_rep = extract_bool(line, "allow_adaptive_rep", true);
      in.allow_strategy_discovery = extract_bool(line, "allow_strategy_discovery", true);
      in.allow_structural_plasticity = extract_bool(line, "allow_structural_plasticity", true);
      in.allow_autonomous_subgoals = extract_bool(line, "allow_autonomous_subgoals", true);
      in.allow_dynamic_channels = extract_bool(line, "allow_dynamic_channels", true);
      in.allow_dynamic_objectives = extract_bool(line, "allow_dynamic_objectives", true);
      in.concept_resonance_threshold = extract_double(line, "concept_resonance_threshold", 0.78);
      in.meta_exploration = extract_double(line, "meta_exploration", 0.10);
      in.compute_cost_weight = extract_double(line, "compute_cost_weight", 0.12);
      in.force_strategy = extract_bool(line, "force_strategy", false);
      in.forced_strategy = static_cast<engine::CognitiveStrategy>(extract_u64(line, "forced_strategy", 1));
      s.post_state_hash = extract_str(line, "post_state_hash");
      s.output_prediction = extract_vec(line, "output_prediction");
      s.planned_action = extract_vec(line, "planned_action");
      s.chosen_strategy = static_cast<std::uint8_t>(extract_u64(line, "chosen_strategy", 0));
      s.prediction_mse = extract_double(line, "prediction_mse", 0.0);
      s.post_update_mse = extract_double(line, "post_update_mse", 0.0);
      s.active_rep_dim = static_cast<std::size_t>(extract_u64(line, "active_rep_dim", 0));
      s.concept_count = static_cast<std::size_t>(extract_u64(line, "concept_count", 0));
      s.hypothesis_formula = extract_str(line, "hypothesis_formula");
      s.error_id = extract_u64(line, "error_id", 0);
      out_trace.steps.push_back(std::move(s));
    } else if (rtype == "replay_footer") {
      seen_footer = true;
    }
  }

  if (!seen_header || !seen_footer) {
    if (out_error) *out_error = "Replay file missing header or footer (truncated)";
    return false;
  }
  out_trace.checksum_verified = true;
  return true;
}

ReplayReport ReplayRunner::verify_environment(const ReplayConfigManifest& manifest,
                                              const core::ExperimentFingerprint& current_fp) {
  ReplayReport rep;
  if (manifest.source_hash != current_fp.source_hash) {
    rep.environment_matched = false;
    rep.environment_notes.push_back("source_hash mismatch: recorded=" + manifest.source_hash +
                                    " current=" + current_fp.source_hash);
  }
  if (manifest.fp_contract != current_fp.fp_contract) {
    rep.environment_matched = false;
    rep.environment_notes.push_back("fp_contract mismatch: recorded=" + manifest.fp_contract +
                                    " current=" + current_fp.fp_contract);
  }
  if (manifest.compiler_flags != current_fp.compiler_flags) {
    rep.environment_notes.push_back("compiler_flags differ (may affect floating-point rounding if SIMD/O-level changed)");
  }
  return rep;
}

ReplayReport ReplayRunner::replay(const ReplayTrace& trace,
                                  const core::ExperimentFingerprint* current_fp,
                                  double float_tol,
                                  DiagnosticSession* diag) {
  ReplayReport rep;
  if (current_fp) {
    rep = verify_environment(trace.manifest, *current_fp);
  }
  rep.total_steps = trace.steps.size();
  if (!trace.steps.empty()) {
    rep.expected_final_hash = trace.steps.back().post_state_hash;
  }

  ScopedTrace span(diag, Subsystem::Replay, DiagLevel::INFO, EventCategory::Replay,
                   "replay.run", trace.manifest.experiment_id);

  engine::RedQueenAgent agent(trace.manifest.agent_config);
  const auto init_snap = CognitiveStateInspector::capture(agent, 0);
  rep.initial_state_matched = (init_snap.snapshot_hash == trace.manifest.initial_state_hash);
  if (!rep.initial_state_matched) {
    rep.reproduced = false;
    rep.first_divergent_step = -1;
    rep.actual_final_hash = init_snap.snapshot_hash;
    rep.divergence_detail = "initial_state_hash mismatch: expected=" +
                            trace.manifest.initial_state_hash +
                            " actual=" + init_snap.snapshot_hash;
    if (diag) {
      const auto eid = RQ_DIAG_ERROR(diag, ErrorCategory::ReplayDivergence, Subsystem::Replay,
                                     trace.manifest.initial_state_hash, init_snap.snapshot_hash,
                                     "{}",
                                     std::vector<std::string>{"Seed or initial config differs from recording"});
      span.set_error_id(eid);
      span.set_status("FAIL");
    }
    return rep;
  }

  for (const auto& step : trace.steps) {
    const auto res = agent.deliberate_step(step.input);
    const auto post_snap = CognitiveStateInspector::capture(agent, step.step_index + 1);
    ++rep.steps_checked;
    rep.actual_final_hash = post_snap.snapshot_hash;

    const double pdiff = max_abs_diff(step.output_prediction, res.output_prediction);
    const double adiff = max_abs_diff(step.planned_action, res.planned_action);
    rep.max_prediction_diff = std::max(rep.max_prediction_diff, pdiff);
    rep.max_action_diff = std::max(rep.max_action_diff, adiff);

    const bool hash_ok = (post_snap.snapshot_hash == step.post_state_hash);
    const bool pred_ok = (pdiff <= float_tol);
    const bool act_ok = (adiff <= float_tol);
    const bool strat_ok = (static_cast<std::uint8_t>(res.chosen_strategy) == step.chosen_strategy);
    if (!hash_ok || !pred_ok || !act_ok || !strat_ok) {
      rep.reproduced = false;
      rep.first_divergent_step = static_cast<std::int64_t>(step.step_index);
      std::ostringstream detail;
      detail << "step=" << step.step_index
             << " hash_ok=" << (hash_ok ? "true" : "false")
             << " pred_diff=" << fmt_exact(pdiff)
             << " act_diff=" << fmt_exact(adiff)
             << " strat_ok=" << (strat_ok ? "true" : "false")
             << " expected_hash=" << step.post_state_hash
             << " actual_hash=" << post_snap.snapshot_hash;
      rep.divergence_detail = detail.str();
      if (diag) {
        const auto eid = RQ_DIAG_ERROR(diag, ErrorCategory::ReplayDivergence, Subsystem::Replay,
                                       step.post_state_hash, post_snap.snapshot_hash,
                                       detail.str(),
                                       std::vector<std::string>{"Input sequence, seed, FP flags, or code path diverged"});
        span.set_error_id(eid);
        span.set_status("FAIL");
      }
      return rep;
    }
  }

  rep.reproduced = true;
  if (diag) {
    span.set_output_ref(rep.actual_final_hash);
  }
  return rep;
}

}  // namespace redqueen::diag
