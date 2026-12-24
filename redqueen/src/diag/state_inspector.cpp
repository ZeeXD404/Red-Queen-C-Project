#include "redqueen/diag/state_inspector.hpp"

#include "redqueen/core/fingerprint.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace redqueen::diag {

namespace {

std::string fmt_num(double v) {
  if (std::isnan(v)) return "null";
  if (std::isinf(v)) return (v > 0.0) ? "1e308" : "-1e308";
  std::ostringstream oss;
  oss << std::setprecision(12) << v;
  return oss.str();
}

const char* hyp_kind_name(engine::HypothesisKind k) noexcept {
  switch (k) {
    case engine::HypothesisKind::NeuralPredictive: return "NeuralPredictive";
    case engine::HypothesisKind::PolynomialLaw: return "PolynomialLaw";
    case engine::HypothesisKind::SymbolicExpression: return "SymbolicExpression";
  }
  return "Unknown";
}

const char* obj_kind_name(engine::LearningObjectiveKind k) noexcept {
  switch (k) {
    case engine::LearningObjectiveKind::None: return "None";
    case engine::LearningObjectiveKind::ReducePredictionResidual: return "ReducePredictionResidual";
    case engine::LearningObjectiveKind::ResolveStateAliasing: return "ResolveStateAliasing";
    case engine::LearningObjectiveKind::ExpandOperatorCapacity: return "ExpandOperatorCapacity";
    case engine::LearningObjectiveKind::CompressRedundantTopology: return "CompressRedundantTopology";
    case engine::LearningObjectiveKind::ExploreHighNovelty: return "ExploreHighNovelty";
    case engine::LearningObjectiveKind::RefineHypothesisResidual: return "RefineHypothesisResidual";
  }
  return "Unknown";
}

void mix_u64(std::uint64_t& h, std::uint64_t v) {
  core::ExperimentFingerprint::fnv1a_mix(h, reinterpret_cast<const char*>(&v), sizeof(v));
}

void mix_double(std::uint64_t& h, double v) {
  // Normalize -0.0 to +0.0 for deterministic hashing
  const double canon = (v == 0.0) ? 0.0 : v;
  core::ExperimentFingerprint::fnv1a_mix(h, reinterpret_cast<const char*>(&canon), sizeof(canon));
}

void mix_str(std::uint64_t& h, const std::string& s) {
  const std::uint64_t len = s.size();
  mix_u64(h, len);
  if (!s.empty()) {
    core::ExperimentFingerprint::fnv1a_mix(h, s.data(), s.size());
  }
}

void diff_size(std::vector<FieldDelta>& out, const char* name, std::size_t a, std::size_t b) {
  if (a != b) {
    FieldDelta fd;
    fd.field = name;
    fd.before_value = std::to_string(a);
    fd.after_value = std::to_string(b);
    fd.is_numeric = true;
    fd.numeric_delta = static_cast<double>(b) - static_cast<double>(a);
    out.push_back(std::move(fd));
  }
}

void diff_double(std::vector<FieldDelta>& out, const char* name, double a, double b) {
  if (a != b && !(std::isnan(a) && std::isnan(b))) {
    FieldDelta fd;
    fd.field = name;
    fd.before_value = fmt_num(a);
    fd.after_value = fmt_num(b);
    fd.is_numeric = true;
    fd.numeric_delta = b - a;
    out.push_back(std::move(fd));
  }
}

void diff_bool(std::vector<FieldDelta>& out, const char* name, bool a, bool b) {
  if (a != b) {
    FieldDelta fd;
    fd.field = name;
    fd.before_value = a ? "true" : "false";
    fd.after_value = b ? "true" : "false";
    fd.is_numeric = false;
    out.push_back(std::move(fd));
  }
}

void diff_str(std::vector<FieldDelta>& out, const char* name, const std::string& a,
              const std::string& b) {
  if (a != b) {
    FieldDelta fd;
    fd.field = name;
    fd.before_value = a;
    fd.after_value = b;
    fd.is_numeric = false;
    out.push_back(std::move(fd));
  }
}

}  // namespace

void StateHistoryBuffer::push(const CognitiveStateSnapshot& snap) {
  if (max_entries_ == 0) return;
  while (history_.size() >= max_entries_) {
    history_.pop_front();
  }
  history_.push_back(snap);
}

std::string CognitiveStateInspector::compute_snapshot_hash(const CognitiveStateSnapshot& s) {
  std::uint64_t h = 14695981039346656037ULL;
  mix_u64(h, s.step_count);
  mix_u64(h, s.rep_raw_dim);
  mix_u64(h, s.rep_active_dim);
  mix_u64(h, s.rep_max_dim);
  mix_u64(h, s.rep_growth_events);
  mix_u64(h, s.rep_prune_events);
  mix_u64(h, s.rep_input_expansions);
  mix_double(h, s.rep_recon_error_ema);
  mix_double(h, s.rep_aliasing_ema);
  mix_u64(h, s.wm_capacity);
  mix_u64(h, s.wm_occupied);
  mix_double(h, s.wm_salience_sum);
  mix_double(h, s.wm_salience_max);
  mix_u64(h, s.dam_episodic_count);
  mix_u64(h, s.concept_count);
  mix_u64(h, s.procedural_skill_count);
  mix_u64(h, s.pc_layers);
  mix_u64(h, s.pc_neurogenesis_events);
  mix_double(h, s.pc_last_free_energy);
  mix_double(h, s.pc_free_energy_ema);
  mix_double(h, s.pc_state_l2);
  mix_double(h, s.pc_error_l2);
  mix_double(h, s.cfc_hidden_l2);
  mix_double(h, s.eprop_firing_rate_last);
  mix_double(h, s.eprop_firing_rate_ema);
  mix_u64(h, s.eprop_active_synapses);
  mix_u64(h, s.eprop_total_pruned);
  mix_u64(h, s.eprop_total_rewired);
  mix_u64(h, s.wm_graph_nodes);
  mix_u64(h, s.wm_graph_edges);
  mix_u64(h, s.wm_has_hazards ? 1ULL : 0ULL);
  mix_double(h, s.wm_reward_mean);
  mix_double(h, s.wm_reward_std);
  mix_double(h, s.wm_reward_mse);
  mix_double(h, s.wm_latent_l2);
  mix_u64(h, s.vsa_dim);
  mix_u64(h, s.vsa_vocab_size);
  mix_str(h, s.hyp_kind);
  mix_str(h, s.hyp_formula);
  mix_double(h, s.hyp_bic);
  mix_double(h, s.hyp_rolling_mse);
  mix_u64(h, s.hyp_falsification_streak);
  mix_u64(h, s.hyp_revisions);
  mix_u64(h, s.hyp_inadequacy_triggered ? 1ULL : 0ULL);
  mix_u64(h, s.math_macro_count);
  mix_u64(h, s.math_learned_op_count);
  mix_double(h, s.ctrl_last_td_error);
  mix_u64(h, s.ctrl_channel_dim);
  mix_u64(h, s.ctrl_initial_channel_dim);
  mix_u64(h, s.ctrl_expanded_channels);
  mix_u64(h, s.ctrl_pruned_channels);
  mix_u64(h, s.ctrl_strategy_count);
  mix_u64(h, s.ctrl_strategy_crystallizations);
  mix_u64(h, s.ctrl_strategy_prunes);
  mix_u64(h, s.topo_hub_count);
  mix_u64(h, s.topo_operator_count);
  mix_u64(h, s.topo_edge_count);
  mix_u64(h, s.topo_spawn_events);
  mix_u64(h, s.topo_prune_events);
  mix_str(h, s.last_objective_kind);
  mix_double(h, s.last_objective_urgency);
  mix_double(h, s.last_objective_lp);
  mix_u64(h, s.dynamic_objective_count);
  mix_u64(h, s.dynamic_objective_resolved);
  mix_u64(h, s.agent_mechanism_count);
  mix_u64(h, s.agent_mechanism_retained);
  return core::ExperimentFingerprint::fnv1a_hex(h);
}

CognitiveStateSnapshot CognitiveStateInspector::capture(const engine::RedQueenAgent& agent,
                                                        std::uint64_t logical_seq) {
  CognitiveStateSnapshot s;
  s.logical_seq = logical_seq;
  s.step_count = agent.step_count();

  // Representation
  const auto& rep = agent.representation();
  s.rep_raw_dim = rep.raw_dim();
  s.rep_active_dim = rep.active_dim();
  s.rep_max_dim = rep.max_dim();
  s.rep_growth_events = rep.growth_events();
  s.rep_prune_events = rep.prune_events();
  s.rep_input_expansions = rep.input_expansion_events();
  s.rep_recon_error_ema = rep.recon_error_ema();
  s.rep_aliasing_ema = rep.aliasing_ema();

  // Memory
  const auto& wm = agent.working_memory();
  s.wm_capacity = wm.capacity();
  for (std::size_t i = 0; i < wm.capacity(); ++i) {
    const auto& slot = wm.read_slot(i);
    if (slot.occupied) {
      ++s.wm_occupied;
      s.wm_salience_sum += slot.salience;
      s.wm_salience_max = std::max(s.wm_salience_max, slot.salience);
    }
  }
  s.dam_episodic_count = agent.ltm().hippocampus().episodic_count();
  s.concept_count = agent.discovered_concepts().size();
  s.procedural_skill_count = agent.procedural_skills().size();

  // Neural cores
  const auto& pc = agent.predictive_net();
  s.pc_layers = pc.num_layers();
  s.pc_neurogenesis_events = pc.neurogenesis_events();
  s.pc_last_free_energy = pc.last_free_energy();
  s.pc_free_energy_ema = pc.free_energy_ema();
  double st_sq = 0.0;
  for (std::size_t l = 0; l < pc.num_layers(); ++l) {
    const double n = math::l2_norm(pc.state(l).span());
    st_sq += n * n;
  }
  s.pc_state_l2 = std::sqrt(st_sq);
  double er_sq = 0.0;
  for (std::size_t l = 0; l + 1 < pc.num_layers(); ++l) {
    const double n = math::l2_norm(pc.error(l).span());
    er_sq += n * n;
  }
  s.pc_error_l2 = std::sqrt(er_sq);

  s.cfc_hidden_l2 = math::l2_norm(agent.cfc_core().hidden_state().span());

  const auto& ep = agent.eprop_core();
  s.eprop_firing_rate_last = ep.last_firing_rate();
  s.eprop_firing_rate_ema = ep.firing_rate_ema();
  s.eprop_active_synapses = ep.active_rec_synapses();
  s.eprop_total_pruned = ep.total_pruned();
  s.eprop_total_rewired = ep.total_rewired();

  // World model
  const auto& wmod = agent.world_model();
  s.wm_graph_nodes = wmod.graph_node_count();
  s.wm_graph_edges = wmod.graph_edge_count();
  s.wm_has_hazards = wmod.has_hazard_samples();
  s.wm_reward_mean = wmod.reward_mean();
  s.wm_reward_std = wmod.reward_std();
  s.wm_reward_mse = wmod.reward_model_mse();
  s.wm_latent_l2 = math::l2_norm(wmod.current_latent().span());

  // Reasoning & hypothesis
  const auto& vsa = agent.vsa();
  s.vsa_dim = vsa.dim();
  s.vsa_vocab_size = vsa.vocab_size();
  const auto& hyp = agent.active_hypothesis();
  s.hyp_kind = hyp_kind_name(hyp.kind);
  s.hyp_formula = hyp.formula_summary();
  s.hyp_bic = hyp.bic;
  s.hyp_rolling_mse = hyp.rolling_mse;
  s.hyp_falsification_streak = hyp.falsification_streak;
  s.hyp_revisions = hyp.revisions_count;
  s.hyp_inadequacy_triggered = hyp.inadequacy_triggered;
  const auto& mp = agent.math_proc();
  s.math_macro_count = mp.macro_library().size();
  s.math_learned_op_count = mp.learned_operators().size();

  // Controller & topology
  const auto& ctrl = agent.controller();
  s.ctrl_last_td_error = ctrl.last_td_error();
  s.ctrl_channel_dim = ctrl.channel_dim();
  s.ctrl_initial_channel_dim = ctrl.initial_channel_dim();
  s.ctrl_expanded_channels = ctrl.expanded_channel_count();
  s.ctrl_pruned_channels = ctrl.channel_prunes();
  s.ctrl_strategy_count = ctrl.strategy_library().size();
  s.ctrl_strategy_crystallizations = ctrl.strategy_crystallizations();
  s.ctrl_strategy_prunes = ctrl.strategy_prunes();

  const auto& cg = agent.cognitive_graph();
  s.topo_hub_count = cg.hub_count();
  s.topo_operator_count = cg.operator_count();
  s.topo_edge_count = cg.active_edge_count();
  s.topo_spawn_events = cg.spawn_events();
  s.topo_prune_events = cg.prune_events();

  // Objectives & mechanisms
  const auto& lo = agent.last_objective();
  s.last_objective_kind = obj_kind_name(lo.kind);
  s.last_objective_urgency = lo.urgency;
  s.last_objective_lp = lo.learning_progress;
  const auto& dobjs = agent.dynamic_objectives();
  s.dynamic_objective_count = dobjs.size();
  for (const auto& d : dobjs) {
    if (d.resolved) ++s.dynamic_objective_resolved;
  }
  const auto& mrecs = agent.agent_mechanism_records();
  s.agent_mechanism_count = mrecs.size();
  for (const auto& r : mrecs) {
    if (r.retained) ++s.agent_mechanism_retained;
  }

  s.snapshot_hash = compute_snapshot_hash(s);
  return s;
}

StateDiff CognitiveStateInspector::diff(const CognitiveStateSnapshot& a,
                                        const CognitiveStateSnapshot& b) {
  StateDiff d;
  d.before_step = a.step_count;
  d.after_step = b.step_count;
  d.before_hash = a.snapshot_hash;
  d.after_hash = b.snapshot_hash;

  diff_size(d.deltas, "step_count", a.step_count, b.step_count);
  diff_size(d.deltas, "rep_raw_dim", a.rep_raw_dim, b.rep_raw_dim);
  diff_size(d.deltas, "rep_active_dim", a.rep_active_dim, b.rep_active_dim);
  diff_size(d.deltas, "rep_growth_events", a.rep_growth_events, b.rep_growth_events);
  diff_size(d.deltas, "rep_prune_events", a.rep_prune_events, b.rep_prune_events);
  diff_size(d.deltas, "rep_input_expansions", a.rep_input_expansions, b.rep_input_expansions);
  diff_double(d.deltas, "rep_recon_error_ema", a.rep_recon_error_ema, b.rep_recon_error_ema);
  diff_double(d.deltas, "rep_aliasing_ema", a.rep_aliasing_ema, b.rep_aliasing_ema);
  diff_size(d.deltas, "wm_occupied", a.wm_occupied, b.wm_occupied);
  diff_double(d.deltas, "wm_salience_sum", a.wm_salience_sum, b.wm_salience_sum);
  diff_double(d.deltas, "wm_salience_max", a.wm_salience_max, b.wm_salience_max);
  diff_size(d.deltas, "dam_episodic_count", a.dam_episodic_count, b.dam_episodic_count);
  diff_size(d.deltas, "concept_count", a.concept_count, b.concept_count);
  diff_size(d.deltas, "procedural_skill_count", a.procedural_skill_count, b.procedural_skill_count);
  diff_size(d.deltas, "pc_neurogenesis_events", a.pc_neurogenesis_events, b.pc_neurogenesis_events);
  diff_double(d.deltas, "pc_last_free_energy", a.pc_last_free_energy, b.pc_last_free_energy);
  diff_double(d.deltas, "pc_free_energy_ema", a.pc_free_energy_ema, b.pc_free_energy_ema);
  diff_double(d.deltas, "pc_state_l2", a.pc_state_l2, b.pc_state_l2);
  diff_double(d.deltas, "pc_error_l2", a.pc_error_l2, b.pc_error_l2);
  diff_double(d.deltas, "cfc_hidden_l2", a.cfc_hidden_l2, b.cfc_hidden_l2);
  diff_double(d.deltas, "eprop_firing_rate_last", a.eprop_firing_rate_last, b.eprop_firing_rate_last);
  diff_double(d.deltas, "eprop_firing_rate_ema", a.eprop_firing_rate_ema, b.eprop_firing_rate_ema);
  diff_size(d.deltas, "eprop_active_synapses", a.eprop_active_synapses, b.eprop_active_synapses);
  diff_size(d.deltas, "eprop_total_pruned", a.eprop_total_pruned, b.eprop_total_pruned);
  diff_size(d.deltas, "eprop_total_rewired", a.eprop_total_rewired, b.eprop_total_rewired);
  diff_size(d.deltas, "wm_graph_nodes", a.wm_graph_nodes, b.wm_graph_nodes);
  diff_size(d.deltas, "wm_graph_edges", a.wm_graph_edges, b.wm_graph_edges);
  diff_bool(d.deltas, "wm_has_hazards", a.wm_has_hazards, b.wm_has_hazards);
  diff_double(d.deltas, "wm_reward_mean", a.wm_reward_mean, b.wm_reward_mean);
  diff_double(d.deltas, "wm_reward_std", a.wm_reward_std, b.wm_reward_std);
  diff_double(d.deltas, "wm_reward_mse", a.wm_reward_mse, b.wm_reward_mse);
  diff_double(d.deltas, "wm_latent_l2", a.wm_latent_l2, b.wm_latent_l2);
  diff_size(d.deltas, "vsa_vocab_size", a.vsa_vocab_size, b.vsa_vocab_size);
  diff_str(d.deltas, "hyp_kind", a.hyp_kind, b.hyp_kind);
  diff_str(d.deltas, "hyp_formula", a.hyp_formula, b.hyp_formula);
  diff_double(d.deltas, "hyp_bic", a.hyp_bic, b.hyp_bic);
  diff_double(d.deltas, "hyp_rolling_mse", a.hyp_rolling_mse, b.hyp_rolling_mse);
  diff_size(d.deltas, "hyp_falsification_streak", a.hyp_falsification_streak, b.hyp_falsification_streak);
  diff_size(d.deltas, "hyp_revisions", a.hyp_revisions, b.hyp_revisions);
  diff_bool(d.deltas, "hyp_inadequacy_triggered", a.hyp_inadequacy_triggered, b.hyp_inadequacy_triggered);
  diff_size(d.deltas, "math_macro_count", a.math_macro_count, b.math_macro_count);
  diff_size(d.deltas, "math_learned_op_count", a.math_learned_op_count, b.math_learned_op_count);
  diff_double(d.deltas, "ctrl_last_td_error", a.ctrl_last_td_error, b.ctrl_last_td_error);
  diff_size(d.deltas, "ctrl_channel_dim", a.ctrl_channel_dim, b.ctrl_channel_dim);
  diff_size(d.deltas, "ctrl_expanded_channels", a.ctrl_expanded_channels, b.ctrl_expanded_channels);
  diff_size(d.deltas, "ctrl_pruned_channels", a.ctrl_pruned_channels, b.ctrl_pruned_channels);
  diff_size(d.deltas, "ctrl_strategy_count", a.ctrl_strategy_count, b.ctrl_strategy_count);
  diff_size(d.deltas, "ctrl_strategy_crystallizations", a.ctrl_strategy_crystallizations, b.ctrl_strategy_crystallizations);
  diff_size(d.deltas, "ctrl_strategy_prunes", a.ctrl_strategy_prunes, b.ctrl_strategy_prunes);
  diff_size(d.deltas, "topo_hub_count", a.topo_hub_count, b.topo_hub_count);
  diff_size(d.deltas, "topo_operator_count", a.topo_operator_count, b.topo_operator_count);
  diff_size(d.deltas, "topo_edge_count", a.topo_edge_count, b.topo_edge_count);
  diff_size(d.deltas, "topo_spawn_events", a.topo_spawn_events, b.topo_spawn_events);
  diff_size(d.deltas, "topo_prune_events", a.topo_prune_events, b.topo_prune_events);
  diff_str(d.deltas, "last_objective_kind", a.last_objective_kind, b.last_objective_kind);
  diff_double(d.deltas, "last_objective_urgency", a.last_objective_urgency, b.last_objective_urgency);
  diff_double(d.deltas, "last_objective_lp", a.last_objective_lp, b.last_objective_lp);
  diff_size(d.deltas, "dynamic_objective_count", a.dynamic_objective_count, b.dynamic_objective_count);
  diff_size(d.deltas, "dynamic_objective_resolved", a.dynamic_objective_resolved, b.dynamic_objective_resolved);
  diff_size(d.deltas, "agent_mechanism_count", a.agent_mechanism_count, b.agent_mechanism_count);
  diff_size(d.deltas, "agent_mechanism_retained", a.agent_mechanism_retained, b.agent_mechanism_retained);
  return d;
}

std::string CognitiveStateInspector::snapshot_to_json(const CognitiveStateSnapshot& s) {
  std::ostringstream oss;
  oss << "{\"logical_seq\":" << s.logical_seq
      << ",\"step_count\":" << s.step_count
      << ",\"snapshot_hash\":\"" << s.snapshot_hash << "\""
      << ",\"rep_active_dim\":" << s.rep_active_dim
      << ",\"rep_raw_dim\":" << s.rep_raw_dim
      << ",\"rep_recon_error_ema\":" << fmt_num(s.rep_recon_error_ema)
      << ",\"wm_occupied\":" << s.wm_occupied
      << ",\"wm_capacity\":" << s.wm_capacity
      << ",\"dam_episodic_count\":" << s.dam_episodic_count
      << ",\"concept_count\":" << s.concept_count
      << ",\"pc_free_energy_ema\":" << fmt_num(s.pc_free_energy_ema)
      << ",\"cfc_hidden_l2\":" << fmt_num(s.cfc_hidden_l2)
      << ",\"eprop_firing_rate_ema\":" << fmt_num(s.eprop_firing_rate_ema)
      << ",\"eprop_active_synapses\":" << s.eprop_active_synapses
      << ",\"wm_graph_nodes\":" << s.wm_graph_nodes
      << ",\"wm_graph_edges\":" << s.wm_graph_edges
      << ",\"vsa_vocab_size\":" << s.vsa_vocab_size
      << ",\"hyp_kind\":\"" << DiagnosticSession::json_escape(s.hyp_kind) << "\""
      << ",\"hyp_formula\":\"" << DiagnosticSession::json_escape(s.hyp_formula) << "\""
      << ",\"hyp_rolling_mse\":" << fmt_num(s.hyp_rolling_mse)
      << ",\"ctrl_last_td_error\":" << fmt_num(s.ctrl_last_td_error)
      << ",\"ctrl_channel_dim\":" << s.ctrl_channel_dim
      << ",\"ctrl_strategy_count\":" << s.ctrl_strategy_count
      << ",\"topo_operator_count\":" << s.topo_operator_count
      << ",\"topo_edge_count\":" << s.topo_edge_count
      << ",\"last_objective_kind\":\"" << DiagnosticSession::json_escape(s.last_objective_kind) << "\""
      << ",\"dynamic_objective_count\":" << s.dynamic_objective_count
      << ",\"agent_mechanism_count\":" << s.agent_mechanism_count << "}";
  return oss.str();
}

std::string CognitiveStateInspector::diff_to_json(const StateDiff& d) {
  std::ostringstream oss;
  oss << "{\"before_step\":" << d.before_step
      << ",\"after_step\":" << d.after_step
      << ",\"before_hash\":\"" << d.before_hash << "\""
      << ",\"after_hash\":\"" << d.after_hash << "\""
      << ",\"changed_count\":" << d.deltas.size()
      << ",\"deltas\":[";
  for (std::size_t i = 0; i < d.deltas.size(); ++i) {
    if (i > 0) oss << ',';
    const auto& f = d.deltas[i];
    oss << "{\"field\":\"" << DiagnosticSession::json_escape(f.field) << "\""
        << ",\"before\":\"" << DiagnosticSession::json_escape(f.before_value) << "\""
        << ",\"after\":\"" << DiagnosticSession::json_escape(f.after_value) << "\"";
    if (f.is_numeric) {
      oss << ",\"delta\":" << fmt_num(f.numeric_delta);
    }
    oss << "}";
  }
  oss << "]}";
  return oss.str();
}

}  // namespace redqueen::diag
