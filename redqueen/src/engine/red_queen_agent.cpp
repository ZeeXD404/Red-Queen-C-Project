#include "redqueen/engine/red_queen_agent.hpp"

#include "redqueen/core/profiler.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace redqueen::engine {

namespace {

inline std::size_t base_raw_rep_dim(const RedQueenConfig& cfg) {
  return 2 * cfg.obs_dim + cfg.target_dim + 10;
}

neural::PredictiveCodingConfig make_pc_cfg(const RedQueenConfig& cfg) {
  neural::PredictiveCodingConfig p;
  p.layer_dims = {cfg.target_dim, cfg.pc_hidden_dim, cfg.obs_dim};
  p.inference_steps = 25;
  p.inference_lr = 0.2;
  p.seed = cfg.seed + 1;
  return p;
}

neural::ContinuousCellConfig make_cfc_cfg(const RedQueenConfig& cfg) {
  neural::ContinuousCellConfig c;
  c.input_dim = cfg.obs_dim;
  c.hidden_dim = cfg.latent_dim;
  c.output_dim = cfg.target_dim;
  c.mode = neural::ContinuousCellMode::ClosedFormCfC;
  c.seed = cfg.seed + 2;
  return c;
}

neural::EpropConfig make_eprop_cfg(const RedQueenConfig& cfg) {
  neural::EpropConfig e;
  e.input_dim = cfg.obs_dim;
  e.hidden_dim = cfg.spike_hidden_dim;
  e.output_dim = cfg.target_dim;
  e.seed = cfg.seed + 3;
  return e;
}

memory::DamConfig make_dam_cfg(const RedQueenConfig& cfg) {
  memory::DamConfig d;
  d.key_dim = cfg.obs_dim;
  d.value_dim = cfg.target_dim;
  d.max_patterns = cfg.budget.max_episodic_patterns;
  d.poly_power = 6;
  return d;
}

simulation::WorldModelConfig make_wm_cfg(const RedQueenConfig& cfg) {
  simulation::WorldModelConfig w;
  w.obs_dim = cfg.obs_dim;
  w.action_dim = cfg.action_dim;
  w.det_dim = cfg.wm_det_dim;
  w.stoch_dim = cfg.wm_stoch_dim;
  w.kl_beta = 0.02;
  w.seed = cfg.seed + 4;
  return w;
}

control::AdaptiveRepConfig make_rep_cfg(const RedQueenConfig& cfg) {
  control::AdaptiveRepConfig r;
  r.raw_dim = base_raw_rep_dim(cfg);
  r.init_dim = std::clamp(cfg.meta_init_rep_dim, std::size_t{2}, cfg.meta_max_rep_dim);
  r.min_dim = 2;
  r.max_dim = std::max(cfg.meta_max_rep_dim, std::size_t{8});
  r.growth_residual_thresh = 0.22;
  r.prune_var_thresh = 4e-4;
  r.seed = cfg.seed + 15;
  return r;
}

control::DynamicTopologyConfig make_topo_cfg(const RedQueenConfig& cfg) {
  control::DynamicTopologyConfig t;
  t.num_hubs = 6;
  t.init_operators = 2;
  t.max_operators = std::max<std::size_t>(2, cfg.meta_max_operators);
  t.min_operators = 1;
  t.edge_prune_thresh = 0.015;
  t.seed = cfg.seed + 99;
  return t;
}

control::ControllerConfig make_ctrl_cfg(const RedQueenConfig& cfg) {
  control::ControllerConfig c;
  // Reserve 6 dedicated thalamic/hub afferent slots above max cortical latent dims
  c.state_feature_dim = std::max(cfg.meta_max_rep_dim, std::size_t{8}) + 6;
  c.hidden_dim = 32;
  c.num_actions = 7;
  c.continuous_gain_dim = control::kNumCognitiveGains;
  c.max_strategies = cfg.budget.max_strategies;
  c.lr_actor = 0.08;
  c.lr_critic = 0.12;
  c.gamma = 0.85;
  c.trace_lambda = 0.30;
  c.seed = cfg.seed + 5;
  return c;
}

reasoning::HypothesisEngineConfig make_hyp_cfg(const RedQueenConfig& cfg) {
  reasoning::HypothesisEngineConfig h;
  h.obs_dim = cfg.obs_dim;
  h.target_dim = cfg.target_dim;
  h.seed = cfg.seed + 630ULL;
  return h;
}

math::Matrix make_vsa_proj(const RedQueenConfig& cfg) {
  math::DeterministicRng rng(cfg.seed + 99);
  math::Matrix proj(cfg.vsa_dim, cfg.obs_dim);
  for (std::size_t r = 0; r < cfg.vsa_dim; ++r) {
    double* row = proj.row_ptr(r);
    for (std::size_t c = 0; c < cfg.obs_dim; ++c) {
      row[c] = rng.normal(0.0, 1.0);
    }
  }
  return proj;
}

double sq_dist(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

math::Vector strategy_to_gains(CognitiveStrategy s) {
  math::Vector g(control::kNumCognitiveGains, 0.0);
  if (s == CognitiveStrategy::FastAssociativeRecall) {
    g[0] = 0.95; g[1] = 0.05; g[2] = 0.0; g[3] = 0.0; g[4] = 0.0; g[5] = 0.0;
  } else if (s == CognitiveStrategy::PredictiveInference) {
    g[0] = 0.10; g[1] = 0.90; g[2] = 0.0; g[3] = 0.05; g[4] = 0.45; g[5] = 0.10;
  } else if (s == CognitiveStrategy::DeliberateSimulation) {
    g[0] = 0.10; g[1] = 0.70; g[2] = 0.95; g[3] = 0.05; g[4] = 0.35; g[5] = 0.40;
  } else {
    g[0] = 0.05; g[1] = 0.75; g[2] = 0.10; g[3] = 0.95; g[4] = 0.55; g[5] = 0.35;
  }
  return g;
}

CognitiveStrategy gains_to_dominant_summary(const math::Vector& g) {
  if (g.size() < 4) return CognitiveStrategy::PredictiveInference;
  if (g[3] > 0.55 && g[3] >= g[2] && g[3] >= g[0]) return CognitiveStrategy::HypothesisRevision;
  if (g[2] > 0.55 && g[2] >= g[0]) return CognitiveStrategy::DeliberateSimulation;
  if (g[0] > 0.55 && g[0] > g[1] + 0.05) return CognitiveStrategy::FastAssociativeRecall;
  return CognitiveStrategy::PredictiveInference;
}

struct LocalStepTelemetry {
  std::uint64_t step_count = 0;
  std::size_t rep_active_dim = 0;
  std::size_t wm_occupied = 0;
  std::size_t dam_episodic_count = 0;
  std::size_t concept_count = 0;
  std::size_t hyp_revisions = 0;
  std::string hyp_formula;
  std::size_t ctrl_strategy_count = 0;
  std::size_t topo_operator_count = 0;
  std::size_t dynamic_objective_count = 0;
  double pc_free_energy_ema = 0.0;
};

LocalStepTelemetry capture_local_telemetry(const RedQueenAgent& ag) {
  LocalStepTelemetry t;
  t.step_count = ag.step_count();
  t.rep_active_dim = ag.representation().active_dim();
  for (std::size_t i = 0; i < ag.working_memory().capacity(); ++i) {
    if (ag.working_memory().read_slot(i).occupied) ++t.wm_occupied;
  }
  t.dam_episodic_count = ag.ltm().hippocampus().episodic_count();
  t.concept_count = ag.discovered_concepts().size();
  t.hyp_revisions = ag.active_hypothesis().revisions_count;
  t.hyp_formula = ag.active_hypothesis().formula_summary();
  t.ctrl_strategy_count = ag.controller().strategy_library().size();
  t.topo_operator_count = ag.cognitive_graph().operator_count();
  t.dynamic_objective_count = ag.dynamic_objectives().size();
  t.pc_free_energy_ema = ag.predictive_net().free_energy_ema();
  return t;
}

std::string build_local_step_delta_json(const LocalStepTelemetry& a, const LocalStepTelemetry& b) {
  std::ostringstream oss;
  std::size_t changed = 0;
  oss << "{\"before_step\":" << a.step_count
      << ",\"after_step\":" << b.step_count
      << ",\"deltas\":[";
  auto add_u64 = [&](const char* name, std::size_t va, std::size_t vb) {
    if (va == vb) return;
    if (changed++ > 0) oss << ',';
    oss << "{\"field\":\"" << name << "\",\"before\":\"" << va << "\",\"after\":\"" << vb
        << "\",\"delta\":" << (static_cast<double>(vb) - static_cast<double>(va)) << "}";
  };
  auto add_dbl = [&](const char* name, double va, double vb) {
    if (va == vb) return;
    if (changed++ > 0) oss << ',';
    oss << "{\"field\":\"" << name << "\",\"before\":\"" << va << "\",\"after\":\"" << vb
        << "\",\"delta\":" << (vb - va) << "}";
  };
  auto add_str = [&](const char* name, const std::string& va, const std::string& vb) {
    if (va == vb) return;
    if (changed++ > 0) oss << ',';
    oss << "{\"field\":\"" << name << "\",\"before\":\"" << diag::DiagnosticSession::json_escape(va)
        << "\",\"after\":\"" << diag::DiagnosticSession::json_escape(vb) << "\"}";
  };
  add_u64("step_count", a.step_count, b.step_count);
  add_u64("rep_active_dim", a.rep_active_dim, b.rep_active_dim);
  add_u64("wm_occupied", a.wm_occupied, b.wm_occupied);
  add_u64("dam_episodic_count", a.dam_episodic_count, b.dam_episodic_count);
  add_u64("concept_count", a.concept_count, b.concept_count);
  add_u64("hyp_revisions", a.hyp_revisions, b.hyp_revisions);
  add_str("hyp_formula", a.hyp_formula, b.hyp_formula);
  add_u64("ctrl_strategy_count", a.ctrl_strategy_count, b.ctrl_strategy_count);
  add_u64("topo_operator_count", a.topo_operator_count, b.topo_operator_count);
  add_u64("dynamic_objective_count", a.dynamic_objective_count, b.dynamic_objective_count);
  add_dbl("pc_free_energy_ema", a.pc_free_energy_ema, b.pc_free_energy_ema);
  oss << "],\"changed_count\":" << changed << "}";
  return oss.str();
}

}  // namespace

double ActiveHypothesis::eval_scalar(double x) const noexcept {
  if (kind == HypothesisKind::PolynomialLaw) {
    return poly.eval(x);
  }
  if (kind == HypothesisKind::SymbolicExpression) {
    return symbolic.eval(x);
  }
  return 0.0;
}

double ActiveHypothesis::eval_obs(
    const math::Vector& obs,
    const std::vector<reasoning::MathProcessor::SymbolicTerm>* macro_lib,
    const std::vector<reasoning::MathProcessor::LearnedOperatorPrimitive>* learned_ops) const noexcept {
  if (kind == HypothesisKind::PolynomialLaw) {
    return poly.eval(obs.empty() ? 0.0 : obs[0]);
  }
  if (kind == HypothesisKind::SymbolicExpression) {
    return symbolic.eval_mv(obs, macro_lib, learned_ops);
  }
  return 0.0;
}

std::string ActiveHypothesis::formula_summary() const {
  if (kind == HypothesisKind::PolynomialLaw) {
    return "poly_deg_" + std::to_string(poly.degree);
  }
  if (kind == HypothesisKind::SymbolicExpression) {
    return symbolic.to_string();
  }
  return "neural";
}

RedQueenAgent::RedQueenAgent(const RedQueenConfig& cfg)
    : cfg_(cfg),
      pc_net_(make_pc_cfg(cfg)),
      cfc_core_(make_cfc_cfg(cfg)),
      eprop_core_(make_eprop_cfg(cfg)),
      working_memory_(cfg.wm_slots, cfg.wm_dim),
      cls_(make_dam_cfg(cfg), make_pc_cfg(cfg), cfg.seed + 6),
      vsa_(reasoning::VsaConfig{cfg.vsa_dim, cfg.seed + 7}),
      world_model_(make_wm_cfg(cfg)),
      rep_encoder_(make_rep_cfg(cfg)),
      cognitive_graph_(make_topo_cfg(cfg)),
      controller_(make_ctrl_cfg(cfg)),
      self_eval_(0.12, 2.2),
      vsa_kb_(cfg.vsa_dim, 0.0),
      vsa_nonfact_kb_(cfg.vsa_dim, 0.0),
      vsa_facts_raw_(cfg.vsa_dim, 0.0),
      vsa_proj_(make_vsa_proj(cfg)),
      prev_obs_(cfg.obs_dim, 0.0),
      prev_spike_pred_(cfg.target_dim, 0.0),
      prev_cfc_pred_(cfg.target_dim, 0.0),
      prev_meta_feat_(make_ctrl_cfg(cfg).state_feature_dim, 0.0),
      prev_meta_gains_(control::kNumCognitiveGains, 0.5),
      obs_min_(cfg.obs_dim, 0.0),
      obs_max_(cfg.obs_dim, 0.0),
      obs_mean_(cfg.obs_dim, 0.0),
      obs_m2_(cfg.obs_dim, 0.0),
      active_subgoal_(cfg.obs_dim, 0.0),
      prev_err_(cfg.target_dim, 0.0),
      max_auto_raw_expansions_(cfg.meta_max_auto_raw_expansions),
      cl_bank_(cfg.continual),
      cl_rng_(cfg.seed + 131ULL),
      hyp_engine_(make_hyp_cfg(cfg)) {
  if (cfg_.continual.enable_synaptic_stabilization) {
    pc_net_.set_ewc_lambda(cfg_.continual.ewc_lambda_pc);
    cfc_core_.set_ewc_lambda(cfg_.continual.ewc_lambda_cfc);
    eprop_core_.set_ewc_lambda(cfg_.continual.ewc_lambda_eprop);
    world_model_.set_ewc_lambda(cfg_.continual.ewc_lambda_wm);
  }
  if (cfg_.enable_mkb_cognitive_coupling) {
    ensure_mkb_schemas_initialized();
  }
}

void RedQueenAgent::ensure_mkb_schemas_initialized() {
  if (mkb_schemas_initialized_) return;
  mkb_schemas_initialized_ = true;

  mkb::BinaryRelationType rt_trans;
  rt_trans.is_transitive = false;
  rt_trans.is_antisymmetric = false;
  mkb_rel_transits_to_ = mkb_store_.register_relation_type(rt_trans).value;
  mkb_rel_name_map_[mkb::MkbConceptStore::hash_symbol_key("TRANSITS_TO")] = mkb_rel_transits_to_;
  (void)mkb_lexical_decoder_.bind_lexical_form(mkb_rel_transits_to_, "TRANSITS_TO", "en", 1.0, true);

  mkb::BinaryRelationType rt_attr;
  rt_attr.is_transitive = false;
  rt_attr.is_antisymmetric = true;
  mkb_rel_has_attr_ = mkb_store_.register_relation_type(rt_attr).value;
  mkb_rel_name_map_[mkb::MkbConceptStore::hash_symbol_key("HAS_ATTRIBUTE")] = mkb_rel_has_attr_;
  (void)mkb_lexical_decoder_.bind_lexical_form(mkb_rel_has_attr_, "HAS_ATTRIBUTE", "en", 1.0, true);

  mkb::BinaryRelationType rt_isa;
  rt_isa.is_transitive = true;
  rt_isa.is_antisymmetric = true;
  mkb_rel_is_a_ = mkb_store_.register_relation_type(rt_isa).value;
  mkb_rel_name_map_[mkb::MkbConceptStore::hash_symbol_key("IS_A")] = mkb_rel_is_a_;
  (void)mkb_lexical_decoder_.bind_lexical_form(mkb_rel_is_a_, "IS_A", "en", 1.0, true);

  mkb_attr_consolidated_stability_ =
      mkb_store_.register_attribute_schema(mkb::AttributeValueKind::Boolean, true, -1, 0).value;
  (void)mkb_lexical_decoder_.bind_lexical_form(
      mkb_attr_consolidated_stability_, "consolidated_stability", "en", 1.0, true);
}

void RedQueenAgent::reset_temporal_state() {
  cfc_core_.reset_state();
  eprop_core_.reset_state();
  world_model_.reset_state();
  controller_.reset_traces();
  has_prev_meta_ = false;
  prev_utility_ = 0.0;
  has_prev_concept_ = false;
  has_prev_obs_ = false;
  has_prev_goal_dist_ = false;
  has_prev_subgoal_dist_ = false;
  obj_signal_hist_.clear();
}

void RedQueenAgent::reset_hypothesis_state() {
  active_hyp_ = ActiveHypothesis{};
  hyp_obs_.clear();
  hyp_ys_.clear();
  hyp_err_ema_ = 0.01;
  collecting_post_falsification_ = false;
  steps_since_hyp_rev_ = 100;
  hyp_bank_.clear();
  active_hyp_scope_idx_ = 0;
  next_hyp_scope_id_ = 0;
  active_hyp_in_scope_ = true;
}

void RedQueenAgent::reset_subgoal_state() {
  active_subgoal_.zero();
  has_active_subgoal_ = false;
  active_subgoal_is_switch_ = false;
  prev_subgoal_obs_.zero();
  has_prev_subgoal_obs_ = false;
  planned_waypoints_.clear();
  planned_waypoint_is_switch_.clear();
  waypoint_cursor_ = 0;
  stalled_subgoals_.clear();
  has_prev_goal_dist_ = false;
  goal_stagnation_steps_ = 0;
  prev_subgoal_dist_ = 0.0;
  has_prev_subgoal_dist_ = false;
  subgoal_stagnation_steps_ = 0;
  subgoal_active_steps_ = 0;
  subgoal_replans_ = 0;
}

math::Vector RedQueenAgent::project_vector_to_vsa(const math::Vector& v) const {
  if (v.size() != cfg_.obs_dim) {
    RQ_DIAG_ERROR(diag_, diag::ErrorCategory::DimensionMismatch, diag::Subsystem::Reasoning,
                  "v.size() == " + std::to_string(cfg_.obs_dim),
                  "v.size() == " + std::to_string(v.size()),
                  "{\"fn\":\"project_vector_to_vsa\"}",
                  std::vector<std::string>{"Caller passed vector with wrong observation dimension"});
    throw std::invalid_argument("RedQueenAgent::project_vector_to_vsa dimension mismatch");
  }
  math::Vector out(cfg_.vsa_dim, 0.0);
  math::gemv(1.0, vsa_proj_, v.span(), 0.0, out.span());
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(cfg_.vsa_dim));
  for (std::size_t i = 0; i < cfg_.vsa_dim; ++i) {
    out[i] = (out[i] >= 0.0) ? inv_sqrt_d : -inv_sqrt_d;
  }
  return out;
}

void RedQueenAgent::merge_or_prune_concepts() {
  if (concepts_.size() < 2) {
    return;
  }
  // 1) Merge nearly redundant prototypes
  for (std::size_t i = 0; i < concepts_.size(); ++i) {
    for (std::size_t j = i + 1; j < concepts_.size();) {
      const double per_dim_sq = sq_dist(concepts_[i].obs_centroid, concepts_[j].obs_centroid) /
                                static_cast<double>(std::max<std::size_t>(1, cfg_.obs_dim));
      if (per_dim_sq < 0.04) {
        const double w_tot = static_cast<double>(concepts_[i].activation_count + concepts_[j].activation_count);
        const double wi = static_cast<double>(concepts_[i].activation_count) / std::max(1.0, w_tot);
        const double wj = 1.0 - wi;
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          concepts_[i].obs_centroid[d] = wi * concepts_[i].obs_centroid[d] + wj * concepts_[j].obs_centroid[d];
        }
        for (std::size_t d = 0; d < cfg_.latent_dim; ++d) {
          concepts_[i].latent_centroid[d] =
              wi * concepts_[i].latent_centroid[d] + wj * concepts_[j].latent_centroid[d];
        }
        concepts_[i].activation_count += concepts_[j].activation_count;
        concepts_[i].transition_novelty =
            std::max(concepts_[i].transition_novelty, concepts_[j].transition_novelty);
        concepts_[i].last_active_step = std::max(concepts_[i].last_active_step, concepts_[j].last_active_step);
        const std::string dead_sym = concepts_[j].symbol_name;
        if (cfg_.enable_mkb_cognitive_coupling) {
          const auto* keep_mkb = mkb_store_.find_by_prototype(concepts_[i].id);
          const auto* drop_mkb = mkb_store_.find_by_prototype(concepts_[j].id);
          if (keep_mkb && drop_mkb) {
            (void)mkb_store_.merge_concepts(keep_mkb->concept_id, drop_mkb->concept_id, step_count_, true);
            std::vector<double> obs_v(concepts_[i].obs_centroid.data(),
                                      concepts_[i].obs_centroid.data() + concepts_[i].obs_centroid.size());
            std::vector<double> lat_v(concepts_[i].latent_centroid.data(),
                                      concepts_[i].latent_centroid.data() + concepts_[i].latent_centroid.size());
            std::vector<double> tgt_v(concepts_[i].expected_target.data(),
                                      concepts_[i].expected_target.data() + concepts_[i].expected_target.size());
            (void)mkb_store_.update_prototype_state(
                keep_mkb->concept_id, obs_v, lat_v, tgt_v, concepts_[i].radius_ema,
                concepts_[i].activation_count, step_count_);
          }
        }
        if (has_prev_concept_) {
          if (prev_concept_id_ == j) {
            prev_concept_id_ = i;
          } else if (j < prev_concept_id_) {
            --prev_concept_id_;
          }
        }
        concepts_.erase(concepts_.begin() + static_cast<std::ptrdiff_t>(j));
        if (vsa_fact_sym_refs_.find(dead_sym) == vsa_fact_sym_refs_.end() &&
            vsa_pinned_syms_.find(dead_sym) == vsa_pinned_syms_.end() &&
            symbol_effects_.find(dead_sym) == symbol_effects_.end()) {
          vsa_.erase_symbol(dead_sym);
        }
      } else {
        ++j;
      }
    }
  }
  // 2) Evict lowest-utility stale prototype only when hitting configurable CognitiveBudget ceiling
  while (concepts_.size() > cfg_.budget.max_concept_prototypes) {
    std::size_t worst_idx = 0;
    double worst_score = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < concepts_.size(); ++i) {
      const double age = static_cast<double>(step_count_ - concepts_[i].last_active_step);
      const double score = static_cast<double>(concepts_[i].activation_count) +
                           15.0 * concepts_[i].transition_novelty - 0.02 * age;
      if (score < worst_score) {
        worst_score = score;
        worst_idx = i;
      }
    }
    const std::string dead_sym = concepts_[worst_idx].symbol_name;
    if (cfg_.enable_mkb_cognitive_coupling) {
      if (const auto* drop_mkb = mkb_store_.find_by_prototype(concepts_[worst_idx].id)) {
        (void)mkb_store_.deprecate_concept(drop_mkb->concept_id, step_count_);
      }
    }
    if (has_prev_concept_) {
      if (prev_concept_id_ == worst_idx) {
        has_prev_concept_ = false;
      } else if (worst_idx < prev_concept_id_) {
        --prev_concept_id_;
      }
    }
    concepts_.erase(concepts_.begin() + static_cast<std::ptrdiff_t>(worst_idx));
    if (vsa_fact_sym_refs_.find(dead_sym) == vsa_fact_sym_refs_.end() &&
        vsa_pinned_syms_.find(dead_sym) == vsa_pinned_syms_.end() &&
        symbol_effects_.find(dead_sym) == symbol_effects_.end()) {
      vsa_.erase_symbol(dead_sym);
    }
  }
  if (cfg_.enable_mkb_cognitive_coupling) {
    std::vector<mkb::BinaryConceptId> removed_cids;
    if (mkb_store_.compact_retired_concepts(16, &removed_cids) > 0) {
      for (mkb::BinaryConceptId rcid : removed_cids) {
        mkb_lexical_decoder_.unbind_target(rcid);
      }
    }
  }
}

std::size_t RedQueenAgent::match_or_form_concept(const math::Vector& obs,
                                                 const math::Vector& latent,
                                                 const math::Vector* target_opt,
                                                 double resonance_threshold, bool allow_mint,
                                                 double novelty_signal,
                                                 double& out_sim, bool& out_minted,
                                                 bool& out_vsa_bound,
                                                 bool allow_wm_write) {
  out_sim = 0.0;
  out_minted = false;
  out_vsa_bound = false;

  std::size_t best_pos = 0;
  double best_sim = -1.0;

  for (std::size_t i = 0; i < concepts_.size(); ++i) {
    const double cos_obs =
        std::max(0.0, math::cosine_similarity(obs.span(), concepts_[i].obs_centroid.span()));
    const double per_dim_sq = sq_dist(obs, concepts_[i].obs_centroid) /
                              static_cast<double>(std::max<std::size_t>(1, cfg_.obs_dim));
    const double bw = std::clamp(concepts_[i].radius_ema, 0.12, 1.25);
    const double rbf = std::exp(-per_dim_sq / bw);
    const double sim = 0.55 * rbf + 0.45 * cos_obs;
    if (sim > best_sim) {
      best_sim = sim;
      best_pos = i;
    }
  }

  auto has_unowned_mkb_match = [&](const std::vector<double>& obs_v, std::size_t self_pos) -> bool {
    if (obs_v.empty()) return false;
    const auto nn = mkb_store_.find_nearest_concept(obs_v, 0.92);
    const double max_l2 = 0.35 * std::sqrt(static_cast<double>(std::max<std::size_t>(1, obs_v.size())));
    if (!nn.found || !std::isfinite(nn.l2_dist) || nn.l2_dist > max_l2) return false;
    const auto* existing_mc = mkb_store_.find_concept(nn.concept_id);
    if (!existing_mc) return false;
    if (existing_mc->has_prototype_link) {
      for (std::size_t ci = 0; ci < concepts_.size(); ++ci) {
        if (ci != self_pos && concepts_[ci].id == existing_mc->prototype_id) {
          return false;
        }
      }
    }
    return true;
  };

  std::size_t active_pos = 0;
  if (!concepts_.empty() && best_sim >= resonance_threshold) {
    active_pos = best_pos;
    out_sim = best_sim;
    ConceptPrototype& cp = concepts_[active_pos];
    ++cp.activation_count;
    cp.last_active_step = step_count_;
    cp.transition_novelty = 0.75 * cp.transition_novelty + 0.25 * novelty_signal;
    const double per_dim_sq = sq_dist(obs, cp.obs_centroid) /
                              static_cast<double>(std::max<std::size_t>(1, cfg_.obs_dim));
    cp.radius_ema = 0.90 * cp.radius_ema + 0.10 * std::clamp(per_dim_sq * 1.6 + 0.18, 0.12, 1.2);
    const double alpha = std::clamp(1.0 / static_cast<double>(cp.activation_count), 0.05, 0.25);
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      cp.obs_centroid[d] += alpha * (obs[d] - cp.obs_centroid[d]);
    }
    for (std::size_t d = 0; d < cfg_.latent_dim; ++d) {
      cp.latent_centroid[d] += alpha * (latent[d] - cp.latent_centroid[d]);
    }
    if (target_opt && target_opt->size() == cfg_.target_dim) {
      for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
        cp.expected_target[d] += alpha * ((*target_opt)[d] - cp.expected_target[d]);
      }
    }
    if (cfg_.enable_mkb_cognitive_coupling) {
      ensure_mkb_schemas_initialized();
      std::vector<double> obs_v(cp.obs_centroid.data(), cp.obs_centroid.data() + cp.obs_centroid.size());
      std::vector<double> lat_v(cp.latent_centroid.data(),
                                cp.latent_centroid.data() + cp.latent_centroid.size());
      std::vector<double> tgt_v(cp.expected_target.data(),
                                cp.expected_target.data() + cp.expected_target.size());
      if (const auto* mc = mkb_store_.find_by_prototype(cp.id)) {
        const std::vector<double> keep_tgt =
            (target_opt != nullptr || mc->expected_target.empty()) ? tgt_v : mc->expected_target;
        (void)mkb_store_.update_prototype_state(
            mc->concept_id, obs_v, lat_v, keep_tgt, cp.radius_ema, cp.activation_count, step_count_);
      } else if (!has_unowned_mkb_match(obs_v, active_pos)) {
        (void)mkb_store_.create_or_link_prototype(
            cp.id, mkb::MkbConceptStore::hash_symbol_key(cp.symbol_name), obs_v, lat_v, tgt_v,
            cp.radius_ema, step_count_, 0);
      }
    }
  } else if (allow_mint) {
    ConceptPrototype cp;
    cp.id = next_concept_id_++;
    cp.symbol_name = "CONCEPT_" + std::to_string(cp.id);
    cp.obs_centroid = obs;
    cp.latent_centroid = latent;
    cp.expected_target = (target_opt && target_opt->size() == cfg_.target_dim)
                             ? *target_opt
                             : math::Vector(cfg_.target_dim, 0.0);
    cp.radius_ema = 0.35;
    cp.transition_novelty = novelty_signal;
    cp.activation_count = 1;
    cp.last_active_step = step_count_;
    concepts_.push_back(std::move(cp));
    if (concepts_.size() > cfg_.budget.max_concept_prototypes) {
      merge_or_prune_concepts();
    }
    active_pos = concepts_.size() - 1;
    out_sim = 1.0;
    out_minted = true;

    if (cfg_.enable_mkb_cognitive_coupling) {
      ensure_mkb_schemas_initialized();
      const auto& minted_cp = concepts_[active_pos];
      std::vector<double> obs_v(minted_cp.obs_centroid.data(),
                                minted_cp.obs_centroid.data() + minted_cp.obs_centroid.size());
      std::vector<double> lat_v(minted_cp.latent_centroid.data(),
                                minted_cp.latent_centroid.data() + minted_cp.latent_centroid.size());
      std::vector<double> tgt_v(minted_cp.expected_target.data(),
                                minted_cp.expected_target.data() + minted_cp.expected_target.size());
      if (!has_unowned_mkb_match(obs_v, active_pos)) {
        auto mkb_res = mkb_store_.create_or_link_prototype(
            minted_cp.id, mkb::MkbConceptStore::hash_symbol_key(minted_cp.symbol_name), obs_v, lat_v,
            tgt_v, minted_cp.radius_ema, step_count_, 0);
        if (mkb_res.ok() && mkb_lexical_decoder_.is_enabled()) {
          (void)mkb_lexical_decoder_.bind_lexical_form(mkb_res.value, minted_cp.symbol_name, "und", 1.0,
                                                       false);
        }
      }
    }

    const math::Vector vsa_sig = project_vector_to_vsa(obs);
    const math::Vector bound =
        vsa_.bind(vsa_.symbol(concepts_[active_pos].symbol_name), vsa_.permute(vsa_sig, 1));
    add_vsa_nonfact_binding(bound, 1.0);
    out_vsa_bound = true;

    if (allow_wm_write) {
      math::Vector wm_vec(cfg_.wm_dim, 0.0);
      const std::size_t copy_n = std::min(cfg_.wm_dim, latent.size());
      for (std::size_t d = 0; d < copy_n; ++d) wm_vec[d] = latent[d];
      const std::size_t slot = working_memory_.select_eviction_slot();
      working_memory_.write_slot(slot, wm_vec, 1.0, 1.5, step_count_);
    }
  } else if (!concepts_.empty()) {
    active_pos = best_pos;
    out_sim = best_sim;
    concepts_[active_pos].last_active_step = step_count_;
  }

  if (!concepts_.empty() && has_prev_concept_ && prev_concept_id_ != active_pos &&
      prev_concept_id_ < concepts_.size() && active_pos < concepts_.size()) {
    const math::Vector tr = vsa_.encode_relation(
        concepts_[prev_concept_id_].symbol_name, "TRANSITS_TO", concepts_[active_pos].symbol_name);
    add_vsa_nonfact_binding(tr, 1.0);
    out_vsa_bound = true;
    if (cfg_.enable_mkb_cognitive_coupling) {
      ensure_mkb_schemas_initialized();
      const auto* src_mkb = mkb_store_.find_by_prototype(concepts_[prev_concept_id_].id);
      const auto* tgt_mkb = mkb_store_.find_by_prototype(concepts_[active_pos].id);
      if (src_mkb && tgt_mkb && mkb_rel_transits_to_ != mkb::kInvalidMkbId) {
        (void)mkb_store_.assert_relation(src_mkb->concept_id, mkb_rel_transits_to_,
                                         tgt_mkb->concept_id, 0.75, step_count_, 1);
        if ((step_count_ & 63ULL) == 0ULL && mkb_store_.relations().size() > 512) {
          (void)mkb_store_.cap_relations_by_type(mkb_rel_transits_to_, 256);
        }
      }
    }
  }
  if (!concepts_.empty()) {
    prev_concept_id_ = active_pos;
    has_prev_concept_ = true;
  }
  return active_pos;
}

void RedQueenAgent::expand_representation_channels(std::size_t extra_channels) {
  rep_encoder_.expand_input_channel(extra_channels);
}

LearningObjective RedQueenAgent::formulate_learning_objective(double pred_err, double recon_err,
                                                              double aliasing, double ep_unc,
                                                              double hyp_err) {
  err_fast_ema_ = 0.80 * err_fast_ema_ + 0.20 * pred_err;
  err_slow_ema_ = 0.96 * err_slow_ema_ + 0.04 * pred_err;
  const double progress = err_slow_ema_ - err_fast_ema_;
  lp_ema_ = 0.85 * lp_ema_ + 0.15 * progress;

  // Attribute empirical learning progress toward previously active objective
  const std::size_t prev_k = static_cast<std::size_t>(last_objective_.kind);
  if (prev_k < obj_lp_ema_.size()) {
    obj_lp_ema_[prev_k] = 0.88 * obj_lp_ema_[prev_k] + 0.12 * std::clamp(progress, -0.5, 0.5);
  }

  LearningObjective obj;
  obj.created_step = step_count_;
  obj.learning_progress = lp_ema_;
  obj.kind = LearningObjectiveKind::None;
  obj.urgency = 0.0;

  const double plateau_score =
      (err_slow_ema_ > 0.08 && std::abs(lp_ema_) < 0.03) ? (err_slow_ema_ * 1.4) : 0.0;
  const double alias_score = (aliasing > 0.25) ? aliasing : 0.0;
  const double nov_score = (std::tanh(ep_unc) > 0.45) ? std::tanh(ep_unc) : 0.0;
  const double hyp_score = (hyp_err > 0.22) ? hyp_err : 0.0;
  const double compress_score = (err_slow_ema_ < 0.04 && recon_err < 0.12 &&
                                 cognitive_graph_.operator_count() > 2 &&
                                 steps_since_topo_change_ >= 40)
                                    ? 0.45
                                    : 0.0;
  const double red_score = (pred_err > 0.10) ? pred_err : 0.0;

  struct CandObj {
    LearningObjectiveKind kind;
    double raw_urgency;
    double score;
    const char* reason;
  };
  const std::array<CandObj, 6> cands = {{
      {LearningObjectiveKind::RefineHypothesisResidual, hyp_score,
       hyp_score + 0.30 * std::max(0.0, obj_lp_ema_[static_cast<std::size_t>(LearningObjectiveKind::RefineHypothesisResidual)]),
       "hypothesis residual spike"},
      {LearningObjectiveKind::ResolveStateAliasing, alias_score,
       alias_score + 0.30 * std::max(0.0, obj_lp_ema_[static_cast<std::size_t>(LearningObjectiveKind::ResolveStateAliasing)]),
       "state aliasing under TD surprise"},
      {LearningObjectiveKind::ExpandOperatorCapacity,
       (steps_since_topo_change_ >= 18) ? plateau_score : 0.0,
       ((steps_since_topo_change_ >= 18) ? plateau_score : 0.0) +
           0.30 * std::max(0.0, obj_lp_ema_[static_cast<std::size_t>(LearningObjectiveKind::ExpandOperatorCapacity)]),
       "persistent prediction plateau with low progress"},
      {LearningObjectiveKind::CompressRedundantTopology, compress_score,
       compress_score + 0.25 * std::max(0.0, obj_lp_ema_[static_cast<std::size_t>(LearningObjectiveKind::CompressRedundantTopology)]),
       "low error metabolic consolidation"},
      {LearningObjectiveKind::ExploreHighNovelty, nov_score,
       nov_score + 0.30 * std::max(0.0, obj_lp_ema_[static_cast<std::size_t>(LearningObjectiveKind::ExploreHighNovelty)]),
       "elevated world-model epistemic uncertainty"},
      {LearningObjectiveKind::ReducePredictionResidual, red_score,
       red_score + 0.30 * std::max(0.0, obj_lp_ema_[static_cast<std::size_t>(LearningObjectiveKind::ReducePredictionResidual)]),
       "active error reduction"},
  }};

  double best_comp = 0.08;
  for (const auto& c : cands) {
    if (c.raw_urgency > 0.0 && c.score > best_comp) {
      best_comp = c.score;
      obj.kind = c.kind;
      obj.urgency = c.raw_urgency;
      obj.rationale = c.reason;
    }
  }
  last_objective_ = obj;
  return obj;
}

void RedQueenAgent::record_procedural_skill(const math::Vector& start_obs,
                                            const math::Vector& goal_obs,
                                            const math::Vector& chosen_subgoal,
                                            const math::Vector& first_act,
                                            double score_gain) {
  if (score_gain <= 0.5 || start_obs.size() != cfg_.obs_dim ||
      goal_obs.size() != cfg_.obs_dim || chosen_subgoal.size() != cfg_.obs_dim) {
    return;
  }
  math::Vector rel_goal(cfg_.obs_dim, 0.0);
  math::Vector rel_sub(cfg_.obs_dim, 0.0);
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    rel_goal[d] = goal_obs[d] - start_obs[d];
    rel_sub[d] = chosen_subgoal[d] - start_obs[d];
  }
  // Merge if similar relative subgoal pattern already exists
  for (auto& sk : procedural_skills_) {
    if (sk.rel_subgoal.size() == cfg_.obs_dim && sq_dist(sk.rel_subgoal, rel_sub) < 0.25) {
      for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
        sk.rel_subgoal[d] = 0.7 * sk.rel_subgoal[d] + 0.3 * rel_sub[d];
        sk.rel_goal_dir[d] = 0.7 * sk.rel_goal_dir[d] + 0.3 * rel_goal[d];
      }
      sk.expected_gain = 0.7 * sk.expected_gain + 0.3 * score_gain;
      ++sk.usage_count;
      return;
    }
  }
  if (procedural_skills_.size() >= 16) {
    auto worst = std::min_element(
        procedural_skills_.begin(), procedural_skills_.end(),
        [](const ProceduralSkill& a, const ProceduralSkill& b) {
          return a.expected_gain < b.expected_gain;
        });
    if (worst != procedural_skills_.end()) {
      procedural_skills_.erase(worst);
    }
  }
  ProceduralSkill sk;
  sk.id = next_skill_id_++;
  sk.name = "auto_skill_" + std::to_string(sk.id);
  sk.rel_goal_dir = std::move(rel_goal);
  sk.rel_subgoal = std::move(rel_sub);
  sk.first_action = first_act;
  sk.expected_gain = score_gain;
  sk.usage_count = 1;
  sk.provenance = "autonomous_subgoal";
  sk.source_domain_id = "default";
  sk.confidence = 0.65;
  sk.validation_ema = 0.65;
  procedural_skills_.push_back(std::move(sk));
}

std::uint64_t RedQueenAgent::register_typed_relation(reasoning::TypedKnowledgeEdge edge) {
  return multi_hop_kb_.add_edge(std::move(edge), &vsa_);
}

void RedQueenAgent::register_relation_schema(const reasoning::RelationTypeSchema& schema) {
  multi_hop_kb_.register_relation_schema(schema);
}

void RedQueenAgent::register_structure_schema(reasoning::StructureGraph schema) {
  structural_adapter_.register_schema(std::move(schema));
}

std::size_t RedQueenAgent::register_procedural_skill(ProceduralSkill skill) {
  if (skill.id == 0 && !procedural_skills_.empty()) {
    skill.id = next_skill_id_++;
  } else {
    next_skill_id_ = std::max(next_skill_id_, skill.id + 1);
  }
  if (skill.name.empty()) {
    skill.name = "skill_" + std::to_string(skill.id);
  }
  if (procedural_skills_.size() >= 32) {
    auto worst = std::min_element(
        procedural_skills_.begin(), procedural_skills_.end(),
        [](const ProceduralSkill& a, const ProceduralSkill& b) {
          return a.validation_ema < b.validation_ema;
        });
    if (worst != procedural_skills_.end()) {
      procedural_skills_.erase(worst);
    }
  }
  procedural_skills_.push_back(std::move(skill));
  return procedural_skills_.back().id;
}

void RedQueenAgent::save_active_hyp_scope() {
  if (hyp_bank_.empty() || active_hyp_scope_idx_ >= hyp_bank_.size()) {
    return;
  }
  ScopedHypothesis& sc = hyp_bank_[active_hyp_scope_idx_];
  sc.hyp = active_hyp_;
  sc.obs_buf = hyp_obs_;
  sc.ys_buf = hyp_ys_;
  sc.err_ema = hyp_err_ema_;
  sc.collecting_post_falsification = collecting_post_falsification_;
  sc.steps_since_rev = steps_since_hyp_rev_;
}

void RedQueenAgent::load_active_hyp_scope(std::size_t idx) {
  if (idx >= hyp_bank_.size()) {
    return;
  }
  active_hyp_scope_idx_ = idx;
  const ScopedHypothesis& sc = hyp_bank_[idx];
  active_hyp_ = sc.hyp;
  hyp_obs_ = sc.obs_buf;
  hyp_ys_ = sc.ys_buf;
  hyp_err_ema_ = sc.err_ema;
  collecting_post_falsification_ = sc.collecting_post_falsification;
  steps_since_hyp_rev_ = sc.steps_since_rev;
}

void RedQueenAgent::select_or_create_hyp_scope(const math::Vector& hyp_probe, bool allow_create) {
  constexpr std::size_t kMaxHypScopes = 12;
  if (hyp_probe.empty()) {
    active_hyp_in_scope_ = true;
    return;
  }
  if (hyp_bank_.empty()) {
    if (!allow_create) {
      active_hyp_in_scope_ = false;
      return;
    }
    ScopedHypothesis sc;
    sc.id = next_hyp_scope_id_++;
    sc.centroid = hyp_probe;
    sc.m2_spread = math::Vector(hyp_probe.size(), 0.0);
    sc.hyp = active_hyp_;
    sc.obs_buf = hyp_obs_;
    sc.ys_buf = hyp_ys_;
    sc.err_ema = hyp_err_ema_;
    sc.collecting_post_falsification = collecting_post_falsification_;
    sc.steps_since_rev = steps_since_hyp_rev_;
    sc.last_used_step = step_count_;
    hyp_bank_.push_back(std::move(sc));
    active_hyp_scope_idx_ = 0;
    active_hyp_in_scope_ = true;
    return;
  }

  std::size_t best_idx = active_hyp_scope_idx_ < hyp_bank_.size() ? active_hyp_scope_idx_ : 0;
  double best_z_sq = std::numeric_limits<double>::infinity();
  bool found_dim_match = false;
  bool found_ctx_match = false;
  for (std::size_t i = 0; i < hyp_bank_.size(); ++i) {
    const auto& s = hyp_bank_[i];
    if (s.centroid.size() != hyp_probe.size()) {
      continue;
    }
    found_dim_match = true;
    // Phase 0 (P0.4): For multi-dim localized task clusters, do not collapse
    // orthogonal contexts (e.g. disjoint tasks A, B, C) into one scalar law scope.
    if (hyp_probe.size() >= 2) {
      double mean_var = 0.0;
      if (s.sample_count >= 6 && s.m2_spread.size() == hyp_probe.size()) {
        const double inv_df = 1.0 / static_cast<double>(s.sample_count - 1);
        for (std::size_t d = 0; d < hyp_probe.size(); ++d) {
          mean_var += std::max(0.0, s.m2_spread[d] * inv_df);
        }
        mean_var /= static_cast<double>(hyp_probe.size());
      }
      const bool localized_scope = (s.sample_count < 6) || (mean_var < 0.05);
      if (localized_scope) {
        const double n_p = math::l2_norm(hyp_probe.span());
        const double n_c = math::l2_norm(s.centroid.span());
        double l2_sq = 0.0;
        for (std::size_t d = 0; d < hyp_probe.size(); ++d) {
          const double diff = hyp_probe[d] - s.centroid[d];
          l2_sq += diff * diff;
        }
        const double l2_d = std::sqrt(l2_sq);
        if (n_p > 1e-9 && n_c > 1e-9) {
          const double cos_s = math::dot(hyp_probe.span(), s.centroid.span()) / (n_p * n_c);
          if (cos_s < 0.35 && l2_d > 0.70) {
            continue;
          }
        } else if (l2_d > 0.70) {
          continue;
        }
      }
    }
    found_ctx_match = true;
    double z_sq = 0.0;
    for (std::size_t d = 0; d < hyp_probe.size(); ++d) {
      const double var_d = (s.sample_count > 4)
                               ? (s.m2_spread[d] / static_cast<double>(s.sample_count - 1))
                               : 0.75;
      const double scale_sq = std::max(0.25, var_d);
      const double diff = hyp_probe[d] - s.centroid[d];
      z_sq += (diff * diff) / scale_sq;
    }
    z_sq /= static_cast<double>(std::max<std::size_t>(1, hyp_probe.size()));
    if (z_sq < best_z_sq) {
      best_z_sq = z_sq;
      best_idx = i;
    }
  }

  const bool early_scope =
      found_ctx_match && (hyp_bank_[best_idx].sample_count < 12) && (best_z_sq <= 16.0);
  if (found_ctx_match && (best_z_sq <= 6.5 || early_scope)) {
    if (best_idx != active_hyp_scope_idx_) {
      save_active_hyp_scope();
      load_active_hyp_scope(best_idx);
    }
    hyp_bank_[active_hyp_scope_idx_].last_used_step = step_count_;
    active_hyp_in_scope_ = true;
    return;
  }

  if (!allow_create) {
    if (hyp_bank_.size() == 1 && found_dim_match && hyp_probe.size() == 1 &&
        hyp_bank_[0].hyp.kind != HypothesisKind::NeuralPredictive) {
      if (active_hyp_scope_idx_ != 0) {
        load_active_hyp_scope(0);
      }
      active_hyp_in_scope_ = true;
      return;
    }
    active_hyp_in_scope_ = false;
    return;
  }

  save_active_hyp_scope();
  if (hyp_bank_.size() >= kMaxHypScopes) {
    std::size_t evict_idx = 0;
    std::uint64_t oldest_step = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < hyp_bank_.size(); ++i) {
      if (hyp_bank_[i].last_used_step < oldest_step) {
        oldest_step = hyp_bank_[i].last_used_step;
        evict_idx = i;
      }
    }
    hyp_bank_.erase(hyp_bank_.begin() + static_cast<std::ptrdiff_t>(evict_idx));
  }
  ScopedHypothesis sc;
  sc.id = next_hyp_scope_id_++;
  sc.centroid = hyp_probe;
  sc.m2_spread = math::Vector(hyp_probe.size(), 0.0);
  sc.last_used_step = step_count_;
  hyp_bank_.push_back(std::move(sc));
  load_active_hyp_scope(hyp_bank_.size() - 1);
  active_hyp_in_scope_ = true;
}

void RedQueenAgent::revise_hypothesis_open_ended() {
  if (hyp_obs_.size() < 6 || hyp_obs_.size() != hyp_ys_.size()) {
    return;
  }
  // Baseline 1D polynomial over primary coordinate for parsimony BIC comparison
  std::vector<double> x0s(hyp_obs_.size());
  for (std::size_t i = 0; i < hyp_obs_.size(); ++i) {
    x0s[i] = hyp_obs_[i].empty() ? 0.0 : hyp_obs_[i][0];
  }
  const reasoning::PolynomialHypothesis poly =
      math_proc_.discover_polynomial_law(x0s, hyp_ys_, 3, 1e-6);

  // Full Multivariate Open-Ended AST + Inadequacy Expansion + Macro Library + Learned Continuous Ops
  const std::uint64_t sym_seed = cfg_.seed + 7919ULL * (active_hyp_.revisions_count + 1ULL) + step_count_;
  const reasoning::MathProcessor::SymbolicHypothesis sym =
      math_proc_.discover_multivariate_law(hyp_obs_, hyp_ys_, sym_seed, 3, 0.08);

  active_hyp_.inadequacy_triggered = sym.inadequacy_detected;
  const double sym_gen_mse = (hyp_obs_.size() >= 16) ? sym.cv_mse : sym.mse;
  const double n_log = std::log(static_cast<double>(std::max<std::size_t>(2, hyp_obs_.size())));
  const bool sym_clearly_more_accurate =
      (poly.mse > 0.008) && (sym_gen_mse < poly.mse * 0.72) && (sym.mse < poly.mse * 0.75) &&
      (sym.bic < poly.bic + 8.0 * n_log);
  if ((sym.bic + 1e-3 < poly.bic && sym.mse < poly.mse * 0.95) ||
      (sym.learned_operator_synthesized && sym.mse < poly.mse * 0.85) ||
      sym_clearly_more_accurate) {
    active_hyp_.kind = HypothesisKind::SymbolicExpression;
    active_hyp_.symbolic = sym;
    active_hyp_.bic = sym.bic;
    active_hyp_.rolling_mse = sym.mse;
  } else {
    active_hyp_.kind = HypothesisKind::PolynomialLaw;
    active_hyp_.poly = poly;
    active_hyp_.bic = poly.bic;
    active_hyp_.rolling_mse = poly.mse;
  }
  active_hyp_.falsification_streak = 0;
  ++active_hyp_.revisions_count;
  // Cap baseline EMA so a mixed pre/post-shift window can never blind future falsification
  hyp_err_ema_ = std::clamp(active_hyp_.rolling_mse, 0.004, 0.08);
}

CognitiveCycleResult RedQueenAgent::cognitive_step(const math::Vector& observation,
                                                   const math::Vector& target,
                                                   double dt,
                                                   double base_lr,
                                                   bool enable_plasticity) {
  if (observation.size() != cfg_.obs_dim || target.size() != cfg_.target_dim) {
    RQ_DIAG_ERROR(diag_, diag::ErrorCategory::DimensionMismatch, diag::Subsystem::Input,
                  "obs=" + std::to_string(cfg_.obs_dim) + ",tgt=" + std::to_string(cfg_.target_dim),
                  "obs=" + std::to_string(observation.size()) + ",tgt=" + std::to_string(target.size()),
                  "{\"fn\":\"cognitive_step\"}",
                  std::vector<std::string>{"Caller passed observation or target dimension mismatch"});
    throw std::invalid_argument("RedQueenAgent::cognitive_step dimension mismatch");
  }

  diag::ScopedTrace root_span(diag_, diag::Subsystem::Core, diag::DiagLevel::INFO,
                              diag::EventCategory::Execution, "agent.cognitive_step",
                              "step=" + std::to_string(step_count_ + 1));

  core::Stopwatch sw;
  ++step_count_;
  sim_time_sec_ += std::max(dt, 1e-6);

  // 1) All 3 Neural Cores step forward AND produce predictions
  math::Vector cfc_pred(cfg_.target_dim, 0.0);
  cfc_core_.predict_output(observation, dt, cfc_pred);
  math::Vector latent_state = cfc_core_.hidden_state();

  math::Vector spike_pred(cfg_.target_dim, 0.0);
  eprop_core_.step(observation, spike_pred);

  math::Vector pc_pred(cfg_.target_dim, 0.0);
  pc_net_.predict(observation, pc_pred);

  // 3-Way Inverse-Variance Precision-Weighted Neural Fusion (PC + Spiking ALIF + Continuous CfC)
  const double inv_pc = 1.0 / ((pc_err_ema_ + 1e-3) * (pc_err_ema_ + 1e-3));
  const double inv_sp = 1.0 / ((eprop_err_ema_ + 1e-3) * (eprop_err_ema_ + 1e-3));
  const double inv_cf = 1.0 / ((cfc_err_ema_ + 1e-3) * (cfc_err_ema_ + 1e-3));
  const double inv_sum = inv_pc + inv_sp + inv_cf;
  const double w_pc = inv_pc / inv_sum;
  const double w_sp = inv_sp / inv_sum;
  const double w_cf = inv_cf / inv_sum;

  math::Vector pred(cfg_.target_dim, 0.0);
  for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
    pred[d] = w_pc * pc_pred[d] + w_sp * spike_pred[d] + w_cf * cfc_pred[d];
  }

  math::Vector err(cfg_.target_dim, 0.0);
  math::sub(target.span(), pred.span(), err.span());
  const double pre_mse = math::mse_loss(pred.span(), target.span());
  const double fe = 0.5 * math::dot(err.span(), err.span());

  CognitiveCycleResult res;
  res.state.step_index = step_count_;
  res.state.sim_time_sec = sim_time_sec_;
  res.state.latent = std::move(latent_state);
  res.state.prediction = pred;
  res.state.error = err;
  res.state.free_energy = fe;
  res.prediction_mse = pre_mse;

  // Update 3-way neural precision EMAs causally after predicting
  pc_err_ema_ = 0.85 * pc_err_ema_ + 0.15 * math::mse_loss(pc_pred.span(), target.span());
  eprop_err_ema_ = 0.85 * eprop_err_ema_ + 0.15 * math::mse_loss(spike_pred.span(), target.span());
  cfc_err_ema_ = 0.85 * cfc_err_ema_ + 0.15 * math::mse_loss(cfc_pred.span(), target.span());

  // 2) Self-evaluation & surprise/regime-shift detection
  res.eval = self_eval_.evaluate(res.state);
  res.action = controller_.select_action(res.state, res.eval);
  res.plasticity = self_eval_.suggest_plasticity(res.eval, enable_plasticity ? base_lr : 0.0);

  // 3) Working memory decay + salience-gated slot update
  working_memory_.decay_step(res.action == arch::ControlAction::MaintainWorkingMemory ? 0.02 : 0.0);
  if (res.eval.state_valid &&
      (res.eval.anomaly_detected || res.action == arch::ControlAction::EncodeWorkingMemory)) {
    math::Vector wm_vec(cfg_.wm_dim, 0.0);
    const std::size_t copy_n = std::min(cfg_.wm_dim, res.state.latent.size());
    for (std::size_t i = 0; i < copy_n; ++i) wm_vec[i] = res.state.latent[i];
    const std::size_t slot = working_memory_.select_eviction_slot();
    const double gate = std::clamp(0.5 + 0.25 * res.eval.surprise_spike, 0.0, 1.0);
    working_memory_.write_slot(slot, wm_vec, gate, 1.0 + res.eval.surprise_spike, step_count_);
  }

  // 4) Surprise-modulated local plasticity across ALL 3 Neural Cores + CLS + Structural Plasticity
  double post_mse = pre_mse;
  if (enable_plasticity && res.eval.state_valid && res.plasticity.learning_rate > 0.0) {
    const double eff_lr = res.plasticity.learning_rate;
    pc_net_.learn_step(observation, target, eff_lr);
    eprop_core_.learn_after_step(target, eff_lr * 0.2, eff_lr * 0.4);
    cfc_core_.online_learn_step(observation, dt, target, eff_lr * 0.5, eff_lr * 0.12);

    const bool shift_shock = res.eval.anomaly_detected || (res.eval.surprise_spike > 0.85);
    const std::size_t cls_rep =
        (cfg_.continual.replay_mode == learning::ReplaySelectionMode::NoReplay || shift_shock)
            ? 0
            : 2;
    cls_.learn_experience(observation, target, eff_lr, cls_rep, step_count_);

    // Stage 6.2: ingest into ConsolidationBank (validated, deduplicated, conflict-flagged)
    // Note: continual online replay runs in deliberate_step() and explicit consolidate()/consolidate_budgeted()
    // so cognitive_step()'s reactive shift-adaptation loop and CLS consolidation ablation (F-01) stay clean.
    learning::ExperienceRecord cre;
    cre.experience_type = learning::ExperienceType::Episodic;
    cre.observation = observation;
    cre.target = target;
    cre.dt = dt;
    cre.step_created = step_count_;
    cre.prediction_error = std::max(0.0, pre_mse);
    cre.surprise = std::max(0.0, res.eval.surprise_spike);
    cre.novelty = shift_shock ? 1.0 : std::tanh(pre_mse);
    cre.confidence = std::clamp(std::exp(-1.5 * pre_mse), 0.1, 1.0);
    cre.outcome_quality = std::clamp(std::exp(-2.0 * pre_mse), 0.0, 1.0);
    cre.relevance_score = 0.65;
    if (!cls_.hippocampus().records().empty()) {
      const auto& last_rec = cls_.hippocampus().records().back();
      if (last_rec.raw_key_pattern.size() == observation.size() &&
          last_rec.timestamp_step == step_count_) {
        cre.dam_record_id = last_rec.id;
        cre.dam_version_id = cls_.hippocampus().current_version(last_rec.id);
      }
    }
    cre.context_signature = learning::build_autonomous_context_signature(observation, 0, false);
    const auto cl_ing = cl_bank_.ingest(std::move(cre));
    if (diag_) {
      if (cl_ing.admitted &&
          diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::DEBUG,
                            diag::EventCategory::LearningUpdate)) {
        diag_->emit_event(
            diag::DiagLevel::DEBUG, diag::Subsystem::Learning,
            diag::EventCategory::LearningUpdate, "cl.experience_admitted", "OK",
            "rec=" + std::to_string(cl_ing.record_id), cl_ing.reason,
            "{\"dedup\":" + std::string(cl_ing.deduplicated ? "true" : "false") +
                ",\"deferred_conflict\":" + (cl_ing.deferred_conflict ? "true" : "false") +
                ",\"evicted\":" + (cl_ing.evicted_other ? "true" : "false") +
                ",\"priority\":" + std::to_string(cl_ing.priority_score) + "}",
            "", diag::EvidenceOrigin::Observed);
      } else if (cl_ing.rejected_invalid &&
                 diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::WARN,
                                   diag::EventCategory::LearningUpdate)) {
        diag_->emit_event(
            diag::DiagLevel::WARN, diag::Subsystem::Learning,
            diag::EventCategory::LearningUpdate, "cl.experience_rejected", "WARN",
            "rec=" + std::to_string(cl_ing.record_id), cl_ing.reason, "{}", "",
            diag::EvidenceOrigin::Observed);
      }
      if (cl_ing.deferred_conflict &&
          diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::INFO,
                            diag::EventCategory::LearningUpdate)) {
        diag_->emit_event(
            diag::DiagLevel::INFO, diag::Subsystem::Learning,
            diag::EventCategory::LearningUpdate, "cl.experience_deferred_conflict", "WARN",
            "rec=" + std::to_string(cl_ing.record_id), cl_ing.reason,
            "{\"conflict_group\":" + std::to_string(cl_ing.conflict_group_id) + "}",
            "", diag::EvidenceOrigin::Observed);
      }
    }

    if (cfg_.continual.enable_synaptic_stabilization && !shift_shock && pre_mse < 0.06) {
      pc_net_.accumulate_fisher_importance(cfg_.continual.fisher_decay);
      cfc_core_.accumulate_importance(cfg_.continual.fisher_decay);
      eprop_core_.accumulate_importance(cfg_.continual.fisher_decay);
      if (step_count_ % 8 == 0) {
        pc_net_.snapshot_consolidation_anchor(cfg_.continual.anchor_ema_blend);
        cfc_core_.snapshot_consolidation_anchor(cfg_.continual.anchor_ema_blend);
        eprop_core_.snapshot_consolidation_anchor(cfg_.continual.anchor_ema_blend);
        cl_bank_.record_stabilization_snapshot();
      }
    }

    if (!shift_shock && (pre_mse < 0.08) && (step_count_ % 20 == 0) &&
        cfg_.continual.replay_mode != learning::ReplaySelectionMode::NoReplay) {
      cls_.consolidate_replay(4, eff_lr * 0.5);
      cls_.consolidate_replay_into(pc_net_, 2, eff_lr * 0.25);
    }
    if (step_count_ % 25 == 0) {
      eprop_core_.structural_plasticity_step();
    }

    math::Vector pc_after(cfg_.target_dim, 0.0);
    pc_net_.predict(observation, pc_after);
    math::Vector fused_after(cfg_.target_dim, 0.0);
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      fused_after[d] = w_pc * pc_after[d] + w_sp * spike_pred[d] + w_cf * cfc_pred[d];
    }
    post_mse = math::mse_loss(fused_after.span(), target.span());
  }

  res.post_update_mse = post_mse;
  res.step_latency_ms = sw.elapsed_ms();

  const auto mem = core::MemoryTracker::instance().snapshot();
  res.tracked_live_bytes = mem.tracked_live_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.within_budget = (mem.tracked_live_bytes <= cfg_.budget.max_ram_bytes);
  if (diag_ && diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::DEBUG,
                                 diag::EventCategory::LearningUpdate)) {
    diag::LearningOpRecord lop;
    lop.module_name = "cognitive_step";
    lop.param_group = "pc+eprop+cfc+cls";
    lop.learning_rate = enable_plasticity ? res.plasticity.learning_rate : 0.0;
    lop.pred_error_before = pre_mse;
    lop.pred_error_after = post_mse;
    lop.rep_dim_before = rep_encoder_.active_dim();
    lop.rep_dim_after = rep_encoder_.active_dim();
    diag_->record_learning_op(lop, diag::DiagLevel::DEBUG);
  }
  if (root_span.active()) {
    root_span.set_output_ref("mse=" + std::to_string(post_mse));
  }
  return res;
}

bool RedQueenAgent::validate_decision_trace(const DecisionTrace& trace,
                                          const reasoning::HypothesisEngine* engine_opt,
                                          std::string* out_error) {
  auto fail = [&](const std::string& msg) {
    if (out_error) *out_error = msg;
    return false;
  };
  if (trace.cycle_id == 0) return fail("invalid_id:cycle_id_zero");
  if (trace.timestamp_step == 0) return fail("invalid_id:timestamp_step_zero");
  if (!trace.temporal_order_valid) return fail("temporal_inconsistency:temporal_order_flag_false");
  if (trace.target_leakage_detected) {
    return fail("evidence_target_leakage:target_leakage_flag_set");
  }
  if (trace.stage_sequence.empty()) {
    return fail("temporal_inconsistency:empty_stage_sequence");
  }
  int select_pos = -1;
  int outcome_pos = -1;
  for (std::size_t i = 0; i < trace.stage_sequence.size(); ++i) {
    if (i > 0 && trace.stage_sequence[i] <= trace.stage_sequence[i - 1]) {
      return fail("temporal_inconsistency:non_monotonic_stage_sequence");
    }
    if (trace.stage_sequence[i] == static_cast<std::uint8_t>(DecisionStage::SelectFinalDecision)) {
      select_pos = static_cast<int>(i);
    }
    if (trace.stage_sequence[i] == static_cast<std::uint8_t>(DecisionStage::ObserveOutcome)) {
      outcome_pos = static_cast<int>(i);
    }
  }
  if (outcome_pos >= 0 && (select_pos < 0 || outcome_pos < select_pos)) {
    return fail("temporal_inconsistency:outcome_observed_before_decision");
  }

  auto has_dup_nonzero = [](const std::vector<std::uint64_t>& ids, bool& has_zero) -> bool {
    has_zero = false;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] == 0) {
        has_zero = true;
        return false;
      }
      for (std::size_t j = i + 1; j < ids.size(); ++j) {
        if (ids[i] == ids[j]) return true;
      }
    }
    return false;
  };

  bool zf = false;
  if (has_dup_nonzero(trace.evidence_refs, zf)) {
    return fail("duplicate_evidence:duplicate_pre_outcome_evidence_ref");
  }
  if (zf) return fail("invalid_id:zero_evidence_ref");
  if (has_dup_nonzero(trace.outcome_evidence_refs, zf)) {
    return fail("duplicate_evidence:duplicate_outcome_evidence_ref");
  }
  if (zf) return fail("invalid_id:zero_outcome_evidence_ref");
  if (has_dup_nonzero(trace.retrieved_hypothesis_ids, zf) || zf) {
    return fail(zf ? "invalid_id:zero_retrieved_hypothesis_id"
                   : "duplicate_evidence:duplicate_retrieved_hypothesis");
  }
  if (has_dup_nonzero(trace.generated_hypothesis_ids, zf) || zf) {
    return fail(zf ? "invalid_id:zero_generated_hypothesis_id"
                   : "duplicate_evidence:duplicate_generated_hypothesis");
  }
  for (std::uint64_t oe : trace.outcome_evidence_refs) {
    if (std::find(trace.evidence_refs.begin(), trace.evidence_refs.end(), oe) !=
        trace.evidence_refs.end()) {
      return fail("evidence_target_leakage:outcome_evidence_leaked_into_pre_decision");
    }
  }

  for (std::size_t i = 0; i < trace.reasoning_steps.size(); ++i) {
    const auto& st = trace.reasoning_steps[i];
    if (st.step_index != i) {
      return fail("temporal_inconsistency:non_sequential_reasoning_step");
    }
    if (st.has_parent_step && st.parent_step_id >= st.step_index) {
      return fail("circular_dependency:reasoning_step_parent_cycle");
    }
    if (has_dup_nonzero(st.evidence_ids, zf)) {
      return fail("duplicate_evidence:duplicate_step_evidence_id");
    }
    if (zf) return fail("invalid_id:zero_step_evidence_id");
    for (std::uint64_t hid : st.hypothesis_ids) {
      if (hid == 0) return fail("invalid_id:zero_step_hypothesis_id");
      if (engine_opt && !engine_opt->has_hypothesis(hid)) {
        return fail("invalid_id:unknown_step_hypothesis_id");
      }
    }
    if (engine_opt) {
      for (std::uint64_t eid : st.evidence_ids) {
        if (!engine_opt->has_evidence(eid)) {
          return fail("invalid_id:unknown_step_evidence_id");
        }
      }
    }
  }

  if (engine_opt) {
    if (trace.winning_hypothesis_id != 0 && !engine_opt->has_hypothesis(trace.winning_hypothesis_id)) {
      return fail("invalid_id:unknown_winning_hypothesis");
    }
    for (std::uint64_t eid : trace.evidence_refs) {
      if (!engine_opt->has_evidence(eid)) {
        return fail("invalid_id:unknown_pre_outcome_evidence");
      }
    }
    for (std::uint64_t eid : trace.outcome_evidence_refs) {
      if (!engine_opt->has_evidence(eid)) {
        return fail("invalid_id:unknown_outcome_evidence");
      }
    }
    if (trace.pending_prediction_id != 0 && !engine_opt->pending_predictions().empty()) {
      const std::uint64_t oldest_pid = engine_opt->pending_predictions().front().prediction_id;
      if (trace.pending_prediction_id >= oldest_pid &&
          engine_opt->find_pending_prediction(trace.pending_prediction_id) == nullptr) {
        return fail("invalid_id:unknown_pending_prediction");
      }
    }
  }

  if (!trace.reasoning_invoked && trace.reasoning_applied) {
    return fail("invalid_decision_dependency:reasoning_applied_without_invoked");
  }
  if (trace.reasoning_invoked && trace.reasoning_steps.empty()) {
    return fail("missing_reference:missing_reasoning_steps");
  }
  if (trace.reasoning_invoked && trace.knowledge_state.empty()) {
    return fail("missing_reference:missing_knowledge_state");
  }
  if (trace.reasoning_invoked && trace.decision_change_reason.empty()) {
    return fail("missing_reference:missing_decision_change_reason");
  }
  if (trace.has_outcome && trace.outcome_ref.empty()) {
    return fail("missing_reference:missing_outcome_ref");
  }
  if (!trace.has_outcome &&
      (!trace.outcome_evidence_refs.empty() || trace.hypothesis_revised_from_outcome)) {
    return fail("invalid_decision_dependency:outcome_effects_without_outcome");
  }
  if (trace.baseline_strategy_gains.size() != trace.final_strategy_gains.size()) {
    return fail("invalid_decision_dependency:strategy_gain_dim_mismatch");
  }
  if (trace.abstained && trace.reasoning_applied &&
      trace.reasoning_decision == reasoning::AbstentionDecision::Prediction) {
    return fail("invalid_decision_dependency:abstained_with_commit_decision");
  }
  if (!trace.baseline_prediction.is_finite() || !trace.final_prediction.is_finite() ||
      !trace.selected_action.is_finite() || !trace.baseline_strategy_gains.is_finite() ||
      !trace.final_strategy_gains.is_finite()) {
    return fail("invalid_decision_dependency:non_finite_decision_vector");
  }
  return true;
}

DeliberationResult RedQueenAgent::deliberate_step(const DeliberationInput& input) {
  if (input.observation.size() != cfg_.obs_dim) {
    RQ_DIAG_ERROR(diag_, diag::ErrorCategory::DimensionMismatch, diag::Subsystem::Input,
                  "obs_dim=" + std::to_string(cfg_.obs_dim),
                  "obs_dim=" + std::to_string(input.observation.size()),
                  "{\"fn\":\"deliberate_step\"}",
                  std::vector<std::string>{"Caller supplied observation vector of wrong size"});
    throw std::invalid_argument("RedQueenAgent::deliberate_step observation dimension mismatch");
  }
  const bool has_ext_target = !input.target.empty();
  if (has_ext_target && input.target.size() != cfg_.target_dim) {
    RQ_DIAG_ERROR(diag_, diag::ErrorCategory::DimensionMismatch, diag::Subsystem::Input,
                  "target_dim=" + std::to_string(cfg_.target_dim),
                  "target_dim=" + std::to_string(input.target.size()),
                  "{\"fn\":\"deliberate_step\"}",
                  std::vector<std::string>{"Caller supplied target vector of wrong size"});
    throw std::invalid_argument("RedQueenAgent::deliberate_step target dimension mismatch");
  }

  struct WmWriteGuard {
    bool& flag;
    bool prev;
    WmWriteGuard(bool& f, bool v) : flag(f), prev(f) { flag = v; }
    ~WmWriteGuard() { flag = prev; }
  };
  WmWriteGuard wm_write_guard(wm_write_allowed_in_cycle_, input.allow_wm_write);

  diag::ScopedTrace root_span(diag_, diag::Subsystem::Core, diag::DiagLevel::INFO,
                              diag::EventCategory::Execution, "agent.deliberate_step",
                              "step=" + std::to_string(step_count_ + 1));
  const bool capture_step_delta =
      diag_ && diag_->config().record_state_deltas &&
      diag_->is_enabled(diag::Subsystem::Core, diag::DiagLevel::DEBUG,
                        diag::EventCategory::StateTransition);
  const LocalStepTelemetry pre_snap =
      capture_step_delta ? capture_local_telemetry(*this) : LocalStepTelemetry{};

  if (diag_ && diag_->is_enabled(diag::Subsystem::Input, diag::DiagLevel::TRACE,
                                 diag::EventCategory::Execution)) {
    std::string in_pl = "{\"obs_dim\":" + std::to_string(input.observation.size()) +
                        ",\"has_target\":" + (has_ext_target ? "true" : "false") +
                        ",\"has_goal\":" + (!input.goal_obs.empty() ? "true" : "false") +
                        ",\"dt\":" + std::to_string(input.dt) +
                        ",\"plasticity\":" + (input.enable_plasticity ? "true" : "false") + "}";
    diag_->emit_event(diag::DiagLevel::TRACE, diag::Subsystem::Input, diag::EventCategory::Execution,
                      "input.received", "OK", "obs", "validated", in_pl, "",
                      diag::EvidenceOrigin::Observed);
  }

  core::Stopwatch sw;
  ++step_count_;
  sim_time_sec_ += std::max(input.dt, 1e-6);

  // Update learned continuous observation manifold bounds & Welford stats online (zero hardcoded bounds!)
  ++obs_count_;
  if (!has_obs_bounds_) {
    obs_min_ = input.observation;
    obs_max_ = input.observation;
    obs_mean_ = input.observation;
    obs_m2_.zero();
    has_obs_bounds_ = true;
  } else {
    const double inv_n = 1.0 / static_cast<double>(obs_count_);
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      obs_min_[d] = std::min(obs_min_[d], input.observation[d]);
      obs_max_[d] = std::max(obs_max_[d], input.observation[d]);
      const double delta = input.observation[d] - obs_mean_[d];
      obs_mean_[d] += delta * inv_n;
      const double delta2 = input.observation[d] - obs_mean_[d];
      obs_m2_[d] += delta * delta2;
    }
  }

  DeliberationResult out;
  DecisionTrace trace;
  if (input.record_decision_trace) {
    trace.cycle_id = step_count_;
    trace.observation_id = step_count_;
    trace.timestamp_step = step_count_;
    trace.temporal_order_valid = true;
    trace.stage_sequence.reserve(8);
    trace.stage_sequence.push_back(static_cast<std::uint8_t>(DecisionStage::ObserveInput));
  }
  const auto& ec = input.edge_controls;
  auto vec_fp = [](const math::Vector& v) -> std::string {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < v.size(); ++i) {
      const std::int64_t q = static_cast<std::int64_t>(std::llround(v[i] * 1e6));
      const std::uint64_t u = static_cast<std::uint64_t>(q);
      h ^= u;
      h *= 1099511628211ULL;
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
  };
  auto str_fp = [](const std::string& s) -> std::string {
    std::uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
      h ^= c;
      h *= 1099511628211ULL;
    }
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
  };
  auto record_flow = [&](const std::string& src, const std::string& dst,
                         const std::string& in_fp, const std::string& out_fp,
                         const std::string& dep_id, double impact,
                         const std::string& prov, bool enabled,
                         const std::string& mode = "normal") {
    InformationFlowRecord rec;
    rec.source_component = src;
    rec.destination_component = dst;
    rec.input_fingerprint = in_fp;
    rec.output_fingerprint = out_fp;
    rec.causal_dep_id = dep_id;
    rec.decision_impact = impact;
    rec.step = step_count_;
    rec.provenance = prov;
    rec.edge_enabled = enabled;
    rec.intervention_mode = mode;
    out.info_flows.push_back(rec);
    if (input.record_decision_trace) {
      trace.info_flows.push_back(std::move(rec));
    }
  };
  const std::string obs_fp = vec_fp(input.observation);

  // Stage 1b: Pre-outcome self-supervision targetless updates moved to Stage 7/8
  // so Stages 1-6 maintain bit-exact invariance to target presence and value.

  // Stage 2: RetrieveMemory (DAM + Working Memory + VSA KB) strictly BEFORE decision & outcome
  if (input.record_decision_trace) {
    trace.stage_sequence.push_back(static_cast<std::uint8_t>(DecisionStage::RetrieveMemory));
  }
  const auto dam_det = input.allow_dam_retrieval
                           ? cls_.hippocampus().recall_detailed(input.observation)
                           : decltype(cls_.hippocampus().recall_detailed(input.observation)){};
  const bool dam_hit = dam_det.found || (input.override_dam_output && !input.substituted_dam_value.empty());
  const math::Vector& dam_key = dam_det.key;
  math::Vector dam_val_eff = (input.override_dam_output) ? input.substituted_dam_value : dam_det.value;
  const math::Vector& dam_val = dam_val_eff;
  const bool dam_conflict_eff = input.override_dam_conflict ? input.substituted_dam_conflict : dam_det.has_conflict;
  const double dam_energy = dam_det.energy;
  const double dam_cos = dam_det.best_cos;
  out.dam_conflict_detected = dam_conflict_eff;
  out.dam_version_count = dam_det.version_count;
  out.dam_log_abs_energy = dam_det.log_abs_energy;
  const std::string dam_mode = input.override_dam_output
                                   ? (input.substituted_dam_tag.empty() ? "substituted" : input.substituted_dam_tag)
                                   : (input.override_dam_conflict ? "conflict_override" : "normal");
  const std::string dam_out_fp = dam_hit ? vec_fp(dam_val) : "miss";

  if (dam_hit && dam_key.size() == cfg_.obs_dim) {
    const double q_norm = math::l2_norm(input.observation.span());
    double drift_cos = 0.0;
    if (q_norm > 1e-12) {
      for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
        drift_cos += (input.observation[d] / q_norm) * dam_key[d];
      }
    }
    const double drift_sq = std::max(0.0, 2.0 * (1.0 - std::clamp(drift_cos, -1.0, 1.0)));
    const double prox = std::exp(-drift_sq / 0.05);
    double rad_prox = 1.0;
    if (dam_det.raw_key.size() == cfg_.obs_dim) {
      const double k_norm = math::l2_norm(dam_det.raw_key.span());
      const double scale = std::max({1.0, q_norm, k_norm});
      double rd2 = 0.0;
      for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
        const double df = input.observation[d] - dam_det.raw_key[d];
        rd2 += df * df;
      }
      const double rel_rad = std::sqrt(rd2) / scale;
      rad_prox = std::exp(-(rel_rad * rel_rad) / 0.18);
    }
    const double ang = std::clamp(dam_cos, 0.0, 1.0);
    out.dam_familiarity = prox * rad_prox * std::pow(ang, 8.0);
    if (input.record_decision_trace) {
      trace.memory_refs.push_back("dam:rec_" + std::to_string(dam_det.matched_id));
    }
  } else {
    out.dam_familiarity = 0.0;
  }

  if (diag_) {
    if (diag_->is_enabled(diag::Subsystem::Memory, diag::DiagLevel::TRACE,
                          diag::EventCategory::MemoryOp)) {
      diag::MemoryOpRecord dm;
      dm.op_kind = dam_hit ? "RETRIEVE" : "MISS";
      dm.store_name = "dam";
      dm.slot_or_id = "rec_" + std::to_string(dam_det.matched_id);
      dm.key_norm = math::l2_norm(input.observation.span());
      dm.similarity = dam_cos;
      dm.salience_after = out.dam_familiarity;
      dm.trigger_op = dam_det.conflict_status;
      diag_->record_memory_op(dm, diag::DiagLevel::TRACE);
      diag_->emit_event(diag::DiagLevel::TRACE, diag::Subsystem::Memory,
                        diag::EventCategory::MemoryOp, "dam.retrieve",
                        dam_det.has_conflict ? "WARN" : "OK",
                        "id=" + std::to_string(dam_det.matched_id),
                        dam_det.conflict_status,
                        "{\"found\":" + std::string(dam_hit ? "true" : "false") +
                            ",\"best_cos\":" + std::to_string(dam_cos) +
                            ",\"versions\":" + std::to_string(dam_det.version_count) +
                            ",\"conflict\":" + std::string(dam_det.has_conflict ? "true" : "false") + "}",
                        "", diag::EvidenceOrigin::Computed);
    }
    if (dam_det.has_conflict &&
        diag_->is_enabled(diag::Subsystem::Memory, diag::DiagLevel::WARN,
                          diag::EventCategory::MemoryOp)) {
      diag_->emit_event(diag::DiagLevel::WARN, diag::Subsystem::Memory,
                        diag::EventCategory::MemoryOp, "dam.conflict_detected", "WARN",
                        "id=" + std::to_string(dam_det.matched_id), dam_det.conflict_status,
                        "{\"versions\":" + std::to_string(dam_det.version_count) +
                            ",\"contradiction\":" + std::string(dam_det.contradiction ? "true" : "false") + "}",
                        "", diag::EvidenceOrigin::Observed);
    }
  }

  std::size_t wm_occ = 0;
  for (std::size_t s = 0; s < working_memory_.capacity(); ++s) {
    if (working_memory_.read_slot(s).occupied) ++wm_occ;
  }
  memory::WmRetrievalResult wm_keyed;
  memory::WmRetrievalResult wm_all;
  if (input.allow_wm_retrieval && wm_occ > 0) {
    math::Vector wm_query(cfg_.wm_dim, 0.0);
    const std::size_t q_copy = std::min(cfg_.wm_dim, input.observation.size());
    for (std::size_t d = 0; d < q_copy; ++d) wm_query[d] = input.observation[d];
    wm_keyed = working_memory_.retrieve_relevant(wm_query, input.wm_min_similarity, 0.06,
                                                 step_count_, input.wm_max_age_steps, true);
    wm_all = working_memory_.retrieve_relevant(wm_query, input.wm_min_similarity, 0.06,
                                               step_count_, input.wm_max_age_steps, false);
    const bool use_keyed_meta = wm_keyed.found || wm_keyed.has_conflict || wm_keyed.ambiguous;
    const auto& wm_meta = use_keyed_meta ? wm_keyed : wm_all;
    out.wm_retrieval_hit = wm_meta.found;
    out.wm_retrieval_ambiguous = wm_meta.ambiguous;
    out.wm_retrieval_conflict = wm_meta.has_conflict;
    out.wm_retrieved_slot = wm_meta.selected_slot;
    out.wm_retrieval_sim = wm_meta.best_similarity;
    out.wm_retrieval_confidence = wm_meta.confidence;
    if (input.record_decision_trace && wm_keyed.found) {
      trace.memory_refs.push_back("wm:slot_" + std::to_string(wm_keyed.selected_slot));
    }
    if (diag_) {
      if (diag_->is_enabled(diag::Subsystem::Memory, diag::DiagLevel::TRACE,
                            diag::EventCategory::MemoryOp)) {
        diag_->emit_event(diag::DiagLevel::TRACE, diag::Subsystem::Memory,
                          diag::EventCategory::MemoryOp, "wm.retrieve",
                          wm_meta.has_conflict ? "WARN" : "OK",
                          "slot=" + std::to_string(wm_meta.selected_slot),
                          wm_meta.found ? "HIT" : (wm_meta.has_conflict ? "CONFLICT" : "MISS"),
                          "{\"keyed\":" + std::string(wm_meta.keyed ? "true" : "false") +
                              ",\"sim\":" + std::to_string(wm_meta.best_similarity) +
                              ",\"conf\":" + std::to_string(wm_meta.confidence) +
                              ",\"ambig\":" + std::string(wm_meta.ambiguous ? "true" : "false") +
                              ",\"conflict\":" + std::string(wm_meta.has_conflict ? "true" : "false") + "}",
                          "", diag::EvidenceOrigin::Computed);
      }
      if ((wm_keyed.has_conflict || wm_keyed.ambiguous) &&
          diag_->is_enabled(diag::Subsystem::Memory, diag::DiagLevel::WARN,
                            diag::EventCategory::MemoryOp)) {
        diag_->emit_event(diag::DiagLevel::WARN, diag::Subsystem::Memory,
                          diag::EventCategory::MemoryOp, "wm.conflict_detected", "WARN",
                          "slot=" + std::to_string(wm_keyed.selected_slot),
                          wm_keyed.has_conflict ? "CONFLICT" : "AMBIGUOUS",
                          "{\"margin\":" + std::to_string(wm_keyed.margin) +
                              ",\"sim\":" + std::to_string(wm_keyed.best_similarity) + "}",
                          "", diag::EvidenceOrigin::Observed);
      }
    }
  }
  if (input.override_wm_output) {
    wm_keyed.content = input.substituted_wm_value;
    wm_keyed.found = !input.substituted_wm_value.empty();
    wm_keyed.ambiguous = false;
    wm_keyed.has_conflict = false;
    if (wm_keyed.found && wm_keyed.confidence <= 0.0) wm_keyed.confidence = 0.90;
    if (wm_keyed.found && wm_keyed.best_similarity <= 0.0) wm_keyed.best_similarity = 0.95;
    out.wm_retrieval_hit = wm_keyed.found;
  }

  // Stage 3: WorldModelPrior + Neural Forward Pass + Concept Resonance + Pre-Decision Active Hyp
  if (input.record_decision_trace) {
    trace.stage_sequence.push_back(static_cast<std::uint8_t>(DecisionStage::WorldModelPrior));
  }
  math::Vector cfc_pred(cfg_.target_dim, 0.0);
  if (input.use_cfc_pathway) {
    cfc_core_.predict_output(input.observation, input.dt, cfc_pred);
  } else {
    cfc_core_.step(input.observation, input.dt, cfc_pred);
  }
  math::Vector latent_state = cfc_core_.hidden_state();

  math::Vector spike_pred(cfg_.target_dim, 0.0);
  if (input.use_spiking_pathway) {
    eprop_core_.step(input.observation, spike_pred);
  }
  out.spiking_firing_rate = input.use_spiking_pathway ? eprop_core_.last_firing_rate() : 0.0;

  math::Vector pc_pred(cfg_.target_dim, 0.0);
  pc_net_.predict(input.observation, pc_pred);

  const double inv_pc = 1.0 / ((pc_err_ema_ + 1e-3) * (pc_err_ema_ + 1e-3));
  const double inv_sp = input.use_spiking_pathway
                            ? (1.0 / ((eprop_err_ema_ + 1e-3) * (eprop_err_ema_ + 1e-3)))
                            : 0.0;
  const double inv_cf = input.use_cfc_pathway
                            ? (1.0 / ((cfc_err_ema_ + 1e-3) * (cfc_err_ema_ + 1e-3)))
                            : 0.0;
  const double inv_sum = std::max(1e-9, inv_pc + inv_sp + inv_cf);
  const double w_pc = inv_pc / inv_sum;
  const double w_sp = inv_sp / inv_sum;
  const double w_cf = inv_cf / inv_sum;

  out.pc_weight = w_pc;
  out.spiking_weight = w_sp;
  out.cfc_weight = w_cf;

  math::Vector neural_pred(cfg_.target_dim, 0.0);
  for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
    neural_pred[d] = w_pc * pc_pred[d] + w_sp * spike_pred[d] + w_cf * cfc_pred[d];
  }

  if (input.prev_action.size() == cfg_.action_dim && has_prev_obs_) {
    if (input.enable_plasticity && ec.allow(ec.feedback_to_models)) {
      world_model_.observe_and_learn(input.prev_action, input.observation, input.prev_reward,
                                     input.dt, input.base_lr * 0.25);
    } else {
      if (input.allow_online_hazard_recording && !input.goal_obs.empty() &&
          ec.allow(ec.feedback_to_models)) {
        world_model_.record_empirical_observation(prev_obs_, input.prev_action,
                                                  input.observation, input.prev_reward);
      }
      world_model_.observe(input.prev_action, input.observation, input.dt);
    }
  } else {
    world_model_.observe_initial(input.observation);
  }
  const double prior_std = world_model_.estimate_prior_uncertainty();
  const double ep_kl = world_model_.epistemic_novelty(input.observation);
  out.epistemic_uncertainty =
      prior_std + 0.2 * std::tanh(ep_kl) + (dam_det.has_conflict ? 0.12 : 0.0);
  if (wm_keyed.has_conflict) {
    out.epistemic_uncertainty += 0.12;
  } else if (wm_keyed.ambiguous) {
    out.epistemic_uncertainty += 0.06;
  }
  if (input.record_decision_trace) {
    trace.world_model_refs.push_back("world_model_step_" + std::to_string(step_count_));
  }

  const double obs_jump =
      has_prev_obs_ ? std::sqrt(sq_dist(input.observation, prev_obs_)) : 0.0;
  const double transition_nov = std::tanh(ep_kl) + 0.25 * std::tanh(obs_jump);
  double concept_sim = 0.0;
  bool concept_minted = false;
  bool vsa_bound = false;
  out.active_concept_id = match_or_form_concept(
      input.observation, latent_state, nullptr, input.concept_resonance_threshold,
      input.allow_concept_minting, transition_nov, concept_sim, concept_minted, vsa_bound,
      input.allow_wm_write);
  out.has_active_concept = !concepts_.empty();
  out.concept_minted = concept_minted;
  out.concept_similarity = concept_sim;
  out.used_vsa_binding = vsa_bound;
  if (cfg_.enable_mkb_cognitive_coupling) {
    if (out.has_active_concept && out.active_concept_id < concepts_.size()) {
      if (const auto* mc = mkb_store_.find_by_prototype(concepts_[out.active_concept_id].id)) {
        out.active_mkb_concept_id = mc->concept_id;
      }
    }
    const std::vector<double> obs_vec_q(input.observation.data(),
                                        input.observation.data() + input.observation.size());
    const auto mg = mkb_gate_.evaluate_observation(mkb_store_, obs_vec_q, 0, false);
    out.mkb_gate_used = true;
    out.mkb_epistemic_state = mg.state;
    out.mkb_contradiction_status = mg.contradiction_status;
    out.mkb_conflict_groups = mg.contradiction.conflict_group_ids.size();
    out.mkb_conflict_sources = mg.contradiction.distinct_sources;
    out.mkb_conflict_provenance_ids = mg.contradiction.provenance_experience_ids;
    out.mkb_unified_uncertainty = mg.unified_uncertainty;

    const mkb::BinaryConceptId query_cid =
        (out.active_mkb_concept_id != mkb::kInvalidMkbId) ? out.active_mkb_concept_id
                                                          : mg.concept_id;
    if (out.active_mkb_concept_id == mkb::kInvalidMkbId && mg.matched) {
      out.active_mkb_concept_id = mg.concept_id;
    }

    out.mkb_flow_trace.mkb_lookup_performed = true;
    out.mkb_flow_trace.concept_id = query_cid;

    if (query_cid != mkb::kInvalidMkbId) {
      if (input.allow_mkb_attribute_retrieval) {
        out.mkb_attr_result = mkb::MkbCognitiveEngine::query_attributes(
            mkb_store_, query_cid, input.mkb_query_attr_ids);
        out.mkb_flow_trace.attributes_retrieved = out.mkb_attr_result.matched_attributes.size();
        out.mkb_flow_trace.attributes_missing = out.mkb_attr_result.missing_attribute_ids.size();
        if (mkb::is_blocking_contradiction(out.mkb_attr_result.contradiction_status)) {
          out.mkb_contradiction_status = out.mkb_attr_result.contradiction_status;
          out.mkb_epistemic_state = mkb::EpistemicState::Contradictory;
        }
      }
      if (input.allow_mkb_relation_retrieval) {
        out.mkb_rel_result = mkb::MkbCognitiveEngine::query_relations(
            mkb_store_, query_cid, input.mkb_query_relation_type, true);
        out.mkb_flow_trace.relations_retrieved =
            out.mkb_rel_result.outgoing.size() + out.mkb_rel_result.incoming.size();
        if (mkb::is_blocking_contradiction(out.mkb_rel_result.contradiction_status) &&
            !mkb::is_blocking_contradiction(out.mkb_contradiction_status)) {
          out.mkb_contradiction_status = out.mkb_rel_result.contradiction_status;
          out.mkb_epistemic_state = mkb::EpistemicState::Contradictory;
        }
      }
      if (input.allow_mkb_multihop_reasoning &&
          (input.mkb_query_target_concept != mkb::kInvalidMkbId ||
           input.mkb_query_relation_type != mkb::kInvalidMkbId ||
           !out.mkb_rel_result.outgoing.empty())) {
        out.mkb_multihop_result = mkb::MkbCognitiveEngine::reason_multihop(
            mkb_store_, query_cid, input.mkb_query_target_concept,
            input.mkb_query_relation_type, input.mkb_multihop_max_depth, 64, 0.25);
        out.mkb_flow_trace.multihop_paths_explored = out.mkb_multihop_result.expansions_used;
        out.mkb_flow_trace.multihop_hops_used = out.mkb_multihop_result.hops_used;
        out.mkb_flow_trace.multihop_path_found = out.mkb_multihop_result.path_found;
        out.mkb_flow_trace.multihop_cycle_detected = out.mkb_multihop_result.cycle_detected;
        if (out.mkb_multihop_result.conflict_detected) {
          out.mkb_contradiction_status = out.mkb_multihop_result.contradiction_status;
          out.mkb_epistemic_state = mkb::EpistemicState::Contradictory;
          out.mkb_unified_uncertainty =
              std::max(out.mkb_unified_uncertainty, out.mkb_multihop_result.epistemic_uncertainty);
        } else if (out.mkb_multihop_result.ambiguity_detected) {
          if (out.mkb_epistemic_state != mkb::EpistemicState::Contradictory) {
            out.mkb_epistemic_state = mkb::EpistemicState::Ambiguous;
          }
          out.mkb_unified_uncertainty =
              std::max(out.mkb_unified_uncertainty, out.mkb_multihop_result.epistemic_uncertainty);
        }
      }
    }

    if (input.override_mkb_contradiction) {
      out.mkb_contradiction_status = input.substituted_mkb_contradiction;
      if (mkb::is_blocking_contradiction(input.substituted_mkb_contradiction)) {
        out.mkb_epistemic_state = mkb::EpistemicState::Contradictory;
      } else if (input.substituted_mkb_contradiction == mkb::ContradictionStatus::None &&
                 out.mkb_epistemic_state == mkb::EpistemicState::Contradictory) {
        out.mkb_epistemic_state = mkb::EpistemicState::Known;
      }
    }
    out.mkb_flow_trace.contradiction_status = out.mkb_contradiction_status;
  }

  if (diag_ && diag_->is_enabled(diag::Subsystem::Memory, diag::DiagLevel::TRACE,
                                 diag::EventCategory::MemoryOp)) {
    diag::MemoryOpRecord mop;
    mop.op_kind = concept_minted ? "CREATE" : "RETRIEVE";
    mop.store_name = "concepts+dam";
    mop.slot_or_id = "concept_" + std::to_string(out.active_concept_id);
    mop.key_norm = math::l2_norm(input.observation.span());
    mop.similarity = concept_sim;
    mop.salience_after = out.dam_familiarity;
    mop.trigger_op = concept_minted ? "novelty_below_resonance" : "resonance_match";
    diag_->record_memory_op(mop, diag::DiagLevel::TRACE);
  }

  // Pre-decision VSA Knowledge Base retrieval
  reasoning::VsaQueryResult vsa_q;
  bool vsa_queried = false;
  std::string vsa_q_subj = input.query_subject;
  std::string vsa_q_rel = input.query_relation;
  if (input.allow_vsa_retrieval && has_vsa_kb_) {
    if ((vsa_q_subj.empty() || vsa_q_rel.empty()) && out.has_active_concept && !vsa_facts_.empty()) {
      const std::string& active_sym = concepts_[out.active_concept_id].symbol_name;
      for (const auto& f : vsa_facts_) {
        if (f.active && f.subject == active_sym) {
          vsa_q_subj = f.subject;
          vsa_q_rel = f.relation;
          break;
        }
      }
    }
    if (!vsa_q_subj.empty() && !vsa_q_rel.empty()) {
      vsa_q = query_relation_detailed(vsa_q_subj, vsa_q_rel, 5);
      vsa_queried = true;
      if (vsa_q.status != reasoning::VsaQueryStatus::NoMatch) {
        touch_vsa_facts(vsa_q_subj, vsa_q_rel);
      }
      out.vsa_query_status = vsa_q.status;
      out.vsa_candidates = vsa_q.raw_candidates;
      out.vsa_retrieval_symbol = vsa_q.top_symbol;
      out.vsa_retrieval_confidence = vsa_q.calibrated_confidence;
      out.vsa_retrieval_hit = (vsa_q.status == reasoning::VsaQueryStatus::Clear);
      out.vsa_retrieval_ambiguous = (vsa_q.status == reasoning::VsaQueryStatus::Ambiguous);
      out.vsa_retrieval_conflict =
          (vsa_q.status == reasoning::VsaQueryStatus::UnresolvedConflict) || vsa_q.conflict_detected;
      if (vsa_q.status == reasoning::VsaQueryStatus::UnresolvedConflict ||
          vsa_q.status == reasoning::VsaQueryStatus::Ambiguous) {
        out.epistemic_uncertainty += 0.15 * std::max(0.1, 1.0 - vsa_q.similarity_margin);
      }
      if (input.record_decision_trace && vsa_q.status != reasoning::VsaQueryStatus::NoMatch) {
        trace.vsa_refs.push_back(vsa_q_subj + ":" + vsa_q_rel + "->" + vsa_q.top_symbol);
      }
      if (diag_) {
        if (diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::TRACE,
                              diag::EventCategory::MemoryOp)) {
          diag_->emit_event(
              diag::DiagLevel::TRACE, diag::Subsystem::Reasoning, diag::EventCategory::MemoryOp,
              "vsa.retrieve",
              (vsa_q.status == reasoning::VsaQueryStatus::UnresolvedConflict) ? "WARN" : "OK",
              vsa_q_subj + ":" + vsa_q_rel, vsa_q.top_symbol,
              "{\"status\":" + std::to_string(static_cast<int>(vsa_q.status)) +
                  ",\"top_sim\":" + std::to_string(vsa_q.top_similarity) +
                  ",\"margin\":" + std::to_string(vsa_q.similarity_margin) +
                  ",\"conf\":" + std::to_string(vsa_q.calibrated_confidence) + "}",
              "", diag::EvidenceOrigin::Computed);
        }
        if ((vsa_q.status == reasoning::VsaQueryStatus::UnresolvedConflict ||
             vsa_q.status == reasoning::VsaQueryStatus::Ambiguous) &&
            diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::WARN,
                              diag::EventCategory::MemoryOp)) {
          diag_->emit_event(
              diag::DiagLevel::WARN, diag::Subsystem::Reasoning, diag::EventCategory::MemoryOp,
              "vsa.conflict_detected", "WARN", vsa_q_subj + ":" + vsa_q_rel, vsa_q.top_symbol,
              "{\"status\":" + std::to_string(static_cast<int>(vsa_q.status)) +
                  ",\"margin\":" + std::to_string(vsa_q.similarity_margin) +
                  ",\"facts\":" + std::to_string(vsa_q.matching_facts.size()) + "}",
              "", diag::EvidenceOrigin::Observed);
        }
      }
    }
  }

  // Preliminary hypothesis scope selection & evaluation (no target leakage)
  math::Vector initial_pred = neural_pred;
  math::Vector hyp_probe =
      input.has_scalar_probe ? math::Vector(1, input.scalar_probe) : input.observation;
  select_or_create_hyp_scope(hyp_probe, false);
  const bool hyp_usable =
      active_hyp_in_scope_ && !collecting_post_falsification_ &&
      active_hyp_.kind != HypothesisKind::NeuralPredictive &&
      (active_hyp_.rolling_mse < 0.08 || input.has_scalar_probe);
  if (hyp_usable) {
    out.scalar_prediction = active_hyp_.eval_obs(
        hyp_probe, &math_proc_.macro_library(), &math_proc_.learned_operators());
    if (!initial_pred.empty()) {
      initial_pred[0] = out.scalar_prediction;
    }
  } else {
    out.scalar_prediction = neural_pred.empty() ? 0.0 : neural_pred[0];
  }
  const bool hyp_law_active =
      active_hyp_in_scope_ && !collecting_post_falsification_ &&
      active_hyp_.kind != HypothesisKind::NeuralPredictive &&
      active_hyp_.rolling_mse < 0.08;

  // Stage 4: Pre-Decision HypothesisEngine::reason() & PendingPrediction registration
  reasoning::ReasoningResult rres;
  bool rres_valid = false;
  std::uint64_t pending_pred_id = 0;
  const std::uint64_t exp_id =
      (input.experience_id != 0) ? input.experience_id : (next_auto_exp_id_++);
  if (input.allow_hypothesis_reasoning && !reasoning_in_progress_) {
    bool obs_changed = !has_last_reasoned_obs_ || (last_reasoned_obs_.size() != input.observation.size());
    if (!obs_changed) {
      double d2 = 0.0;
      for (std::size_t d = 0; d < input.observation.size(); ++d) {
        const double df = input.observation[d] - last_reasoned_obs_[d];
        d2 += df * df;
      }
      obs_changed = (d2 > 1e-12);
    }
    const bool mkb_info_active =
        cfg_.enable_mkb_cognitive_coupling &&
        (out.mkb_multihop_result.path_found ||
         mkb::is_blocking_contradiction(out.mkb_contradiction_status) ||
         input.mkb_query_target_concept != mkb::kInvalidMkbId ||
         input.mkb_query_relation_type != mkb::kInvalidMkbId);
    const bool has_new_info = obs_changed || dam_det.has_conflict ||
                              wm_keyed.found || out.vsa_retrieval_hit ||
                              mkb_info_active ||
                              !input.reasoning_query_subject.empty() ||
                              !input.query_subject.empty();
    if (has_new_info) {
      if (input.record_decision_trace) {
        trace.stage_sequence.push_back(static_cast<std::uint8_t>(DecisionStage::HypothesisReason));
      }
      reasoning_in_progress_ = true;
      reasoning::ReasoningQuery rq;
      rq.step = step_count_;
      rq.experience_id = exp_id;
      rq.observation = input.observation;
      rq.domain_id = (input.domain_id == "default") ? std::string() : input.domain_id;
      rq.target_query_subject = input.reasoning_query_subject.empty()
                                    ? input.query_subject
                                    : input.reasoning_query_subject;
      rq.target_query_goal = input.reasoning_query_goal;

      if (hyp_engine_.config().enable_memory_retrieval) {
        const bool allow_wm_h = ec.allow(ec.wm_to_hyp) && input.enable_wm_reasoning_hint;
        const bool allow_dam_h = ec.allow(ec.dam_to_hyp);
        const bool allow_cl_h = ec.allow(ec.cl_to_hyp);
        if (wm_keyed.found && !wm_keyed.content.empty()) {
          const std::string wm_fp_h = vec_fp(wm_keyed.content);
          const std::string wm_mode =
              input.override_wm_output
                  ? (input.substituted_wm_tag.empty() ? "substituted" : input.substituted_wm_tag)
                  : "normal";
          if (allow_wm_h) {
            reasoning::MemoryHint wmh;
            wmh.observation = input.observation;
            wmh.outcome = math::Vector(cfg_.target_dim, 0.0);
            for (std::size_t d = 0; d < std::min(cfg_.target_dim, wm_keyed.content.size()); ++d) {
              wmh.outcome[d] = wm_keyed.content[d];
            }
            wmh.source_experience_id = exp_id;
            wmh.store_origin = "wm";
            wmh.source_id = "wm_slot_" + std::to_string(wm_keyed.selected_slot);
            wmh.dependency_group = "wm";
            wmh.origin = "working_memory";
            wmh.reliability = wm_keyed.has_conflict ? 0.30 : std::clamp(wm_keyed.confidence, 0.2, 1.0);
            wmh.has_conflict = wm_keyed.has_conflict;
            wmh.provisional = true;
            rq.memory_hints.push_back(std::move(wmh));
            ++out.reasoning_wm_hints;
            record_flow("working_memory", "hypothesis_engine", wm_fp_h, wm_fp_h,
                        "e_wm_hyp_" + std::to_string(step_count_), wm_keyed.confidence,
                        "wm_hint", true, wm_mode);
          } else {
            record_flow("working_memory", "hypothesis_engine", wm_fp_h, "blocked",
                        "e_wm_hyp_" + std::to_string(step_count_), 0.0,
                        "edge_ablated", false, "edge_cut");
          }
        }
        if (dam_hit && dam_val.size() == cfg_.target_dim &&
            (dam_det.raw_key.size() == cfg_.obs_dim || input.override_dam_output)) {
          if (allow_dam_h) {
            reasoning::MemoryHint dmh;
            dmh.observation =
                (dam_det.raw_key.size() == cfg_.obs_dim) ? dam_det.raw_key : input.observation;
            dmh.outcome = dam_val;
            dmh.source_experience_id = dam_det.matched_id;
            dmh.store_origin = "dam";
            dmh.source_id = "dam_rec_" + std::to_string(dam_det.matched_id);
            dmh.dependency_group = "dam";
            dmh.origin = "dam_recall";
            dmh.reliability = dam_conflict_eff ? 0.30 : std::clamp(dam_det.confidence, 0.2, 1.0);
            dmh.has_conflict = dam_conflict_eff;
            dmh.provisional = true;
            rq.memory_hints.push_back(std::move(dmh));
            ++out.reasoning_dam_hints;
            record_flow("episodic_dam", "hypothesis_engine", dam_out_fp, dam_out_fp,
                        "e_dam_hyp_" + std::to_string(step_count_),
                        std::max(0.01, out.dam_familiarity), "dam_hint", true, dam_mode);
          } else {
            record_flow("episodic_dam", "hypothesis_engine", dam_out_fp, "blocked",
                        "e_dam_hyp_" + std::to_string(step_count_), 0.0,
                        "edge_ablated", false, "edge_cut");
          }
        }
        // Pass similarity-filtered non-conflicting ConsolidationBank hints strictly as provisional
        const auto& cl_recs = cl_bank_.records();
        if (allow_cl_h && !cl_recs.empty()) {
          const double qn = math::l2_norm(input.observation.span());
          const std::size_t odim = cfg_.obs_dim;
          const double* qdata = input.observation.data();
          std::size_t cl_added = 0;
          for (std::size_t i = cl_recs.size(); i-- > 0 && cl_added < 3;) {
            const auto& rec = cl_recs[i];
            if (rec.conflict_status == learning::ConflictStatus::Unresolved ||
                rec.conflict_status == learning::ConflictStatus::ResolvedRejected ||
                (rec.conflict_flag && !rec.conflict_resolved) ||
                rec.observation.size() != odim ||
                rec.target.size() != cfg_.target_dim) {
              continue;
            }
            const double* rdata = rec.observation.data();
            double rn_sq = 0.0;
            double dot_cr = 0.0;
            double dist_sq_cr = 0.0;
            for (std::size_t d = 0; d < odim; ++d) {
              const double rv = rdata[d];
              const double qv = qdata[d];
              const double df = rv - qv;
              rn_sq += rv * rv;
              dot_cr += rv * qv;
              dist_sq_cr += df * df;
            }
            const double rn = std::sqrt(rn_sq);
            const double cos_cr = (qn > 1e-12 && rn > 1e-12) ? (dot_cr / (qn * rn)) : 0.0;
            if (cos_cr >= 0.72 && dist_sq_cr <= 1.2) {
              reasoning::MemoryHint cmh;
              cmh.observation = rec.observation;
              cmh.outcome = rec.target;
              cmh.source_experience_id = rec.record_id;
              cmh.store_origin = "cl_bank";
              cmh.source_id = "cl_bank_" + std::to_string(rec.record_id);
              cmh.dependency_group = "cl_bank_" + std::to_string(rec.task_domain_id);
              cmh.origin = "consolidation_memory";
              cmh.reliability = std::clamp(rec.confidence, 0.2, 1.0);
              cmh.has_conflict = false;
              cmh.provisional = true;
              rq.memory_hints.push_back(std::move(cmh));
              ++cl_added;
            }
          }
        }
        if (hyp_engine_.config().enable_vsa_integration && !vsa_facts_.empty()) {
          if (rq.target_query_subject.empty()) {
            rq.relational_links.reserve(vsa_facts_.size());
            for (const auto& vf : vsa_facts_) {
              if (!vf.active) continue;
              reasoning::RelationalLink lnk;
              lnk.subject = vf.subject;
              lnk.relation = vf.relation;
              lnk.object = vf.object;
              lnk.confidence = vf.confidence;
              lnk.source_id = "vsa_fact_" + std::to_string(vf.id);
              lnk.has_conflict = vf.has_conflict && !vf.resolved;
              rq.relational_links.push_back(std::move(lnk));
              ++out.reasoning_vsa_links;
            }
          } else {
            // Collect only VSA links reachable from target_query_subject within search horizon.
            std::vector<const std::string*> frontier;
            std::vector<const std::string*> next_frontier;
            std::vector<bool> picked(vsa_facts_.size(), false);
            frontier.push_back(&rq.target_query_subject);
            const std::size_t max_bfs_hops = std::min<std::size_t>(
                hyp_engine_.config().branch_max_depth,
                std::min<std::size_t>(hyp_engine_.config().max_reasoning_steps, 6));
            for (std::size_t hop = 0; hop < max_bfs_hops && !frontier.empty(); ++hop) {
              next_frontier.clear();
              for (std::size_t fi = 0; fi < vsa_facts_.size(); ++fi) {
                if (picked[fi] || !vsa_facts_[fi].active) continue;
                const auto& vf = vsa_facts_[fi];
                bool match = false;
                for (const std::string* fn : frontier) {
                  if (vf.subject == *fn) {
                    match = true;
                    break;
                  }
                }
                if (match) {
                  picked[fi] = true;
                  reasoning::RelationalLink lnk;
                  lnk.subject = vf.subject;
                  lnk.relation = vf.relation;
                  lnk.object = vf.object;
                  lnk.confidence = vf.confidence;
                  lnk.source_id = "vsa_fact_" + std::to_string(vf.id);
                  lnk.has_conflict = vf.has_conflict && !vf.resolved;
                  rq.relational_links.push_back(std::move(lnk));
                  ++out.reasoning_vsa_links;
                  next_frontier.push_back(&vf.object);
                }
              }
              frontier.swap(next_frontier);
            }
          }
        }
        if (cfg_.enable_mkb_cognitive_coupling &&
            !mkb::is_blocking_contradiction(out.mkb_contradiction_status)) {
          auto push_mkb_target_hint = [&](mkb::BinaryConceptId tgt_cid, double reliability,
                                          const std::string& origin_tag, mkb::BinaryExperienceId exp_ref) {
            if (tgt_cid == mkb::kInvalidMkbId || !mkb_semantic_decoder_.is_enabled()) return;
            const auto sf = mkb_semantic_decoder_.decode_concept_features(mkb_store_, tgt_cid);
            if (!sf.found || sf.expected_target.size() != cfg_.target_dim) return;
            reasoning::MemoryHint mh;
            // Key relational/multi-hop hints to the target concept's own observation centroid when
            // available so HypothesisEngine does not falsely flag a conflict between f(source)
            // and f(target_of(source, r)).
            if (tgt_cid != out.active_mkb_concept_id && sf.expected_obs.size() == cfg_.obs_dim) {
              mh.observation = math::Vector(cfg_.obs_dim, 0.0);
              for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
                mh.observation[d] = sf.expected_obs[d];
              }
            } else {
              mh.observation = input.observation;
            }
            mh.outcome = math::Vector(cfg_.target_dim, 0.0);
            for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
              mh.outcome[d] = sf.expected_target[d];
            }
            mh.source_experience_id = (exp_ref != mkb::kInvalidMkbId) ? exp_ref : exp_id;
            mh.store_origin = origin_tag;
            mh.source_id = origin_tag + "_c_" + std::to_string(tgt_cid);
            mh.dependency_group = origin_tag;
            mh.origin = origin_tag;
            mh.reliability = std::clamp(reliability, 0.20, 0.98);
            mh.has_conflict = false;
            mh.provisional = true;
            rq.memory_hints.push_back(std::move(mh));
          };
          if (input.allow_mkb_multihop_reasoning && out.mkb_multihop_result.path_found &&
              !out.mkb_multihop_result.conflict_detected &&
              !out.mkb_multihop_result.ambiguity_detected) {
            const mkb::BinaryExperienceId exp_ref =
                out.mkb_multihop_result.provenance_experience_ids.empty()
                    ? mkb::kInvalidMkbId
                    : out.mkb_multihop_result.provenance_experience_ids.front();
            push_mkb_target_hint(out.mkb_multihop_result.target_concept,
                                 out.mkb_multihop_result.chain_confidence,
                                 "mkb_multihop", exp_ref);
            for (const auto& st : out.mkb_multihop_result.path) {
              reasoning::RelationalLink lnk;
              lnk.subject = "mkb_c_" + std::to_string(st.from_concept);
              lnk.relation = "mkb_r_" + std::to_string(st.relation_type);
              lnk.object = "mkb_c_" + std::to_string(st.to_concept);
              lnk.confidence = st.edge_confidence;
              lnk.source_id = "mkb_rel_" + std::to_string(st.relation_id);
              lnk.has_conflict = st.conflicting_edge;
              rq.relational_links.push_back(std::move(lnk));
            }
          } else if (input.allow_mkb_relation_retrieval && !out.mkb_rel_result.has_conflict &&
                     !(input.allow_mkb_multihop_reasoning &&
                       out.mkb_multihop_result.ambiguity_detected) &&
                     (input.mkb_query_relation_type != mkb::kInvalidMkbId ||
                      input.mkb_query_target_concept != mkb::kInvalidMkbId)) {
            const mkb::BinaryRelationRecord* best_r = nullptr;
            for (const auto& r : out.mkb_rel_result.outgoing) {
              if (!r.active || (r.has_conflict && !r.resolved) ||
                  r.polarity == mkb::Polarity::Negated) {
                continue;
              }
              if (input.mkb_query_relation_type != mkb::kInvalidMkbId &&
                  r.relation_type_id != input.mkb_query_relation_type) {
                continue;
              }
              if (input.mkb_query_target_concept != mkb::kInvalidMkbId &&
                  r.target_concept_id != input.mkb_query_target_concept) {
                continue;
              }
              if (!best_r || r.confidence > best_r->confidence) best_r = &r;
            }
            if (best_r) {
              const mkb::BinaryExperienceId exp_ref =
                  best_r->experience_ids.empty() ? mkb::kInvalidMkbId
                                                 : best_r->experience_ids.front();
              push_mkb_target_hint(best_r->target_concept_id, best_r->confidence,
                                   "mkb_1hop_rel", exp_ref);
              reasoning::RelationalLink lnk;
              lnk.subject = "mkb_c_" + std::to_string(best_r->source_concept_id);
              lnk.relation = "mkb_r_" + std::to_string(best_r->relation_type_id);
              lnk.object = "mkb_c_" + std::to_string(best_r->target_concept_id);
              lnk.confidence = best_r->confidence;
              lnk.source_id = "mkb_rel_" + std::to_string(best_r->relation_id);
              lnk.has_conflict = false;
              rq.relational_links.push_back(std::move(lnk));
            }
          } else if (input.allow_mkb_attribute_retrieval &&
                     out.active_mkb_concept_id != mkb::kInvalidMkbId &&
                     !out.mkb_attr_result.has_conflict &&
                     !out.mkb_attr_result.matched_attributes.empty()) {
            push_mkb_target_hint(out.active_mkb_concept_id,
                                 out.mkb_attr_result.mean_confidence,
                                 "mkb_attr_concept", mkb::kInvalidMkbId);
          }
        }
      }
      if (input.enable_world_model_reasoning_hint &&
          hyp_engine_.config().enable_world_model_integration) {
        rq.has_world_model_prediction = true;
        rq.world_model_prediction = neural_pred;
        rq.world_model_uncertainty = std::clamp(0.5 * prior_std + 0.5 * std::tanh(ep_kl), 0.0, 1.0);
        rq.world_model_ref = "world_model_step_" + std::to_string(step_count_);
      }

      rres = hyp_engine_.reason(rq);
      if (cfg_.enable_mkb_cognitive_coupling &&
          (mkb::is_blocking_contradiction(out.mkb_contradiction_status) ||
           (input.allow_mkb_multihop_reasoning && out.mkb_multihop_result.conflict_detected)) &&
          hyp_engine_.config().enable_abstention &&
          hyp_engine_.config().enable_uncertainty_assessment) {
        if (rres.decision != reasoning::AbstentionDecision::ContradictoryEvidence) {
          rres.decision = reasoning::AbstentionDecision::ContradictoryEvidence;
          rres.conflict_detected = true;
          rres.rationale = "mkb_unresolved_conflict";
          rres.uncertainty.knowledge_state = "ContradictoryEvidence";
          rres.calibrated_confidence = std::min(rres.calibrated_confidence, 0.20);
          rres.uncertainty.hypothesis_confidence = rres.calibrated_confidence;
          rres.epistemic_uncertainty = std::max(rres.epistemic_uncertainty, 0.85);
          rres.uncertainty.epistemic_uncertainty = rres.epistemic_uncertainty;
        }
      } else if (cfg_.enable_mkb_cognitive_coupling &&
                 input.allow_mkb_multihop_reasoning &&
                 out.mkb_multihop_result.ambiguity_detected &&
                 !rres.conflict_detected &&
                 hyp_engine_.config().enable_abstention &&
                 hyp_engine_.config().enable_uncertainty_assessment) {
        rres.ambiguity_detected = true;
        rres.epistemic_uncertainty =
            std::max(rres.epistemic_uncertainty, out.mkb_multihop_result.epistemic_uncertainty);
        rres.uncertainty.epistemic_uncertainty = rres.epistemic_uncertainty;
        if (rres.decision != reasoning::AbstentionDecision::ContradictoryEvidence) {
          rres.decision = reasoning::AbstentionDecision::Ambiguous;
          rres.rationale = "mkb_ambiguous_multihop_relation";
          rres.uncertainty.knowledge_state = "Ambiguous";
          rres.calibrated_confidence = std::min(rres.calibrated_confidence, 0.35);
          rres.uncertainty.hypothesis_confidence = rres.calibrated_confidence;
        }
      }
      // Phase 0 (P0.2): Apply the same cold episodic uncertainty calibration in the main
      // deliberate_step() cycle when DAM -> HypothesisEngine is active and not overridden.
      if (ec.allow(ec.dam_to_hyp) && input.allow_dam_retrieval && !input.override_dam_output &&
          input.observation.size() == cfg_.obs_dim && input.observation.is_finite() &&
          hyp_engine_.config().enable_abstention &&
          hyp_engine_.config().enable_uncertainty_assessment) {
        const auto dam_ev = cls_.hippocampus().recall_evidence_summary(input.observation, 0.75, 0.45);
        const double q_norm = math::l2_norm(input.observation.span());
        if (dam_ev.has_conflict) {
          if (rres.decision != reasoning::AbstentionDecision::ContradictoryEvidence) {
            rres.decision = reasoning::AbstentionDecision::ContradictoryEvidence;
            rres.conflict_detected = true;
            rres.rationale = "dam_unresolved_conflict";
            rres.uncertainty.knowledge_state = "ContradictoryEvidence";
            rres.calibrated_confidence = std::min(rres.calibrated_confidence, 0.20);
            rres.uncertainty.hypothesis_confidence = rres.calibrated_confidence;
            rres.epistemic_uncertainty = std::max(rres.epistemic_uncertainty, 0.85);
            rres.uncertainty.epistemic_uncertainty = rres.epistemic_uncertainty;
          }
        } else if ((dam_ev.radial_ood &&
                    (rres.decision != reasoning::AbstentionDecision::Prediction || q_norm > 3.5)) ||
                   (!dam_ev.found && q_norm > 3.5) ||
                   (input.goal_obs.empty() && !dam_ev.found &&
                    !cls_.hippocampus().records().empty() && dam_ev.best_cos < 0.25 &&
                    rres.insufficient_evidence)) {
          rres.ood_detected = true;
          rres.decision = reasoning::AbstentionDecision::OutOfDistribution;
          rres.rationale = dam_ev.radial_ood ? "dam_radial_ood_detected" : "dam_angular_ood_detected";
          rres.uncertainty.knowledge_state = "OutOfDistribution";
          rres.uncertainty.ood_uncertainty = std::max(rres.uncertainty.ood_uncertainty, 0.90);
          rres.calibrated_confidence = std::min(rres.calibrated_confidence, 0.15);
          rres.uncertainty.hypothesis_confidence = rres.calibrated_confidence;
          rres.epistemic_uncertainty = std::max(rres.epistemic_uncertainty, 0.90);
          rres.uncertainty.epistemic_uncertainty = rres.epistemic_uncertainty;
        } else if (rres.decision == reasoning::AbstentionDecision::InsufficientEvidence &&
                   !rres.conflict_detected && !rres.ambiguity_detected && !rres.ood_detected &&
                   dam_ev.found && !dam_ev.ambiguous && !dam_ev.radial_ood &&
                   dam_ev.best_cos >= 0.92 && dam_ev.independent_source_count >= 2 &&
                   dam_ev.mean_confidence >= 0.85 &&
                   dam_ev.consensus_value.size() == cfg_.target_dim) {
          const double ind_factor =
              1.0 - std::exp(-0.65 * static_cast<double>(dam_ev.independent_source_count));
          const double cal_conf = std::clamp(
              dam_ev.mean_confidence * dam_ev.best_cos *
                  (1.0 - rres.uncertainty.ood_uncertainty) * ind_factor,
              0.0, 0.85);
          rres.decision = reasoning::AbstentionDecision::TentativePrediction;
          rres.predicted_outcome = dam_ev.consensus_value;
          rres.insufficient_evidence = false;
          rres.calibrated_confidence = cal_conf;
          rres.uncertainty.hypothesis_confidence = cal_conf;
          rres.uncertainty.evidence_reliability = dam_ev.mean_confidence;
          rres.epistemic_uncertainty = std::clamp(1.0 - cal_conf, 0.15, 0.55);
          rres.uncertainty.epistemic_uncertainty = rres.epistemic_uncertainty;
          rres.uncertainty.knowledge_state = "Tentative";
          rres.rationale = "corroborated_episodic_memory_tentative";
        }
      }
      rres_valid = true;
      pending_pred_id = hyp_engine_.record_pending_prediction(rq, rres);

      out.reasoning_invoked = true;
      out.reasoning_decision = rres.decision;
      out.reasoning_confidence = rres.calibrated_confidence;
      out.reasoning_epistemic_uncertainty = rres.epistemic_uncertainty;
      out.reasoning_ood_uncertainty = rres.uncertainty.ood_uncertainty;
      out.reasoning_abstained =
          (rres.decision != reasoning::AbstentionDecision::Prediction &&
           rres.decision != reasoning::AbstentionDecision::TentativePrediction &&
           rres.decision != reasoning::AbstentionDecision::Known);
      out.reasoning_winning_hyp_id = rres.winning_hypothesis_id;
      out.reasoning_trace_steps = rres.trace.size();
      out.reasoning_world_model_used = rres.world_model_used;
      out.reasoning_knowledge_state = rres.uncertainty.knowledge_state;
      out.reasoning_pending_pred_id = pending_pred_id;

      if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::DEBUG,
                                     diag::EventCategory::Decision)) {
        for (const auto& ev : rres.events) {
          const diag::DiagLevel lvl = (ev.status == "WARN") ? diag::DiagLevel::WARN
                                                            : diag::DiagLevel::DEBUG;
          diag_->emit_event(lvl, diag::Subsystem::Reasoning, diag::EventCategory::Decision,
                            ev.name, ev.status, ev.subject, ev.reason, ev.payload_json, "",
                            diag::EvidenceOrigin::Computed);
        }
      }

      last_reasoned_obs_ = input.observation;
      has_last_reasoned_obs_ = true;
      reasoning_in_progress_ = false;
    }
  }

  // Stage 4b (Stage 6.4): Typed Multi-Hop Beam Search & Structural Transfer Evaluation
  last_skill_gate_decisions_.clear();
  has_active_transfer_cand_ = false;
  last_executed_skill_idx_ = std::numeric_limits<std::size_t>::max();

  if (input.allow_multi_hop_reasoning &&
      (!input.typed_relations.empty() ||
       (!multi_hop_kb_.edges().empty() && !input.reasoning_query_subject.empty()))) {
    reasoning::MultiHopQuery mq;
    mq.start_node = input.reasoning_query_subject;
    mq.target_goal = input.reasoning_query_goal;
    mq.target_relation = input.query_relation;
    mq.initial_state_tags = input.context_tags;
    mq.active_constraints = input.active_constraints;
    mq.mode = input.multi_hop_mode;
    mq.beam_width = input.multi_hop_beam_width;
    mq.max_depth = input.multi_hop_max_depth;
    mq.max_expansions = input.multi_hop_max_expansions;
    mq.ablation.enable_type_checks = input.allow_type_checks;
    mq.ablation.enable_transitivity_checks = input.allow_transitivity_checks;
    mq.ablation.enable_intermediate_state_tracking = input.allow_intermediate_state_tracking;
    mq.ablation.enable_cycle_dedup = input.allow_multi_hop_cycle_dedup;
    mq.ablation.enable_contradiction_checks = input.allow_multi_hop_contradiction_checks;
    mq.ablation.enable_confidence_propagation = input.allow_multi_hop_confidence_propagation;

    const bool allow_vsa_mh = ec.allow(ec.vsa_to_multihop);
    const auto mh_res = multi_hop_kb_.query(mq, input.typed_relations, allow_vsa_mh ? &vsa_ : nullptr);
    out.multi_hop_invoked = true;
    out.multi_hop_found = mh_res.found;
    out.multi_hop_abstained = mh_res.abstained;
    out.multi_hop_decision = mh_res.decision;
    out.multi_hop_conclusion = mh_res.conclusion_node;
    out.multi_hop_composed_relation = mh_res.composed_relation;
    out.multi_hop_confidence = mh_res.calibrated_confidence;
    out.multi_hop_hops_used = mh_res.hops_used;
    out.multi_hop_nodes_expanded = mh_res.nodes_expanded;
    out.multi_hop_branches_pruned = mh_res.branches_pruned;
    out.multi_hop_cycles_rejected = mh_res.cycles_rejected;
    out.multi_hop_invalid_transitivity_rejected = mh_res.invalid_transitivity_rejected;
    out.multi_hop_type_mismatch_rejected = mh_res.type_mismatch_rejected;
    out.multi_hop_intermediate_states =
        input.override_multihop_states ? input.substituted_multihop_states
                                       : mh_res.final_intermediate_state_tags;
    out.multi_hop_provenance = mh_res.provenance_chain;
    record_flow("vsa_kb", "multi_hop_reasoner", obs_fp,
                allow_vsa_mh ? str_fp(mh_res.conclusion_node) : "blocked",
                "e_vsa_mh_" + std::to_string(step_count_),
                allow_vsa_mh ? mh_res.calibrated_confidence : 0.0,
                "typed_vsa_grounding", allow_vsa_mh, allow_vsa_mh ? "normal" : "edge_cut");

    if (mh_res.contradiction_detected && rres_valid) {
      if (ec.allow(ec.multihop_to_hyp)) {
        rres.conflict_detected = true;
        if (rres.decision == reasoning::AbstentionDecision::Prediction) {
          rres.decision = reasoning::AbstentionDecision::ContradictoryEvidence;
          out.reasoning_abstained = true;
          out.reasoning_decision = rres.decision;
        }
        record_flow("multi_hop_reasoner", "hypothesis_engine",
                    str_fp("contradiction"), str_fp("ContradictoryEvidence"),
                    "e_mh_hyp_" + std::to_string(step_count_), 1.0,
                    "contradiction_propagation", true, "normal");
      } else {
        record_flow("multi_hop_reasoner", "hypothesis_engine",
                    str_fp("contradiction"), "blocked",
                    "e_mh_hyp_" + std::to_string(step_count_), 0.0,
                    "edge_ablated", false, "edge_cut");
      }
    }
  }

  if (input.allow_structural_transfer && !structural_adapter_.schemas().empty() &&
      (input.has_target_structure || !input.typed_relations.empty())) {
    reasoning::StructureGraph tgt_graph =
        input.has_target_structure
            ? input.target_structure
            : reasoning::StructuralAdapter::extract_from_typed_edges(
                  "transient_target", input.domain_id, input.typed_relations);
    if (tgt_graph.domain_id.empty()) tgt_graph.domain_id = input.domain_id;
    active_transfer_cand_ = structural_adapter_.find_best_transfer(
        tgt_graph, input.active_constraints, input.allow_negative_transfer_guard,
        input.allow_transfer_role_mapping);
    if (input.override_transfer_subgoal) {
      active_transfer_cand_.adapted_subgoal_rel = input.substituted_transfer_subgoal;
    }
    has_active_transfer_cand_ = true;

    out.structural_transfer_invoked = true;
    out.transfer_source_schema_id = active_transfer_cand_.source_schema_id;
    out.transfer_decision = active_transfer_cand_.decision;
    out.transfer_validation_passed = active_transfer_cand_.validation_passed;
    out.transfer_surface_similarity = active_transfer_cand_.metrics.surface_similarity;
    out.transfer_structural_similarity = active_transfer_cand_.metrics.structural_similarity;
    out.transfer_functional_equivalence = active_transfer_cand_.metrics.functional_equivalence;
    out.transfer_causal_equivalence = active_transfer_cand_.metrics.causal_equivalence;
    out.negative_transfer_rejected =
        (active_transfer_cand_.decision == reasoning::TransferDecision::RejectNegativeTransfer);
    out.transfer_rejection_reasons = active_transfer_cand_.negative_transfer_reasons;
    out.transfer_role_mapping_applied = active_transfer_cand_.role_mapping_applied;
    out.transfer_dimension_mismatch = active_transfer_cand_.dimension_mismatch;
    out.transfer_scalar_rescaled = active_transfer_cand_.was_scalar_rescaled;
    out.transfer_requires_more_info = active_transfer_cand_.requires_more_info;
    out.transfer_missing_source_roles = active_transfer_cand_.missing_source_roles;
    out.transfer_additional_target_roles = active_transfer_cand_.additional_target_roles;
    out.transfer_unsupported_dimensions = active_transfer_cand_.unsupported_dimensions;
    out.transfer_vector_provenance_count =
        active_transfer_cand_.transform_mapping.provenance.size() +
        active_transfer_cand_.subgoal_mapping.provenance.size();
    if (active_transfer_cand_.requires_more_info) {
      out.info_requested = true;
    }
  }

  // Stage 5: ComputeBaseline (strictly target-free telemetry, adaptive rep, TD(t-1), baseline strategy & prediction)
  if (input.record_decision_trace) {
    trace.stage_sequence.push_back(static_cast<std::uint8_t>(DecisionStage::ComputeBaseline));
  }
  double goal_dist_now = 0.0;
  if (!input.goal_obs.empty() && input.goal_obs.size() == cfg_.obs_dim) {
    double gsq = 0.0;
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      if (world_model_.is_mode_dimension(d)) continue;
      const double diff = input.observation[d] - input.goal_obs[d];
      gsq += diff * diff;
    }
    goal_dist_now = std::sqrt(gsq);
  }
  const double wm_occ_frac =
      static_cast<double>(wm_occ) / static_cast<double>(std::max<std::size_t>(1, cfg_.wm_slots));

  // Target-free residual & surprise proxies (strictly from completed step t-1)
  const math::Vector& pre_err =
      (prev_err_.size() == cfg_.target_dim) ? prev_err_ : math::Vector(cfg_.target_dim, 0.0);
  const double pre_mse_proxy = (obs_count_ > 1) ? err_fast_ema_ : 0.0;
  const double pre_fe_proxy = 0.5 * math::dot(pre_err.span(), pre_err.span());
  const double pre_scalar_err_proxy = pre_err.empty() ? 0.0 : pre_err[0];
  const double pre_surprise_proxy =
      (err_slow_ema_ > 1e-6)
          ? std::clamp((pre_mse_proxy - err_slow_ema_) / std::max(0.05, err_slow_ema_), 0.0, 4.0)
          : 0.0;

  const std::size_t raw_dim_now = rep_encoder_.raw_dim();
  math::Vector raw_telemetry(raw_dim_now, 0.0);
  if (raw_dim_now >= 10) {
    raw_telemetry[0] = out.dam_familiarity;
    raw_telemetry[1] = dam_energy;
    raw_telemetry[2] = out.concept_similarity;
    raw_telemetry[3] = out.spiking_firing_rate;
    raw_telemetry[4] = prior_std;
    raw_telemetry[5] = ep_kl;
    raw_telemetry[6] = pre_fe_proxy;
    raw_telemetry[7] = pre_surprise_proxy;
    raw_telemetry[8] = wm_occ_frac;
    raw_telemetry[9] = goal_dist_now;
  }
  std::size_t cursor = 10;
  for (std::size_t d = 0; d < cfg_.obs_dim && cursor < raw_dim_now; ++d) {
    raw_telemetry[cursor++] = input.observation[d];
  }
  for (std::size_t d = 0; d < cfg_.obs_dim && cursor < raw_dim_now; ++d) {
    raw_telemetry[cursor++] = has_prev_obs_ ? (input.observation[d] - prev_obs_[d]) : 0.0;
  }
  for (std::size_t d = 0; d < cfg_.target_dim && cursor < raw_dim_now; ++d) {
    raw_telemetry[cursor++] = (d < pre_err.size()) ? pre_err[d] : 0.0;
  }
  const std::size_t base_raw_dim = 10 + 2 * cfg_.obs_dim + cfg_.target_dim;
  if (cursor < base_raw_dim) cursor = base_raw_dim;
  for (const auto& pr : discovered_raw_pairs_) {
    if (cursor >= raw_dim_now) break;
    const double a = (pr.first < cfg_.obs_dim) ? input.observation[pr.first] : 0.0;
    const double b = (pr.second < cfg_.obs_dim) ? input.observation[pr.second] : 0.0;
    raw_telemetry[cursor++] = std::tanh(a * b);
  }

  const double exp_mem_acc =
      out.dam_familiarity * mem_fam_acc_ema_ + (1.0 - out.dam_familiarity) * mem_nov_acc_ema_;
  const double mem_vs_neural_adv = std::clamp(exp_mem_acc - neural_acc_ema_, -1.0, 1.0);

  const std::size_t n_hubs_now = cognitive_graph_.hub_count();
  math::Vector hub_signals(n_hubs_now, 0.0);
  hub_signals[0] = std::tanh(math::l2_norm(input.observation.span()));
  hub_signals[1] = std::clamp(1.25 * (out.dam_familiarity - 0.5) + 0.85 * mem_vs_neural_adv, -1.0, 1.0);
  hub_signals[2] = std::tanh(pre_mse_proxy);
  hub_signals[3] = (wm_keyed.found && !wm_keyed.ambiguous && !wm_keyed.has_conflict)
                       ? std::clamp(0.5 * wm_occ_frac + 0.5 * wm_keyed.best_similarity * wm_keyed.confidence,
                                    0.0, 1.0)
                       : wm_occ_frac;
  hub_signals[4] = std::tanh(std::abs(pre_scalar_err_proxy));
  hub_signals[5] = std::tanh(out.epistemic_uncertainty);
  for (std::size_t h = 6; h < n_hubs_now; ++h) {
    const std::size_t role = (h - 6) % 3;
    if (role == 0) {
      hub_signals[h] = std::tanh((err_fast_ema_ - err_slow_ema_) * 2.5);
    } else if (role == 1) {
      hub_signals[h] = std::tanh(std::abs(pre_scalar_err_proxy));
    } else {
      hub_signals[h] = std::tanh(out.epistemic_uncertainty - 0.30);
    }
  }
  const math::Vector topo_mod = cognitive_graph_.forward(hub_signals);

  math::Vector meta_feat;
  double rep_aliasing = 0.0;
  if (input.allow_adaptive_rep && input.enable_plasticity) {
    const double rep_outcome_sig = controller_.last_td_error() + pre_surprise_proxy * 0.5;
    const double rep_lr = 0.05 * std::clamp(1.0 + 0.25 * topo_mod[0], 0.65, 1.35);
    const auto rep_out = rep_encoder_.adapt(raw_telemetry, rep_outcome_sig, rep_lr);
    meta_feat = rep_out.latent_rep;
    rep_aliasing = rep_out.aliasing_score;
    out.active_rep_dim = rep_out.active_dim;
    out.rep_grew = rep_out.grew;
    out.rep_pruned = rep_out.pruned;
    out.rep_recon_error = rep_out.recon_error;
    if (rep_out.grew) {
      controller_.on_representation_dim_grown(rep_out.changed_dim_idx);
    }
    if (diag_ && (rep_out.grew || rep_out.pruned) &&
        diag_->is_enabled(diag::Subsystem::Representation, diag::DiagLevel::DEBUG,
                          diag::EventCategory::StateTransition)) {
      std::string rpl = "{\"active_dim\":" + std::to_string(rep_out.active_dim) +
                        ",\"grew\":" + (rep_out.grew ? "true" : "false") +
                        ",\"pruned\":" + (rep_out.pruned ? "true" : "false") +
                        ",\"recon_err\":" + std::to_string(rep_out.recon_error) + "}";
      diag_->emit_event(diag::DiagLevel::DEBUG, diag::Subsystem::Representation,
                        diag::EventCategory::StateTransition, "representation.resized", "OK",
                        "raw_telemetry", "dim=" + std::to_string(rep_out.active_dim), rpl, "",
                        diag::EvidenceOrigin::Computed);
    }
  } else {
    meta_feat = rep_encoder_.encode(raw_telemetry);
    rep_aliasing = rep_encoder_.aliasing_ema();
    out.active_rep_dim = rep_encoder_.active_dim();
    out.rep_recon_error = rep_encoder_.recon_error_ema();
  }

  const std::size_t ctrl_fdim = make_ctrl_cfg(cfg_).state_feature_dim;
  if (meta_feat.size() != ctrl_fdim) {
    math::Vector resized(ctrl_fdim, 0.0);
    const std::size_t cp = std::min(ctrl_fdim - 6, meta_feat.size());
    for (std::size_t i = 0; i < cp; ++i) resized[i] = meta_feat[i];
    meta_feat = std::move(resized);
  }
  const std::size_t hub_base = ctrl_fdim - 6;
  for (std::size_t h = 0; h < 6; ++h) {
    meta_feat[hub_base + h] = std::tanh(hub_signals[h] + 0.5 * topo_mod[h]);
  }

  // True Temporal TD Update on PREVIOUS transition (s_{t-1}, g_{t-1}, r_{t-1} -> s_t)
  if (has_prev_meta_ && input.enable_plasticity && !input.force_strategy) {
    bool cryst = false;
    out.temporal_td_error = controller_.learn_temporal_continuous(
        prev_meta_feat_, prev_meta_gains_, prev_strat_id_, prev_utility_, meta_feat, false,
        input.allow_strategy_discovery, step_count_, &cryst, &prev_channel_grad_);
    out.strategy_crystallized = cryst;
  }

  // Live dynamic objective pressure (target-free pre-decision)
  const double sig_res = std::tanh(pre_mse_proxy * 2.0);
  const double sig_ig = std::tanh(std::max(0.0, prev_err_fast_for_obj_ - err_fast_ema_) * 4.0);
  const double sig_cu = std::tanh(ep_kl);
  const double sig_st = std::max(
      std::tanh(static_cast<double>(stagnation_streak_) / 12.0),
      (stalled_subgoals_.size() > last_seen_stalled_count_) ? 0.90 : 0.0);
  const double sig_rf = std::tanh(out.rep_recon_error * 2.0);
  const double sig_ct = (active_hyp_.falsification_streak > 0 ||
                         active_hyp_.revisions_count > last_seen_hyp_revs_ ||
                         dam_det.has_conflict || wm_keyed.has_conflict ||
                         out.vsa_retrieval_conflict)
                            ? 1.0
                            : 0.0;
  obj_signal_hist_.push_back({sig_res, sig_ig, sig_cu, sig_st, sig_rf, sig_ct, pre_mse_proxy});
  if (obj_signal_hist_.size() > 24) {
    obj_signal_hist_.erase(obj_signal_hist_.begin());
  }

  double obj_lr_boost = 1.0;
  double obj_explore_boost = 1.0;
  double obj_hyp_urgency = 0.0;
  double obj_replay_boost = 0.0;
  if (input.allow_dynamic_objectives) {
    for (auto& dobj : dynamic_objectives_) {
      if (dobj.resolved) continue;
      dobj.composite_score = dobj.w_residual * sig_res + dobj.w_info_gain * sig_ig +
                             dobj.w_causal_unc * sig_cu + dobj.w_stagnation * sig_st +
                             dobj.w_rep_failure * sig_rf + dobj.w_contradiction * sig_ct;
      if (dobj.composite_score > 0.05) {
        ++dobj.action_impact_count;
        const double drive = std::clamp(dobj.composite_score, 0.15, 1.20);
        if (err_fast_ema_ > err_slow_ema_ * 0.98) {
          obj_lr_boost += (dobj.prof_lr_scale - 1.0) * drive;
        }
        obj_replay_boost += dobj.prof_replay_boost * drive;
        obj_hyp_urgency += dobj.prof_hyp_urgency * drive;
        if (dobj.prof_explore_scale > 1.0) {
          obj_explore_boost += (dobj.prof_explore_scale - 1.0) * drive;
        }
      }
    }
    obj_lr_boost = std::clamp(obj_lr_boost, 1.0, 1.38);
    obj_explore_boost = std::clamp(obj_explore_boost, 1.0, 1.40);
    obj_hyp_urgency = std::clamp(obj_hyp_urgency, 0.0, 0.70);
    obj_replay_boost = std::clamp(obj_replay_boost, 0.0, 0.85);
  }

  // Baseline continuous strategy selection (counterfactual pre-reasoning decision)
  control::ContinuousPolicyDecision baseline_pol_dec;
  if (input.force_strategy) {
    baseline_pol_dec.gains = strategy_to_gains(input.forced_strategy);
    baseline_pol_dec.matched_strategy_id = static_cast<std::size_t>(input.forced_strategy);
  } else {
    const double eff_std = std::clamp(
        (input.meta_exploration + 0.08 * std::tanh(pre_surprise_proxy)) *
            std::clamp(1.0 + 0.20 * topo_mod[5], 0.75, 1.30) * obj_explore_boost,
        0.01, 0.45);
    baseline_pol_dec = controller_.select_continuous_strategy(meta_feat, eff_std, step_count_);
  }
  const double base_g_mem = baseline_pol_dec.gains[0];
  out.baseline_strategy_gains = baseline_pol_dec.gains;
  out.baseline_chosen_strategy = input.force_strategy
                                     ? input.forced_strategy
                                     : gains_to_dominant_summary(baseline_pol_dec.gains);

  // Compute baseline prediction (neural/hyp + DAM/Concept + WM + clear VSA, without HypothesisEngine)
  const math::Vector pre_mem_pred = initial_pred;
  math::Vector baseline_pred = initial_pred;
  const bool dam_usable =
      dam_hit && (out.dam_familiarity > 0.15 || input.override_dam_output) && !dam_conflict_eff &&
      dam_val.size() == cfg_.target_dim;
  const bool concept_resonant =
      input.allow_dam_retrieval && out.has_active_concept &&
      (out.concept_similarity >= input.concept_resonance_threshold) &&
      !(dam_hit && dam_conflict_eff);
  const std::size_t hyp_d_start = (hyp_law_active && cfg_.target_dim > 1) ? 1 : 0;
  const bool allow_multidim_mem = !hyp_law_active || (cfg_.target_dim > 1);
  const bool allow_dam_p = ec.allow(ec.dam_to_pred);
  math::Vector decoded_mkb_target;
  bool used_mkb_decode = false;
  bool mkb_rel_override = false;
  double mkb_decode_blend = std::clamp(base_g_mem, 0.0, 1.0);
  std::string mkb_decode_source = "none";
  if (cfg_.enable_mkb_cognitive_coupling &&
      !mkb::is_blocking_contradiction(out.mkb_contradiction_status) &&
      mkb_semantic_decoder_.is_enabled()) {
    auto copy_expected = [&](const std::vector<double>& src) -> bool {
      if (src.size() != cfg_.target_dim) return false;
      decoded_mkb_target = math::Vector(src.size(), 0.0);
      for (std::size_t d = 0; d < src.size(); ++d) {
        decoded_mkb_target[d] = src[d];
      }
      return true;
    };
    if (input.override_mkb_target && input.substituted_mkb_target.size() == cfg_.target_dim) {
      decoded_mkb_target = input.substituted_mkb_target;
      used_mkb_decode = true;
      mkb_decode_source = "substituted";
    } else if (input.allow_mkb_multihop_reasoning &&
               out.mkb_multihop_result.path_found &&
               !out.mkb_multihop_result.conflict_detected &&
               !out.mkb_multihop_result.ambiguity_detected &&
               (input.mkb_query_target_concept != mkb::kInvalidMkbId ||
                input.mkb_query_relation_type != mkb::kInvalidMkbId)) {
      const auto sf = mkb_semantic_decoder_.decode_concept_features(
          mkb_store_, out.mkb_multihop_result.target_concept);
      if (sf.found && copy_expected(sf.expected_target)) {
        used_mkb_decode = true;
        mkb_rel_override = true;
        mkb_decode_blend = std::clamp(0.45 + 0.45 * out.mkb_multihop_result.chain_confidence, 0.30, 0.92);
        mkb_decode_source = "mkb_multihop_decode";
      }
    } else if (input.allow_mkb_relation_retrieval &&
               !out.mkb_rel_result.has_conflict &&
               !(input.allow_mkb_multihop_reasoning &&
                 out.mkb_multihop_result.ambiguity_detected) &&
               (input.mkb_query_target_concept != mkb::kInvalidMkbId ||
                input.mkb_query_relation_type != mkb::kInvalidMkbId)) {
      const mkb::BinaryRelationRecord* best_r = nullptr;
      for (const auto& r : out.mkb_rel_result.outgoing) {
        if (!r.active || (r.has_conflict && !r.resolved) ||
            r.polarity == mkb::Polarity::Negated) {
          continue;
        }
        if (input.mkb_query_relation_type != mkb::kInvalidMkbId &&
            r.relation_type_id != input.mkb_query_relation_type) {
          continue;
        }
        if (input.mkb_query_target_concept != mkb::kInvalidMkbId &&
            r.target_concept_id != input.mkb_query_target_concept) {
          continue;
        }
        if (!best_r || r.confidence > best_r->confidence) best_r = &r;
      }
      if (best_r) {
        const auto sf = mkb_semantic_decoder_.decode_concept_features(
            mkb_store_, best_r->target_concept_id);
        if (sf.found && copy_expected(sf.expected_target)) {
          used_mkb_decode = true;
          mkb_rel_override = true;
          mkb_decode_blend = std::clamp(0.40 + 0.45 * best_r->confidence, 0.30, 0.88);
          mkb_decode_source = "mkb_1hop_relation_decode";
        }
      }
    } else if (!dam_usable && out.active_mkb_concept_id != mkb::kInvalidMkbId &&
               !(input.allow_mkb_multihop_reasoning &&
                 out.mkb_multihop_result.ambiguity_detected) &&
               out.mkb_epistemic_state != mkb::EpistemicState::Ambiguous) {
      const auto sf = mkb_semantic_decoder_.decode_concept_features(
          mkb_store_, out.active_mkb_concept_id);
      if (sf.found && copy_expected(sf.expected_target)) {
        used_mkb_decode = true;
        if (!concept_resonant && input.allow_mkb_attribute_retrieval &&
            !out.mkb_attr_result.has_conflict &&
            !out.mkb_attr_result.matched_attributes.empty()) {
          mkb_decode_blend = std::clamp(0.35 + 0.45 * out.mkb_attr_result.mean_confidence, 0.30, 0.85);
        }
        mkb_decode_source = "mkb_semantic_decode";
      }
    }
  }
  const bool mkb_attr_or_rel_eligible =
      used_mkb_decode &&
      (mkb_rel_override || base_g_mem > 0.25 ||
       (input.allow_mkb_attribute_retrieval && !out.mkb_attr_result.matched_attributes.empty()));
  if (allow_dam_p && allow_multidim_mem &&
      ((base_g_mem > 0.25 && (dam_usable || concept_resonant)) || mkb_attr_or_rel_eligible)) {
    const math::Vector pred_before_dam = baseline_pred;
    out.used_fast_recall = true;
    if (used_mkb_decode) {
      out.mkb_decoded_prediction_used = true;
      out.mkb_flow_trace.reconstruction_used = true;
      out.mkb_flow_trace.reconstruction_source = mkb_decode_source;
      out.mkb_flow_trace.deliberation_influenced = true;
      out.mkb_flow_trace.deliberation_action_source = mkb_decode_source;
    }
    const math::Vector& mem_target =
        mkb_rel_override
            ? decoded_mkb_target
            : (dam_usable ? dam_val
                          : (used_mkb_decode ? decoded_mkb_target
                                             : concepts_[out.active_concept_id].expected_target));
    const double mem_blend =
        used_mkb_decode ? mkb_decode_blend : std::clamp(base_g_mem, 0.0, 1.0);
    for (std::size_t d = hyp_d_start; d < cfg_.target_dim; ++d) {
      baseline_pred[d] = (1.0 - mem_blend) * baseline_pred[d] + mem_blend * mem_target[d];
    }
    double dam_delta = 0.0;
    for (std::size_t d = hyp_d_start; d < cfg_.target_dim; ++d) {
      const double df = baseline_pred[d] - pred_before_dam[d];
      dam_delta += df * df;
    }
    record_flow("episodic_dam", "prediction", dam_out_fp, vec_fp(baseline_pred),
                "e_dam_pred_" + std::to_string(step_count_), std::sqrt(dam_delta),
                mkb_rel_override ? mkb_decode_source
                                 : (dam_usable ? "dam_fast_recall"
                                               : (used_mkb_decode ? mkb_decode_source : "concept_recall")),
                true, dam_mode);
  } else if (!allow_dam_p && dam_usable) {
    record_flow("episodic_dam", "prediction", dam_out_fp, "blocked",
                "e_dam_pred_" + std::to_string(step_count_), 0.0,
                "edge_ablated", false, "edge_cut");
  }
  const bool allow_wm_p = ec.allow(ec.wm_to_pred);
  if (allow_wm_p && input.allow_wm_retrieval && wm_keyed.found && !wm_keyed.ambiguous &&
      !wm_keyed.has_conflict && allow_multidim_mem && !wm_keyed.content.empty()) {
    const math::Vector pred_before_wm = baseline_pred;
    const double wm_w = std::clamp(
        wm_keyed.confidence * wm_keyed.best_similarity * (0.40 + 0.40 * base_g_mem), 0.0, 0.75);
    const std::size_t n_blend = std::min(cfg_.target_dim, wm_keyed.content.size());
    for (std::size_t d = hyp_d_start; d < n_blend; ++d) {
      baseline_pred[d] = (1.0 - wm_w) * baseline_pred[d] + wm_w * wm_keyed.content[d];
    }
    out.wm_used_in_prediction = true;
    out.used_fast_recall = true;
    double wm_delta = 0.0;
    for (std::size_t d = hyp_d_start; d < n_blend; ++d) {
      const double df = baseline_pred[d] - pred_before_wm[d];
      wm_delta += df * df;
    }
    record_flow("working_memory", "prediction", vec_fp(wm_keyed.content), vec_fp(baseline_pred),
                "e_wm_pred_" + std::to_string(step_count_), std::sqrt(wm_delta),
                "wm_blend", true,
                input.override_wm_output
                    ? (input.substituted_wm_tag.empty() ? "substituted" : input.substituted_wm_tag)
                    : "normal");
  } else if (!allow_wm_p && wm_keyed.found && !wm_keyed.content.empty()) {
    record_flow("working_memory", "prediction", vec_fp(wm_keyed.content), "blocked",
                "e_wm_pred_" + std::to_string(step_count_), 0.0,
                "edge_ablated", false, "edge_cut");
  }
  const bool allow_vsa_p = ec.allow(ec.vsa_to_pred);
  if (allow_vsa_p && vsa_queried && vsa_q.status == reasoning::VsaQueryStatus::Clear &&
      allow_multidim_mem) {
    math::Vector sym_eff;
    if (lookup_symbol_effect(vsa_q.top_symbol, sym_eff)) {
      const double vw = std::clamp(0.45 * vsa_q.calibrated_confidence, 0.0, 0.45);
      const std::size_t n_blend = std::min(cfg_.target_dim, sym_eff.size());
      for (std::size_t d = hyp_d_start; d < n_blend; ++d) {
        baseline_pred[d] = (1.0 - vw) * baseline_pred[d] + vw * sym_eff[d];
      }
      out.vsa_used_in_prediction = true;
      out.used_vsa_binding = true;
    }
  }
  out.baseline_prediction = baseline_pred;

  // Stage 6: SelectFinalDecision (HypothesisEngine fusion, Safe Abstention Policy & gain modulation)
  if (input.record_decision_trace) {
    trace.stage_sequence.push_back(static_cast<std::uint8_t>(DecisionStage::SelectFinalDecision));
  }
  control::ContinuousPolicyDecision pol_dec = baseline_pol_dec;
  math::Vector final_pred = baseline_pred;
  std::string decision_change_reason = "no_change_within_tolerance";

  if (rres_valid) {
    if (input.override_hyp_output) {
      rres.predicted_outcome = input.substituted_hyp_value;
      rres.decision = reasoning::AbstentionDecision::Prediction;
      out.reasoning_abstained = false;
    }
    const bool allow_hyp_p = ec.allow(ec.hyp_to_pred) && input.apply_reasoning_to_decision;
    if (allow_hyp_p) {
      const math::Vector pred_before_hyp = final_pred;
      out.reasoning_applied_to_decision = true;
      const bool has_conflict_signal = rres.conflict_detected || out.dam_conflict_detected ||
                                       out.wm_retrieval_conflict || out.vsa_retrieval_conflict;
      const bool active_hazard_abstain =
          (rres.decision == reasoning::AbstentionDecision::OutOfDistribution ||
           rres.decision == reasoning::AbstentionDecision::ContradictoryEvidence ||
           rres.decision == reasoning::AbstentionDecision::Ambiguous ||
           rres.decision == reasoning::AbstentionDecision::NoiseSuspected ||
           rres.decision == reasoning::AbstentionDecision::Abstain ||
           (rres.decision == reasoning::AbstentionDecision::InsufficientEvidence &&
            has_conflict_signal));
      const bool cold_start_insufficient =
          (rres.decision == reasoning::AbstentionDecision::InsufficientEvidence) &&
          !has_conflict_signal;

      if (!out.reasoning_abstained) {
        if (rres.predicted_outcome.size() == cfg_.target_dim && rres.predicted_outcome.is_finite()) {
          const double base_w =
              (rres.decision == reasoning::AbstentionDecision::Prediction)
                  ? (0.35 + 0.50 * rres.calibrated_confidence)
                  : (0.15 + 0.35 * rres.calibrated_confidence);
          double rw = std::clamp(base_w, 0.10, input.reasoning_prediction_max_weight);
          const double neural_var_ema =
              w_pc * pc_err_ema_ + w_sp * eprop_err_ema_ + w_cf * cfc_err_ema_;
          if (obs_count_ > 20 && neural_var_ema < 0.08) {
            const double h_var =
                std::max(0.02, rres.epistemic_uncertainty * rres.epistemic_uncertainty);
            const double n_var = std::max(0.005, neural_var_ema);
            const double prec_w = n_var / (n_var + h_var);
            rw = std::clamp(std::min(rw, prec_w), 0.05, input.reasoning_prediction_max_weight);
          }
          if (hyp_law_active && cfg_.target_dim <= 1) {
            rw = std::min(rw, 0.12);
          }
          for (std::size_t d = hyp_d_start; d < cfg_.target_dim; ++d) {
            final_pred[d] = (1.0 - rw) * final_pred[d] + rw * rres.predicted_outcome[d];
          }
          double hyp_delta = 0.0;
          for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
            const double df = final_pred[d] - pred_before_hyp[d];
            hyp_delta += df * df;
          }
          record_flow("hypothesis_engine", "prediction", vec_fp(rres.predicted_outcome),
                      vec_fp(final_pred), "e_hyp_pred_" + std::to_string(step_count_),
                      std::sqrt(hyp_delta), "hypothesis_fusion", true,
                      input.override_hyp_output
                          ? (input.substituted_hyp_tag.empty() ? "substituted" : input.substituted_hyp_tag)
                          : "normal");
        }
        if (!input.force_strategy) {
          if (rres.decision == reasoning::AbstentionDecision::Prediction) {
            pol_dec.gains[3] = std::min(1.0, pol_dec.gains[3] + 0.10 * rres.calibrated_confidence);
            pol_dec.gains[1] = std::min(1.0, pol_dec.gains[1] + 0.05 * rres.calibrated_confidence);
          } else {
            pol_dec.gains[3] = std::max(pol_dec.gains[3], 0.30);
          }
        }
        decision_change_reason =
            (rres.decision == reasoning::AbstentionDecision::Prediction)
                ? "hypothesis_prediction_and_strategy_fused"
                : "tentative_hypothesis_and_strategy_fused";
      } else if (active_hazard_abstain) {
        out.decision_abstention_applied = true;
        out.info_requested = input.request_more_info_on_abstain;
        const bool clean_familiar_noise_only =
            (rres.decision == reasoning::AbstentionDecision::NoiseSuspected) &&
            !has_conflict_signal && dam_usable && (out.dam_familiarity > 0.5);
        const bool neural_converged_noise_only =
            (rres.decision == reasoning::AbstentionDecision::NoiseSuspected) &&
            !has_conflict_signal && (obs_count_ > 20) &&
            ((w_pc * pc_err_ema_ + w_sp * eprop_err_ema_ + w_cf * cfc_err_ema_) < 0.06);
        if (!hyp_law_active && !clean_familiar_noise_only && !neural_converged_noise_only) {
          if (rres.decision == reasoning::AbstentionDecision::OutOfDistribution ||
              rres.decision == reasoning::AbstentionDecision::ContradictoryEvidence) {
            final_pred = pre_mem_pred;
            if (rres.epistemic_uncertainty > 0.7 || rres.uncertainty.ood_uncertainty > 0.5) {
              out.wm_used_in_prediction = false;
              out.vsa_used_in_prediction = false;
            }
          } else {
            for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
              final_pred[d] = 0.25 * baseline_pred[d] + 0.75 * pre_mem_pred[d];
            }
            if (wm_keyed.has_conflict || wm_keyed.ambiguous) out.wm_used_in_prediction = false;
            if (out.vsa_retrieval_conflict || out.vsa_retrieval_ambiguous) {
              out.vsa_used_in_prediction = false;
            }
          }
        }
        if (!input.force_strategy && !clean_familiar_noise_only) {
          const double mem_damp =
              (rres.decision == reasoning::AbstentionDecision::OutOfDistribution ||
               rres.decision == reasoning::AbstentionDecision::ContradictoryEvidence)
                  ? 0.30
                  : 0.45;
          pol_dec.gains[0] *= mem_damp;
          pol_dec.gains[2] *= 0.65;
          pol_dec.gains[3] = std::max(pol_dec.gains[3], 0.55);
          pol_dec.gains[5] = std::max(pol_dec.gains[5], 0.50);
        }
        if (input.allow_decision_deferral && !clean_familiar_noise_only) {
          out.action_deferred = true;
        }
        decision_change_reason =
            std::string("safe_abstention_") + reasoning::abstention_decision_name(rres.decision);
      } else if (cold_start_insufficient) {
        out.info_requested = input.request_more_info_on_abstain;
        if (!input.force_strategy && input.enable_plasticity) {
          pol_dec.gains[3] = std::max(pol_dec.gains[3], 0.35);
          pol_dec.gains[5] = std::max(pol_dec.gains[5], 0.28);
        }
        if (input.defer_action_on_insufficient_evidence && input.allow_decision_deferral) {
          out.decision_abstention_applied = true;
          out.action_deferred = true;
          decision_change_reason = "insufficient_evidence_deferred";
        } else {
          decision_change_reason = "cold_start_info_request";
        }
      }
    } else {
      decision_change_reason = "ablation_arm_j_reasoning_disabled";
    }
  } else if (cfg_.enable_mkb_cognitive_coupling &&
             (mkb::is_blocking_contradiction(out.mkb_contradiction_status) ||
              (input.allow_mkb_multihop_reasoning &&
               (out.mkb_multihop_result.conflict_detected ||
                out.mkb_multihop_result.ambiguity_detected)))) {
    out.decision_abstention_applied = true;
    out.info_requested = input.request_more_info_on_abstain;
    if (input.allow_decision_deferral) {
      out.action_deferred = true;
    }
    decision_change_reason =
        (input.allow_mkb_multihop_reasoning && out.mkb_multihop_result.ambiguity_detected &&
         !out.mkb_multihop_result.conflict_detected &&
         !mkb::is_blocking_contradiction(out.mkb_contradiction_status))
            ? "mkb_ambiguity_abstention"
            : "mkb_contradiction_abstention";
  }

  out.strategy_gains = pol_dec.gains;
  out.matched_strategy_id = pol_dec.matched_strategy_id;
  out.strategy_library_size = controller_.strategy_library().size();
  out.chosen_strategy = input.force_strategy ? input.forced_strategy
                                             : gains_to_dominant_summary(pol_dec.gains);
  if (!final_pred.empty() && !hyp_law_active) {
    out.scalar_prediction = final_pred[0];
  }

  if (diag_ && diag_->is_enabled(diag::Subsystem::Metacognition, diag::DiagLevel::DEBUG,
                                 diag::EventCategory::Decision)) {
    static constexpr const char* kGainNames[6] = {"g_mem", "g_pred", "g_sim",
                                                  "g_hyp", "g_replay", "g_explore"};
    diag::DecisionTraceRecord dtr;
    dtr.selection_criterion = input.force_strategy ? "forced_strategy" : "continuous_actor_critic_gains";
    dtr.prediction_inputs_json = "{\"pre_mse_proxy\":" + std::to_string(pre_mse_proxy) +
                                 ",\"dam_fam\":" + std::to_string(out.dam_familiarity) +
                                 ",\"ep_unc\":" + std::to_string(out.epistemic_uncertainty) +
                                 ",\"reason_applied\":" +
                                 std::string(out.reasoning_applied_to_decision ? "true" : "false") + "}";
    double best_gain = -1.0;
    std::size_t best_idx = 0;
    for (std::size_t k = 0; k < pol_dec.gains.size(); ++k) {
      const std::string lbl = (k < 6) ? kGainNames[k] : ("dyn_ch_" + std::to_string(k));
      dtr.candidate_labels.push_back(lbl);
      dtr.candidate_scores.push_back(pol_dec.gains[k]);
      dtr.candidate_constraints_ok.push_back(pol_dec.gains[k] >= 0.0 && pol_dec.gains[k] <= 1.0);
      dtr.rejected_reasons.push_back("");
      if (pol_dec.gains[k] > best_gain) {
        best_gain = pol_dec.gains[k];
        best_idx = k;
      }
    }
    dtr.selected_index = best_idx;
    dtr.selected_label = (best_idx < dtr.candidate_labels.size()) ? dtr.candidate_labels[best_idx] : "none";
    dtr.confidence = std::clamp(best_gain, 0.0, 1.0);
    diag_->record_decision(diag::Subsystem::Metacognition, dtr, diag::DiagLevel::DEBUG);
  }

  const double g_mem = pol_dec.gains[0];
  const double g_pred = pol_dec.gains[1];
  const double g_sim = pol_dec.gains[2];
  const double g_hyp = pol_dec.gains[3];
  const double g_replay = pol_dec.gains[4];
  const double g_explore = pol_dec.gains[5];

  double dyn_ch_lr_mod = 1.0;
  double dyn_ch_hyp_mod = 0.0;
  double dyn_ch_replay_mod = 0.0;
  for (std::size_t k = control::kNumCognitiveGains; k < pol_dec.gains.size(); ++k) {
    const double centered = pol_dec.gains[k] - 0.5;
    const double hub_fb = (k < topo_mod.size()) ? (0.12 * topo_mod[k]) : 0.0;
    if ((k - control::kNumCognitiveGains) % 3 == 0) {
      dyn_ch_lr_mod += 0.20 * std::max(0.0, centered) + 0.06 * std::max(0.0, hub_fb);
    } else if ((k - control::kNumCognitiveGains) % 3 == 1) {
      dyn_ch_hyp_mod += 0.22 * std::max(0.0, centered) + 0.05 * std::max(0.0, hub_fb);
    } else {
      dyn_ch_replay_mod += 0.25 * std::max(0.0, centered) + 0.06 * std::max(0.0, hub_fb);
    }
  }
  dyn_ch_lr_mod = std::clamp(dyn_ch_lr_mod, 1.0, 1.25);
  dyn_ch_replay_mod = std::clamp(dyn_ch_replay_mod, 0.0, 0.55);

  // Stage 6b: World Model Simulation & Autonomous Subgoal Formation / Execution (uses modulated g_sim)
  double sim_progress = 0.0;
  if (!input.goal_obs.empty() && input.goal_obs.size() == cfg_.obs_dim) {
    const bool new_goal_episode = !has_prev_goal_dist_;
    const double r_std_wm = world_model_.reward_std();
    const bool sharp_neg_reward =
        (input.prev_action.size() == cfg_.action_dim) &&
        (input.prev_reward < std::min(-2.2, world_model_.reward_mean() - 1.8 * r_std_wm));
    const bool mode_flipped =
        has_prev_subgoal_obs_ &&
        world_model_.has_mode_transition_between(prev_subgoal_obs_, input.observation);

    auto spatial_dist = [&](const math::Vector& a, const math::Vector& b) -> double {
      double sq = 0.0;
      std::size_t slow_cnt = 0;
      for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
        if (world_model_.is_mode_dimension(d)) continue;
        if (world_model_.dim_weight(d) > 0.5) {
          const double diff = a[d] - b[d];
          sq += diff * diff;
          ++slow_cnt;
        }
      }
      if (slow_cnt == 0) {
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          if (world_model_.is_mode_dimension(d)) continue;
          const double diff = a[d] - b[d];
          sq += diff * diff;
        }
      }
      return std::sqrt(sq);
    };

    auto advance_waypoint = [&]() {
      const double direct_goal_risk =
          world_model_.estimate_segment_risk(input.observation, input.goal_obs, 17);
      if (!world_model_.has_mode_transition_between(input.observation, input.goal_obs) &&
          direct_goal_risk < 0.15) {
        planned_waypoints_.clear();
        planned_waypoint_is_switch_.clear();
        waypoint_cursor_ = 0;
        has_active_subgoal_ = false;
        active_subgoal_is_switch_ = false;
        has_prev_subgoal_dist_ = false;
        subgoal_stagnation_steps_ = 0;
        subgoal_active_steps_ = 0;
        return false;
      }

      // Conservative local visibility shortcutting (at most 2 hops ahead, low risk, nearby)
      // so sparse hazard maps never skip topology detours around unseen barriers.
      std::size_t switch_limit = planned_waypoints_.size();
      for (std::size_t k = waypoint_cursor_; k < planned_waypoints_.size(); ++k) {
        const bool sw = (k < planned_waypoint_is_switch_.size()) && planned_waypoint_is_switch_[k];
        if (sw && world_model_.has_mode_transition_between(input.observation, planned_waypoints_[k])) {
          switch_limit = k;
          break;
        }
      }
      const std::size_t local_limit = std::min(switch_limit, waypoint_cursor_ + 3);
      for (std::size_t k = local_limit; k-- > waypoint_cursor_;) {
        const auto& cand = planned_waypoints_[k];
        const double d_cand = spatial_dist(input.observation, cand);
        if (!world_model_.has_mode_transition_between(input.observation, cand) &&
            world_model_.estimate_segment_risk(input.observation, cand, 9) < 0.08 &&
            d_cand > 0.30 && d_cand < 0.90) {
          waypoint_cursor_ = k + 1;
          active_subgoal_ = cand;
          active_subgoal_is_switch_ = false;
          has_active_subgoal_ = true;
          has_prev_subgoal_dist_ = false;
          subgoal_stagnation_steps_ = 0;
          subgoal_active_steps_ = 0;
          return true;
        }
      }

      while (waypoint_cursor_ < planned_waypoints_.size()) {
        const auto& cand = planned_waypoints_[waypoint_cursor_];
        const bool is_sw = (waypoint_cursor_ < planned_waypoint_is_switch_.size()) &&
                           planned_waypoint_is_switch_[waypoint_cursor_];
        ++waypoint_cursor_;
        if (is_sw && !world_model_.has_mode_transition_between(input.observation, cand)) {
          continue;
        }
        if (!is_sw && direct_goal_risk < 0.22 &&
            !world_model_.has_mode_transition_between(input.observation, cand)) {
          continue;
        }
        const double d_sp = spatial_dist(input.observation, cand);
        if ((is_sw && !mode_flipped) || d_sp > 0.35) {
          active_subgoal_ = cand;
          active_subgoal_is_switch_ = is_sw;
          has_active_subgoal_ = true;
          has_prev_subgoal_dist_ = false;
          subgoal_stagnation_steps_ = 0;
          subgoal_active_steps_ = 0;
          return true;
        }
      }
      has_active_subgoal_ = false;
      active_subgoal_is_switch_ = false;
      has_prev_subgoal_dist_ = false;
      subgoal_stagnation_steps_ = 0;
      subgoal_active_steps_ = 0;
      return false;
    };

    // Track progress SEPARATELY toward active_subgoal_ vs final_goal so detour subgoals aren't prematurely aborted!
    if (has_active_subgoal_) {
      ++subgoal_active_steps_;
      double sub_d_sq = 0.0;
      double span_norm = 0.0;
      std::size_t slow_cnt = 0;
      for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
        if (world_model_.is_mode_dimension(d)) continue;
        if (world_model_.dim_weight(d) <= 0.5) continue;
        const double diff = input.observation[d] - active_subgoal_[d];
        sub_d_sq += diff * diff;
        const double std_d = (obs_count_ > 4)
                                 ? std::sqrt(obs_m2_[d] / static_cast<double>(obs_count_ - 1))
                                 : 0.5;
        const double sp = std::max({0.25, std_d, 0.35 * (obs_max_[d] - obs_min_[d])});
        const double nd = diff / sp;
        span_norm += nd * nd;
        ++slow_cnt;
      }
      if (slow_cnt == 0) {
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          const double diff = input.observation[d] - active_subgoal_[d];
          if (!world_model_.is_mode_dimension(d)) {
            sub_d_sq += diff * diff;
          }
          const double std_d = (obs_count_ > 4)
                                   ? std::sqrt(obs_m2_[d] / static_cast<double>(obs_count_ - 1))
                                   : 0.5;
          const double sp = std::max({0.25, std_d, 0.35 * (obs_max_[d] - obs_min_[d])});
          const double nd = diff / sp;
          span_norm += nd * nd;
          ++slow_cnt;
        }
      }
      const double sub_dist_now = std::sqrt(sub_d_sq);
      if (has_prev_subgoal_dist_) {
        if (sub_dist_now > prev_subgoal_dist_ - 0.025) {
          ++subgoal_stagnation_steps_;
        } else {
          subgoal_stagnation_steps_ = 0;
        }
      }
      prev_subgoal_dist_ = sub_dist_now;
      has_prev_subgoal_dist_ = true;

      const double norm_dist =
          std::sqrt(span_norm / static_cast<double>(std::max<std::size_t>(1, slow_cnt)));
      const bool already_in_target_mode =
          active_subgoal_is_switch_ &&
          !world_model_.has_mode_transition_between(input.observation, active_subgoal_);

      // Detect smooth momentum pass-through past an intermediate non-switch waypoint toward next target
      bool passed_intermediate = false;
      if (!active_subgoal_is_switch_ && sub_dist_now < 0.72) {
        const math::Vector& next_tgt =
            (waypoint_cursor_ < planned_waypoints_.size())
                ? planned_waypoints_[waypoint_cursor_]
                : input.goal_obs;
        if (!world_model_.has_mode_transition_between(input.observation, next_tgt) &&
            spatial_dist(input.observation, next_tgt) + 0.05 <
                spatial_dist(active_subgoal_, next_tgt) &&
            world_model_.estimate_segment_risk(input.observation, next_tgt, 7) < 0.8) {
          passed_intermediate = true;
        }
      }

      const bool reached_sub =
          (active_subgoal_is_switch_ && (mode_flipped || already_in_target_mode)) ||
          passed_intermediate ||
          (!active_subgoal_is_switch_ && norm_dist < 0.38 && sub_dist_now < 0.65) ||
          (!active_subgoal_is_switch_ && sub_dist_now < 0.50);
      const bool failed_sub = (subgoal_stagnation_steps_ >= 4) ||
                              (sharp_neg_reward && !active_subgoal_is_switch_ && subgoal_active_steps_ >= 1) ||
                              (sharp_neg_reward && subgoal_active_steps_ >= 2) ||
                              (subgoal_active_steps_ >= 22);

      if (reached_sub) {
        // Reached intermediate subgoal (or triggered causal mode transition) -> advance queue!
        advance_waypoint();
        goal_stagnation_steps_ = 0;
      } else if (failed_sub) {
        if (sharp_neg_reward) {
          if (stalled_subgoals_.size() < 16) {
            stalled_subgoals_.push_back(input.observation);
          }
          // Only blacklist the target subgoal if the hazard occurred right near it
          if (spatial_dist(input.observation, active_subgoal_) < 0.55 &&
              stalled_subgoals_.size() < 16) {
            stalled_subgoals_.push_back(active_subgoal_);
          }
        } else if (stalled_subgoals_.size() < 16) {
          stalled_subgoals_.push_back(active_subgoal_);
        }
        planned_waypoints_.clear();
        planned_waypoint_is_switch_.clear();
        waypoint_cursor_ = 0;
        has_active_subgoal_ = false;
        active_subgoal_is_switch_ = false;
        has_prev_subgoal_dist_ = false;
        subgoal_stagnation_steps_ = 0;
        subgoal_active_steps_ = 0;
        goal_stagnation_steps_ = 6;  // Force immediate replanning on recovery
      }
    } else {
      if (has_prev_goal_dist_) {
        if (goal_dist_now >= 0.28 && (goal_dist_now > prev_goal_dist_ - 0.025 || sharp_neg_reward)) {
          ++goal_stagnation_steps_;
        } else {
          goal_stagnation_steps_ = 0;
        }
      }
    }
    prev_subgoal_obs_ = input.observation;
    has_prev_subgoal_obs_ = true;
    if (has_prev_goal_dist_) {
      sim_progress = prev_goal_dist_ - goal_dist_now;
    }
    prev_goal_dist_ = goal_dist_now;
    has_prev_goal_dist_ = true;

    const double direct_goal_risk_now =
        world_model_.estimate_segment_risk(input.observation, input.goal_obs, 7);
    const bool near_clear_goal = (goal_dist_now < 0.72) && (direct_goal_risk_now < 0.5) &&
                                 world_model_.goal_mode_satisfied(input.observation, input.goal_obs);
    if (near_clear_goal && has_active_subgoal_ && !active_subgoal_is_switch_) {
      has_active_subgoal_ = false;
      active_subgoal_is_switch_ = false;
      planned_waypoints_.clear();
      planned_waypoint_is_switch_.clear();
      waypoint_cursor_ = 0;
    }

    const bool need_sim = (g_sim > 0.20) || input.allow_autonomous_subgoals;
    if (need_sim) {
      out.used_world_model_sim = true;
      const bool replan_budget_ok =
          (subgoal_replans_ < 6) ||
          (subgoal_replans_ < 10 && (sharp_neg_reward || goal_stagnation_steps_ >= 5));
      const bool should_replan =
          input.allow_autonomous_subgoals && !has_active_subgoal_ && !near_clear_goal &&
          replan_budget_ok &&
          (new_goal_episode || (goal_dist_now >= 0.28 && (goal_stagnation_steps_ >= 4 || sharp_neg_reward)));
      if (should_replan) {
        ++subgoal_replans_;
        bool graph_said_direct_clear = false;
        // First query deterministic domain-agnostic Episodic Transition Topology Graph (multi-route Dijkstra)
        const auto gpath = world_model_.plan_graph_waypoints(
            input.observation, input.goal_obs, stalled_subgoals_, 0.42);
        if (gpath.found && !gpath.waypoints.empty()) {
          planned_waypoints_.clear();
          planned_waypoint_is_switch_.clear();
          waypoint_cursor_ = 0;
          // Prioritize the exact switch target node if a rare discrete transition is required,
          // then follow spaced intermediate nodes to the goal.
          std::size_t switch_idx = gpath.waypoints.size();
          for (std::size_t k = 0; k < gpath.waypoints.size(); ++k) {
            if (k < gpath.is_switch_target.size() && gpath.is_switch_target[k]) {
              switch_idx = k;
              break;
            }
          }
          if (switch_idx < gpath.waypoints.size()) {
            planned_waypoints_.push_back(gpath.waypoints[switch_idx]);
            planned_waypoint_is_switch_.push_back(true);
            for (std::size_t k = switch_idx + 1; k < gpath.waypoints.size(); ++k) {
              planned_waypoints_.push_back(gpath.waypoints[k]);
              planned_waypoint_is_switch_.push_back(false);
            }
          } else {
            for (std::size_t k = 0; k < gpath.waypoints.size(); ++k) {
              if (planned_waypoints_.empty() || k + 1 == gpath.waypoints.size() ||
                  spatial_dist(planned_waypoints_.back(), gpath.waypoints[k]) >= 0.35 ||
                  world_model_.estimate_segment_risk(planned_waypoints_.back(), gpath.waypoints[k],
                                                     5) >= 0.25) {
                planned_waypoints_.push_back(gpath.waypoints[k]);
                planned_waypoint_is_switch_.push_back(false);
              }
            }
          }
          // Only bypass graph plan if direct path to goal is truly hazard-free
          if (switch_idx < gpath.waypoints.size() ||
              world_model_.estimate_segment_risk(input.observation, input.goal_obs, 17) >= 0.25) {
            if (advance_waypoint()) {
              goal_stagnation_steps_ = 0;
            }
          } else {
            planned_waypoints_.clear();
            planned_waypoint_is_switch_.clear();
            waypoint_cursor_ = 0;
            graph_said_direct_clear = true;
          }
        }
        if (!has_active_subgoal_ && !graph_said_direct_clear) {
          const auto sub_res = plan_autonomous_subgoals(
              input.observation, input.goal_obs, 9, input.action_min, input.action_max, input.dt);
          if (sub_res.subgoal_used) {
            active_subgoal_ = sub_res.chosen_subgoal;
            active_subgoal_is_switch_ =
                world_model_.has_mode_transition_between(input.observation, active_subgoal_);
            has_active_subgoal_ = true;
            has_prev_subgoal_dist_ = false;
            subgoal_stagnation_steps_ = 0;
            subgoal_active_steps_ = 0;
            goal_stagnation_steps_ = 0;
            out.planned_action = sub_res.first_action;
          }
        }
      }

      if (out.planned_action.empty()) {
        math::Vector cleaned_tgt = has_active_subgoal_ ? active_subgoal_ : input.goal_obs;
        if (has_active_subgoal_) {
          for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
            if (!world_model_.is_mode_dimension(d) && world_model_.dim_weight(d) <= 0.5) {
              cleaned_tgt[d] = 0.0;
            }
          }
        }
        const bool use_emp_haz = !active_subgoal_is_switch_ && world_model_.has_hazard_samples();
        const std::size_t min_h = near_clear_goal ? 4
                                                  : (use_emp_haz
                                                         ? 7
                                                         : (input.allow_autonomous_subgoals
                                                                ? (has_active_subgoal_ ? 8 : 10)
                                                                : 5));
        const std::size_t h_steps =
            near_clear_goal
                ? 4
                : (use_emp_haz
                       ? 7
                       : std::clamp<std::size_t>(static_cast<std::size_t>(4 + 6.0 * g_sim), min_h, 11));
        const std::size_t n_cand = input.allow_autonomous_subgoals ? 72 : 64;
        const double rew_w = use_emp_haz ? 0.30 : 1.0;
        const auto plan = world_model_.plan_cem_toward_goal(
            cleaned_tgt, near_clear_goal ? 7.5 : (use_emp_haz ? 6.5 : 5.5), h_steps, n_cand,
            10, 4, input.action_min, input.action_max, input.dt, nullptr, nullptr, rew_w, use_emp_haz);
        if (!plan.empty()) {
          out.planned_action = plan[0];
          out.action_source = DeliberationResult::ActionSource::CemPlanner;
          out.action_arbitration_reason = "cem_world_model_default";
        }
      } else if (out.action_source == DeliberationResult::ActionSource::None) {
        out.action_source = DeliberationResult::ActionSource::CemPlanner;
        out.action_arbitration_reason = "cem_autonomous_subgoal_default";
      }
      out.autonomous_subgoal_active = has_active_subgoal_;
      out.active_subgoal = has_active_subgoal_ ? active_subgoal_ : input.goal_obs;
    }
  } else if (g_sim > 0.35) {
    out.used_world_model_sim = true;
    if (input.prev_action.size() != cfg_.action_dim) {
      world_model_.observe_initial(input.observation);
    }
    const std::size_t h_steps =
        std::clamp<std::size_t>(static_cast<std::size_t>(2 + 4.0 * g_sim), 2, 6);
    const auto plan = world_model_.plan_cem(h_steps, 24, 5, 2, input.action_min, input.action_max, input.dt);
    if (!plan.empty()) {
      out.planned_action = plan[0];
      out.action_source = DeliberationResult::ActionSource::CemPlanner;
      out.action_arbitration_reason = "cem_world_model_free_plan";
    }
  }

  // Stage 6b.2 (Stage 6.4): Procedural Skill Gating before planning execution
  if (input.allow_procedural_skill_gating && !procedural_skills_.empty() &&
      (!input.goal_obs.empty() || !input.context_tags.empty() ||
       !input.active_constraints.empty() || has_active_transfer_cand_)) {
    SkillGateContext sctx;
    sctx.current_obs = input.observation;
    sctx.goal_obs = input.goal_obs;
    sctx.domain_id = input.domain_id;
    sctx.context_tags = input.context_tags;
    sctx.active_constraints = input.active_constraints;
    const bool allow_mh_plan = ec.allow(ec.multihop_to_planner);
    const bool allow_hyp_plan = ec.allow(ec.hyp_to_planner);
    const bool allow_tr_plan = ec.allow(ec.transfer_to_planner);
    sctx.observed_intermediate_states =
        allow_mh_plan ? out.multi_hop_intermediate_states : std::vector<std::string>{};
    sctx.available_budget = input.available_skill_budget;
    sctx.epistemic_uncertainty =
        (allow_hyp_plan && out.reasoning_invoked) ? out.reasoning_epistemic_uncertainty
                                                  : out.epistemic_uncertainty;
    if (cfg_.enable_mkb_cognitive_coupling && out.mkb_gate_used) {
      sctx.contradiction_status = out.mkb_contradiction_status;
      sctx.contradiction_relevant = true;
      out.mkb_flow_trace.deliberation_influenced = true;
      if (mkb::is_blocking_contradiction(out.mkb_contradiction_status) ||
          out.mkb_epistemic_state == mkb::EpistemicState::Contradictory) {
        sctx.epistemic_uncertainty = std::max(sctx.epistemic_uncertainty, out.mkb_unified_uncertainty);
        sctx.contradiction_detail =
            std::string("mkb_contradiction:") +
            mkb::contradiction_status_name(out.mkb_contradiction_status);
      } else if (out.mkb_epistemic_state == mkb::EpistemicState::Ambiguous) {
        sctx.epistemic_uncertainty = std::max(sctx.epistemic_uncertainty, out.mkb_unified_uncertainty);
        sctx.contradiction_detail = "mkb_ambiguous_evidence";
      } else if (out.mkb_contradiction_status == mkb::ContradictionStatus::Weak) {
        sctx.contradiction_detail = "mkb_weak_contradiction";
      }
    }
    sctx.has_transfer_candidate = allow_tr_plan && has_active_transfer_cand_;
    if (sctx.has_transfer_candidate) {
      sctx.transfer_candidate = active_transfer_cand_;
    }
    if (out.multi_hop_invoked) {
      record_flow("multi_hop_reasoner", "planner_skill_gate",
                  str_fp(out.multi_hop_conclusion),
                  allow_mh_plan ? str_fp(out.multi_hop_conclusion) : "blocked",
                  "e_mh_plan_" + std::to_string(step_count_),
                  allow_mh_plan ? static_cast<double>(out.multi_hop_intermediate_states.size()) : 0.0,
                  "intermediate_states", allow_mh_plan,
                  allow_mh_plan ? (input.override_multihop_states ? "substituted" : "normal") : "edge_cut");
    }
    if (has_active_transfer_cand_) {
      record_flow("structural_transfer", "planner_skill_gate",
                  vec_fp(active_transfer_cand_.adapted_subgoal_rel),
                  allow_tr_plan ? vec_fp(active_transfer_cand_.adapted_subgoal_rel) : "blocked",
                  "e_tr_plan_" + std::to_string(step_count_),
                  allow_tr_plan ? active_transfer_cand_.confidence : 0.0,
                  "transfer_candidate", allow_tr_plan,
                  allow_tr_plan ? (input.override_transfer_subgoal ? "substituted" : "normal") : "edge_cut");
    }
    if (out.reasoning_invoked) {
      record_flow("hypothesis_engine", "planner_skill_gate",
                  str_fp(std::to_string(out.reasoning_epistemic_uncertainty)),
                  allow_hyp_plan ? str_fp(std::to_string(sctx.epistemic_uncertainty)) : "blocked",
                  "e_hyp_plan_" + std::to_string(step_count_),
                  allow_hyp_plan ? sctx.epistemic_uncertainty : 0.0,
                  "epistemic_uncertainty", allow_hyp_plan,
                  allow_hyp_plan ? "normal" : "edge_cut");
    }

    double best_exec_score = -1.0;
    std::size_t best_exec_idx = std::numeric_limits<std::size_t>::max();
    SkillGateDecision best_overall;
    bool has_best_overall = false;

    for (std::size_t si = 0; si < procedural_skills_.size(); ++si) {
      SkillGateDecision gd = evaluate_skill_gate(procedural_skills_[si], sctx);
      ++out.skills_evaluated;
      switch (gd.outcome) {
        case SkillGateOutcome::Approve:
          ++out.skills_approved;
          break;
        case SkillGateOutcome::Adapt:
          ++out.skills_adapted;
          break;
        case SkillGateOutcome::Defer:
          ++out.skills_deferred;
          break;
        case SkillGateOutcome::Reject:
          ++out.skills_rejected;
          break;
        case SkillGateOutcome::RequestMoreInformation:
          ++out.skills_requested_info;
          break;
      }
      if (gd.executable && gd.score > best_exec_score) {
        best_exec_score = gd.score;
        best_exec_idx = si;
      }
      if (!has_best_overall ||
          (gd.executable && !best_overall.executable) ||
          (gd.executable == best_overall.executable && gd.score > best_overall.score)) {
        best_overall = gd;
        has_best_overall = true;
      }
      last_skill_gate_decisions_.push_back(std::move(gd));
    }

    if (has_best_overall) {
      out.skill_gate_invoked = true;
      if (best_exec_idx < procedural_skills_.size()) {
        const auto& chosen_dec = last_skill_gate_decisions_[best_exec_idx];
        out.skill_gate_outcome = chosen_dec.outcome;
        out.selected_skill_id = chosen_dec.skill_id;
        out.selected_skill_name = chosen_dec.skill_name;
        out.skill_gate_reason = chosen_dec.reason;
        last_executed_skill_idx_ = best_exec_idx;

        // Phase 0 (P0.3): Explicit, traceable priority arbitration between CEM and SkillGate.
        // Validated executable skills can override CEM when safe & high-confidence; otherwise
        // a reliable adapted world-model CEM action is retained with an explicit logged reason.
        if (!input.goal_obs.empty() && !chosen_dec.adapted_first_action.empty() &&
            chosen_dec.adapted_first_action.size() == cfg_.action_dim) {
          const bool has_conflict_sig = out.dam_conflict_detected || out.wm_retrieval_conflict ||
                                        out.vsa_retrieval_conflict ||
                                        mkb::is_blocking_contradiction(out.mkb_contradiction_status) ||
                                        (rres_valid && rres.conflict_detected);
          const bool wm_reliable = world_model_.act_dyn_ready() &&
                                   (world_model_.act_dyn_mse_ema() < 0.025) &&
                                   (world_model_.act_dyn_surge_streak() == 0);
          const bool is_approve = (chosen_dec.outcome == SkillGateOutcome::Approve);
          const bool skill_safe_high =
              is_approve
                  ? (chosen_dec.score >= 0.70 && out.epistemic_uncertainty <= 0.65 &&
                     !has_conflict_sig && !out.reasoning_abstained)
                  : (chosen_dec.score >= 0.68 && out.epistemic_uncertainty <= 0.55 &&
                     !has_conflict_sig && !out.reasoning_abstained);
          const bool skill_eligible =
              is_approve
                  ? (chosen_dec.score >= 0.55 && out.epistemic_uncertainty <= 0.75)
                  : (chosen_dec.score >= 0.60 && out.epistemic_uncertainty <= 0.65);

          if (out.planned_action.empty() && skill_eligible) {
            out.planned_action = chosen_dec.adapted_first_action;
            out.action_source = is_approve ? DeliberationResult::ActionSource::SkillGateApproved
                                           : DeliberationResult::ActionSource::SkillGateAdapted;
            out.action_arbitration_reason = "skill_gate_selected_no_cem_action";
          } else if (!out.planned_action.empty() && skill_safe_high &&
                     (!wm_reliable || is_approve)) {
            out.planned_action = chosen_dec.adapted_first_action;
            out.action_source = is_approve ? DeliberationResult::ActionSource::SkillGateApproved
                                           : DeliberationResult::ActionSource::SkillGateAdapted;
            out.action_arbitration_reason =
                wm_reliable ? "skill_gate_approved_high_confidence_priority"
                            : "skill_gate_preferred_over_uncalibrated_cem";
          } else if (!out.planned_action.empty()) {
            out.action_arbitration_reason =
                wm_reliable ? "cem_retained_reliable_adapted_dynamics"
                            : (has_conflict_sig ? "cem_retained_skill_conflict_or_abstain"
                                                : "cem_retained_skill_below_override_threshold");
          }
        }
        if (!input.goal_obs.empty() && !has_active_subgoal_ &&
            chosen_dec.adapted_rel_subgoal.size() == cfg_.obs_dim) {
          math::Vector sg(cfg_.obs_dim, 0.0);
          for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
            sg[d] = input.observation[d] + chosen_dec.adapted_rel_subgoal[d];
          }
          out.autonomous_subgoal_active = true;
          out.active_subgoal = std::move(sg);
        }
      } else {
        out.skill_gate_outcome = best_overall.outcome;
        out.selected_skill_id = best_overall.skill_id;
        out.selected_skill_name = best_overall.skill_name;
        out.skill_gate_reason = best_overall.reason;
        if (best_overall.outcome == SkillGateOutcome::RequestMoreInformation) {
          out.info_requested = true;
        }
      }
    }
  }

  // Stage 6c: Lock Pre-Outcome Prediction, Strategy & Action (Safe Deferral Scaling Applied Before Outcome!)
  out.baseline_action = out.planned_action;
  if (out.action_deferred && !out.planned_action.empty()) {
    const double act_scale = std::clamp(input.safe_abstention_action_scale, 0.0, 1.0);
    for (std::size_t a = 0; a < out.planned_action.size(); ++a) {
      out.planned_action[a] *= act_scale;
    }
    out.action_source = DeliberationResult::ActionSource::DeferredScaled;
    out.action_arbitration_reason +=
        out.action_arbitration_reason.empty() ? "deferred_scaled" : "|deferred_scaled";
  } else if (out.action_deferred) {
    out.action_source = DeliberationResult::ActionSource::DeferredScaled;
    out.action_arbitration_reason +=
        out.action_arbitration_reason.empty() ? "deferred_no_action" : "|deferred_no_action";
  }
  out.output_prediction = final_pred;
  if (!final_pred.empty() && !hyp_law_active) {
    out.scalar_prediction = final_pred[0];
  }
  auto l2_diff_vec = [](const math::Vector& a, const math::Vector& b) -> double {
    const std::size_t n = std::max(a.size(), b.size());
    double s = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const double va = (i < a.size()) ? a[i] : 0.0;
      const double vb = (i < b.size()) ? b[i] : 0.0;
      const double d = va - vb;
      s += d * d;
    }
    return std::sqrt(s);
  };
  const double pred_delta_l2 = l2_diff_vec(out.output_prediction, out.baseline_prediction);
  const double gains_delta_l2 = l2_diff_vec(pol_dec.gains, out.baseline_strategy_gains);
  const double action_delta_l2 = l2_diff_vec(out.planned_action, out.baseline_action);
  out.decision_changed = (pred_delta_l2 > 1e-6) || (gains_delta_l2 > 1e-6) ||
                         (action_delta_l2 > 1e-6) ||
                         (out.chosen_strategy != out.baseline_chosen_strategy) ||
                         out.decision_abstention_applied || out.action_deferred;
  out.decision_change_reason = decision_change_reason;

  // Snapshot pre-outcome HypothesisEngine IDs before observing ground-truth outcome
  std::vector<std::uint64_t> pre_stage7_hyp_ids;
  std::vector<std::uint64_t> pre_stage7_ev_ids;
  std::uint64_t hyp_rev_before = 0;
  if (input.record_decision_trace || has_ext_target) {
    hyp_rev_before = hyp_engine_.total_revised();
  }
  if (input.record_decision_trace) {
    for (const auto& h : hyp_engine_.hypotheses()) {
      pre_stage7_hyp_ids.push_back(h.id);
      for (const auto& ev : h.evidence_log) {
        pre_stage7_ev_ids.push_back(ev.evidence_id);
      }
    }
  }
  auto contains_u64 = [](const std::vector<std::uint64_t>& v, std::uint64_t id) -> bool {
    return std::find(v.begin(), v.end(), id) != v.end();
  };

  // Stage 7: ObserveOutcome (ground-truth target or targetless self-supervision enters ONLY here)
  if (input.record_decision_trace && has_ext_target) {
    trace.stage_sequence.push_back(static_cast<std::uint8_t>(DecisionStage::ObserveOutcome));
  }
  const bool self_sup_active =
      !has_ext_target && input.enable_plasticity && has_prev_obs_ && (cfg_.obs_dim == cfg_.target_dim);
  math::Vector self_sup_err(cfg_.target_dim, 0.0);
  double self_sup_mse = 0.0;
  if (self_sup_active) {
    out.used_self_supervision = true;
    math::Vector prev_pred_pc(cfg_.target_dim, 0.0);
    pc_net_.predict(prev_obs_, prev_pred_pc);
    math::sub(input.observation.span(), prev_pred_pc.span(), self_sup_err.span());
    self_sup_mse = math::mse_loss(prev_pred_pc.span(), input.observation.span());
  }

  double pre_mse = self_sup_active ? self_sup_mse : 0.0;
  double post_mse = pre_mse;
  double baseline_pred_err = 0.0;
  math::Vector err(cfg_.target_dim, 0.0);
  if (has_ext_target) {
    out.pre_outcome_prediction_mse = math::mse_loss(out.output_prediction.span(), input.target.span());
    pre_mse = out.pre_outcome_prediction_mse;
    post_mse = pre_mse;
    baseline_pred_err = math::mse_loss(baseline_pred.span(), input.target.span());
    math::sub(input.target.span(), out.output_prediction.span(), err.span());
  } else if (self_sup_active) {
    err = self_sup_err;
    out.pre_outcome_prediction_mse = self_sup_mse;
  }
  const double fe = 0.5 * math::dot(err.span(), err.span());

  out.base_cycle.state.step_index = step_count_;
  out.base_cycle.state.sim_time_sec = sim_time_sec_;
  out.base_cycle.state.latent = std::move(latent_state);
  out.base_cycle.state.prediction = out.output_prediction;
  out.base_cycle.state.error = err;
  out.base_cycle.state.free_energy = fe;
  out.base_cycle.prediction_mse = pre_mse;
  out.base_cycle.post_update_mse = post_mse;
  out.base_cycle.eval = self_eval_.evaluate(out.base_cycle.state);
  out.base_cycle.plasticity =
      self_eval_.suggest_plasticity(out.base_cycle.eval, input.enable_plasticity ? input.base_lr : 0.0);

  // Post-outcome HypothesisEngine resolution & falsification
  if (has_ext_target && input.target.is_finite()) {
    const std::string step_src = "env_step_" + std::to_string(step_count_);
    std::vector<reasoning::ReasoningEvent> res_evs;
    if (pending_pred_id != 0) {
      out.resolved_prediction_mse = hyp_engine_.resolve_prediction(
          pending_pred_id, input.target, step_count_, step_src, step_src, 0.95, &res_evs,
          dam_det.has_conflict, input.enable_plasticity);
    } else if (input.allow_hypothesis_reasoning && input.enable_plasticity) {
      const std::string eff_dom = (input.domain_id == "default") ? std::string() : input.domain_id;
      res_evs = hyp_engine_.observe_outcome(
          step_count_, input.observation, input.target, step_src, step_src, 0.95,
          dam_det.has_conflict, exp_id, reasoning::EvidenceRole::Validation, true, eff_dom);
    }
    out.reasoning_outcome_revisions =
        static_cast<std::size_t>(hyp_engine_.total_revised() - hyp_rev_before);
    if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::DEBUG,
                                   diag::EventCategory::Decision)) {
      for (const auto& ev : res_evs) {
        const diag::DiagLevel lvl =
            (ev.status == "WARN") ? diag::DiagLevel::WARN : diag::DiagLevel::DEBUG;
        diag_->emit_event(lvl, diag::Subsystem::Reasoning, diag::EventCategory::Decision, ev.name,
                          ev.status, ev.subject, ev.reason, ev.payload_json, "",
                          diag::EvidenceOrigin::Observed);
      }
    }
  }

  // Stage 7b (Stage 6.4): Post-outcome transfer & skill validation updates (zero future-target leakage)
  if (has_ext_target && input.enable_plasticity && ec.allow(ec.feedback_to_models)) {
    if (has_active_transfer_cand_ && !active_transfer_cand_.source_schema_id.empty() &&
        (active_transfer_cand_.decision == reasoning::TransferDecision::Apply ||
         active_transfer_cand_.decision == reasoning::TransferDecision::Adapt)) {
      const bool transfer_ok = (pre_mse < 0.25);
      structural_adapter_.record_transfer_outcome(active_transfer_cand_.source_schema_id,
                                                  input.domain_id, pre_mse, transfer_ok);
      out.post_outcome_transfer_updated = true;
      record_flow("outcome_feedback", "structural_transfer",
                  str_fp(std::to_string(pre_mse)), str_fp(transfer_ok ? "ok" : "fail"),
                  "e_fb_tr_" + std::to_string(step_count_), pre_mse,
                  "post_outcome_transfer_revision", true, "normal");
    }
    if (last_executed_skill_idx_ < procedural_skills_.size()) {
      const bool skill_ok = (pre_mse < 0.25);
      record_skill_validation_outcome(procedural_skills_[last_executed_skill_idx_], step_count_,
                                      input.domain_id, skill_ok, pre_mse,
                                      skill_ok ? "post_outcome_verified"
                                               : "post_outcome_high_error");
      out.post_outcome_skill_updated = true;
      record_flow("outcome_feedback", "procedural_skill_gate",
                  str_fp(std::to_string(pre_mse)), str_fp(skill_ok ? "ok" : "fail"),
                  "e_fb_sk_" + std::to_string(step_count_), pre_mse,
                  "post_outcome_skill_revision", true, "normal");
    }
  } else if (has_ext_target && input.enable_plasticity && !ec.allow(ec.feedback_to_models)) {
    record_flow("outcome_feedback", "structural_transfer",
                str_fp(std::to_string(pre_mse)), "blocked",
                "e_fb_tr_" + std::to_string(step_count_), 0.0,
                "edge_ablated", false, "edge_cut");
  }

  // Post-outcome scalar hypothesis scope stats & falsification tracking
  out.scalar_error =
      (has_ext_target && !input.target.empty()) ? (input.target[0] - out.scalar_prediction) : 0.0;
  if (has_ext_target && input.enable_plasticity && !input.target.empty()) {
    select_or_create_hyp_scope(hyp_probe, true);
    if (active_hyp_in_scope_ && active_hyp_scope_idx_ < hyp_bank_.size() &&
        hyp_bank_[active_hyp_scope_idx_].centroid.size() == hyp_probe.size()) {
      ScopedHypothesis& sc = hyp_bank_[active_hyp_scope_idx_];
      ++sc.sample_count;
      const double inv_sc = 1.0 / static_cast<double>(sc.sample_count);
      for (std::size_t d = 0; d < hyp_probe.size(); ++d) {
        const double d1 = hyp_probe[d] - sc.centroid[d];
        sc.centroid[d] += d1 * inv_sc;
        const double d2 = hyp_probe[d] - sc.centroid[d];
        sc.m2_spread[d] += d1 * d2;
      }
    }
    const double sc_abs_err = std::abs(out.scalar_error);
    if (hyp_law_active) {
      hyp_err_ema_ = 0.85 * hyp_err_ema_ + 0.15 * (out.scalar_error * out.scalar_error);
      const double fals_thresh =
          std::max(0.25, 4.0 * std::sqrt(std::max(1e-4, active_hyp_.rolling_mse)));
      if (sc_abs_err > fals_thresh) {
        ++active_hyp_.falsification_streak;
        if (active_hyp_.falsification_streak >= 3) {
          out.hypothesis_falsified = true;
          active_hyp_.falsification_streak = 0;
          collecting_post_falsification_ = true;
          hyp_obs_.clear();
          hyp_ys_.clear();
        }
      } else {
        active_hyp_.falsification_streak = 0;
      }
    }
    hyp_obs_.push_back(hyp_probe);
    hyp_ys_.push_back(input.target[0]);
    if (hyp_obs_.size() > 64) {
      hyp_obs_.erase(hyp_obs_.begin());
      hyp_ys_.erase(hyp_ys_.begin());
    }
    save_active_hyp_scope();
  }

  // Update 3-way neural precision & pathway reliability calibration strictly AFTER outcome observation
  // and ONLY when plasticity is enabled so frozen-plasticity probes/ablations stay invariant.
  if (has_ext_target && input.enable_plasticity) {
    const double neural_mse_obs = math::mse_loss(neural_pred.span(), input.target.span());
    neural_acc_ema_ = 0.88 * neural_acc_ema_ + 0.12 * std::exp(-3.5 * neural_mse_obs);
    if (dam_hit || out.has_active_concept) {
      const math::Vector& mem_tgt_cal =
          dam_hit ? dam_val : concepts_[out.active_concept_id].expected_target;
      const double mem_mse_obs = math::mse_loss(mem_tgt_cal.span(), input.target.span());
      const double mem_acc_obs = std::exp(-3.5 * mem_mse_obs);
      if (out.dam_familiarity > 0.5) {
        mem_fam_acc_ema_ = 0.85 * mem_fam_acc_ema_ + 0.15 * mem_acc_obs;
      } else {
        mem_nov_acc_ema_ = 0.85 * mem_nov_acc_ema_ + 0.15 * mem_acc_obs;
      }
    }
    pc_err_ema_ = 0.85 * pc_err_ema_ + 0.15 * math::mse_loss(pc_pred.span(), input.target.span());
    if (input.use_spiking_pathway) {
      eprop_err_ema_ =
          0.85 * eprop_err_ema_ + 0.15 * math::mse_loss(spike_pred.span(), input.target.span());
    }
    if (input.use_cfc_pathway) {
      cfc_err_ema_ = 0.85 * cfc_err_ema_ + 0.15 * math::mse_loss(cfc_pred.span(), input.target.span());
    }
    if (input.enable_plasticity && out.has_active_concept && g_mem < 0.7 &&
        out.active_concept_id < concepts_.size()) {
      ConceptPrototype& cp = concepts_[out.active_concept_id];
      const double alpha =
          std::clamp(1.0 / static_cast<double>(std::max<std::size_t>(1, cp.activation_count)),
                     0.05, 0.25);
      for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
        cp.expected_target[d] += alpha * (input.target[d] - cp.expected_target[d]);
      }
    }
    if (cfg_.enable_mkb_cognitive_coupling && input.enable_plasticity &&
        input.allow_mkb_online_update &&
        g_mem < 0.7 && out.active_mkb_concept_id != mkb::kInvalidMkbId) {
      if (auto* mc = mkb_store_.find_concept_mut(out.active_mkb_concept_id)) {
        const std::size_t n_act = (out.has_active_concept && out.active_concept_id < concepts_.size())
                                      ? std::max<std::size_t>(1, concepts_[out.active_concept_id].activation_count)
                                      : std::max<std::size_t>(1, mc->activation_count);
        const double alpha_mkb = (out.concept_minted || mc->expected_target.size() != cfg_.target_dim)
                                     ? 1.0
                                     : std::clamp(1.0 / static_cast<double>(n_act), 0.05, 0.50);
        if (mc->expected_target.size() != cfg_.target_dim) {
          mc->expected_target.assign(cfg_.target_dim, 0.0);
        }
        for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
          mc->expected_target[d] += alpha_mkb * (input.target[d] - mc->expected_target[d]);
        }
        if (out.has_active_concept && out.active_concept_id < concepts_.size()) {
          const auto& cp = concepts_[out.active_concept_id];
          mc->obs_centroid.assign(cp.obs_centroid.data(), cp.obs_centroid.data() + cp.obs_centroid.size());
          mc->latent_centroid.assign(cp.latent_centroid.data(),
                                     cp.latent_centroid.data() + cp.latent_centroid.size());
          mc->radius_ema = cp.radius_ema;
          mc->activation_count = cp.activation_count;
          mc->last_active_step = step_count_;
          ++mc->version;
        }
      }
    }
  }

  // Stage 8: ResolveAndRevise (plasticity, CL bank, replay, EWC, structural plasticity, objectives, trace)
  if (input.record_decision_trace) {
    trace.stage_sequence.push_back(static_cast<std::uint8_t>(DecisionStage::ResolveAndRevise));
  }
  working_memory_.decay_step((g_mem > 0.45) ? 0.02 : 0.0);
  if (input.allow_wm_write && out.base_cycle.eval.state_valid && input.enable_plasticity &&
      (out.base_cycle.eval.anomaly_detected || out.base_cycle.eval.surprise_spike > 0.85)) {
    math::Vector wm_vec(cfg_.wm_dim, 0.0);
    const std::size_t copy_n = std::min(cfg_.wm_dim, out.base_cycle.state.latent.size());
    for (std::size_t i = 0; i < copy_n; ++i) wm_vec[i] = out.base_cycle.state.latent[i];
    const std::size_t slot = working_memory_.select_eviction_slot();
    const double gate = std::clamp(0.5 + 0.25 * out.base_cycle.eval.surprise_spike, 0.0, 1.0);
    working_memory_.write_slot(slot, wm_vec, gate, 1.0 + out.base_cycle.eval.surprise_spike,
                               step_count_);
  }

  double pre_neural_step_mse =
      has_ext_target ? math::mse_loss(neural_pred.span(), input.target.span()) : pre_mse;
  double post_neural_step_mse = pre_neural_step_mse;
  math::Vector neural_pred_after = neural_pred;

  if (self_sup_active) {
    pc_err_ema_ = 0.85 * pc_err_ema_ + 0.15 * self_sup_mse;
    if (input.use_spiking_pathway) {
      eprop_err_ema_ = 0.85 * eprop_err_ema_ +
                       0.15 * math::mse_loss(prev_spike_pred_.span(), input.observation.span());
    }
    if (input.use_cfc_pathway) {
      cfc_err_ema_ = 0.85 * cfc_err_ema_ +
                     0.15 * math::mse_loss(prev_cfc_pred_.span(), input.observation.span());
    }
    const double eff_lr = std::max(1e-4, input.base_lr);
    pc_net_.learn_step(prev_obs_, input.observation, eff_lr);
    if (input.use_spiking_pathway) {
      eprop_core_.learn_after_step(input.observation, eff_lr * 0.25, eff_lr * 0.45);
    }
    if (input.use_cfc_pathway) {
      cfc_core_.online_learn_step(prev_obs_, input.dt, input.observation, eff_lr * 0.5,
                                  eff_lr * 0.12);
    }
    const auto prev_dam_hit = cls_.hippocampus().recall_detailed(prev_obs_);
    const bool owns_verified_record =
        prev_dam_hit.found && prev_dam_hit.best_cos >= 0.92 &&
        !prev_dam_hit.versions.empty() &&
        prev_dam_hit.versions.front().provenance != "self_sup_transition";
    if (input.allow_dam_write && !owns_verified_record) {
      cls_.hippocampus_mut().store_episodic_with_meta(
          prev_obs_, input.observation, std::sqrt(std::max(0.0, self_sup_mse)),
          step_count_, 0.60, "self_sup_transition");
    }
    cls_.consolidate_replay_into(pc_net_, 2, eff_lr * 0.55);
  }

  if (has_ext_target && input.enable_plasticity && out.base_cycle.eval.state_valid) {
    const bool direct_mem_conflict =
        out.dam_conflict_detected && (pre_mse > 0.12);
    const double conflict_lr_boost = direct_mem_conflict ? 2.5 : 1.0;
    const double eff_lr = std::max(1e-4, out.base_cycle.plasticity.learning_rate) *
                          std::clamp(0.45 + 0.85 * g_pred, 0.20, 1.35) * obj_lr_boost *
                          dyn_ch_lr_mod * std::clamp(1.0 + 0.18 * topo_mod[1], 0.70, 1.35) *
                          conflict_lr_boost;
    pc_net_.learn_step(input.observation, input.target, eff_lr);
    if (input.use_spiking_pathway) {
      eprop_core_.learn_after_step(input.target, eff_lr * 0.2, eff_lr * 0.4);
    }
    if (input.use_cfc_pathway) {
      cfc_core_.online_learn_step(input.observation, input.dt, input.target, eff_lr * 0.5,
                                  eff_lr * 0.12);
    }

    const bool shift_shock = out.base_cycle.eval.anomaly_detected ||
                             (out.base_cycle.eval.surprise_spike > 0.85) || direct_mem_conflict;
    const std::size_t cls_rep =
        (cfg_.continual.replay_mode == learning::ReplaySelectionMode::NoReplay || shift_shock)
            ? 0
            : 2;
    std::uint64_t written_dam_id = 0;
    cls_.learn_experience_ex(input.observation, input.target, eff_lr, cls_rep, step_count_,
                             input.allow_dam_write, &written_dam_id);
    if (cfg_.enable_mkb_cognitive_coupling) {
      out.mkb_flow_trace.outcome_evaluated = true;
      out.mkb_flow_trace.outcome_mse = pre_mse;
      out.mkb_flow_trace.reasoning_invoked = out.reasoning_invoked;
      out.mkb_flow_trace.reasoning_decision =
          reasoning::abstention_decision_name(out.reasoning_decision);
      out.mkb_flow_trace.hypothesis_eval_performed = out.reasoning_invoked;
      out.mkb_flow_trace.hypothesis_confidence = out.reasoning_confidence;
      if (written_dam_id != 0 && out.active_mkb_concept_id != mkb::kInvalidMkbId) {
        (void)mkb_store_.link_dam_record(out.active_mkb_concept_id, written_dam_id);
      }
      if (input.allow_mkb_online_update && g_mem < 0.7 &&
          out.active_mkb_concept_id != mkb::kInvalidMkbId &&
          input.observation.is_finite() && input.target.is_finite()) {
        std::vector<double> ov(input.observation.data(), input.observation.data() + input.observation.size());
        std::vector<double> tv(input.target.data(), input.target.data() + input.target.size());
        const auto ups = mkb::MkbCognitiveEngine::apply_online_update(
            mkb_store_, out.active_mkb_concept_id, step_count_, 0x5001U, ov, tv, {}, {},
            std::clamp(std::exp(-1.5 * std::max(0.0, pre_mse)), 0.1, 0.99), 1.0);
        if (ups.ok) {
          out.mkb_flow_trace.learning_update_performed = true;
          out.mkb_flow_trace.learning_deltas =
              ups.attributes_added + ups.relations_added + (ups.concept_updated ? 1 : 0);
          if (mkb_store_.experiences().size() > 384) {
            (void)mkb_store_.compact_experiences(256);
          }
        }
      }
    }

    // Stage 6.2/6.5: Ingest validated experience into ConsolidationBank with exact DAM/WM/Concept provenance
    if (input.allow_cl_bank_write) {
      learning::ExperienceRecord cre;
      cre.experience_type =
          (input.prev_action.size() == cfg_.action_dim && has_prev_obs_)
              ? learning::ExperienceType::Transition
              : learning::ExperienceType::Episodic;
      cre.observation = input.observation;
      cre.target = input.target;
      cre.dt = input.dt;
      cre.step_created = step_count_;
      cre.prediction_error = std::max(0.0, pre_mse);
      cre.surprise = std::max(0.0, out.base_cycle.eval.surprise_spike);
      cre.novelty = shift_shock ? 1.0 : std::tanh(pre_mse);
      cre.confidence = std::clamp(std::exp(-1.5 * pre_mse), 0.1, 1.0);
      cre.outcome_quality = std::clamp(std::exp(-2.0 * pre_mse), 0.0, 1.0);
      cre.relevance_score = std::clamp(0.5 + 0.3 * out.concept_similarity, 0.2, 1.0);
      cre.has_concept = out.has_active_concept;
      cre.concept_id = out.active_concept_id;
      if (input.prev_action.size() == cfg_.action_dim && has_prev_obs_) {
        cre.has_transition = true;
        cre.action = input.prev_action;
        cre.prev_observation = prev_obs_;
        cre.next_observation = input.observation;
        cre.reward = input.prev_reward;
      }
      if (written_dam_id != 0) {
        cre.dam_record_id = written_dam_id;
        cre.dam_version_id = cls_.hippocampus().current_version(written_dam_id);
      }
      cre.context_signature = learning::build_autonomous_context_signature(
          input.observation, out.active_concept_id, out.has_active_concept);
      const auto cl_ing = cl_bank_.ingest(std::move(cre));
      if (diag_) {
        if (cl_ing.admitted &&
            diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::DEBUG,
                              diag::EventCategory::LearningUpdate)) {
          diag_->emit_event(
              diag::DiagLevel::DEBUG, diag::Subsystem::Learning,
              diag::EventCategory::LearningUpdate, "cl.experience_admitted", "OK",
              "rec=" + std::to_string(cl_ing.record_id), cl_ing.reason,
              "{\"dedup\":" + std::string(cl_ing.deduplicated ? "true" : "false") +
                  ",\"deferred_conflict\":" + (cl_ing.deferred_conflict ? "true" : "false") +
                  ",\"evicted\":" + (cl_ing.evicted_other ? "true" : "false") +
                  ",\"priority\":" + std::to_string(cl_ing.priority_score) + "}",
              "", diag::EvidenceOrigin::Observed);
        } else if (cl_ing.rejected_invalid &&
                   diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::WARN,
                                     diag::EventCategory::LearningUpdate)) {
          diag_->emit_event(
              diag::DiagLevel::WARN, diag::Subsystem::Learning,
              diag::EventCategory::LearningUpdate, "cl.experience_rejected", "WARN",
              "rec=" + std::to_string(cl_ing.record_id), cl_ing.reason, "{}", "",
              diag::EvidenceOrigin::Observed);
        }
        if (cl_ing.deferred_conflict &&
            diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::INFO,
                              diag::EventCategory::LearningUpdate)) {
          diag_->emit_event(
              diag::DiagLevel::INFO, diag::Subsystem::Learning,
              diag::EventCategory::LearningUpdate, "cl.experience_deferred_conflict", "WARN",
              "rec=" + std::to_string(cl_ing.record_id), cl_ing.reason,
              "{\"conflict_group\":" + std::to_string(cl_ing.conflict_group_id) + "}",
              "", diag::EvidenceOrigin::Observed);
        }
      }
    }

    // Online selective replay modulated by g_replay + dynamic objectives
    const double eff_replay_drive = std::clamp(g_replay + obj_replay_boost + dyn_ch_replay_mod, 0.0, 1.5);
    if (cfg_.continual.replay_mode != learning::ReplaySelectionMode::NoReplay && !shift_shock &&
        !cl_bank_.records().empty() && cfg_.continual.replays_per_online_step > 0 &&
        (eff_replay_drive > 0.20 || (step_count_ % 4 == 0))) {
      const std::size_t n_rep =
          std::clamp<std::size_t>(cfg_.continual.replays_per_online_step, 1, 6);
      const auto batch = cl_bank_.select_replay_batch(n_rep, step_count_, cl_rng_);
      if (diag_ && diag_->is_enabled(diag::Subsystem::Replay, diag::DiagLevel::DEBUG,
                                     diag::EventCategory::Replay)) {
        diag_->emit_event(diag::DiagLevel::DEBUG, diag::Subsystem::Replay,
                          diag::EventCategory::Replay, "cl.replay_selected", "OK",
                          "selected=" + std::to_string(batch.indices.size()),
                          "deferred=" + std::to_string(batch.deferred_conflict_count),
                          "{\"skipped\":" + std::to_string(batch.skipped_low_priority) +
                              ",\"online\":true}",
                          "", diag::EvidenceOrigin::Computed);
      }
      double rep_loss_sum = 0.0;
      std::size_t rep_exec = 0;
      const double rep_lr = eff_lr * 0.40;
      for (std::size_t bi = 0; bi < batch.indices.size(); ++bi) {
        const std::size_t ridx = batch.indices[bi];
        if (ridx >= cl_bank_.records().size()) continue;
        const auto rec_copy = cl_bank_.records()[ridx];
        pc_net_.learn_step(rec_copy.observation, rec_copy.target, rep_lr);
        math::Vector r_pred(cfg_.target_dim, 0.0);
        pc_net_.predict(rec_copy.observation, r_pred);
        const double r_err = math::mse_loss(r_pred.span(), rec_copy.target.span());
        rep_loss_sum += r_err;
        ++rep_exec;
        cl_bank_.record_replayed(ridx, step_count_, r_err);
      }
      if (rep_exec > 0) {
        cl_bank_.record_consolidation_cycle(rep_loss_sum / static_cast<double>(rep_exec),
                                            "online_deliberate_replay");
      }
    }

    if (cfg_.continual.enable_synaptic_stabilization && !shift_shock && pre_mse < 0.06) {
      pc_net_.accumulate_fisher_importance(cfg_.continual.fisher_decay);
      cfc_core_.accumulate_importance(cfg_.continual.fisher_decay);
      eprop_core_.accumulate_importance(cfg_.continual.fisher_decay);
      if (step_count_ % 10 == 0) {
        snapshot_consolidation_anchors();
      }
    }

    math::Vector pc_after(cfg_.target_dim, 0.0);
    pc_net_.predict(input.observation, pc_after);
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      neural_pred_after[d] = w_pc * pc_after[d] + w_sp * spike_pred[d] + w_cf * cfc_pred[d];
    }
    post_neural_step_mse = math::mse_loss(neural_pred_after.span(), input.target.span());

    math::Vector post_eval_pred = neural_pred_after;
    if (hyp_law_active && !post_eval_pred.empty()) {
      post_eval_pred[0] = out.scalar_prediction;
    }
    if (!out.decision_abstention_applied) {
      if (g_mem > 0.25 && (dam_usable || concept_resonant) && allow_multidim_mem) {
        const math::Vector& mem_tgt_p =
            dam_usable ? dam_val : concepts_[out.active_concept_id].expected_target;
        const double mem_blend = std::clamp(g_mem, 0.0, 1.0);
        for (std::size_t d = hyp_d_start; d < cfg_.target_dim; ++d) {
          post_eval_pred[d] = (1.0 - mem_blend) * post_eval_pred[d] + mem_blend * mem_tgt_p[d];
        }
      }
    }
    post_mse = math::mse_loss(post_eval_pred.span(), input.target.span());
  }

  // Formulate learning objective & update adaptive dynamic cognitive graph
  const LearningObjective obj = formulate_learning_objective(
      pre_mse, out.rep_recon_error, rep_aliasing, out.epistemic_uncertainty,
      std::abs(out.scalar_error));
  out.active_objective = obj.kind;
  out.learning_progress = obj.learning_progress;

  ++steps_since_topo_change_;
  ++steps_since_plastic_reorg_;
  ++steps_since_raw_expand_;
  ++steps_since_hyp_rev_;
  ++steps_since_channel_expand_;

  if (input.enable_plasticity) {
    cognitive_graph_.adapt(hub_signals, out.temporal_td_error, pre_mse,
                           std::max(1e-4, input.base_lr));
  }

  // Structural plasticity (neurogenesis, spiking rewiring, topology operator spawn/prune)
  if (input.allow_structural_plasticity && input.enable_plasticity) {
    if (step_count_ % 25 == 0) {
      eprop_core_.structural_plasticity_step();
    }
    if (steps_since_plastic_reorg_ >= 16 && err_slow_ema_ > 0.06) {
      if (pc_net_.structural_reorganize(0.08, 64, 4)) {
        steps_since_plastic_reorg_ = 0;
      }
    }
    if (obj.kind == LearningObjectiveKind::ExpandOperatorCapacity && steps_since_topo_change_ >= 14) {
      if (cognitive_graph_.spawn_operator(hub_signals, obj.rationale)) {
        out.topology_spawned = true;
        steps_since_topo_change_ = 0;
        AgentMechanismRecord mrec;
        mrec.id = mechanism_records_.size();
        mrec.kind = "TopologyOperator";
        mrec.structural_desc = "op_" + std::to_string(cognitive_graph_.operator_count());
        mrec.rationale = obj.rationale;
        mrec.trigger_condition = "plateau_residual";
        mrec.baseline_score = pre_mse;
        mrec.validated_score = post_mse;
        mrec.accepted = true;
        mrec.retained = true;
        mechanism_records_.push_back(std::move(mrec));
      }
    } else if (obj.kind == LearningObjectiveKind::CompressRedundantTopology &&
               steps_since_topo_change_ >= 32) {
      if (cognitive_graph_.prune_weak_operators() > 0) {
        out.topology_pruned = true;
        steps_since_topo_change_ = 0;
      }
    }
  }

  // Autonomous Sensory Interaction Channel Discovery
  if (has_ext_target && input.allow_adaptive_rep && input.enable_plasticity) {
    recent_obs_buf_.push_back(input.observation);
    recent_err_buf_.push_back(pre_mse);
    if (recent_obs_buf_.size() > 24) {
      recent_obs_buf_.erase(recent_obs_buf_.begin());
      recent_err_buf_.erase(recent_err_buf_.begin());
    }
    if (steps_since_raw_expand_ >= 20 && recent_obs_buf_.size() >= 16 && err_fast_ema_ > 0.08 &&
        discovered_raw_pairs_.size() < max_auto_raw_expansions_ && cfg_.obs_dim >= 2) {
      std::size_t best_a = 0, best_b = 1;
      double best_corr = 0.0;
      bool found_pair = false;
      for (std::size_t a = 0; a < cfg_.obs_dim; ++a) {
        for (std::size_t b = a + 1; b < cfg_.obs_dim; ++b) {
          bool exists = false;
          for (const auto& pr : discovered_raw_pairs_) {
            if ((pr.first == a && pr.second == b) || (pr.first == b && pr.second == a)) {
              exists = true;
              break;
            }
          }
          if (exists) continue;
          double sa = 0.0, se = 0.0, num = 0.0, va = 0.0, ve = 0.0;
          const double inv_n = 1.0 / static_cast<double>(recent_obs_buf_.size());
          for (std::size_t i = 0; i < recent_obs_buf_.size(); ++i) {
            sa += std::tanh(recent_obs_buf_[i][a] * recent_obs_buf_[i][b]);
            se += recent_err_buf_[i];
          }
          const double ma = sa * inv_n;
          const double me = se * inv_n;
          for (std::size_t i = 0; i < recent_obs_buf_.size(); ++i) {
            const double da = std::tanh(recent_obs_buf_[i][a] * recent_obs_buf_[i][b]) - ma;
            const double de = recent_err_buf_[i] - me;
            num += da * de;
            va += da * da;
            ve += de * de;
          }
          const double corr = std::abs(num) / std::sqrt(std::max(1e-12, va * ve));
          if (corr > best_corr) {
            best_corr = corr;
            best_a = a;
            best_b = b;
            found_pair = true;
          }
        }
      }
      if (found_pair && best_corr > 0.25) {
        discovered_raw_pairs_.emplace_back(best_a, best_b);
        expand_representation_channels(1);
        steps_since_raw_expand_ = 0;
        AgentMechanismRecord mrec;
        mrec.id = mechanism_records_.size();
        mrec.kind = "SensoryInteraction";
        mrec.structural_desc =
            "tanh(x" + std::to_string(best_a) + "*x" + std::to_string(best_b) + ")";
        mrec.rationale = "error_correlated_product";
        mrec.baseline_score = pre_mse;
        mrec.validated_score = post_mse;
        mrec.accepted = true;
        mrec.retained = true;
        mechanism_records_.push_back(std::move(mrec));
      }
    }
  }

  // Track stagnation & demand-driven Dynamic Control Channel expansion/pruning
  if (has_ext_target) {
    if (err_fast_ema_ > err_slow_ema_ * 0.96 && err_fast_ema_ > 0.05) {
      ++stagnation_streak_;
    } else {
      stagnation_streak_ = 0;
    }
  }
  if (input.allow_dynamic_channels && input.enable_plasticity && has_ext_target) {
    for (std::size_t k = control::kNumCognitiveGains; k < pol_dec.gains.size(); ++k) {
      controller_.record_channel_utility(k, pre_mse - post_mse, post_mse);
    }
    if (steps_since_channel_expand_ >= 24 && stagnation_streak_ >= 10 &&
        controller_.channel_dim() < 9) {
      const int cid = controller_.expand_control_channel(
          "dyn_ch_" + std::to_string(controller_.channel_dim()),
          "stagnation_residual_bottleneck", -0.25, pre_mse);
      if (cid >= 0) {
        cognitive_graph_.expand_hub("control_channel_" + std::to_string(cid));
        steps_since_channel_expand_ = 0;
        AgentMechanismRecord mrec;
        mrec.id = mechanism_records_.size();
        mrec.kind = "ControlChannel";
        mrec.structural_desc = "channel_" + std::to_string(cid);
        mrec.rationale = "stagnation_residual_bottleneck";
        mrec.baseline_score = pre_mse;
        mrec.validated_score = post_mse;
        mrec.accepted = true;
        mrec.retained = true;
        mechanism_records_.push_back(std::move(mrec));
      }
    }
  }

  // Open-Ended Composable Dynamic Objectives: Counterfactual Evaluation & Synthesis
  if (input.allow_dynamic_objectives && input.enable_plasticity) {
    std::size_t active_dyn_cnt = 0;
    for (auto& dobj : dynamic_objectives_) {
      if (dobj.resolved) continue;
      ++dobj.steps_active;
      dobj.mse_sum_window += pre_mse;
      if (dobj.steps_active >= 8) {
        dobj.resolved = true;
        dobj.uncertainty_after = out.epistemic_uncertainty;
        dobj.mse_after_window = dobj.mse_sum_window / static_cast<double>(dobj.steps_active);
        dobj.effective = (dobj.mse_after_window < dobj.mse_before_window * 0.95) ||
                         (dobj.uncertainty_after < dobj.uncertainty_before);
        ObjectiveExpEntry exp_entry;
        exp_entry.sig_weights = {dobj.w_residual, dobj.w_info_gain, dobj.w_causal_unc,
                                 dobj.w_stagnation, dobj.w_rep_failure, dobj.w_contradiction};
        exp_entry.lr_scale = dobj.prof_lr_scale;
        exp_entry.replay_boost = dobj.prof_replay_boost;
        exp_entry.hyp_urgency = dobj.prof_hyp_urgency;
        exp_entry.explore_scale = dobj.prof_explore_scale;
        exp_entry.eff_ema = dobj.effective ? 0.8 : 0.3;
        exp_entry.uses = 1;
        if (objective_experience_memory_.size() < 16) {
          objective_experience_memory_.push_back(exp_entry);
        }
      } else {
        ++active_dyn_cnt;
      }
    }
    const double sig_mag = sig_res + sig_ig + sig_cu + sig_st + sig_rf + sig_ct;
    if (active_dyn_cnt < 2 && sig_mag > 0.25 &&
        (dynamic_objectives_.empty() ||
         step_count_ >= dynamic_objectives_.back().created_step + 6)) {
      constexpr std::size_t kMaxDynamicObjectives = 64;
      if (dynamic_objectives_.size() >= kMaxDynamicObjectives) {
        auto victim = std::find_if(dynamic_objectives_.begin(), dynamic_objectives_.end(),
                                   [](const DynamicObjective& d) { return d.resolved; });
        if (victim == dynamic_objectives_.end()) victim = dynamic_objectives_.begin();
        dynamic_objectives_.erase(victim);
      }
      DynamicObjective no;
      no.id = dynamic_objectives_.empty() ? 0 : (dynamic_objectives_.back().id + 1);
      const std::string dominant_sig =
          (sig_ct >= sig_res && sig_ct >= sig_st)
              ? "contradiction"
              : ((sig_st >= sig_res) ? "stagnation" : "residual");
      no.label = "AttrObj(" + dominant_sig + "_" + std::to_string(no.id) + ")";
      no.rationale = "autonomous_signal_attribution";
      no.trigger_condition = dominant_sig;
      const double norm_s = std::max(1e-6, sig_mag);
      no.w_residual = sig_res / norm_s;
      no.w_info_gain = sig_ig / norm_s;
      no.w_causal_unc = sig_cu / norm_s;
      no.w_stagnation = sig_st / norm_s;
      no.w_rep_failure = sig_rf / norm_s;
      no.w_contradiction = sig_ct / norm_s;
      no.uncertainty_before = out.epistemic_uncertainty;
      no.mse_before_window = std::max(pre_mse, err_fast_ema_);
      no.prof_lr_scale = 1.0 + 0.25 * (no.w_residual + no.w_rep_failure);
      no.prof_replay_boost = 0.40 * (no.w_stagnation + no.w_contradiction);
      no.prof_hyp_urgency = 0.35 * (no.w_contradiction + no.w_residual);
      no.prof_explore_scale = 1.0 + 0.25 * (no.w_causal_unc + no.w_stagnation);
      no.created_step = step_count_;
      no.action_impact_count = 1;
      dynamic_objectives_.push_back(std::move(no));
    }
  }

  // Open-Ended Multivariate Symbolic / Polynomial Hypothesis Revision
  const double eff_hyp_drive = input.force_strategy
                                   ? g_hyp
                                   : std::clamp(g_hyp + obj_hyp_urgency + dyn_ch_hyp_mod, 0.0, 1.5);
  const bool hyp_rev_allowed = !input.force_strategy || (g_hyp > 0.35);
  if (has_ext_target && input.enable_plasticity && hyp_rev_allowed &&
      ((!collecting_post_falsification_ && active_hyp_.kind == HypothesisKind::NeuralPredictive &&
        eff_hyp_drive > 0.35 && pre_mse > 0.04 && hyp_obs_.size() >= 12 &&
        steps_since_hyp_rev_ >= 10) ||
       (collecting_post_falsification_ && hyp_obs_.size() >= 10))) {
    revise_hypothesis_open_ended();
    save_active_hyp_scope();
    out.hypothesis_revised = true;
    out.hypothesis_inadequacy_detected = active_hyp_.inadequacy_triggered;
    out.learned_operator_synthesized =
        (active_hyp_.kind == HypothesisKind::SymbolicExpression &&
         active_hyp_.symbolic.learned_operator_synthesized);
    out.used_math_discovery = true;
    steps_since_hyp_rev_ = 0;
    collecting_post_falsification_ = false;
  }

  prev_err_ = err;
  prev_obs_ = input.observation;
  prev_spike_pred_ = spike_pred;
  prev_cfc_pred_ = cfc_pred;
  has_prev_obs_ = true;
  prev_err_fast_for_obj_ = err_fast_ema_;
  last_seen_stalled_count_ = stalled_subgoals_.size();
  last_seen_hyp_revs_ = active_hyp_.revisions_count;

  out.active_hypothesis_kind = active_hyp_.kind;
  out.hypothesis_degree =
      (active_hyp_.kind == HypothesisKind::PolynomialLaw) ? active_hyp_.poly.degree : 0;
  out.macro_library_size = math_proc_.macro_library().size();
  out.learned_op_library_size = math_proc_.learned_operators().size();
  out.hypothesis_formula = active_hyp_.formula_summary();
  out.topology_operators = cognitive_graph_.operator_count();
  out.topology_edges = cognitive_graph_.active_edge_count();
  out.procedural_skill_count = procedural_skills_.size();
  out.base_cycle.post_update_mse = post_mse;

  // Compute normalized compute cost, realized utility, and causal credit assignment
  double dyn_ch_cost = 0.0;
  for (std::size_t k = control::kNumCognitiveGains; k < pol_dec.gains.size(); ++k) {
    dyn_ch_cost += 0.04 * pol_dec.gains[k];
  }
  const double strategy_cost = 0.05 * g_mem + 0.22 * g_pred + 0.65 * g_sim + 0.60 * g_hyp +
                               0.15 * g_replay + 0.10 * g_explore + dyn_ch_cost;
  double acc_score = (has_ext_target || self_sup_active)
                         ? std::exp(-3.5 * post_mse)
                         : (1.0 - std::tanh(out.epistemic_uncertainty));
  if (input.enable_reward_in_meta_utility && !has_ext_target &&
      std::isfinite(input.prev_reward)) {
    const double reward_score = 0.5 * (1.0 + std::tanh(input.prev_reward));
    acc_score = 0.5 * acc_score + 0.5 * reward_score;
  }
  const double utility = acc_score - input.compute_cost_weight * strategy_cost;
  out.metacognitive_utility = utility;

  math::Vector chan_grad(pol_dec.gains.size(), 0.0);
  constexpr std::array<double, 6> kChanCosts = {0.05, 0.22, 0.65, 0.60, 0.15, 0.10};
  for (std::size_t k = 0; k < 6 && k < chan_grad.size(); ++k) {
    chan_grad[k] = -input.compute_cost_weight * kChanCosts[k];
  }
  for (std::size_t k = control::kNumCognitiveGains; k < chan_grad.size(); ++k) {
    chan_grad[k] = -input.compute_cost_weight * 0.04 + std::clamp(1.2 * (pre_mse - post_mse), -0.8, 0.8);
  }
  if ((has_ext_target || self_sup_active) && (dam_hit || out.has_active_concept) &&
      !pre_mem_pred.empty()) {
    const math::Vector& tgt_vec = has_ext_target ? input.target : input.observation;
    const math::Vector& mem_tgt_cg =
        dam_hit ? dam_val : concepts_[out.active_concept_id].expected_target;
    const double alpha_cur = (g_mem > 0.25) ? std::clamp(g_mem, 0.0, 1.0) : 0.0;
    double dot_err_diff = 0.0;
    double mix_mse = 0.0;
    double mem_mse_cg = 0.0;
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      const double mix_d = (1.0 - alpha_cur) * pre_mem_pred[d] + alpha_cur * mem_tgt_cg[d];
      const double err_d = tgt_vec[d] - mix_d;
      const double diff_d = mem_tgt_cg[d] - pre_mem_pred[d];
      dot_err_diff += err_d * diff_d;
      mix_mse += err_d * err_d;
      const double m_err = tgt_vec[d] - mem_tgt_cg[d];
      mem_mse_cg += m_err * m_err;
    }
    mix_mse /= static_cast<double>(std::max<std::size_t>(1, cfg_.target_dim));
    mem_mse_cg /= static_cast<double>(std::max<std::size_t>(1, cfg_.target_dim));
    const double acc_mix = std::exp(-3.5 * mix_mse);
    chan_grad[0] += std::clamp(
        (7.0 * acc_mix / static_cast<double>(std::max<std::size_t>(1, cfg_.target_dim))) *
            dot_err_diff,
        -2.5, 2.5);
    if (has_ext_target && input.enable_plasticity) {
      const double res_ratio =
          std::clamp(mem_mse_cg / std::max(0.025, pre_neural_step_mse), 0.0, 1.0);
      const double acc_gain =
          std::exp(-3.5 * post_neural_step_mse) - std::exp(-3.5 * pre_neural_step_mse);
      chan_grad[1] += std::clamp(
          res_ratio * (1.8 * acc_gain + 0.45 * std::tanh(pre_neural_step_mse)), 0.0, 1.8);
      if (post_neural_step_mse < pre_neural_step_mse) {
        chan_grad[4] += std::clamp(
            0.30 * res_ratio * (pre_neural_step_mse - post_neural_step_mse), 0.0, 0.5);
      }
    }
  } else if (has_ext_target && input.enable_plasticity) {
    const double acc_gain =
        std::exp(-3.5 * post_neural_step_mse) - std::exp(-3.5 * pre_neural_step_mse);
    chan_grad[1] += std::clamp(1.8 * acc_gain + 0.45 * std::tanh(pre_neural_step_mse), 0.0, 1.8);
    if (post_neural_step_mse < pre_neural_step_mse) {
      chan_grad[4] += std::clamp(0.30 * (pre_neural_step_mse - post_neural_step_mse), 0.0, 0.5);
    }
  }
  if (!input.goal_obs.empty() && out.used_world_model_sim) {
    chan_grad[2] += std::clamp(0.6 * sim_progress, -0.25, 0.35);
  }
  if (input.enable_reward_in_meta_utility && !has_ext_target &&
      std::isfinite(input.prev_reward)) {
    const double r_sig = std::tanh(input.prev_reward);
    if (out.used_world_model_sim) {
      chan_grad[2] += 0.25 * r_sig * g_sim;
    }
    chan_grad[5] += 0.15 * std::max(0.0, -r_sig);
  }
  if (out.reasoning_applied_to_decision && has_ext_target &&
      out.pre_outcome_prediction_mse < baseline_pred_err) {
    chan_grad[3] += std::clamp(1.5 * (baseline_pred_err - out.pre_outcome_prediction_mse), 0.0, 0.6);
  } else if (out.hypothesis_revised && post_mse < pre_mse) {
    chan_grad[3] += 0.35;
  } else if (has_ext_target && input.compute_cost_weight < 0.30 &&
             ((active_hyp_.kind == HypothesisKind::NeuralPredictive &&
               (pre_mse > 0.02 || active_hyp_.rolling_mse > 0.02 ||
                collecting_post_falsification_)) ||
              (pre_mse > 0.04 && out.dam_familiarity < 0.5))) {
    const double err_signal = std::max({pre_mse, active_hyp_.rolling_mse, 0.04});
    chan_grad[3] += 0.38 * std::tanh(2.5 * err_signal);
  }
  if (!has_ext_target) {
    chan_grad[5] += 0.14 * (1.0 - out.dam_familiarity) * std::tanh(ep_kl);
  }

  prev_meta_feat_ = meta_feat;
  prev_meta_gains_ = pol_dec.gains;
  prev_channel_grad_ = std::move(chan_grad);
  prev_strat_id_ = pol_dec.matched_strategy_id;
  prev_action_cost_ = strategy_cost;
  prev_utility_ = utility;
  has_prev_meta_ = true;

  if (input.episode_done && input.enable_plasticity && !input.force_strategy) {
    bool cryst = false;
    out.temporal_td_error = controller_.learn_temporal_continuous(
        prev_meta_feat_, prev_meta_gains_, prev_strat_id_, utility, meta_feat, true,
        input.allow_strategy_discovery, step_count_, &cryst, &prev_channel_grad_);
    if (cryst) out.strategy_crystallized = true;
    has_prev_meta_ = false;
  }

  // Finalize full closed-loop DecisionTrace
  if (input.record_decision_trace) {
    auto push_unique_valid = [](std::vector<std::uint64_t>& dst, std::uint64_t id) {
      if (id == 0) return;
      if (std::find(dst.begin(), dst.end(), id) == dst.end()) dst.push_back(id);
    };
    for (const auto& h : hyp_engine_.hypotheses()) {
      if (!contains_u64(pre_stage7_hyp_ids, h.id)) {
        push_unique_valid(trace.generated_hypothesis_ids, h.id);
      }
      for (const auto& ev : h.evidence_log) {
        if (has_ext_target && !contains_u64(pre_stage7_ev_ids, ev.evidence_id)) {
          push_unique_valid(trace.outcome_evidence_refs, ev.evidence_id);
        }
      }
    }
    for (const auto& st : rres.trace) {
      for (std::uint64_t hid : st.hypothesis_ids) {
        if (hyp_engine_.has_hypothesis(hid) &&
            !contains_u64(trace.generated_hypothesis_ids, hid)) {
          push_unique_valid(trace.retrieved_hypothesis_ids, hid);
        }
      }
      for (std::uint64_t eid : st.evidence_ids) {
        if (hyp_engine_.has_evidence(eid) &&
            !contains_u64(trace.outcome_evidence_refs, eid)) {
          push_unique_valid(trace.evidence_refs, eid);
        }
      }
    }
    trace.winning_hypothesis_id =
        (rres.winning_hypothesis_id != 0 && hyp_engine_.has_hypothesis(rres.winning_hypothesis_id))
            ? rres.winning_hypothesis_id
            : 0;
    trace.pending_prediction_id = pending_pred_id;
    trace.baseline_prediction = out.baseline_prediction;
    trace.reasoning_prediction = rres.predicted_outcome;
    trace.final_prediction = out.output_prediction;
    trace.reasoning_confidence = out.reasoning_confidence;
    trace.epistemic_uncertainty = out.epistemic_uncertainty;
    trace.ood_uncertainty = out.reasoning_ood_uncertainty;
    trace.knowledge_state = out.reasoning_knowledge_state;
    trace.reasoning_decision = out.reasoning_decision;
    trace.reasoning_invoked = out.reasoning_invoked;
    trace.reasoning_applied = out.reasoning_applied_to_decision;
    trace.abstained = out.decision_abstention_applied;
    trace.action_deferred = out.action_deferred;
    trace.info_requested = out.info_requested;
    trace.candidate_strategies = {"g_mem", "g_pred", "g_sim", "g_hyp", "g_replay", "g_explore"};
    trace.baseline_strategy_gains = out.baseline_strategy_gains;
    trace.final_strategy_gains = out.strategy_gains;
    trace.baseline_decision =
        "strat=" + std::to_string(static_cast<int>(out.baseline_chosen_strategy));
    trace.final_decision = "strat=" + std::to_string(static_cast<int>(out.chosen_strategy));
    trace.decision_changed = out.decision_changed;
    trace.decision_change_reason = out.decision_change_reason;
    trace.baseline_action = out.baseline_action;
    trace.selected_action = out.planned_action;
    trace.has_outcome = has_ext_target;
    trace.outcome_ref = has_ext_target ? ("env_step_" + std::to_string(step_count_)) : "";
    trace.pre_outcome_prediction_error = out.pre_outcome_prediction_mse;
    trace.baseline_prediction_error = baseline_pred_err;
    trace.prediction_error = post_mse;
    trace.hypothesis_revisions_after = out.reasoning_outcome_revisions;
    trace.hypothesis_revised_from_outcome = (out.reasoning_outcome_revisions > 0);
    trace.target_leakage_detected = false;
    trace.reasoning_steps = rres.trace;
    for (auto& st : trace.reasoning_steps) {
      st.hypothesis_ids.erase(
          std::remove_if(st.hypothesis_ids.begin(), st.hypothesis_ids.end(),
                         [&](std::uint64_t id) { return !hyp_engine_.has_hypothesis(id); }),
          st.hypothesis_ids.end());
      st.evidence_ids.erase(
          std::remove_if(st.evidence_ids.begin(), st.evidence_ids.end(),
                         [&](std::uint64_t id) { return !hyp_engine_.has_evidence(id); }),
          st.evidence_ids.end());
    }
    trace.multi_hop_invoked = out.multi_hop_invoked;
    trace.multi_hop_found = out.multi_hop_found;
    trace.multi_hop_abstained = out.multi_hop_abstained;
    trace.multi_hop_conclusion = out.multi_hop_conclusion;
    trace.multi_hop_composed_relation = out.multi_hop_composed_relation;
    trace.multi_hop_confidence = out.multi_hop_confidence;
    trace.multi_hop_hops_used = out.multi_hop_hops_used;
    trace.multi_hop_intermediate_states = out.multi_hop_intermediate_states;
    trace.multi_hop_provenance = out.multi_hop_provenance;
    trace.structural_transfer_invoked = out.structural_transfer_invoked;
    trace.transfer_source_schema_id = out.transfer_source_schema_id;
    trace.transfer_decision = out.transfer_decision;
    trace.transfer_validation_passed = out.transfer_validation_passed;
    trace.transfer_surface_similarity = out.transfer_surface_similarity;
    trace.transfer_structural_similarity = out.transfer_structural_similarity;
    trace.transfer_functional_equivalence = out.transfer_functional_equivalence;
    trace.transfer_causal_equivalence = out.transfer_causal_equivalence;
    trace.negative_transfer_rejected = out.negative_transfer_rejected;
    trace.skill_gate_invoked = out.skill_gate_invoked;
    trace.skill_gate_outcome = out.skill_gate_outcome;
    trace.selected_skill_id = out.selected_skill_id;
    trace.selected_skill_name = out.selected_skill_name;
    trace.skill_gate_reason = out.skill_gate_reason;
    trace.post_outcome_transfer_updated = out.post_outcome_transfer_updated;
    trace.post_outcome_skill_updated = out.post_outcome_skill_updated;
    trace.transfer_role_mapping_applied = out.transfer_role_mapping_applied;
    trace.transfer_dimension_mismatch = out.transfer_dimension_mismatch;
    trace.transfer_scalar_rescaled = out.transfer_scalar_rescaled;
    trace.transfer_requires_more_info = out.transfer_requires_more_info;
    trace.transfer_missing_source_roles = out.transfer_missing_source_roles;
    trace.transfer_additional_target_roles = out.transfer_additional_target_roles;
    trace.transfer_unsupported_dimensions = out.transfer_unsupported_dimensions;
    trace.transfer_vector_provenance_count = out.transfer_vector_provenance_count;
    trace.active_components_chain.push_back("observation");
    if (out.wm_retrieval_hit || input.allow_wm_retrieval) {
      trace.active_components_chain.push_back("working_memory");
      if (out.wm_used_in_prediction) {
        trace.component_influence_notes.push_back("wm_shifted_prediction_prior");
      }
    }
    if (out.dam_familiarity > 0.0 || out.dam_version_count > 0) {
      trace.active_components_chain.push_back("episodic_dam");
    }
    if (out.vsa_retrieval_hit || out.used_vsa_binding) {
      trace.active_components_chain.push_back("vsa_kb");
    }
    if (out.reasoning_invoked) {
      trace.active_components_chain.push_back("hypothesis_engine");
      if (out.reasoning_applied_to_decision) {
        trace.component_influence_notes.push_back("hypothesis_engine_modulated_prediction_or_strategy");
      }
    }
    if (out.multi_hop_invoked) {
      trace.active_components_chain.push_back("multi_hop_reasoner");
      if (out.multi_hop_found) {
        trace.component_influence_notes.push_back("multi_hop_found:" + out.multi_hop_conclusion);
      } else if (out.multi_hop_abstained) {
        trace.component_influence_notes.push_back("multi_hop_abstained");
      }
    }
    if (out.structural_transfer_invoked) {
      trace.active_components_chain.push_back("structural_transfer");
      trace.component_influence_notes.push_back(
          std::string("transfer_") + reasoning::transfer_decision_name(out.transfer_decision) +
          (out.transfer_role_mapping_applied ? ":role_mapped" : ":identity_ablation"));
    }
    if (out.skill_gate_invoked) {
      trace.active_components_chain.push_back("procedural_skill_gate");
      trace.component_influence_notes.push_back(
          std::string("skill_gate_") + skill_gate_outcome_name(out.skill_gate_outcome));
    }
    if (out.post_outcome_transfer_updated || out.post_outcome_skill_updated ||
        out.reasoning_outcome_revisions > 0) {
      trace.active_components_chain.push_back("outcome_feedback_revision");
    }
    last_decision_trace_ = trace;
    out.decision_trace = std::move(trace);
  }

  out.base_cycle.step_latency_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  out.base_cycle.tracked_live_bytes = mem.tracked_live_bytes;
  out.base_cycle.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.base_cycle.within_budget = (mem.tracked_live_bytes <= cfg_.budget.max_ram_bytes);

  if (diag_) {
    if (out.hypothesis_falsified &&
        diag_->is_enabled(diag::Subsystem::SelfCorrection, diag::DiagLevel::INFO,
                          diag::EventCategory::StateTransition)) {
      diag_->emit_event(diag::DiagLevel::INFO, diag::Subsystem::SelfCorrection,
                        diag::EventCategory::StateTransition, "hypothesis.falsified", "WARN",
                        "scalar_err=" + std::to_string(out.scalar_error), "NeuralPredictive",
                        "{\"ref_err\":" + std::to_string(hyp_err_ema_) + "}", "",
                        diag::EvidenceOrigin::Observed);
    }
    if (diag_->is_enabled(diag::Subsystem::Prediction, diag::DiagLevel::DEBUG,
                          diag::EventCategory::Execution)) {
      std::string ppl = "{\"pre_mse\":" + std::to_string(pre_mse) +
                        ",\"post_mse\":" + std::to_string(post_mse) +
                        ",\"w_pc\":" + std::to_string(w_pc) +
                        ",\"w_sp\":" + std::to_string(w_sp) +
                        ",\"w_cf\":" + std::to_string(w_cf) +
                        ",\"utility\":" + std::to_string(utility) + "}";
      diag_->emit_event(diag::DiagLevel::DEBUG, diag::Subsystem::Prediction,
                        diag::EventCategory::Execution, "prediction.fused", "OK", "3way_neural",
                        "mse=" + std::to_string(post_mse), ppl, "",
                        diag::EvidenceOrigin::Computed);
    }
    if (has_ext_target && input.enable_plasticity &&
        diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::DEBUG,
                          diag::EventCategory::LearningUpdate)) {
      diag::LearningOpRecord lop;
      lop.module_name = "deliberate_step";
      lop.param_group = "pc+eprop+cfc+cls+ctrl";
      lop.learning_rate = out.base_cycle.plasticity.learning_rate;
      lop.pred_error_before = pre_mse;
      lop.pred_error_after = post_mse;
      lop.rep_dim_before = pre_snap.rep_active_dim;
      lop.rep_dim_after = out.active_rep_dim;
      diag_->record_learning_op(lop, diag::DiagLevel::DEBUG);
    }
    if (diag_->is_enabled(diag::Subsystem::GoalManagement, diag::DiagLevel::DEBUG,
                          diag::EventCategory::Decision)) {
      std::string gpl = "{\"objective_kind\":" + std::to_string(static_cast<int>(obj.kind)) +
                        ",\"urgency\":" + std::to_string(obj.urgency) +
                        ",\"lp\":" + std::to_string(obj.learning_progress) +
                        ",\"dyn_objectives\":" + std::to_string(dynamic_objectives_.size()) + "}";
      diag_->emit_event(diag::DiagLevel::DEBUG, diag::Subsystem::GoalManagement,
                        diag::EventCategory::Decision, "objective.active", "OK", obj.rationale,
                        "kind=" + std::to_string(static_cast<int>(obj.kind)), gpl, "",
                        diag::EvidenceOrigin::Computed);
    }
    if (diag_->is_enabled(diag::Subsystem::Controller, diag::DiagLevel::DEBUG,
                          diag::EventCategory::Decision)) {
      std::string cpl = "{\"strategy\":" + std::to_string(static_cast<int>(out.chosen_strategy)) +
                        ",\"g_mem\":" + std::to_string(g_mem) +
                        ",\"g_pred\":" + std::to_string(g_pred) +
                        ",\"g_hyp\":" + std::to_string(g_hyp) +
                        ",\"wm_used\":" + std::string(out.wm_used_in_prediction ? "true" : "false") +
                        ",\"vsa_used\":" +
                        std::string(out.vsa_used_in_prediction ? "true" : "false") + "}";
      diag_->emit_event(diag::DiagLevel::DEBUG, diag::Subsystem::Controller,
                        diag::EventCategory::Decision, "controller.gains_selected", "OK",
                        "strat=" + std::to_string(out.matched_strategy_id),
                        "u=" + std::to_string(utility), cpl, "", diag::EvidenceOrigin::Computed);
    }
    if (diag_->is_enabled(diag::Subsystem::WorldModel, diag::DiagLevel::TRACE,
                          diag::EventCategory::Execution)) {
      std::string wpl = "{\"prior_std\":" + std::to_string(prior_std) +
                        ",\"ep_kl\":" + std::to_string(ep_kl) +
                        ",\"ep_unc\":" + std::to_string(out.epistemic_uncertainty) + "}";
      diag_->emit_event(diag::DiagLevel::TRACE, diag::Subsystem::WorldModel,
                        diag::EventCategory::Execution, "world_model.epistemic_state", "OK",
                        "obs_norm=" + std::to_string(math::l2_norm(input.observation.span())),
                        "unc=" + std::to_string(out.epistemic_uncertainty), wpl, "",
                        diag::EvidenceOrigin::Computed);
    }
    if (capture_step_delta) {
      const auto post_snap = capture_local_telemetry(*this);
      if (root_span.active()) {
        root_span.set_state_delta(build_local_step_delta_json(pre_snap, post_snap));
      }
    }
    if (root_span.active()) {
      root_span.set_output_ref("mse=" + std::to_string(post_mse) +
                               ",strat=" + std::to_string(static_cast<int>(out.chosen_strategy)));
    }
  }

  return out;
}

void RedQueenAgent::set_continual_config(const learning::ContinualLearningConfig& cfg) {
  cfg_.continual = cfg;
  cl_bank_.set_config(cfg);
  if (cfg_.continual.enable_synaptic_stabilization) {
    pc_net_.set_ewc_lambda(cfg_.continual.ewc_lambda_pc);
    cfc_core_.set_ewc_lambda(cfg_.continual.ewc_lambda_cfc);
    eprop_core_.set_ewc_lambda(cfg_.continual.ewc_lambda_eprop);
    world_model_.set_ewc_lambda(cfg_.continual.ewc_lambda_wm);
  } else {
    pc_net_.set_ewc_lambda(0.0);
    cfc_core_.set_ewc_lambda(0.0);
    eprop_core_.set_ewc_lambda(0.0);
    world_model_.set_ewc_lambda(0.0);
  }
}

void RedQueenAgent::snapshot_consolidation_anchors() {
  pc_net_.snapshot_consolidation_anchor(cfg_.continual.anchor_ema_blend);
  cfc_core_.snapshot_consolidation_anchor(cfg_.continual.anchor_ema_blend);
  eprop_core_.snapshot_consolidation_anchor(cfg_.continual.anchor_ema_blend);
  world_model_.snapshot_consolidation_anchor(cfg_.continual.anchor_ema_blend);
  cl_bank_.record_stabilization_snapshot();
  if (diag_ && diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::DEBUG,
                                 diag::EventCategory::LearningUpdate)) {
    diag_->emit_event(
        diag::DiagLevel::DEBUG, diag::Subsystem::Learning, diag::EventCategory::LearningUpdate,
        "cl.stabilization_updated", "OK", "step=" + std::to_string(step_count_), "anchor_snapshot",
        "{\"pc_omega\":" + std::to_string(pc_net_.fisher_importance_sum()) +
            ",\"cfc_omega\":" + std::to_string(cfc_core_.fisher_importance_sum()) +
            ",\"eprop_omega\":" + std::to_string(eprop_core_.fisher_importance_sum()) +
            ",\"wm_omega\":" + std::to_string(world_model_.fisher_importance_sum()) + "}",
        "", diag::EvidenceOrigin::Computed);
  }
}

bool RedQueenAgent::resolve_dam_conflict(std::uint64_t record_id, std::uint64_t selected_version,
                                         const std::string& reason) {
  const bool ok = cls_.hippocampus_mut().resolve_conflict(record_id, selected_version, reason);
  if (ok) {
    const auto rsum = cl_bank_.resolve_conflict_by_version(record_id, selected_version, reason);
    if (diag_ && diag_->is_enabled(diag::Subsystem::Memory, diag::DiagLevel::INFO,
                                   diag::EventCategory::MemoryOp)) {
      diag_->emit_event(
          diag::DiagLevel::INFO, diag::Subsystem::Memory, diag::EventCategory::MemoryOp,
          "cl.conflict_resolved", "OK", "dam_id=" + std::to_string(record_id),
          "ver=" + std::to_string(selected_version),
          "{\"reason\":\"" + diag::DiagnosticSession::json_escape(reason) +
              "\",\"selected\":" + std::to_string(rsum.selected_count) +
              ",\"rejected\":" + std::to_string(rsum.rejected_count) + "}",
          "", diag::EvidenceOrigin::Observed);
    }
  }
  return ok;
}

double RedQueenAgent::consolidate(std::size_t num_replays, double lr) {
  return consolidate_budgeted(num_replays, lr, cfg_.continual.consolidation_budget_ms);
}

double RedQueenAgent::consolidate_budgeted(std::size_t max_replays, double lr, double budget_ms) {
  diag::ScopedTrace span(diag_, diag::Subsystem::Memory, diag::DiagLevel::INFO,
                         diag::EventCategory::MemoryOp, "memory.consolidate",
                         "replays=" + std::to_string(max_replays));
  if (max_replays == 0 || !std::isfinite(lr) || lr <= 0.0 ||
      cfg_.continual.replay_mode == learning::ReplaySelectionMode::NoReplay) {
    return 0.0;
  }

  const std::size_t eff_limit = (cfg_.continual.max_replays_per_consolidate > 0)
                                    ? std::min(max_replays, cfg_.continual.max_replays_per_consolidate)
                                    : max_replays;
  const double eff_budget = (budget_ms >= 0.0) ? budget_ms : cfg_.continual.consolidation_budget_ms;
  core::Stopwatch sw;

  if (cl_bank_.records().empty()) {
    cls_.consolidate_replay(eff_limit, lr);
    const double res = cls_.consolidate_replay_into(pc_net_, eff_limit, lr);
    if (diag_ && diag_->is_enabled(diag::Subsystem::Replay, diag::DiagLevel::INFO,
                                   diag::EventCategory::Replay)) {
      diag_->emit_event(diag::DiagLevel::INFO, diag::Subsystem::Replay, diag::EventCategory::Replay,
                        "replay.consolidated", "OK", "replays=" + std::to_string(eff_limit),
                        "loss=" + std::to_string(res),
                        "{\"episodes\":" + std::to_string(cls_.hippocampus().episodic_count()) +
                            ",\"lr\":" + std::to_string(lr) +
                            ",\"replay_loss\":" + std::to_string(res) + "}",
                        "", diag::EvidenceOrigin::Computed);
    }
    if (span.active()) {
      span.set_output_ref("replay_loss=" + std::to_string(res));
    }
    return res;
  }

  const auto batch = cl_bank_.select_replay_batch(eff_limit, step_count_, cl_rng_);
  if (diag_ && diag_->is_enabled(diag::Subsystem::Replay, diag::DiagLevel::DEBUG,
                                 diag::EventCategory::Replay)) {
    diag_->emit_event(diag::DiagLevel::DEBUG, diag::Subsystem::Replay, diag::EventCategory::Replay,
                      "cl.replay_selected", "OK", "selected=" + std::to_string(batch.indices.size()),
                      "deferred=" + std::to_string(batch.deferred_conflict_count),
                      "{\"skipped\":" + std::to_string(batch.skipped_low_priority) + "}", "",
                      diag::EvidenceOrigin::Computed);
  }

  double loss_sum = 0.0;
  std::size_t executed = 0;
  std::size_t wm_replayed = 0;
  std::size_t cfc_replayed = 0;
  std::size_t eprop_replayed = 0;
  std::size_t vsa_promoted = 0;

  for (std::size_t i = 0; i < batch.indices.size(); ++i) {
    if (eff_budget > 0.0 && i > 0 && sw.elapsed_ms() >= eff_budget) {
      break;
    }
    const std::size_t idx = batch.indices[i];
    const auto rec_copy = cl_bank_.records()[idx];
    if (rec_copy.conflict_flag && !rec_copy.conflict_resolved) {
      continue;
    }

    const double pc_loss = pc_net_.learn_step(rec_copy.observation, rec_copy.target, lr);
    if (cfg_.continual.enable_synaptic_stabilization) {
      pc_net_.accumulate_fisher_importance(cfg_.continual.fisher_decay);
    }

    if (cfg_.continual.enable_cross_subsystem_routing) {
      cfc_core_.consolidate_replay_step(rec_copy.observation, rec_copy.dt, rec_copy.target,
                                        lr * 0.40, lr * 0.12, true);
      ++cfc_replayed;
      eprop_core_.consolidate_replay_step(rec_copy.observation, rec_copy.target,
                                          lr * 0.15, lr * 0.30, true);
      ++eprop_replayed;
      if (rec_copy.has_transition &&
          wm_replayed < cfg_.continual.max_world_model_replays_per_cycle &&
          rec_copy.prev_observation.size() == cfg_.obs_dim &&
          rec_copy.next_observation.size() == cfg_.obs_dim &&
          rec_copy.action.size() == cfg_.action_dim) {
        world_model_.consolidate_transition_replay(
            rec_copy.prev_observation, rec_copy.action, rec_copy.next_observation,
            rec_copy.reward, rec_copy.dt, lr * 0.25);
        ++wm_replayed;
      }
      if (!rec_copy.vsa_promoted && rec_copy.has_concept &&
          rec_copy.concept_id < concepts_.size() && rec_copy.support_count >= 3 &&
          rec_copy.confidence >= 0.75 && rec_copy.stability_score >= 0.65) {
        if (cfg_.enable_mkb_cognitive_coupling) {
          ensure_mkb_schemas_initialized();
          const auto& cp = concepts_[rec_copy.concept_id];
          mkb::BinaryConceptId mkb_cid = mkb::kInvalidMkbId;
          if (const auto* mc = mkb_store_.find_by_prototype(cp.id)) {
            mkb_cid = mc->concept_id;
          } else {
            std::vector<double> obs_v(cp.obs_centroid.data(), cp.obs_centroid.data() + cp.obs_centroid.size());
            std::vector<double> lat_v(cp.latent_centroid.data(),
                                      cp.latent_centroid.data() + cp.latent_centroid.size());
            std::vector<double> tgt_v(cp.expected_target.data(),
                                      cp.expected_target.data() + cp.expected_target.size());
            auto cr = mkb_store_.create_or_link_prototype(
                cp.id, mkb::MkbConceptStore::hash_symbol_key(cp.symbol_name), obs_v, lat_v, tgt_v,
                cp.radius_ema, step_count_, 0);
            if (cr.ok()) mkb_cid = cr.value;
          }
          if (mkb_cid != mkb::kInvalidMkbId) {
            std::vector<std::uint64_t> dam_ids;
            if (rec_copy.dam_record_id != 0) dam_ids.push_back(rec_copy.dam_record_id);
            if (mkb_store_.record_consolidation_anchor(mkb_cid, rec_copy.confidence,
                                                       rec_copy.support_count,
                                                       rec_copy.stability_score, step_count_,
                                                       dam_ids)
                    .ok()) {
              if (mkb_attr_consolidated_stability_ != mkb::kInvalidMkbId) {
                mkb::AttributeValue av;
                av.kind = mkb::AttributeValueKind::Boolean;
                av.bool_val = true;
                (void)mkb_store_.assert_attribute(mkb_cid, mkb_attr_consolidated_stability_, av,
                                                  mkb::Polarity::Affirmed, rec_copy.confidence,
                                                  step_count_);
              }
              cl_bank_.record_symbolic_promotion(idx);
              ++vsa_promoted;
            }
          }
        } else {
          // Phase 1.1.2 (Task A): Restore legacy symbolic promotion when MKB coupling is OFF
          // without mutating or coupling the MKB store.
          cl_bank_.record_symbolic_promotion(idx);
          ++vsa_promoted;
        }
      }
    }
    if (cfg_.enable_mkb_cognitive_coupling && mkb_store_.experiences().size() > 256) {
      (void)mkb_store_.compact_experiences(256);
    }

    cl_bank_.record_replayed(idx, step_count_, pc_loss);
    loss_sum += pc_loss;
    ++executed;
  }

  // Keep CLS neocortex lightly aligned with DAM episodic buffer as well
  cls_.consolidate_replay(std::min<std::size_t>(executed, 4), lr * 0.5);

  if (cfg_.continual.enable_synaptic_stabilization && executed > 0) {
    snapshot_consolidation_anchors();
  }

  const double mean_loss = (executed > 0) ? (loss_sum / static_cast<double>(executed)) : 0.0;
  const std::string routing_summary =
      "pc=" + std::to_string(executed) + ",cfc=" + std::to_string(cfc_replayed) +
      ",eprop=" + std::to_string(eprop_replayed) + ",wm=" + std::to_string(wm_replayed) +
      ",vsa=" + std::to_string(vsa_promoted) +
      ",deferred=" + std::to_string(batch.deferred_conflict_count);
  cl_bank_.record_consolidation_cycle(mean_loss, routing_summary);

  if (diag_) {
    if (diag_->is_enabled(diag::Subsystem::Replay, diag::DiagLevel::INFO,
                          diag::EventCategory::Replay)) {
      diag_->emit_event(diag::DiagLevel::INFO, diag::Subsystem::Replay, diag::EventCategory::Replay,
                        "cl.consolidation_executed", "OK", "executed=" + std::to_string(executed),
                        "loss=" + std::to_string(mean_loss),
                        "{\"episodes\":" + std::to_string(cl_bank_.records().size()) +
                            ",\"lr\":" + std::to_string(lr) +
                            ",\"elapsed_ms\":" + std::to_string(sw.elapsed_ms()) +
                            ",\"routing\":\"" + routing_summary + "\"}",
                        "", diag::EvidenceOrigin::Computed);
      diag_->emit_event(diag::DiagLevel::INFO, diag::Subsystem::Replay, diag::EventCategory::Replay,
                        "replay.consolidated", "OK", "replays=" + std::to_string(executed),
                        "loss=" + std::to_string(mean_loss),
                        "{\"episodes\":" + std::to_string(cls_.hippocampus().episodic_count()) +
                            ",\"lr\":" + std::to_string(lr) +
                            ",\"replay_loss\":" + std::to_string(mean_loss) + "}",
                        "", diag::EvidenceOrigin::Computed);
    }
    if (diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::DEBUG,
                          diag::EventCategory::LearningUpdate)) {
      diag_->emit_event(diag::DiagLevel::DEBUG, diag::Subsystem::Learning,
                        diag::EventCategory::LearningUpdate, "cl.routing_decision", "OK",
                        "step=" + std::to_string(step_count_), routing_summary, "{}", "",
                        diag::EvidenceOrigin::Computed);
    }
  }
  if (span.active()) {
    span.set_output_ref("replay_loss=" + std::to_string(mean_loss));
  }
  return mean_loss;
}

bool RedQueenAgent::solve_math(const std::string& expr, double& out_result) {
  diag::ScopedTrace span(diag_, diag::Subsystem::Reasoning, diag::DiagLevel::DEBUG,
                         diag::EventCategory::Execution, "reasoning.solve_math", expr);
  const bool ok = math_proc_.evaluate_expression(expr, out_result);
  if (ok) {
    math::Vector wm_vec(cfg_.wm_dim, 0.0);
    wm_vec[0] = std::tanh(out_result * 0.01);
    working_memory_.write_slot(working_memory_.select_eviction_slot(), wm_vec, 0.9, 0.8, step_count_);
  }
  if (span.active()) {
    span.set_status(ok ? "OK" : "FAIL");
    span.set_output_ref(ok ? std::to_string(out_result) : "parse_or_eval_error");
  }
  return ok;
}

reasoning::PolynomialHypothesis RedQueenAgent::discover_law(const std::vector<double>& xs,
                                                            const std::vector<double>& ys,
                                                            std::size_t max_degree) {
  diag::ScopedTrace span(diag_, diag::Subsystem::Hypothesis, diag::DiagLevel::INFO,
                         diag::EventCategory::Execution, "hypothesis.discover_law",
                         "n=" + std::to_string(xs.size()) + ",max_deg=" + std::to_string(max_degree));
  const auto hyp = math_proc_.discover_polynomial_law(xs, ys, max_degree);
  if (span.active()) {
    span.set_output_ref("deg=" + std::to_string(hyp.degree) + ",mse=" + std::to_string(hyp.mse));
  }
  return hyp;
}

void RedQueenAgent::cap_vsa_kb_norm(double max_norm) {
  if (max_norm <= 0.0 || vsa_kb_.empty()) return;
  const double n = math::l2_norm(vsa_kb_.span());
  if (!std::isfinite(n)) {
    for (std::size_t i = 0; i < vsa_kb_.size(); ++i) vsa_kb_[i] = 0.0;
    return;
  }
  if (n > max_norm) {
    const double s = max_norm / n;
    for (std::size_t i = 0; i < vsa_kb_.size(); ++i) vsa_kb_[i] *= s;
  }
}

void RedQueenAgent::sync_vsa_kb_view() {
  if (vsa_kb_.size() != cfg_.vsa_dim) return;
  bool any_nonzero = false;
  for (std::size_t i = 0; i < cfg_.vsa_dim; ++i) {
    const double nf = (i < vsa_nonfact_kb_.size()) ? vsa_nonfact_kb_[i] : 0.0;
    const double fr = (i < vsa_facts_raw_.size()) ? vsa_facts_raw_[i] : 0.0;
    const double v = nf + fr;
    vsa_kb_[i] = v;
    if (v != 0.0) any_nonzero = true;
  }
  cap_vsa_kb_norm(cfg_.vsa_capacity.kb_max_norm);
  has_vsa_kb_ = any_nonzero && (math::l2_norm(vsa_kb_.span()) > 0.0);
}

void RedQueenAgent::add_vsa_nonfact_binding(const math::Vector& vec, double scale) {
  if (vec.size() != vsa_kb_.size() || !std::isfinite(scale)) return;
  if (vsa_nonfact_kb_.size() == vsa_kb_.size()) {
    constexpr double kMaxNonfactNorm = 2.5;
    const double nf_norm = math::l2_norm(vsa_nonfact_kb_.span());
    const double eff_scale = (nf_norm > 2.0) ? (0.4 * scale) : scale;
    math::axpy(eff_scale, vec.span(), vsa_nonfact_kb_.span());
    const double post_norm = math::l2_norm(vsa_nonfact_kb_.span());
    if (!std::isfinite(post_norm)) {
      vsa_nonfact_kb_.zero();
    } else if (post_norm > kMaxNonfactNorm) {
      const double decay = kMaxNonfactNorm / post_norm;
      for (std::size_t i = 0; i < vsa_nonfact_kb_.size(); ++i) vsa_nonfact_kb_[i] *= decay;
    }
  }
  sync_vsa_kb_view();
}

void RedQueenAgent::rebuild_vsa_kb_from_facts() {
  if (vsa_facts_raw_.size() != cfg_.vsa_dim) {
    vsa_facts_raw_ = math::Vector(cfg_.vsa_dim, 0.0);
  } else {
    vsa_facts_raw_.zero();
  }
  for (auto& f : vsa_facts_) {
    if (!f.active || f.encoded_vec.size() != cfg_.vsa_dim) {
      f.kb_weight = 0.0;
      continue;
    }
    const double w = std::clamp(f.confidence, 0.15, 1.0);
    f.kb_weight = w;
    math::axpy(w, f.encoded_vec.span(), vsa_facts_raw_.span());
  }
  vsa_kb_mutations_since_reconcile_ = 0;
  ++vsa_stats_.full_rebuilds;
  sync_vsa_kb_view();
}

void RedQueenAgent::reconcile_vsa_kb() {
  rebuild_vsa_kb_from_facts();
}

bool RedQueenAgent::lookup_symbol_effect(const std::string& sym, math::Vector& out_effect) const {
  auto it = symbol_effects_.find(sym);
  if (it != symbol_effects_.end() && it->second.size() == cfg_.target_dim) {
    out_effect = it->second;
    return true;
  }
  for (const auto& cp : concepts_) {
    if (cp.symbol_name == sym && cp.expected_target.size() == cfg_.target_dim) {
      out_effect = cp.expected_target;
      return true;
    }
  }
  return false;
}

void RedQueenAgent::bind_symbol_effect(const std::string& symbol_name,
                                       const math::Vector& target_effect) {
  if (target_effect.size() != cfg_.target_dim) {
    throw std::invalid_argument("RedQueenAgent::bind_symbol_effect target_dim mismatch");
  }
  for (std::size_t i = 0; i < target_effect.size(); ++i) {
    if (!std::isfinite(target_effect[i])) {
      throw std::invalid_argument("RedQueenAgent::bind_symbol_effect non-finite value");
    }
  }
  symbol_effects_[symbol_name] = target_effect;
}

void RedQueenAgent::store_working_memory_context(const math::Vector& key_obs,
                                                 const math::Vector& content_target,
                                                 double gate,
                                                 double salience,
                                                 double confidence) {
  if (key_obs.empty() || content_target.empty()) {
    throw std::invalid_argument("RedQueenAgent::store_working_memory_context empty vector");
  }
  math::Vector k_vec(cfg_.wm_dim, 0.0);
  const std::size_t kn = std::min(cfg_.wm_dim, key_obs.size());
  for (std::size_t d = 0; d < kn; ++d) k_vec[d] = key_obs[d];
  math::Vector c_vec(cfg_.wm_dim, 0.0);
  const std::size_t cn = std::min(cfg_.wm_dim, content_target.size());
  for (std::size_t d = 0; d < cn; ++d) c_vec[d] = content_target[d];
  const std::size_t slot = working_memory_.select_eviction_slot();
  working_memory_.write_slot_with_key(slot, k_vec, c_vec, gate, salience, step_count_, confidence);
}

std::size_t RedQueenAgent::vsa_conflict_count() const noexcept {
  std::size_t count = 0;
  for (const auto& f : vsa_facts_) {
    if (f.has_conflict && !f.resolved) ++count;
  }
  return count;
}

std::size_t RedQueenAgent::vsa_estimated_memory_bytes() const noexcept {
  std::size_t bytes = vsa_.estimated_memory_bytes() +
                      (vsa_kb_.size() + vsa_nonfact_kb_.size() + vsa_facts_raw_.size()) * sizeof(double) +
                      vsa_facts_.capacity() * sizeof(reasoning::VsaFactRecord);
  for (const auto& f : vsa_facts_) {
    bytes += f.estimated_bytes() - sizeof(reasoning::VsaFactRecord);
  }
  return bytes;
}

reasoning::VsaStorageStats RedQueenAgent::vsa_storage_stats() const noexcept {
  reasoning::VsaStorageStats s = vsa_stats_;
  s.fact_count = vsa_facts_.size();
  s.active_fact_count = 0;
  s.protected_fact_count = 0;
  s.unresolved_conflict_count = 0;
  for (const auto& f : vsa_facts_) {
    if (f.active) ++s.active_fact_count;
    const bool unresolved = (f.has_conflict && !f.resolved);
    if (unresolved) ++s.unresolved_conflict_count;
    if (unresolved || f.reasoning_critical) ++s.protected_fact_count;
  }
  s.estimated_memory_bytes = vsa_estimated_memory_bytes();
  s.vocab_size = vsa_.vocab_size();
  return s;
}

double RedQueenAgent::compute_vsa_fact_retention_score(
    const reasoning::VsaFactRecord& f) const noexcept {
  const std::uint64_t ref_step = std::max(step_count_, f.last_accessed_step);
  const std::uint64_t last_step = std::max(f.timestamp_step, f.last_accessed_step);
  const std::uint64_t age = (ref_step >= last_step) ? (ref_step - last_step) : 0ULL;

  const double conf_term = 0.35 * std::clamp(f.confidence, 0.0, 1.0);
  const double ret_term =
      0.25 * std::min(1.0, std::log1p(static_cast<double>(f.retrieval_count)) / 3.0);
  const std::uint64_t extra_sup = (f.support_count > 1) ? (f.support_count - 1) : 0;
  const double sup_term =
      0.15 * std::min(1.0, std::log1p(static_cast<double>(extra_sup)) / 2.5);
  double prov_w = 0.65;
  if (f.provenance == "verified" || f.provenance == "ground_truth" || f.provenance == "direct") {
    prov_w = 1.0;
  } else if (f.provenance == "noisy" || f.provenance == "low_trust" ||
             f.provenance == "tentative") {
    prov_w = 0.30;
  }
  const double prov_term = 0.15 * prov_w;
  const double rec_term = 0.10 / (1.0 + 0.002 * static_cast<double>(age));
  const double active_bonus = f.active ? 0.50 : 0.0;
  return active_bonus + conf_term + ret_term + sup_term + prov_term + rec_term;
}

void RedQueenAgent::touch_vsa_facts(const std::string& subj, const std::string& rel) {
  for (auto& f : vsa_facts_) {
    if (f.subject == subj && f.relation == rel && f.active) {
      ++f.retrieval_count;
      f.last_accessed_step = step_count_;
    }
  }
}

void RedQueenAgent::release_fact_symbol_refs(const reasoning::VsaFactRecord& f,
                                             const std::string& keep_s,
                                             const std::string& keep_r,
                                             const std::string& keep_o) {
  const std::string* syms[3] = {&f.subject, &f.relation, &f.object};
  for (const std::string* sp : syms) {
    auto it = vsa_fact_sym_refs_.find(*sp);
    if (it != vsa_fact_sym_refs_.end()) {
      if (it->second > 1) {
        --it->second;
      } else {
        vsa_fact_sym_refs_.erase(it);
        const bool needed_incoming = (*sp == keep_s || *sp == keep_r || *sp == keep_o);
        const bool pinned = (vsa_pinned_syms_.find(*sp) != vsa_pinned_syms_.end());
        if (!needed_incoming && !pinned && symbol_effects_.find(*sp) == symbol_effects_.end()) {
          vsa_.erase_symbol(*sp);
          if (cfg_.enable_mkb_cognitive_coupling) {
            const auto removed_cid =
                mkb_store_.erase_orphaned_vsa_concept(mkb::MkbConceptStore::hash_symbol_key(*sp));
            if (removed_cid != mkb::kInvalidMkbId) {
              mkb_lexical_decoder_.unbind_target(removed_cid);
            }
          }
        }
      }
    }
  }
}

void RedQueenAgent::register_relation(const std::string& subj, const std::string& rel,
                                      const std::string& obj) {
  register_relation_checked(subj, rel, obj, 1.0, "direct", false);
}

void RedQueenAgent::register_relation_with_meta(const std::string& subj, const std::string& rel,
                                                const std::string& obj, double confidence,
                                                const std::string& provenance) {
  register_relation_checked(subj, rel, obj, confidence, provenance, false);
}

bool RedQueenAgent::mark_fact_reasoning_critical(const std::string& subj, const std::string& rel,
                                                 const std::string& obj, bool critical) {
  for (auto& f : vsa_facts_) {
    if (f.subject == subj && f.relation == rel && f.object == obj) {
      f.reasoning_critical = critical;
      return true;
    }
  }
  return false;
}

reasoning::VsaWriteResult RedQueenAgent::register_relation_checked(
    const std::string& subj, const std::string& rel, const std::string& obj, double confidence,
    const std::string& provenance, bool reasoning_critical) {
  ++vsa_stats_.total_writes;
  reasoning::VsaWriteResult res;
  const double clamped_conf = std::isfinite(confidence) ? std::clamp(confidence, 0.0, 1.0) : 0.0;

  if (subj.empty() || rel.empty() || obj.empty()) {
    res.rejected = true;
    res.reason = "empty_symbol_field";
    res.estimated_bytes = vsa_estimated_memory_bytes();
    ++vsa_stats_.total_rejected;
    return res;
  }

  // 1) Check existing structured facts sharing (subj, rel)
  std::size_t exact_idx = vsa_facts_.size();
  std::size_t same_sr_count = 0;
  for (std::size_t i = 0; i < vsa_facts_.size(); ++i) {
    if (vsa_facts_[i].subject == subj && vsa_facts_[i].relation == rel) {
      ++same_sr_count;
      if (vsa_facts_[i].object == obj) {
        exact_idx = i;
      }
    }
  }

  if (exact_idx < vsa_facts_.size()) {
    // Repeated identical fact: reinforce support & version without consuming a new slot
    auto& f = vsa_facts_[exact_idx];
    ++f.support_count;
    ++f.version;
    f.timestamp_step = step_count_;
    f.confidence = (f.provenance == provenance)
                       ? std::max(f.confidence, clamped_conf)
                       : std::clamp(1.0 - (1.0 - f.confidence) * (1.0 - clamped_conf), 0.0, 1.0);
    if (reasoning_critical) f.reasoning_critical = true;
    if (!provenance.empty()) f.provenance = provenance;

    const double new_w = f.active ? std::clamp(f.confidence, 0.15, 1.0) : 0.0;
    const double delta_w = new_w - f.kb_weight;
    if (std::abs(delta_w) > 0.0 && f.encoded_vec.size() == cfg_.vsa_dim) {
      math::axpy(delta_w, f.encoded_vec.span(), vsa_facts_raw_.span());
      f.kb_weight = new_w;
      ++vsa_stats_.incremental_kb_updates;
      if (cfg_.vsa_capacity.auto_reconcile_interval > 0 &&
          ++vsa_kb_mutations_since_reconcile_ >= cfg_.vsa_capacity.auto_reconcile_interval) {
        rebuild_vsa_kb_from_facts();
      } else {
        sync_vsa_kb_view();
      }
    }
    res.stored = true;
    res.reinforced = true;
    res.fact_id = f.id;
    res.estimated_bytes = vsa_estimated_memory_bytes();
    res.reason = "reinforced_existing_fact";
    if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::TRACE,
                                    diag::EventCategory::MemoryOp)) {
      diag_->emit_event(diag::DiagLevel::TRACE, diag::Subsystem::Reasoning,
                        diag::EventCategory::MemoryOp, "vsa.register_relation", "OK",
                        subj + ":" + rel, obj,
                        "{\"reinforced\":true,\"confidence\":" + std::to_string(f.confidence) + "}",
                        "", diag::EvidenceOrigin::Observed);
    }
    return res;
  }

  // 2) New distinct fact: check BOTH max_facts AND max_memory_bytes before mutating vocab/RNG/storage!
  auto extra_str = [](const std::string& s) -> std::size_t {
    return (s.capacity() > 15) ? (s.capacity() + 1) : 0;
  };
  const std::string eff_prov = provenance.empty() ? std::string("direct") : provenance;
  std::size_t new_sym_cnt = 0;
  if (!vsa_.has_symbol(subj)) ++new_sym_cnt;
  if (rel != subj && !vsa_.has_symbol(rel)) ++new_sym_cnt;
  if (obj != subj && obj != rel && !vsa_.has_symbol(obj)) ++new_sym_cnt;
  const std::size_t per_sym_bytes = cfg_.vsa_dim * sizeof(double) + 128;
  const std::size_t incoming_record_bytes =
      sizeof(reasoning::VsaFactRecord) + cfg_.vsa_dim * sizeof(double) +
      extra_str(subj) + extra_str(rel) + extra_str(obj) + extra_str(eff_prov);
  const std::size_t cur_bytes = vsa_estimated_memory_bytes();
  const std::size_t vector_grow_pad =
      (vsa_facts_.size() == vsa_facts_.capacity())
          ? std::max<std::size_t>(1, vsa_facts_.capacity()) * sizeof(reasoning::VsaFactRecord)
          : 0;
  const std::size_t incoming_delta_bytes =
      incoming_record_bytes + new_sym_cnt * per_sym_bytes + vector_grow_pad;

  const bool over_facts = (vsa_facts_.size() + 1 > cfg_.vsa_capacity.max_facts);
  const bool over_bytes = (cur_bytes + incoming_delta_bytes > cfg_.vsa_capacity.max_memory_bytes);

  std::vector<std::size_t> victims_to_evict;
  if (over_facts || over_bytes) {
    if (cfg_.vsa_capacity.max_facts == 0 ||
        cfg_.vsa_capacity.overflow_policy == reasoning::VsaOverflowPolicy::StrictRejectOnCapacity) {
      res.rejected = true;
      res.reason = over_facts ? "strict_max_facts_reached" : "strict_max_memory_bytes_reached";
      res.estimated_bytes = cur_bytes;
      ++vsa_stats_.total_rejected;
      if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::WARN,
                                      diag::EventCategory::MemoryOp)) {
        diag_->emit_event(diag::DiagLevel::WARN, diag::Subsystem::Reasoning,
                          diag::EventCategory::MemoryOp, "vsa.capacity_rejected", "WARN",
                          subj + ":" + rel, obj, "{\"reason\":\"" + res.reason + "\"}", "",
                          diag::EvidenceOrigin::Observed);
      }
      return res;
    }

    // Score unprotected eviction candidates (never evict unresolved conflicts, critical facts, or conflict partner)
    struct EvictCand {
      std::size_t idx = 0;
      double score = 0.0;
      std::uint64_t id = 0;
    };
    std::vector<EvictCand> cands;
    cands.reserve(vsa_facts_.size());
    for (std::size_t i = 0; i < vsa_facts_.size(); ++i) {
      const auto& f = vsa_facts_[i];
      const bool unresolved_conf = (f.has_conflict && !f.resolved);
      const bool same_sr_partner = (f.subject == subj && f.relation == rel);
      if (unresolved_conf || f.reasoning_critical || same_sr_partner) continue;
      cands.push_back({i, compute_vsa_fact_retention_score(f), f.id});
    }
    std::sort(cands.begin(), cands.end(), [](const EvictCand& a, const EvictCand& b) {
      if (std::abs(a.score - b.score) > 1e-12) return a.score < b.score;
      return a.id < b.id;
    });

    std::size_t sim_count = vsa_facts_.size();
    std::size_t sim_bytes = cur_bytes + incoming_record_bytes + new_sym_cnt * per_sym_bytes;
    // Simulate reference counts so freed orphan symbol bytes are accounted accurately
    std::unordered_map<std::string, std::size_t> sim_refs = vsa_fact_sym_refs_;
    for (const auto& c : cands) {
      if (sim_count + 1 <= cfg_.vsa_capacity.max_facts &&
          sim_bytes <= cfg_.vsa_capacity.max_memory_bytes) {
        break;
      }
      const auto& vf = vsa_facts_[c.idx];
      victims_to_evict.push_back(c.idx);
      --sim_count;
      const std::size_t vf_bytes = std::min(sim_bytes, vf.estimated_bytes());
      sim_bytes -= vf_bytes;
      const std::string* vsyms[3] = {&vf.subject, &vf.relation, &vf.object};
      for (const std::string* sp : vsyms) {
        auto rit = sim_refs.find(*sp);
        if (rit != sim_refs.end()) {
          if (rit->second > 1) {
            --rit->second;
          } else {
            sim_refs.erase(rit);
            const bool keep = (*sp == subj || *sp == rel || *sp == obj) ||
                              (vsa_pinned_syms_.find(*sp) != vsa_pinned_syms_.end()) ||
                              (symbol_effects_.find(*sp) != symbol_effects_.end());
            if (!keep && sim_bytes > per_sym_bytes) {
              sim_bytes -= per_sym_bytes;
            }
          }
        }
      }
    }

    if (sim_count + 1 > cfg_.vsa_capacity.max_facts ||
        sim_bytes > cfg_.vsa_capacity.max_memory_bytes) {
      res.rejected = true;
      res.reason = (sim_count + 1 > cfg_.vsa_capacity.max_facts)
                       ? "capacity_full_all_protected"
                       : "memory_budget_full_all_protected";
      res.estimated_bytes = cur_bytes;
      ++vsa_stats_.total_rejected;
      if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::WARN,
                                      diag::EventCategory::MemoryOp)) {
        diag_->emit_event(diag::DiagLevel::WARN, diag::Subsystem::Reasoning,
                          diag::EventCategory::MemoryOp, "vsa.capacity_rejected", "WARN",
                          subj + ":" + rel, obj,
                          "{\"reason\":\"" + res.reason + "\",\"bytes\":" +
                              std::to_string(cur_bytes) + "}",
                          "", diag::EvidenceOrigin::Observed);
      }
      return res;
    }
  }

  // Execute approved evictions cleanly in descending index order (keep vector compact!)
  if (!victims_to_evict.empty()) {
    std::sort(victims_to_evict.begin(), victims_to_evict.end(), std::greater<std::size_t>());
    for (std::size_t v_idx : victims_to_evict) {
      const auto victim = std::move(vsa_facts_[v_idx]);
      if (victim.kb_weight != 0.0 && victim.encoded_vec.size() == cfg_.vsa_dim) {
        math::axpy(-victim.kb_weight, victim.encoded_vec.span(), vsa_facts_raw_.span());
        ++vsa_stats_.incremental_kb_updates;
      }
      vsa_facts_.erase(vsa_facts_.begin() + static_cast<std::ptrdiff_t>(v_idx));
      bool same_triple_kept = false;
      for (const auto& kf : vsa_facts_) {
        if (kf.subject == victim.subject && kf.relation == victim.relation &&
            kf.object == victim.object) {
          same_triple_kept = true;
          break;
        }
      }
      if (cfg_.enable_mkb_cognitive_coupling && !same_triple_kept) {
        const auto* src_m =
            mkb_store_.find_by_vsa_hash(mkb::MkbConceptStore::hash_symbol_key(victim.subject));
        const auto* obj_m =
            mkb_store_.find_by_vsa_hash(mkb::MkbConceptStore::hash_symbol_key(victim.object));
        auto rtit = mkb_rel_name_map_.find(mkb::MkbConceptStore::hash_symbol_key(victim.relation));
        if (src_m && obj_m && rtit != mkb_rel_name_map_.end()) {
          (void)mkb_store_.remove_relation_triple(src_m->concept_id, rtit->second, obj_m->concept_id,
                                                  0, false);
        }
      }
      release_fact_symbol_refs(victim, subj, rel, obj);
      ++vsa_stats_.total_evicted;
      ++res.evicted_count;
      if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::INFO,
                                      diag::EventCategory::MemoryOp)) {
        diag_->emit_event(diag::DiagLevel::INFO, diag::Subsystem::Reasoning,
                          diag::EventCategory::MemoryOp, "vsa.fact_evicted", "OK",
                          victim.subject + ":" + victim.relation, victim.object,
                          "{\"fact_id\":" + std::to_string(victim.id) +
                              ",\"conf\":" + std::to_string(victim.confidence) +
                              ",\"retrievals\":" + std::to_string(victim.retrieval_count) + "}",
                          "", diag::EvidenceOrigin::Computed);
      }
    }
    if (vsa_facts_.capacity() > std::max<std::size_t>(64, vsa_facts_.size() * 2)) {
      vsa_facts_.shrink_to_fit();
    }
  }

  // Track externally pre-existing unreferenced symbols as pinned before encoding
  const std::string* new_syms[3] = {&subj, &rel, &obj};
  for (const std::string* sp : new_syms) {
    if (vsa_.has_symbol(*sp) && vsa_fact_sym_refs_.find(*sp) == vsa_fact_sym_refs_.end()) {
      vsa_pinned_syms_[*sp] = true;
    }
  }

  reasoning::VsaFactRecord rec;
  rec.id = next_vsa_fact_id_++;
  rec.subject = subj;
  rec.relation = rel;
  rec.object = obj;
  rec.confidence = clamped_conf;
  rec.timestamp_step = step_count_;
  rec.last_accessed_step = step_count_;
  rec.provenance = eff_prov;
  rec.version = same_sr_count + 1;
  rec.support_count = 1;
  rec.reasoning_critical = reasoning_critical;
  rec.encoded_vec = vsa_.encode_relation(subj, rel, obj);
  rec.active = true;
  rec.resolved = true;

  ++vsa_fact_sym_refs_[subj];
  ++vsa_fact_sym_refs_[rel];
  ++vsa_fact_sym_refs_[obj];

  bool conflict_triggered = false;
  for (auto& existing_f : vsa_facts_) {
    if (existing_f.subject == subj && existing_f.relation == rel) {
      conflict_triggered = true;
      existing_f.has_conflict = true;
      existing_f.resolved = false;
      if (!existing_f.active) {
        existing_f.active = true;
        const double w_ex = std::clamp(existing_f.confidence, 0.15, 1.0);
        const double dw = w_ex - existing_f.kb_weight;
        if (std::abs(dw) > 0.0 && existing_f.encoded_vec.size() == cfg_.vsa_dim) {
          math::axpy(dw, existing_f.encoded_vec.span(), vsa_facts_raw_.span());
          existing_f.kb_weight = w_ex;
          ++vsa_stats_.incremental_kb_updates;
        }
      }
    }
  }
  if (conflict_triggered) {
    rec.has_conflict = true;
    rec.resolved = false;
  }

  const double w_new = std::clamp(rec.confidence, 0.15, 1.0);
  rec.kb_weight = w_new;
  if (rec.encoded_vec.size() == cfg_.vsa_dim) {
    math::axpy(w_new, rec.encoded_vec.span(), vsa_facts_raw_.span());
    ++vsa_stats_.incremental_kb_updates;
  }

  res.stored = true;
  res.conflict_triggered = conflict_triggered;
  res.fact_id = rec.id;
  vsa_facts_.push_back(std::move(rec));

  if (cfg_.vsa_capacity.auto_reconcile_interval > 0 &&
      ++vsa_kb_mutations_since_reconcile_ >= cfg_.vsa_capacity.auto_reconcile_interval) {
    rebuild_vsa_kb_from_facts();
  } else {
    sync_vsa_kb_view();
  }
  res.estimated_bytes = vsa_estimated_memory_bytes();
  res.reason = conflict_triggered ? "stored_with_conflict" : "stored";

  // Mirror validated relational assertions into binary MKB Concept/Relation structures (zero text in core).
  if (cfg_.enable_mkb_cognitive_coupling) {
    ensure_mkb_schemas_initialized();
    auto resolve_or_mint_sym_concept = [&](const std::string& s) -> mkb::BinaryConceptId {
      const std::uint64_t h = mkb::MkbConceptStore::hash_symbol_key(s);
      const bool existed = (mkb_store_.find_by_vsa_hash(h) != nullptr);
      auto cr = mkb_store_.create_or_link_vsa_symbol(h, step_count_, 0);
      if (!cr.ok()) return mkb::kInvalidMkbId;
      if (!existed && mkb_lexical_decoder_.is_enabled()) {
        (void)mkb_lexical_decoder_.bind_lexical_form(cr.value, s, "und", 1.0, false);
      }
      return cr.value;
    };
    const mkb::BinaryConceptId src_cid = resolve_or_mint_sym_concept(subj);
    const mkb::BinaryConceptId obj_cid = resolve_or_mint_sym_concept(obj);
    const std::uint64_t r_hash = mkb::MkbConceptStore::hash_symbol_key(rel);
    mkb::BinaryRelationTypeId rtid = mkb::kInvalidMkbId;
    auto rtit = mkb_rel_name_map_.find(r_hash);
    if (rtit != mkb_rel_name_map_.end()) {
      rtid = rtit->second;
    } else {
      mkb::BinaryRelationType spec;
      spec.is_antisymmetric = false;
      spec.is_functional_subject_rel = true;
      auto rtr = mkb_store_.register_relation_type(spec);
      if (rtr.ok()) {
        rtid = rtr.value;
        mkb_rel_name_map_[r_hash] = rtid;
        if (mkb_lexical_decoder_.is_enabled()) {
          (void)mkb_lexical_decoder_.bind_lexical_form(rtid, rel, "und", 1.0, false);
        }
      }
    }
    if (src_cid != mkb::kInvalidMkbId && obj_cid != mkb::kInvalidMkbId &&
        rtid != mkb::kInvalidMkbId) {
      (void)mkb_store_.assert_relation(src_cid, rtid, obj_cid, clamped_conf, step_count_, 0);
    }
  }

  if (diag_) {
    if (diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::TRACE,
                          diag::EventCategory::MemoryOp)) {
      diag_->emit_event(
          diag::DiagLevel::TRACE, diag::Subsystem::Reasoning, diag::EventCategory::MemoryOp,
          "vsa.register_relation", conflict_triggered ? "WARN" : "OK", subj + ":" + rel, obj,
          "{\"confidence\":" + std::to_string(clamped_conf) +
              ",\"provenance\":\"" + eff_prov + "\"" +
              ",\"evicted\":" + std::to_string(res.evicted_count) +
              ",\"conflict\":" + std::string(conflict_triggered ? "true" : "false") + "}",
          "", diag::EvidenceOrigin::Observed);
    }
    if (conflict_triggered &&
        diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::WARN,
                          diag::EventCategory::MemoryOp)) {
      diag_->emit_event(diag::DiagLevel::WARN, diag::Subsystem::Reasoning,
                        diag::EventCategory::MemoryOp, "vsa.conflict_detected", "WARN",
                        subj + ":" + rel, obj,
                        "{\"conflicting_count\":" + std::to_string(same_sr_count + 1) + "}", "",
                        diag::EvidenceOrigin::Observed);
    }
  }
  return res;
}

bool RedQueenAgent::resolve_relation_conflict(const std::string& subj, const std::string& rel,
                                              const std::string& chosen_obj,
                                              const std::string& reason) {
  bool found_chosen = false;
  for (const auto& f : vsa_facts_) {
    if (f.subject == subj && f.relation == rel && f.object == chosen_obj) {
      found_chosen = true;
      break;
    }
  }
  if (!found_chosen) return false;
  for (auto& f : vsa_facts_) {
    if (f.subject == subj && f.relation == rel) {
      f.resolved = true;
      f.resolution_reason = reason;
      f.active = (f.object == chosen_obj);
      const double target_w = f.active ? std::clamp(f.confidence, 0.15, 1.0) : 0.0;
      const double dw = target_w - f.kb_weight;
      if (std::abs(dw) > 0.0 && f.encoded_vec.size() == cfg_.vsa_dim) {
        math::axpy(dw, f.encoded_vec.span(), vsa_facts_raw_.span());
        f.kb_weight = target_w;
        ++vsa_stats_.incremental_kb_updates;
      }
    }
  }
  if (cfg_.vsa_capacity.auto_reconcile_interval > 0 &&
      ++vsa_kb_mutations_since_reconcile_ >= cfg_.vsa_capacity.auto_reconcile_interval) {
    rebuild_vsa_kb_from_facts();
  } else {
    sync_vsa_kb_view();
  }
  if (cfg_.enable_mkb_cognitive_coupling) {
    const auto* src_m =
        mkb_store_.find_by_vsa_hash(mkb::MkbConceptStore::hash_symbol_key(subj));
    const auto* obj_m =
        mkb_store_.find_by_vsa_hash(mkb::MkbConceptStore::hash_symbol_key(chosen_obj));
    auto rtit = mkb_rel_name_map_.find(mkb::MkbConceptStore::hash_symbol_key(rel));
    if (src_m && obj_m && rtit != mkb_rel_name_map_.end()) {
      (void)mkb_store_.resolve_functional_relation_conflict(
          src_m->concept_id, rtit->second, obj_m->concept_id, step_count_);
    }
  }
  if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::INFO,
                                 diag::EventCategory::MemoryOp)) {
    diag_->emit_event(diag::DiagLevel::INFO, diag::Subsystem::Reasoning,
                      diag::EventCategory::MemoryOp, "vsa.conflict_resolved", "OK",
                      subj + ":" + rel, chosen_obj, "{\"reason\":\"" + reason + "\"}", "",
                      diag::EvidenceOrigin::Observed);
  }
  return true;
}

reasoning::VsaQueryResult RedQueenAgent::query_relation_detailed(const std::string& subj,
                                                                 const std::string& rel,
                                                                 std::size_t top_k) const {
  if (!has_vsa_kb_) {
    reasoning::VsaQueryResult empty;
    empty.subject = subj;
    empty.relation = rel;
    empty.noise_sigma = vsa_.noise_sigma();
    empty.status = reasoning::VsaQueryStatus::NoMatch;
    return empty;
  }
  std::size_t active_facts = 0;
  for (const auto& f : vsa_facts_) {
    if (f.active) ++active_facts;
  }
  return vsa_.evaluate_relation_query(vsa_kb_, subj, rel, vsa_facts_,
                                      std::max<std::size_t>(1, active_facts), top_k);
}

std::vector<reasoning::CleanupResult> RedQueenAgent::query_relation(const std::string& subj,
                                                                    const std::string& rel,
                                                                    std::size_t top_k) {
  const auto res = query_relation_detailed(subj, rel, top_k);
  if (res.status != reasoning::VsaQueryStatus::NoMatch) {
    touch_vsa_facts(subj, rel);
  }
  return res.raw_candidates;
}

math::Vector RedQueenAgent::infer_relational_operator(
    const std::vector<std::pair<std::string, std::string>>& domain_pairs) {
  if (domain_pairs.empty()) {
    throw std::invalid_argument("RedQueenAgent::infer_relational_operator requires pairs");
  }
  std::vector<math::Vector> mappings;
  mappings.reserve(domain_pairs.size());
  for (const auto& [src, dst] : domain_pairs) {
    mappings.push_back(vsa_.bind(vsa_.symbol(src), vsa_.permute(vsa_.symbol(dst), 1)));
  }
  math::Vector rel_op = vsa_.bundle(mappings);

  math::Vector wm_vec(cfg_.wm_dim, 0.0);
  const std::size_t n = std::min(cfg_.wm_dim, rel_op.size());
  for (std::size_t i = 0; i < n; ++i) wm_vec[i] = rel_op[i] * 8.0;
  working_memory_.write_slot(working_memory_.select_eviction_slot(), wm_vec, 1.0, 1.4, step_count_);
  return rel_op;
}

std::vector<reasoning::CleanupResult> RedQueenAgent::apply_relational_operator(
    const math::Vector& rel_op, const std::string& query_symbol, std::size_t top_k) const {
  const math::Vector* q_vec = vsa_.find_symbol(query_symbol);
  if (!q_vec) {
    return {};
  }
  const math::Vector noisy_permuted = vsa_.bind(rel_op, *q_vec);
  const math::Vector decoded = vsa_.permute(noisy_permuted, -1);
  return vsa_.cleanup(decoded, top_k);
}

std::vector<math::Vector> RedQueenAgent::imagine_plan(const math::Vector& current_obs,
                                                      std::size_t horizon,
                                                      std::size_t candidates,
                                                      std::size_t elites,
                                                      std::size_t iters,
                                                      double act_min,
                                                      double act_max,
                                                      double dt) {
  diag::ScopedTrace span(diag_, diag::Subsystem::Planning, diag::DiagLevel::DEBUG,
                         diag::EventCategory::Execution, "planning.imagine_plan",
                         "h=" + std::to_string(horizon) + ",cand=" + std::to_string(candidates));
  world_model_.observe_initial(current_obs);
  const auto plan = world_model_.plan_cem(horizon, candidates, elites, iters, act_min, act_max, dt);
  if (span.active()) {
    span.set_output_ref("steps=" + std::to_string(plan.size()));
  }
  return plan;
}

SubgoalPlanResult RedQueenAgent::plan_with_subgoals(
    const math::Vector& current_obs, const math::Vector& final_goal,
    std::size_t horizon_per_stage, double action_min, double action_max, double dt,
    const std::vector<math::Vector>& candidate_waypoints) {
  if (current_obs.size() != cfg_.obs_dim || final_goal.size() != cfg_.obs_dim) {
    throw std::invalid_argument("RedQueenAgent::plan_with_subgoals dimension mismatch");
  }

  constexpr double kGoalWeight = 3.5;
  constexpr double kTerminalWeight = 6.0;
  const std::size_t total_horizon = horizon_per_stage * 2;

  simulation::LatentWorldModel wm_direct = world_model_;
  wm_direct.observe_initial(current_obs);
  math::Vector direct_end;
  const auto direct_plan = wm_direct.plan_cem_toward_goal(
      final_goal, kGoalWeight, total_horizon, 96, 12, 5, action_min, action_max, dt,
      nullptr, &direct_end);
  double direct_env_rew = 0.0;
  wm_direct.observe_initial(current_obs);
  wm_direct.imagine_observation(direct_plan, dt, &direct_env_rew);
  const double direct_total = direct_env_rew - kTerminalWeight * sq_dist(direct_end, final_goal);

  SubgoalPlanResult best;
  best.chosen_subgoal = final_goal;
  best.first_action = direct_plan.empty() ? math::Vector(cfg_.action_dim, 0.0) : direct_plan[0];
  best.imagined_total_score = direct_total;
  best.direct_imagined_score = direct_total;
  best.subgoal_used = false;

  for (const auto& wp : candidate_waypoints) {
    if (wp.size() != cfg_.obs_dim) continue;
    simulation::LatentWorldModel wm_stage1 = world_model_;
    wm_stage1.observe_initial(current_obs);
    const auto leg1_plan = wm_stage1.plan_cem_toward_goal(
        wp, kGoalWeight, horizon_per_stage, 96, 12, 5, action_min, action_max, dt, nullptr, nullptr);
    double leg1_env_rew = 0.0;
    simulation::LatentWorldModel wm_stage2 = wm_stage1;
    wm_stage2.observe_initial(current_obs);
    wm_stage2.imagine_and_advance(leg1_plan, dt, &leg1_env_rew);

    math::Vector leg2_end;
    const auto leg2_plan = wm_stage2.plan_cem_toward_goal(
        final_goal, kGoalWeight, horizon_per_stage, 96, 12, 5, action_min, action_max, dt,
        nullptr, &leg2_end);
    double leg2_env_rew = 0.0;
    wm_stage2.imagine_observation(leg2_plan, dt, &leg2_env_rew);

    const double total_score =
        leg1_env_rew + leg2_env_rew - kTerminalWeight * sq_dist(leg2_end, final_goal);
    if (total_score > best.imagined_total_score) {
      best.imagined_total_score = total_score;
      best.chosen_subgoal = wp;
      best.first_action = leg1_plan.empty() ? math::Vector(cfg_.action_dim, 0.0) : leg1_plan[0];
      best.subgoal_used = true;
    }
  }

  math::Vector wm_sub(cfg_.wm_dim, 0.0), wm_fin(cfg_.wm_dim, 0.0);
  const std::size_t n_copy = std::min(cfg_.wm_dim, cfg_.obs_dim);
  for (std::size_t i = 0; i < n_copy; ++i) {
    wm_sub[i] = best.chosen_subgoal[i];
    wm_fin[i] = final_goal[i];
  }
  working_memory_.write_slot(0, wm_sub, 1.0, 1.6, step_count_);
  if (cfg_.wm_slots > 1) {
    working_memory_.write_slot(1, wm_fin, 1.0, 1.3, step_count_);
  }
  return best;
}

SubgoalPlanResult RedQueenAgent::plan_autonomous_subgoals(
    const math::Vector& current_obs, const math::Vector& final_goal,
    std::size_t horizon_per_stage, double action_min, double action_max, double dt,
    const math::Vector& subgoal_min_in, const math::Vector& subgoal_max_in) {
  if (current_obs.size() != cfg_.obs_dim || final_goal.size() != cfg_.obs_dim) {
    RQ_DIAG_ERROR(diag_, diag::ErrorCategory::DimensionMismatch, diag::Subsystem::Planning,
                  "obs_dim=" + std::to_string(cfg_.obs_dim),
                  "cur=" + std::to_string(current_obs.size()) + ",goal=" + std::to_string(final_goal.size()),
                  "{\"fn\":\"plan_autonomous_subgoals\"}",
                  std::vector<std::string>{"Caller passed observation or goal with wrong dimension"});
    throw std::invalid_argument("RedQueenAgent::plan_autonomous_subgoals dimension mismatch");
  }
  diag::ScopedTrace plan_span(diag_, diag::Subsystem::Planning, diag::DiagLevel::DEBUG,
                              diag::EventCategory::Execution, "planning.autonomous_subgoals",
                              "h_stage=" + std::to_string(horizon_per_stage));

  // Derive bounds automatically from learned manifold history whenever caller supplies empty bounds!
  math::Vector eff_min(cfg_.obs_dim, -1.5);
  math::Vector eff_max(cfg_.obs_dim, 1.5);
  if (subgoal_min_in.size() == cfg_.obs_dim && subgoal_max_in.size() == cfg_.obs_dim) {
    eff_min = subgoal_min_in;
    eff_max = subgoal_max_in;
  } else {
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      eff_min[d] = std::min(current_obs[d], final_goal[d]);
      eff_max[d] = std::max(current_obs[d], final_goal[d]);
      if (has_obs_bounds_) {
        eff_min[d] = std::min(eff_min[d], obs_min_[d]);
        eff_max[d] = std::max(eff_max[d], obs_max_[d]);
      }
      if (world_model_.has_obs_stats() && d < world_model_.obs_min().size() &&
          d < world_model_.obs_max().size()) {
        eff_min[d] = std::min(eff_min[d], world_model_.obs_min()[d]);
        eff_max[d] = std::max(eff_max[d], world_model_.obs_max()[d]);
      }
      if (!world_model_.is_mode_dimension(d) && eff_max[d] - eff_min[d] < 0.75) {
        const double mid = 0.5 * (eff_min[d] + eff_max[d]);
        eff_min[d] = mid - 0.75;
        eff_max[d] = mid + 0.75;
      }
    }
  }

  constexpr double kGoalWeight = 3.5;
  constexpr double kTerminalWeight = 6.0;
  const std::size_t total_horizon = horizon_per_stage * 2;

  const bool has_haz = world_model_.has_hazard_samples();
  const double sim_rew_w = has_haz ? 0.35 : 1.0;
  simulation::LatentWorldModel wm_direct = world_model_;
  wm_direct.observe_initial(current_obs);
  math::Vector direct_end;
  const auto direct_plan = wm_direct.plan_cem_toward_goal(
      final_goal, kGoalWeight, total_horizon, 72, 10, 4, action_min, action_max, dt,
      nullptr, &direct_end, sim_rew_w, has_haz);
  double direct_env_rew = 0.0;
  wm_direct.observe_initial(current_obs);
  wm_direct.imagine_observation(direct_plan, dt, &direct_env_rew);
  const double direct_risk = world_model_.estimate_segment_risk(current_obs, final_goal, 9);
  const double direct_total =
      direct_env_rew - kTerminalWeight * sq_dist(direct_end, final_goal) - 3.5 * direct_risk;

  SubgoalPlanResult best;
  best.chosen_subgoal = final_goal;
  best.first_action = direct_plan.empty() ? math::Vector(cfg_.action_dim, 0.0) : direct_plan[0];
  best.imagined_total_score = direct_total;
  best.direct_imagined_score = direct_total;
  best.subgoal_used = false;

  simulation::LatentWorldModel wm1 = world_model_;
  simulation::LatentWorldModel wm2 = world_model_;
  auto eval_subgoal = [&](const math::Vector& wp, std::size_t cand, std::size_t elite,
                          std::size_t iters, math::Vector& out_first_act) -> double {
    wm1 = world_model_;
    wm1.observe_initial(current_obs);
    const auto leg1 = wm1.plan_cem_toward_goal(wp, kGoalWeight, horizon_per_stage, cand, elite,
                                               iters, action_min, action_max, dt, nullptr, nullptr,
                                               sim_rew_w, has_haz);
    double r1 = 0.0;
    wm2 = wm1;
    wm2.observe_initial(current_obs);
    wm2.imagine_and_advance(leg1, dt, &r1);

    math::Vector leg2_end;
    const auto leg2 = wm2.plan_cem_toward_goal(final_goal, kGoalWeight, horizon_per_stage, cand,
                                               elite, iters, action_min, action_max, dt, nullptr,
                                               &leg2_end, sim_rew_w, has_haz);
    double r2 = 0.0;
    wm2.imagine_observation(leg2, dt, &r2);
    out_first_act = leg1.empty() ? math::Vector(cfg_.action_dim, 0.0) : leg1[0];
    const double seg_risk = world_model_.estimate_segment_risk(current_obs, wp, 7) +
                            world_model_.estimate_segment_risk(wp, final_goal, 7);
    return r1 + r2 - kTerminalWeight * sq_dist(leg2_end, final_goal) - 3.5 * seg_risk;
  };

  // Query domain-agnostic Episodic Transition Topology Graph BEFORE stochastic CEM search!
  std::vector<math::Vector> graph_seeds;
  const auto gpath =
      world_model_.plan_graph_waypoints(current_obs, final_goal, stalled_subgoals_, 0.42);
  if (gpath.found && !gpath.waypoints.empty()) {
    if (gpath.contains_mode_switch) {
      // Discrete causal bottleneck: target the node where the sparse mode jump occurred
      for (std::size_t k = 0; k < gpath.waypoints.size(); ++k) {
        if (k < gpath.is_switch_target.size() && gpath.is_switch_target[k]) {
          math::Vector wp(cfg_.obs_dim, 0.0);
          for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
            wp[d] = std::clamp(gpath.waypoints[k][d], eff_min[d], eff_max[d]);
          }
          graph_seeds.push_back(wp);
          // Also evaluate the approach centroid just before the jump if available
          if (k > 0) {
            math::Vector pre_wp(cfg_.obs_dim, 0.0);
            for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
              pre_wp[d] = std::clamp(gpath.waypoints[k - 1][d], eff_min[d], eff_max[d]);
            }
            graph_seeds.push_back(pre_wp);
          }
          break;
        }
      }
      // If a rare causal mode transition lies on the shortest safe path, immediately refine
      // and return it so stochastic CEM smoothing can never overwrite the causal detour!
      if (!graph_seeds.empty()) {
        math::Vector act_sw;
        const double sw_score = eval_subgoal(graph_seeds[0], 84, 10, 4, act_sw);
        if (std::isfinite(sw_score)) {
          best.chosen_subgoal = graph_seeds[0];
          best.first_action = act_sw;
          best.imagined_total_score = sw_score;
          best.subgoal_used = true;
          const double honest_gain = sw_score - direct_total;
          if (honest_gain > 0.5) {
            record_procedural_skill(current_obs, final_goal, best.chosen_subgoal,
                                    best.first_action, honest_gain);
          }
          math::Vector wm_sub(cfg_.wm_dim, 0.0), wm_fin(cfg_.wm_dim, 0.0);
          const std::size_t n_copy = std::min(cfg_.wm_dim, cfg_.obs_dim);
          for (std::size_t i = 0; i < n_copy; ++i) {
            wm_sub[i] = best.chosen_subgoal[i];
            wm_fin[i] = final_goal[i];
          }
          if (wm_write_allowed_in_cycle_) {
            working_memory_.write_slot(0, wm_sub, 1.0, 1.7, step_count_);
            if (cfg_.wm_slots > 1) {
              working_memory_.write_slot(1, wm_fin, 1.0, 1.3, step_count_);
            }
          }
          return best;
        }
      }
    } else {
      // Continuous obstacle detour: pick waypoints on the safe graph path with largest
      // perpendicular deviation from the straight line [current_obs -> final_goal]!
      math::Vector line_dir(cfg_.obs_dim, 0.0);
      double line_len_sq = 0.0;
      for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
        if (world_model_.is_mode_dimension(d)) continue;
        line_dir[d] = final_goal[d] - current_obs[d];
        line_len_sq += line_dir[d] * line_dir[d];
      }
      struct ScoredWp {
        math::Vector wp;
        double lat_score;
      };
      std::vector<ScoredWp> ranked_wp;
      for (const auto& raw_wp : gpath.waypoints) {
        math::Vector wp(cfg_.obs_dim, 0.0);
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          wp[d] = std::clamp(raw_wp[d], eff_min[d], eff_max[d]);
        }
        double proj = 0.0;
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          if (world_model_.is_mode_dimension(d)) continue;
          proj += (wp[d] - current_obs[d]) * line_dir[d];
        }
        const double alpha = (line_len_sq > 1e-6) ? std::clamp(proj / line_len_sq, 0.0, 1.0) : 0.0;
        double lat_sq = 0.0;
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          if (world_model_.is_mode_dimension(d)) continue;
          const double p_d = current_obs[d] + alpha * line_dir[d];
          const double diff = wp[d] - p_d;
          lat_sq += diff * diff;
        }
        const double local_risk = world_model_.estimate_segment_risk(wp, wp, 1);
        ranked_wp.push_back({std::move(wp), std::sqrt(lat_sq) - 0.35 * local_risk});
      }
      std::sort(ranked_wp.begin(), ranked_wp.end(),
                [](const ScoredWp& a, const ScoredWp& b) { return a.lat_score > b.lat_score; });
      for (std::size_t i = 0; i < std::min<std::size_t>(6, ranked_wp.size()); ++i) {
        graph_seeds.push_back(std::move(ranked_wp[i].wp));
      }
    }
  }

  math::DeterministicRng sub_rng(cfg_.seed + 31337ULL + step_count_);
  math::Vector sub_mean(cfg_.obs_dim, 0.0);
  math::Vector sub_std(cfg_.obs_dim, 0.0);
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    sub_mean[d] = 0.5 * (eff_min[d] + eff_max[d]);
    sub_std[d] = 0.45 * std::max(0.05, eff_max[d] - eff_min[d]);
  }

  struct SubCand {
    math::Vector wp;
    math::Vector act;
    double score = -std::numeric_limits<double>::infinity();
  };

  // Adaptive compute-budgeted planning: strong base precision scaled upward by epistemic uncertainty
  const double unc_scale = std::clamp(world_model_.estimate_prior_uncertainty(), 0.0, 1.5);
  const std::size_t kSubPop = (unc_scale > 0.45) ? 28 : 24;
  const std::size_t kElites = 6;
  const int kIters = 3;
  const std::size_t screen_cand = (unc_scale > 0.45) ? 16 : 12;
  const std::size_t screen_elite = 4;
  const std::size_t screen_iters = 2;
  const std::size_t eval_cand = (unc_scale > 0.45) ? 56 : 48;
  const std::size_t eval_elite = 8;
  std::vector<SubCand> pop(kSubPop);

  math::Vector best_wp = final_goal;
  math::Vector best_wp_act = best.first_action;
  double best_wp_score = direct_total;

  // Build priority index over discovered concepts: highest epistemic novelty + recency/diversity
  std::vector<std::size_t> ranked_concepts(concepts_.size());
  for (std::size_t i = 0; i < concepts_.size(); ++i) ranked_concepts[i] = i;
  std::sort(ranked_concepts.begin(), ranked_concepts.end(), [&](std::size_t a, std::size_t b) {
    return concepts_[a].transition_novelty > concepts_[b].transition_novelty;
  });

  auto is_valid_subgoal = [&](const math::Vector& wp) -> bool {
    if (wp.size() != cfg_.obs_dim) return false;
    if (world_model_.has_mode_transition_between(current_obs, wp)) return true;
    double d_cur_sq = 0.0, d_goal_sq = 0.0;
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      if (world_model_.is_mode_dimension(d) || world_model_.dim_weight(d) <= 0.5) continue;
      const double dc = wp[d] - current_obs[d];
      const double dg = wp[d] - final_goal[d];
      d_cur_sq += dc * dc;
      d_goal_sq += dg * dg;
    }
    if (std::sqrt(d_cur_sq) < 0.28) return false;
    if (direct_risk >= 0.25) {
      if (std::sqrt(d_goal_sq) < 0.30) return false;
      // Reject non-detour waypoints whose first leg still cuts straight through the direct hazard
      if (world_model_.estimate_segment_risk(current_obs, wp, 9) > 0.45 * direct_risk) {
        return false;
      }
    }
    return true;
  };

  // Gate procedural skills before allowing them to seed subgoal planning
  std::vector<const ProceduralSkill*> gated_skills;
  if (!procedural_skills_.empty()) {
    SkillGateContext sctx;
    sctx.current_obs = current_obs;
    sctx.goal_obs = final_goal;
    sctx.domain_id = "default";
    sctx.epistemic_uncertainty = world_model_.epistemic_novelty(current_obs);
    for (const auto& sk : procedural_skills_) {
      const auto gd = evaluate_skill_gate(sk, sctx);
      if (gd.executable) {
        gated_skills.push_back(&sk);
      }
    }
  }
  const std::size_t graph_slots = std::min<std::size_t>(6, graph_seeds.size());
  const std::size_t skill_slots = std::min<std::size_t>(4, gated_skills.size());
  const std::size_t concept_slots = std::min<std::size_t>(10, ranked_concepts.size());
  for (int iter = 0; iter < kIters; ++iter) {
    for (std::size_t c = 0; c < kSubPop; ++c) {
      math::Vector wp(cfg_.obs_dim, 0.0);
      if (iter == 0 && c < graph_slots) {
        // Seed directly from domain-agnostic Episodic Transition Topology Graph shortest path!
        wp = graph_seeds[c];
      } else if (iter == 0 && c < graph_slots + skill_slots) {
        // Seed ONLY from gate-approved/adapted procedural macro skills shifted relative to current_obs
        const auto& sk = *gated_skills[c - graph_slots];
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          wp[d] = std::clamp(current_obs[d] + sk.rel_subgoal[d], eff_min[d], eff_max[d]);
        }
      } else if (iter == 0 && c < graph_slots + skill_slots + concept_slots) {
        const std::size_t kc = c - graph_slots - skill_slots;
        const std::size_t c_idx =
            (kc < concept_slots / 2)
                ? ranked_concepts[kc]
                : concepts_.size() - 1 -
                      (((kc - concept_slots / 2) *
                        std::max<std::size_t>(1, concepts_.size() / std::max<std::size_t>(1, concept_slots / 2))) %
                       concepts_.size());
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          wp[d] = std::clamp(concepts_[c_idx].obs_centroid[d], eff_min[d], eff_max[d]);
        }
      } else {
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          const double span = eff_max[d] - eff_min[d];
          if (span <= 1e-9) {
            wp[d] = eff_min[d];
          } else {
            const double val = (iter == 0) ? sub_rng.uniform(eff_min[d], eff_max[d])
                                           : sub_rng.normal(sub_mean[d], sub_std[d]);
            wp[d] = std::clamp(val, eff_min[d], eff_max[d]);
          }
        }
      }
      pop[c].wp = std::move(wp);
      if (!is_valid_subgoal(pop[c].wp)) {
        pop[c].score = -std::numeric_limits<double>::infinity();
        continue;
      }
      pop[c].score = eval_subgoal(pop[c].wp, screen_cand, screen_elite, screen_iters, pop[c].act);
      if (pop[c].score > best_wp_score) {
        best_wp_score = pop[c].score;
        best_wp = pop[c].wp;
        best_wp_act = pop[c].act;
      }
    }

    std::sort(pop.begin(), pop.end(), [](const SubCand& a, const SubCand& b) {
      return a.score > b.score;
    });
    // Full-precision refinement of top elites on final iteration (preserving exact ranking accuracy!)
    if (iter + 1 == kIters) {
      const std::size_t n_refine = std::min<std::size_t>(4, pop.size());
      for (std::size_t ri = 0; ri < n_refine; ++ri) {
        if (!std::isfinite(pop[ri].score)) continue;
        math::Vector ref_act;
        const double ref_score = eval_subgoal(pop[ri].wp, eval_cand, eval_elite, 3, ref_act);
        if (ref_score > best_wp_score) {
          best_wp_score = ref_score;
          best_wp = pop[ri].wp;
          best_wp_act = ref_act;
        }
      }
    }
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      double m = 0.0;
      for (std::size_t e = 0; e < kElites; ++e) m += pop[e].wp[d];
      m /= static_cast<double>(kElites);
      double v = 0.0;
      for (std::size_t e = 0; e < kElites; ++e) {
        const double diff = pop[e].wp[d] - m;
        v += diff * diff;
      }
      v /= static_cast<double>(kElites);
      sub_mean[d] = m;
      sub_std[d] = std::max(0.08, std::sqrt(v));
    }
  }

  if (is_valid_subgoal(best_wp)) {
    math::Vector polish_act;
    const double polish_score = eval_subgoal(best_wp, 84, 10, 4, polish_act);
    if (std::isfinite(polish_score) && polish_score > direct_total) {
      best.imagined_total_score = polish_score;
      best.chosen_subgoal = best_wp;
      best.first_action = polish_act;
      best.subgoal_used = true;
      record_procedural_skill(current_obs, final_goal, best_wp, polish_act,
                              polish_score - direct_total);
    }
  }

  math::Vector wm_sub(cfg_.wm_dim, 0.0), wm_fin(cfg_.wm_dim, 0.0);
  const std::size_t n_copy = std::min(cfg_.wm_dim, cfg_.obs_dim);
  for (std::size_t i = 0; i < n_copy; ++i) {
    wm_sub[i] = best.chosen_subgoal[i];
    wm_fin[i] = final_goal[i];
  }
  if (wm_write_allowed_in_cycle_) {
    working_memory_.write_slot(0, wm_sub, 1.0, 1.7, step_count_);
    if (cfg_.wm_slots > 1) {
      working_memory_.write_slot(1, wm_fin, 1.0, 1.3, step_count_);
    }
  }
  if (best.subgoal_used) {
    const math::Vector sub_vsa = project_vector_to_vsa(best.chosen_subgoal);
    const math::Vector bound = vsa_.bind(vsa_.symbol("AUTO_SUBGOAL"), vsa_.permute(sub_vsa, 1));
    const double kb_norm = math::l2_norm(vsa_kb_.span());
    const double write_scale = (kb_norm > 12.0) ? 0.25 : 0.5;
    add_vsa_nonfact_binding(bound, write_scale);
  }

  if (diag_ && diag_->is_enabled(diag::Subsystem::Planning, diag::DiagLevel::DEBUG,
                                 diag::EventCategory::Decision)) {
    diag::DecisionTraceRecord dtr;
    dtr.selection_criterion = "imagined_total_score_vs_direct_cem";
    dtr.candidate_labels.push_back("direct_goal");
    dtr.candidate_scores.push_back(direct_total);
    dtr.candidate_constraints_ok.push_back(true);
    dtr.rejected_reasons.push_back(best.subgoal_used ? "lower_imagined_score" : "");
    dtr.candidate_labels.push_back("best_autonomous_subgoal");
    dtr.candidate_scores.push_back(best.imagined_total_score);
    dtr.candidate_constraints_ok.push_back(true);
    dtr.rejected_reasons.push_back(best.subgoal_used ? "" : "did_not_beat_direct");
    dtr.selected_index = best.subgoal_used ? 1 : 0;
    dtr.selected_label = best.subgoal_used ? "best_autonomous_subgoal" : "direct_goal";
    dtr.confidence = 1.0 / (1.0 + std::exp(-(best.imagined_total_score - direct_total)));
    dtr.has_outcome = true;
    dtr.outcome_score = best.imagined_total_score;
    dtr.prediction_inputs_json = "{\"direct_risk\":" + std::to_string(direct_risk) +
                                 ",\"graph_seeds\":" + std::to_string(graph_seeds.size()) + "}";
    diag_->record_decision(diag::Subsystem::Planning, dtr, diag::DiagLevel::DEBUG);
  }
  if (plan_span.active()) {
    plan_span.set_output_ref(best.subgoal_used ? "subgoal_used" : "direct");
  }
  return best;
}

reasoning::ReasoningResult RedQueenAgent::reason_about(
    const math::Vector& observation,
    const std::vector<reasoning::RelationalLink>& extra_links,
    const std::string& query_subject,
    const std::string& query_goal) {
  reasoning::ReasoningQuery q;
  q.step = step_count_;
  q.observation = observation;
  q.target_query_subject = query_subject;
  q.target_query_goal = query_goal;
  q.relational_links = extra_links;

  if (hyp_engine_.config().enable_memory_retrieval) {
    // Pull ONLY non-conflicting / ResolvedSelected records from ConsolidationBank (respects A1!)
    const auto& cl_recs = cl_bank_.records();
    const std::size_t scan_start = (cl_recs.size() > 6) ? (cl_recs.size() - 6) : 0;
    for (std::size_t i = scan_start; i < cl_recs.size(); ++i) {
      const auto& r = cl_recs[i];
      if (r.conflict_status == learning::ConflictStatus::Unresolved ||
          r.conflict_status == learning::ConflictStatus::ResolvedRejected ||
          (r.conflict_flag && !r.conflict_resolved)) {
        continue;
      }
      reasoning::MemoryHint mh;
      mh.observation = r.observation;
      mh.outcome = r.target;
      mh.source_experience_id = r.record_id;
      mh.store_origin = "cl_bank";
      mh.reliability = r.confidence;
      mh.source_id = "cl_bank_" + std::to_string(r.record_id);
      mh.dependency_group = "cl_bank_" + std::to_string(r.task_domain_id);
      mh.origin = "consolidation_memory";
      mh.has_conflict = false;
      mh.provisional = false;
      q.memory_hints.push_back(std::move(mh));
    }

    // Pull relevant Working Memory keyed slot (Stage 6.3.1 Phase D integration)
    if (observation.size() == cfg_.obs_dim && observation.is_finite()) {
      math::Vector wm_q(cfg_.wm_dim, 0.0);
      for (std::size_t d = 0; d < std::min(cfg_.wm_dim, observation.size()); ++d) {
        wm_q[d] = observation[d];
      }
      const auto wm_r = working_memory_.retrieve_relevant(wm_q, 0.60, 0.08, step_count_, 0, true);
      if (wm_r.found && !wm_r.content.empty()) {
        reasoning::MemoryHint wmh;
        wmh.observation = observation;
        wmh.outcome = math::Vector(cfg_.target_dim, 0.0);
        for (std::size_t d = 0; d < std::min(cfg_.target_dim, wm_r.content.size()); ++d) {
          wmh.outcome[d] = wm_r.content[d];
        }
        wmh.source_experience_id = 0;
        wmh.store_origin = "wm";
        wmh.reliability = wm_r.has_conflict ? 0.30 : std::clamp(wm_r.confidence, 0.2, 1.0);
        wmh.source_id = "wm_slot_" + std::to_string(wm_r.selected_slot);
        wmh.dependency_group = "wm";
        wmh.origin = "working_memory";
        wmh.has_conflict = wm_r.has_conflict;
        wmh.provisional = true;
        q.memory_hints.push_back(std::move(wmh));
      }
    }

    // Pull detailed DAM recall + independent-source summary (flagging unresolved conflicts & radial OOD)
    memory::DamEvidenceSupport dam_ev;
    bool has_dam_ev = false;
    if (observation.size() == cfg_.obs_dim && observation.is_finite()) {
      dam_ev = cls_.hippocampus().recall_evidence_summary(observation, 0.75, 0.45);
      has_dam_ev = true;
      const auto dam_det = cls_.hippocampus().recall_detailed(observation);
      if (dam_det.found && dam_det.raw_key.size() == cfg_.obs_dim &&
          dam_det.value.size() == cfg_.target_dim) {
        reasoning::MemoryHint dmh;
        dmh.observation = dam_det.raw_key;
        dmh.outcome = dam_det.value;
        dmh.source_experience_id = dam_det.matched_id;
        dmh.store_origin = "dam";
        dmh.reliability = dam_det.has_conflict ? 0.35 : std::clamp(dam_det.confidence, 0.2, 1.0);
        dmh.source_id = "dam_rec_" + std::to_string(dam_det.matched_id);
        dmh.dependency_group = "dam";
        dmh.origin = "dam_recall";
        dmh.has_conflict = dam_det.has_conflict;
        dmh.provisional = true;
        q.memory_hints.push_back(std::move(dmh));
      }
    }

    // Pull active VSA KB facts into relational link chain (respecting conflict status!)
    if (hyp_engine_.config().enable_vsa_integration) {
      for (const auto& vf : vsa_facts_) {
        if (!vf.active) continue;
        reasoning::RelationalLink lnk;
        lnk.subject = vf.subject;
        lnk.relation = vf.relation;
        lnk.object = vf.object;
        lnk.confidence = vf.confidence;
        lnk.source_id = "vsa_fact_" + std::to_string(vf.id);
        lnk.has_conflict = vf.has_conflict && !vf.resolved;
        q.relational_links.push_back(std::move(lnk));
      }
    }

    // Pull World Model epistemic uncertainty & prediction reference (Stage 6.3.1 Phase D)
    if (hyp_engine_.config().enable_world_model_integration &&
        observation.size() == cfg_.obs_dim && observation.is_finite()) {
      math::Vector pc_ref(cfg_.target_dim, 0.0);
      pc_net_.predict(observation, pc_ref);
      q.has_world_model_prediction = true;
      q.world_model_prediction = pc_ref;
      const double wm_std = world_model_.estimate_prior_uncertainty();
      const double wm_kl = world_model_.epistemic_novelty(observation);
      q.world_model_uncertainty = std::clamp(0.5 * wm_std + 0.5 * std::tanh(wm_kl), 0.0, 1.0);
      q.world_model_ref = "world_model_step_" + std::to_string(step_count_);
    }

    // Phase 1.1.3 (MKB): Feed native MKB directed relations into HypothesisEngine query
    if (cfg_.enable_mkb_cognitive_coupling &&
        observation.size() == cfg_.obs_dim && observation.is_finite() &&
        !mkb_store_.concepts().empty()) {
      const std::vector<double> obs_vec_q(observation.data(), observation.data() + observation.size());
      const auto mg = mkb_gate_.evaluate_observation(mkb_store_, obs_vec_q, 0, false);
      if (mg.matched) {
        const auto relq = mkb::MkbCognitiveEngine::query_relations(
            mkb_store_, mg.concept_id, mkb::kInvalidMkbId, false);
        for (const auto& rr : relq.outgoing) {
          reasoning::RelationalLink lnk;
          lnk.subject = mkb::format_binary_identity(rr.source_concept_id);
          lnk.relation = mkb::format_binary_identity(rr.relation_type_id);
          lnk.object = mkb::format_binary_identity(rr.target_concept_id);
          lnk.confidence = rr.confidence;
          lnk.source_id = "mkb_rel_" + std::to_string(rr.relation_id);
          lnk.has_conflict = rr.has_conflict && !rr.resolved;
          q.relational_links.push_back(std::move(lnk));
        }
      }
    }

    reasoning::ReasoningResult res = hyp_engine_.reason(q);

    // Phase 1/1.1.2 (MKB): Reflect explicit binary MKB contradiction status into HypothesisEngine abstention
    if (cfg_.enable_mkb_cognitive_coupling &&
        observation.size() == cfg_.obs_dim && observation.is_finite() &&
        !mkb_store_.concepts().empty()) {
      const std::vector<double> obs_vec_q(observation.data(), observation.data() + observation.size());
      const auto mg = mkb_gate_.evaluate_observation(mkb_store_, obs_vec_q, 0, false);
      res.contradiction_status_code = static_cast<std::uint8_t>(mg.contradiction_status);
      if (mg.invalid_input || mg.contradiction_status == mkb::ContradictionStatus::InvalidEvidence) {
        res.invalid_evidence_detected = true;
        if (hyp_engine_.config().enable_abstention) {
          res.decision = reasoning::AbstentionDecision::Abstain;
          res.rationale = "mkb_invalid_evidence";
          res.uncertainty.knowledge_state = "InvalidEvidence";
          res.calibrated_confidence = std::min(res.calibrated_confidence, 0.10);
          res.epistemic_uncertainty = 1.0;
          res.uncertainty.epistemic_uncertainty = 1.0;
        }
      } else if (mg.matched &&
                 (mkb::is_blocking_contradiction(mg.contradiction_status) ||
                  mg.state == mkb::EpistemicState::Contradictory) &&
                 hyp_engine_.config().enable_abstention) {
        res.decision = reasoning::AbstentionDecision::ContradictoryEvidence;
        res.conflict_detected = true;
        res.rationale = std::string("mkb_binary_concept_conflict:") +
                        mkb::contradiction_status_name(mg.contradiction_status);
        res.uncertainty.knowledge_state = "ContradictoryEvidence";
        res.calibrated_confidence = std::min(res.calibrated_confidence, 0.20);
        res.uncertainty.hypothesis_confidence = res.calibrated_confidence;
        res.epistemic_uncertainty = std::max(res.epistemic_uncertainty, mg.unified_uncertainty);
        res.uncertainty.epistemic_uncertainty = res.epistemic_uncertainty;
      } else if (mg.matched && mg.contradiction_status == mkb::ContradictionStatus::Weak) {
        // Weak dissent raises uncertainty mildly without forcing hard contradiction abstention.
        res.epistemic_uncertainty = std::max(res.epistemic_uncertainty, mg.unified_uncertainty);
        res.uncertainty.epistemic_uncertainty = res.epistemic_uncertainty;
      }
    }

    // Phase 0 (P0.2): Cold episodic memory uncertainty calibration.
    // Preserves HypothesisEngine auto-correlation (SELF-07) untouched while accurately separating:
    //   - Unresolved conflict -> ContradictoryEvidence (abstain)
    //   - Angular or radial OOD -> OutOfDistribution (abstain)
    //   - 1 record / duplicates / mixed low confidence -> InsufficientEvidence (abstain)
    //   - >=2 distinct verified non-conflicting provenances -> TentativePrediction (calibrated conf)
    if (has_dam_ev && hyp_engine_.config().enable_abstention &&
        hyp_engine_.config().enable_uncertainty_assessment) {
      const double q_norm = math::l2_norm(observation.span());
      const bool wm_conflict = [&]() {
        for (const auto& mh : q.memory_hints) {
          if (mh.store_origin == "wm" && mh.has_conflict) return true;
        }
        return false;
      }();
      if (dam_ev.has_conflict || wm_conflict) {
        if (res.decision != reasoning::AbstentionDecision::ContradictoryEvidence) {
          res.decision = reasoning::AbstentionDecision::ContradictoryEvidence;
          res.conflict_detected = true;
          res.rationale = "dam_unresolved_conflict";
          res.uncertainty.knowledge_state = "ContradictoryEvidence";
          res.calibrated_confidence = std::min(res.calibrated_confidence, 0.20);
          res.uncertainty.hypothesis_confidence = res.calibrated_confidence;
          res.epistemic_uncertainty = std::max(res.epistemic_uncertainty, 0.85);
          res.uncertainty.epistemic_uncertainty = res.epistemic_uncertainty;
        }
      } else if ((dam_ev.radial_ood &&
                  (res.decision != reasoning::AbstentionDecision::Prediction || q_norm > 3.5)) ||
                 (!dam_ev.found && q_norm > 3.5) ||
                 (!dam_ev.found && !cls_.hippocampus().records().empty() &&
                  dam_ev.best_cos < 0.25 && res.insufficient_evidence)) {
        res.ood_detected = true;
        res.decision = reasoning::AbstentionDecision::OutOfDistribution;
        res.rationale = dam_ev.radial_ood ? "dam_radial_ood_detected" : "dam_angular_ood_detected";
        res.uncertainty.knowledge_state = "OutOfDistribution";
        res.uncertainty.ood_uncertainty = std::max(res.uncertainty.ood_uncertainty, 0.90);
        res.calibrated_confidence = std::min(res.calibrated_confidence, 0.15);
        res.uncertainty.hypothesis_confidence = res.calibrated_confidence;
        res.epistemic_uncertainty = std::max(res.epistemic_uncertainty, 0.90);
        res.uncertainty.epistemic_uncertainty = res.epistemic_uncertainty;
      } else if (res.decision == reasoning::AbstentionDecision::InsufficientEvidence &&
                 !res.conflict_detected && !res.ambiguity_detected && !res.ood_detected &&
                 dam_ev.found && !dam_ev.ambiguous && !dam_ev.radial_ood &&
                 dam_ev.best_cos >= 0.92 && dam_ev.independent_source_count >= 2 &&
                 dam_ev.mean_confidence >= 0.85 &&
                 dam_ev.consensus_value.size() == cfg_.target_dim) {
        const double ind_factor =
            1.0 - std::exp(-0.65 * static_cast<double>(dam_ev.independent_source_count));
        const double cal_conf = std::clamp(
            dam_ev.mean_confidence * dam_ev.best_cos *
                (1.0 - res.uncertainty.ood_uncertainty) * ind_factor,
            0.0, 0.85);
        res.decision = reasoning::AbstentionDecision::TentativePrediction;
        res.predicted_outcome = dam_ev.consensus_value;
        res.insufficient_evidence = false;
        res.calibrated_confidence = cal_conf;
        res.uncertainty.hypothesis_confidence = cal_conf;
        res.uncertainty.evidence_reliability = dam_ev.mean_confidence;
        res.epistemic_uncertainty = std::clamp(1.0 - cal_conf, 0.15, 0.55);
        res.uncertainty.epistemic_uncertainty = res.epistemic_uncertainty;
        res.uncertainty.knowledge_state = "Tentative";
        res.rationale = "corroborated_episodic_memory_tentative";
      }
    }

    if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::DEBUG,
                                   diag::EventCategory::Decision)) {
      for (const auto& ev : res.events) {
        const diag::DiagLevel lvl = (ev.status == "WARN") ? diag::DiagLevel::WARN
                                                          : diag::DiagLevel::DEBUG;
        diag_->emit_event(lvl, diag::Subsystem::Reasoning, diag::EventCategory::Decision,
                          ev.name, ev.status, ev.subject, ev.reason, ev.payload_json, "",
                          diag::EvidenceOrigin::Computed);
      }
    }
    return res;
  }

  // Pull World Model epistemic uncertainty & prediction reference (Stage 6.3.1 Phase D)
  if (hyp_engine_.config().enable_world_model_integration &&
      observation.size() == cfg_.obs_dim && observation.is_finite()) {
    math::Vector pc_ref(cfg_.target_dim, 0.0);
    pc_net_.predict(observation, pc_ref);
    q.has_world_model_prediction = true;
    q.world_model_prediction = pc_ref;
    const double wm_std = world_model_.estimate_prior_uncertainty();
    const double wm_kl = world_model_.epistemic_novelty(observation);
    q.world_model_uncertainty = std::clamp(0.5 * wm_std + 0.5 * std::tanh(wm_kl), 0.0, 1.0);
    q.world_model_ref = "world_model_step_" + std::to_string(step_count_);
  }

  reasoning::ReasoningResult res = hyp_engine_.reason(q);

  if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::DEBUG,
                                 diag::EventCategory::Decision)) {
    for (const auto& ev : res.events) {
      const diag::DiagLevel lvl = (ev.status == "WARN") ? diag::DiagLevel::WARN
                                                        : diag::DiagLevel::DEBUG;
      diag_->emit_event(lvl, diag::Subsystem::Reasoning, diag::EventCategory::Decision,
                        ev.name, ev.status, ev.subject, ev.reason, ev.payload_json, "",
                        diag::EvidenceOrigin::Computed);
    }
  }
  return res;
}

void RedQueenAgent::evaluate_hypothesis_outcome(const math::Vector& observation,
                                                const math::Vector& actual_outcome,
                                                const std::string& source_id,
                                                const std::string& dependency_group,
                                                double reliability,
                                                bool is_conflict) {
  const auto evs = hyp_engine_.observe_outcome(step_count_, observation, actual_outcome,
                                               source_id, dependency_group, reliability,
                                               is_conflict);
  if (diag_ && diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::DEBUG,
                                 diag::EventCategory::Decision)) {
    for (const auto& ev : evs) {
      const diag::DiagLevel lvl = (ev.status == "WARN") ? diag::DiagLevel::WARN
                                                        : diag::DiagLevel::DEBUG;
      diag_->emit_event(lvl, diag::Subsystem::Reasoning, diag::EventCategory::Decision,
                        ev.name, ev.status, ev.subject, ev.reason, ev.payload_json, "",
                        diag::EvidenceOrigin::Observed);
    }
  }
}

mkb::SemanticFeatureState RedQueenAgent::decode_mkb_concept(mkb::BinaryConceptId cid) const {
  return mkb_semantic_decoder_.decode_concept_features(mkb_store_, cid);
}

mkb::CompositionResult RedQueenAgent::compose_mkb_concepts(
    mkb::BinaryConceptId concept_a,
    mkb::BinaryRelationTypeId rel_type,
    mkb::BinaryConceptId concept_b,
    bool persist_if_novel,
    const std::vector<double>& empirical_obs_opt,
    const std::vector<double>& empirical_target_opt) {
  return mkb_store_.compose_concepts(concept_a, rel_type, concept_b, persist_if_novel, step_count_,
                                     empirical_obs_opt, empirical_target_opt);
}

mkb::MkbGateEvaluation RedQueenAgent::evaluate_mkb_gate(const math::Vector& obs) const {
  std::vector<double> q(obs.data(), obs.data() + obs.size());
  return mkb_gate_.evaluate_observation(mkb_store_, q, 0, false);
}

mkb::MkbResult<mkb::BinaryConceptId> RedQueenAgent::ingest_perception_concept(
    const mkb::PerceptionConceptInput& inp) {
  const auto sum = mkb_store_.ingest_experience(
      inp.modality_source_code, inp.step > 0 ? inp.step : step_count_, mkb::kInvalidMkbId,
      inp.feature_vector, {}, inp.observed_attributes, {}, 1.0, inp.confidence, inp.domain_code);
  if (sum.concept_id == mkb::kInvalidMkbId) {
    return mkb::MkbResult<mkb::BinaryConceptId>::fail(mkb::MkbError::InvalidState,
                                                     "failed to ingest perception concept");
  }
  return mkb::MkbResult<mkb::BinaryConceptId>::success(sum.concept_id);
}

mkb::UnifiedMkbConceptView RedQueenAgent::inspect_mkb_concept(mkb::BinaryConceptId cid) const {
  return mkb::MkbCognitiveEngine::build_unified_view(mkb_store_, &mkb_lexical_decoder_, cid);
}

mkb::MkbAttributeQueryResult RedQueenAgent::query_mkb_attributes(
    mkb::BinaryConceptId cid,
    const std::vector<mkb::BinaryAttributeId>& attr_ids) const {
  return mkb::MkbCognitiveEngine::query_attributes(mkb_store_, cid, attr_ids);
}

mkb::MkbRelationQueryResult RedQueenAgent::query_mkb_relations(
    mkb::BinaryConceptId cid,
    mkb::BinaryRelationTypeId rel_type,
    bool include_incoming) const {
  return mkb::MkbCognitiveEngine::query_relations(mkb_store_, cid, rel_type, include_incoming);
}

mkb::MkbMultiHopResult RedQueenAgent::reason_mkb_multihop(
    mkb::BinaryConceptId start_concept,
    mkb::BinaryConceptId goal_concept,
    mkb::BinaryRelationTypeId target_rel_type,
    std::size_t max_depth) const {
  return mkb::MkbCognitiveEngine::reason_multihop(
      mkb_store_, start_concept, goal_concept, target_rel_type, max_depth, 64, 0.25);
}

}  // namespace redqueen::engine
