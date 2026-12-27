#include "redqueen/engine/red_queen_agent.hpp"

#include "redqueen/core/profiler.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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
}

std::size_t RedQueenAgent::match_or_form_concept(const math::Vector& obs,
                                                 const math::Vector& latent,
                                                 const math::Vector* target_opt,
                                                 double resonance_threshold, bool allow_mint,
                                                 double novelty_signal,
                                                 double& out_sim, bool& out_minted,
                                                 bool& out_vsa_bound) {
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

    const math::Vector vsa_sig = project_vector_to_vsa(obs);
    const math::Vector bound =
        vsa_.bind(vsa_.symbol(concepts_[active_pos].symbol_name), vsa_.permute(vsa_sig, 1));
    add_vsa_nonfact_binding(bound, 1.0);
    out_vsa_bound = true;

    math::Vector wm_vec(cfg_.wm_dim, 0.0);
    const std::size_t copy_n = std::min(cfg_.wm_dim, latent.size());
    for (std::size_t d = 0; d < copy_n; ++d) wm_vec[d] = latent[d];
    const std::size_t slot = working_memory_.select_eviction_slot();
    working_memory_.write_slot(slot, wm_vec, 1.0, 1.5, step_count_);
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
  sk.rel_goal_dir = std::move(rel_goal);
  sk.rel_subgoal = std::move(rel_sub);
  sk.first_action = first_act;
  sk.expected_gain = score_gain;
  sk.usage_count = 1;
  procedural_skills_.push_back(std::move(sk));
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
  for (std::size_t i = 0; i < hyp_bank_.size(); ++i) {
    const auto& s = hyp_bank_[i];
    if (s.centroid.size() != hyp_probe.size()) {
      continue;
    }
    found_dim_match = true;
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

  const bool early_scope = found_dim_match && (hyp_bank_[best_idx].sample_count < 12) && (best_z_sq <= 16.0);
  if (found_dim_match && (best_z_sq <= 6.5 || early_scope)) {
    if (best_idx != active_hyp_scope_idx_) {
      save_active_hyp_scope();
      load_active_hyp_scope(best_idx);
    }
    hyp_bank_[active_hyp_scope_idx_].last_used_step = step_count_;
    active_hyp_in_scope_ = true;
    return;
  }

  if (!allow_create) {
    if (hyp_bank_.size() == 1 && found_dim_match &&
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
    cl_bank_.ingest(std::move(cre));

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

  // 0) Targetless Causal Self-Supervision (predicting prev_obs_ -> incoming observation)
  const bool self_sup_active =
      !has_ext_target && input.enable_plasticity && has_prev_obs_ && (cfg_.obs_dim == cfg_.target_dim);
  if (self_sup_active) {
    out.used_self_supervision = true;
    const double eff_lr = std::max(1e-4, input.base_lr);
    pc_net_.learn_step(prev_obs_, input.observation, eff_lr);
    if (input.use_spiking_pathway) {
      eprop_core_.learn_after_step(input.observation, eff_lr * 0.25, eff_lr * 0.45);
    }
    if (input.use_cfc_pathway) {
      cfc_core_.online_learn_step(prev_obs_, input.dt, input.observation, eff_lr * 0.5, eff_lr * 0.12);
    }
    cls_.learn_experience(prev_obs_, input.observation, eff_lr, 2, step_count_);
    cls_.consolidate_replay_into(pc_net_, 2, eff_lr * 0.55);
  }

  // 1) All 3 Neural Cores step & produce predictions: CfC continuous + ALIF spiking + Predictive Coding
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

  // 3-Way Inverse-Variance Precision-Weighted Neural Fusion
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

  // 2) Probe Hippocampal DAM familiarity (joint angular + RBF key proximity!) & conflict/version state
  const auto dam_det = cls_.hippocampus().recall_detailed(input.observation);
  const bool dam_hit = dam_det.found;
  const math::Vector& dam_key = dam_det.key;
  const math::Vector& dam_val = dam_det.value;
  const double dam_energy = dam_det.energy;
  const double dam_cos = dam_det.best_cos;
  out.dam_conflict_detected = dam_det.has_conflict;
  out.dam_version_count = dam_det.version_count;
  out.dam_log_abs_energy = dam_det.log_abs_energy;

  if (dam_hit && dam_key.size() == cfg_.obs_dim) {
    // Compare normalized query direction against unit-normalized converged DAM attractor,
    // modulated by radial shell proximity when raw_key is available (disambiguates collinear scales).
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
    // Higher power mirrors Hopfield/DAM energy selectivity between tight attractors and novel points.
    out.dam_familiarity = prox * rad_prox * std::pow(ang, 8.0);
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

  if (input.prev_action.size() == cfg_.action_dim && has_prev_obs_) {
    if (input.enable_plasticity) {
      const double wm_rew =
          has_ext_target ? input.prev_reward
                         : (input.prev_reward - std::min(5.0, world_model_.epistemic_novelty(input.observation)));
      world_model_.observe_and_learn(input.prev_action, input.observation, wm_rew, input.dt,
                                     input.base_lr * 0.25);
    } else {
      if (input.allow_online_hazard_recording && !input.goal_obs.empty()) {
        world_model_.record_empirical_observation(prev_obs_, input.prev_action,
                                                  input.observation, input.prev_reward);
      }
      world_model_.observe(input.prev_action, input.observation, input.dt);
    }
  } else {
    // Anchor RSSM posterior state cleanly at episode start or initial observation
    world_model_.observe_initial(input.observation);
  }
  const double prior_std = world_model_.estimate_prior_uncertainty();
  const double ep_kl = world_model_.epistemic_novelty(input.observation);
  out.epistemic_uncertainty =
      prior_std + 0.2 * std::tanh(ep_kl) + (dam_det.has_conflict ? 0.12 : 0.0);

  // 3) Concept formation / resonance binding across WM + VSA
  const double obs_jump =
      has_prev_obs_ ? std::sqrt(sq_dist(input.observation, prev_obs_)) : 0.0;
  const double transition_nov = std::tanh(ep_kl) + 0.25 * std::tanh(obs_jump);
  double concept_sim = 0.0;
  bool concept_minted = false;
  bool vsa_bound = false;
  out.active_concept_id = match_or_form_concept(
      input.observation, latent_state, nullptr, input.concept_resonance_threshold,
      input.allow_concept_minting, transition_nov, concept_sim, concept_minted, vsa_bound);
  out.has_active_concept = !concepts_.empty();
  out.concept_minted = concept_minted;
  out.concept_similarity = concept_sim;
  out.used_vsa_binding = vsa_bound;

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

  // 4) Preliminary prediction (neural vs context-scoped symbolic hypothesis) & SelfEvaluator
  math::Vector initial_pred = neural_pred;
  math::Vector hyp_probe =
      input.has_scalar_probe ? math::Vector(1, input.scalar_probe) : input.observation;
  select_or_create_hyp_scope(hyp_probe, has_ext_target && input.enable_plasticity);
  if (active_hyp_in_scope_ && active_hyp_.kind != HypothesisKind::NeuralPredictive &&
      (active_hyp_.rolling_mse < 0.08 || input.has_scalar_probe)) {
    out.scalar_prediction = active_hyp_.eval_obs(
        hyp_probe, &math_proc_.macro_library(), &math_proc_.learned_operators());
    if (!initial_pred.empty()) {
      initial_pred[0] = out.scalar_prediction;
    }
  } else {
    out.scalar_prediction = neural_pred.empty() ? 0.0 : neural_pred[0];
  }

  math::Vector err(cfg_.target_dim, 0.0);
  double pre_mse = 0.0;
  if (has_ext_target) {
    math::sub(input.target.span(), initial_pred.span(), err.span());
    pre_mse = math::mse_loss(initial_pred.span(), input.target.span());
  } else if (self_sup_active) {
    math::Vector prev_pred_pc(cfg_.target_dim, 0.0);
    pc_net_.predict(prev_obs_, prev_pred_pc);
    math::sub(input.observation.span(), prev_pred_pc.span(), err.span());
    const double pc_ss_mse = math::mse_loss(prev_pred_pc.span(), input.observation.span());
    pc_err_ema_ = 0.85 * pc_err_ema_ + 0.15 * pc_ss_mse;
    if (input.use_spiking_pathway) {
      eprop_err_ema_ = 0.85 * eprop_err_ema_ +
                       0.15 * math::mse_loss(prev_spike_pred_.span(), input.observation.span());
    }
    if (input.use_cfc_pathway) {
      cfc_err_ema_ = 0.85 * cfc_err_ema_ +
                     0.15 * math::mse_loss(prev_cfc_pred_.span(), input.observation.span());
    }
    pre_mse = pc_ss_mse;
  }

  out.base_cycle.state.step_index = step_count_;
  out.base_cycle.state.sim_time_sec = sim_time_sec_;
  out.base_cycle.state.latent = std::move(latent_state);
  out.base_cycle.state.prediction = initial_pred;
  out.base_cycle.state.error = err;
  out.base_cycle.state.free_energy = 0.5 * math::dot(err.span(), err.span());
  out.base_cycle.prediction_mse = pre_mse;
  out.base_cycle.eval = self_eval_.evaluate(out.base_cycle.state);
  out.base_cycle.plasticity =
      self_eval_.suggest_plasticity(out.base_cycle.eval, input.enable_plasticity ? input.base_lr : 0.0);

  // 5) Multivariate Observation History & Autonomous Hypothesis Falsification Check
  if (has_ext_target && (input.has_scalar_probe || cfg_.target_dim >= 1)) {
    if (active_hyp_in_scope_ && input.enable_plasticity && !hyp_bank_.empty() &&
        active_hyp_scope_idx_ < hyp_bank_.size()) {
      ScopedHypothesis& sc = hyp_bank_[active_hyp_scope_idx_];
      if (sc.centroid.size() == hyp_probe.size()) {
        ++sc.sample_count;
        const double inv_n = 1.0 / static_cast<double>(sc.sample_count);
        for (std::size_t d = 0; d < hyp_probe.size(); ++d) {
          const double d1 = hyp_probe[d] - sc.centroid[d];
          sc.centroid[d] += d1 * inv_n;
          const double d2 = hyp_probe[d] - sc.centroid[d];
          sc.m2_spread[d] += d1 * d2;
        }
      }
    }
    const double y_obs = input.target[0];
    out.scalar_error = y_obs - out.scalar_prediction;
    const double sq_err = out.scalar_error * out.scalar_error;
    if (input.enable_plasticity && active_hyp_in_scope_) {
      if (active_hyp_.kind != HypothesisKind::NeuralPredictive) {
        // Cap reference error EMA so a poisoned mixed-regime fit cannot suppress falsification forever
        const double ref_err = std::clamp(hyp_err_ema_, 1e-4, 0.08);
        if (sq_err > 10.0) {
          active_hyp_.falsification_streak += 3;
        } else if (sq_err > std::max(0.05, 8.0 * ref_err)) {
          ++active_hyp_.falsification_streak;
        } else {
          if (active_hyp_.falsification_streak > 0) {
            --active_hyp_.falsification_streak;
          }
          hyp_err_ema_ = 0.9 * hyp_err_ema_ + 0.1 * std::min(sq_err, 0.25);
        }
        active_hyp_.rolling_mse = 0.9 * active_hyp_.rolling_mse + 0.1 * std::min(sq_err, 25.0);
        if (active_hyp_.falsification_streak >= 3 ||
            (steps_since_hyp_rev_ >= 8 && active_hyp_.rolling_mse > std::max(0.10, 10.0 * ref_err))) {
          out.hypothesis_falsified = true;
          if (hyp_obs_.size() > 2) {
            hyp_obs_.erase(hyp_obs_.begin(), hyp_obs_.end() - 2);
            hyp_ys_.erase(hyp_ys_.begin(), hyp_ys_.end() - 2);
          }
          active_hyp_.kind = HypothesisKind::NeuralPredictive;
          active_hyp_.falsification_streak = 0;
          collecting_post_falsification_ = true;
        }
      }
      hyp_obs_.push_back(hyp_probe);
      hyp_ys_.push_back(y_obs);
      if (hyp_obs_.size() > 40) {
        hyp_obs_.erase(hyp_obs_.begin());
        hyp_ys_.erase(hyp_ys_.begin());
      }
    }
  }

  // 6) Active Working Memory Retrieval + Raw Sensory + Internal Hub Telemetry -> AdaptiveRepresentation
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
    if (wm_keyed.has_conflict) {
      out.epistemic_uncertainty += 0.12;
    } else if (wm_keyed.ambiguous) {
      out.epistemic_uncertainty += 0.06;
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

  const std::size_t raw_dim_now = rep_encoder_.raw_dim();
  math::Vector raw_telemetry(raw_dim_now, 0.0);
  // Core internal telemetry hubs (indices 0..9)
  if (raw_dim_now >= 10) {
    raw_telemetry[0] = out.dam_familiarity;
    raw_telemetry[1] = dam_energy;
    raw_telemetry[2] = out.concept_similarity;
    raw_telemetry[3] = out.spiking_firing_rate;
    raw_telemetry[4] = prior_std;
    raw_telemetry[5] = ep_kl;
    raw_telemetry[6] = out.base_cycle.state.free_energy;
    raw_telemetry[7] = out.base_cycle.eval.surprise_spike;
    raw_telemetry[8] = wm_occ_frac;
    raw_telemetry[9] = goal_dist_now;
  }
  // Open-ended raw observation, temporal delta, and prediction-error stream
  std::size_t cursor = 10;
  for (std::size_t d = 0; d < cfg_.obs_dim && cursor < raw_dim_now; ++d) {
    raw_telemetry[cursor++] = input.observation[d];
  }
  for (std::size_t d = 0; d < cfg_.obs_dim && cursor < raw_dim_now; ++d) {
    raw_telemetry[cursor++] = has_prev_obs_ ? (input.observation[d] - prev_obs_[d]) : 0.0;
  }
  for (std::size_t d = 0; d < cfg_.target_dim && cursor < raw_dim_now; ++d) {
    raw_telemetry[cursor++] = (d < err.size()) ? err[d] : 0.0;
  }
  // Populate autonomously discovered nonlinear interaction channels beyond base telemetry layout
  const std::size_t base_raw_dim = 10 + 2 * cfg_.obs_dim + cfg_.target_dim;
  if (cursor < base_raw_dim) cursor = base_raw_dim;
  for (const auto& pr : discovered_raw_pairs_) {
    if (cursor >= raw_dim_now) break;
    const double a = (pr.first < cfg_.obs_dim) ? input.observation[pr.first] : 0.0;
    const double b = (pr.second < cfg_.obs_dim) ? input.observation[pr.second] : 0.0;
    raw_telemetry[cursor++] = std::tanh(a * b);
  }

  // Compute calibrated expected pathway advantage from agent's own empirical accuracy history
  const double exp_mem_acc =
      out.dam_familiarity * mem_fam_acc_ema_ + (1.0 - out.dam_familiarity) * mem_nov_acc_ema_;
  const double mem_vs_neural_adv = std::clamp(exp_mem_acc - neural_acc_ema_, -1.0, 1.0);

  // Forward through DynamicCognitiveGraph hub-and-operator topology (supports expanded hubs > 6)
  const std::size_t n_hubs_now = cognitive_graph_.hub_count();
  math::Vector hub_signals(n_hubs_now, 0.0);
  hub_signals[0] = std::tanh(math::l2_norm(input.observation.span()));
  hub_signals[1] = std::clamp(1.25 * (out.dam_familiarity - 0.5) + 0.85 * mem_vs_neural_adv, -1.0, 1.0);
  hub_signals[2] = std::tanh(pre_mse);
  // Active keyed WM retrieval selectively feeds hub_signals[3]; irrelevant slots leave it strictly at wm_occ_frac.
  hub_signals[3] = (wm_keyed.found && !wm_keyed.ambiguous && !wm_keyed.has_conflict)
                       ? std::clamp(0.5 * wm_occ_frac + 0.5 * wm_keyed.best_similarity * wm_keyed.confidence,
                                    0.0, 1.0)
                       : wm_occ_frac;
  hub_signals[4] = std::tanh(std::abs(out.scalar_error));
  hub_signals[5] = std::tanh(out.epistemic_uncertainty);
  for (std::size_t h = 6; h < n_hubs_now; ++h) {
    const std::size_t role = (h - 6) % 3;
    if (role == 0) {
      hub_signals[h] = std::tanh((err_fast_ema_ - err_slow_ema_) * 2.5);
    } else if (role == 1) {
      hub_signals[h] = std::tanh(std::abs(out.scalar_error));
    } else {
      hub_signals[h] = std::tanh(out.epistemic_uncertainty - 0.30);
    }
  }
  const math::Vector topo_mod = cognitive_graph_.forward(hub_signals);

  math::Vector meta_feat;
  double rep_aliasing = 0.0;
  if (input.allow_adaptive_rep && input.enable_plasticity) {
    const double rep_outcome_sig = controller_.last_td_error() + out.base_cycle.eval.surprise_spike * 0.5;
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

  // Combine evolving cortical latent representation (lower dims) with dedicated
  // DynamicCognitiveGraph thalamic/hub afferents (upper 6 non-overlapping dims)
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
  prev_err_ = err;

  // 7) True Temporal TD Update on PREVIOUS transition (s_{t-1}, g_{t-1}, r_{t-1} -> s_t)
  // Uses prev_utility_ actually realized after executing prev_meta_gains_ at t-1!
  if (has_prev_meta_ && input.enable_plasticity && !input.force_strategy) {
    bool cryst = false;
    out.temporal_td_error = controller_.learn_temporal_continuous(
        prev_meta_feat_, prev_meta_gains_, prev_strat_id_, prev_utility_, meta_feat, false,
        input.allow_strategy_discovery, step_count_, &cryst, &prev_channel_grad_);
    out.strategy_crystallized = cryst;
  }

  // Compute live composable dynamic objective pressure before strategy execution
  const double sig_res = std::tanh(pre_mse * 2.0);
  const double sig_ig = std::tanh(std::max(0.0, prev_err_fast_for_obj_ - err_fast_ema_) * 4.0);
  const double sig_cu = std::tanh(ep_kl);
  const double sig_st = std::max(
      std::tanh(static_cast<double>(stagnation_streak_) / 12.0),
      (stalled_subgoals_.size() > last_seen_stalled_count_) ? 0.90 : 0.0);
  const double sig_rf = std::tanh(out.rep_recon_error * 2.0);
  const double sig_ct = (active_hyp_.falsification_streak > 0 || out.hypothesis_falsified ||
                         active_hyp_.revisions_count > last_seen_hyp_revs_)
                            ? 1.0
                            : 0.0;
  obj_signal_hist_.push_back({sig_res, sig_ig, sig_cu, sig_st, sig_rf, sig_ct, pre_mse});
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
        if ((err_fast_ema_ > err_slow_ema_ * 0.98) || out.hypothesis_falsified) {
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

  // 8) Continuous Composable Strategy Selection (Priority 1: NO closed enum switch; grows > 6!)
  control::ContinuousPolicyDecision pol_dec;
  if (input.force_strategy) {
    pol_dec.gains = strategy_to_gains(input.forced_strategy);
    pol_dec.matched_strategy_id = static_cast<std::size_t>(input.forced_strategy);
  } else {
    const double eff_std = std::clamp(
        (input.meta_exploration + 0.08 * std::tanh(out.base_cycle.eval.surprise_spike)) *
            std::clamp(1.0 + 0.20 * topo_mod[5], 0.75, 1.30) * obj_explore_boost,
        0.01, 0.45);
    pol_dec = controller_.select_continuous_strategy(meta_feat, eff_std, step_count_);
  }
  out.strategy_gains = pol_dec.gains;
  out.matched_strategy_id = pol_dec.matched_strategy_id;
  out.strategy_library_size = controller_.strategy_library().size();
  out.chosen_strategy = input.force_strategy ? input.forced_strategy
                                             : gains_to_dominant_summary(pol_dec.gains);

  if (diag_ && diag_->is_enabled(diag::Subsystem::Metacognition, diag::DiagLevel::DEBUG,
                                 diag::EventCategory::Decision)) {
    static constexpr const char* kGainNames[6] = {"g_mem", "g_pred", "g_sim",
                                                  "g_hyp", "g_replay", "g_explore"};
    diag::DecisionTraceRecord dtr;
    dtr.selection_criterion = input.force_strategy ? "forced_strategy" : "continuous_actor_critic_gains";
    dtr.prediction_inputs_json = "{\"pre_mse\":" + std::to_string(pre_mse) +
                                 ",\"dam_fam\":" + std::to_string(out.dam_familiarity) +
                                 ",\"ep_unc\":" + std::to_string(out.epistemic_uncertainty) + "}";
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

  // Functionally wire any dynamically expanded cognitive control channels (k >= 6)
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

  // 9) Execute Composable Cognitive Mechanisms weighted by Continuous Gains g[0..5+]
  math::Vector final_pred = initial_pred;
  double post_mse = pre_mse;

  auto refresh_neural_pred = [&](math::Vector& dst) {
    math::Vector pc_after(cfg_.target_dim, 0.0);
    pc_net_.predict(input.observation, pc_after);
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      dst[d] = w_pc * pc_after[d] + w_sp * spike_pred[d] + w_cf * cfc_pred[d];
    }
  };

  const double pre_neural_step_mse =
      has_ext_target ? math::mse_loss(neural_pred.span(), input.target.span()) : pre_mse;
  double post_neural_step_mse = pre_neural_step_mse;

  // (a) Plasticity pathway modulated by g_pred & g_replay + topology routing
  const double wm_maintain_boost =
      0.01 * (0.5 + 0.5 * g_mem) * std::clamp(1.0 + 0.25 * topo_mod[3], 0.5, 1.5);
  working_memory_.decay_step(wm_maintain_boost);
  if (has_ext_target && input.enable_plasticity && out.base_cycle.plasticity.learning_rate > 0.0 &&
      g_pred > 0.12) {
    const double eff_lr = out.base_cycle.plasticity.learning_rate * (0.4 + 0.8 * g_pred) *
                          std::clamp(1.0 + 0.22 * topo_mod[2], 0.70, 1.35) *
                          obj_lr_boost * dyn_ch_lr_mod;
    pc_net_.learn_step(input.observation, input.target, eff_lr);
    if (input.use_spiking_pathway) {
      eprop_core_.learn_after_step(input.target, eff_lr * 0.25, eff_lr * 0.45);
    }
    if (input.use_cfc_pathway) {
      cfc_core_.online_learn_step(input.observation, input.dt, input.target, eff_lr * 0.5, eff_lr * 0.12);
    }
    const bool active_shift =
        out.base_cycle.eval.anomaly_detected || (err_fast_ema_ > err_slow_ema_ * 1.65);

    // Stage 6.2: Build validated ExperienceRecord & ingest into ConsolidationBank
    learning::ExperienceRecord cl_rec;
    cl_rec.observation = input.observation;
    cl_rec.target = input.target;
    cl_rec.action = input.prev_action;
    cl_rec.dt = input.dt;
    cl_rec.reward = input.prev_reward;
    if (has_prev_obs_ && input.prev_action.size() == cfg_.action_dim) {
      cl_rec.has_transition = true;
      cl_rec.prev_observation = prev_obs_;
      cl_rec.next_observation = input.observation;
    }
    cl_rec.step_created = step_count_;
    cl_rec.prediction_error = std::max(0.0, pre_neural_step_mse);
    cl_rec.surprise = std::max(0.0, out.base_cycle.eval.surprise_spike);
    cl_rec.novelty = std::max(0.0, transition_nov);
    cl_rec.confidence = std::clamp(1.0 - std::tanh(pre_mse), 0.1, 1.0);
    cl_rec.outcome_quality = std::clamp(std::exp(-2.0 * pre_mse), 0.0, 1.0);
    cl_rec.relevance_score = std::clamp(0.4 + 0.6 * g_mem, 0.0, 1.0);
    cl_rec.experience_type =
        dam_det.has_conflict
            ? learning::ExperienceType::Conflicting
            : (cl_rec.has_transition ? learning::ExperienceType::Transition
                                     : learning::ExperienceType::Supervised);
    cl_rec.conflict_flag = dam_det.has_conflict;
    cl_rec.conflict_status = dam_det.has_conflict ? learning::ConflictStatus::Unresolved
                                                  : learning::ConflictStatus::None;
    cl_rec.dam_record_id = dam_det.matched_id;
    cl_rec.dam_version_id = dam_det.current_version;
    cl_rec.concept_id = out.active_concept_id;
    cl_rec.has_concept = out.has_active_concept;
    cl_rec.context_signature = learning::build_autonomous_context_signature(
        input.observation, out.active_concept_id, out.has_active_concept);
    cl_rec.provenance = dam_det.has_conflict ? "conflict_flagged" : "observed";
    const auto ing = cl_bank_.ingest(std::move(cl_rec));
    if (diag_) {
      if (ing.rejected_invalid &&
          diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::WARN,
                            diag::EventCategory::LearningUpdate)) {
        diag_->emit_event(diag::DiagLevel::WARN, diag::Subsystem::Learning,
                          diag::EventCategory::LearningUpdate, "cl.experience_rejected", "WARN",
                          "step=" + std::to_string(step_count_), ing.reason, "{}", "",
                          diag::EvidenceOrigin::Observed);
      } else if (ing.deferred_conflict &&
                 diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::WARN,
                                   diag::EventCategory::LearningUpdate)) {
        diag_->emit_event(diag::DiagLevel::WARN, diag::Subsystem::Learning,
                          diag::EventCategory::LearningUpdate, "cl.conflict_deferred", "WARN",
                          "id=" + std::to_string(ing.record_id), ing.reason,
                          "{\"priority\":" + std::to_string(ing.priority_score) + "}", "",
                          diag::EvidenceOrigin::Observed);
      } else if (ing.admitted &&
                 diag_->is_enabled(diag::Subsystem::Learning, diag::DiagLevel::TRACE,
                                   diag::EventCategory::LearningUpdate)) {
        diag_->emit_event(diag::DiagLevel::TRACE, diag::Subsystem::Learning,
                          diag::EventCategory::LearningUpdate, "cl.experience_admitted", "OK",
                          "id=" + std::to_string(ing.record_id), ing.reason,
                          "{\"priority\":" + std::to_string(ing.priority_score) +
                              ",\"dedup\":" + (ing.deduplicated ? "true" : "false") + "}",
                          "", diag::EvidenceOrigin::Computed);
      }
    }

    const bool replay_enabled = (cfg_.continual.replay_mode != learning::ReplaySelectionMode::NoReplay);
    const std::size_t replay_k =
        (!replay_enabled || active_shift)
            ? std::size_t{0}
            : static_cast<std::size_t>(std::round(1.0 + 2.5 * g_replay + 2.5 * obj_replay_boost));
    cls_.learn_experience(input.observation, input.target, eff_lr, replay_k, step_count_);

    // Protective selective replay stays active even during regime shifts (unless NoReplay ablation).
    if (replay_enabled && !collecting_post_falsification_) {
      const std::size_t prot_k =
          active_shift ? std::min<std::size_t>(cfg_.continual.replays_per_online_step, 2)
                       : std::min<std::size_t>(cfg_.continual.replays_per_online_step,
                                               std::max<std::size_t>(1, replay_k));
      const auto batch = cl_bank_.select_replay_batch(prot_k, step_count_, cl_rng_);
      const double rep_lr = eff_lr * (active_shift ? 0.25 : 0.35);
      for (std::size_t idx : batch.indices) {
        const auto& r = cl_bank_.records()[idx];
        const double r_fe = pc_net_.learn_step(r.observation, r.target, rep_lr);
        if (cfg_.continual.enable_cross_subsystem_routing) {
          if (input.use_cfc_pathway) {
            cfc_core_.consolidate_replay_step(r.observation, r.dt, r.target,
                                              rep_lr * 0.30, rep_lr * 0.08, true);
          }
          if (input.use_spiking_pathway) {
            eprop_core_.consolidate_replay_step(r.observation, r.target,
                                                rep_lr * 0.12, rep_lr * 0.22, true);
          }
        }
        cl_bank_.record_replayed(idx, step_count_, r_fe);
      }
      if (diag_ && !batch.indices.empty() &&
          diag_->is_enabled(diag::Subsystem::Replay, diag::DiagLevel::TRACE,
                            diag::EventCategory::Replay)) {
        diag_->emit_event(diag::DiagLevel::TRACE, diag::Subsystem::Replay,
                          diag::EventCategory::Replay, "cl.replay_selected", "OK",
                          "k=" + std::to_string(batch.indices.size()),
                          "deferred=" + std::to_string(batch.deferred_conflict_count),
                          "{\"skipped\":" + std::to_string(batch.skipped_low_priority) + "}", "",
                          diag::EvidenceOrigin::Computed);
      }
    }

    if (cfg_.continual.enable_synaptic_stabilization && !active_shift && pre_mse < 0.08) {
      pc_net_.accumulate_fisher_importance(cfg_.continual.fisher_decay);
      if (input.use_cfc_pathway) cfc_core_.accumulate_importance(cfg_.continual.fisher_decay);
      if (input.use_spiking_pathway) eprop_core_.accumulate_importance(cfg_.continual.fisher_decay);
      world_model_.accumulate_importance(cfg_.continual.fisher_decay);
      if (step_count_ % 8 == 0) {
        snapshot_consolidation_anchors();
      }
    }

    if (replay_enabled && !active_shift && !collecting_post_falsification_ && (pre_mse < 0.08) &&
        (err_fast_ema_ < 0.12) && replay_k > 0) {
      cls_.consolidate_replay_into(pc_net_, std::min<std::size_t>(4, std::max<std::size_t>(2, replay_k)),
                                   eff_lr * 0.35);
    }
    refresh_neural_pred(final_pred);
    post_neural_step_mse = math::mse_loss(final_pred.span(), input.target.span());
  } else if (cfg_.continual.replay_mode != learning::ReplaySelectionMode::NoReplay &&
             !out.base_cycle.eval.anomaly_detected && !collecting_post_falsification_ &&
             (err_fast_ema_ <= err_slow_ema_ * 1.65) && (err_fast_ema_ < 0.15) &&
             (g_replay + obj_replay_boost + dyn_ch_replay_mod) > 0.45 && input.enable_plasticity) {
    const std::size_t rep_n =
        static_cast<std::size_t>(std::round(4.0 * (g_replay + obj_replay_boost + dyn_ch_replay_mod)));
    consolidate_budgeted(rep_n, input.base_lr * 0.45, cfg_.continual.consolidation_budget_ms);
  }

  // (b) Self-Generated Learning Objectives drive structural plasticity & dynamic topology evolution
  ++steps_since_plastic_reorg_;
  ++steps_since_topo_change_;
  const LearningObjective obj = formulate_learning_objective(
      pre_mse, out.rep_recon_error, rep_aliasing, out.epistemic_uncertainty,
      std::abs(out.scalar_error));
  out.active_objective = obj.kind;
  out.learning_progress = obj.learning_progress;

  if (input.enable_plasticity) {
    cognitive_graph_.adapt(hub_signals, out.temporal_td_error, pre_mse, 0.04);
  }
  if (input.enable_plasticity && input.allow_structural_plasticity) {
    const bool need_struct_reorg =
        (obj.kind == LearningObjectiveKind::ExpandOperatorCapacity ||
         obj.kind == LearningObjectiveKind::ResolveStateAliasing ||
         obj.kind == LearningObjectiveKind::ReducePredictionResidual) &&
        steps_since_plastic_reorg_ >= 14;
    if (need_struct_reorg) {
      steps_since_plastic_reorg_ = 0;
      if (input.use_spiking_pathway) {
        eprop_core_.structural_plasticity_step(0.15, 1e-3, 0.04 + 0.04 * g_explore);
      }
      pc_net_.structural_reorganize(0.10, 48, 4);
    }
    if (obj.kind == LearningObjectiveKind::ExpandOperatorCapacity &&
        steps_since_topo_change_ >= 20) {
      if (cognitive_graph_.spawn_operator(hub_signals, obj.rationale)) {
        out.topology_spawned = true;
        steps_since_topo_change_ = 0;
        if (mechanism_records_.size() < 64) {
          AgentMechanismRecord rec;
          rec.id = mechanism_records_.size();
          rec.kind = "TopologyOperator";
          rec.structural_desc = "op_" + std::to_string(cognitive_graph_.operator_count() - 1) +
                                " (hubs=" + std::to_string(hub_signals.size()) + ")";
          rec.rationale = obj.rationale;
          rec.trigger_condition = "ExpandOperatorCapacity & cooldown>=20";
          rec.baseline_score = err_slow_ema_;
          rec.validated_score = err_fast_ema_;
          rec.accepted = true;
          rec.retained = true;
          mechanism_records_.push_back(std::move(rec));
        }
        if (diag_ && diag_->is_enabled(diag::Subsystem::MechanismSynthesis, diag::DiagLevel::INFO,
                                       diag::EventCategory::StateTransition)) {
          diag_->emit_event(diag::DiagLevel::INFO, diag::Subsystem::MechanismSynthesis,
                            diag::EventCategory::StateTransition, "mechanism.operator_spawned", "OK",
                            obj.rationale, "ops=" + std::to_string(cognitive_graph_.operator_count()),
                            "{\"kind\":\"TopologyOperator\",\"err_slow\":" + std::to_string(err_slow_ema_) + "}",
                            "", diag::EvidenceOrigin::Computed);
        }
      }
    } else if (obj.kind == LearningObjectiveKind::CompressRedundantTopology &&
               steps_since_topo_change_ >= 30) {
      if (cognitive_graph_.prune_weak_operators() > 0) {
        out.topology_pruned = true;
        steps_since_topo_change_ = 0;
        for (auto it = mechanism_records_.rbegin(); it != mechanism_records_.rend(); ++it) {
          if (it->kind == "TopologyOperator" && it->retained) {
            it->retained = false;
            it->validated_score = err_fast_ema_;
            break;
          }
        }
      }
    }
  }

  // Autonomous data-driven sensory/interaction channel expansion when latent capacity saturates
  ++steps_since_raw_expand_;
  if (has_ext_target && !err.empty()) {
    recent_obs_buf_.push_back(input.observation);
    recent_err_buf_.push_back(err[0]);
    if (recent_obs_buf_.size() > 32) {
      recent_obs_buf_.erase(recent_obs_buf_.begin());
      recent_err_buf_.erase(recent_err_buf_.begin());
    }
  }
  if (input.allow_adaptive_rep && input.enable_plasticity &&
      (obj.kind == LearningObjectiveKind::ExpandOperatorCapacity ||
       obj.kind == LearningObjectiveKind::RefineHypothesisResidual ||
       obj.kind == LearningObjectiveKind::ReducePredictionResidual) &&
      err_slow_ema_ > 0.08 &&
      rep_encoder_.active_dim() >= rep_encoder_.max_dim() / 2 &&
      steps_since_raw_expand_ >= 60 &&
      discovered_raw_pairs_.size() < max_auto_raw_expansions_ &&
      recent_obs_buf_.size() >= 16) {
    const std::size_t n_buf = recent_obs_buf_.size();
    double mean_e = 0.0;
    for (double ev : recent_err_buf_) mean_e += ev;
    mean_e /= static_cast<double>(n_buf);
    double var_e = 0.0;
    for (double ev : recent_err_buf_) {
      const double de = ev - mean_e;
      var_e += de * de;
    }
    if (var_e > 1e-8) {
      double best_corr = 0.0;
      std::size_t best_i = 0;
      std::size_t best_j = 0;
      bool found_pair = false;
      for (std::size_t i = 0; i < cfg_.obs_dim; ++i) {
        for (std::size_t j = i; j < cfg_.obs_dim; ++j) {
          bool already_used = false;
          for (const auto& pr : discovered_raw_pairs_) {
            if (pr.first == i && pr.second == j) {
              already_used = true;
              break;
            }
          }
          if (already_used) continue;
          double mean_f = 0.0;
          for (std::size_t k = 0; k < n_buf; ++k) {
            mean_f += std::tanh(recent_obs_buf_[k][i] * recent_obs_buf_[k][j]);
          }
          mean_f /= static_cast<double>(n_buf);
          double cov = 0.0;
          double var_f = 0.0;
          for (std::size_t k = 0; k < n_buf; ++k) {
            const double df = std::tanh(recent_obs_buf_[k][i] * recent_obs_buf_[k][j]) - mean_f;
            const double de = recent_err_buf_[k] - mean_e;
            cov += df * de;
            var_f += df * df;
          }
          if (var_f > 1e-8) {
            const double corr = std::abs(cov) / std::sqrt(var_f * var_e);
            if (corr > best_corr) {
              best_corr = corr;
              best_i = i;
              best_j = j;
              found_pair = true;
            }
          }
        }
      }
      if (found_pair && best_corr > 0.25) {
        discovered_raw_pairs_.emplace_back(best_i, best_j);
        expand_representation_channels(1);
        steps_since_raw_expand_ = 0;
        if (mechanism_records_.size() < 64) {
          AgentMechanismRecord rec;
          rec.id = mechanism_records_.size();
          rec.kind = "SensoryInteraction";
          rec.structural_desc =
              "tanh(obs[" + std::to_string(best_i) + "] * obs[" + std::to_string(best_j) + "])";
          rec.rationale = "High residual-feature interaction correlation under saturated latent capacity";
          rec.trigger_condition = "|corr|>0.25, err_slow>0.08, active_dim>=max/2";
          rec.baseline_score = err_slow_ema_;
          rec.validated_score = best_corr;
          rec.accepted = true;
          rec.retained = true;
          mechanism_records_.push_back(std::move(rec));
        }
        // Formulate an open-ended objective specifically targeting this newly exposed interaction
        if (input.allow_dynamic_objectives && dynamic_objectives_.size() < 48) {
          DynamicObjective dobj;
          dobj.id = dynamic_objectives_.size();
          dobj.label = "ExplainInteraction(x" + std::to_string(best_i) + ",x" +
                       std::to_string(best_j) + ")";
          dobj.rationale = "Observed residual correlated strongly with pairwise interaction";
          dobj.trigger_condition = "|corr|=" + std::to_string(best_corr);
          dobj.w_residual = 0.65;
          dobj.w_info_gain = 0.45;
          dobj.priority_info_gain = best_corr * err_slow_ema_;
          dobj.uncertainty_before = 0.5 * err_fast_ema_ + 0.5 * out.epistemic_uncertainty;
          dobj.created_step = step_count_;
          dynamic_objectives_.push_back(std::move(dobj));
        }
      }
    }
  }

  // Track learning stagnation (leaky against slow EMA so single-sample dips don't erase real plateaus)
  ++steps_since_channel_expand_;
  if (err_fast_ema_ > 0.06 && err_fast_ema_ > err_slow_ema_ * 0.90) {
    ++stagnation_streak_;
  } else if (stagnation_streak_ > 0) {
    --stagnation_streak_;
  }
  prev_err_fast_for_obj_ = err_fast_ema_;

  if (input.enable_plasticity && input.allow_structural_plasticity &&
      input.allow_strategy_discovery && input.allow_dynamic_channels && !input.force_strategy) {
    const std::size_t ch_dim = controller_.channel_dim();
    if (stagnation_streak_ >= 16 && steps_since_channel_expand_ >= 30 && ch_dim < 12) {
      const std::string ch_lbl = "DYN_CH_" + std::to_string(ch_dim);
      const std::string reason =
          "Persistent stagnation (" + std::to_string(stagnation_streak_) +
          " steps, err=" + std::to_string(err_fast_ema_) + ") exceeded 6-channel control capacity";
      const int new_ch = controller_.expand_control_channel(ch_lbl, reason, 0.0, err_fast_ema_);
      if (new_ch >= 0) {
        cognitive_graph_.expand_hub(reason);
        steps_since_channel_expand_ = 0;
        stagnation_streak_ = 0;
        if (mechanism_records_.size() < 64) {
          AgentMechanismRecord rec;
          rec.id = mechanism_records_.size();
          rec.kind = "ControlChannel";
          rec.structural_desc = ch_lbl + "(role=" + std::to_string((new_ch - 6) % 3) + ")";
          rec.construction_history = "expand_control_channel+expand_hub@" + std::to_string(step_count_);
          rec.rationale = reason;
          rec.trigger_condition = "stagnation>=16 & err_fast>0.03";
          rec.complexity_cost = 1;
          rec.baseline_score = err_fast_ema_;
          rec.validated_score = err_fast_ema_;
          rec.accepted = true;
          rec.retained = true;
          mechanism_records_.push_back(std::move(rec));
        }
      }
    }
    // Prune any expanded channel whose long-term marginal utility turned consistently negative
    for (std::size_t k = control::kNumCognitiveGains; k < controller_.channel_dim(); ++k) {
      const double gain_k = (k < pol_dec.gains.size()) ? pol_dec.gains[k] : 0.5;
      const double marg_delta = (pre_mse - post_mse) - 0.02 * gain_k;
      controller_.record_channel_utility(k, marg_delta, err_fast_ema_);
    }
    const auto& crecs = controller_.channel_records();
    for (const auto& cr : crecs) {
      if (cr.retained && cr.id >= control::kNumCognitiveGains && cr.usage_count >= 28 &&
          cr.utility_ema < -0.05) {
        const std::size_t pid = cr.id;
        if (controller_.prune_control_channel(pid)) {
          cognitive_graph_.prune_last_expanded_hub();
          for (auto& mr : mechanism_records_) {
            if (mr.kind == "ControlChannel" && mr.retained &&
                mr.structural_desc.rfind("DYN_CH_" + std::to_string(pid), 0) == 0) {
              mr.retained = false;
              mr.accepted = false;
              mr.prune_count += 1;
              mr.validated_score = err_fast_ema_;
              break;
            }
          }
          break;
        }
      }
    }
  }

  // Evaluate active composable DynamicObjective via counterfactual outcome attribution &
  // synthesize novel weighted objectives directly from telemetry signal covariance (no fixed templates)
  if (input.allow_dynamic_objectives) {
    const double cur_unc = 0.5 * err_fast_ema_ + 0.5 * out.epistemic_uncertainty;
    bool has_open_dyn = false;
    for (auto& dobj : dynamic_objectives_) {
      if (dobj.resolved) continue;
      has_open_dyn = true;
      ++dobj.steps_active;
      dobj.uncertainty_after = cur_unc;
      dobj.mse_sum_window += pre_mse;
      dobj.mse_after_window =
          (dobj.steps_active == 1) ? pre_mse : (0.35 * pre_mse + 0.65 * dobj.mse_after_window);
      const bool early_resolved =
          (dobj.steps_active >= 6) && (cur_unc < dobj.uncertainty_before * 0.85) &&
          (dobj.mse_after_window < dobj.mse_before_window * 0.85);
      if (dobj.steps_active >= 16 || early_resolved) {
        dobj.resolved = true;
        const double mse_drop = dobj.mse_before_window - dobj.mse_after_window;
        const double unc_drop = dobj.uncertainty_before - dobj.uncertainty_after;
        dobj.effective =
            (mse_drop > 0.03 * std::max(0.05, dobj.mse_before_window)) ||
            (unc_drop > 0.06 * std::max(0.05, dobj.uncertainty_before));

        // Update counterfactual objective experience memory for future transfer
        const std::array<double, 6> wvec{dobj.w_residual, dobj.w_info_gain, dobj.w_causal_unc,
                                         dobj.w_stagnation, dobj.w_rep_failure, dobj.w_contradiction};
        double nw = 0.0;
        for (double v : wvec) nw += v * v;
        nw = std::sqrt(std::max(1e-12, nw));
        int best_idx = -1;
        double best_cos = -1.0;
        for (std::size_t ei = 0; ei < objective_experience_memory_.size(); ++ei) {
          const auto& e = objective_experience_memory_[ei];
          double ne = 0.0, dot = 0.0;
          for (int k = 0; k < 6; ++k) {
            ne += e.sig_weights[k] * e.sig_weights[k];
            dot += e.sig_weights[k] * wvec[k];
          }
          const double cs = dot / (nw * std::sqrt(std::max(1e-12, ne)));
          if (cs > best_cos) {
            best_cos = cs;
            best_idx = static_cast<int>(ei);
          }
        }
        const double outcome = dobj.effective ? 1.0 : 0.0;
        if (best_idx >= 0 && best_cos > 0.88) {
          auto& e = objective_experience_memory_[static_cast<std::size_t>(best_idx)];
          e.eff_ema = 0.70 * e.eff_ema + 0.30 * outcome;
          ++e.uses;
          if (dobj.effective) {
            e.lr_scale = 0.7 * e.lr_scale + 0.3 * dobj.prof_lr_scale;
            e.replay_boost = 0.7 * e.replay_boost + 0.3 * dobj.prof_replay_boost;
            e.hyp_urgency = 0.7 * e.hyp_urgency + 0.3 * dobj.prof_hyp_urgency;
            e.explore_scale = 0.7 * e.explore_scale + 0.3 * dobj.prof_explore_scale;
          } else {
            // Shift ineffective objective away from noisy exploration toward replay & hypothesis revision
            e.explore_scale = std::max(1.0, e.explore_scale * 0.85);
            e.replay_boost = std::min(0.85, e.replay_boost + 0.12);
            e.hyp_urgency = std::min(0.70, e.hyp_urgency + 0.10);
          }
        } else if (objective_experience_memory_.size() < 24) {
          ObjectiveExpEntry ne;
          ne.sig_weights = wvec;
          ne.lr_scale = dobj.prof_lr_scale;
          ne.replay_boost = dobj.prof_replay_boost;
          ne.hyp_urgency = dobj.prof_hyp_urgency;
          ne.explore_scale = dobj.prof_explore_scale;
          ne.eff_ema = outcome;
          ne.uses = 1;
          objective_experience_memory_.push_back(ne);
        }
      }
    }

    if (!has_open_dyn && input.enable_plasticity && dynamic_objectives_.size() < 48) {
      const bool stall_evt = (stalled_subgoals_.size() > last_seen_stalled_count_);
      const bool rev_evt = (active_hyp_.revisions_count > last_seen_hyp_revs_);
      const bool rep_evt = (out.rep_recon_error > 0.22 && rep_encoder_.active_dim() < rep_encoder_.max_dim());
      const bool kl_evt = (ep_kl > 0.50);
      const bool plat_evt = (stagnation_streak_ >= 10 || pre_mse > err_slow_ema_ * 1.35);
      const double max_sig = std::max({sig_res, sig_cu, sig_st, sig_rf, sig_ct});

      if (stall_evt || rev_evt || rep_evt || kl_evt || plat_evt ||
          (max_sig > 0.45 && obj_signal_hist_.size() >= 6)) {
        last_seen_stalled_count_ = stalled_subgoals_.size();
        last_seen_hyp_revs_ = active_hyp_.revisions_count;

        const std::array<double, 6> cur_sig{sig_res, sig_ig, sig_cu, sig_st, sig_rf, sig_ct};
        std::array<double, 6> attr_scores{};
        // Compute data-driven signal attribution: current intensity + empirical positive covariance with MSE
        double mean_mse = 0.0;
        std::array<double, 6> mean_s{};
        const std::size_t H = obj_signal_hist_.size();
        if (H >= 4) {
          for (const auto& sm : obj_signal_hist_) {
            mean_mse += sm.mse;
            mean_s[0] += sm.res; mean_s[1] += sm.ig; mean_s[2] += sm.cu;
            mean_s[3] += sm.st; mean_s[4] += sm.rf; mean_s[5] += sm.ct;
          }
          mean_mse /= static_cast<double>(H);
          for (int k = 0; k < 6; ++k) mean_s[k] /= static_cast<double>(H);
        }
        double var_m = 0.0;
        std::array<double, 6> var_s{}, cov_s{};
        if (H >= 4) {
          for (const auto& sm : obj_signal_hist_) {
            const double dm = sm.mse - mean_mse;
            var_m += dm * dm;
            const double vals[6] = {sm.res, sm.ig, sm.cu, sm.st, sm.rf, sm.ct};
            for (int k = 0; k < 6; ++k) {
              const double ds = vals[k] - mean_s[k];
              var_s[k] += ds * ds;
              cov_s[k] += ds * dm;
            }
          }
        }
        double total_attr = 0.0;
        for (int k = 0; k < 6; ++k) {
          double pos_corr = 0.0;
          if (H >= 4 && var_m > 1e-10 && var_s[k] > 1e-10) {
            pos_corr = std::max(0.0, cov_s[k] / std::sqrt(var_m * var_s[k]));
          }
          attr_scores[k] = 0.68 * cur_sig[k] + 0.32 * pos_corr;
          if (attr_scores[k] < 0.08) attr_scores[k] = 0.0;
          total_attr += attr_scores[k];
        }
        if (total_attr < 1e-6) {
          attr_scores[0] = 0.80;
          attr_scores[3] = 0.40;
          total_attr = 1.20;
        }
        // Normalize weights vector to total budget ~1.60
        const double scale = 1.60 / total_attr;
        std::array<double, 6> w{};
        for (int k = 0; k < 6; ++k) w[k] = attr_scores[k] * scale;

        // Pick top-2 dominant signals dynamically for honest telemetry label
        static constexpr const char* kSigNames[6] = {
            "Residual", "InfoGain", "CausalUnc", "Stagnation", "RepFail", "Contradiction"};
        int top1 = 0, top2 = 1;
        for (int k = 0; k < 6; ++k) {
          if (w[k] >= w[top1]) {
            top2 = top1;
            top1 = k;
          } else if (k != top1 && w[k] > w[top2]) {
            top2 = k;
          }
        }

        DynamicObjective dobj;
        dobj.id = dynamic_objectives_.size();
        dobj.label = std::string("AttrObj(") + kSigNames[top1] + "+" + kSigNames[top2] + "@" +
                     std::to_string(step_count_) + ")";
        dobj.rationale = std::string("Data-attributed epistemic focus weighted by signal intensities & MSE covariance (top=") +
                         kSigNames[top1] + ":" + std::to_string(w[top1]) + "," + kSigNames[top2] + ":" +
                         std::to_string(w[top2]) + ")";
        dobj.trigger_condition = stall_evt ? "path_stall"
                                 : rev_evt ? "law_revision"
                                 : rep_evt ? "rep_recon>0.22"
                                 : kl_evt  ? "ep_kl>0.50"
                                           : "residual_anomaly";
        dobj.w_residual = w[0];
        dobj.w_info_gain = w[1];
        dobj.w_causal_unc = w[2];
        dobj.w_stagnation = w[3];
        dobj.w_rep_failure = w[4];
        dobj.w_contradiction = w[5];
        dobj.priority_info_gain = std::clamp(0.4 * sig_res + 0.4 * sig_cu + 0.2 * sig_ct, 0.1, 2.0);
        dobj.uncertainty_before = cur_unc;
        dobj.mse_before_window = std::max(err_fast_ema_, pre_mse);
        dobj.mse_after_window = pre_mse;
        dobj.created_step = step_count_;

        // Query experience memory for matching computational policy profile, else synthesize causally from weights
        double nw = 0.0;
        for (int k = 0; k < 6; ++k) nw += w[k] * w[k];
        nw = std::sqrt(std::max(1e-12, nw));
        int match_ei = -1;
        double match_cos = 0.0;
        for (std::size_t ei = 0; ei < objective_experience_memory_.size(); ++ei) {
          const auto& e = objective_experience_memory_[ei];
          double ne = 0.0, dot = 0.0;
          for (int k = 0; k < 6; ++k) {
            ne += e.sig_weights[k] * e.sig_weights[k];
            dot += e.sig_weights[k] * w[k];
          }
          const double cs = dot / (nw * std::sqrt(std::max(1e-12, ne)));
          if (cs > match_cos) {
            match_cos = cs;
            match_ei = static_cast<int>(ei);
          }
        }
        if (match_ei >= 0 && match_cos > 0.85 &&
            objective_experience_memory_[static_cast<std::size_t>(match_ei)].eff_ema >= 0.35) {
          const auto& e = objective_experience_memory_[static_cast<std::size_t>(match_ei)];
          dobj.prof_lr_scale = e.lr_scale;
          dobj.prof_replay_boost = e.replay_boost;
          dobj.prof_hyp_urgency = e.hyp_urgency;
          dobj.prof_explore_scale = e.explore_scale;
        } else {
          dobj.prof_lr_scale = 1.0 + 0.24 * std::clamp(w[0] + 0.5 * w[4] + 0.3 * w[1], 0.0, 1.0);
          dobj.prof_replay_boost = 0.28 * std::clamp(w[0] + w[5] + 0.4 * w[1], 0.0, 1.2);
          dobj.prof_hyp_urgency = 0.48 * std::clamp(w[5] + 0.65 * w[0], 0.0, 1.0);
          // Avoid injecting random exploration jitter when contradiction/residual tracking dominates
          const bool pure_unc_stall = (w[2] + w[3]) > (w[0] + w[5] + 0.15);
          dobj.prof_explore_scale =
              pure_unc_stall ? (1.0 + 0.15 * std::clamp(w[2] + w[3], 0.0, 1.0)) : 1.0;
        }
        dynamic_objectives_.push_back(std::move(dobj));
      }
    }
  }

  // (c) Open-Ended Multivariate Hypothesis Synthesis weighted by g_hyp + objective urgency + dynamic channel
  ++steps_since_hyp_rev_;
  const std::size_t min_hyp_pts = collecting_post_falsification_ ? 16 : 14;
  const double eff_g_hyp = g_hyp + 0.20 * obj_hyp_urgency + dyn_ch_hyp_mod;
  const bool model_inadequate_refine =
      (steps_since_hyp_rev_ >= 14) && (hyp_obs_.size() >= 26) && (eff_g_hyp > 0.22) &&
      (input.compute_cost_weight < 0.30) &&
      (active_hyp_.kind != HypothesisKind::NeuralPredictive &&
       std::max(active_hyp_.rolling_mse, hyp_err_ema_) > 0.012);
  const bool small_n_consolidation_refine =
      (cfg_.obs_dim >= 2) && (active_hyp_.revisions_count <= 2) && (hyp_obs_.size() >= 38) &&
      (steps_since_hyp_rev_ >= 20) && (eff_g_hyp > 0.22) && (input.compute_cost_weight < 0.30) &&
      (active_hyp_.kind != HypothesisKind::NeuralPredictive &&
       std::max(active_hyp_.rolling_mse, hyp_err_ema_) > 5e-4);
  const bool post_falsif_ready =
      collecting_post_falsification_ && has_ext_target && (hyp_obs_.size() >= min_hyp_pts) &&
      (input.compute_cost_weight < 0.30) && (eff_g_hyp > 0.22);
  if (input.enable_plasticity &&
      ((eff_g_hyp > 0.30 && has_ext_target && hyp_obs_.size() >= min_hyp_pts &&
        (active_hyp_.kind == HypothesisKind::NeuralPredictive || out.hypothesis_falsified ||
         (out.base_cycle.eval.anomaly_detected && steps_since_hyp_rev_ >= 6))) ||
       (has_ext_target && (model_inadequate_refine || small_n_consolidation_refine)) ||
       post_falsif_ready)) {
    // If severe anomaly occurred on an existing law, trim older prefix so mixed data doesn't poison fit
    if (out.base_cycle.eval.anomaly_detected && !out.hypothesis_falsified &&
        active_hyp_.kind != HypothesisKind::NeuralPredictive && hyp_obs_.size() >= 12) {
      const double cur_sq = out.scalar_error * out.scalar_error;
      if (cur_sq > std::max(0.18, 8.0 * std::clamp(hyp_err_ema_, 1e-4, 0.08))) {
        const std::size_t keep = std::min<std::size_t>(4, hyp_obs_.size());
        hyp_obs_.erase(hyp_obs_.begin(), hyp_obs_.end() - static_cast<std::ptrdiff_t>(keep));
        hyp_ys_.erase(hyp_ys_.begin(), hyp_ys_.end() - static_cast<std::ptrdiff_t>(keep));
        active_hyp_.kind = HypothesisKind::NeuralPredictive;
        active_hyp_.falsification_streak = 0;
        collecting_post_falsification_ = true;
        out.hypothesis_falsified = true;
      }
    }
    if (hyp_obs_.size() >= min_hyp_pts) {
      const bool had_shift_signal =
          out.hypothesis_falsified || out.base_cycle.eval.anomaly_detected ||
          collecting_post_falsification_;
      out.used_math_discovery = true;
      revise_hypothesis_open_ended();
      steps_since_hyp_rev_ = 0;
      out.hypothesis_revised = true;
      out.hypothesis_inadequacy_detected = active_hyp_.inadequacy_triggered;
      out.learned_operator_synthesized =
          (active_hyp_.kind == HypothesisKind::SymbolicExpression) &&
          active_hyp_.symbolic.learned_operator_synthesized;
      collecting_post_falsification_ = false;
      // Only drop stale prefix when shift-mixed data caused high post-revision MSE
      if (had_shift_signal && active_hyp_.rolling_mse > 0.25 && hyp_obs_.size() > 8) {
        hyp_obs_.erase(hyp_obs_.begin(), hyp_obs_.end() - 4);
        hyp_ys_.erase(hyp_ys_.begin(), hyp_ys_.end() - 4);
        active_hyp_.kind = HypothesisKind::NeuralPredictive;
        active_hyp_.falsification_streak = 0;
        collecting_post_falsification_ = true;
      }
      if (out.has_active_concept) {
        const std::string hyp_name =
            (active_hyp_.kind == HypothesisKind::SymbolicExpression)
                ? ("HYP_SYM_" + std::to_string(active_hyp_.revisions_count % 16))
                : ("HYP_POLY_" + std::to_string(active_hyp_.poly.degree));
        const math::Vector tr = vsa_.encode_relation(
            concepts_[out.active_concept_id].symbol_name, "REVISED_TO", hyp_name);
        add_vsa_nonfact_binding(tr, 1.0);
        out.used_vsa_binding = true;
      }
      if (diag_ && diag_->is_enabled(diag::Subsystem::Hypothesis, diag::DiagLevel::INFO,
                                     diag::EventCategory::StateTransition)) {
        diag_->emit_event(diag::DiagLevel::INFO, diag::Subsystem::Hypothesis,
                          diag::EventCategory::StateTransition, "hypothesis.revised", "OK",
                          "obs_buf=" + std::to_string(hyp_obs_.size()), active_hyp_.formula_summary(),
                          "{\"rolling_mse\":" + std::to_string(active_hyp_.rolling_mse) +
                              ",\"bic\":" + std::to_string(active_hyp_.bic) +
                              ",\"inadequacy\":" + (out.hypothesis_inadequacy_detected ? "true" : "false") +
                              ",\"revisions\":" + std::to_string(active_hyp_.revisions_count) + "}",
                          "", diag::EvidenceOrigin::Computed);
      }
    }
  }
  if (active_hyp_in_scope_ && active_hyp_.kind != HypothesisKind::NeuralPredictive &&
      !final_pred.empty() &&
      ((active_hyp_.rolling_mse < std::min(0.35, std::max(0.20, pc_err_ema_ * 0.90))) ||
       input.has_scalar_probe)) {
    const double h_val = active_hyp_.eval_obs(
        hyp_probe, &math_proc_.macro_library(), &math_proc_.learned_operators());
    const double hyp_w = (out.hypothesis_revised || g_hyp > 0.35 || active_hyp_.rolling_mse < 0.05)
                             ? 1.0
                             : 0.7;
    final_pred[0] = hyp_w * h_val + (1.0 - hyp_w) * final_pred[0];
  }
  save_active_hyp_scope();

  // (d) Associative Memory + Working Memory + VSA KB active causal integration
  // Require real familiarity/resonance; never let unresolved conflicts or coarse means corrupt predictions.
  const math::Vector pre_mem_pred = final_pred;
  const bool hyp_law_active =
      active_hyp_in_scope_ && active_hyp_.kind != HypothesisKind::NeuralPredictive &&
      active_hyp_.rolling_mse < 0.08;
  const bool dam_usable = dam_hit && out.dam_familiarity > 0.15 && !dam_det.has_conflict;
  const bool concept_resonant =
      out.has_active_concept && (out.concept_similarity >= input.concept_resonance_threshold) &&
      !(dam_hit && dam_det.has_conflict);
  if (g_mem > 0.25 && (dam_usable || concept_resonant) && !hyp_law_active) {
    out.used_fast_recall = true;
    const math::Vector& mem_target =
        dam_usable ? dam_val : concepts_[out.active_concept_id].expected_target;
    const double mem_blend = std::clamp(g_mem, 0.0, 1.0);
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      final_pred[d] = (1.0 - mem_blend) * final_pred[d] + mem_blend * mem_target[d];
    }
  }

  // (d.1) Active Working Memory causal read-back (keyed slots only; ignores irrelevant/conflicting/expired)
  if (input.allow_wm_retrieval && wm_keyed.found && !wm_keyed.ambiguous &&
      !wm_keyed.has_conflict && !hyp_law_active && !wm_keyed.content.empty()) {
    const double wm_w =
        std::clamp(wm_keyed.confidence * wm_keyed.best_similarity * (0.40 + 0.40 * g_mem), 0.0, 0.75);
    const std::size_t n_blend = std::min(cfg_.target_dim, wm_keyed.content.size());
    for (std::size_t d = 0; d < n_blend; ++d) {
      final_pred[d] = (1.0 - wm_w) * final_pred[d] + wm_w * wm_keyed.content[d];
    }
    out.wm_used_in_prediction = true;
    out.used_fast_recall = true;
  }

  // (d.2) Active VSA Knowledge Base retrieval & conflict-aware causal integration
  if (input.allow_vsa_retrieval && has_vsa_kb_) {
    std::string q_subj = input.query_subject;
    std::string q_rel = input.query_relation;
    if ((q_subj.empty() || q_rel.empty()) && out.has_active_concept && !vsa_facts_.empty()) {
      const std::string& active_sym = concepts_[out.active_concept_id].symbol_name;
      for (const auto& f : vsa_facts_) {
        if (f.active && f.subject == active_sym) {
          q_subj = f.subject;
          q_rel = f.relation;
          break;
        }
      }
    }
    if (!q_subj.empty() && !q_rel.empty()) {
      const auto vsa_q = query_relation_detailed(q_subj, q_rel, 5);
      if (vsa_q.status != reasoning::VsaQueryStatus::NoMatch) {
        touch_vsa_facts(q_subj, q_rel);
      }
      out.vsa_query_status = vsa_q.status;
      out.vsa_candidates = vsa_q.raw_candidates;
      out.vsa_retrieval_symbol = vsa_q.top_symbol;
      out.vsa_retrieval_confidence = vsa_q.calibrated_confidence;
      out.vsa_retrieval_hit = (vsa_q.status == reasoning::VsaQueryStatus::Clear);
      out.vsa_retrieval_ambiguous = (vsa_q.status == reasoning::VsaQueryStatus::Ambiguous);
      out.vsa_retrieval_conflict =
          (vsa_q.status == reasoning::VsaQueryStatus::UnresolvedConflict) || vsa_q.conflict_detected;
      if (diag_) {
        if (diag_->is_enabled(diag::Subsystem::Reasoning, diag::DiagLevel::TRACE,
                              diag::EventCategory::MemoryOp)) {
          diag_->emit_event(
              diag::DiagLevel::TRACE, diag::Subsystem::Reasoning, diag::EventCategory::MemoryOp,
              "vsa.retrieve",
              (vsa_q.status == reasoning::VsaQueryStatus::UnresolvedConflict) ? "WARN" : "OK",
              q_subj + ":" + q_rel, vsa_q.top_symbol,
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
              "vsa.conflict_detected", "WARN", q_subj + ":" + q_rel, vsa_q.top_symbol,
              "{\"status\":" + std::to_string(static_cast<int>(vsa_q.status)) +
                  ",\"margin\":" + std::to_string(vsa_q.similarity_margin) +
                  ",\"facts\":" + std::to_string(vsa_q.matching_facts.size()) + "}",
              "", diag::EvidenceOrigin::Observed);
        }
      }
      if (vsa_q.status == reasoning::VsaQueryStatus::Clear && !hyp_law_active) {
        math::Vector sym_eff;
        if (lookup_symbol_effect(vsa_q.top_symbol, sym_eff)) {
          const double vw = std::clamp(0.45 * vsa_q.calibrated_confidence, 0.0, 0.45);
          const std::size_t n_blend = std::min(cfg_.target_dim, sym_eff.size());
          for (std::size_t d = 0; d < n_blend; ++d) {
            final_pred[d] = (1.0 - vw) * final_pred[d] + vw * sym_eff[d];
          }
          out.vsa_used_in_prediction = true;
          out.used_vsa_binding = true;
        }
      } else if (vsa_q.status == reasoning::VsaQueryStatus::UnresolvedConflict ||
                 vsa_q.status == reasoning::VsaQueryStatus::Ambiguous) {
        out.epistemic_uncertainty += 0.15 * std::max(0.1, 1.0 - vsa_q.similarity_margin);
      }
    }
  }

  // (e) World Model Simulation & Autonomous Subgoal Formation / Execution (Priority 5)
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
        }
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
    }
  }

  if (has_ext_target) {
    post_mse = math::mse_loss(final_pred.span(), input.target.span());
  }

  out.active_hypothesis_kind = active_hyp_.kind;
  out.hypothesis_degree =
      (active_hyp_.kind == HypothesisKind::PolynomialLaw) ? active_hyp_.poly.degree : 0;
  out.macro_library_size = math_proc_.macro_library().size();
  out.learned_op_library_size = math_proc_.learned_operators().size();
  out.hypothesis_formula = active_hyp_.formula_summary();
  out.topology_operators = cognitive_graph_.operator_count();
  out.topology_edges = cognitive_graph_.active_edge_count();
  out.procedural_skill_count = procedural_skills_.size();
  out.output_prediction = final_pred;
  out.base_cycle.post_update_mse = post_mse;

  // Update 3-way neural precision & pathway reliability calibration causally strictly AFTER prediction
  if (has_ext_target) {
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
  }

  if (has_ext_target && input.enable_plasticity && out.has_active_concept &&
      g_mem < 0.7 && out.active_concept_id < concepts_.size()) {
    ConceptPrototype& cp = concepts_[out.active_concept_id];
    const double alpha =
        std::clamp(1.0 / static_cast<double>(std::max<std::size_t>(1, cp.activation_count)), 0.05, 0.25);
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      cp.expected_target[d] += alpha * (input.target[d] - cp.expected_target[d]);
    }
  }

  prev_obs_ = input.observation;
  prev_spike_pred_ = spike_pred;
  prev_cfc_pred_ = cfc_pred;
  has_prev_obs_ = true;

  // 10) Compute normalized compute cost & utility of executed continuous allocation (no strategy-specific bonus!)
  double dyn_ch_cost = 0.0;
  for (std::size_t k = control::kNumCognitiveGains; k < pol_dec.gains.size(); ++k) {
    dyn_ch_cost += 0.04 * pol_dec.gains[k];
  }
  const double strategy_cost =
      0.05 * g_mem + 0.22 * g_pred + 0.65 * g_sim + 0.60 * g_hyp + 0.15 * g_replay +
      0.10 * g_explore + dyn_ch_cost;
  const double acc_score =
      (has_ext_target || self_sup_active) ? std::exp(-3.5 * post_mse)
                                          : (1.0 - std::tanh(out.epistemic_uncertainty));
  const double utility = acc_score - input.compute_cost_weight * strategy_cost;
  out.metacognitive_utility = utility;

  // Save current state/action/realized utility and internal pathwise gradients for causal TD update
  math::Vector chan_grad(pol_dec.gains.size(), 0.0);
  constexpr std::array<double, 6> kChanCosts = {0.05, 0.22, 0.65, 0.60, 0.15, 0.10};
  for (std::size_t k = 0; k < 6 && k < chan_grad.size(); ++k) {
    chan_grad[k] = -input.compute_cost_weight * kChanCosts[k];
  }
  for (std::size_t k = control::kNumCognitiveGains; k < chan_grad.size(); ++k) {
    chan_grad[k] = -input.compute_cost_weight * 0.04 +
                   std::clamp(1.2 * (pre_mse - post_mse), -0.8, 0.8);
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
      chan_grad[1] += std::clamp(res_ratio * (1.8 * acc_gain + 0.45 * std::tanh(pre_neural_step_mse)),
                                 0.0, 1.8);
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
  if (out.hypothesis_revised && post_mse < pre_mse) {
    chan_grad[3] += 0.35;
  } else if (has_ext_target && input.compute_cost_weight < 0.30 &&
             ((active_hyp_.kind == HypothesisKind::NeuralPredictive &&
               (pre_mse > 0.02 || active_hyp_.rolling_mse > 0.02 || collecting_post_falsification_)) ||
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
                        diag::EventCategory::Execution, "prediction.fused", "OK",
                        "3way_neural", "mse=" + std::to_string(post_mse), ppl, "",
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
                        diag::EventCategory::Decision, "objective.active", "OK",
                        obj.rationale, "kind=" + std::to_string(static_cast<int>(obj.kind)),
                        gpl, "", diag::EvidenceOrigin::Computed);
    }
    if (diag_->is_enabled(diag::Subsystem::Controller, diag::DiagLevel::DEBUG,
                          diag::EventCategory::Decision)) {
      std::string cpl = "{\"strategy\":" + std::to_string(static_cast<int>(out.chosen_strategy)) +
                        ",\"g_mem\":" + std::to_string(g_mem) +
                        ",\"g_pred\":" + std::to_string(g_pred) +
                        ",\"g_hyp\":" + std::to_string(g_hyp) +
                        ",\"wm_used\":" + std::string(out.wm_used_in_prediction ? "true" : "false") +
                        ",\"vsa_used\":" + std::string(out.vsa_used_in_prediction ? "true" : "false") + "}";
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

  // Stage 6.3.1 (Phase D): Controlled relevance-gated HypothesisEngine integration inside deliberate_step().
  // - Anti-recursion guard via reasoning_in_progress_.
  // - Skips redundant calls when observation is unchanged and no new info/query/target arrived.
  // - Predict-before-observe: reasons using current observation & memory context BEFORE inspecting input.target.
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
    const bool has_new_info = has_ext_target || obs_changed || dam_det.has_conflict ||
                              wm_keyed.found || out.vsa_retrieval_hit ||
                              !input.reasoning_query_subject.empty();
    if (has_new_info) {
      reasoning_in_progress_ = true;
      const std::uint64_t exp_id = (input.experience_id != 0) ? input.experience_id
                                                              : (next_auto_exp_id_++);
      reasoning::ReasoningQuery rq;
      rq.step = step_count_;
      rq.experience_id = exp_id;
      rq.observation = input.observation;
      rq.target_query_subject = input.reasoning_query_subject.empty()
                                    ? input.query_subject
                                    : input.reasoning_query_subject;
      rq.target_query_goal = input.reasoning_query_goal;

      if (hyp_engine_.config().enable_memory_retrieval) {
        if (input.enable_wm_reasoning_hint && wm_keyed.found && !wm_keyed.content.empty()) {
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
        }
        if (dam_hit && dam_det.raw_key.size() == cfg_.obs_dim &&
            dam_det.value.size() == cfg_.target_dim) {
          reasoning::MemoryHint dmh;
          dmh.observation = dam_det.raw_key;
          dmh.outcome = dam_det.value;
          dmh.source_experience_id = dam_det.matched_id;
          dmh.store_origin = "dam";
          dmh.source_id = "dam_rec_" + std::to_string(dam_det.matched_id);
          dmh.dependency_group = "dam";
          dmh.origin = "dam_recall";
          dmh.reliability = dam_det.has_conflict ? 0.30 : std::clamp(dam_det.confidence, 0.2, 1.0);
          dmh.has_conflict = dam_det.has_conflict;
          dmh.provisional = true;
          rq.memory_hints.push_back(std::move(dmh));
          ++out.reasoning_dam_hints;
        }
        if (hyp_engine_.config().enable_vsa_integration && !vsa_facts_.empty()) {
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
        }
      }
      if (input.enable_world_model_reasoning_hint &&
          hyp_engine_.config().enable_world_model_integration) {
        rq.has_world_model_prediction = true;
        rq.world_model_prediction = neural_pred;
        rq.world_model_uncertainty = std::clamp(0.5 * prior_std + 0.5 * std::tanh(ep_kl), 0.0, 1.0);
        rq.world_model_ref = "world_model_step_" + std::to_string(step_count_);
      }

      const reasoning::ReasoningResult rres = hyp_engine_.reason(rq);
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

      // Independent post-prediction outcome feedback (NEVER peeks before predicting!)
      if (has_ext_target && input.enable_plasticity && input.target.is_finite()) {
        const auto evs = hyp_engine_.observe_outcome(
            step_count_, input.observation, input.target, "env_step_" + std::to_string(step_count_),
            "env", 0.95, dam_det.has_conflict, exp_id,
            reasoning::EvidenceRole::Validation, true);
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

      last_reasoned_obs_ = input.observation;
      has_last_reasoned_obs_ = true;
      reasoning_in_progress_ = false;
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
          rec_copy.confidence >= 0.75 && rec_copy.stability_score >= 0.65 &&
          vsa_facts_.size() < cfg_.vsa_capacity.max_facts) {
        const std::string& sym = concepts_[rec_copy.concept_id].symbol_name;
        const auto wr = register_relation_checked(sym, "CONSOLIDATED_AS", "STABLE_ANCHOR",
                                                  rec_copy.confidence, "consolidated", false);
        if (wr.stored || wr.reinforced) {
          cl_bank_.record_symbolic_promotion(idx);
          ++vsa_promoted;
        }
      }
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
      release_fact_symbol_refs(victim, subj, rel, obj);
      vsa_facts_.erase(vsa_facts_.begin() + static_cast<std::ptrdiff_t>(v_idx));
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

  auto eval_subgoal = [&](const math::Vector& wp, std::size_t cand, std::size_t elite,
                          std::size_t iters, math::Vector& out_first_act) -> double {
    simulation::LatentWorldModel wm1 = world_model_;
    wm1.observe_initial(current_obs);
    const auto leg1 = wm1.plan_cem_toward_goal(wp, kGoalWeight, horizon_per_stage, cand, elite,
                                               iters, action_min, action_max, dt, nullptr, nullptr,
                                               sim_rew_w, has_haz);
    double r1 = 0.0;
    simulation::LatentWorldModel wm2 = wm1;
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
          working_memory_.write_slot(0, wm_sub, 1.0, 1.7, step_count_);
          if (cfg_.wm_slots > 1) {
            working_memory_.write_slot(1, wm_fin, 1.0, 1.3, step_count_);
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

  const std::size_t graph_slots = std::min<std::size_t>(6, graph_seeds.size());
  const std::size_t skill_slots = std::min<std::size_t>(4, procedural_skills_.size());
  const std::size_t concept_slots = std::min<std::size_t>(10, ranked_concepts.size());
  for (int iter = 0; iter < kIters; ++iter) {
    for (std::size_t c = 0; c < kSubPop; ++c) {
      math::Vector wp(cfg_.obs_dim, 0.0);
      if (iter == 0 && c < graph_slots) {
        // Seed directly from domain-agnostic Episodic Transition Topology Graph shortest path!
        wp = graph_seeds[c];
      } else if (iter == 0 && c < graph_slots + skill_slots) {
        // Seed from learned procedural macro skills shifted relative to current_obs
        const auto& sk = procedural_skills_[c - graph_slots];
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
      pop[c].score = eval_subgoal(pop[c].wp, eval_cand, eval_elite, 3, pop[c].act);
      if (pop[c].score > best_wp_score) {
        best_wp_score = pop[c].score;
        best_wp = pop[c].wp;
        best_wp_act = pop[c].act;
      }
    }

    std::sort(pop.begin(), pop.end(), [](const SubCand& a, const SubCand& b) {
      return a.score > b.score;
    });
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
  working_memory_.write_slot(0, wm_sub, 1.0, 1.7, step_count_);
  if (cfg_.wm_slots > 1) {
    working_memory_.write_slot(1, wm_fin, 1.0, 1.3, step_count_);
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

    // Pull detailed DAM recall (flagging unresolved conflicts explicitly!)
    if (observation.size() == cfg_.obs_dim && observation.is_finite()) {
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

}  // namespace redqueen::engine
