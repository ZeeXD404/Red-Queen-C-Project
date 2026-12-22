#include "redqueen/engine/red_queen_agent.hpp"

#include "redqueen/core/profiler.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace redqueen::engine {

namespace {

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

control::ControllerConfig make_ctrl_cfg(const RedQueenConfig& cfg) {
  control::ControllerConfig c;
  c.state_feature_dim = 8;
  c.hidden_dim = 24;
  c.num_actions = 7;
  c.lr_actor = 0.08;
  c.lr_critic = 0.10;
  c.gamma = 0.85;
  c.seed = cfg.seed + 5;
  return c;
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
      controller_(make_ctrl_cfg(cfg)),
      self_eval_(0.12, 2.2),
      vsa_kb_(cfg.vsa_dim, 0.0),
      vsa_proj_(make_vsa_proj(cfg)),
      prev_obs_(cfg.obs_dim, 0.0),
      prev_spike_pred_(cfg.target_dim, 0.0),
      prev_meta_feat_(8, 0.0) {}

void RedQueenAgent::reset_temporal_state() {
  cfc_core_.reset_state();
  eprop_core_.reset_state();
  world_model_.reset_state();
  controller_.reset_traces();
  has_prev_meta_ = false;
  has_prev_concept_ = false;
  has_prev_obs_ = false;
}

void RedQueenAgent::reset_hypothesis_state() {
  active_hyp_ = ActiveHypothesis{};
  hyp_xs_.clear();
  hyp_ys_.clear();
  hyp_err_ema_ = 0.01;
  collecting_post_falsification_ = false;
}

math::Vector RedQueenAgent::project_vector_to_vsa(const math::Vector& v) const {
  if (v.size() != cfg_.obs_dim) {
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

std::size_t RedQueenAgent::match_or_form_concept(const math::Vector& obs,
                                                 const math::Vector& latent,
                                                 const math::Vector* target_opt,
                                                 double resonance_threshold, bool allow_mint,
                                                 double& out_sim, bool& out_minted,
                                                 bool& out_vsa_bound) {
  out_sim = 0.0;
  out_minted = false;
  out_vsa_bound = false;

  std::size_t best_id = 0;
  double best_sim = -1.0;

  for (std::size_t i = 0; i < concepts_.size(); ++i) {
    const double cos_obs = std::max(0.0, math::cosine_similarity(obs.span(), concepts_[i].obs_centroid.span()));
    const double per_dim_sq = sq_dist(obs, concepts_[i].obs_centroid) /
                              static_cast<double>(std::max<std::size_t>(1, cfg_.obs_dim));
    const double rbf = std::exp(-per_dim_sq / 0.35);
    const double sim = 0.55 * rbf + 0.45 * cos_obs;
    if (sim > best_sim) {
      best_sim = sim;
      best_id = i;
    }
  }

  std::size_t active_id = 0;
  if (!concepts_.empty() && best_sim >= resonance_threshold) {
    active_id = best_id;
    out_sim = best_sim;
    ConceptPrototype& cp = concepts_[active_id];
    ++cp.activation_count;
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
  } else if (allow_mint && concepts_.size() < 64) {
    ConceptPrototype cp;
    cp.id = concepts_.size();
    cp.symbol_name = "CONCEPT_" + std::to_string(cp.id);
    cp.obs_centroid = obs;
    cp.latent_centroid = latent;
    cp.expected_target = (target_opt && target_opt->size() == cfg_.target_dim)
                             ? *target_opt
                             : math::Vector(cfg_.target_dim, 0.0);
    cp.activation_count = 1;
    concepts_.push_back(std::move(cp));
    active_id = concepts_.back().id;
    out_sim = 1.0;
    out_minted = true;

    // Bind autonomous concept symbol with its hyperdimensional sensory projection in VSA KB
    const math::Vector vsa_sig = project_vector_to_vsa(obs);
    const math::Vector bound =
        vsa_.bind(vsa_.symbol(concepts_[active_id].symbol_name), vsa_.permute(vsa_sig, 1));
    math::axpy(1.0, bound.span(), vsa_kb_.span());
    has_vsa_kb_ = true;
    out_vsa_bound = true;

    // Write newly minted concept latent representation to gated Working Memory
    math::Vector wm_vec(cfg_.wm_dim, 0.0);
    const std::size_t copy_n = std::min(cfg_.wm_dim, latent.size());
    for (std::size_t d = 0; d < copy_n; ++d) wm_vec[d] = latent[d];
    const std::size_t slot = working_memory_.select_eviction_slot();
    working_memory_.write_slot(slot, wm_vec, 1.0, 1.5, step_count_);
  } else if (!concepts_.empty()) {
    active_id = best_id;
    out_sim = best_sim;
  }

  // Automatically record concept transition relations into VSA KB when transitioning between concepts
  if (!concepts_.empty() && has_prev_concept_ && prev_concept_id_ != active_id &&
      prev_concept_id_ < concepts_.size() && active_id < concepts_.size()) {
    const math::Vector tr = vsa_.encode_relation(
        concepts_[prev_concept_id_].symbol_name, "TRANSITS_TO", concepts_[active_id].symbol_name);
    math::axpy(1.0, tr.span(), vsa_kb_.span());
    has_vsa_kb_ = true;
    out_vsa_bound = true;
  }
  if (!concepts_.empty()) {
    prev_concept_id_ = active_id;
    has_prev_concept_ = true;
  }
  return active_id;
}

void RedQueenAgent::revise_hypothesis_bic() {
  if (hyp_xs_.size() < 6 || hyp_xs_.size() != hyp_ys_.size()) {
    return;
  }
  const reasoning::PolynomialHypothesis poly =
      math_proc_.discover_polynomial_law(hyp_xs_, hyp_ys_, 3, 1e-6);

  // Open-ended evolutionary AST symbolic synthesis (no hardcoded trigonometric/rational templates)
  const std::uint64_t sym_seed = cfg_.seed + 7919ULL * (active_hyp_.revisions_count + 1ULL) + step_count_;
  const reasoning::MathProcessor::SymbolicHypothesis sym =
      math_proc_.discover_symbolic_law(hyp_xs_, hyp_ys_, sym_seed, 3);

  if (sym.bic + 1e-3 < poly.bic && sym.mse < poly.mse * 0.95) {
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
  hyp_err_ema_ = std::max(active_hyp_.rolling_mse, 0.004);
}

CognitiveCycleResult RedQueenAgent::cognitive_step(const math::Vector& observation,
                                                   const math::Vector& target,
                                                   double dt,
                                                   double base_lr,
                                                   bool enable_plasticity) {
  if (observation.size() != cfg_.obs_dim || target.size() != cfg_.target_dim) {
    throw std::invalid_argument("RedQueenAgent::cognitive_step dimension mismatch");
  }

  core::Stopwatch sw;
  ++step_count_;
  sim_time_sec_ += std::max(dt, 1e-6);

  // 1) Continuous-time latent integration + spiking eligibility trace update
  math::Vector latent_state(cfg_.latent_dim, 0.0);
  cfc_core_.step(observation, dt, latent_state);

  math::Vector spike_pred(cfg_.target_dim, 0.0);
  eprop_core_.step(observation, spike_pred);

  // 2) Hierarchical top-down prediction & prediction error calculation
  math::Vector pred(cfg_.target_dim, 0.0);
  pc_net_.predict(observation, pred);

  math::Vector err(cfg_.target_dim, 0.0);
  math::sub(target.span(), pred.span(), err.span());
  const double pre_mse = math::mse_loss(pred.span(), target.span());
  const double fe = 0.5 * math::dot(err.span(), err.span());

  CognitiveCycleResult res;
  res.state.step_index = step_count_;
  res.state.sim_time_sec = sim_time_sec_;
  res.state.latent = std::move(latent_state);
  res.state.prediction = std::move(pred);
  res.state.error = std::move(err);
  res.state.free_energy = fe;
  res.prediction_mse = pre_mse;

  // 3) Self-evaluation & surprise/regime-shift detection
  res.eval = self_eval_.evaluate(res.state);
  res.action = controller_.select_action(res.state, res.eval);
  res.plasticity = self_eval_.suggest_plasticity(res.eval, enable_plasticity ? base_lr : 0.0);

  // 4) Working memory decay + salience-gated slot update
  working_memory_.decay_step(res.action == arch::ControlAction::MaintainWorkingMemory ? 0.02 : 0.0);
  if (res.eval.anomaly_detected || res.action == arch::ControlAction::EncodeWorkingMemory) {
    math::Vector wm_vec(cfg_.wm_dim, 0.0);
    const std::size_t copy_n = std::min(cfg_.wm_dim, res.state.latent.size());
    for (std::size_t i = 0; i < copy_n; ++i) wm_vec[i] = res.state.latent[i];
    const std::size_t slot = working_memory_.select_eviction_slot();
    const double gate = std::clamp(0.5 + 0.25 * res.eval.surprise_spike, 0.0, 1.0);
    working_memory_.write_slot(slot, wm_vec, gate, 1.0 + res.eval.surprise_spike, step_count_);
  }

  // 5) Surprise-modulated local plasticity across Predictive Coding, e-prop, and CLS Hippocampus
  double post_mse = pre_mse;
  if (enable_plasticity && res.plasticity.learning_rate > 0.0) {
    const double eff_lr = res.plasticity.learning_rate;
    pc_net_.learn_step(observation, target, eff_lr);
    eprop_core_.learn_after_step(target, eff_lr * 0.2, eff_lr * 0.4);

    const std::size_t replay_k = res.eval.anomaly_detected ? 4 : 2;
    cls_.learn_experience(observation, target, eff_lr, replay_k, step_count_);

    if (res.plasticity.consolidate_enabled || (step_count_ % 20 == 0)) {
      cls_.consolidate_replay(4, eff_lr * 0.5);
    }

    math::Vector pred_after(cfg_.target_dim, 0.0);
    pc_net_.predict(observation, pred_after);
    post_mse = math::mse_loss(pred_after.span(), target.span());
  }

  res.post_update_mse = post_mse;
  res.step_latency_ms = sw.elapsed_ms();

  const auto mem = core::MemoryTracker::instance().snapshot();
  res.tracked_live_bytes = mem.tracked_live_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.within_budget = (mem.tracked_live_bytes <= cfg_.budget.max_ram_bytes);
  return res;
}

DeliberationResult RedQueenAgent::deliberate_step(const DeliberationInput& input) {
  if (input.observation.size() != cfg_.obs_dim) {
    throw std::invalid_argument("RedQueenAgent::deliberate_step observation dimension mismatch");
  }
  const bool has_ext_target = !input.target.empty();
  if (has_ext_target && input.target.size() != cfg_.target_dim) {
    throw std::invalid_argument("RedQueenAgent::deliberate_step target dimension mismatch");
  }

  core::Stopwatch sw;
  ++step_count_;
  sim_time_sec_ += std::max(input.dt, 1e-6);

  DeliberationResult out;

  // 0) Targetless Causal Self-Supervision: when target is empty and obs_dim == target_dim,
  //    use incoming observation as the self-supervised next-step target for prev_obs_.
  const bool self_sup_active =
      !has_ext_target && input.enable_plasticity && has_prev_obs_ && (cfg_.obs_dim == cfg_.target_dim);
  if (self_sup_active) {
    out.used_self_supervision = true;
    const double eff_lr = std::max(1e-4, input.base_lr);
    pc_net_.learn_step(prev_obs_, input.observation, eff_lr);
    if (input.use_spiking_pathway) {
      eprop_core_.learn_after_step(input.observation, eff_lr * 0.25, eff_lr * 0.45);
    }
    cls_.learn_experience(prev_obs_, input.observation, eff_lr, 2, step_count_);
  }

  // 1) Continuous-time latent dynamics + spiking eligibility + predictive coding prior
  math::Vector latent_state(cfg_.latent_dim, 0.0);
  cfc_core_.step(input.observation, input.dt, latent_state);

  math::Vector spike_pred(cfg_.target_dim, 0.0);
  if (input.use_spiking_pathway) {
    eprop_core_.step(input.observation, spike_pred);
  }
  out.spiking_firing_rate = input.use_spiking_pathway ? eprop_core_.last_firing_rate() : 0.0;

  math::Vector pc_pred(cfg_.target_dim, 0.0);
  pc_net_.predict(input.observation, pc_pred);

  // Precision-weighted neural fusion (Rao & Ballard / Kalman precision gating between PC & ALIF e-prop)
  double w_spike = 0.0;
  if (input.use_spiking_pathway) {
    const double inv_pc = 1.0 / (pc_err_ema_ + 1e-3);
    const double inv_sp = 1.0 / (eprop_err_ema_ + 1e-3);
    w_spike = inv_sp / (inv_pc + inv_sp);
  }
  out.spiking_weight = w_spike;

  math::Vector neural_pred(cfg_.target_dim, 0.0);
  for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
    neural_pred[d] = (1.0 - w_spike) * pc_pred[d] + w_spike * spike_pred[d];
  }

  // 2) Probe Hippocampal DAM familiarity & emergent Concept Inventory
  math::Vector dam_key, dam_val(cfg_.target_dim, 0.0);
  double dam_energy = 0.0, dam_cos = 0.0;
  const bool dam_hit =
      cls_.hippocampus().recall_full(input.observation, dam_key, dam_val, dam_energy, dam_cos);
  out.dam_familiarity = dam_hit ? (std::clamp(dam_cos, 0.0, 1.0) * std::clamp(dam_cos, 0.0, 1.0)) : 0.0;

  // Epistemic uncertainty from CfC-RSSM World Model prior/posterior KL
  if (input.prev_action.size() == cfg_.action_dim) {
    if (!has_ext_target && input.enable_plasticity && has_prev_obs_) {
      const double intrinsic_rew = -std::min(5.0, world_model_.epistemic_novelty(input.observation));
      world_model_.observe_and_learn(input.prev_action, input.observation, intrinsic_rew,
                                     input.dt, input.base_lr * 0.25);
    } else {
      world_model_.observe(input.prev_action, input.observation, input.dt);
    }
  }
  const double prior_std = world_model_.estimate_prior_uncertainty();
  const double ep_kl = world_model_.epistemic_novelty(input.observation);
  out.epistemic_uncertainty = prior_std + 0.2 * std::tanh(ep_kl);

  // 3) Concept formation / resonance binding across WM + VSA (NO current target leakage before prediction!)
  double concept_sim = 0.0;
  bool concept_minted = false;
  bool vsa_bound = false;
  out.active_concept_id =
      match_or_form_concept(input.observation, latent_state, nullptr,
                            input.concept_resonance_threshold, input.allow_concept_minting,
                            concept_sim, concept_minted, vsa_bound);
  out.has_active_concept = !concepts_.empty();
  out.concept_minted = concept_minted;
  out.concept_similarity = concept_sim;
  out.used_vsa_binding = vsa_bound;

  // 4) Preliminary error & SelfEvaluator appraisal
  math::Vector initial_pred = neural_pred;
  if (input.has_scalar_probe && active_hyp_.kind != HypothesisKind::NeuralPredictive) {
    out.scalar_prediction = active_hyp_.eval_scalar(input.scalar_probe);
    initial_pred[0] = out.scalar_prediction;
  } else {
    out.scalar_prediction = neural_pred[0];
  }

  math::Vector err(cfg_.target_dim, 0.0);
  double pre_mse = 0.0;
  if (has_ext_target) {
    math::sub(input.target.span(), initial_pred.span(), err.span());
    pre_mse = math::mse_loss(initial_pred.span(), input.target.span());
  } else if (self_sup_active) {
    // Evaluate current self-prediction vs current observation (pre-update prediction error)
    math::Vector prev_pred_pc(cfg_.target_dim, 0.0);
    pc_net_.predict(prev_obs_, prev_pred_pc);
    math::sub(input.observation.span(), prev_pred_pc.span(), err.span());
    const double pc_ss_mse = math::mse_loss(prev_pred_pc.span(), input.observation.span());
    pc_err_ema_ = 0.85 * pc_err_ema_ + 0.15 * pc_ss_mse;
    if (input.use_spiking_pathway) {
      const double sp_ss_mse = math::mse_loss(prev_spike_pred_.span(), input.observation.span());
      eprop_err_ema_ = 0.85 * eprop_err_ema_ + 0.15 * sp_ss_mse;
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

  // 5) Autonomous hypothesis falsification check (before choosing strategy)
  if (input.has_scalar_probe && has_ext_target) {
    const double y_obs = input.target[0];
    out.scalar_error = y_obs - out.scalar_prediction;
    const double sq_err = out.scalar_error * out.scalar_error;
    if (active_hyp_.kind != HypothesisKind::NeuralPredictive) {
      if (sq_err > std::max(0.05, 8.0 * std::max(hyp_err_ema_, 1e-4))) {
        ++active_hyp_.falsification_streak;
      } else {
        active_hyp_.falsification_streak = 0;
        hyp_err_ema_ = 0.9 * hyp_err_ema_ + 0.1 * sq_err;
      }
      if (active_hyp_.falsification_streak >= 3) {
        out.hypothesis_falsified = true;
        if (hyp_xs_.size() > 2) {
          hyp_xs_.erase(hyp_xs_.begin(), hyp_xs_.end() - 2);
          hyp_ys_.erase(hyp_ys_.begin(), hyp_ys_.end() - 2);
        }
        active_hyp_.kind = HypothesisKind::NeuralPredictive;
        active_hyp_.falsification_streak = 0;
        collecting_post_falsification_ = true;
      }
    }
    hyp_xs_.push_back(input.scalar_probe);
    hyp_ys_.push_back(y_obs);
    if (hyp_xs_.size() > 40) {
      hyp_xs_.erase(hyp_xs_.begin());
      hyp_ys_.erase(hyp_ys_.begin());
    }
  }

  const std::size_t min_pts = collecting_post_falsification_ ? 12 : 14;
  const bool hyp_ready_to_revise =
      input.has_scalar_probe &&
      ((active_hyp_.kind == HypothesisKind::NeuralPredictive && hyp_xs_.size() >= min_pts) ||
       out.hypothesis_falsified);

  // 6) Metacognitive Strategy Selection via PBWM Controller (actions 0..3)
  math::Vector meta_feat(8, 0.0);
  meta_feat[0] = 1.0;
  meta_feat[1] = out.dam_familiarity;
  meta_feat[2] = 0.65 * out.concept_similarity + 0.35 * std::tanh(3.0 * out.spiking_firing_rate);
  meta_feat[3] = std::tanh(out.epistemic_uncertainty);
  meta_feat[4] = std::tanh(out.base_cycle.state.free_energy);
  meta_feat[5] = std::tanh(out.base_cycle.eval.surprise_spike);
  meta_feat[6] = (out.base_cycle.eval.anomaly_detected || out.hypothesis_falsified ||
                  collecting_post_falsification_)
                     ? 1.0
                     : 0.0;
  meta_feat[7] = (!input.goal_obs.empty() || hyp_ready_to_revise) ? 1.0 : 0.0;

  std::size_t strat_idx = 1;
  if (input.force_strategy) {
    strat_idx = static_cast<std::size_t>(input.forced_strategy);
  } else {
    // Surprise-driven epistemic exploration boost (neuromodulatory arousal during unexplained error)
    const double eff_eps =
        std::min(0.65, input.meta_exploration + (hyp_ready_to_revise ? 0.25 : 0.0));
    strat_idx = controller_.select_epsilon_greedy_subset(meta_feat, 4, eff_eps);
  }
  out.chosen_strategy = static_cast<CognitiveStrategy>(strat_idx);

  // 7) Execute chosen cognitive strategy
  double strategy_cost = 0.25;
  math::Vector final_pred = initial_pred;
  double post_mse = pre_mse;

  auto refresh_neural_pred = [&](math::Vector& dst) {
    math::Vector pc_after(cfg_.target_dim, 0.0);
    pc_net_.predict(input.observation, pc_after);
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      dst[d] = (1.0 - w_spike) * pc_after[d] + w_spike * spike_pred[d];
    }
  };

  if (out.chosen_strategy == CognitiveStrategy::FastAssociativeRecall) {
    strategy_cost = 0.05;
    out.used_fast_recall = true;
    if (dam_hit) {
      final_pred = dam_val;
    } else if (out.has_active_concept && has_ext_target) {
      final_pred = concepts_[out.active_concept_id].expected_target;
    }
    if (has_ext_target) {
      post_mse = math::mse_loss(final_pred.span(), input.target.span());
    }
  } else if (out.chosen_strategy == CognitiveStrategy::PredictiveInference) {
    strategy_cost = 0.25;
    working_memory_.decay_step(0.01);
    if (has_ext_target && input.enable_plasticity && out.base_cycle.plasticity.learning_rate > 0.0) {
      const double eff_lr = out.base_cycle.plasticity.learning_rate;
      pc_net_.learn_step(input.observation, input.target, eff_lr);
      if (input.use_spiking_pathway) {
        eprop_core_.learn_after_step(input.target, eff_lr * 0.25, eff_lr * 0.45);
      }
      cls_.learn_experience(input.observation, input.target, eff_lr,
                            out.base_cycle.eval.anomaly_detected ? 4 : 2, step_count_);
      refresh_neural_pred(final_pred);
      if (input.has_scalar_probe && active_hyp_.kind != HypothesisKind::NeuralPredictive) {
        final_pred[0] = active_hyp_.eval_scalar(input.scalar_probe);
      }
      post_mse = math::mse_loss(final_pred.span(), input.target.span());
    }
  } else if (out.chosen_strategy == CognitiveStrategy::DeliberateSimulation) {
    strategy_cost = 0.70;
    out.used_world_model_sim = true;
    if (!input.goal_obs.empty() && input.goal_obs.size() == cfg_.obs_dim) {
      world_model_.observe_initial(input.observation);
      const auto plan = world_model_.plan_cem_toward_goal(input.goal_obs, 2.0, 5, 32, 6, 3, -1.0,
                                                          1.0, input.dt);
      if (!plan.empty()) {
        out.planned_action = plan[0];
      }
    } else {
      world_model_.observe_initial(input.observation);
      const auto plan = world_model_.plan_cem(4, 24, 5, 2, -1.0, 1.0, input.dt);
      if (!plan.empty()) {
        out.planned_action = plan[0];
      }
    }
    if (has_ext_target && input.enable_plasticity && out.base_cycle.plasticity.learning_rate > 0.0) {
      const double eff_lr = out.base_cycle.plasticity.learning_rate;
      pc_net_.learn_step(input.observation, input.target, eff_lr);
      if (input.use_spiking_pathway) {
        eprop_core_.learn_after_step(input.target, eff_lr * 0.25, eff_lr * 0.45);
      }
      cls_.learn_experience(input.observation, input.target, eff_lr, 2, step_count_);
      refresh_neural_pred(final_pred);
      post_mse = math::mse_loss(final_pred.span(), input.target.span());
    }
  } else {
    // CognitiveStrategy::HypothesisRevision
    strategy_cost = 0.60;
    out.used_math_discovery = true;
    if (hyp_ready_to_revise) {
      revise_hypothesis_bic();
      out.hypothesis_revised = true;
      collecting_post_falsification_ = false;
      if (out.has_active_concept) {
        const std::string hyp_name =
            (active_hyp_.kind == HypothesisKind::SymbolicExpression)
                ? ("HYP_SYM_" + std::to_string(active_hyp_.revisions_count))
                : ("HYP_POLY_" + std::to_string(active_hyp_.poly.degree));
        const math::Vector tr = vsa_.encode_relation(concepts_[out.active_concept_id].symbol_name,
                                                     "REVISED_TO", hyp_name);
        math::axpy(1.0, tr.span(), vsa_kb_.span());
        has_vsa_kb_ = true;
        out.used_vsa_binding = true;
      }
      if (has_ext_target) {
        final_pred[0] = active_hyp_.eval_scalar(input.scalar_probe);
      }
    }
    if (has_ext_target && input.enable_plasticity && out.base_cycle.plasticity.learning_rate > 0.0) {
      const double eff_lr = out.base_cycle.plasticity.learning_rate * 1.4;
      pc_net_.learn_step(input.observation, input.target, eff_lr);
      if (input.use_spiking_pathway) {
        eprop_core_.learn_after_step(input.target, eff_lr * 0.25, eff_lr * 0.45);
      }
      cls_.learn_experience(input.observation, input.target, eff_lr, 4, step_count_);
    }
    if (has_ext_target) {
      post_mse = math::mse_loss(final_pred.span(), input.target.span());
    }
  }

  out.active_hypothesis_kind = active_hyp_.kind;
  out.hypothesis_degree = (active_hyp_.kind == HypothesisKind::PolynomialLaw) ? active_hyp_.poly.degree : 0;
  out.hypothesis_formula = active_hyp_.formula_summary();
  out.output_prediction = final_pred;
  out.base_cycle.post_update_mse = post_mse;

  // Causal precision-tracker & targetless history updates (strictly AFTER predictions)
  if (has_ext_target) {
    const double pc_mse_now = math::mse_loss(pc_pred.span(), input.target.span());
    pc_err_ema_ = 0.85 * pc_err_ema_ + 0.15 * pc_mse_now;
    if (input.use_spiking_pathway) {
      const double sp_mse_now = math::mse_loss(spike_pred.span(), input.target.span());
      eprop_err_ema_ = 0.85 * eprop_err_ema_ + 0.15 * sp_mse_now;
    }
  }

  if (has_ext_target && input.enable_plasticity && out.has_active_concept &&
      out.chosen_strategy != CognitiveStrategy::FastAssociativeRecall &&
      out.active_concept_id < concepts_.size()) {
    ConceptPrototype& cp = concepts_[out.active_concept_id];
    const double alpha = std::clamp(1.0 / static_cast<double>(std::max<std::size_t>(1, cp.activation_count)),
                                    0.05, 0.25);
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      cp.expected_target[d] += alpha * (input.target[d] - cp.expected_target[d]);
    }
  }

  prev_obs_ = input.observation;
  prev_spike_pred_ = spike_pred;
  has_prev_obs_ = true;

  // 8) Metacognitive utility feedback to Basal-Ganglia PBWM controller
  const double acc_score =
      (has_ext_target || self_sup_active) ? std::exp(-3.5 * post_mse)
                                          : (1.0 - std::tanh(out.epistemic_uncertainty));
  const double discovery_bonus =
      out.hypothesis_revised ? 0.35 * std::max(0.0, pre_mse - post_mse) : 0.0;
  const double utility = acc_score + discovery_bonus - input.compute_cost_weight * strategy_cost;
  out.metacognitive_utility = utility;

  if (input.enable_plasticity && !input.force_strategy) {
    controller_.learn_q_td(meta_feat, strat_idx, utility, meta_feat, true);
  }
  prev_meta_feat_ = meta_feat;
  prev_meta_action_ = strat_idx;
  has_prev_meta_ = true;

  out.base_cycle.step_latency_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  out.base_cycle.tracked_live_bytes = mem.tracked_live_bytes;
  out.base_cycle.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.base_cycle.within_budget = (mem.tracked_live_bytes <= cfg_.budget.max_ram_bytes);
  return out;
}

double RedQueenAgent::consolidate(std::size_t num_replays, double lr) {
  return cls_.consolidate_replay(num_replays, lr);
}

bool RedQueenAgent::solve_math(const std::string& expr, double& out_result) {
  const bool ok = math_proc_.evaluate_expression(expr, out_result);
  if (ok) {
    math::Vector wm_vec(cfg_.wm_dim, 0.0);
    wm_vec[0] = std::tanh(out_result * 0.01);
    working_memory_.write_slot(working_memory_.select_eviction_slot(), wm_vec, 0.9, 0.8, ++step_count_);
  }
  return ok;
}

reasoning::PolynomialHypothesis RedQueenAgent::discover_law(const std::vector<double>& xs,
                                                            const std::vector<double>& ys,
                                                            std::size_t max_degree) {
  return math_proc_.discover_polynomial_law(xs, ys, max_degree);
}

void RedQueenAgent::register_relation(const std::string& subj, const std::string& rel,
                                      const std::string& obj) {
  const math::Vector fact = vsa_.encode_relation(subj, rel, obj);
  math::axpy(1.0, fact.span(), vsa_kb_.span());
  has_vsa_kb_ = true;
}

std::vector<reasoning::CleanupResult> RedQueenAgent::query_relation(const std::string& subj,
                                                                    const std::string& rel,
                                                                    std::size_t top_k) {
  if (!has_vsa_kb_) {
    return {};
  }
  const math::Vector cue = vsa_.bind(vsa_.symbol(subj), vsa_.permute(vsa_.symbol(rel), 1));
  const math::Vector permuted_obj = vsa_.bind(vsa_kb_, cue);
  const math::Vector noisy_obj = vsa_.permute(permuted_obj, -2);
  return vsa_.cleanup(noisy_obj, top_k);
}

math::Vector RedQueenAgent::infer_relational_operator(
    const std::vector<std::pair<std::string, std::string>>& domain_pairs) {
  if (domain_pairs.empty()) {
    throw std::invalid_argument("RedQueenAgent::infer_relational_operator requires pairs");
  }
  std::vector<math::Vector> mappings;
  mappings.reserve(domain_pairs.size());
  for (const auto& [src, dst] : domain_pairs) {
    // M = src * permute(dst, +1) so applying M to new z gives permute(dst', +1), invertible via permute(-1)
    mappings.push_back(vsa_.bind(vsa_.symbol(src), vsa_.permute(vsa_.symbol(dst), 1)));
  }
  math::Vector rel_op = vsa_.bundle(mappings);

  // Store summary signature of inferred operator in Working Memory
  math::Vector wm_vec(cfg_.wm_dim, 0.0);
  const std::size_t n = std::min(cfg_.wm_dim, rel_op.size());
  for (std::size_t i = 0; i < n; ++i) wm_vec[i] = rel_op[i] * 8.0;
  working_memory_.write_slot(working_memory_.select_eviction_slot(), wm_vec, 1.0, 1.4, ++step_count_);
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
  world_model_.observe_initial(current_obs);
  return world_model_.plan_cem(horizon, candidates, elites, iters, act_min, act_max, dt);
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

  // 1) Evaluate direct single-stage World Model plan over the SAME total horizon (2 * H)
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

  // 2) Evaluate candidate intermediate subgoals (current -> subgoal -> final_goal) over H + H = 2H
  for (const auto& wp : candidate_waypoints) {
    if (wp.size() != cfg_.obs_dim) {
      continue;
    }
    simulation::LatentWorldModel wm_stage1 = world_model_;
    wm_stage1.observe_initial(current_obs);
    const auto leg1_plan = wm_stage1.plan_cem_toward_goal(
        wp, kGoalWeight, horizon_per_stage, 96, 12, 5, action_min, action_max, dt,
        nullptr, nullptr);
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

  // Push chosen subgoal & final goal into gated Working Memory slots
  math::Vector wm_sub(cfg_.wm_dim, 0.0), wm_fin(cfg_.wm_dim, 0.0);
  const std::size_t n_copy = std::min(cfg_.wm_dim, cfg_.obs_dim);
  for (std::size_t i = 0; i < n_copy; ++i) {
    wm_sub[i] = best.chosen_subgoal[i];
    wm_fin[i] = final_goal[i];
  }
  working_memory_.write_slot(0, wm_sub, 1.0, 1.6, ++step_count_);
  if (cfg_.wm_slots > 1) {
    working_memory_.write_slot(1, wm_fin, 1.0, 1.3, step_count_);
  }
  return best;
}

SubgoalPlanResult RedQueenAgent::plan_autonomous_subgoals(
    const math::Vector& current_obs, const math::Vector& final_goal,
    std::size_t horizon_per_stage, double action_min, double action_max, double dt,
    const math::Vector& subgoal_min, const math::Vector& subgoal_max) {
  if (current_obs.size() != cfg_.obs_dim || final_goal.size() != cfg_.obs_dim ||
      subgoal_min.size() != cfg_.obs_dim || subgoal_max.size() != cfg_.obs_dim) {
    throw std::invalid_argument("RedQueenAgent::plan_autonomous_subgoals dimension mismatch");
  }

  constexpr double kGoalWeight = 3.5;
  constexpr double kTerminalWeight = 6.0;
  const std::size_t total_horizon = horizon_per_stage * 2;

  // 1) Evaluate direct 2H world-model plan without subgoal decomposition
  simulation::LatentWorldModel wm_direct = world_model_;
  wm_direct.observe_initial(current_obs);
  math::Vector direct_end;
  const auto direct_plan = wm_direct.plan_cem_toward_goal(
      final_goal, kGoalWeight, total_horizon, 72, 10, 4, action_min, action_max, dt,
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

  // Helper to evaluate a continuous candidate subgoal in latent imagination (no hardcoded options)
  auto eval_subgoal = [&](const math::Vector& wp, std::size_t cand, std::size_t elite,
                          std::size_t iters, math::Vector& out_first_act) -> double {
    simulation::LatentWorldModel wm1 = world_model_;
    wm1.observe_initial(current_obs);
    const auto leg1 = wm1.plan_cem_toward_goal(wp, kGoalWeight, horizon_per_stage, cand, elite,
                                               iters, action_min, action_max, dt, nullptr, nullptr);
    double r1 = 0.0;
    simulation::LatentWorldModel wm2 = wm1;
    wm2.observe_initial(current_obs);
    wm2.imagine_and_advance(leg1, dt, &r1);

    math::Vector leg2_end;
    const auto leg2 = wm2.plan_cem_toward_goal(final_goal, kGoalWeight, horizon_per_stage, cand,
                                               elite, iters, action_min, action_max, dt, nullptr,
                                               &leg2_end);
    double r2 = 0.0;
    wm2.imagine_observation(leg2, dt, &r2);
    out_first_act = leg1.empty() ? math::Vector(cfg_.action_dim, 0.0) : leg1[0];
    return r1 + r2 - kTerminalWeight * sq_dist(leg2_end, final_goal);
  };

  // 2) Hierarchical Continuous Subgoal CEM (seeded with emergent concept prototypes + uniform exploration)
  math::DeterministicRng sub_rng(cfg_.seed + 31337ULL + step_count_);
  math::Vector sub_mean(cfg_.obs_dim, 0.0);
  math::Vector sub_std(cfg_.obs_dim, 0.0);
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    sub_mean[d] = 0.5 * (subgoal_min[d] + subgoal_max[d]);
    sub_std[d] = 0.45 * std::max(0.05, subgoal_max[d] - subgoal_min[d]);
  }

  struct SubCand {
    math::Vector wp;
    math::Vector act;
    double score = -std::numeric_limits<double>::infinity();
  };

  constexpr std::size_t kSubPop = 18;
  constexpr std::size_t kElites = 5;
  std::vector<SubCand> pop(kSubPop);

  math::Vector best_wp = final_goal;
  math::Vector best_wp_act = best.first_action;
  double best_wp_score = direct_total;

  const std::size_t concept_slots = std::min<std::size_t>(kSubPop / 2, concepts_.size());
  for (int iter = 0; iter < 3; ++iter) {
    for (std::size_t c = 0; c < kSubPop; ++c) {
      math::Vector wp(cfg_.obs_dim, 0.0);
      if (iter == 0 && c < concept_slots) {
        const std::size_t stride = std::max<std::size_t>(1, concepts_.size() / concept_slots);
        const std::size_t c_idx = concepts_.size() - 1 - ((c * stride) % concepts_.size());
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          wp[d] = std::clamp(concepts_[c_idx].obs_centroid[d], subgoal_min[d], subgoal_max[d]);
        }
      } else {
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          const double span = subgoal_max[d] - subgoal_min[d];
          if (span <= 1e-9) {
            wp[d] = subgoal_min[d];
          } else {
            const double val = (iter == 0) ? sub_rng.uniform(subgoal_min[d], subgoal_max[d])
                                           : sub_rng.normal(sub_mean[d], sub_std[d]);
            wp[d] = std::clamp(val, subgoal_min[d], subgoal_max[d]);
          }
        }
      }
      pop[c].wp = std::move(wp);
      pop[c].score = eval_subgoal(pop[c].wp, 40, 7, 3, pop[c].act);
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

  // Final high-precision action polish on the autonomously discovered subgoal vs direct baseline
  math::Vector polish_act;
  const double polish_score = eval_subgoal(best_wp, 72, 10, 4, polish_act);
  if (polish_score > direct_total) {
    best.imagined_total_score = polish_score;
    best.chosen_subgoal = best_wp;
    best.first_action = polish_act;
    best.subgoal_used = true;
  }

  // Store autonomously invented subgoal in WorkingMemory + VSA symbolic binding
  math::Vector wm_sub(cfg_.wm_dim, 0.0), wm_fin(cfg_.wm_dim, 0.0);
  const std::size_t n_copy = std::min(cfg_.wm_dim, cfg_.obs_dim);
  for (std::size_t i = 0; i < n_copy; ++i) {
    wm_sub[i] = best.chosen_subgoal[i];
    wm_fin[i] = final_goal[i];
  }
  working_memory_.write_slot(0, wm_sub, 1.0, 1.7, ++step_count_);
  if (cfg_.wm_slots > 1) {
    working_memory_.write_slot(1, wm_fin, 1.0, 1.3, step_count_);
  }
  const math::Vector sub_vsa = project_vector_to_vsa(best.chosen_subgoal);
  const math::Vector bound = vsa_.bind(vsa_.symbol("AUTO_SUBGOAL"), vsa_.permute(sub_vsa, 1));
  math::axpy(1.0, bound.span(), vsa_kb_.span());
  has_vsa_kb_ = true;

  return best;
}

}  // namespace redqueen::engine
