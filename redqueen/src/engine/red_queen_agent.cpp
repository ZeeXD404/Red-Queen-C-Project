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

std::array<double, 3> solve_3x3(std::array<std::array<double, 3>, 3> A, std::array<double, 3> b) {
  for (std::size_t i = 0; i < 3; ++i) {
    std::size_t piv = i;
    double best = std::abs(A[i][i]);
    for (std::size_t r = i + 1; r < 3; ++r) {
      if (std::abs(A[r][i]) > best) {
        best = std::abs(A[r][i]);
        piv = r;
      }
    }
    std::swap(A[i], A[piv]);
    std::swap(b[i], b[piv]);
    if (std::abs(A[i][i]) < 1e-14) {
      continue;
    }
    for (std::size_t r = i + 1; r < 3; ++r) {
      const double f = A[r][i] / A[i][i];
      for (std::size_t c = i; c < 3; ++c) {
        A[r][c] -= f * A[i][c];
      }
      b[r] -= f * b[i];
    }
  }
  std::array<double, 3> x{0.0, 0.0, 0.0};
  for (int i = 2; i >= 0; --i) {
    const std::size_t idx = static_cast<std::size_t>(i);
    double sum = b[idx];
    for (std::size_t c = idx + 1; c < 3; ++c) {
      sum -= A[idx][c] * x[c];
    }
    x[idx] = (std::abs(A[idx][idx]) > 1e-14) ? (sum / A[idx][idx]) : 0.0;
  }
  return x;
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
  if (kind == HypothesisKind::HarmonicLaw) {
    return harmonic_offset + harmonic_cos * std::cos(harmonic_omega * x) +
           harmonic_sin * std::sin(harmonic_omega * x);
  }
  return 0.0;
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
      prev_meta_feat_(8, 0.0) {}

void RedQueenAgent::reset_temporal_state() {
  cfc_core_.reset_state();
  eprop_core_.reset_state();
  world_model_.reset_state();
  controller_.reset_traces();
  has_prev_meta_ = false;
  has_prev_concept_ = false;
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
  const std::size_t N = hyp_xs_.size();
  const reasoning::PolynomialHypothesis poly =
      math_proc_.discover_polynomial_law(hyp_xs_, hyp_ys_, 3, 1e-6);

  // Also test harmonic wave hypotheses H(w): y = c0 + c1*cos(w*x) + c2*sin(w*x)
  auto fit_harmonic = [&](double w, double& out_c0, double& out_c1, double& out_c2,
                          double& out_mse, double& out_bic) {
    std::array<std::array<double, 3>, 3> XtX{};
    std::array<double, 3> Xty{0.0, 0.0, 0.0};
    for (std::size_t i = 0; i < N; ++i) {
      const double phi[3] = {1.0, std::cos(w * hyp_xs_[i]), std::sin(w * hyp_xs_[i])};
      for (std::size_t r = 0; r < 3; ++r) {
        Xty[r] += phi[r] * hyp_ys_[i];
        for (std::size_t c = 0; c < 3; ++c) {
          XtX[r][c] += phi[r] * phi[c];
        }
      }
    }
    for (std::size_t r = 0; r < 3; ++r) XtX[r][r] += 1e-7;
    const auto coef = solve_3x3(XtX, Xty);
    out_c0 = coef[0];
    out_c1 = coef[1];
    out_c2 = coef[2];
    double sse = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const double pred = out_c0 + out_c1 * std::cos(w * hyp_xs_[i]) +
                          out_c2 * std::sin(w * hyp_xs_[i]);
      const double err = pred - hyp_ys_[i];
      sse += err * err;
    }
    out_mse = sse / static_cast<double>(N);
    out_bic = static_cast<double>(N) * std::log(std::max(out_mse, 1e-12)) +
              4.0 * std::log(static_cast<double>(N));
  };

  double best_w = 1.0, best_c0 = 0.0, best_c1 = 0.0, best_c2 = 0.0;
  double best_h_mse = std::numeric_limits<double>::infinity();
  double best_h_bic = std::numeric_limits<double>::infinity();
  const double coarse_ws[] = {0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5};
  for (double w : coarse_ws) {
    double c0, c1, c2, mse, bic;
    fit_harmonic(w, c0, c1, c2, mse, bic);
    if (bic < best_h_bic) {
      best_h_bic = bic;
      best_h_mse = mse;
      best_w = w;
      best_c0 = c0;
      best_c1 = c1;
      best_c2 = c2;
    }
  }
  const double center_w = best_w;
  for (int dw = -4; dw <= 4; ++dw) {
    const double w = std::max(0.2, center_w + 0.04 * static_cast<double>(dw));
    double c0, c1, c2, mse, bic;
    fit_harmonic(w, c0, c1, c2, mse, bic);
    if (bic < best_h_bic) {
      best_h_bic = bic;
      best_h_mse = mse;
      best_w = w;
      best_c0 = c0;
      best_c1 = c1;
      best_c2 = c2;
    }
  }

  if (best_h_bic + 1e-3 < poly.bic) {
    active_hyp_.kind = HypothesisKind::HarmonicLaw;
    active_hyp_.harmonic_omega = best_w;
    active_hyp_.harmonic_offset = best_c0;
    active_hyp_.harmonic_cos = best_c1;
    active_hyp_.harmonic_sin = best_c2;
    active_hyp_.bic = best_h_bic;
    active_hyp_.rolling_mse = best_h_mse;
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
    eprop_core_.step_and_learn(observation, target, true, eff_lr * 0.2, eff_lr * 0.4);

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
  const bool has_target = !input.target.empty();
  if (has_target && input.target.size() != cfg_.target_dim) {
    throw std::invalid_argument("RedQueenAgent::deliberate_step target dimension mismatch");
  }

  core::Stopwatch sw;
  ++step_count_;
  sim_time_sec_ += std::max(input.dt, 1e-6);

  DeliberationResult out;

  // 1) Continuous-time latent dynamics + spiking eligibility + predictive coding prior
  math::Vector latent_state(cfg_.latent_dim, 0.0);
  cfc_core_.step(input.observation, input.dt, latent_state);

  math::Vector spike_pred(cfg_.target_dim, 0.0);
  eprop_core_.step(input.observation, spike_pred);

  math::Vector pc_pred(cfg_.target_dim, 0.0);
  pc_net_.predict(input.observation, pc_pred);

  // 2) Probe Hippocampal DAM familiarity & emergent Concept Inventory
  math::Vector dam_key, dam_val(cfg_.target_dim, 0.0);
  double dam_energy = 0.0, dam_cos = 0.0;
  const bool dam_hit =
      cls_.hippocampus().recall_full(input.observation, dam_key, dam_val, dam_energy, dam_cos);
  out.dam_familiarity = dam_hit ? (std::clamp(dam_cos, 0.0, 1.0) * std::clamp(dam_cos, 0.0, 1.0)) : 0.0;

  // Epistemic uncertainty from CfC-RSSM World Model prior/posterior KL
  if (input.prev_action.size() == cfg_.action_dim) {
    world_model_.observe(input.prev_action, input.observation, input.dt);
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
  math::Vector initial_pred = pc_pred;
  if (input.has_scalar_probe && active_hyp_.kind != HypothesisKind::NeuralPredictive) {
    out.scalar_prediction = active_hyp_.eval_scalar(input.scalar_probe);
    initial_pred[0] = out.scalar_prediction;
  } else {
    out.scalar_prediction = pc_pred[0];
  }

  math::Vector err(cfg_.target_dim, 0.0);
  double pre_mse = 0.0;
  if (has_target) {
    math::sub(input.target.span(), initial_pred.span(), err.span());
    pre_mse = math::mse_loss(initial_pred.span(), input.target.span());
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
  if (input.has_scalar_probe && has_target) {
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
        // Drop stale pre-shift observations, retain only the 2 recent post-shift anomalies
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
    if (hyp_xs_.size() > 48) {
      hyp_xs_.erase(hyp_xs_.begin());
      hyp_ys_.erase(hyp_ys_.begin());
    }
  }

  // 6) Metacognitive Strategy Selection via PBWM Controller (actions 0..3)
  math::Vector meta_feat(8, 0.0);
  meta_feat[0] = 1.0;
  meta_feat[1] = out.dam_familiarity;
  meta_feat[2] = out.concept_similarity;
  meta_feat[3] = std::tanh(out.epistemic_uncertainty);
  meta_feat[4] = std::tanh(out.base_cycle.state.free_energy);
  meta_feat[5] = std::tanh(out.base_cycle.eval.surprise_spike);
  meta_feat[6] = (out.base_cycle.eval.anomaly_detected || out.hypothesis_falsified) ? 1.0 : 0.0;
  meta_feat[7] = (!input.goal_obs.empty() || input.has_scalar_probe) ? 1.0 : 0.0;

  std::size_t strat_idx = 1;
  if (input.force_strategy) {
    strat_idx = static_cast<std::size_t>(input.forced_strategy);
  } else {
    strat_idx = controller_.select_epsilon_greedy_subset(meta_feat, 4, input.meta_exploration);
  }
  out.chosen_strategy = static_cast<CognitiveStrategy>(strat_idx);

  // 7) Execute chosen cognitive strategy
  double strategy_cost = 0.25;
  math::Vector final_pred = initial_pred;
  double post_mse = pre_mse;

  if (out.chosen_strategy == CognitiveStrategy::FastAssociativeRecall) {
    strategy_cost = 0.05;
    out.used_fast_recall = true;
    if (dam_hit) {
      final_pred = dam_val;
    } else if (out.has_active_concept && has_target) {
      final_pred = concepts_[out.active_concept_id].expected_target;
    }
    if (has_target) {
      post_mse = math::mse_loss(final_pred.span(), input.target.span());
    }
  } else if (out.chosen_strategy == CognitiveStrategy::PredictiveInference) {
    strategy_cost = 0.25;
    working_memory_.decay_step(0.01);
    if (has_target && input.enable_plasticity && out.base_cycle.plasticity.learning_rate > 0.0) {
      const double eff_lr = out.base_cycle.plasticity.learning_rate;
      pc_net_.learn_step(input.observation, input.target, eff_lr);
      eprop_core_.step_and_learn(input.observation, input.target, true, eff_lr * 0.2, eff_lr * 0.4);
      cls_.learn_experience(input.observation, input.target, eff_lr,
                            out.base_cycle.eval.anomaly_detected ? 4 : 2, step_count_);
      pc_net_.predict(input.observation, final_pred);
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
    if (has_target && input.enable_plasticity && out.base_cycle.plasticity.learning_rate > 0.0) {
      const double eff_lr = out.base_cycle.plasticity.learning_rate;
      pc_net_.learn_step(input.observation, input.target, eff_lr);
      cls_.learn_experience(input.observation, input.target, eff_lr, 2, step_count_);
      pc_net_.predict(input.observation, final_pred);
      post_mse = math::mse_loss(final_pred.span(), input.target.span());
    }
  } else {
    // CognitiveStrategy::HypothesisRevision
    strategy_cost = 0.60;
    out.used_math_discovery = true;
    const std::size_t min_pts = collecting_post_falsification_ ? 12 : 14;
    const bool needs_revision =
        (active_hyp_.kind == HypothesisKind::NeuralPredictive) || out.hypothesis_falsified;
    if (input.has_scalar_probe && needs_revision && hyp_xs_.size() >= min_pts) {
      revise_hypothesis_bic();
      out.hypothesis_revised = true;
      collecting_post_falsification_ = false;
      if (out.has_active_concept) {
        const std::string hyp_name =
            (active_hyp_.kind == HypothesisKind::HarmonicLaw)
                ? "HYP_HARMONIC"
                : ("HYP_POLY_" + std::to_string(active_hyp_.poly.degree));
        const math::Vector tr = vsa_.encode_relation(concepts_[out.active_concept_id].symbol_name,
                                                     "REVISED_TO", hyp_name);
        math::axpy(1.0, tr.span(), vsa_kb_.span());
        has_vsa_kb_ = true;
        out.used_vsa_binding = true;
      }
      if (has_target) {
        final_pred[0] = active_hyp_.eval_scalar(input.scalar_probe);
      }
    }
    if (has_target && input.enable_plasticity && out.base_cycle.plasticity.learning_rate > 0.0) {
      const double eff_lr = out.base_cycle.plasticity.learning_rate * 1.4;
      pc_net_.learn_step(input.observation, input.target, eff_lr);
      cls_.learn_experience(input.observation, input.target, eff_lr, 4, step_count_);
    }
    if (has_target) {
      post_mse = math::mse_loss(final_pred.span(), input.target.span());
    }
  }

  // Ensure hypothesis discovery still runs autonomously if NeuralPredictive accumulated >=12 post-shift samples
  if (input.has_scalar_probe && active_hyp_.kind == HypothesisKind::NeuralPredictive &&
      hyp_xs_.size() >= (collecting_post_falsification_ ? 12 : 14) && !out.hypothesis_revised) {
    revise_hypothesis_bic();
    out.hypothesis_revised = true;
    out.used_math_discovery = true;
    collecting_post_falsification_ = false;
  }

  out.active_hypothesis_kind = active_hyp_.kind;
  out.hypothesis_degree = (active_hyp_.kind == HypothesisKind::PolynomialLaw) ? active_hyp_.poly.degree : 0;
  out.output_prediction = final_pred;
  out.base_cycle.post_update_mse = post_mse;

  // Post-prediction concept outcome update (strictly causal: only after prediction & error computed,
  // and not on read-only FastAssociativeRecall steps)
  if (has_target && input.enable_plasticity && out.has_active_concept &&
      out.chosen_strategy != CognitiveStrategy::FastAssociativeRecall &&
      out.active_concept_id < concepts_.size()) {
    ConceptPrototype& cp = concepts_[out.active_concept_id];
    const double alpha = std::clamp(1.0 / static_cast<double>(std::max<std::size_t>(1, cp.activation_count)),
                                    0.05, 0.25);
    for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
      cp.expected_target[d] += alpha * (input.target[d] - cp.expected_target[d]);
    }
  }

  // 8) Metacognitive utility feedback to Basal-Ganglia PBWM controller (contextual immediate utility)
  const double acc_score =
      has_target ? std::exp(-3.5 * post_mse) : (1.0 - std::tanh(out.epistemic_uncertainty));
  const double utility = acc_score - input.compute_cost_weight * strategy_cost;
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

}  // namespace redqueen::engine
