#include "redqueen/engine/red_queen_agent.hpp"

#include "redqueen/core/profiler.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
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
  c.seed = cfg.seed + 5;
  return c;
}

}  // namespace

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
      vsa_kb_(cfg.vsa_dim, 0.0) {}

void RedQueenAgent::reset_temporal_state() {
  cfc_core_.reset_state();
  eprop_core_.reset_state();
  world_model_.reset_state();
  controller_.reset_traces();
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

    // Store high-surprise / novel patterns into Hippocampal DAM & replay through neocortical CLS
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

}  // namespace redqueen::engine
