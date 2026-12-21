#include "redqueen/control/cognitive_controller.hpp"

#include "redqueen/math/activations.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace redqueen::control {

SelfEvaluator::SelfEvaluator(double ema_alpha, double anomaly_z_threshold)
    : ema_alpha_(ema_alpha), anomaly_z_threshold_(anomaly_z_threshold) {}

void SelfEvaluator::reset() {
  running_mean_err_ = 0.0;
  running_var_err_ = 1e-4;
  count_ = 0;
}

arch::EvaluationReport SelfEvaluator::evaluate(const arch::CognitiveState& state) {
  arch::EvaluationReport report;
  const double err_norm = math::l2_norm(state.error.span());
  if (count_ == 0) {
    running_mean_err_ = err_norm;
    running_var_err_ = 1e-4;
  } else {
    const double diff = err_norm - running_mean_err_;
    running_mean_err_ = (1.0 - ema_alpha_) * running_mean_err_ + ema_alpha_ * err_norm;
    running_var_err_ =
        (1.0 - ema_alpha_) * running_var_err_ + ema_alpha_ * diff * diff;
  }
  ++count_;

  const double std_err = std::sqrt(std::max(running_var_err_, 1e-6));
  const double z = (count_ > 3) ? ((err_norm - running_mean_err_) / std_err) : 0.0;

  report.mean_prediction_error = running_mean_err_;
  report.calibration_error = std::abs(err_norm - running_mean_err_);
  report.surprise_spike = std::max(0.0, z);
  report.anomaly_detected = (z > anomaly_z_threshold_) || !state.is_valid();
  return report;
}

arch::PlasticitySignal SelfEvaluator::suggest_plasticity(const arch::EvaluationReport& report,
                                                           double base_lr) const noexcept {
  arch::PlasticitySignal sig;
  const double boost = report.anomaly_detected ? 2.0 : (1.0 + 0.25 * std::min(report.surprise_spike, 3.0));
  sig.learning_rate = base_lr * boost;
  sig.neuromodulator_delta = report.surprise_spike;
  sig.weight_decay = 1e-4;
  sig.consolidate_enabled = !report.anomaly_detected;
  return sig;
}

PbwmController::PbwmController(const ControllerConfig& cfg) : cfg_(cfg), rng_(cfg.seed) {
  W_hid_actor_ = math::Matrix::xavier_normal(cfg_.hidden_dim, cfg_.state_feature_dim, rng_);
  b_hid_actor_ = math::Vector(cfg_.hidden_dim, 0.0);
  W_hid_critic_ = math::Matrix::xavier_normal(cfg_.hidden_dim, cfg_.state_feature_dim, rng_);
  b_hid_critic_ = math::Vector(cfg_.hidden_dim, 0.0);

  W_actor_ = math::Matrix::xavier_normal(cfg_.num_actions, cfg_.hidden_dim, rng_);
  b_actor_ = math::Vector(cfg_.num_actions, 0.0);
  w_critic_ = math::Vector(cfg_.hidden_dim, 0.0);

  e_hid_actor_ = math::Matrix(cfg_.hidden_dim, cfg_.state_feature_dim, 0.0);
  e_bhid_actor_ = math::Vector(cfg_.hidden_dim, 0.0);
  e_hid_critic_ = math::Matrix(cfg_.hidden_dim, cfg_.state_feature_dim, 0.0);
  e_bhid_critic_ = math::Vector(cfg_.hidden_dim, 0.0);
  e_actor_ = math::Matrix(cfg_.num_actions, cfg_.hidden_dim, 0.0);
  e_critic_ = math::Vector(cfg_.hidden_dim, 0.0);
}

void PbwmController::reset_traces() {
  e_hid_actor_.zero();
  e_bhid_actor_.zero();
  e_hid_critic_.zero();
  e_bhid_critic_.zero();
  e_actor_.zero();
  e_critic_.zero();
}

void PbwmController::forward_actor_hidden(const math::Vector& features, math::Vector& out_h,
                                          math::Vector& out_hp) const {
  math::Vector z(cfg_.hidden_dim);
  math::gemv(1.0, W_hid_actor_, features.span(), 0.0, z.span());
  math::add(z.span(), b_hid_actor_.span(), z.span());
  out_h = math::Vector(cfg_.hidden_dim);
  out_hp = math::Vector(cfg_.hidden_dim);
  math::apply_activation(z.span(), out_h.span(), math::ActivationKind::Tanh);
  math::apply_activation_deriv(z.span(), out_hp.span(), math::ActivationKind::Tanh);
}

void PbwmController::forward_critic_hidden(const math::Vector& features, math::Vector& out_h,
                                           math::Vector& out_hp) const {
  math::Vector z(cfg_.hidden_dim);
  math::gemv(1.0, W_hid_critic_, features.span(), 0.0, z.span());
  math::add(z.span(), b_hid_critic_.span(), z.span());
  out_h = math::Vector(cfg_.hidden_dim);
  out_hp = math::Vector(cfg_.hidden_dim);
  math::apply_activation(z.span(), out_h.span(), math::ActivationKind::Tanh);
  math::apply_activation_deriv(z.span(), out_hp.span(), math::ActivationKind::Tanh);
}

math::Vector PbwmController::extract_cognitive_features(const arch::CognitiveState& state,
                                                        const arch::EvaluationReport& eval) const {
  math::Vector f(cfg_.state_feature_dim, 0.0);
  if (cfg_.state_feature_dim >= 6) {
    f[0] = 1.0;
    f[1] = std::tanh(state.free_energy);
    f[2] = std::tanh(eval.mean_prediction_error);
    f[3] = std::tanh(eval.surprise_spike);
    f[4] = eval.anomaly_detected ? 1.0 : 0.0;
    f[5] = std::tanh(math::l2_norm(state.latent.span()));
  }
  return f;
}

std::size_t PbwmController::select_from_features(const math::Vector& features, bool explore) {
  if (features.size() != cfg_.state_feature_dim) {
    throw std::invalid_argument("PbwmController::select_from_features dimension mismatch");
  }
  math::Vector h, hp;
  forward_actor_hidden(features, h, hp);

  math::Vector logits(cfg_.num_actions);
  math::gemv(1.0, W_actor_, h.span(), 0.0, logits.span());
  math::add(logits.span(), b_actor_.span(), logits.span());

  if (!explore) {
    std::size_t best = 0;
    for (std::size_t a = 1; a < cfg_.num_actions; ++a) {
      if (logits[a] > logits[best]) best = a;
    }
    return best;
  }

  // Softmax + 6% uniform exploration floor to prevent premature action collapse
  if (rng_.uniform01() < 0.06) {
    return static_cast<std::size_t>(rng_.next_u64() % cfg_.num_actions);
  }

  for (std::size_t a = 0; a < cfg_.num_actions; ++a) {
    logits[a] /= std::max(cfg_.temperature, 1e-3);
  }
  math::Vector probs(cfg_.num_actions);
  math::stable_softmax(logits.span(), probs.span());

  const double u = rng_.uniform01();
  double cdf = 0.0;
  for (std::size_t a = 0; a < cfg_.num_actions; ++a) {
    cdf += probs[a];
    if (u <= cdf) {
      return a;
    }
  }
  return cfg_.num_actions - 1;
}

arch::ControlAction PbwmController::select_action(const arch::CognitiveState& state,
                                                  const arch::EvaluationReport& eval) {
  const math::Vector feat = extract_cognitive_features(state, eval);
  const std::size_t a = select_from_features(feat, true);
  return static_cast<arch::ControlAction>(a % 7);
}

double PbwmController::learn_td(const math::Vector& prev_features, std::size_t prev_action,
                                double reward, const math::Vector& next_features, bool terminal) {
  if (prev_features.size() != cfg_.state_feature_dim ||
      next_features.size() != cfg_.state_feature_dim || prev_action >= cfg_.num_actions) {
    throw std::invalid_argument("PbwmController::learn_td invalid dimensions or action");
  }

  math::Vector ha, hpa, hc, hpc, hc_next, hpc_next;
  forward_actor_hidden(prev_features, ha, hpa);
  forward_critic_hidden(prev_features, hc, hpc);
  if (!terminal) {
    forward_critic_hidden(next_features, hc_next, hpc_next);
  }

  const double v_curr = math::dot(w_critic_.span(), hc.span()) + b_critic_;
  const double v_next = terminal ? 0.0 : (math::dot(w_critic_.span(), hc_next.span()) + b_critic_);
  const double delta = std::clamp(reward + cfg_.gamma * v_next - v_curr, -5.0, 5.0);
  last_td_error_ = delta;

  const double gl = cfg_.gamma * cfg_.trace_lambda;

  // Actor probabilities
  math::Vector logits(cfg_.num_actions), probs(cfg_.num_actions);
  math::gemv(1.0, W_actor_, ha.span(), 0.0, logits.span());
  math::add(logits.span(), b_actor_.span(), logits.span());
  for (std::size_t a = 0; a < cfg_.num_actions; ++a) {
    logits[a] /= std::max(cfg_.temperature, 1e-3);
  }
  math::stable_softmax(logits.span(), probs.span());

  math::Vector adv_vec(cfg_.num_actions);
  for (std::size_t a = 0; a < cfg_.num_actions; ++a) {
    const double indicator = (a == prev_action) ? 1.0 : 0.0;
    adv_vec[a] = (indicator - probs[a]);
  }

  // Hidden gradients for Actor and Critic independently
  math::Vector d_hid_actor(cfg_.hidden_dim, 0.0), d_hid_critic(cfg_.hidden_dim, 0.0);
  math::gemv_t(1.0, W_actor_, adv_vec.span(), 0.0, d_hid_actor.span());
  math::hadamard(d_hid_actor.span(), hpa.span(), d_hid_actor.span());
  math::hadamard(w_critic_.span(), hpc.span(), d_hid_critic.span());

  // Update Critic head & hidden
  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    e_critic_[j] = gl * e_critic_[j] + hc[j];
    w_critic_[j] = std::clamp(w_critic_[j] + cfg_.lr_critic * delta * e_critic_[j], -8.0, 8.0);
    e_bhid_critic_[j] = gl * e_bhid_critic_[j] + d_hid_critic[j];
    b_hid_critic_[j] = std::clamp(b_hid_critic_[j] + cfg_.lr_critic * delta * e_bhid_critic_[j], -6.0, 6.0);
    double* ec_row = e_hid_critic_.row_ptr(j);
    double* wc_row = W_hid_critic_.row_ptr(j);
    for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
      ec_row[i] = gl * ec_row[i] + d_hid_critic[j] * prev_features[i];
      wc_row[i] = std::clamp(wc_row[i] + cfg_.lr_critic * delta * ec_row[i], -6.0, 6.0);
    }
  }
  b_critic_ = std::clamp(b_critic_ + cfg_.lr_critic * delta, -8.0, 8.0);

  // Update Actor head & hidden
  for (std::size_t a = 0; a < cfg_.num_actions; ++a) {
    double* e_row = e_actor_.row_ptr(a);
    double* w_row = W_actor_.row_ptr(a);
    for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
      e_row[j] = gl * e_row[j] + adv_vec[a] * ha[j];
      w_row[j] = std::clamp(w_row[j] * (1.0 - 1e-5) + cfg_.lr_actor * delta * e_row[j], -8.0, 8.0);
    }
    b_actor_[a] = std::clamp(b_actor_[a] * (1.0 - 1e-5) + cfg_.lr_actor * delta * adv_vec[a], -8.0, 8.0);
  }

  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    e_bhid_actor_[j] = gl * e_bhid_actor_[j] + d_hid_actor[j];
    b_hid_actor_[j] = std::clamp(b_hid_actor_[j] * (1.0 - 1e-5) + cfg_.lr_actor * delta * e_bhid_actor_[j], -6.0, 6.0);
    double* ea_row = e_hid_actor_.row_ptr(j);
    double* wa_row = W_hid_actor_.row_ptr(j);
    for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
      ea_row[i] = gl * ea_row[i] + d_hid_actor[j] * prev_features[i];
      wa_row[i] = std::clamp(wa_row[i] * (1.0 - 1e-5) + cfg_.lr_actor * delta * ea_row[i], -6.0, 6.0);
    }
  }

  return delta;
}

std::size_t PbwmController::select_epsilon_greedy(const math::Vector& features, double epsilon) {
  if (features.size() != cfg_.state_feature_dim) {
    throw std::invalid_argument("PbwmController::select_epsilon_greedy dimension mismatch");
  }
  if (epsilon > 0.0 && rng_.uniform01() < epsilon) {
    return static_cast<std::size_t>(rng_.next_u64() % cfg_.num_actions);
  }
  return select_from_features(features, false);
}

std::size_t PbwmController::select_epsilon_greedy_subset(const math::Vector& features,
                                                        std::size_t active_actions,
                                                        double epsilon) {
  if (features.size() != cfg_.state_feature_dim || active_actions == 0 ||
      active_actions > cfg_.num_actions) {
    throw std::invalid_argument("PbwmController::select_epsilon_greedy_subset invalid args");
  }
  if (epsilon > 0.0 && rng_.uniform01() < epsilon) {
    return static_cast<std::size_t>(rng_.next_u64() % active_actions);
  }
  math::Vector h, hp;
  forward_actor_hidden(features, h, hp);
  math::Vector logits(cfg_.num_actions);
  math::gemv(1.0, W_actor_, h.span(), 0.0, logits.span());
  math::add(logits.span(), b_actor_.span(), logits.span());
  std::size_t best = 0;
  for (std::size_t a = 1; a < active_actions; ++a) {
    if (logits[a] > logits[best]) best = a;
  }
  return best;
}

double PbwmController::learn_q_td(const math::Vector& prev_features, std::size_t prev_action,
                                  double reward, const math::Vector& next_features, bool terminal) {
  if (prev_features.size() != cfg_.state_feature_dim ||
      next_features.size() != cfg_.state_feature_dim || prev_action >= cfg_.num_actions) {
    throw std::invalid_argument("PbwmController::learn_q_td invalid dimensions or action");
  }

  math::Vector h, hp, h_next, hp_next;
  forward_actor_hidden(prev_features, h, hp);

  math::Vector q_curr(cfg_.num_actions);
  math::gemv(1.0, W_actor_, h.span(), 0.0, q_curr.span());
  math::add(q_curr.span(), b_actor_.span(), q_curr.span());

  double max_q_next = 0.0;
  if (!terminal) {
    forward_actor_hidden(next_features, h_next, hp_next);
    math::Vector q_next(cfg_.num_actions);
    math::gemv(1.0, W_actor_, h_next.span(), 0.0, q_next.span());
    math::add(q_next.span(), b_actor_.span(), q_next.span());
    max_q_next = q_next[0];
    for (std::size_t a = 1; a < cfg_.num_actions; ++a) {
      if (q_next[a] > max_q_next) max_q_next = q_next[a];
    }
  }

  const double target = reward + (terminal ? 0.0 : cfg_.gamma * max_q_next);
  const double delta = std::clamp(target - q_curr[prev_action], -5.0, 5.0);
  last_td_error_ = delta;

  // Backpropagate TD error for chosen action only
  math::Vector d_hid(cfg_.hidden_dim, 0.0);
  const double* w_act_row = W_actor_.row_ptr(prev_action);
  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    d_hid[j] = w_act_row[j] * hp[j];
  }

  double* mut_act_row = W_actor_.row_ptr(prev_action);
  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    mut_act_row[j] = std::clamp(mut_act_row[j] + cfg_.lr_actor * delta * h[j], -8.0, 8.0);
  }
  b_actor_[prev_action] = std::clamp(b_actor_[prev_action] + cfg_.lr_actor * delta, -8.0, 8.0);

  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    b_hid_actor_[j] = std::clamp(b_hid_actor_[j] + cfg_.lr_actor * delta * d_hid[j], -6.0, 6.0);
    double* wa_row = W_hid_actor_.row_ptr(j);
    for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
      wa_row[i] = std::clamp(wa_row[i] + cfg_.lr_actor * delta * d_hid[j] * prev_features[i], -6.0, 6.0);
    }
  }

  return delta;
}

}  // namespace redqueen::control
