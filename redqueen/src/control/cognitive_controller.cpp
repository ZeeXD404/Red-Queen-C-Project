#include "redqueen/control/cognitive_controller.hpp"

#include "redqueen/math/activations.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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

// =========================================================================
// AdaptiveRepresentation Implementation (Priority 2)
// =========================================================================
AdaptiveRepresentation::AdaptiveRepresentation(const AdaptiveRepConfig& cfg)
    : cfg_(cfg), rng_(cfg.seed) {
  if (cfg_.raw_dim == 0 || cfg_.max_dim == 0 || cfg_.min_dim == 0 ||
      cfg_.init_dim < cfg_.min_dim || cfg_.init_dim > cfg_.max_dim) {
    throw std::invalid_argument("AdaptiveRepresentation: invalid configuration dimensions");
  }
  active_dim_ = cfg_.init_dim;
  raw_mean_ = math::Vector(cfg_.raw_dim, 0.0);
  raw_var_ = math::Vector(cfg_.raw_dim, 1.0);
  W_enc_ = math::Matrix::xavier_normal(cfg_.max_dim, cfg_.raw_dim, rng_);
  b_enc_ = math::Vector(cfg_.max_dim, 0.0);
  W_dec_ = math::Matrix::xavier_normal(cfg_.raw_dim, cfg_.max_dim, rng_);
  unit_var_ema_ = math::Vector(cfg_.max_dim, 0.05);
  unit_age_.assign(cfg_.max_dim, 0);
  prev_z_ = math::Vector(cfg_.max_dim, 0.0);
}

math::Vector AdaptiveRepresentation::normalize_raw(const math::Vector& raw_input) const {
  math::Vector norm(cfg_.raw_dim, 0.0);
  for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
    const double s = std::sqrt(std::max(raw_var_[i], 1e-4));
    norm[i] = std::clamp((raw_input[i] - raw_mean_[i]) / s, -5.0, 5.0);
  }
  return norm;
}

math::Vector AdaptiveRepresentation::encode(const math::Vector& raw_input) const {
  if (raw_input.size() != cfg_.raw_dim) {
    throw std::invalid_argument("AdaptiveRepresentation::encode dimension mismatch");
  }
  const math::Vector x_norm = normalize_raw(raw_input);
  math::Vector z(cfg_.max_dim, 0.0);
  for (std::size_t k = 0; k < active_dim_; ++k) {
    const double act = math::dot(W_enc_.row_span(k), x_norm.span()) + b_enc_[k];
    z[k] = std::tanh(act);
  }
  return z;
}

AdaptiveRepresentation::AdaptOutcome AdaptiveRepresentation::adapt(const math::Vector& raw_input,
                                                                    double outcome_td_signal,
                                                                    double lr) {
  if (raw_input.size() != cfg_.raw_dim) {
    throw std::invalid_argument("AdaptiveRepresentation::adapt dimension mismatch");
  }
  // 1) Online input normalization statistics (EMA after first sample)
  if (obs_count_ == 0) {
    for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
      raw_mean_[i] = raw_input[i];
      raw_var_[i] = 1.0;
    }
  } else {
    const double a = std::max(0.02, 1.0 / static_cast<double>(std::min<std::uint64_t>(obs_count_ + 1, 50)));
    for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
      const double diff = raw_input[i] - raw_mean_[i];
      raw_mean_[i] += a * diff;
      raw_var_[i] = (1.0 - a) * raw_var_[i] + a * diff * diff;
    }
  }
  ++obs_count_;
  ++steps_since_struct_;

  const math::Vector x_norm = normalize_raw(raw_input);
  math::Vector z(cfg_.max_dim, 0.0);
  math::Vector zp(cfg_.max_dim, 0.0);
  for (std::size_t k = 0; k < active_dim_; ++k) {
    const double act = math::dot(W_enc_.row_span(k), x_norm.span()) + b_enc_[k];
    const double zk = std::tanh(act);
    z[k] = zk;
    zp[k] = 1.0 - zk * zk;
    unit_var_ema_[k] = 0.94 * unit_var_ema_[k] + 0.06 * (zk * zk);
    ++unit_age_[k];
  }

  // 2) Reconstruct x_norm using ONLY active latent units
  math::Vector x_hat(cfg_.raw_dim, 0.0);
  for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
    double s = 0.0;
    const double* dec_row = W_dec_.row_ptr(i);
    for (std::size_t k = 0; k < active_dim_; ++k) {
      s += dec_row[k] * z[k];
    }
    x_hat[i] = s;
  }

  math::Vector err(cfg_.raw_dim, 0.0);
  math::sub(x_norm.span(), x_hat.span(), err.span());
  const double recon_mse = math::mse_loss(x_hat.span(), x_norm.span());
  recon_err_ema_ = (obs_count_ == 1) ? recon_mse : (0.90 * recon_err_ema_ + 0.10 * recon_mse);

  // Detect TD/outcome aliasing: similar internal z across steps paired with large outcome surprise
  double aliasing = 0.0;
  if (has_prev_z_) {
    double dz_sq = 0.0;
    for (std::size_t k = 0; k < active_dim_; ++k) {
      const double d = z[k] - prev_z_[k];
      dz_sq += d * d;
    }
    const double dz_norm = std::sqrt(dz_sq / static_cast<double>(std::max<std::size_t>(1, active_dim_)));
    aliasing = std::min(3.0, std::abs(outcome_td_signal)) * std::exp(-3.0 * dz_norm);
    aliasing_ema_ = 0.90 * aliasing_ema_ + 0.10 * aliasing;
  }
  prev_z_ = z;
  has_prev_z_ = true;

  // 3) Update Decoder & Encoder via Reconstruction + Sanger Decorrelated Hebbian Plasticity
  const double mod_lr = lr * (1.0 + 0.4 * std::min(2.0, std::abs(outcome_td_signal)));
  math::Vector d_z(active_dim_, 0.0);
  for (std::size_t k = 0; k < active_dim_; ++k) {
    double g = 0.0;
    for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
      g += W_dec_(i, k) * err[i];
      W_dec_(i, k) = std::clamp(W_dec_(i, k) * (1.0 - 1e-4) + mod_lr * err[i] * z[k], -4.0, 4.0);
    }
    d_z[k] = std::clamp(g * zp[k], -3.0, 3.0);
  }

  // Sanger/GHA decorrelation ensures orthogonal feature directions across active units
  // Mature axes anneal plasticity toward an equilibrium floor so controller inputs stabilize
  math::Vector sanger_proj(cfg_.raw_dim, 0.0);
  for (std::size_t k = 0; k < active_dim_; ++k) {
    double* enc_row = W_enc_.row_ptr(k);
    const double unit_plast =
        std::max(0.15, 1.0 / (1.0 + 0.015 * static_cast<double>(unit_age_[k])));
    const double u_lr = mod_lr * unit_plast;
    for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
      sanger_proj[i] += z[k] * enc_row[i];
      const double hebb = z[k] * (x_norm[i] - sanger_proj[i]);
      enc_row[i] = std::clamp(
          enc_row[i] * (1.0 - 1e-4) + u_lr * (d_z[k] * x_norm[i] + 0.15 * hebb), -4.0, 4.0);
    }
    b_enc_[k] = std::clamp(b_enc_[k] + u_lr * d_z[k], -3.0, 3.0);
  }

  AdaptOutcome outcome;
  outcome.recon_error = recon_mse;
  outcome.aliasing_score = aliasing_ema_;

  // 4) Autonomous Dimension Growth when residual or state-aliasing exceeds representation capacity
  if (obs_count_ >= 16 && steps_since_struct_ >= 10 && active_dim_ < cfg_.max_dim &&
      (recon_err_ema_ > cfg_.growth_residual_thresh ||
       aliasing_ema_ > cfg_.growth_residual_thresh * 1.4)) {
    const std::size_t new_idx = active_dim_;
    const double e_norm = math::l2_norm(err.span());
    double* enc_row = W_enc_.row_ptr(new_idx);
    for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
      const double dir = (e_norm > 1e-6) ? (err[i] / e_norm) : 0.0;
      enc_row[i] = std::clamp(0.8 * dir + rng_.normal(0.0, 0.15), -3.0, 3.0);
      W_dec_(i, new_idx) = std::clamp(0.6 * dir + rng_.normal(0.0, 0.1), -3.0, 3.0);
    }
    b_enc_[new_idx] = 0.0;
    unit_var_ema_[new_idx] = 0.15;
    unit_age_[new_idx] = 0;
    ++active_dim_;
    steps_since_struct_ = 0;
    ++growth_events_;

    outcome.grew = true;
    outcome.changed_dim_idx = new_idx;
    // Refresh z[new_idx] immediately with newly spawned feature detector
    const double act = math::dot(W_enc_.row_span(new_idx), x_norm.span()) + b_enc_[new_idx];
    z[new_idx] = std::tanh(act);
  } else if (obs_count_ >= 80 && steps_since_struct_ >= 24 && active_dim_ > cfg_.min_dim) {
    // 5) Prune chronically dormant representation unit
    std::size_t dormant_idx = cfg_.max_dim;
    double lowest_var = cfg_.prune_var_thresh;
    for (std::size_t k = cfg_.min_dim; k < active_dim_; ++k) {
      if (unit_age_[k] >= 60 && unit_var_ema_[k] < lowest_var) {
        lowest_var = unit_var_ema_[k];
        dormant_idx = k;
      }
    }
    if (dormant_idx < active_dim_) {
      const std::size_t last = active_dim_ - 1;
      if (dormant_idx != last) {
        for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
          W_enc_(dormant_idx, i) = W_enc_(last, i);
          W_dec_(i, dormant_idx) = W_dec_(i, last);
        }
        b_enc_[dormant_idx] = b_enc_[last];
        unit_var_ema_[dormant_idx] = unit_var_ema_[last];
        unit_age_[dormant_idx] = unit_age_[last];
        z[dormant_idx] = z[last];
      }
      for (std::size_t i = 0; i < cfg_.raw_dim; ++i) {
        W_enc_(last, i) = 0.0;
        W_dec_(i, last) = 0.0;
      }
      b_enc_[last] = 0.0;
      z[last] = 0.0;
      --active_dim_;
      steps_since_struct_ = 0;
      ++prune_events_;
      outcome.pruned = true;
      outcome.changed_dim_idx = last;
    }
  }

  outcome.latent_rep = std::move(z);
  outcome.active_dim = active_dim_;
  return outcome;
}

void AdaptiveRepresentation::expand_input_channel(std::size_t add_channels) {
  if (add_channels == 0) {
    return;
  }
  const std::size_t old_raw = cfg_.raw_dim;
  const std::size_t new_raw = old_raw + add_channels;
  cfg_.raw_dim = new_raw;

  math::Vector new_mean(new_raw, 0.0);
  math::Vector new_var(new_raw, 1.0);
  for (std::size_t i = 0; i < old_raw; ++i) {
    new_mean[i] = raw_mean_[i];
    new_var[i] = raw_var_[i];
  }
  raw_mean_ = std::move(new_mean);
  raw_var_ = std::move(new_var);

  math::Matrix new_enc(cfg_.max_dim, new_raw, 0.0);
  const double scale = 0.08 / std::sqrt(static_cast<double>(new_raw));
  for (std::size_t k = 0; k < cfg_.max_dim; ++k) {
    for (std::size_t i = 0; i < old_raw; ++i) {
      new_enc(k, i) = W_enc_(k, i);
    }
    for (std::size_t i = old_raw; i < new_raw; ++i) {
      new_enc(k, i) = (k < active_dim_) ? rng_.normal(0.0, scale) : 0.0;
    }
  }
  W_enc_ = std::move(new_enc);

  math::Matrix new_dec(new_raw, cfg_.max_dim, 0.0);
  for (std::size_t i = 0; i < old_raw; ++i) {
    for (std::size_t k = 0; k < cfg_.max_dim; ++k) {
      new_dec(i, k) = W_dec_(i, k);
    }
  }
  for (std::size_t i = old_raw; i < new_raw; ++i) {
    for (std::size_t k = 0; k < active_dim_; ++k) {
      new_dec(i, k) = rng_.normal(0.0, scale);
    }
  }
  W_dec_ = std::move(new_dec);
  ++input_expansions_;
}

// =========================================================================
// DynamicCognitiveGraph Implementation
// =========================================================================
DynamicCognitiveGraph::DynamicCognitiveGraph(const DynamicTopologyConfig& cfg)
    : cfg_(cfg), rng_(cfg.seed) {
  hub_out_adj_.assign(cfg_.num_hubs * cfg_.num_hubs, 0.0);
  for (std::size_t i = 0; i < cfg_.num_hubs; ++i) {
    hub_out_adj_[i * cfg_.num_hubs + i] = 0.15;
  }
  math::Vector neutral(cfg_.num_hubs, 0.25);
  for (std::size_t k = 0; k < cfg_.init_operators; ++k) {
    spawn_operator(neutral, "init");
  }
  // Initial operators are baseline topology, don't count as runtime spawns
  spawn_events_ = 0;
}

math::Vector DynamicCognitiveGraph::forward(const math::Vector& hub_signals) {
  const std::size_t H = cfg_.num_hubs;
  math::Vector out(H, 0.0);
  const std::size_t n_in = std::min(H, hub_signals.size());

  // Direct hub-to-hub weighted routing
  for (std::size_t j = 0; j < H; ++j) {
    double s = 0.0;
    for (std::size_t i = 0; i < n_in; ++i) {
      s += hub_out_adj_[j * H + i] * hub_signals[i];
    }
    out[j] = s;
  }

  // Forward through dynamically spawned nonlinear operators (feedforward ordered by creation)
  for (std::size_t k = 0; k < operators_.size(); ++k) {
    auto& op = operators_[k];
    double z = op.bias;
    for (std::size_t i = 0; i < n_in && i < op.in_weights.size(); ++i) {
      z += op.in_weights[i] * hub_signals[i];
    }
    for (std::size_t p = 0; p < k && (H + p) < op.in_weights.size(); ++p) {
      z += op.in_weights[H + p] * operators_[p].activation;
    }
    op.activation = std::tanh(z);
    op.activity_ema = 0.90 * op.activity_ema + 0.10 * std::abs(op.activation);
    ++op.age;
    for (std::size_t j = 0; j < H && j < op.out_weights.size(); ++j) {
      out[j] += op.out_weights[j] * op.activation;
    }
  }

  for (std::size_t j = 0; j < H; ++j) {
    out[j] = std::tanh(out[j]);
  }
  return out;
}

void DynamicCognitiveGraph::adapt(const math::Vector& hub_signals, double td_delta,
                                  double residual_err, double lr) {
  const std::size_t H = cfg_.num_hubs;
  const std::size_t n_in = std::min(H, hub_signals.size());
  const double mod = std::clamp(td_delta, -2.0, 2.0);
  const double err_drive = std::clamp(residual_err, 0.0, 2.0);

  // Adapt direct hub routing with gentle L2 decay
  for (std::size_t j = 0; j < H; ++j) {
    for (std::size_t i = 0; i < n_in; ++i) {
      double& w = hub_out_adj_[j * H + i];
      w = std::clamp(w * (1.0 - 0.002) + lr * 0.25 * mod * hub_signals[i], -2.0, 2.0);
    }
  }

  // Three-factor local plasticity over emergent operator nodes & directed edges
  for (std::size_t k = 0; k < operators_.size(); ++k) {
    auto& op = operators_[k];
    op.utility_ema = 0.90 * op.utility_ema + 0.10 * (mod * op.activity_ema);
    const double deriv = 1.0 - op.activation * op.activation;
    const double hebb_gate = lr * (mod + 0.12 * err_drive) * deriv;
    for (std::size_t i = 0; i < n_in && i < op.in_weights.size(); ++i) {
      op.in_weights[i] =
          std::clamp(op.in_weights[i] * (1.0 - 0.001) + hebb_gate * hub_signals[i], -2.5, 2.5);
    }
    for (std::size_t p = 0; p < k && (H + p) < op.in_weights.size(); ++p) {
      op.in_weights[H + p] = std::clamp(
          op.in_weights[H + p] * (1.0 - 0.001) + hebb_gate * operators_[p].activation, -2.5, 2.5);
    }
    op.bias = std::clamp(op.bias + lr * 0.2 * mod * deriv, -2.0, 2.0);
    for (std::size_t j = 0; j < H && j < op.out_weights.size(); ++j) {
      op.out_weights[j] =
          std::clamp(op.out_weights[j] * (1.0 - 0.001) + lr * 0.35 * mod * op.activation, -2.0, 2.0);
    }
  }
}

bool DynamicCognitiveGraph::spawn_operator(const math::Vector& hub_signals,
                                           const std::string& reason) {
  if (operators_.size() >= cfg_.max_operators) {
    return false;
  }
  const std::size_t H = cfg_.num_hubs;
  const std::size_t in_dim = H + operators_.size();
  AdaptiveOperatorNode op;
  op.id = next_op_id_++;
  op.in_weights.assign(in_dim, 0.0);
  op.out_weights.assign(H, 0.0);
  const double scale = 0.35 / std::sqrt(static_cast<double>(std::max<std::size_t>(1, in_dim)));
  double sig_norm = 0.0;
  for (std::size_t i = 0; i < std::min(H, hub_signals.size()); ++i) {
    sig_norm += hub_signals[i] * hub_signals[i];
  }
  sig_norm = std::sqrt(sig_norm);
  for (std::size_t i = 0; i < H; ++i) {
    const double dir = (i < hub_signals.size() && sig_norm > 1e-6) ? (hub_signals[i] / sig_norm) : 0.0;
    op.in_weights[i] = std::clamp(0.45 * dir + rng_.normal(0.0, scale), -1.5, 1.5);
    op.out_weights[i] = rng_.normal(0.0, 0.20);
  }
  for (std::size_t p = H; p < in_dim; ++p) {
    op.in_weights[p] = rng_.normal(0.0, scale);
  }
  op.bias = rng_.normal(0.0, 0.05);
  op.activity_ema = 0.20;
  op.utility_ema = 0.0;
  op.age = 0;
  op.origin_reason = reason;
  operators_.push_back(std::move(op));
  ++spawn_events_;
  return true;
}

std::size_t DynamicCognitiveGraph::prune_weak_operators() {
  std::size_t pruned = 0;
  // Prune tiny dead directed edges first
  for (double& w : hub_out_adj_) {
    if (std::abs(w) < cfg_.edge_prune_thresh * 0.5) w = 0.0;
  }
  for (auto& op : operators_) {
    for (double& w : op.in_weights) {
      if (std::abs(w) < cfg_.edge_prune_thresh) w = 0.0;
    }
    for (double& w : op.out_weights) {
      if (std::abs(w) < cfg_.edge_prune_thresh) w = 0.0;
    }
  }
  // Remove dormant low-utility operator nodes while preserving min_operators
  if (operators_.size() <= cfg_.min_operators) {
    return 0;
  }
  for (std::size_t k = 0; k < operators_.size() && operators_.size() > cfg_.min_operators;) {
    const auto& op = operators_[k];
    const bool weak = (op.age >= 40) && (op.activity_ema < 0.04) && (op.utility_ema <= 0.0);
    if (weak) {
      operators_.erase(operators_.begin() + static_cast<std::ptrdiff_t>(k));
      // Resize downstream operators' recurrent parent inputs safely
      for (std::size_t d = k; d < operators_.size(); ++d) {
        const std::size_t rm_idx = cfg_.num_hubs + k;
        if (rm_idx < operators_[d].in_weights.size()) {
          operators_[d].in_weights.erase(operators_[d].in_weights.begin() +
                                         static_cast<std::ptrdiff_t>(rm_idx));
        }
      }
      ++prune_events_;
      ++pruned;
    } else {
      ++k;
    }
  }
  return pruned;
}

std::size_t DynamicCognitiveGraph::active_edge_count() const noexcept {
  std::size_t cnt = 0;
  for (double w : hub_out_adj_) {
    if (std::abs(w) > 1e-6) ++cnt;
  }
  for (const auto& op : operators_) {
    for (double w : op.in_weights) {
      if (std::abs(w) > 1e-6) ++cnt;
    }
    for (double w : op.out_weights) {
      if (std::abs(w) > 1e-6) ++cnt;
    }
  }
  return cnt;
}

double DynamicCognitiveGraph::topology_density() const noexcept {
  std::size_t max_edges = cfg_.num_hubs * cfg_.num_hubs;
  for (std::size_t k = 0; k < operators_.size(); ++k) {
    max_edges += (cfg_.num_hubs + k) + cfg_.num_hubs;
  }
  return (max_edges == 0) ? 0.0
                          : static_cast<double>(active_edge_count()) /
                                static_cast<double>(max_edges);
}

// =========================================================================
// PbwmController Implementation (Priorities 1 & 4)
// =========================================================================
PbwmController::PbwmController(const ControllerConfig& cfg) : cfg_(cfg), rng_(cfg.seed) {
  W_hid_actor_ = math::Matrix::xavier_normal(cfg_.hidden_dim, cfg_.state_feature_dim, rng_);
  b_hid_actor_ = math::Vector(cfg_.hidden_dim, 0.0);
  W_hid_critic_ = math::Matrix::xavier_normal(cfg_.hidden_dim, cfg_.state_feature_dim, rng_);
  b_hid_critic_ = math::Vector(cfg_.hidden_dim, 0.0);

  W_actor_ = math::Matrix::xavier_normal(cfg_.num_actions, cfg_.hidden_dim, rng_);
  b_actor_ = math::Vector(cfg_.num_actions, 0.0);
  {
    math::DeterministicRng cont_rng(cfg_.seed ^ 0x9e3779b97f4a7c15ULL);
    W_cont_actor_ =
        math::Matrix::xavier_normal(cfg_.continuous_gain_dim, cfg_.hidden_dim, cont_rng);
  }
  // Energy-conserving metabolic resting bias (proportional to intrinsic channel cost, zero task hints!)
  b_cont_actor_ = math::Vector(cfg_.continuous_gain_dim, -0.25);
  if (cfg_.use_metabolic_resting_bias && cfg_.continuous_gain_dim >= 6) {
    b_cont_actor_[0] = 0.05;   // low-cost recall channel
    b_cont_actor_[1] = -0.15;  // moderate-cost predictive plasticity
    b_cont_actor_[2] = -1.25;  // high-cost world-model simulation rests low until justified
    b_cont_actor_[3] = -1.15;  // high-cost hypothesis synthesis rests low until justified
    b_cont_actor_[4] = -0.55;  // consolidation replay
    b_cont_actor_[5] = -0.60;  // exploration drive
  }
  w_critic_ = math::Vector(cfg_.hidden_dim, 0.0);

  e_hid_actor_ = math::Matrix(cfg_.hidden_dim, cfg_.state_feature_dim, 0.0);
  e_bhid_actor_ = math::Vector(cfg_.hidden_dim, 0.0);
  e_hid_critic_ = math::Matrix(cfg_.hidden_dim, cfg_.state_feature_dim, 0.0);
  e_bhid_critic_ = math::Vector(cfg_.hidden_dim, 0.0);
  e_actor_ = math::Matrix(cfg_.num_actions, cfg_.hidden_dim, 0.0);
  e_cont_actor_ = math::Matrix(cfg_.continuous_gain_dim, cfg_.hidden_dim, 0.0);
  e_bcont_actor_ = math::Vector(cfg_.continuous_gain_dim, 0.0);
  e_critic_ = math::Vector(cfg_.hidden_dim, 0.0);
  W_direct_cont_ = math::Matrix(cfg_.continuous_gain_dim, cfg_.state_feature_dim, 0.0);
  e_direct_cont_ = math::Matrix(cfg_.continuous_gain_dim, cfg_.state_feature_dim, 0.0);
  W_trans_pred_ = math::Matrix(cfg_.state_feature_dim,
                               cfg_.state_feature_dim + cfg_.continuous_gain_dim, 0.0);

  // Initialize StrategyLibrary with minimal energy-conserving neutral priors (NO task recipes!)
  {
    LearnedStrategy s0;
    s0.id = next_strat_id_++;
    s0.name = "STRAT_" + std::to_string(s0.id);
    s0.gains = math::Vector(cfg_.continuous_gain_dim, 0.18);
    if (cfg_.use_metabolic_resting_bias && cfg_.continuous_gain_dim >= 6) {
      s0.gains[0] = 0.55;
      s0.gains[1] = 0.25;
      s0.gains[2] = 0.10;
      s0.gains[3] = 0.10;
      s0.gains[4] = 0.15;
      s0.gains[5] = 0.10;
    }
    s0.context_centroid = math::Vector(cfg_.state_feature_dim, 0.0);
    strategies_.push_back(std::move(s0));
  }
  {
    LearnedStrategy s1;
    s1.id = next_strat_id_++;
    s1.name = "STRAT_" + std::to_string(s1.id);
    s1.gains = math::Vector(cfg_.continuous_gain_dim, 0.42);
    if (cfg_.use_metabolic_resting_bias && cfg_.continuous_gain_dim >= 6) {
      s1.gains[0] = 0.15;
      s1.gains[1] = 0.60;
      s1.gains[2] = 0.20;
      s1.gains[3] = 0.20;
      s1.gains[4] = 0.35;
      s1.gains[5] = 0.30;
    }
    s1.context_centroid = math::Vector(cfg_.state_feature_dim, 0.0);
    strategies_.push_back(std::move(s1));
  }
}

void PbwmController::reset_traces() {
  e_hid_actor_.zero();
  e_bhid_actor_.zero();
  e_hid_critic_.zero();
  e_bhid_critic_.zero();
  e_actor_.zero();
  e_cont_actor_.zero();
  e_bcont_actor_.zero();
  e_critic_.zero();
  e_direct_cont_.zero();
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

math::Vector PbwmController::compute_continuous_mean(const math::Vector& h,
                                                   const math::Vector& features) const {
  math::Vector raw(cfg_.continuous_gain_dim);
  math::gemv(1.0, W_cont_actor_, h.span(), 0.0, raw.span());
  math::add(raw.span(), b_cont_actor_.span(), raw.span());
  if (features.size() == cfg_.state_feature_dim) {
    math::Vector direct(cfg_.continuous_gain_dim, 0.0);
    math::gemv(1.0, W_direct_cont_, features.span(), 0.0, direct.span());
    math::add(raw.span(), direct.span(), raw.span());
  }
  math::Vector mu(cfg_.continuous_gain_dim);
  for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
    mu[k] = math::sigmoid(raw[k]);
  }
  return mu;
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

  math::Vector d_hid_actor(cfg_.hidden_dim, 0.0), d_hid_critic(cfg_.hidden_dim, 0.0);
  math::gemv_t(1.0, W_actor_, adv_vec.span(), 0.0, d_hid_actor.span());
  math::hadamard(d_hid_actor.span(), hpa.span(), d_hid_actor.span());
  math::hadamard(w_critic_.span(), hpc.span(), d_hid_critic.span());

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

void PbwmController::on_representation_dim_grown(std::size_t new_dim_idx) {
  if (new_dim_idx >= cfg_.state_feature_dim) {
    return;
  }
  const double scale = 0.06 / std::sqrt(static_cast<double>(cfg_.state_feature_dim));
  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    W_hid_actor_(j, new_dim_idx) = rng_.normal(0.0, scale);
    W_hid_critic_(j, new_dim_idx) = rng_.normal(0.0, scale);
    e_hid_actor_(j, new_dim_idx) = 0.0;
    e_hid_critic_(j, new_dim_idx) = 0.0;
  }
  for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
    W_direct_cont_(k, new_dim_idx) = 0.0;
    e_direct_cont_(k, new_dim_idx) = 0.0;
  }
}

ContinuousPolicyDecision PbwmController::select_continuous_strategy(const math::Vector& features,
                                                                      double exploration_std,
                                                                      std::uint64_t step) {
  if (features.size() != cfg_.state_feature_dim) {
    throw std::invalid_argument("PbwmController::select_continuous_strategy dimension mismatch");
  }
  math::Vector ha, hpa, hc, hpc;
  forward_actor_hidden(features, ha, hpa);
  forward_critic_hidden(features, hc, hpc);
  const double v_est = math::dot(w_critic_.span(), hc.span()) + b_critic_;

  const math::Vector mu = compute_continuous_mean(ha, features);
  ContinuousPolicyDecision dec;
  dec.predicted_value = v_est;
  dec.gains = math::Vector(cfg_.continuous_gain_dim, 0.0);

  // Match closest StrategyPrototype in context space via dimension-normalized kernel affinity
  double feat_energy = 0.0;
  for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
    feat_energy += (features[i] * features[i] > 1e-6) ? 1.0 : 0.0;
  }
  const double ctx_scale = std::max(4.0, feat_energy);
  std::size_t best_idx = 0;
  double best_score = -std::numeric_limits<double>::infinity();
  double best_affinity = 0.0;
  for (std::size_t s = 0; s < strategies_.size(); ++s) {
    double c_dist = 0.0;
    for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
      const double d = features[i] - strategies_[s].context_centroid[i];
      c_dist += d * d;
    }
    const double affinity = std::exp(-2.8 * (c_dist / ctx_scale));
    const double score = (strategies_[s].utility_ema + 0.15) * affinity;
    if (score > best_score) {
      best_score = score;
      best_idx = s;
      best_affinity = affinity;
    }
  }

  const double u_mode = rng_.uniform01();
  const double recomb_prob = std::min(0.22, 1.5 * exploration_std);
  if (u_mode < recomb_prob && strategies_.size() >= 2 && exploration_std > 1e-4) {
    // Recombine continuous actor mean with a strategy prototype
    const std::size_t b_idx = static_cast<std::size_t>(rng_.next_u64() % strategies_.size());
    const double blend = rng_.uniform(0.25, 0.75);
    for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
      const double base = blend * mu[k] + (1.0 - blend) * strategies_[b_idx].gains[k];
      dec.gains[k] = std::clamp(base + rng_.normal(0.0, exploration_std), 0.0, 1.0);
    }
    dec.was_exploratory = true;
    dec.matched_strategy_id = strategies_[b_idx].id;
  } else {
    // Episodic-cortical blend: gentle pull from high-utility context-matched strategy alongside Actor mean
    const bool good_proto = !strategies_.empty() && strategies_[best_idx].utility_ema > 0.0;
    const double proto_w = good_proto ? (0.12 * best_affinity) : 0.0;
    for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
      const double p_val = strategies_.empty() ? mu[k] : strategies_[best_idx].gains[k];
      const double noise = (exploration_std > 1e-6) ? rng_.normal(0.0, exploration_std) : 0.0;
      dec.gains[k] = std::clamp((1.0 - proto_w) * mu[k] + proto_w * p_val + noise, 0.0, 1.0);
    }
    dec.was_exploratory = (exploration_std > 0.04);
    dec.matched_strategy_id = strategies_.empty() ? 0 : strategies_[best_idx].id;
  }

  if (!strategies_.empty()) {
    // Attribute to closest matching prototype in joint gain + dimension-normalized context space
    double min_jd = std::numeric_limits<double>::infinity();
    for (const auto& st : strategies_) {
      double gd = 0.0;
      for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
        const double d = dec.gains[k] - st.gains[k];
        gd += d * d;
      }
      double cd = 0.0;
      for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
        const double d = features[i] - st.context_centroid[i];
        cd += d * d;
      }
      const double jd = gd + 1.8 * (cd / ctx_scale);
      if (jd < min_jd) {
        min_jd = jd;
        dec.matched_strategy_id = st.id;
      }
    }
    for (auto& st : strategies_) {
      if (st.id == dec.matched_strategy_id) {
        st.last_used_step = step;
        ++st.usage_count;
        break;
      }
    }
  }
  return dec;
}

double PbwmController::learn_temporal_continuous(const math::Vector& prev_features,
                                                 const math::Vector& prev_gains,
                                                 std::size_t prev_strat_id,
                                                 double reward,
                                                 const math::Vector& next_features,
                                                 bool terminal,
                                                 bool allow_crystallize,
                                                 std::uint64_t step,
                                                 bool* out_crystallized) {
  if (out_crystallized) *out_crystallized = false;
  if (prev_features.size() != cfg_.state_feature_dim ||
      next_features.size() != cfg_.state_feature_dim ||
      prev_gains.size() != cfg_.continuous_gain_dim) {
    throw std::invalid_argument("PbwmController::learn_temporal_continuous dimension mismatch");
  }

  // Measure online causal transition predictability: (s_t, g_t) -> s_{t+1}.
  // If exogenous transitions are unpredictable i.i.d. draws, attenuate bootstrap gamma & traces
  // to eliminate cross-context TD variance while keeping full temporal credit in causal MDPs.
  double gamma_eff = cfg_.gamma;
  double lambda_eff = cfg_.trace_lambda;
  if (!terminal && cfg_.gamma > 1e-6) {
    const std::size_t F = cfg_.state_feature_dim;
    const std::size_t G = cfg_.continuous_gain_dim;
    const std::size_t in_dim = F + G;
    double x_norm2 = 1.0;
    for (std::size_t i = 0; i < F; ++i) x_norm2 += prev_features[i] * prev_features[i];
    for (std::size_t k = 0; k < G; ++k) x_norm2 += prev_gains[k] * prev_gains[k];

    double step_err = 0.0;
    double step_jump = 0.0;
    for (std::size_t j = 0; j < F; ++j) {
      double pred = 0.0;
      const double* row = W_trans_pred_.row_ptr(j);
      for (std::size_t i = 0; i < F; ++i) pred += row[i] * prev_features[i];
      for (std::size_t k = 0; k < G; ++k) pred += row[F + k] * prev_gains[k];
      const double e = next_features[j] - pred;
      const double d = next_features[j] - prev_features[j];
      step_err += e * e;
      step_jump += d * d;
    }
    step_err /= static_cast<double>(F);
    step_jump /= static_cast<double>(F);
    trans_err_ema_ = 0.85 * trans_err_ema_ + 0.15 * step_err;
    trans_var_ema_ = 0.85 * trans_var_ema_ + 0.15 * step_jump;

    const double lms_lr = 0.35 / x_norm2;
    for (std::size_t j = 0; j < F; ++j) {
      double pred = 0.0;
      double* row = W_trans_pred_.row_ptr(j);
      for (std::size_t i = 0; i < F; ++i) pred += row[i] * prev_features[i];
      for (std::size_t k = 0; k < G; ++k) pred += row[F + k] * prev_gains[k];
      const double e = next_features[j] - pred;
      for (std::size_t i = 0; i < F; ++i) {
        row[i] = std::clamp(row[i] * (1.0 - 1e-4) + lms_lr * e * prev_features[i], -3.0, 3.0);
      }
      for (std::size_t k = 0; k < G; ++k) {
        row[F + k] = std::clamp(row[F + k] * (1.0 - 1e-4) + lms_lr * e * prev_gains[k], -3.0, 3.0);
      }
    }
    ++transition_count_;
    if (transition_count_ >= 8) {
      const double pred_r2 =
          (trans_var_ema_ < 0.008 || trans_err_ema_ < 0.012)
              ? 1.0
              : std::clamp(1.0 - trans_err_ema_ / std::max(1e-5, trans_var_ema_), 0.0, 1.0);
      causal_continuity_ema_ = 0.82 * causal_continuity_ema_ + 0.18 * pred_r2;
      const double scale = 0.05 + 0.95 * std::pow(causal_continuity_ema_, 1.4);
      gamma_eff = cfg_.gamma * scale;
      lambda_eff = cfg_.trace_lambda * scale;
    }
    (void)in_dim;
  }

  // True Temporal Bellman Transition: s_t (prev_features) -> s_{t+1} (next_features)
  math::Vector ha, hpa, hc, hpc, hc_next, hpc_next;
  forward_actor_hidden(prev_features, ha, hpa);
  forward_critic_hidden(prev_features, hc, hpc);
  if (!terminal) {
    forward_critic_hidden(next_features, hc_next, hpc_next);
  }

  if (rolling_utility_ema_ == 0.0 && b_critic_ == 0.0 && strategies_.size() <= 2) {
    b_critic_ = reward / std::max(0.25, 1.0 - gamma_eff);
  }
  const double v_curr = math::dot(w_critic_.span(), hc.span()) + b_critic_;
  const double v_next = terminal ? 0.0 : (math::dot(w_critic_.span(), hc_next.span()) + b_critic_);
  const double delta = std::clamp(reward + gamma_eff * v_next - v_curr, -5.0, 5.0);
  last_td_error_ = delta;

  const double gl = gamma_eff * lambda_eff;

  const double fan_in_scale =
      1.0 / std::sqrt(std::max(1.0, static_cast<double>(cfg_.state_feature_dim) / 6.0));
  const double hid_lr_c = cfg_.lr_critic * fan_in_scale;
  const double hid_lr_a = cfg_.lr_actor * fan_in_scale;

  // 1) Update Critic with TD(lambda) eligibility traces
  math::Vector d_hid_critic(cfg_.hidden_dim, 0.0);
  math::hadamard(w_critic_.span(), hpc.span(), d_hid_critic.span());
  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    e_critic_[j] = gl * e_critic_[j] + hc[j];
    w_critic_[j] = std::clamp(w_critic_[j] + cfg_.lr_critic * delta * e_critic_[j], -8.0, 8.0);
    e_bhid_critic_[j] = gl * e_bhid_critic_[j] + d_hid_critic[j];
    b_hid_critic_[j] =
        std::clamp(b_hid_critic_[j] + hid_lr_c * delta * e_bhid_critic_[j], -6.0, 6.0);
    double* ec_row = e_hid_critic_.row_ptr(j);
    double* wc_row = W_hid_critic_.row_ptr(j);
    for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
      ec_row[i] = gl * ec_row[i] + d_hid_critic[j] * prev_features[i];
      wc_row[i] = std::clamp(wc_row[i] + hid_lr_c * delta * ec_row[i], -6.0, 6.0);
    }
  }
  b_critic_ = std::clamp(b_critic_ + cfg_.lr_critic * delta, -8.0, 8.0);

  // 2) Update Continuous Actor (hidden pathway + direct feature calibration skip pathway)
  const math::Vector mu = compute_continuous_mean(ha, prev_features);
  math::Vector score_vec(cfg_.continuous_gain_dim, 0.0);
  for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
    score_vec[k] = std::clamp((prev_gains[k] - mu[k]) * 3.0, -2.0, 2.0);
  }

  math::Vector d_hid_actor(cfg_.hidden_dim, 0.0);
  math::gemv_t(1.0, W_cont_actor_, score_vec.span(), 0.0, d_hid_actor.span());
  math::hadamard(d_hid_actor.span(), hpa.span(), d_hid_actor.span());

  const double direct_lr = cfg_.lr_actor * 1.4;
  for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
    double* e_row = e_cont_actor_.row_ptr(k);
    double* w_row = W_cont_actor_.row_ptr(k);
    for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
      e_row[j] = gl * e_row[j] + score_vec[k] * ha[j];
      w_row[j] = std::clamp(w_row[j] * (1.0 - 2e-4) + cfg_.lr_actor * delta * e_row[j], -5.0, 5.0);
    }
    double* ed_row = e_direct_cont_.row_ptr(k);
    double* wd_row = W_direct_cont_.row_ptr(k);
    for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
      ed_row[i] = gl * ed_row[i] + score_vec[k] * prev_features[i];
      wd_row[i] = std::clamp(wd_row[i] * (1.0 - 3e-4) + direct_lr * delta * ed_row[i], -5.0, 5.0);
    }
    e_bcont_actor_[k] = gl * e_bcont_actor_[k] + score_vec[k];
    b_cont_actor_[k] = std::clamp(
        b_cont_actor_[k] * (1.0 - 2e-4) + (0.45 * cfg_.lr_actor) * delta * e_bcont_actor_[k],
        -4.5, 4.5);
  }

  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    e_bhid_actor_[j] = gl * e_bhid_actor_[j] + d_hid_actor[j];
    b_hid_actor_[j] =
        std::clamp(b_hid_actor_[j] * (1.0 - 2e-4) + hid_lr_a * delta * e_bhid_actor_[j], -5.0, 5.0);
    double* ea_row = e_hid_actor_.row_ptr(j);
    double* wa_row = W_hid_actor_.row_ptr(j);
    for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
      ea_row[i] = gl * ea_row[i] + d_hid_actor[j] * prev_features[i];
      wa_row[i] = std::clamp(wa_row[i] * (1.0 - 2e-4) + hid_lr_a * delta * ea_row[i], -5.0, 5.0);
    }
  }

  // 3) Update StrategyLibrary utility & crystallize/prune emergent composed strategies
  rolling_utility_ema_ = 0.92 * rolling_utility_ema_ + 0.08 * reward;
  double min_dist = std::numeric_limits<double>::infinity();
  for (auto& st : strategies_) {
    double dist_sq = 0.0;
    for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
      const double d = prev_gains[k] - st.gains[k];
      dist_sq += d * d;
    }
    const double dist = std::sqrt(dist_sq);
    min_dist = std::min(min_dist, dist);

    if (st.id == prev_strat_id) {
      st.utility_ema = 0.82 * st.utility_ema + 0.18 * reward;
      st.td_advantage_ema = 0.82 * st.td_advantage_ema + 0.18 * delta;
      // Gently drift winning prototype toward beneficial gain refinements
      if (delta > 0.0 || reward > st.utility_ema) {
        const double drift = 0.12;
        for (std::size_t k = 0; k < cfg_.continuous_gain_dim; ++k) {
          st.gains[k] = std::clamp(st.gains[k] + drift * (prev_gains[k] - st.gains[k]), 0.0, 1.0);
        }
        for (std::size_t i = 0; i < cfg_.state_feature_dim; ++i) {
          st.context_centroid[i] += 0.12 * (prev_features[i] - st.context_centroid[i]);
        }
      }
    }
  }

  if (allow_crystallize && min_dist > 0.30 &&
      (delta > 0.03 || reward > rolling_utility_ema_ + 0.02)) {
    if (strategies_.size() >= cfg_.max_strategies) {
      // Prune weakest non-recent strategy before adding a novel effective one
      std::size_t worst_idx = 0;
      double worst_score = std::numeric_limits<double>::infinity();
      for (std::size_t i = 0; i < strategies_.size(); ++i) {
        const double s = strategies_[i].utility_ema + 0.25 * strategies_[i].td_advantage_ema;
        if (s < worst_score) {
          worst_score = s;
          worst_idx = i;
        }
      }
      strategies_.erase(strategies_.begin() + static_cast<std::ptrdiff_t>(worst_idx));
      ++strategy_prunes_;
    }

    LearnedStrategy ns;
    ns.id = next_strat_id_++;
    ns.name = "STRAT_" + std::to_string(ns.id);
    ns.gains = prev_gains;
    ns.context_centroid = prev_features;
    ns.utility_ema = reward;
    ns.td_advantage_ema = delta;
    ns.usage_count = 1;
    ns.last_used_step = step;
    strategies_.push_back(std::move(ns));
    ++crystallizations_;
    if (out_crystallized) *out_crystallized = true;
  }

  return delta;
}

}  // namespace redqueen::control
