#include "redqueen/neural/eprop_rnn.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace redqueen::neural {

EpropRecurrentNetwork::EpropRecurrentNetwork(const EpropConfig& cfg)
    : cfg_(cfg), struct_rng_(cfg.seed + 9001ULL) {
  if (cfg_.input_dim == 0 || cfg_.hidden_dim == 0 || cfg_.output_dim == 0) {
    throw std::invalid_argument("EpropRecurrentNetwork dimensions must be > 0");
  }
  math::DeterministicRng rng(cfg_.seed);

  W_in_ = math::Matrix::xavier_normal(cfg_.hidden_dim, cfg_.input_dim, rng);
  W_rec_ = math::Matrix::xavier_normal(cfg_.hidden_dim, cfg_.hidden_dim, rng);
  rec_mask_ = math::Matrix(cfg_.hidden_dim, cfg_.hidden_dim, 1.0);
  rec_utility_ = math::Matrix(cfg_.hidden_dim, cfg_.hidden_dim, 0.0);
  hebb_coact_ = math::Matrix(cfg_.hidden_dim, cfg_.hidden_dim, 0.0);
  v_th_vec_ = math::Vector(cfg_.hidden_dim, cfg_.v_th);

  // Zero self-connections and scale recurrent weights near edge of stability
  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    for (std::size_t k = 0; k < cfg_.hidden_dim; ++k) {
      if (j == k) {
        W_rec_(j, k) = 0.0;
        rec_mask_(j, k) = 0.0;
      } else {
        W_rec_(j, k) *= 0.8;
        rec_utility_(j, k) = std::abs(W_rec_(j, k));
      }
    }
  }
  W_out_ = math::Matrix::xavier_normal(cfg_.output_dim, cfg_.hidden_dim, rng);
  b_out_ = math::Vector(cfg_.output_dim, 0.0);

  v_ = math::Vector(cfg_.hidden_dim, 0.0);
  a_ = math::Vector(cfg_.hidden_dim, 0.0);
  z_ = math::Vector(cfg_.hidden_dim, 0.0);
  z_prev_ = math::Vector(cfg_.hidden_dim, 0.0);
  psi_ = math::Vector(cfg_.hidden_dim, 0.0);
  y_filt_ = math::Vector(cfg_.hidden_dim, 0.0);

  eps_v_in_ = math::Vector(cfg_.input_dim, 0.0);
  eps_v_rec_ = math::Vector(cfg_.hidden_dim, 0.0);
  eps_a_in_ = math::Matrix(cfg_.hidden_dim, cfg_.input_dim, 0.0);
  eps_a_rec_ = math::Matrix(cfg_.hidden_dim, cfg_.hidden_dim, 0.0);
  e_in_ = math::Matrix(cfg_.hidden_dim, cfg_.input_dim, 0.0);
  e_rec_ = math::Matrix(cfg_.hidden_dim, cfg_.hidden_dim, 0.0);

  learning_sig_ = math::Vector(cfg_.hidden_dim, 0.0);
  pred_buf_ = math::Vector(cfg_.output_dim, 0.0);
  err_buf_ = math::Vector(cfg_.output_dim, 0.0);
}

void EpropRecurrentNetwork::reset_state() {
  v_.zero();
  a_.zero();
  z_.zero();
  z_prev_.zero();
  psi_.zero();
  y_filt_.zero();
  eps_v_in_.zero();
  eps_v_rec_.zero();
  eps_a_in_.zero();
  eps_a_rec_.zero();
  e_in_.zero();
  e_rec_.zero();
  last_firing_rate_ = 0.0;
}

void EpropRecurrentNetwork::step(const math::Vector& input, math::Vector& out_pred) {
  if (input.size() != cfg_.input_dim) {
    throw std::invalid_argument("EpropRecurrentNetwork::step: input dimension mismatch");
  }
  if (!input.is_finite()) {
    throw std::invalid_argument("EpropRecurrentNetwork::step: non-finite input");
  }
  const std::size_t H = cfg_.hidden_dim;
  const std::size_t I = cfg_.input_dim;

  std::copy(z_.span().begin(), z_.span().end(), z_prev_.span().begin());

  // 1) Update adaptive threshold state a_j^t = rho * a_j^{t-1} + z_j^{t-1}
  for (std::size_t j = 0; j < H; ++j) {
    a_[j] = cfg_.rho * a_[j] + z_prev_[j];
  }

  // 2) Compute synaptic input I_j^t = W_in * x^t + W_rec * z^{t-1}
  math::Vector syn_in(H, 0.0), syn_rec(H, 0.0);
  math::gemv(1.0, W_in_, input.span(), 0.0, syn_in.span());
  math::gemv(1.0, W_rec_, z_prev_.span(), 0.0, syn_rec.span());

  // 3) Membrane update with per-neuron homeostatic threshold v_th_vec_
  std::size_t spike_count = 0;
  for (std::size_t j = 0; j < H; ++j) {
    const double base_vth = v_th_vec_[j];
    const double reset_term = z_prev_[j] * base_vth;
    v_[j] = cfg_.alpha * v_[j] + syn_in[j] + syn_rec[j] - reset_term;

    const double eff_th = base_vth + cfg_.beta * a_[j];
    const double diff = v_[j] - eff_th;
    z_[j] = diff >= 0.0 ? 1.0 : 0.0;
    if (z_[j] > 0.5) {
      ++spike_count;
    }

    const double denom_th = std::max(base_vth, 1e-6);
    const double scaled = std::abs(diff) / denom_th;
    psi_[j] = (cfg_.damp_gamma / denom_th) * std::max(0.0, 1.0 - scaled);
    y_filt_[j] = cfg_.kappa * y_filt_[j] + z_[j];
  }
  last_firing_rate_ = static_cast<double>(spike_count) / static_cast<double>(H);
  firing_rate_ema_ = 0.92 * firing_rate_ema_ + 0.08 * last_firing_rate_;

  // 4) Update filtered presynaptic vectors
  for (std::size_t i = 0; i < I; ++i) {
    eps_v_in_[i] = cfg_.alpha * eps_v_in_[i] + input[i];
  }
  for (std::size_t k = 0; k < H; ++k) {
    eps_v_rec_[k] = cfg_.alpha * eps_v_rec_[k] + z_prev_[k];
  }

  // 5) Causal ALIF eligibility traces & Hebbian co-activity tracking
  for (std::size_t j = 0; j < H; ++j) {
    const double ps = psi_[j];
    const double decay_a = cfg_.rho - ps * cfg_.beta;

    double* e_in_row = e_in_.row_ptr(j);
    double* ea_in_row = eps_a_in_.row_ptr(j);
    for (std::size_t i = 0; i < I; ++i) {
      const double ev = eps_v_in_[i];
      const double ea_prev = ea_in_row[i];
      e_in_row[i] = ps * (ev - cfg_.beta * ea_prev);
      ea_in_row[i] = ps * ev + decay_a * ea_prev;
    }

    double* e_rec_row = e_rec_.row_ptr(j);
    double* ea_rec_row = eps_a_rec_.row_ptr(j);
    const double* mask_row = rec_mask_.row_ptr(j);
    double* coact_row = hebb_coact_.row_ptr(j);
    const double zj = z_[j];
    for (std::size_t k = 0; k < H; ++k) {
      if (j == k) {
        e_rec_row[k] = 0.0;
        continue;
      }
      coact_row[k] = 0.95 * coact_row[k] + 0.05 * (zj * eps_v_rec_[k] + ps * eps_v_rec_[k] * 0.2);
      if (mask_row[k] < 0.5) {
        e_rec_row[k] = 0.0;
        continue;
      }
      const double ev = eps_v_rec_[k];
      const double ea_prev = ea_rec_row[k];
      e_rec_row[k] = ps * (ev - cfg_.beta * ea_prev);
      ea_rec_row[k] = ps * ev + decay_a * ea_prev;
    }
  }

  // 6) Readout prediction y_hat = W_out * y_filt + b_out
  if (out_pred.size() != cfg_.output_dim) {
    out_pred = math::Vector(cfg_.output_dim);
  }
  math::gemv(1.0, W_out_, y_filt_.span(), 0.0, out_pred.span());
  math::add(out_pred.span(), b_out_.span(), out_pred.span());
  if (&out_pred != &pred_buf_) {
    pred_buf_ = out_pred;
  }
}

double EpropRecurrentNetwork::learn_after_step(const math::Vector& target, double lr_rec,
                                               double lr_out) {
  if (target.size() != cfg_.output_dim) {
    throw std::invalid_argument("EpropRecurrentNetwork::learn_after_step: target dimension mismatch");
  }
  if (!target.is_finite() || !std::isfinite(lr_rec) || lr_rec < 0.0 ||
      !std::isfinite(lr_out) || lr_out < 0.0) {
    throw std::invalid_argument("EpropRecurrentNetwork::learn_after_step: non-finite target or invalid lr");
  }
  math::sub(pred_buf_.span(), target.span(), err_buf_.span());
  const double loss = 0.5 * math::dot(err_buf_.span(), err_buf_.span());

  math::clip_norm(err_buf_.span(), 5.0);
  math::gemv_t(1.0, W_out_, err_buf_.span(), 0.0, learning_sig_.span());
  math::clip_norm(learning_sig_.span(), 5.0);

  const std::size_t H = cfg_.hidden_dim;
  const std::size_t I = cfg_.input_dim;
  for (std::size_t j = 0; j < H; ++j) {
    const double mod = -lr_rec * learning_sig_[j];
    double* w_in_row = W_in_.row_ptr(j);
    const double* e_in_row = e_in_.row_ptr(j);
    const double decay_in = std::max(0.0, 1.0 - lr_rec * cfg_.weight_decay);
    for (std::size_t i = 0; i < I; ++i) {
      w_in_row[i] = w_in_row[i] * decay_in + mod * e_in_row[i];
    }
    double* w_rec_row = W_rec_.row_ptr(j);
    const double* e_rec_row = e_rec_.row_ptr(j);
    const double* mask_row = rec_mask_.row_ptr(j);
    double* util_row = rec_utility_.row_ptr(j);
    for (std::size_t k = 0; k < H; ++k) {
      if (j != k && mask_row[k] >= 0.5) {
        const double dw = mod * e_rec_row[k];
        w_rec_row[k] = w_rec_row[k] * decay_in + dw;
        util_row[k] = 0.96 * util_row[k] + 0.04 * (std::abs(w_rec_row[k]) + 2.0 * std::abs(dw));
      }
    }
  }

  math::ger(-lr_out, err_buf_.span(), y_filt_.span(), W_out_);
  math::axpy(-lr_out, err_buf_.span(), b_out_.span());

  return loss;
}

double EpropRecurrentNetwork::step_and_learn(const math::Vector& input, const math::Vector& target,
                                             bool apply_update, double lr_rec, double lr_out) {
  if (target.size() != cfg_.output_dim) {
    throw std::invalid_argument("EpropRecurrentNetwork::step_and_learn: target dimension mismatch");
  }
  if (!input.is_finite() || !target.is_finite() || !std::isfinite(lr_rec) || lr_rec < 0.0 ||
      !std::isfinite(lr_out) || lr_out < 0.0) {
    throw std::invalid_argument("EpropRecurrentNetwork::step_and_learn: non-finite input/target or invalid lr");
  }
  step(input, pred_buf_);
  if (!apply_update) {
    math::sub(pred_buf_.span(), target.span(), err_buf_.span());
    return 0.5 * math::dot(err_buf_.span(), err_buf_.span());
  }
  return learn_after_step(target, lr_rec, lr_out);
}

std::size_t EpropRecurrentNetwork::active_rec_synapses() const noexcept {
  std::size_t cnt = 0;
  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    for (std::size_t k = 0; k < cfg_.hidden_dim; ++k) {
      if (j != k && rec_mask_(j, k) >= 0.5) {
        ++cnt;
      }
    }
  }
  return cnt;
}

EpropRecurrentNetwork::StructuralStats EpropRecurrentNetwork::structural_plasticity_step(
    double target_firing_rate, double prune_threshold, double rewire_fraction) {
  const std::size_t H = cfg_.hidden_dim;
  StructuralStats stats;

  // 1) Homeostatic intrinsic plasticity: adjust firing threshold if neuron pool is silent or saturated
  const double rate_err = firing_rate_ema_ - target_firing_rate;
  double mean_th = 0.0;
  for (std::size_t j = 0; j < H; ++j) {
    const double local_rate = 0.8 * firing_rate_ema_ + 0.2 * z_[j];
    const double d_th = 0.015 * (local_rate - target_firing_rate) + 0.01 * rate_err;
    v_th_vec_[j] = std::clamp(v_th_vec_[j] + d_th, 0.15, 1.8);
    mean_th += v_th_vec_[j];
  }
  stats.mean_threshold = mean_th / static_cast<double>(H);

  // 2) Synaptic pruning of weak, low-utility recurrent connections + candidate collection for rewiring
  struct EdgeScore {
    std::size_t j = 0;
    std::size_t k = 0;
    double score = 0.0;
  };
  std::vector<EdgeScore> dormant_candidates;
  for (std::size_t j = 0; j < H; ++j) {
    for (std::size_t k = 0; k < H; ++k) {
      if (j == k) continue;
      if (rec_mask_(j, k) >= 0.5) {
        if (std::abs(W_rec_(j, k)) < prune_threshold && rec_utility_(j, k) < prune_threshold * 2.0) {
          rec_mask_(j, k) = 0.0;
          W_rec_(j, k) = 0.0;
          e_rec_(j, k) = 0.0;
          eps_a_rec_(j, k) = 0.0;
          ++stats.pruned_count;
          ++total_pruned_;
        }
      } else {
        dormant_candidates.push_back({j, k, hebb_coact_(j, k)});
      }
    }
  }

  // 3) Activity-dependent Hebbian regrowth / rewiring up to rewire budget
  if (!dormant_candidates.empty() && rewire_fraction > 0.0) {
    std::sort(dormant_candidates.begin(), dormant_candidates.end(),
              [](const EdgeScore& a, const EdgeScore& b) { return a.score > b.score; });
    const std::size_t max_rewire =
        std::min<std::size_t>(dormant_candidates.size(),
                              std::max<std::size_t>(1, static_cast<std::size_t>(rewire_fraction * H)));
    const double init_scale = 0.08 / std::sqrt(static_cast<double>(H));
    for (std::size_t m = 0; m < max_rewire; ++m) {
      const auto& e = dormant_candidates[m];
      if (e.score <= 1e-6) break;
      rec_mask_(e.j, e.k) = 1.0;
      W_rec_(e.j, e.k) = struct_rng_.normal(0.0, init_scale);
      rec_utility_(e.j, e.k) = std::abs(W_rec_(e.j, e.k)) + e.score;
      ++stats.rewired_count;
      ++total_rewired_;
    }
  }

  stats.active_rec_synapses = active_rec_synapses();
  stats.firing_rate_ema = firing_rate_ema_;
  return stats;
}

}  // namespace redqueen::neural
