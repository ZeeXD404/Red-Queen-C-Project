#include "redqueen/neural/eprop_rnn.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace redqueen::neural {

EpropRecurrentNetwork::EpropRecurrentNetwork(const EpropConfig& cfg) : cfg_(cfg) {
  if (cfg_.input_dim == 0 || cfg_.hidden_dim == 0 || cfg_.output_dim == 0) {
    throw std::invalid_argument("EpropRecurrentNetwork dimensions must be > 0");
  }
  math::DeterministicRng rng(cfg_.seed);

  W_in_ = math::Matrix::xavier_normal(cfg_.hidden_dim, cfg_.input_dim, rng);
  W_rec_ = math::Matrix::xavier_normal(cfg_.hidden_dim, cfg_.hidden_dim, rng);
  // Zero self-connections and scale recurrent weights near edge of stability
  for (std::size_t j = 0; j < cfg_.hidden_dim; ++j) {
    for (std::size_t k = 0; k < cfg_.hidden_dim; ++k) {
      if (j == k) {
        W_rec_(j, k) = 0.0;
      } else {
        W_rec_(j, k) *= 0.8;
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
  const std::size_t H = cfg_.hidden_dim;
  const std::size_t I = cfg_.input_dim;

  // Save previous spikes
  std::copy(z_.span().begin(), z_.span().end(), z_prev_.span().begin());

  // 1) Update adaptive threshold state a_j^t = rho * a_j^{t-1} + z_j^{t-1}
  for (std::size_t j = 0; j < H; ++j) {
    a_[j] = cfg_.rho * a_[j] + z_prev_[j];
  }

  // 2) Compute synaptic input I_j^t = W_in * x^t + W_rec * z^{t-1}
  math::Vector syn_in(H, 0.0), syn_rec(H, 0.0);
  math::gemv(1.0, W_in_, input.span(), 0.0, syn_in.span());
  math::gemv(1.0, W_rec_, z_prev_.span(), 0.0, syn_rec.span());

  // 3) Membrane update, spike emission, and surrogate derivative psi_j^t
  std::size_t spike_count = 0;
  for (std::size_t j = 0; j < H; ++j) {
    const double reset_term = z_prev_[j] * cfg_.v_th;
    v_[j] = cfg_.alpha * v_[j] + syn_in[j] + syn_rec[j] - reset_term;

    const double eff_th = cfg_.v_th + cfg_.beta * a_[j];
    const double diff = v_[j] - eff_th;
    z_[j] = diff >= 0.0 ? 1.0 : 0.0;
    if (z_[j] > 0.5) {
      ++spike_count;
    }

    const double scaled = std::abs(diff) / std::max(cfg_.v_th, 1e-6);
    psi_[j] = (cfg_.damp_gamma / std::max(cfg_.v_th, 1e-6)) * std::max(0.0, 1.0 - scaled);
    y_filt_[j] = cfg_.kappa * y_filt_[j] + z_[j];
  }
  last_firing_rate_ = static_cast<double>(spike_count) / static_cast<double>(H);

  // 4) Update filtered presynaptic vectors (shared across postsynaptic neurons)
  for (std::size_t i = 0; i < I; ++i) {
    eps_v_in_[i] = cfg_.alpha * eps_v_in_[i] + input[i];
  }
  for (std::size_t k = 0; k < H; ++k) {
    eps_v_rec_[k] = cfg_.alpha * eps_v_rec_[k] + z_prev_[k];
  }

  // 5) Causal ALIF eligibility traces (Bellec et al. 2020):
  // e_{ji}^t = psi_j^t * (eps_v_i^t - beta * eps_a_{ji}^{t-1})
  // eps_a_{ji}^t = psi_j^t * eps_v_i^t + (rho - psi_j^t * beta) * eps_a_{ji}^{t-1}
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
    for (std::size_t k = 0; k < H; ++k) {
      if (j == k) {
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
  math::sub(pred_buf_.span(), target.span(), err_buf_.span());
  const double loss = 0.5 * math::dot(err_buf_.span(), err_buf_.span());

  // Broadcast learning signal L_j^t = sum_m W_out_{mj} * (y_hat_m^t - y_m^t)
  math::clip_norm(err_buf_.span(), 5.0);
  math::gemv_t(1.0, W_out_, err_buf_.span(), 0.0, learning_sig_.span());
  math::clip_norm(learning_sig_.span(), 5.0);

  // Three-factor synaptic updates: dW_{jk} = -lr_rec * L_j^t * e_{jk}^t
  const std::size_t H = cfg_.hidden_dim;
  const std::size_t I = cfg_.input_dim;
  for (std::size_t j = 0; j < H; ++j) {
    const double mod = -lr_rec * learning_sig_[j];
    double* w_in_row = W_in_.row_ptr(j);
    const double* e_in_row = e_in_.row_ptr(j);
    for (std::size_t i = 0; i < I; ++i) {
      w_in_row[i] = w_in_row[i] * (1.0 - lr_rec * cfg_.weight_decay) + mod * e_in_row[i];
    }
    double* w_rec_row = W_rec_.row_ptr(j);
    const double* e_rec_row = e_rec_.row_ptr(j);
    for (std::size_t k = 0; k < H; ++k) {
      if (j != k) {
        w_rec_row[k] = w_rec_row[k] * (1.0 - lr_rec * cfg_.weight_decay) + mod * e_rec_row[k];
      }
    }
  }

  // Readout update
  math::ger(-lr_out, err_buf_.span(), y_filt_.span(), W_out_);
  math::axpy(-lr_out, err_buf_.span(), b_out_.span());

  return loss;
}

double EpropRecurrentNetwork::step_and_learn(const math::Vector& input, const math::Vector& target,
                                             bool apply_update, double lr_rec, double lr_out) {
  if (target.size() != cfg_.output_dim) {
    throw std::invalid_argument("EpropRecurrentNetwork::step_and_learn: target dimension mismatch");
  }
  step(input, pred_buf_);
  if (!apply_update) {
    math::sub(pred_buf_.span(), target.span(), err_buf_.span());
    return 0.5 * math::dot(err_buf_.span(), err_buf_.span());
  }
  return learn_after_step(target, lr_rec, lr_out);
}

}  // namespace redqueen::neural
