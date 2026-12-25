#include "redqueen/neural/predictive_coding.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace redqueen::neural {

PredictiveCodingNetwork::PredictiveCodingNetwork(const PredictiveCodingConfig& cfg)
    : cfg_(cfg), struct_rng_(cfg.seed + 777ULL) {
  if (cfg_.layer_dims.size() < 2) {
    throw std::invalid_argument("PredictiveCodingNetwork requires at least 2 layers");
  }
  math::DeterministicRng rng(cfg_.seed);
  const std::size_t num_l = cfg_.layer_dims.size();

  x_.resize(num_l);
  fx_.resize(num_l);
  fpx_.resize(num_l);
  dx_buf_.resize(num_l);
  for (std::size_t l = 0; l < num_l; ++l) {
    x_[l] = math::Vector(cfg_.layer_dims[l], 0.0);
    fx_[l] = math::Vector(cfg_.layer_dims[l], 0.0);
    fpx_[l] = math::Vector(cfg_.layer_dims[l], 0.0);
    dx_buf_[l] = math::Vector(cfg_.layer_dims[l], 0.0);
  }
  if (num_l > 2) {
    hidden_activity_ema_ = math::Vector(cfg_.layer_dims[1], 0.1);
  }

  const std::size_t num_edges = num_l - 1;
  weights_.reserve(num_edges);
  biases_.reserve(num_edges);
  mu_.reserve(num_edges);
  eps_.reserve(num_edges);

  for (std::size_t l = 0; l < num_edges; ++l) {
    const std::size_t lower_dim = cfg_.layer_dims[l];
    const std::size_t upper_dim = cfg_.layer_dims[l + 1];
    weights_.push_back(math::Matrix::xavier_normal(lower_dim, upper_dim, rng));
    biases_.emplace_back(lower_dim, 0.0);
    mu_.emplace_back(lower_dim, 0.0);
    eps_.emplace_back(lower_dim, 0.0);
  }
}

void PredictiveCodingNetwork::forward_init_from_top(const math::Vector& top_input) {
  const std::size_t top = cfg_.layer_dims.size() - 1;
  if (top_input.size() != cfg_.layer_dims[top]) {
    throw std::invalid_argument("PredictiveCodingNetwork: top_input dimension mismatch");
  }
  if (!top_input.is_finite()) {
    throw std::invalid_argument("PredictiveCodingNetwork: non-finite top_input");
  }
  std::copy(top_input.span().begin(), top_input.span().end(), x_[top].span().begin());
  std::copy(x_[top].span().begin(), x_[top].span().end(), fx_[top].span().begin());
  fpx_[top].fill(1.0);

  for (std::size_t l = top; l-- > 0;) {
    math::gemv(1.0, weights_[l], fx_[l + 1].span(), 0.0, mu_[l].span());
    math::add(mu_[l].span(), biases_[l].span(), mu_[l].span());
    std::copy(mu_[l].span().begin(), mu_[l].span().end(), x_[l].span().begin());
    if (l > 0) {
      math::apply_activation(x_[l].span(), fx_[l].span(), cfg_.hidden_activation);
      math::apply_activation_deriv(x_[l].span(), fpx_[l].span(), cfg_.hidden_activation);
    }
  }
}

double PredictiveCodingNetwork::compute_errors_and_energy() {
  const std::size_t top = cfg_.layer_dims.size() - 1;
  double free_energy = 0.0;
  for (std::size_t l = 0; l < top; ++l) {
    if (l + 1 == top) {
      std::copy(x_[top].span().begin(), x_[top].span().end(), fx_[top].span().begin());
      fpx_[top].fill(1.0);
    } else {
      math::apply_activation(x_[l + 1].span(), fx_[l + 1].span(), cfg_.hidden_activation);
      math::apply_activation_deriv(x_[l + 1].span(), fpx_[l + 1].span(), cfg_.hidden_activation);
    }
    math::gemv(1.0, weights_[l], fx_[l + 1].span(), 0.0, mu_[l].span());
    math::add(mu_[l].span(), biases_[l].span(), mu_[l].span());
    math::sub(x_[l].span(), mu_[l].span(), eps_[l].span());
    free_energy += 0.5 * math::dot(eps_[l].span(), eps_[l].span());
  }
  last_free_energy_ = free_energy;
  return free_energy;
}

void PredictiveCodingNetwork::predict(const math::Vector& top_input, math::Vector& out_bottom_pred) {
  forward_init_from_top(top_input);
  if (out_bottom_pred.size() != cfg_.layer_dims[0]) {
    out_bottom_pred = math::Vector(cfg_.layer_dims[0]);
  }
  std::copy(mu_[0].span().begin(), mu_[0].span().end(), out_bottom_pred.span().begin());
}

double PredictiveCodingNetwork::infer(const math::Vector& observation, math::Vector& out_top_state) {
  if (observation.size() != cfg_.layer_dims[0]) {
    throw std::invalid_argument("PredictiveCodingNetwork::infer: observation dimension mismatch");
  }
  if (!observation.is_finite()) {
    throw std::invalid_argument("PredictiveCodingNetwork::infer: non-finite observation");
  }
  const std::size_t top = cfg_.layer_dims.size() - 1;
  std::copy(observation.span().begin(), observation.span().end(), x_[0].span().begin());

  for (std::size_t step = 0; step < cfg_.inference_steps; ++step) {
    compute_errors_and_energy();
    for (std::size_t l = 1; l <= top; ++l) {
      math::gemv_t(1.0, weights_[l - 1], eps_[l - 1].span(), 0.0, dx_buf_[l].span());
      math::hadamard(dx_buf_[l].span(), fpx_[l].span(), dx_buf_[l].span());
      if (l < top) {
        math::sub(dx_buf_[l].span(), eps_[l].span(), dx_buf_[l].span());
      }
      math::axpy(cfg_.inference_lr, dx_buf_[l].span(), x_[l].span());
    }
  }
  const double final_fe = compute_errors_and_energy();
  if (out_top_state.size() != cfg_.layer_dims[top]) {
    out_top_state = math::Vector(cfg_.layer_dims[top]);
  }
  std::copy(x_[top].span().begin(), x_[top].span().end(), out_top_state.span().begin());
  return final_fe;
}

double PredictiveCodingNetwork::relax_supervised(const math::Vector& input, const math::Vector& target,
                                                 std::vector<double>* energy_trace) {
  if (target.size() != cfg_.layer_dims[0]) {
    throw std::invalid_argument("PredictiveCodingNetwork::relax_supervised: target dimension mismatch");
  }
  if (!input.is_finite() || !target.is_finite()) {
    throw std::invalid_argument("PredictiveCodingNetwork::relax_supervised: non-finite input or target");
  }
  const std::size_t top = cfg_.layer_dims.size() - 1;
  forward_init_from_top(input);
  std::copy(target.span().begin(), target.span().end(), x_[0].span().begin());

  double energy = compute_errors_and_energy();
  if (energy_trace) {
    energy_trace->clear();
    energy_trace->push_back(energy);
  }

  for (std::size_t step = 0; step < cfg_.inference_steps; ++step) {
    for (std::size_t l = 1; l < top; ++l) {
      math::gemv_t(1.0, weights_[l - 1], eps_[l - 1].span(), 0.0, dx_buf_[l].span());
      math::hadamard(dx_buf_[l].span(), fpx_[l].span(), dx_buf_[l].span());
      math::sub(dx_buf_[l].span(), eps_[l].span(), dx_buf_[l].span());
    }
    for (std::size_t l = 1; l < top; ++l) {
      math::axpy(cfg_.inference_lr, dx_buf_[l].span(), x_[l].span());
    }
    energy = compute_errors_and_energy();
    if (energy_trace) {
      energy_trace->push_back(energy);
    }
  }
  return energy;
}

double PredictiveCodingNetwork::learn_step(const math::Vector& input, const math::Vector& target, double lr) {
  if (!std::isfinite(lr) || lr < 0.0) {
    throw std::invalid_argument("PredictiveCodingNetwork::learn_step: invalid learning rate");
  }
  const double energy = relax_supervised(input, target, nullptr);
  const std::size_t top = cfg_.layer_dims.size() - 1;

  fe_ema_ = (learn_steps_ == 0) ? energy : (0.9 * fe_ema_ + 0.1 * energy);
  ++learn_steps_;

  if (top >= 2 && hidden_activity_ema_.size() == cfg_.layer_dims[1]) {
    for (std::size_t i = 0; i < cfg_.layer_dims[1]; ++i) {
      hidden_activity_ema_[i] = 0.92 * hidden_activity_ema_[i] + 0.08 * std::abs(fx_[1][i]);
    }
  }

  for (std::size_t l = 0; l < top; ++l) {
    math::clip_norm(eps_[l].span(), cfg_.max_grad_norm);
    if (cfg_.weight_decay > 0.0) {
      const double decay_factor = std::max(0.0, 1.0 - lr * cfg_.weight_decay);
      for (std::size_t i = 0; i < weights_[l].size(); ++i) {
        weights_[l].data()[i] *= decay_factor;
      }
    }
    math::ger(lr, eps_[l].span(), fx_[l + 1].span(), weights_[l]);
    math::axpy(lr, eps_[l].span(), biases_[l].span());
  }
  return energy;
}

bool PredictiveCodingNetwork::structural_reorganize(double growth_fe_thresh,
                                                    std::size_t max_hidden_dim,
                                                    std::size_t growth_step) {
  if (cfg_.layer_dims.size() < 3 || learn_steps_ < 20) {
    return false;
  }
  const std::size_t h_dim = cfg_.layer_dims[1];
  const std::size_t bot_dim = cfg_.layer_dims[0];
  const std::size_t top_dim = cfg_.layer_dims[2];
  const double init_scale_in = 1.0 / std::sqrt(static_cast<double>(top_dim));
  const double init_scale_out = 0.5 / std::sqrt(static_cast<double>(h_dim + growth_step));

  // 1) Recycle silent/dead hidden units into directions correlated with recent residual error
  for (std::size_t j = 0; j < h_dim; ++j) {
    if (hidden_activity_ema_[j] < 0.008) {
      for (std::size_t c = 0; c < top_dim; ++c) {
        weights_[1](j, c) = struct_rng_.normal(0.0, init_scale_in);
      }
      biases_[1][j] = 0.0;
      for (std::size_t r = 0; r < bot_dim; ++r) {
        weights_[0](r, j) = eps_[0][r] * 0.1 + struct_rng_.normal(0.0, init_scale_out * 0.25);
      }
      hidden_activity_ema_[j] = 0.15;
    }
  }

  // 2) Grow hidden layer dimension when free energy residual remains above threshold
  if (fe_ema_ <= growth_fe_thresh || h_dim >= max_hidden_dim || growth_step == 0) {
    return false;
  }
  const std::size_t new_h = std::min(max_hidden_dim, h_dim + growth_step);
  if (new_h <= h_dim) {
    return false;
  }

  // Expand edge 0 (bot_dim x new_h) preserving existing columns
  math::Matrix new_w0(bot_dim, new_h, 0.0);
  for (std::size_t r = 0; r < bot_dim; ++r) {
    for (std::size_t c = 0; c < h_dim; ++c) {
      new_w0(r, c) = weights_[0](r, c);
    }
    for (std::size_t c = h_dim; c < new_h; ++c) {
      new_w0(r, c) = struct_rng_.normal(0.0, init_scale_out);
    }
  }

  // Expand edge 1 (new_h x top_dim) preserving existing rows & seeding orthogonal projections
  math::Matrix new_w1(new_h, top_dim, 0.0);
  math::Vector new_b1(new_h, 0.0);
  for (std::size_t r = 0; r < h_dim; ++r) {
    new_b1[r] = biases_[1][r];
    for (std::size_t c = 0; c < top_dim; ++c) {
      new_w1(r, c) = weights_[1](r, c);
    }
  }
  for (std::size_t r = h_dim; r < new_h; ++r) {
    new_b1[r] = struct_rng_.uniform(-0.2, 0.2);
    for (std::size_t c = 0; c < top_dim; ++c) {
      new_w1(r, c) = struct_rng_.normal(0.0, init_scale_in);
    }
  }

  weights_[0] = std::move(new_w0);
  weights_[1] = std::move(new_w1);
  biases_[1] = std::move(new_b1);
  cfg_.layer_dims[1] = new_h;

  x_[1] = math::Vector(new_h, 0.0);
  fx_[1] = math::Vector(new_h, 0.0);
  fpx_[1] = math::Vector(new_h, 0.0);
  dx_buf_[1] = math::Vector(new_h, 0.0);
  mu_[1] = math::Vector(new_h, 0.0);
  eps_[1] = math::Vector(new_h, 0.0);

  math::Vector new_act(new_h, 0.12);
  for (std::size_t i = 0; i < h_dim; ++i) {
    new_act[i] = hidden_activity_ema_[i];
  }
  hidden_activity_ema_ = std::move(new_act);
  ++neurogenesis_events_;
  return true;
}

}  // namespace redqueen::neural
