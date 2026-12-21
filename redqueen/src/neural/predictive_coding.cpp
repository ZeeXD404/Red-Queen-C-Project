#include "redqueen/neural/predictive_coding.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace redqueen::neural {

PredictiveCodingNetwork::PredictiveCodingNetwork(const PredictiveCodingConfig& cfg) : cfg_(cfg) {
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
  std::copy(top_input.span().begin(), top_input.span().end(), x_[top].span().begin());
  // Top layer uses Identity encoding of external input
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
  const std::size_t top = cfg_.layer_dims.size() - 1;
  // Clamp bottom observation and relax all hidden + top states to infer latent cause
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
      // dF/dx_l = eps_l - f'(x_l) * (W_l^T * eps_{l-1})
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
  const double energy = relax_supervised(input, target, nullptr);
  const std::size_t top = cfg_.layer_dims.size() - 1;

  // Purely local Hebbian weight update: dW_{l+1} = lr * (eps_l * f(x_{l+1})^T - wd * W_{l+1})
  for (std::size_t l = 0; l < top; ++l) {
    // Optional gradient norm bound on error signal for stability
    math::clip_norm(eps_[l].span(), cfg_.max_grad_norm);
    if (cfg_.weight_decay > 0.0) {
      const double decay_factor = 1.0 - lr * cfg_.weight_decay;
      for (std::size_t i = 0; i < weights_[l].size(); ++i) {
        weights_[l].data()[i] *= decay_factor;
      }
    }
    math::ger(lr, eps_[l].span(), fx_[l + 1].span(), weights_[l]);
    math::axpy(lr, eps_[l].span(), biases_[l].span());
  }
  return energy;
}

}  // namespace redqueen::neural
