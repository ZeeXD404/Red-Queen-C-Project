#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

namespace redqueen::math {

enum class ActivationKind {
  Identity,
  Tanh,
  Sigmoid,
  ReLU,
  LeakyReLU,
  Softplus,
  SiLU
};

inline double sigmoid(double x) noexcept {
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

inline double softplus(double x) noexcept {
  if (x > 30.0) {
    return x;
  }
  if (x < -30.0) {
    return std::exp(x);
  }
  return std::log1p(std::exp(x));
}

inline double activate_scalar(double x, ActivationKind kind) noexcept {
  switch (kind) {
    case ActivationKind::Identity:
      return x;
    case ActivationKind::Tanh:
      return std::tanh(x);
    case ActivationKind::Sigmoid:
      return sigmoid(x);
    case ActivationKind::ReLU:
      return x > 0.0 ? x : 0.0;
    case ActivationKind::LeakyReLU:
      return x > 0.0 ? x : 0.01 * x;
    case ActivationKind::Softplus:
      return softplus(x);
    case ActivationKind::SiLU:
      return x * sigmoid(x);
  }
  return x;
}

inline double activate_deriv_scalar(double x, ActivationKind kind) noexcept {
  switch (kind) {
    case ActivationKind::Identity:
      return 1.0;
    case ActivationKind::Tanh: {
      const double t = std::tanh(x);
      return 1.0 - t * t;
    }
    case ActivationKind::Sigmoid: {
      const double s = sigmoid(x);
      return s * (1.0 - s);
    }
    case ActivationKind::ReLU:
      return x > 0.0 ? 1.0 : 0.0;
    case ActivationKind::LeakyReLU:
      return x > 0.0 ? 1.0 : 0.01;
    case ActivationKind::Softplus:
      return sigmoid(x);
    case ActivationKind::SiLU: {
      const double s = sigmoid(x);
      return s * (1.0 + x * (1.0 - s));
    }
  }
  return 1.0;
}

inline void apply_activation(std::span<const double> in, std::span<double> out, ActivationKind kind) {
  if (in.size() != out.size()) {
    throw std::invalid_argument("apply_activation: dimension mismatch");
  }
  for (std::size_t i = 0; i < in.size(); ++i) {
    out[i] = activate_scalar(in[i], kind);
  }
}

inline void apply_activation_deriv(std::span<const double> in, std::span<double> out, ActivationKind kind) {
  if (in.size() != out.size()) {
    throw std::invalid_argument("apply_activation_deriv: dimension mismatch");
  }
  for (std::size_t i = 0; i < in.size(); ++i) {
    out[i] = activate_deriv_scalar(in[i], kind);
  }
}

inline double log_sum_exp(std::span<const double> x) {
  if (x.empty()) {
    throw std::invalid_argument("log_sum_exp: empty input");
  }
  double m = -std::numeric_limits<double>::infinity();
  for (double v : x) {
    if (v > m) {
      m = v;
    }
  }
  double sum = 0.0;
  for (double v : x) {
    sum += std::exp(v - m);
  }
  return m + std::log(sum);
}

inline void stable_softmax(std::span<const double> logits, std::span<double> probs) {
  if (logits.size() != probs.size() || logits.empty()) {
    throw std::invalid_argument("stable_softmax: invalid dimensions");
  }
  const double lse = log_sum_exp(logits);
  for (std::size_t i = 0; i < logits.size(); ++i) {
    probs[i] = std::exp(logits[i] - lse);
  }
}

inline double shannon_entropy(std::span<const double> p, double eps = 1e-12) {
  double h = 0.0;
  for (double v : p) {
    const double clamped = std::max(v, eps);
    if (v > 0.0) {
      h -= v * std::log(clamped);
    }
  }
  return h;
}

inline double kl_divergence(std::span<const double> p, std::span<const double> q, double eps = 1e-12) {
  if (p.size() != q.size()) {
    throw std::invalid_argument("kl_divergence: dimension mismatch");
  }
  double kl = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    if (p[i] > 0.0) {
      const double pi = std::max(p[i], eps);
      const double qi = std::max(q[i], eps);
      kl += pi * std::log(pi / qi);
    }
  }
  return kl;
}

inline double mse_loss(std::span<const double> pred, std::span<const double> target) {
  if (pred.size() != target.size() || pred.empty()) {
    throw std::invalid_argument("mse_loss: invalid dimensions");
  }
  double sum = 0.0;
  for (std::size_t i = 0; i < pred.size(); ++i) {
    const double d = pred[i] - target[i];
    sum += d * d;
  }
  return sum / static_cast<double>(pred.size());
}

}  // namespace redqueen::math
