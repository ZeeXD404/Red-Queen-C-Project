#pragma once

#include "redqueen/math/tensor.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <span>

namespace redqueen::math {

// Central finite-difference gradient check for scalar functions f(x)
template <typename ScalarFn>
Vector finite_difference_grad(ScalarFn&& fn, std::span<const double> x, double h = 1e-6) {
  Vector perturbed(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    perturbed[i] = x[i];
  }
  Vector grad(x.size());
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double orig = perturbed[i];
    perturbed[i] = orig + h;
    const double f_plus = fn(perturbed.span());
    perturbed[i] = orig - h;
    const double f_minus = fn(perturbed.span());
    perturbed[i] = orig;
    grad[i] = (f_plus - f_minus) / (2.0 * h);
  }
  return grad;
}

// 4th-order Runge-Kutta step for continuous-time ODE dy/dt = rhs(t, y)
template <typename RhsFn>
void rk4_step(double t, double dt, std::span<double> y, RhsFn&& rhs) {
  const std::size_t n = y.size();
  Vector k1(n), k2(n), k3(n), k4(n), y_tmp(n);

  rhs(t, y, k1.span());

  for (std::size_t i = 0; i < n; ++i) {
    y_tmp[i] = y[i] + 0.5 * dt * k1[i];
  }
  rhs(t + 0.5 * dt, y_tmp.span(), k2.span());

  for (std::size_t i = 0; i < n; ++i) {
    y_tmp[i] = y[i] + 0.5 * dt * k2[i];
  }
  rhs(t + 0.5 * dt, y_tmp.span(), k3.span());

  for (std::size_t i = 0; i < n; ++i) {
    y_tmp[i] = y[i] + dt * k3[i];
  }
  rhs(t + dt, y_tmp.span(), k4.span());

  const double sixth = dt / 6.0;
  for (std::size_t i = 0; i < n; ++i) {
    y[i] += sixth * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
  }
}

}  // namespace redqueen::math
