#include "redqueen/neural/cfc_cell.hpp"

#include "redqueen/math/activations.hpp"
#include "redqueen/math/calculus.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace redqueen::neural {

ContinuousTimeModel::ContinuousTimeModel(const ContinuousCellConfig& cfg)
    : cfg_(cfg), rng_(cfg.seed) {
  if (cfg_.input_dim == 0 || cfg_.hidden_dim == 0 || cfg_.output_dim == 0) {
    throw std::invalid_argument("ContinuousTimeModel dimensions must be > 0");
  }
  const std::size_t in_cat = cfg_.input_dim + cfg_.hidden_dim;
  W_f_ = math::Matrix::xavier_normal(cfg_.hidden_dim, in_cat, rng_);
  W_g_ = math::Matrix::xavier_normal(cfg_.hidden_dim, in_cat, rng_);
  W_h_ = math::Matrix::xavier_normal(cfg_.hidden_dim, in_cat, rng_);
  b_f_ = math::Vector(cfg_.hidden_dim, 0.0);
  b_g_ = math::Vector(cfg_.hidden_dim, 0.0);
  b_h_ = math::Vector(cfg_.hidden_dim, 0.0);

  W_out_ = math::Matrix::xavier_normal(cfg_.output_dim, cfg_.hidden_dim, rng_);
  b_out_ = math::Vector(cfg_.output_dim, 0.0);

  h_ = math::Vector(cfg_.hidden_dim, 0.0);
  h_next_ = math::Vector(cfg_.hidden_dim, 0.0);
  concat_buf_ = math::Vector(in_cat, 0.0);
}

void ContinuousTimeModel::reset_state() {
  h_.zero();
}

void ContinuousTimeModel::eval_cfc_step(const math::Vector& input, double dt, const math::Vector& h_in,
                                        math::Vector& h_out) const {
  const std::size_t in_d = cfg_.input_dim;
  const std::size_t hid_d = cfg_.hidden_dim;
  math::Vector cat(in_d + hid_d);
  for (std::size_t i = 0; i < in_d; ++i) cat[i] = input[i];
  for (std::size_t i = 0; i < hid_d; ++i) cat[in_d + i] = h_in[i];

  math::Vector f_raw(hid_d), g_raw(hid_d), hh_raw(hid_d);
  math::gemv(1.0, W_f_, cat.span(), 0.0, f_raw.span());
  math::add(f_raw.span(), b_f_.span(), f_raw.span());

  math::gemv(1.0, W_g_, cat.span(), 0.0, g_raw.span());
  math::add(g_raw.span(), b_g_.span(), g_raw.span());

  math::gemv(1.0, W_h_, cat.span(), 0.0, hh_raw.span());
  math::add(hh_raw.span(), b_h_.span(), hh_raw.span());

  const double safe_dt = std::max(dt, 1e-6);
  for (std::size_t i = 0; i < hid_d; ++i) {
    // Positive time-decay rate via softplus, closed-form interpolation sigma(-f * dt)
    const double rate = math::softplus(f_raw[i]);
    const double time_gate = math::sigmoid(-rate * safe_dt);
    const double g = std::tanh(g_raw[i]);
    const double hh = std::tanh(hh_raw[i]);
    h_out[i] = time_gate * g + (1.0 - time_gate) * hh;
  }
}

void ContinuousTimeModel::eval_ltc_rk4_step(const math::Vector& input, double dt, const math::Vector& h_in,
                                            math::Vector& h_out) const {
  const std::size_t in_d = cfg_.input_dim;
  const std::size_t hid_d = cfg_.hidden_dim;
  std::copy(h_in.span().begin(), h_in.span().end(), h_out.span().begin());

  const double safe_dt = std::max(dt, 1e-6);
  const double inv_tau = 1.0 / std::max(cfg_.base_tau, 1e-4);

  math::Vector cat(in_d + hid_d);
  for (std::size_t i = 0; i < in_d; ++i) cat[i] = input[i];
  math::Vector f_raw(hid_d), a_raw(hid_d);

  // Estimate initial stiffness lambda_max = inv_tau + max(softplus(f_raw)) for RK4 stability
  for (std::size_t i = 0; i < hid_d; ++i) cat[in_d + i] = h_out[i];
  math::gemv(1.0, W_f_, cat.span(), 0.0, f_raw.span());
  math::add(f_raw.span(), b_f_.span(), f_raw.span());
  double max_stiff = inv_tau;
  for (std::size_t i = 0; i < hid_d; ++i) {
    max_stiff = std::max(max_stiff, inv_tau + math::softplus(f_raw[i]));
  }
  const std::size_t stability_substeps =
      static_cast<std::size_t>(std::ceil(safe_dt * max_stiff * 2.5));
  const std::size_t substeps = std::clamp(std::max(cfg_.rk4_substeps, stability_substeps),
                                          std::size_t{1}, std::size_t{4096});
  const double sub_dt = safe_dt / static_cast<double>(substeps);

  double t = 0.0;
  for (std::size_t s = 0; s < substeps; ++s) {
    math::rk4_step(t, sub_dt, h_out.span(), [&](double, std::span<const double> y, std::span<double> dy) {
      for (std::size_t i = 0; i < hid_d; ++i) cat[in_d + i] = y[i];
      math::gemv(1.0, W_f_, cat.span(), 0.0, f_raw.span());
      math::add(f_raw.span(), b_f_.span(), f_raw.span());
      math::gemv(1.0, W_h_, cat.span(), 0.0, a_raw.span());
      math::add(a_raw.span(), b_h_.span(), a_raw.span());
      for (std::size_t i = 0; i < hid_d; ++i) {
        const double f_pos = math::softplus(f_raw[i]);
        const double A_target = std::tanh(a_raw[i]);
        // Hasani et al. (2021) LTC ODE: dh/dt = -(1/tau + f(h, I)) * h + f(h, I) * A
        dy[i] = -(inv_tau + f_pos) * y[i] + f_pos * A_target;
      }
    });
    t += sub_dt;
  }
}

void ContinuousTimeModel::step(const math::Vector& input, double dt, math::Vector& out_state) {
  if (input.size() != cfg_.input_dim) {
    throw std::invalid_argument("ContinuousTimeModel::step: input dimension mismatch");
  }
  if (cfg_.mode == ContinuousCellMode::ClosedFormCfC) {
    eval_cfc_step(input, dt, h_, h_next_);
  } else {
    eval_ltc_rk4_step(input, dt, h_, h_next_);
  }
  std::copy(h_next_.span().begin(), h_next_.span().end(), h_.span().begin());
  if (out_state.size() != cfg_.hidden_dim) {
    out_state = math::Vector(cfg_.hidden_dim);
  }
  std::copy(h_.span().begin(), h_.span().end(), out_state.span().begin());
}

void ContinuousTimeModel::predict_output(const math::Vector& input, double dt, math::Vector& out_pred) {
  step(input, dt, h_next_);
  if (out_pred.size() != cfg_.output_dim) {
    out_pred = math::Vector(cfg_.output_dim);
  }
  math::gemv(1.0, W_out_, h_.span(), 0.0, out_pred.span());
  math::add(out_pred.span(), b_out_.span(), out_pred.span());
}

double ContinuousTimeModel::online_learn_step(const math::Vector& input, double dt, const math::Vector& target,
                                              double lr_readout, double lr_backbone) {
  if (target.size() != cfg_.output_dim) {
    throw std::invalid_argument("ContinuousTimeModel::online_learn_step: target dimension mismatch");
  }
  math::Vector pred(cfg_.output_dim);
  math::Vector h_prev = h_;
  predict_output(input, dt, pred);

  math::Vector err(cfg_.output_dim);
  math::sub(pred.span(), target.span(), err.span());
  const double loss = 0.5 * math::dot(err.span(), err.span());

  // 1) Exact local gradient descent on readout layer (W_out, b_out)
  math::clip_norm(err.span(), 5.0);
  math::ger(-lr_readout, err.span(), h_.span(), W_out_);
  math::axpy(-lr_readout, err.span(), b_out_.span());

  // 2) Exact spatial gradient back-projected into current CfC gates (local single-step chain rule)
  if (lr_backbone > 0.0 && cfg_.mode == ContinuousCellMode::ClosedFormCfC) {
    math::Vector dh(cfg_.hidden_dim, 0.0);
    math::gemv_t(1.0, W_out_, err.span(), 0.0, dh.span());
    math::clip_norm(dh.span(), 5.0);

    const std::size_t in_d = cfg_.input_dim;
    const std::size_t hid_d = cfg_.hidden_dim;
    for (std::size_t i = 0; i < in_d; ++i) concat_buf_[i] = input[i];
    for (std::size_t i = 0; i < hid_d; ++i) concat_buf_[in_d + i] = h_prev[i];

    math::Vector f_raw(hid_d), g_raw(hid_d), hh_raw(hid_d);
    math::gemv(1.0, W_f_, concat_buf_.span(), 0.0, f_raw.span());
    math::add(f_raw.span(), b_f_.span(), f_raw.span());
    math::gemv(1.0, W_g_, concat_buf_.span(), 0.0, g_raw.span());
    math::add(g_raw.span(), b_g_.span(), g_raw.span());
    math::gemv(1.0, W_h_, concat_buf_.span(), 0.0, hh_raw.span());
    math::add(hh_raw.span(), b_h_.span(), hh_raw.span());

    const double safe_dt = std::max(dt, 1e-6);
    math::Vector df(hid_d), dg(hid_d), dhh(hid_d);
    for (std::size_t i = 0; i < hid_d; ++i) {
      const double rate = math::softplus(f_raw[i]);
      const double d_rate = math::sigmoid(f_raw[i]);
      const double time_gate = math::sigmoid(-rate * safe_dt);
      const double d_time_gate = time_gate * (1.0 - time_gate);

      const double g = std::tanh(g_raw[i]);
      const double hh = std::tanh(hh_raw[i]);

      dg[i] = dh[i] * time_gate * (1.0 - g * g);
      dhh[i] = dh[i] * (1.0 - time_gate) * (1.0 - hh * hh);
      df[i] = dh[i] * (g - hh) * d_time_gate * (-safe_dt) * d_rate;
    }

    math::ger(-lr_backbone, df.span(), concat_buf_.span(), W_f_);
    math::axpy(-lr_backbone, df.span(), b_f_.span());
    math::ger(-lr_backbone, dg.span(), concat_buf_.span(), W_g_);
    math::axpy(-lr_backbone, dg.span(), b_g_.span());
    math::ger(-lr_backbone, dhh.span(), concat_buf_.span(), W_h_);
    math::axpy(-lr_backbone, dhh.span(), b_h_.span());
  }

  return loss;
}

}  // namespace redqueen::neural
