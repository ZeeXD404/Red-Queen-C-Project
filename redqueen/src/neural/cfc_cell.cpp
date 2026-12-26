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
  b_f_ = math::Vector(cfg_.hidden_dim, 3.5);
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

  const double safe_dt = std::max(dt, 0.0);
  const double inv_tau = 1.0 / std::max(cfg_.base_tau, 1e-4);
  for (std::size_t i = 0; i < hid_d; ++i) {
    // Exponential continuous-time relaxation preserves exact h_out(dt -> 0+) = h_in continuously
    const double rate = math::softplus(f_raw[i]) * inv_tau;
    const double alpha = -std::expm1(-rate * safe_dt);
    const double decay = 1.0 - alpha;
    const double g = std::tanh(g_raw[i]);
    const double hh = std::tanh(hh_raw[i]);
    h_out[i] = decay * h_in[i] + alpha * (0.5 * (g + hh));
  }
}

void ContinuousTimeModel::eval_ltc_rk4_step(const math::Vector& input, double dt, const math::Vector& h_in,
                                            math::Vector& h_out) const {
  const std::size_t in_d = cfg_.input_dim;
  const std::size_t hid_d = cfg_.hidden_dim;
  std::copy(h_in.span().begin(), h_in.span().end(), h_out.span().begin());

  const double safe_dt = std::max(dt, 0.0);
  if (safe_dt == 0.0) {
    return;
  }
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

  // Zero-allocation RK4 substep scratch buffers
  math::Vector y_tmp(hid_d), k1(hid_d), k2(hid_d), k3(hid_d), k4(hid_d);
  auto eval_ode = [&](const math::Vector& y, math::Vector& dy) {
    for (std::size_t i = 0; i < hid_d; ++i) cat[in_d + i] = y[i];
    math::gemv(1.0, W_f_, cat.span(), 0.0, f_raw.span());
    math::add(f_raw.span(), b_f_.span(), f_raw.span());
    math::gemv(1.0, W_h_, cat.span(), 0.0, a_raw.span());
    math::add(a_raw.span(), b_h_.span(), a_raw.span());
    for (std::size_t i = 0; i < hid_d; ++i) {
      const double f_pos = math::softplus(f_raw[i]);
      const double A_target = std::tanh(a_raw[i]);
      dy[i] = -(inv_tau + f_pos) * y[i] + f_pos * A_target;
    }
  };

  for (std::size_t s = 0; s < substeps; ++s) {
    eval_ode(h_out, k1);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = h_out[i] + 0.5 * sub_dt * k1[i];
    eval_ode(y_tmp, k2);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = h_out[i] + 0.5 * sub_dt * k2[i];
    eval_ode(y_tmp, k3);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = h_out[i] + sub_dt * k3[i];
    eval_ode(y_tmp, k4);
    for (std::size_t i = 0; i < hid_d; ++i) {
      h_out[i] += (sub_dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
  }
}

void ContinuousTimeModel::step_from_state(const math::Vector& input, double dt,
                                          const math::Vector& h_in, math::Vector& h_out) const {
  if (input.size() != cfg_.input_dim || h_in.size() != cfg_.hidden_dim) {
    throw std::invalid_argument("ContinuousTimeModel::step_from_state: dimension mismatch");
  }
  if (!input.is_finite() || !h_in.is_finite() || !std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("ContinuousTimeModel::step_from_state: non-finite input/state or invalid dt");
  }
  if (h_out.size() != cfg_.hidden_dim) {
    h_out = math::Vector(cfg_.hidden_dim);
  }
  if (cfg_.mode == ContinuousCellMode::ClosedFormCfC) {
    eval_cfc_step(input, dt, h_in, h_out);
  } else {
    eval_ltc_rk4_step(input, dt, h_in, h_out);
  }
}

void ContinuousTimeModel::step(const math::Vector& input, double dt, math::Vector& out_state) {
  if (input.size() != cfg_.input_dim) {
    throw std::invalid_argument("ContinuousTimeModel::step: input dimension mismatch");
  }
  if (!input.is_finite() || !std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("ContinuousTimeModel::step: non-finite input or invalid dt");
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

void ContinuousTimeModel::learn_ltc_rk4_grad(const math::Vector& input, double dt,
                                               const math::Vector& h_prev,
                                               const math::Vector& dh_in, double lr_backbone) {
  const double safe_dt = std::max(dt, 0.0);
  if (safe_dt == 0.0 || lr_backbone <= 0.0) {
    return;
  }
  const std::size_t in_d = cfg_.input_dim;
  const std::size_t hid_d = cfg_.hidden_dim;
  const double inv_tau = 1.0 / std::max(cfg_.base_tau, 1e-4);

  for (std::size_t i = 0; i < in_d; ++i) concat_buf_[i] = input[i];
  math::Vector f_raw(hid_d), a_raw(hid_d);
  for (std::size_t i = 0; i < hid_d; ++i) concat_buf_[in_d + i] = h_prev[i];
  math::gemv(1.0, W_f_, concat_buf_.span(), 0.0, f_raw.span());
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

  // Store substep initial states (for very stiff dt > 256 substeps, trace final substeps after advancing)
  const std::size_t trace_steps = std::min<std::size_t>(substeps, 128);
  const std::size_t warmup_steps = substeps - trace_steps;

  math::Vector y = h_prev;
  math::Vector y_tmp(hid_d), k1(hid_d), k2(hid_d), k3(hid_d), k4(hid_d);
  auto eval_ode = [&](const math::Vector& state, math::Vector& dy) {
    for (std::size_t i = 0; i < hid_d; ++i) concat_buf_[in_d + i] = state[i];
    math::gemv(1.0, W_f_, concat_buf_.span(), 0.0, f_raw.span());
    math::add(f_raw.span(), b_f_.span(), f_raw.span());
    math::gemv(1.0, W_h_, concat_buf_.span(), 0.0, a_raw.span());
    math::add(a_raw.span(), b_h_.span(), a_raw.span());
    for (std::size_t i = 0; i < hid_d; ++i) {
      const double f_pos = math::softplus(f_raw[i]);
      const double A_target = std::tanh(a_raw[i]);
      dy[i] = -(inv_tau + f_pos) * state[i] + f_pos * A_target;
    }
  };

  for (std::size_t s = 0; s < warmup_steps; ++s) {
    eval_ode(y, k1);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = y[i] + 0.5 * sub_dt * k1[i];
    eval_ode(y_tmp, k2);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = y[i] + 0.5 * sub_dt * k2[i];
    eval_ode(y_tmp, k3);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = y[i] + sub_dt * k3[i];
    eval_ode(y_tmp, k4);
    for (std::size_t i = 0; i < hid_d; ++i) {
      y[i] += (sub_dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
  }

  std::vector<math::Vector> trace_y0;
  trace_y0.reserve(trace_steps);
  for (std::size_t s = 0; s < trace_steps; ++s) {
    trace_y0.push_back(y);
    eval_ode(y, k1);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = y[i] + 0.5 * sub_dt * k1[i];
    eval_ode(y_tmp, k2);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = y[i] + 0.5 * sub_dt * k2[i];
    eval_ode(y_tmp, k3);
    for (std::size_t i = 0; i < hid_d; ++i) y_tmp[i] = y[i] + sub_dt * k3[i];
    eval_ode(y_tmp, k4);
    for (std::size_t i = 0; i < hid_d; ++i) {
      y[i] += (sub_dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
  }

  math::Matrix dW_f(hid_d, in_d + hid_d, 0.0), dW_h(hid_d, in_d + hid_d, 0.0);
  math::Vector db_f(hid_d, 0.0), db_h(hid_d, 0.0);
  math::Vector dy_cur = dh_in;
  math::clip_norm(dy_cur.span(), 5.0);

  math::Vector y1(hid_d), y2(hid_d), y3(hid_d);
  math::Vector df(hid_d), da(hid_d), d_cat(in_d + hid_d);
  math::Vector dk4(hid_d), dk3(hid_d), dk2(hid_d), dk1(hid_d);
  math::Vector dy3(hid_d), dy2(hid_d), dy1(hid_d), dy0_k1(hid_d);

  auto vjp_stage = [&](const math::Vector& state, const math::Vector& dk, math::Vector& dy_state) {
    for (std::size_t i = 0; i < hid_d; ++i) concat_buf_[in_d + i] = state[i];
    math::gemv(1.0, W_f_, concat_buf_.span(), 0.0, f_raw.span());
    math::add(f_raw.span(), b_f_.span(), f_raw.span());
    math::gemv(1.0, W_h_, concat_buf_.span(), 0.0, a_raw.span());
    math::add(a_raw.span(), b_h_.span(), a_raw.span());
    for (std::size_t i = 0; i < hid_d; ++i) {
      const double f_pos = math::softplus(f_raw[i]);
      const double sig_f = math::sigmoid(f_raw[i]);
      const double A_target = std::tanh(a_raw[i]);
      df[i] = dk[i] * (A_target - state[i]) * sig_f;
      da[i] = dk[i] * f_pos * (1.0 - A_target * A_target);
      dy_state[i] = -(inv_tau + f_pos) * dk[i];
    }
    math::ger(1.0, df.span(), concat_buf_.span(), dW_f);
    math::add(db_f.span(), df.span(), db_f.span());
    math::ger(1.0, da.span(), concat_buf_.span(), dW_h);
    math::add(db_h.span(), da.span(), db_h.span());

    d_cat.zero();
    math::gemv_t(1.0, W_f_, df.span(), 0.0, d_cat.span());
    math::gemv_t(1.0, W_h_, da.span(), 1.0, d_cat.span());
    for (std::size_t i = 0; i < hid_d; ++i) {
      dy_state[i] += d_cat[in_d + i];
    }
  };

  for (std::size_t s = trace_steps; s-- > 0;) {
    const math::Vector& y0 = trace_y0[s];
    eval_ode(y0, k1);
    for (std::size_t i = 0; i < hid_d; ++i) y1[i] = y0[i] + 0.5 * sub_dt * k1[i];
    eval_ode(y1, k2);
    for (std::size_t i = 0; i < hid_d; ++i) y2[i] = y0[i] + 0.5 * sub_dt * k2[i];
    eval_ode(y2, k3);
    for (std::size_t i = 0; i < hid_d; ++i) y3[i] = y0[i] + sub_dt * k3[i];

    for (std::size_t i = 0; i < hid_d; ++i) dk4[i] = (sub_dt / 6.0) * dy_cur[i];
    vjp_stage(y3, dk4, dy3);

    for (std::size_t i = 0; i < hid_d; ++i) dk3[i] = (sub_dt / 3.0) * dy_cur[i] + sub_dt * dy3[i];
    vjp_stage(y2, dk3, dy2);

    for (std::size_t i = 0; i < hid_d; ++i) {
      dk2[i] = (sub_dt / 3.0) * dy_cur[i] + 0.5 * sub_dt * dy2[i];
    }
    vjp_stage(y1, dk2, dy1);

    for (std::size_t i = 0; i < hid_d; ++i) {
      dk1[i] = (sub_dt / 6.0) * dy_cur[i] + 0.5 * sub_dt * dy1[i];
    }
    vjp_stage(y0, dk1, dy0_k1);

    for (std::size_t i = 0; i < hid_d; ++i) {
      dy_cur[i] = dy_cur[i] + dy3[i] + dy2[i] + dy1[i] + dy0_k1[i];
    }
    math::clip_norm(dy_cur.span(), 10.0);
  }

  math::clip_norm(dW_f.span(), 5.0);
  math::clip_norm(db_f.span(), 5.0);
  math::clip_norm(dW_h.span(), 5.0);
  math::clip_norm(db_h.span(), 5.0);
  if (ewc_initialized_) {
    last_gW_f_ = dW_f;
    last_gb_f_ = db_f;
    last_gW_h_ = dW_h;
    last_gb_h_ = db_h;
    has_last_grad_ = true;
  }
  if (ewc_lambda_ > 0.0 && ewc_initialized_ && has_anchor_) {
    for (std::size_t i = 0; i < W_f_.size(); ++i) {
      W_f_.data()[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_W_f_.data()[i] * (W_f_.data()[i] - star_W_f_.data()[i]), -2.0, 2.0);
      W_h_.data()[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_W_h_.data()[i] * (W_h_.data()[i] - star_W_h_.data()[i]), -2.0, 2.0);
    }
    for (std::size_t i = 0; i < b_f_.size(); ++i) {
      b_f_[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_b_f_[i] * (b_f_[i] - star_b_f_[i]), -2.0, 2.0);
      b_h_[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_b_h_[i] * (b_h_[i] - star_b_h_[i]), -2.0, 2.0);
    }
  }
  math::axpy(-lr_backbone, dW_f.span(), W_f_.span());
  math::axpy(-lr_backbone, db_f.span(), b_f_.span());
  math::axpy(-lr_backbone, dW_h.span(), W_h_.span());
  math::axpy(-lr_backbone, db_h.span(), b_h_.span());
}

void ContinuousTimeModel::learn_from_state_grad(const math::Vector& input, double dt,
                                                  const math::Vector& h_prev,
                                                  const math::Vector& dh_in, double lr_backbone) {
  if (!std::isfinite(lr_backbone) || lr_backbone < 0.0 || !std::isfinite(dt) || dt < 0.0 ||
      !input.is_finite() || !h_prev.is_finite() || !dh_in.is_finite()) {
    throw std::invalid_argument("ContinuousTimeModel::learn_from_state_grad: non-finite input or invalid lr/dt");
  }
  if (lr_backbone <= 0.0) {
    return;
  }
  if (cfg_.mode == ContinuousCellMode::ExactRK4LTC) {
    learn_ltc_rk4_grad(input, dt, h_prev, dh_in, lr_backbone);
    return;
  }
  math::Vector dh = dh_in;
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

  const double safe_dt = std::max(dt, 0.0);
  const double inv_tau = 1.0 / std::max(cfg_.base_tau, 1e-4);
  math::Vector df(hid_d), dg(hid_d), dhh(hid_d);
  for (std::size_t i = 0; i < hid_d; ++i) {
    const double rate = math::softplus(f_raw[i]) * inv_tau;
    const double d_rate = math::sigmoid(f_raw[i]) * inv_tau;
    const double alpha = -std::expm1(-rate * safe_dt);
    const double decay = 1.0 - alpha;

    const double g = std::tanh(g_raw[i]);
    const double hh = std::tanh(hh_raw[i]);
    const double target_h = 0.5 * (g + hh);

    dg[i] = dh[i] * alpha * 0.5 * (1.0 - g * g);
    dhh[i] = dh[i] * alpha * 0.5 * (1.0 - hh * hh);
    df[i] = dh[i] * (target_h - h_prev[i]) * (decay * safe_dt) * d_rate;
  }

  if (ewc_initialized_) {
    last_gW_f_.zero();
    last_gW_g_.zero();
    last_gW_h_.zero();
    math::ger(1.0, df.span(), concat_buf_.span(), last_gW_f_);
    last_gb_f_ = df;
    math::ger(1.0, dg.span(), concat_buf_.span(), last_gW_g_);
    last_gb_g_ = dg;
    math::ger(1.0, dhh.span(), concat_buf_.span(), last_gW_h_);
    last_gb_h_ = dhh;
    has_last_grad_ = true;
  }
  if (ewc_lambda_ > 0.0 && ewc_initialized_ && has_anchor_) {
    for (std::size_t i = 0; i < W_f_.size(); ++i) {
      W_f_.data()[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_W_f_.data()[i] * (W_f_.data()[i] - star_W_f_.data()[i]), -2.0, 2.0);
      W_g_.data()[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_W_g_.data()[i] * (W_g_.data()[i] - star_W_g_.data()[i]), -2.0, 2.0);
      W_h_.data()[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_W_h_.data()[i] * (W_h_.data()[i] - star_W_h_.data()[i]), -2.0, 2.0);
    }
    for (std::size_t i = 0; i < b_f_.size(); ++i) {
      b_f_[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_b_f_[i] * (b_f_[i] - star_b_f_[i]), -2.0, 2.0);
      b_g_[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_b_g_[i] * (b_g_[i] - star_b_g_[i]), -2.0, 2.0);
      b_h_[i] -= lr_backbone * std::clamp(ewc_lambda_ * omega_b_h_[i] * (b_h_[i] - star_b_h_[i]), -2.0, 2.0);
    }
  }

  math::ger(-lr_backbone, df.span(), concat_buf_.span(), W_f_);
  math::axpy(-lr_backbone, df.span(), b_f_.span());
  math::ger(-lr_backbone, dg.span(), concat_buf_.span(), W_g_);
  math::axpy(-lr_backbone, dg.span(), b_g_.span());
  math::ger(-lr_backbone, dhh.span(), concat_buf_.span(), W_h_);
  math::axpy(-lr_backbone, dhh.span(), b_h_.span());
}

double ContinuousTimeModel::online_learn_step(const math::Vector& input, double dt, const math::Vector& target,
                                              double lr_readout, double lr_backbone) {
  if (target.size() != cfg_.output_dim) {
    throw std::invalid_argument("ContinuousTimeModel::online_learn_step: target dimension mismatch");
  }
  if (!input.is_finite() || !target.is_finite() || !std::isfinite(dt) || dt < 0.0 ||
      !std::isfinite(lr_readout) || lr_readout < 0.0 ||
      !std::isfinite(lr_backbone) || lr_backbone < 0.0) {
    throw std::invalid_argument("ContinuousTimeModel::online_learn_step: non-finite input or invalid lr/dt");
  }
  math::Vector pred(cfg_.output_dim);
  math::Vector h_prev = h_;
  predict_output(input, dt, pred);

  math::Vector err(cfg_.output_dim);
  math::sub(pred.span(), target.span(), err.span());
  const double loss = 0.5 * math::dot(err.span(), err.span());

  math::clip_norm(err.span(), 5.0);
  if (lr_backbone > 0.0) {
    math::Vector dh(cfg_.hidden_dim, 0.0);
    math::gemv_t(1.0, W_out_, err.span(), 0.0, dh.span());
    learn_from_state_grad(input, dt, h_prev, dh, lr_backbone);
  }
  if (ewc_initialized_) {
    last_gW_out_.zero();
    math::ger(1.0, err.span(), h_.span(), last_gW_out_);
    last_gb_out_ = err;
    has_last_grad_ = true;
  }
  if (ewc_lambda_ > 0.0 && ewc_initialized_ && has_anchor_) {
    for (std::size_t i = 0; i < W_out_.size(); ++i) {
      W_out_.data()[i] -= lr_readout * std::clamp(ewc_lambda_ * omega_W_out_.data()[i] * (W_out_.data()[i] - star_W_out_.data()[i]), -2.0, 2.0);
    }
    for (std::size_t i = 0; i < b_out_.size(); ++i) {
      b_out_[i] -= lr_readout * std::clamp(ewc_lambda_ * omega_b_out_[i] * (b_out_[i] - star_b_out_[i]), -2.0, 2.0);
    }
  }
  math::ger(-lr_readout, err.span(), h_.span(), W_out_);
  math::axpy(-lr_readout, err.span(), b_out_.span());

  return loss;
}

void ContinuousTimeModel::CfcParamGrads::zero() {
  dW_f.zero();
  dW_g.zero();
  dW_h.zero();
  db_f.zero();
  db_g.zero();
  db_h.zero();
}

ContinuousTimeModel::CfcParamGrads ContinuousTimeModel::make_zero_grads() const {
  const std::size_t hid = cfg_.hidden_dim;
  const std::size_t in_cat = cfg_.input_dim + hid;
  CfcParamGrads g;
  g.dW_f = math::Matrix(hid, in_cat, 0.0);
  g.dW_g = math::Matrix(hid, in_cat, 0.0);
  g.dW_h = math::Matrix(hid, in_cat, 0.0);
  g.db_f = math::Vector(hid, 0.0);
  g.db_g = math::Vector(hid, 0.0);
  g.db_h = math::Vector(hid, 0.0);
  return g;
}

void ContinuousTimeModel::eval_cfc_cached(const math::Vector& input, double dt, const math::Vector& h_in,
                                          math::Vector& h_out, CfcStepCache& cache) const {
  if (!input.is_finite() || !h_in.is_finite() || !std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("ContinuousTimeModel::eval_cfc_cached: non-finite input/state or invalid dt");
  }
  const std::size_t in_d = cfg_.input_dim;
  const std::size_t hid_d = cfg_.hidden_dim;
  cache.dt = std::max(dt, 0.0);
  cache.h_in = h_in;
  cache.cat = math::Vector(in_d + hid_d);
  for (std::size_t i = 0; i < in_d; ++i) cache.cat[i] = input[i];
  for (std::size_t i = 0; i < hid_d; ++i) cache.cat[in_d + i] = h_in[i];

  cache.f_raw = math::Vector(hid_d);
  math::Vector g_raw(hid_d), hh_raw(hid_d);
  math::gemv(1.0, W_f_, cache.cat.span(), 0.0, cache.f_raw.span());
  math::add(cache.f_raw.span(), b_f_.span(), cache.f_raw.span());

  math::gemv(1.0, W_g_, cache.cat.span(), 0.0, g_raw.span());
  math::add(g_raw.span(), b_g_.span(), g_raw.span());

  math::gemv(1.0, W_h_, cache.cat.span(), 0.0, hh_raw.span());
  math::add(hh_raw.span(), b_h_.span(), hh_raw.span());

  cache.g = math::Vector(hid_d);
  cache.hh = math::Vector(hid_d);
  cache.time_gate = math::Vector(hid_d);
  if (h_out.size() != hid_d) h_out = math::Vector(hid_d);

  const double inv_tau = 1.0 / std::max(cfg_.base_tau, 1e-4);
  for (std::size_t i = 0; i < hid_d; ++i) {
    const double rate = math::softplus(cache.f_raw[i]) * inv_tau;
    const double alpha = -std::expm1(-rate * cache.dt);
    const double decay = 1.0 - alpha;
    const double gv = std::tanh(g_raw[i]);
    const double hhv = std::tanh(hh_raw[i]);
    cache.time_gate[i] = alpha;
    cache.g[i] = gv;
    cache.hh[i] = hhv;
    h_out[i] = decay * h_in[i] + alpha * (0.5 * (gv + hhv));
  }
}

void ContinuousTimeModel::accum_cfc_grad(const CfcStepCache& cache, const math::Vector& dh_out,
                                         CfcParamGrads& grads, math::Vector& d_input,
                                         math::Vector& d_h_in) const {
  const std::size_t in_d = cfg_.input_dim;
  const std::size_t hid_d = cfg_.hidden_dim;
  const double inv_tau = 1.0 / std::max(cfg_.base_tau, 1e-4);
  math::Vector df(hid_d), dg(hid_d), dhh(hid_d);
  for (std::size_t i = 0; i < hid_d; ++i) {
    const double alpha = cache.time_gate[i];
    const double decay = 1.0 - alpha;
    const double gv = cache.g[i];
    const double hhv = cache.hh[i];
    const double d_rate = math::sigmoid(cache.f_raw[i]) * inv_tau;
    const double target_h = 0.5 * (gv + hhv);
    dg[i] = dh_out[i] * alpha * 0.5 * (1.0 - gv * gv);
    dhh[i] = dh_out[i] * alpha * 0.5 * (1.0 - hhv * hhv);
    df[i] = dh_out[i] * (target_h - cache.h_in[i]) * (decay * cache.dt) * d_rate;
  }

  math::ger(1.0, df.span(), cache.cat.span(), grads.dW_f);
  math::add(grads.db_f.span(), df.span(), grads.db_f.span());
  math::ger(1.0, dg.span(), cache.cat.span(), grads.dW_g);
  math::add(grads.db_g.span(), dg.span(), grads.db_g.span());
  math::ger(1.0, dhh.span(), cache.cat.span(), grads.dW_h);
  math::add(grads.db_h.span(), dhh.span(), grads.db_h.span());

  math::Vector d_cat(in_d + hid_d, 0.0);
  math::gemv_t(1.0, W_f_, df.span(), 0.0, d_cat.span());
  math::gemv_t(1.0, W_g_, dg.span(), 1.0, d_cat.span());
  math::gemv_t(1.0, W_h_, dhh.span(), 1.0, d_cat.span());

  d_input = math::Vector(in_d);
  d_h_in = math::Vector(hid_d);
  for (std::size_t i = 0; i < in_d; ++i) d_input[i] = d_cat[i];
  for (std::size_t i = 0; i < hid_d; ++i) {
    const double decay = 1.0 - cache.time_gate[i];
    d_h_in[i] = d_cat[in_d + i] + dh_out[i] * decay;
  }
}

void ContinuousTimeModel::apply_adam_grads(const CfcParamGrads& grads, double lr, double weight_decay) {
  if (adam_step_ == 0) {
    const std::size_t hid = cfg_.hidden_dim;
    const std::size_t in_cat = cfg_.input_dim + hid;
    mW_f_ = math::Matrix(hid, in_cat, 0.0); vW_f_ = math::Matrix(hid, in_cat, 0.0);
    mW_g_ = math::Matrix(hid, in_cat, 0.0); vW_g_ = math::Matrix(hid, in_cat, 0.0);
    mW_h_ = math::Matrix(hid, in_cat, 0.0); vW_h_ = math::Matrix(hid, in_cat, 0.0);
    mb_f_ = math::Vector(hid, 0.0); vb_f_ = math::Vector(hid, 0.0);
    mb_g_ = math::Vector(hid, 0.0); vb_g_ = math::Vector(hid, 0.0);
    mb_h_ = math::Vector(hid, 0.0); vb_h_ = math::Vector(hid, 0.0);
  }
  ++adam_step_;
  constexpr double b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const double bc1 = 1.0 - std::pow(b1, static_cast<double>(adam_step_));
  const double bc2 = 1.0 - std::pow(b2, static_cast<double>(adam_step_));

  auto upd_vec = [&](std::span<double> w, std::span<const double> g, std::span<double> m,
                     std::span<double> v, double wd,
                     const double* om_ptr, const double* st_ptr) {
    for (std::size_t i = 0; i < w.size(); ++i) {
      if (!std::isfinite(g[i]) || !std::isfinite(w[i])) continue;
      const double ewc_g =
          (om_ptr && st_ptr && ewc_lambda_ > 0.0 && has_anchor_)
              ? std::clamp(ewc_lambda_ * om_ptr[i] * (w[i] - st_ptr[i]), -2.0, 2.0)
              : 0.0;
      const double gi = std::clamp(g[i] + ewc_g, -5.0, 5.0);
      m[i] = b1 * m[i] + (1.0 - b1) * gi;
      v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
      const double mh = m[i] / bc1;
      const double vh = v[i] / bc2;
      // Decoupled AdamW update
      w[i] -= lr * (mh / (std::sqrt(vh) + eps) + wd * w[i]);
    }
  };
  auto upd_mat = [&](math::Matrix& w, const math::Matrix& g, math::Matrix& m, math::Matrix& v,
                     const math::Matrix* om, const math::Matrix* st) {
    upd_vec(w.span(), g.span(), m.span(), v.span(), weight_decay,
            (ewc_initialized_ && om) ? om->data() : nullptr,
            (ewc_initialized_ && st) ? st->data() : nullptr);
  };

  if (ewc_initialized_) {
    last_gW_f_ = grads.dW_f;
    last_gW_g_ = grads.dW_g;
    last_gW_h_ = grads.dW_h;
    last_gb_f_ = grads.db_f;
    last_gb_g_ = grads.db_g;
    last_gb_h_ = grads.db_h;
    has_last_grad_ = true;
  }

  upd_mat(W_f_, grads.dW_f, mW_f_, vW_f_, &omega_W_f_, &star_W_f_);
  upd_mat(W_g_, grads.dW_g, mW_g_, vW_g_, &omega_W_g_, &star_W_g_);
  upd_mat(W_h_, grads.dW_h, mW_h_, vW_h_, &omega_W_h_, &star_W_h_);
  upd_vec(b_f_.span(), grads.db_f.span(), mb_f_.span(), vb_f_.span(), 0.0,
          ewc_initialized_ ? omega_b_f_.span().data() : nullptr,
          ewc_initialized_ ? star_b_f_.span().data() : nullptr);
  upd_vec(b_g_.span(), grads.db_g.span(), mb_g_.span(), vb_g_.span(), 0.0,
          ewc_initialized_ ? omega_b_g_.span().data() : nullptr,
          ewc_initialized_ ? star_b_g_.span().data() : nullptr);
  upd_vec(b_h_.span(), grads.db_h.span(), mb_h_.span(), vb_h_.span(), 0.0,
          ewc_initialized_ ? omega_b_h_.span().data() : nullptr,
          ewc_initialized_ ? star_b_h_.span().data() : nullptr);
}

void ContinuousTimeModel::ensure_ewc_buffers() {
  if (ewc_initialized_) return;
  const std::size_t hid = cfg_.hidden_dim;
  const std::size_t in_cat = cfg_.input_dim + hid;
  omega_W_f_ = math::Matrix(hid, in_cat, 0.0);
  omega_W_g_ = math::Matrix(hid, in_cat, 0.0);
  omega_W_h_ = math::Matrix(hid, in_cat, 0.0);
  omega_W_out_ = math::Matrix(cfg_.output_dim, hid, 0.0);
  omega_b_f_ = math::Vector(hid, 0.0);
  omega_b_g_ = math::Vector(hid, 0.0);
  omega_b_h_ = math::Vector(hid, 0.0);
  omega_b_out_ = math::Vector(cfg_.output_dim, 0.0);

  star_W_f_ = W_f_;
  star_W_g_ = W_g_;
  star_W_h_ = W_h_;
  star_W_out_ = W_out_;
  star_b_f_ = b_f_;
  star_b_g_ = b_g_;
  star_b_h_ = b_h_;
  star_b_out_ = b_out_;

  last_gW_f_ = math::Matrix(hid, in_cat, 0.0);
  last_gW_g_ = math::Matrix(hid, in_cat, 0.0);
  last_gW_h_ = math::Matrix(hid, in_cat, 0.0);
  last_gW_out_ = math::Matrix(cfg_.output_dim, hid, 0.0);
  last_gb_f_ = math::Vector(hid, 0.0);
  last_gb_g_ = math::Vector(hid, 0.0);
  last_gb_h_ = math::Vector(hid, 0.0);
  last_gb_out_ = math::Vector(cfg_.output_dim, 0.0);
  ewc_initialized_ = true;
}

void ContinuousTimeModel::set_ewc_lambda(double lambda) {
  if (!std::isfinite(lambda) || lambda < 0.0) {
    throw std::invalid_argument("ContinuousTimeModel::set_ewc_lambda: invalid lambda");
  }
  ewc_lambda_ = lambda;
  if (ewc_lambda_ > 0.0) {
    ensure_ewc_buffers();
  }
}

void ContinuousTimeModel::accumulate_importance(double decay) {
  if (!std::isfinite(decay) || decay < 0.0 || decay >= 1.0) return;
  ensure_ewc_buffers();
  if (!has_last_grad_) return;
  const double alpha = 1.0 - decay;
  auto acc = [&](std::span<double> om, std::span<const double> g) {
    for (std::size_t i = 0; i < om.size(); ++i) {
      const double g2 = std::min(16.0, g[i] * g[i]);
      om[i] = std::min(50.0, decay * om[i] + alpha * g2);
    }
  };
  acc(omega_W_f_.span(), last_gW_f_.span());
  acc(omega_W_g_.span(), last_gW_g_.span());
  acc(omega_W_h_.span(), last_gW_h_.span());
  acc(omega_W_out_.span(), last_gW_out_.span());
  acc(omega_b_f_.span(), last_gb_f_.span());
  acc(omega_b_g_.span(), last_gb_g_.span());
  acc(omega_b_h_.span(), last_gb_h_.span());
  acc(omega_b_out_.span(), last_gb_out_.span());
}

void ContinuousTimeModel::snapshot_consolidation_anchor(double ema_blend) {
  if (!std::isfinite(ema_blend)) return;
  const double b = std::clamp(ema_blend, 0.0, 1.0);
  ensure_ewc_buffers();
  auto snap = [&](std::span<double> st, std::span<const double> w) {
    for (std::size_t i = 0; i < st.size(); ++i) {
      st[i] = (!has_anchor_ || b >= 1.0) ? w[i] : ((1.0 - b) * st[i] + b * w[i]);
    }
  };
  snap(star_W_f_.span(), W_f_.span());
  snap(star_W_g_.span(), W_g_.span());
  snap(star_W_h_.span(), W_h_.span());
  snap(star_W_out_.span(), W_out_.span());
  snap(star_b_f_.span(), b_f_.span());
  snap(star_b_g_.span(), b_g_.span());
  snap(star_b_h_.span(), b_h_.span());
  snap(star_b_out_.span(), b_out_.span());
  has_anchor_ = true;
}

void ContinuousTimeModel::clear_importance() {
  if (!ewc_initialized_) return;
  omega_W_f_.zero();
  omega_W_g_.zero();
  omega_W_h_.zero();
  omega_W_out_.zero();
  omega_b_f_.zero();
  omega_b_g_.zero();
  omega_b_h_.zero();
  omega_b_out_.zero();
  has_anchor_ = false;
  has_last_grad_ = false;
}

double ContinuousTimeModel::fisher_importance_sum() const noexcept {
  if (!ewc_initialized_) return 0.0;
  double s = 0.0;
  for (double v : omega_W_f_.span()) s += v;
  for (double v : omega_W_g_.span()) s += v;
  for (double v : omega_W_h_.span()) s += v;
  for (double v : omega_W_out_.span()) s += v;
  for (double v : omega_b_f_.span()) s += v;
  for (double v : omega_b_g_.span()) s += v;
  for (double v : omega_b_h_.span()) s += v;
  for (double v : omega_b_out_.span()) s += v;
  return s;
}

void ContinuousTimeModel::restore_hidden_state(const math::Vector& saved_h) {
  if (saved_h.size() != cfg_.hidden_dim || !saved_h.is_finite()) {
    throw std::invalid_argument("ContinuousTimeModel::restore_hidden_state: invalid state");
  }
  std::copy(saved_h.span().begin(), saved_h.span().end(), h_.span().begin());
}

double ContinuousTimeModel::consolidate_replay_step(const math::Vector& input, double dt,
                                                     const math::Vector& target, double lr_readout,
                                                     double lr_backbone, bool preserve_live_state) {
  math::Vector saved_h;
  if (preserve_live_state) {
    saved_h = h_;
    reset_state();
  }
  const double loss = online_learn_step(input, dt, target, lr_readout, lr_backbone);
  if (preserve_live_state) {
    h_ = std::move(saved_h);
  }
  return loss;
}

}  // namespace redqueen::neural
