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

void ContinuousTimeModel::learn_from_state_grad(const math::Vector& input, double dt,
                                                  const math::Vector& h_prev,
                                                  const math::Vector& dh_in, double lr_backbone) {
  if (!std::isfinite(lr_backbone) || lr_backbone < 0.0 || !std::isfinite(dt) || dt < 0.0 ||
      !input.is_finite() || !h_prev.is_finite() || !dh_in.is_finite()) {
    throw std::invalid_argument("ContinuousTimeModel::learn_from_state_grad: non-finite input or invalid lr/dt");
  }
  if (lr_backbone <= 0.0 || cfg_.mode != ContinuousCellMode::ClosedFormCfC) {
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
  math::ger(-lr_readout, err.span(), h_.span(), W_out_);
  math::axpy(-lr_readout, err.span(), b_out_.span());

  if (lr_backbone > 0.0 && cfg_.mode == ContinuousCellMode::ClosedFormCfC) {
    math::Vector dh(cfg_.hidden_dim, 0.0);
    math::gemv_t(1.0, W_out_, err.span(), 0.0, dh.span());
    learn_from_state_grad(input, dt, h_prev, dh, lr_backbone);
  }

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
  cache.dt = std::max(dt, 1e-6);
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

  for (std::size_t i = 0; i < hid_d; ++i) {
    const double rate = math::softplus(cache.f_raw[i]);
    const double tg = math::sigmoid(-rate * cache.dt);
    const double gv = std::tanh(g_raw[i]);
    const double hhv = std::tanh(hh_raw[i]);
    cache.time_gate[i] = tg;
    cache.g[i] = gv;
    cache.hh[i] = hhv;
    h_out[i] = tg * gv + (1.0 - tg) * hhv;
  }
}

void ContinuousTimeModel::accum_cfc_grad(const CfcStepCache& cache, const math::Vector& dh_out,
                                         CfcParamGrads& grads, math::Vector& d_input,
                                         math::Vector& d_h_in) const {
  const std::size_t in_d = cfg_.input_dim;
  const std::size_t hid_d = cfg_.hidden_dim;
  math::Vector df(hid_d), dg(hid_d), dhh(hid_d);
  for (std::size_t i = 0; i < hid_d; ++i) {
    const double tg = cache.time_gate[i];
    const double gv = cache.g[i];
    const double hhv = cache.hh[i];
    const double d_tg = tg * (1.0 - tg);
    const double d_rate = math::sigmoid(cache.f_raw[i]);
    dg[i] = dh_out[i] * tg * (1.0 - gv * gv);
    dhh[i] = dh_out[i] * (1.0 - tg) * (1.0 - hhv * hhv);
    df[i] = dh_out[i] * (gv - hhv) * d_tg * (-cache.dt) * d_rate;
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
  for (std::size_t i = 0; i < hid_d; ++i) d_h_in[i] = d_cat[in_d + i];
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
                     std::span<double> v, double wd) {
    for (std::size_t i = 0; i < w.size(); ++i) {
      const double gi = std::clamp(g[i], -5.0, 5.0) + wd * w[i];
      m[i] = b1 * m[i] + (1.0 - b1) * gi;
      v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
      const double mh = m[i] / bc1;
      const double vh = v[i] / bc2;
      w[i] -= lr * mh / (std::sqrt(vh) + eps);
    }
  };
  auto upd_mat = [&](math::Matrix& w, const math::Matrix& g, math::Matrix& m, math::Matrix& v) {
    upd_vec(w.span(), g.span(), m.span(), v.span(), weight_decay);
  };

  upd_mat(W_f_, grads.dW_f, mW_f_, vW_f_);
  upd_mat(W_g_, grads.dW_g, mW_g_, vW_g_);
  upd_mat(W_h_, grads.dW_h, mW_h_, vW_h_);
  upd_vec(b_f_.span(), grads.db_f.span(), mb_f_.span(), vb_f_.span(), 0.0);
  upd_vec(b_g_.span(), grads.db_g.span(), mb_g_.span(), vb_g_.span(), 0.0);
  upd_vec(b_h_.span(), grads.db_h.span(), mb_h_.span(), vb_h_.span(), 0.0);
}

}  // namespace redqueen::neural
