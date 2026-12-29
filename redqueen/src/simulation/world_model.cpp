#include "redqueen/simulation/world_model.hpp"

#include "redqueen/math/activations.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>

namespace redqueen::simulation {

namespace {

neural::ContinuousCellConfig make_cfc_cfg(const WorldModelConfig& cfg) {
  neural::ContinuousCellConfig c;
  c.input_dim = cfg.stoch_dim + cfg.action_dim;
  c.hidden_dim = cfg.det_dim;
  c.output_dim = 1;
  c.mode = neural::ContinuousCellMode::ClosedFormCfC;
  c.seed = cfg.seed + 11;
  return c;
}

}  // namespace

LatentWorldModel::LatentWorldModel(const WorldModelConfig& cfg)
    : cfg_(cfg), rng_(cfg.seed), det_core_(make_cfc_cfg(cfg)) {
  if (cfg_.obs_dim == 0 || cfg_.action_dim == 0 || cfg_.det_dim == 0 || cfg_.stoch_dim == 0) {
    throw std::invalid_argument("LatentWorldModel dimensions must be > 0");
  }

  W_prior_mu_ = math::Matrix::xavier_normal(cfg_.stoch_dim, cfg_.det_dim, rng_);
  W_prior_std_ = math::Matrix::xavier_normal(cfg_.stoch_dim, cfg_.det_dim, rng_);
  b_prior_mu_ = math::Vector(cfg_.stoch_dim, 0.0);
  b_prior_std_ = math::Vector(cfg_.stoch_dim, -2.0);

  const std::size_t post_in = cfg_.det_dim + cfg_.obs_dim;
  W_post_mu_ = math::Matrix::xavier_normal(cfg_.stoch_dim, post_in, rng_);
  W_post_std_ = math::Matrix::xavier_normal(cfg_.stoch_dim, post_in, rng_);
  b_post_mu_ = math::Vector(cfg_.stoch_dim, 0.0);
  b_post_std_ = math::Vector(cfg_.stoch_dim, -2.0);

  const std::size_t lat_dim = cfg_.det_dim + cfg_.stoch_dim;
  W_dec_obs_ = math::Matrix::xavier_normal(cfg_.obs_dim, lat_dim, rng_);
  b_dec_obs_ = math::Vector(cfg_.obs_dim, 0.0);
  W_dec_rew1_ = math::Matrix::xavier_normal(kRewardHiddenDim, lat_dim, rng_);
  b_dec_rew1_ = math::Vector(kRewardHiddenDim, 0.0);
  for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
    b_dec_rew1_[i] =
        -1.2 + 2.4 * static_cast<double>(i) / static_cast<double>(kRewardHiddenDim - 1);
  }
  w_dec_rew2_ = math::Vector(kRewardHiddenDim, 0.0);
  for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
    w_dec_rew2_[i] = rng_.normal(0.0, 1.0 / std::sqrt(static_cast<double>(kRewardHiddenDim)));
  }
  b_dec_rew2_ = 0.0;

  h_ = math::Vector(cfg_.det_dim, 0.0);
  z_ = math::Vector(cfg_.stoch_dim, 0.0);

  obs_min_.assign(cfg_.obs_dim, 0.0);
  obs_max_.assign(cfg_.obs_dim, 0.0);
  obs_mean_.assign(cfg_.obs_dim, 0.0);
  obs_m2_.assign(cfg_.obs_dim, 0.0);
  prev_delta_.assign(cfg_.obs_dim, 0.0);
  delta_autocorr_num_.assign(cfg_.obs_dim, 0.0);
  delta_sq_sum_.assign(cfg_.obs_dim, 0.0);
  delta_abs_sum_.assign(cfg_.obs_dim, 0.0);
  zero_step_cnt_.assign(cfg_.obs_dim, 0);
  large_jump_cnt_.assign(cfg_.obs_dim, 0);
  prev_obs_graph_ = math::Vector(cfg_.obs_dim, 0.0);
  online_prior_innov_ = math::Vector(cfg_.obs_dim, 0.0);
  online_prior_innov_sq_ = math::Vector(cfg_.obs_dim, 0.0);
  has_online_prior_innov_ = false;
  rls_feat_dim_ = 1 + cfg_.obs_dim + cfg_.action_dim;
  rls_W_ = math::Matrix(cfg_.obs_dim, rls_feat_dim_, 0.0);
  rls_P_ = math::Matrix(rls_feat_dim_, rls_feat_dim_, 0.0);
  for (std::size_t i = 0; i < rls_feat_dim_; ++i) rls_P_(i, i) = 0.25;
  rls_updates_ = 0;
  dyn_feat_dim_ = 1 + 2 * cfg_.obs_dim + cfg_.action_dim;
  dyn_W_ = math::Matrix(cfg_.obs_dim, dyn_feat_dim_, 0.0);
  dyn_P_ = math::Matrix(dyn_feat_dim_, dyn_feat_dim_, 0.0);
  for (std::size_t i = 0; i < dyn_feat_dim_; ++i) dyn_P_(i, i) = 5.0;
  dyn_updates_ = 0;
  act_dyn_feat_dim_ = 1 + cfg_.action_dim;
  act_dyn_W_ = math::Matrix(cfg_.obs_dim, act_dyn_feat_dim_, 0.0);
  act_dyn_P_ = math::Matrix(act_dyn_feat_dim_, act_dyn_feat_dim_, 0.0);
  act_dyn_P_(0, 0) = 0.25;
  for (std::size_t i = 1; i < act_dyn_feat_dim_; ++i) act_dyn_P_(i, i) = 4.0;
  act_dyn_updates_ = 0;
  act_dyn_mse_ema_ = 0.05;
  act_dyn_err_base_ema_ = 0.01;
  has_act_dyn_mse_ = false;
  act_dyn_surge_streak_ = 0;
  last_act_dyn_lambda_ = 0.96;
}

void LatentWorldModel::reset_state() {
  det_core_.reset_state();
  h_.zero();
  z_.zero();
  has_prev_obs_graph_ = false;
  has_last_sensed_obs_ = false;
  online_prior_innov_.zero();
  online_prior_innov_sq_.zero();
  has_online_prior_innov_ = false;
  rls_W_.zero();
  rls_P_.zero();
  for (std::size_t i = 0; i < rls_feat_dim_; ++i) rls_P_(i, i) = 0.25;
  rls_updates_ = 0;
}

math::Vector LatentWorldModel::current_latent() const {
  math::Vector out(cfg_.det_dim + cfg_.stoch_dim);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) out[i] = h_[i];
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) out[cfg_.det_dim + i] = z_[i];
  return out;
}

void LatentWorldModel::compute_prior(const math::Vector& h, math::Vector& mu,
                                     math::Vector& std) const {
  mu = math::Vector(cfg_.stoch_dim);
  std = math::Vector(cfg_.stoch_dim);
  math::gemv(1.0, W_prior_mu_, h.span(), 0.0, mu.span());
  math::add(mu.span(), b_prior_mu_.span(), mu.span());

  math::Vector raw_s(cfg_.stoch_dim);
  math::gemv(1.0, W_prior_std_, h.span(), 0.0, raw_s.span());
  math::add(raw_s.span(), b_prior_std_.span(), raw_s.span());
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    std[i] = cfg_.std_floor + math::softplus(raw_s[i]);
  }
}

void LatentWorldModel::compute_prior_mu_inplace(const math::Vector& h, math::Vector& mu) const {
  if (mu.size() != cfg_.stoch_dim) mu = math::Vector(cfg_.stoch_dim);
  math::gemv(1.0, W_prior_mu_, h.span(), 0.0, mu.span());
  math::add(mu.span(), b_prior_mu_.span(), mu.span());
}

void LatentWorldModel::compute_posterior(const math::Vector& h, const math::Vector& obs,
                                         math::Vector& mu, math::Vector& std) const {
  math::Vector cat(cfg_.det_dim + cfg_.obs_dim);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) cat[i] = h[i];
  for (std::size_t i = 0; i < cfg_.obs_dim; ++i) cat[cfg_.det_dim + i] = obs[i];

  mu = math::Vector(cfg_.stoch_dim);
  std = math::Vector(cfg_.stoch_dim);
  math::gemv(1.0, W_post_mu_, cat.span(), 0.0, mu.span());
  math::add(mu.span(), b_post_mu_.span(), mu.span());

  math::Vector raw_s(cfg_.stoch_dim);
  math::gemv(1.0, W_post_std_, cat.span(), 0.0, raw_s.span());
  math::add(raw_s.span(), b_post_std_.span(), raw_s.span());
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    std[i] = cfg_.std_floor + math::softplus(raw_s[i]);
  }
}

void LatentWorldModel::decode_obs_and_reward(const math::Vector& h, const math::Vector& z,
                                             math::Vector& out_obs, double& out_reward) const {
  math::Vector lat(cfg_.det_dim + cfg_.stoch_dim);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) lat[i] = h[i];
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) lat[cfg_.det_dim + i] = z[i];

  out_obs = math::Vector(cfg_.obs_dim);
  math::gemv(1.0, W_dec_obs_, lat.span(), 0.0, out_obs.span());
  math::add(out_obs.span(), b_dec_obs_.span(), out_obs.span());

  math::Vector r_hid(kRewardHiddenDim);
  math::gemv(1.0, W_dec_rew1_, lat.span(), 0.0, r_hid.span());
  math::add(r_hid.span(), b_dec_rew1_.span(), r_hid.span());
  for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
    r_hid[i] = std::tanh(r_hid[i]);
  }
  out_reward = math::dot(w_dec_rew2_.span(), r_hid.span()) + b_dec_rew2_;
}

void LatentWorldModel::decode_obs_and_reward_inplace(const math::Vector& h, const math::Vector& z,
                                                     math::Vector& lat_buf,
                                                     math::Vector& r_hid_buf,
                                                     math::Vector& out_obs,
                                                     double& out_reward) const {
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) lat_buf[i] = h[i];
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) lat_buf[cfg_.det_dim + i] = z[i];

  math::gemv(1.0, W_dec_obs_, lat_buf.span(), 0.0, out_obs.span());
  math::add(out_obs.span(), b_dec_obs_.span(), out_obs.span());

  math::gemv(1.0, W_dec_rew1_, lat_buf.span(), 0.0, r_hid_buf.span());
  math::add(r_hid_buf.span(), b_dec_rew1_.span(), r_hid_buf.span());
  for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
    r_hid_buf[i] = std::tanh(r_hid_buf[i]);
  }
  out_reward = math::dot(w_dec_rew2_.span(), r_hid_buf.span()) + b_dec_rew2_;
}

void LatentWorldModel::observe_initial(const math::Vector& initial_obs) {
  if (initial_obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::observe_initial dimension mismatch");
  }
  if (!initial_obs.is_finite()) {
    throw std::invalid_argument("LatentWorldModel::observe_initial non-finite observation");
  }
  det_core_.reset_state();
  h_.zero();
  math::Vector mu_post, std_post;
  compute_posterior(h_, initial_obs, mu_post, std_post);
  std::copy(mu_post.span().begin(), mu_post.span().end(), z_.span().begin());
  prev_obs_graph_ = initial_obs;
  has_prev_obs_graph_ = true;
  last_sensed_obs_ = initial_obs;
  has_last_sensed_obs_ = true;
  online_prior_innov_.zero();
  online_prior_innov_sq_.zero();
  has_online_prior_innov_ = false;
  rls_W_.zero();
  rls_P_.zero();
  for (std::size_t i = 0; i < rls_feat_dim_; ++i) rls_P_(i, i) = 0.25;
  rls_updates_ = 0;
}

void LatentWorldModel::observe(const math::Vector& prev_action, const math::Vector& obs, double dt) {
  if (prev_action.size() != cfg_.action_dim || obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::observe dimension mismatch");
  }
  if (!prev_action.is_finite() || !obs.is_finite() || !std::isfinite(dt) || dt < 0.0) {
    throw std::invalid_argument("LatentWorldModel::observe non-finite input or invalid dt");
  }
  math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_[i];
  for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = prev_action[i];

  det_core_.step(cfc_in, dt, h_);

  // Measure 1-step open-loop prior innovation & variance for SNR-weighted drift calibration
  math::Vector mu_prior, std_prior, obs_prior;
  double rew_prior = 0.0;
  compute_prior(h_, mu_prior, std_prior);
  decode_obs_and_reward(h_, mu_prior, obs_prior, rew_prior);
  const bool use_dyn_prior =
      has_last_sensed_obs_ && last_sensed_obs_.size() == cfg_.obs_dim &&
      dyn_updates_ >= dyn_feat_dim_ + 8 &&
      dyn_feat_dim_ == 1 + 2 * cfg_.obs_dim + cfg_.action_dim;
  double w_dyn_prior = 0.0;
  std::vector<double> dyn_phi;
  if (use_dyn_prior) {
    if (has_dyn_pred_mse_ && has_rssm_obs_mse_) {
      w_dyn_prior = std::clamp(
          rssm_obs_mse_ema_ / (rssm_obs_mse_ema_ + dyn_pred_mse_ema_ + 1e-4), 0.0, 0.88);
    } else if (has_dyn_pred_mse_ && dyn_pred_mse_ema_ < 0.08) {
      w_dyn_prior = 0.75;
    }
    if (w_dyn_prior > 0.0) {
      dyn_phi.assign(dyn_feat_dim_, 0.0);
      dyn_phi[0] = 1.0;
      for (std::size_t i = 0; i < cfg_.obs_dim; ++i) {
        if (is_mode_dimension(i)) continue;
        dyn_phi[1 + i] = last_sensed_obs_[i];
        dyn_phi[1 + cfg_.obs_dim + i] = std::tanh(last_sensed_obs_[i]);
      }
      for (std::size_t i = 0; i < cfg_.action_dim; ++i) {
        dyn_phi[1 + 2 * cfg_.obs_dim + i] = prev_action[i];
      }
    }
  }
  for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
    if (is_mode_dimension(k)) {
      online_prior_innov_[k] = 0.0;
      online_prior_innov_sq_[k] = 0.0;
      continue;
    }
    double prior_k = obs_prior[k];
    if (w_dyn_prior > 0.0) {
      const double* w_row = dyn_W_.row_ptr(k);
      double dyn_next_k = 0.0;
      for (std::size_t j = 0; j < dyn_feat_dim_; ++j) {
        dyn_next_k += w_row[j] * dyn_phi[j];
      }
      if (has_obs_stats_) {
        dyn_next_k = std::clamp(dyn_next_k, obs_min_[k] - 0.15, obs_max_[k] + 0.15);
      }
      prior_k = (1.0 - w_dyn_prior) * prior_k + w_dyn_prior * dyn_next_k;
    }
    const double innov = std::clamp(obs[k] - prior_k, -0.60, 0.60);
    online_prior_innov_[k] = 0.68 * online_prior_innov_[k] + 0.32 * innov;
    online_prior_innov_sq_[k] = 0.68 * online_prior_innov_sq_[k] + 0.32 * (innov * innov);
  }
  has_online_prior_innov_ = true;

  // Online RLS residual dynamics corrector (forgetting factor lambda = 0.94 + L2 shrinkage) for non-stationary shifts
  if (has_last_sensed_obs_ && last_sensed_obs_.size() == cfg_.obs_dim &&
      rls_feat_dim_ == 1 + cfg_.obs_dim + cfg_.action_dim) {
    std::vector<double> phi(rls_feat_dim_, 0.0);
    phi[0] = 1.0;
    for (std::size_t i = 0; i < cfg_.obs_dim; ++i) {
      phi[1 + i] = std::tanh(last_sensed_obs_[i]);
    }
    for (std::size_t i = 0; i < cfg_.action_dim; ++i) {
      phi[1 + cfg_.obs_dim + i] = prev_action[i];
    }
    constexpr double kLam = 0.94;
    std::vector<double> Pphi(rls_feat_dim_, 0.0);
    double denom = kLam;
    for (std::size_t i = 0; i < rls_feat_dim_; ++i) {
      double s = 0.0;
      for (std::size_t j = 0; j < rls_feat_dim_; ++j) {
        s += rls_P_(i, j) * phi[j];
      }
      Pphi[i] = s;
      denom += phi[i] * s;
    }
    denom = std::max(1e-6, denom);
    const double inv_denom = 1.0 / denom;
    for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
      if (is_mode_dimension(k)) continue;
      const double target_res = std::clamp(obs[k] - obs_prior[k], -0.45, 0.45);
      double pred_res = 0.0;
      double* w_row = rls_W_.row_ptr(k);
      for (std::size_t j = 0; j < rls_feat_dim_; ++j) {
        pred_res += w_row[j] * phi[j];
      }
      const double e_k = std::clamp(target_res - pred_res, -0.45, 0.45);
      for (std::size_t j = 0; j < rls_feat_dim_; ++j) {
        w_row[j] = std::clamp(0.985 * w_row[j] + (Pphi[j] * inv_denom) * e_k, -0.80, 0.80);
      }
    }
    const double inv_lam = 1.0 / kLam;
    bool rls_finite = true;
    for (std::size_t i = 0; i < rls_feat_dim_; ++i) {
      const double ki = Pphi[i] * inv_denom;
      for (std::size_t j = 0; j < rls_feat_dim_; ++j) {
        const double upd = (rls_P_(i, j) - ki * Pphi[j]) * inv_lam;
        if (!std::isfinite(upd)) {
          rls_finite = false;
        }
        rls_P_(i, j) = upd;
      }
    }
    if (!rls_finite) {
      rls_P_.zero();
      for (std::size_t i = 0; i < rls_feat_dim_; ++i) rls_P_(i, i) = 0.25;
    } else {
      for (std::size_t i = 0; i < rls_feat_dim_; ++i) {
        for (std::size_t j = i + 1; j < rls_feat_dim_; ++j) {
          const double sym = 0.5 * (rls_P_(i, j) + rls_P_(j, i));
          rls_P_(i, j) = sym;
          rls_P_(j, i) = sym;
        }
        rls_P_(i, i) = std::max(1e-4, rls_P_(i, i));
      }
      // Congruence-preserving diagonal cap: P <- D * P * D keeps P symmetric PSD
      std::vector<double> d_scale(rls_feat_dim_, 1.0);
      bool need_scale = false;
      for (std::size_t i = 0; i < rls_feat_dim_; ++i) {
        if (rls_P_(i, i) > 2.0) {
          d_scale[i] = std::sqrt(2.0 / rls_P_(i, i));
          need_scale = true;
        }
      }
      if (need_scale) {
        for (std::size_t i = 0; i < rls_feat_dim_; ++i) {
          for (std::size_t j = 0; j < rls_feat_dim_; ++j) {
            rls_P_(i, j) *= d_scale[i] * d_scale[j];
          }
        }
      }
    }
    ++rls_updates_;
  }

  math::Vector mu_post, std_post;
  compute_posterior(h_, obs, mu_post, std_post);
  std::copy(mu_post.span().begin(), mu_post.span().end(), z_.span().begin());
  last_sensed_obs_ = obs;
  has_last_sensed_obs_ = true;
}

WorldModelLoss LatentWorldModel::observe_and_learn(const math::Vector& prev_action,
                                                   const math::Vector& obs, double reward,
                                                   double dt, double lr) {
  if (prev_action.size() != cfg_.action_dim || obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::observe_and_learn dimension mismatch");
  }
  if (!prev_action.is_finite() || !obs.is_finite() || !std::isfinite(reward) ||
      !std::isfinite(dt) || dt < 0.0 || !std::isfinite(lr) || lr < 0.0) {
    throw std::invalid_argument("LatentWorldModel::observe_and_learn non-finite input or invalid dt/lr");
  }
  if (has_prev_obs_graph_) {
    record_transition(prev_obs_graph_, prev_action, obs, reward);
  }
  prev_obs_graph_ = obs;
  has_prev_obs_graph_ = true;
  last_sensed_obs_ = obs;
  has_last_sensed_obs_ = true;

  const math::Vector h_prev = h_;
  // 1) Advance deterministic backbone ONCE: h_t = CfC(h_{t-1}, [z_{t-1}, a_{t-1}], dt)
  math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_[i];
  for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = prev_action[i];
  det_core_.step(cfc_in, dt, h_);

  // 2) Prior & Posterior
  math::Vector mu_prior, std_prior, mu_post, std_post;
  compute_prior(h_, mu_prior, std_prior);
  compute_posterior(h_, obs, mu_post, std_post);

  // Sample posterior z_t
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    z_[i] = mu_post[i] + std_post[i] * rng_.normal(0.0, 1.0);
  }

  // 3) Decode from posterior AND from prior (multi-step / open-loop imagination consistency!)
  math::Vector obs_hat_post, obs_hat_prior;
  double rew_hat_post = 0.0, rew_hat_prior = 0.0;
  decode_obs_and_reward(h_, z_, obs_hat_post, rew_hat_post);
  decode_obs_and_reward(h_, mu_prior, obs_hat_prior, rew_hat_prior);

  math::Vector err_obs_post(cfg_.obs_dim), err_obs_prior(cfg_.obs_dim);
  math::sub(obs_hat_post.span(), obs.span(), err_obs_post.span());
  math::sub(obs_hat_prior.span(), obs.span(), err_obs_prior.span());
  const double err_rew_post = rew_hat_post - reward;
  const double err_rew_prior = rew_hat_prior - reward;

  WorldModelLoss loss;
  loss.obs_mse = math::mse_loss(obs_hat_prior.span(), obs.span());
  loss.reward_mse = err_rew_prior * err_rew_prior;
  ema_reward_mse_ = has_ema_reward_mse_ ? (0.85 * ema_reward_mse_ + 0.15 * loss.reward_mse) : loss.reward_mse;
  has_ema_reward_mse_ = true;
  rssm_obs_mse_ema_ =
      has_rssm_obs_mse_ ? (0.92 * rssm_obs_mse_ema_ + 0.08 * loss.obs_mse) : loss.obs_mse;
  has_rssm_obs_mse_ = true;

  double kl = 0.0;
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    const double vp = std_prior[i] * std_prior[i];
    const double vq = std_post[i] * std_post[i];
    const double dm = mu_post[i] - mu_prior[i];
    kl += 0.5 * (std::log(vp / vq) + (vq + dm * dm) / vp - 1.0);
  }
  loss.kl_div = std::max(0.0, kl);
  loss.total = loss.obs_mse + loss.reward_mse + cfg_.kl_beta * loss.kl_div;

  // 4) Update Decoders on both posterior and prior consistency
  math::Vector lat_post = current_latent();
  math::Vector lat_prior(cfg_.det_dim + cfg_.stoch_dim);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) lat_prior[i] = h_[i];
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) lat_prior[cfg_.det_dim + i] = mu_prior[i];

  math::clip_norm(err_obs_post.span(), 5.0);
  math::clip_norm(err_obs_prior.span(), 5.0);
  const double c_rew_post = std::clamp(err_rew_post, -5.0, 5.0);
  const double c_rew_prior = std::clamp(err_rew_prior, -5.0, 5.0);

  math::Vector d_lat_post(lat_post.size(), 0.0), d_lat_prior(lat_prior.size(), 0.0);
  math::gemv_t(1.0, W_dec_obs_, err_obs_post.span(), 0.0, d_lat_post.span());
  math::gemv_t(1.0, W_dec_obs_, err_obs_prior.span(), 0.0, d_lat_prior.span());

  if (ewc_initialized_) {
    last_gW_dec_obs_.zero();
    math::ger(0.5, err_obs_post.span(), lat_post.span(), last_gW_dec_obs_);
    math::ger(0.5, err_obs_prior.span(), lat_prior.span(), last_gW_dec_obs_);
    for (std::size_t i = 0; i < b_dec_obs_.size(); ++i) {
      last_gb_dec_obs_[i] = 0.5 * (err_obs_post[i] + err_obs_prior[i]);
    }
    last_gW_dec_rew1_.zero();
    last_gb_dec_rew1_.zero();
    last_gw_dec_rew2_.zero();
    last_gb_dec_rew2_ = 0.5 * (c_rew_post + c_rew_prior);
  }

  auto rew_backprop = [&](const math::Vector& lat, double c_rew, math::Vector& d_lat) {
    math::Vector r_hid(kRewardHiddenDim);
    math::gemv(1.0, W_dec_rew1_, lat.span(), 0.0, r_hid.span());
    math::add(r_hid.span(), b_dec_rew1_.span(), r_hid.span());
    for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
      r_hid[i] = std::tanh(r_hid[i]);
    }

    math::Vector d_pre(kRewardHiddenDim);
    for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
      d_pre[i] = c_rew * w_dec_rew2_[i] * (1.0 - r_hid[i] * r_hid[i]);
    }
    math::gemv_t(1.0, W_dec_rew1_, d_pre.span(), 1.0, d_lat.span());

    if (ewc_initialized_) {
      math::axpy(0.5 * c_rew, r_hid.span(), last_gw_dec_rew2_.span());
      math::ger(0.5, d_pre.span(), lat.span(), last_gW_dec_rew1_);
      math::axpy(0.5, d_pre.span(), last_gb_dec_rew1_.span());
    }

    math::axpy(-0.5 * lr * c_rew, r_hid.span(), w_dec_rew2_.span());
    b_dec_rew2_ -= 0.5 * lr * c_rew;
    math::ger(-0.5 * lr, d_pre.span(), lat.span(), W_dec_rew1_);
    math::axpy(-0.5 * lr, d_pre.span(), b_dec_rew1_.span());
  };

  rew_backprop(lat_post, c_rew_post, d_lat_post);
  rew_backprop(lat_prior, c_rew_prior, d_lat_prior);

  if (ewc_lambda_ > 0.0 && ewc_initialized_ && has_anchor_) {
    auto apply_ewc_vec = [&](std::span<double> w, std::span<const double> om, std::span<const double> st) {
      for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] -= lr * std::clamp(ewc_lambda_ * om[i] * (w[i] - st[i]), -2.0, 2.0);
      }
    };
    apply_ewc_vec(W_dec_obs_.span(), omega_W_dec_obs_.span(), star_W_dec_obs_.span());
    apply_ewc_vec(b_dec_obs_.span(), omega_b_dec_obs_.span(), star_b_dec_obs_.span());
    apply_ewc_vec(W_dec_rew1_.span(), omega_W_dec_rew1_.span(), star_W_dec_rew1_.span());
    apply_ewc_vec(b_dec_rew1_.span(), omega_b_dec_rew1_.span(), star_b_dec_rew1_.span());
    apply_ewc_vec(w_dec_rew2_.span(), omega_w_dec_rew2_.span(), star_w_dec_rew2_.span());
    b_dec_rew2_ -= lr * std::clamp(ewc_lambda_ * omega_b_dec_rew2_ * (b_dec_rew2_ - star_b_dec_rew2_), -2.0, 2.0);
  }

  math::ger(-0.5 * lr, err_obs_post.span(), lat_post.span(), W_dec_obs_);
  math::axpy(-0.5 * lr, err_obs_post.span(), b_dec_obs_.span());
  math::ger(-0.5 * lr, err_obs_prior.span(), lat_prior.span(), W_dec_obs_);
  math::axpy(-0.5 * lr, err_obs_prior.span(), b_dec_obs_.span());

  // 5) Update Posterior & Prior networks + backpropagate gradient into CfC h_t
  math::Vector post_in(cfg_.det_dim + cfg_.obs_dim);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) post_in[i] = h_[i];
  for (std::size_t i = 0; i < cfg_.obs_dim; ++i) post_in[cfg_.det_dim + i] = obs[i];

  math::Vector d_mu_post(cfg_.stoch_dim), d_mu_prior(cfg_.stoch_dim);
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    const double vp = std_prior[i] * std_prior[i];
    const double dm = mu_post[i] - mu_prior[i];
    d_mu_post[i] = d_lat_post[cfg_.det_dim + i] + cfg_.kl_beta * (dm / vp);
    d_mu_prior[i] = d_lat_prior[cfg_.det_dim + i] + cfg_.kl_beta * (-dm / vp);
  }
  math::clip_norm(d_mu_post.span(), 5.0);
  math::clip_norm(d_mu_prior.span(), 5.0);

  if (ewc_initialized_) {
    last_gW_post_mu_.zero();
    math::ger(1.0, d_mu_post.span(), post_in.span(), last_gW_post_mu_);
    last_gb_post_mu_ = d_mu_post;
    last_gW_prior_mu_.zero();
    math::ger(1.0, d_mu_prior.span(), h_.span(), last_gW_prior_mu_);
    last_gb_prior_mu_ = d_mu_prior;
    has_last_grad_ = true;
  }
  if (ewc_lambda_ > 0.0 && ewc_initialized_ && has_anchor_) {
    auto apply_ewc_vec = [&](std::span<double> w, std::span<const double> om, std::span<const double> st) {
      for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] -= lr * std::clamp(ewc_lambda_ * om[i] * (w[i] - st[i]), -2.0, 2.0);
      }
    };
    apply_ewc_vec(W_post_mu_.span(), omega_W_post_mu_.span(), star_W_post_mu_.span());
    apply_ewc_vec(b_post_mu_.span(), omega_b_post_mu_.span(), star_b_post_mu_.span());
    apply_ewc_vec(W_prior_mu_.span(), omega_W_prior_mu_.span(), star_W_prior_mu_.span());
    apply_ewc_vec(b_prior_mu_.span(), omega_b_prior_mu_.span(), star_b_prior_mu_.span());
  }

  math::ger(-lr, d_mu_post.span(), post_in.span(), W_post_mu_);
  math::axpy(-lr, d_mu_post.span(), b_post_mu_.span());
  math::ger(-lr, d_mu_prior.span(), h_.span(), W_prior_mu_);
  math::axpy(-lr, d_mu_prior.span(), b_prior_mu_.span());

  // Total gradient w.r.t. h_t: decoder_h + W_prior_mu^T * d_mu_prior + W_post_mu[h]^T * d_mu_post
  math::Vector d_h(cfg_.det_dim, 0.0);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) {
    d_h[i] = 0.5 * d_lat_post[i] + 0.5 * d_lat_prior[i];
  }
  math::gemv_t(1.0, W_prior_mu_, d_mu_prior.span(), 1.0, d_h.span());
  for (std::size_t r = 0; r < cfg_.stoch_dim; ++r) {
    const double* row = W_post_mu_.row_ptr(r);
    for (std::size_t c = 0; c < cfg_.det_dim; ++c) {
      d_h[c] += row[c] * d_mu_post[r];
    }
  }

  det_core_.learn_from_state_grad(cfc_in, dt, h_prev, d_h, lr);

  return loss;
}

void LatentWorldModel::ensure_ewc_buffers() {
  if (ewc_initialized_) return;
  omega_W_prior_mu_ = math::Matrix(W_prior_mu_.rows(), W_prior_mu_.cols(), 0.0);
  omega_W_post_mu_ = math::Matrix(W_post_mu_.rows(), W_post_mu_.cols(), 0.0);
  omega_W_dec_obs_ = math::Matrix(W_dec_obs_.rows(), W_dec_obs_.cols(), 0.0);
  omega_W_dec_rew1_ = math::Matrix(W_dec_rew1_.rows(), W_dec_rew1_.cols(), 0.0);
  omega_b_prior_mu_ = math::Vector(b_prior_mu_.size(), 0.0);
  omega_b_post_mu_ = math::Vector(b_post_mu_.size(), 0.0);
  omega_b_dec_obs_ = math::Vector(b_dec_obs_.size(), 0.0);
  omega_b_dec_rew1_ = math::Vector(b_dec_rew1_.size(), 0.0);
  omega_w_dec_rew2_ = math::Vector(w_dec_rew2_.size(), 0.0);
  omega_b_dec_rew2_ = 0.0;

  star_W_prior_mu_ = W_prior_mu_;
  star_W_post_mu_ = W_post_mu_;
  star_W_dec_obs_ = W_dec_obs_;
  star_W_dec_rew1_ = W_dec_rew1_;
  star_b_prior_mu_ = b_prior_mu_;
  star_b_post_mu_ = b_post_mu_;
  star_b_dec_obs_ = b_dec_obs_;
  star_b_dec_rew1_ = b_dec_rew1_;
  star_w_dec_rew2_ = w_dec_rew2_;
  star_b_dec_rew2_ = b_dec_rew2_;

  last_gW_prior_mu_ = math::Matrix(W_prior_mu_.rows(), W_prior_mu_.cols(), 0.0);
  last_gW_post_mu_ = math::Matrix(W_post_mu_.rows(), W_post_mu_.cols(), 0.0);
  last_gW_dec_obs_ = math::Matrix(W_dec_obs_.rows(), W_dec_obs_.cols(), 0.0);
  last_gW_dec_rew1_ = math::Matrix(W_dec_rew1_.rows(), W_dec_rew1_.cols(), 0.0);
  last_gb_prior_mu_ = math::Vector(b_prior_mu_.size(), 0.0);
  last_gb_post_mu_ = math::Vector(b_post_mu_.size(), 0.0);
  last_gb_dec_obs_ = math::Vector(b_dec_obs_.size(), 0.0);
  last_gb_dec_rew1_ = math::Vector(b_dec_rew1_.size(), 0.0);
  last_gw_dec_rew2_ = math::Vector(w_dec_rew2_.size(), 0.0);
  last_gb_dec_rew2_ = 0.0;
  ewc_initialized_ = true;
}

void LatentWorldModel::set_ewc_lambda(double lambda) {
  if (!std::isfinite(lambda) || lambda < 0.0) {
    throw std::invalid_argument("LatentWorldModel::set_ewc_lambda: invalid lambda");
  }
  ewc_lambda_ = lambda;
  det_core_.set_ewc_lambda(lambda);
  if (ewc_lambda_ > 0.0) {
    ensure_ewc_buffers();
  }
}

void LatentWorldModel::accumulate_importance(double decay) {
  det_core_.accumulate_importance(decay);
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
  acc(omega_W_prior_mu_.span(), last_gW_prior_mu_.span());
  acc(omega_W_post_mu_.span(), last_gW_post_mu_.span());
  acc(omega_W_dec_obs_.span(), last_gW_dec_obs_.span());
  acc(omega_W_dec_rew1_.span(), last_gW_dec_rew1_.span());
  acc(omega_b_prior_mu_.span(), last_gb_prior_mu_.span());
  acc(omega_b_post_mu_.span(), last_gb_post_mu_.span());
  acc(omega_b_dec_obs_.span(), last_gb_dec_obs_.span());
  acc(omega_b_dec_rew1_.span(), last_gb_dec_rew1_.span());
  acc(omega_w_dec_rew2_.span(), last_gw_dec_rew2_.span());
  omega_b_dec_rew2_ = std::min(
      50.0, decay * omega_b_dec_rew2_ + alpha * std::min(16.0, last_gb_dec_rew2_ * last_gb_dec_rew2_));
}

void LatentWorldModel::snapshot_consolidation_anchor(double ema_blend) {
  det_core_.snapshot_consolidation_anchor(ema_blend);
  if (!std::isfinite(ema_blend)) return;
  const double b = std::clamp(ema_blend, 0.0, 1.0);
  ensure_ewc_buffers();
  auto snap = [&](std::span<double> st, std::span<const double> w) {
    for (std::size_t i = 0; i < st.size(); ++i) {
      st[i] = (!has_anchor_ || b >= 1.0) ? w[i] : ((1.0 - b) * st[i] + b * w[i]);
    }
  };
  snap(star_W_prior_mu_.span(), W_prior_mu_.span());
  snap(star_W_post_mu_.span(), W_post_mu_.span());
  snap(star_W_dec_obs_.span(), W_dec_obs_.span());
  snap(star_W_dec_rew1_.span(), W_dec_rew1_.span());
  snap(star_b_prior_mu_.span(), b_prior_mu_.span());
  snap(star_b_post_mu_.span(), b_post_mu_.span());
  snap(star_b_dec_obs_.span(), b_dec_obs_.span());
  snap(star_b_dec_rew1_.span(), b_dec_rew1_.span());
  snap(star_w_dec_rew2_.span(), w_dec_rew2_.span());
  star_b_dec_rew2_ = (!has_anchor_ || b >= 1.0)
                         ? b_dec_rew2_
                         : ((1.0 - b) * star_b_dec_rew2_ + b * b_dec_rew2_);
  has_anchor_ = true;
}

void LatentWorldModel::clear_importance() {
  det_core_.clear_importance();
  if (!ewc_initialized_) return;
  omega_W_prior_mu_.zero();
  omega_W_post_mu_.zero();
  omega_W_dec_obs_.zero();
  omega_W_dec_rew1_.zero();
  omega_b_prior_mu_.zero();
  omega_b_post_mu_.zero();
  omega_b_dec_obs_.zero();
  omega_b_dec_rew1_.zero();
  omega_w_dec_rew2_.zero();
  omega_b_dec_rew2_ = 0.0;
  has_anchor_ = false;
  has_last_grad_ = false;
}

double LatentWorldModel::fisher_importance_sum() const noexcept {
  double s = det_core_.fisher_importance_sum();
  if (!ewc_initialized_) return s;
  for (double v : omega_W_prior_mu_.span()) s += v;
  for (double v : omega_W_post_mu_.span()) s += v;
  for (double v : omega_W_dec_obs_.span()) s += v;
  for (double v : omega_W_dec_rew1_.span()) s += v;
  for (double v : omega_b_prior_mu_.span()) s += v;
  for (double v : omega_b_post_mu_.span()) s += v;
  for (double v : omega_b_dec_obs_.span()) s += v;
  for (double v : omega_b_dec_rew1_.span()) s += v;
  for (double v : omega_w_dec_rew2_.span()) s += v;
  s += omega_b_dec_rew2_;
  return s;
}

WorldModelLoss LatentWorldModel::consolidate_transition_replay(
    const math::Vector& prev_obs, const math::Vector& action, const math::Vector& next_obs,
    double reward, double dt, double lr) {
  if (prev_obs.size() != cfg_.obs_dim || action.size() != cfg_.action_dim ||
      next_obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::consolidate_transition_replay dimension mismatch");
  }
  if (!prev_obs.is_finite() || !action.is_finite() || !next_obs.is_finite() ||
      !std::isfinite(reward) || !std::isfinite(dt) || dt < 0.0 ||
      !std::isfinite(lr) || lr < 0.0) {
    throw std::invalid_argument(
        "LatentWorldModel::consolidate_transition_replay non-finite input or invalid dt/lr");
  }

  // Evaluate transition cleanly from neutral latent baseline without mutating live trajectory state,
  // topology graph, or online RLS/MSE tracking.
  math::Vector h_0(cfg_.det_dim, 0.0);
  math::Vector z_0, std_0;
  compute_posterior(h_0, prev_obs, z_0, std_0);

  math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_0[i];
  for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = action[i];

  math::Vector h_1(cfg_.det_dim, 0.0);
  det_core_.step_from_state(cfc_in, dt, h_0, h_1);

  math::Vector mu_prior, std_prior, mu_post, std_post;
  compute_prior(h_1, mu_prior, std_prior);
  compute_posterior(h_1, next_obs, mu_post, std_post);

  math::Vector z_1(cfg_.stoch_dim);
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    z_1[i] = mu_post[i] + std_post[i] * rng_.normal(0.0, 1.0);
  }

  math::Vector obs_hat_post, obs_hat_prior;
  double rew_hat_post = 0.0, rew_hat_prior = 0.0;
  decode_obs_and_reward(h_1, z_1, obs_hat_post, rew_hat_post);
  decode_obs_and_reward(h_1, mu_prior, obs_hat_prior, rew_hat_prior);

  math::Vector err_obs_post(cfg_.obs_dim), err_obs_prior(cfg_.obs_dim);
  math::sub(obs_hat_post.span(), next_obs.span(), err_obs_post.span());
  math::sub(obs_hat_prior.span(), next_obs.span(), err_obs_prior.span());
  const double err_rew_post = rew_hat_post - reward;
  const double err_rew_prior = rew_hat_prior - reward;

  WorldModelLoss loss;
  loss.obs_mse = math::mse_loss(obs_hat_prior.span(), next_obs.span());
  loss.reward_mse = err_rew_prior * err_rew_prior;
  double kl = 0.0;
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    const double vp = std_prior[i] * std_prior[i];
    const double vq = std_post[i] * std_post[i];
    const double dm = mu_post[i] - mu_prior[i];
    kl += 0.5 * (std::log(vp / vq) + (vq + dm * dm) / vp - 1.0);
  }
  loss.kl_div = std::max(0.0, kl);
  loss.total = loss.obs_mse + loss.reward_mse + cfg_.kl_beta * loss.kl_div;

  math::Vector lat_post(cfg_.det_dim + cfg_.stoch_dim);
  math::Vector lat_prior(cfg_.det_dim + cfg_.stoch_dim);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) {
    lat_post[i] = h_1[i];
    lat_prior[i] = h_1[i];
  }
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    lat_post[cfg_.det_dim + i] = z_1[i];
    lat_prior[cfg_.det_dim + i] = mu_prior[i];
  }

  math::clip_norm(err_obs_post.span(), 5.0);
  math::clip_norm(err_obs_prior.span(), 5.0);
  const double c_rew_post = std::clamp(err_rew_post, -5.0, 5.0);
  const double c_rew_prior = std::clamp(err_rew_prior, -5.0, 5.0);

  math::Vector d_lat_post(lat_post.size(), 0.0), d_lat_prior(lat_prior.size(), 0.0);
  math::gemv_t(1.0, W_dec_obs_, err_obs_post.span(), 0.0, d_lat_post.span());
  math::gemv_t(1.0, W_dec_obs_, err_obs_prior.span(), 0.0, d_lat_prior.span());

  if (ewc_initialized_) {
    last_gW_dec_obs_.zero();
    math::ger(0.5, err_obs_post.span(), lat_post.span(), last_gW_dec_obs_);
    math::ger(0.5, err_obs_prior.span(), lat_prior.span(), last_gW_dec_obs_);
    for (std::size_t i = 0; i < b_dec_obs_.size(); ++i) {
      last_gb_dec_obs_[i] = 0.5 * (err_obs_post[i] + err_obs_prior[i]);
    }
    last_gW_dec_rew1_.zero();
    last_gb_dec_rew1_.zero();
    last_gw_dec_rew2_.zero();
    last_gb_dec_rew2_ = 0.5 * (c_rew_post + c_rew_prior);
  }

  auto rew_backprop = [&](const math::Vector& lat, double c_rew, math::Vector& d_lat) {
    math::Vector r_hid(kRewardHiddenDim);
    math::gemv(1.0, W_dec_rew1_, lat.span(), 0.0, r_hid.span());
    math::add(r_hid.span(), b_dec_rew1_.span(), r_hid.span());
    for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
      r_hid[i] = std::tanh(r_hid[i]);
    }
    math::Vector d_pre(kRewardHiddenDim);
    for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
      d_pre[i] = c_rew * w_dec_rew2_[i] * (1.0 - r_hid[i] * r_hid[i]);
    }
    math::gemv_t(1.0, W_dec_rew1_, d_pre.span(), 1.0, d_lat.span());
    if (ewc_initialized_) {
      math::axpy(0.5 * c_rew, r_hid.span(), last_gw_dec_rew2_.span());
      math::ger(0.5, d_pre.span(), lat.span(), last_gW_dec_rew1_);
      math::axpy(0.5, d_pre.span(), last_gb_dec_rew1_.span());
    }
    math::axpy(-0.5 * lr * c_rew, r_hid.span(), w_dec_rew2_.span());
    b_dec_rew2_ -= 0.5 * lr * c_rew;
    math::ger(-0.5 * lr, d_pre.span(), lat.span(), W_dec_rew1_);
    math::axpy(-0.5 * lr, d_pre.span(), b_dec_rew1_.span());
  };

  rew_backprop(lat_post, c_rew_post, d_lat_post);
  rew_backprop(lat_prior, c_rew_prior, d_lat_prior);

  if (ewc_lambda_ > 0.0 && ewc_initialized_ && has_anchor_) {
    auto apply_ewc_vec = [&](std::span<double> w, std::span<const double> om, std::span<const double> st) {
      for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] -= lr * std::clamp(ewc_lambda_ * om[i] * (w[i] - st[i]), -2.0, 2.0);
      }
    };
    apply_ewc_vec(W_dec_obs_.span(), omega_W_dec_obs_.span(), star_W_dec_obs_.span());
    apply_ewc_vec(b_dec_obs_.span(), omega_b_dec_obs_.span(), star_b_dec_obs_.span());
    apply_ewc_vec(W_dec_rew1_.span(), omega_W_dec_rew1_.span(), star_W_dec_rew1_.span());
    apply_ewc_vec(b_dec_rew1_.span(), omega_b_dec_rew1_.span(), star_b_dec_rew1_.span());
    apply_ewc_vec(w_dec_rew2_.span(), omega_w_dec_rew2_.span(), star_w_dec_rew2_.span());
    b_dec_rew2_ -= lr * std::clamp(ewc_lambda_ * omega_b_dec_rew2_ * (b_dec_rew2_ - star_b_dec_rew2_), -2.0, 2.0);
  }

  math::ger(-0.5 * lr, err_obs_post.span(), lat_post.span(), W_dec_obs_);
  math::axpy(-0.5 * lr, err_obs_post.span(), b_dec_obs_.span());
  math::ger(-0.5 * lr, err_obs_prior.span(), lat_prior.span(), W_dec_obs_);
  math::axpy(-0.5 * lr, err_obs_prior.span(), b_dec_obs_.span());

  math::Vector post_in(cfg_.det_dim + cfg_.obs_dim);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) post_in[i] = h_1[i];
  for (std::size_t i = 0; i < cfg_.obs_dim; ++i) post_in[cfg_.det_dim + i] = next_obs[i];

  math::Vector d_mu_post(cfg_.stoch_dim), d_mu_prior(cfg_.stoch_dim);
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    const double vp = std_prior[i] * std_prior[i];
    const double dm = mu_post[i] - mu_prior[i];
    d_mu_post[i] = d_lat_post[cfg_.det_dim + i] + cfg_.kl_beta * (dm / vp);
    d_mu_prior[i] = d_lat_prior[cfg_.det_dim + i] + cfg_.kl_beta * (-dm / vp);
  }
  math::clip_norm(d_mu_post.span(), 5.0);
  math::clip_norm(d_mu_prior.span(), 5.0);

  if (ewc_initialized_) {
    last_gW_post_mu_.zero();
    math::ger(1.0, d_mu_post.span(), post_in.span(), last_gW_post_mu_);
    last_gb_post_mu_ = d_mu_post;
    last_gW_prior_mu_.zero();
    math::ger(1.0, d_mu_prior.span(), h_1.span(), last_gW_prior_mu_);
    last_gb_prior_mu_ = d_mu_prior;
    has_last_grad_ = true;
  }
  if (ewc_lambda_ > 0.0 && ewc_initialized_ && has_anchor_) {
    auto apply_ewc_vec = [&](std::span<double> w, std::span<const double> om, std::span<const double> st) {
      for (std::size_t i = 0; i < w.size(); ++i) {
        w[i] -= lr * std::clamp(ewc_lambda_ * om[i] * (w[i] - st[i]), -2.0, 2.0);
      }
    };
    apply_ewc_vec(W_post_mu_.span(), omega_W_post_mu_.span(), star_W_post_mu_.span());
    apply_ewc_vec(b_post_mu_.span(), omega_b_post_mu_.span(), star_b_post_mu_.span());
    apply_ewc_vec(W_prior_mu_.span(), omega_W_prior_mu_.span(), star_W_prior_mu_.span());
    apply_ewc_vec(b_prior_mu_.span(), omega_b_prior_mu_.span(), star_b_prior_mu_.span());
  }

  math::ger(-lr, d_mu_post.span(), post_in.span(), W_post_mu_);
  math::axpy(-lr, d_mu_post.span(), b_post_mu_.span());
  math::ger(-lr, d_mu_prior.span(), h_1.span(), W_prior_mu_);
  math::axpy(-lr, d_mu_prior.span(), b_prior_mu_.span());

  math::Vector d_h(cfg_.det_dim, 0.0);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) {
    d_h[i] = 0.5 * d_lat_post[i] + 0.5 * d_lat_prior[i];
  }
  math::gemv_t(1.0, W_prior_mu_, d_mu_prior.span(), 1.0, d_h.span());
  for (std::size_t r = 0; r < cfg_.stoch_dim; ++r) {
    const double* row = W_post_mu_.row_ptr(r);
    for (std::size_t c = 0; c < cfg_.det_dim; ++c) {
      d_h[c] += row[c] * d_mu_post[r];
    }
  }
  det_core_.learn_from_state_grad(cfc_in, dt, h_0, d_h, lr);
  return loss;
}

WorldModelLoss LatentWorldModel::learn_trajectory(const math::Vector& initial_obs,
                                                  const std::vector<math::Vector>& actions,
                                                  const std::vector<math::Vector>& observations,
                                                  const std::vector<double>& rewards,
                                                  double dt, double lr) {
  const std::size_t T = actions.size();
  if (T == 0 || observations.size() != T || rewards.size() != T || initial_obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::learn_trajectory invalid sequence lengths");
  }
  if (!initial_obs.is_finite() || !std::isfinite(dt) || dt < 0.0 || !std::isfinite(lr) || lr < 0.0) {
    throw std::invalid_argument("LatentWorldModel::learn_trajectory non-finite initial_obs or invalid dt/lr");
  }
  for (std::size_t t = 0; t < T; ++t) {
    if (actions[t].size() != cfg_.action_dim || observations[t].size() != cfg_.obs_dim ||
        !actions[t].is_finite() || !observations[t].is_finite() || !std::isfinite(rewards[t])) {
      throw std::invalid_argument("LatentWorldModel::learn_trajectory non-finite or mismatched sequence element");
    }
  }

  // Record real empirical transitions into the Episodic Transition Topology Graph
  for (std::size_t t = 0; t < T; ++t) {
    const math::Vector& p_obs = (t == 0) ? initial_obs : observations[t - 1];
    record_transition(p_obs, actions[t], observations[t], rewards[t]);
  }

  const std::size_t lat_dim = cfg_.det_dim + cfg_.stoch_dim;
  const std::size_t post_in_dim = cfg_.det_dim + cfg_.obs_dim;

  // Initialize gradient accumulators
  auto cfc_grads = det_core_.make_zero_grads();
  math::Matrix dW_prior_mu(cfg_.stoch_dim, cfg_.det_dim, 0.0);
  math::Vector db_prior_mu(cfg_.stoch_dim, 0.0);
  math::Matrix dW_prior_std(cfg_.stoch_dim, cfg_.det_dim, 0.0);
  math::Vector db_prior_std(cfg_.stoch_dim, 0.0);
  math::Matrix dW_post_mu(cfg_.stoch_dim, post_in_dim, 0.0);
  math::Vector db_post_mu(cfg_.stoch_dim, 0.0);
  math::Matrix dW_post_std(cfg_.stoch_dim, post_in_dim, 0.0);
  math::Vector db_post_std(cfg_.stoch_dim, 0.0);
  math::Matrix dW_dec_obs(cfg_.obs_dim, lat_dim, 0.0);
  math::Vector db_dec_obs(cfg_.obs_dim, 0.0);
  math::Matrix dW_dec_rew1(kRewardHiddenDim, lat_dim, 0.0);
  math::Vector db_dec_rew1(kRewardHiddenDim, 0.0);
  math::Vector dw_dec_rew2(kRewardHiddenDim, 0.0);
  double db_dec_rew2 = 0.0;

  // Forward pass (Filtered Posterior Trajectory)
  std::vector<math::Vector> h_seq(T + 1, math::Vector(cfg_.det_dim, 0.0));
  std::vector<math::Vector> z_seq(T + 1, math::Vector(cfg_.stoch_dim, 0.0));
  std::vector<math::Vector> eps_seq(T + 1, math::Vector(cfg_.stoch_dim, 0.0));
  std::vector<math::Vector> mu_prior_seq(T + 1), std_prior_seq(T + 1), raw_std_prior_seq(T + 1);
  std::vector<math::Vector> mu_post_seq(T + 1), std_post_seq(T + 1), raw_std_post_seq(T + 1);
  std::vector<neural::ContinuousTimeModel::CfcStepCache> post_caches(T);

  compute_posterior(h_seq[0], initial_obs, mu_post_seq[0], std_post_seq[0]);
  z_seq[0] = mu_post_seq[0];

  WorldModelLoss avg_loss;
  for (std::size_t t = 0; t < T; ++t) {
    math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_seq[t][i];
    for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = actions[t][i];

    det_core_.eval_cfc_cached(cfc_in, dt, h_seq[t], h_seq[t + 1], post_caches[t]);
    compute_prior(h_seq[t + 1], mu_prior_seq[t + 1], std_prior_seq[t + 1]);
    raw_std_prior_seq[t + 1] = math::Vector(cfg_.stoch_dim);
    math::gemv(1.0, W_prior_std_, h_seq[t + 1].span(), 0.0, raw_std_prior_seq[t + 1].span());
    math::add(raw_std_prior_seq[t + 1].span(), b_prior_std_.span(), raw_std_prior_seq[t + 1].span());

    compute_posterior(h_seq[t + 1], observations[t], mu_post_seq[t + 1], std_post_seq[t + 1]);
    math::Vector p_in(post_in_dim);
    for (std::size_t i = 0; i < cfg_.det_dim; ++i) p_in[i] = h_seq[t + 1][i];
    for (std::size_t i = 0; i < cfg_.obs_dim; ++i) p_in[cfg_.det_dim + i] = observations[t][i];
    raw_std_post_seq[t + 1] = math::Vector(cfg_.stoch_dim);
    math::gemv(1.0, W_post_std_, p_in.span(), 0.0, raw_std_post_seq[t + 1].span());
    math::add(raw_std_post_seq[t + 1].span(), b_post_std_.span(), raw_std_post_seq[t + 1].span());

    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
      eps_seq[t + 1][i] = rng_.normal(0.0, 1.0);
      z_seq[t + 1][i] = mu_post_seq[t + 1][i] + std_post_seq[t + 1][i] * eps_seq[t + 1][i];
    }

    double kl = 0.0;
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
      const double vp = std_prior_seq[t + 1][i] * std_prior_seq[t + 1][i];
      const double vq = std_post_seq[t + 1][i] * std_post_seq[t + 1][i];
      const double dm = mu_post_seq[t + 1][i] - mu_prior_seq[t + 1][i];
      kl += 0.5 * (std::log(vp / vq) + (vq + dm * dm) / vp - 1.0);
    }
    avg_loss.kl_div += std::max(0.0, kl);
  }

  auto accum_decode_step = [&](const math::Vector& h_st, const math::Vector& z_st,
                               const math::Vector& target_obs, double target_rew, double weight,
                               math::Vector& out_dh, math::Vector& out_dz,
                               double* out_obs_mse, double* out_rew_mse) {
    math::Vector lat(lat_dim);
    for (std::size_t i = 0; i < cfg_.det_dim; ++i) lat[i] = h_st[i];
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) lat[cfg_.det_dim + i] = z_st[i];

    math::Vector obs_hat(cfg_.obs_dim);
    math::gemv(1.0, W_dec_obs_, lat.span(), 0.0, obs_hat.span());
    math::add(obs_hat.span(), b_dec_obs_.span(), obs_hat.span());

    math::Vector r_hid(kRewardHiddenDim);
    math::gemv(1.0, W_dec_rew1_, lat.span(), 0.0, r_hid.span());
    math::add(r_hid.span(), b_dec_rew1_.span(), r_hid.span());
    for (std::size_t i = 0; i < kRewardHiddenDim; ++i) r_hid[i] = std::tanh(r_hid[i]);
    const double rew_hat = math::dot(w_dec_rew2_.span(), r_hid.span()) + b_dec_rew2_;

    math::Vector err_obs(cfg_.obs_dim);
    math::sub(obs_hat.span(), target_obs.span(), err_obs.span());
    const double err_rew = rew_hat - target_rew;

    if (out_obs_mse) *out_obs_mse += math::mse_loss(obs_hat.span(), target_obs.span());
    if (out_rew_mse) *out_rew_mse += err_rew * err_rew;

    for (std::size_t i = 0; i < cfg_.obs_dim; ++i) err_obs[i] *= weight;
    const double w_rew = 2.0 * err_rew * weight;

    math::ger(1.0, err_obs.span(), lat.span(), dW_dec_obs);
    math::add(db_dec_obs.span(), err_obs.span(), db_dec_obs.span());

    math::axpy(w_rew, r_hid.span(), dw_dec_rew2.span());
    db_dec_rew2 += w_rew;

    math::Vector d_pre(kRewardHiddenDim);
    for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
      d_pre[i] = w_rew * w_dec_rew2_[i] * (1.0 - r_hid[i] * r_hid[i]);
    }
    math::ger(1.0, d_pre.span(), lat.span(), dW_dec_rew1);
    math::add(db_dec_rew1.span(), d_pre.span(), db_dec_rew1.span());

    math::Vector d_lat(lat_dim, 0.0);
    math::gemv_t(1.0, W_dec_obs_, err_obs.span(), 0.0, d_lat.span());
    math::gemv_t(1.0, W_dec_rew1_, d_pre.span(), 1.0, d_lat.span());

    out_dh = math::Vector(cfg_.det_dim);
    out_dz = math::Vector(cfg_.stoch_dim);
    for (std::size_t i = 0; i < cfg_.det_dim; ++i) out_dh[i] = d_lat[i];
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) out_dz[i] = d_lat[cfg_.det_dim + i];
  };

  // Backward pass along Posterior trajectory (BPTT)
  const double inv_T = 1.0 / static_cast<double>(T);
  math::Vector dh_next(cfg_.det_dim, 0.0), dz_next(cfg_.stoch_dim, 0.0);
  for (std::size_t idx = T; idx-- > 0;) {
    const std::size_t t1 = idx + 1;
    math::Vector dh_step, dz_step;
    accum_decode_step(h_seq[t1], z_seq[t1], observations[idx], rewards[idx], 0.5 * inv_T,
                      dh_step, dz_step, nullptr, nullptr);

    math::Vector dh_tot = dh_step;
    math::add(dh_tot.span(), dh_next.span(), dh_tot.span());
    math::Vector dz_tot = dz_step;
    math::add(dz_tot.span(), dz_next.span(), dz_tot.span());

    // KL(q || p) + Reparameterization gradients wrt mu & raw_std
    math::Vector d_mu_post(cfg_.stoch_dim), d_mu_prior(cfg_.stoch_dim);
    math::Vector d_rstd_post(cfg_.stoch_dim), d_rstd_prior(cfg_.stoch_dim);
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
      const double sp = std_prior_seq[t1][i];
      const double sq = std_post_seq[t1][i];
      const double vp = sp * sp;
      const double vq = sq * sq;
      const double dm = mu_post_seq[t1][i] - mu_prior_seq[t1][i];
      d_mu_post[i] = dz_tot[i] + inv_T * cfg_.kl_beta * (dm / vp);
      d_mu_prior[i] = inv_T * cfg_.kl_beta * (-dm / vp);

      const double d_sq = dz_tot[i] * eps_seq[t1][i] + inv_T * cfg_.kl_beta * (sq / vp - 1.0 / sq);
      const double d_sp = inv_T * cfg_.kl_beta * (1.0 / sp - (vq + dm * dm) / (vp * sp));
      d_rstd_post[i] = d_sq * math::sigmoid(raw_std_post_seq[t1][i]);
      d_rstd_prior[i] = d_sp * math::sigmoid(raw_std_prior_seq[t1][i]);
    }

    math::Vector post_in(post_in_dim);
    for (std::size_t i = 0; i < cfg_.det_dim; ++i) post_in[i] = h_seq[t1][i];
    for (std::size_t i = 0; i < cfg_.obs_dim; ++i) post_in[cfg_.det_dim + i] = observations[idx][i];

    math::ger(1.0, d_mu_post.span(), post_in.span(), dW_post_mu);
    math::add(db_post_mu.span(), d_mu_post.span(), db_post_mu.span());
    math::ger(1.0, d_rstd_post.span(), post_in.span(), dW_post_std);
    math::add(db_post_std.span(), d_rstd_post.span(), db_post_std.span());

    math::ger(1.0, d_mu_prior.span(), h_seq[t1].span(), dW_prior_mu);
    math::add(db_prior_mu.span(), d_mu_prior.span(), db_prior_mu.span());
    math::ger(1.0, d_rstd_prior.span(), h_seq[t1].span(), dW_prior_std);
    math::add(db_prior_std.span(), d_rstd_prior.span(), db_prior_std.span());

    math::gemv_t(1.0, W_prior_mu_, d_mu_prior.span(), 1.0, dh_tot.span());
    math::gemv_t(1.0, W_prior_std_, d_rstd_prior.span(), 1.0, dh_tot.span());
    for (std::size_t r = 0; r < cfg_.stoch_dim; ++r) {
      const double* row_m = W_post_mu_.row_ptr(r);
      const double* row_s = W_post_std_.row_ptr(r);
      for (std::size_t c = 0; c < cfg_.det_dim; ++c) {
        dh_tot[c] += row_m[c] * d_mu_post[r] + row_s[c] * d_rstd_post[r];
      }
    }

    math::Vector d_in, d_h_prev;
    det_core_.accum_cfc_grad(post_caches[idx], dh_tot, cfc_grads, d_in, d_h_prev);
    dh_next = std::move(d_h_prev);
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) dz_next[i] = d_in[i];
  }
  {
    // Anchor t=0 initial posterior state z_0 by autoencoding initial_obs and propagating dz_next
    math::Vector dh0, dz0_dec;
    accum_decode_step(h_seq[0], z_seq[0], initial_obs, rewards[0], 0.5 * inv_T, dh0, dz0_dec,
                      nullptr, nullptr);
    math::Vector dz0 = dz_next;
    math::add(dz0.span(), dz0_dec.span(), dz0.span());
    math::Vector post_in0(post_in_dim, 0.0);
    for (std::size_t i = 0; i < cfg_.det_dim; ++i) post_in0[i] = h_seq[0][i];
    for (std::size_t i = 0; i < cfg_.obs_dim; ++i) post_in0[cfg_.det_dim + i] = initial_obs[i];
    math::ger(1.0, dz0.span(), post_in0.span(), dW_post_mu);
    math::add(db_post_mu.span(), dz0.span(), db_post_mu.span());
  }

  // Open-Loop Imagination Rollout Pass (Latent Overshooting, Hafner et al. 2019)
  // Trains multi-step open-loop prediction using ONLY prior transitions + actions (identical to CEM!)
  const std::size_t ol_len = std::min<std::size_t>(8, T);
  const std::size_t max_start = T - ol_len;
  const std::size_t anchors[2] = {0, max_start};
  const std::size_t num_anchors = (max_start > 0) ? 2 : 1;
  double ol_obs_mse_sum = 0.0, ol_rew_mse_sum = 0.0;

  for (std::size_t a_idx = 0; a_idx < num_anchors; ++a_idx) {
    const std::size_t t0 = anchors[a_idx];
    std::vector<math::Vector> h_ol(ol_len + 1), z_ol(ol_len + 1);
    std::vector<neural::ContinuousTimeModel::CfcStepCache> ol_caches(ol_len);
    h_ol[0] = h_seq[t0];
    z_ol[0] = mu_post_seq[t0];

    for (std::size_t k = 0; k < ol_len; ++k) {
      math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
      for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_ol[k][i];
      for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = actions[t0 + k][i];
      det_core_.eval_cfc_cached(cfc_in, dt, h_ol[k], h_ol[k + 1], ol_caches[k]);

      math::Vector mu_p, std_p;
      compute_prior(h_ol[k + 1], mu_p, std_p);
      z_ol[k + 1] = std::move(mu_p);
    }

    const double ol_w = 1.0 / static_cast<double>(ol_len * num_anchors);
    math::Vector dh_ol_next(cfg_.det_dim, 0.0), dz_ol_next(cfg_.stoch_dim, 0.0);
    for (std::size_t k = ol_len; k-- > 0;) {
      const std::size_t k1 = k + 1;
      math::Vector dh_s, dz_s;
      accum_decode_step(h_ol[k1], z_ol[k1], observations[t0 + k], rewards[t0 + k], ol_w,
                        dh_s, dz_s, &ol_obs_mse_sum, &ol_rew_mse_sum);
      math::add(dh_s.span(), dh_ol_next.span(), dh_s.span());
      math::add(dz_s.span(), dz_ol_next.span(), dz_s.span());

      // Backprop dz_s through prior: z_ol[k1] = W_prior_mu * h_ol[k1] + b_prior_mu
      math::ger(1.0, dz_s.span(), h_ol[k1].span(), dW_prior_mu);
      math::add(db_prior_mu.span(), dz_s.span(), db_prior_mu.span());
      math::gemv_t(1.0, W_prior_mu_, dz_s.span(), 1.0, dh_s.span());

      math::Vector d_in, d_h_prev;
      det_core_.accum_cfc_grad(ol_caches[k], dh_s, cfc_grads, d_in, d_h_prev);
      dh_ol_next = std::move(d_h_prev);
      for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) dz_ol_next[i] = d_in[i];
    }
    // Backpropagate open-loop anchor gradient into posterior encoder for z_ol[0]
    const math::Vector& anchor_obs = (t0 == 0) ? initial_obs : observations[t0 - 1];
    math::Vector post_in_a(post_in_dim, 0.0);
    for (std::size_t i = 0; i < cfg_.det_dim; ++i) post_in_a[i] = h_seq[t0][i];
    for (std::size_t i = 0; i < cfg_.obs_dim; ++i) post_in_a[cfg_.det_dim + i] = anchor_obs[i];
    math::ger(1.0, dz_ol_next.span(), post_in_a.span(), dW_post_mu);
    math::add(db_post_mu.span(), dz_ol_next.span(), db_post_mu.span());
  }

  const double denom = static_cast<double>(ol_len * num_anchors);
  avg_loss.obs_mse = ol_obs_mse_sum / denom;
  avg_loss.reward_mse = ol_rew_mse_sum / denom;
  ema_reward_mse_ =
      has_ema_reward_mse_ ? (0.75 * ema_reward_mse_ + 0.25 * avg_loss.reward_mse) : avg_loss.reward_mse;
  has_ema_reward_mse_ = true;
  rssm_obs_mse_ema_ =
      has_rssm_obs_mse_ ? (0.90 * rssm_obs_mse_ema_ + 0.10 * avg_loss.obs_mse) : avg_loss.obs_mse;
  has_rssm_obs_mse_ = true;
  avg_loss.kl_div *= inv_T;
  avg_loss.total = avg_loss.obs_mse + avg_loss.reward_mse + cfg_.kl_beta * avg_loss.kl_div;

  // Apply Adam updates to all RSSM networks
  if (adam_step_ == 0) {
    mW_prior_mu_ = math::Matrix(cfg_.stoch_dim, cfg_.det_dim, 0.0);
    vW_prior_mu_ = math::Matrix(cfg_.stoch_dim, cfg_.det_dim, 0.0);
    mb_prior_mu_ = math::Vector(cfg_.stoch_dim, 0.0);
    vb_prior_mu_ = math::Vector(cfg_.stoch_dim, 0.0);
    mW_prior_std_ = math::Matrix(cfg_.stoch_dim, cfg_.det_dim, 0.0);
    vW_prior_std_ = math::Matrix(cfg_.stoch_dim, cfg_.det_dim, 0.0);
    mb_prior_std_ = math::Vector(cfg_.stoch_dim, 0.0);
    vb_prior_std_ = math::Vector(cfg_.stoch_dim, 0.0);

    mW_post_mu_ = math::Matrix(cfg_.stoch_dim, post_in_dim, 0.0);
    vW_post_mu_ = math::Matrix(cfg_.stoch_dim, post_in_dim, 0.0);
    mb_post_mu_ = math::Vector(cfg_.stoch_dim, 0.0);
    vb_post_mu_ = math::Vector(cfg_.stoch_dim, 0.0);
    mW_post_std_ = math::Matrix(cfg_.stoch_dim, post_in_dim, 0.0);
    vW_post_std_ = math::Matrix(cfg_.stoch_dim, post_in_dim, 0.0);
    mb_post_std_ = math::Vector(cfg_.stoch_dim, 0.0);
    vb_post_std_ = math::Vector(cfg_.stoch_dim, 0.0);

    mW_dec_obs_ = math::Matrix(cfg_.obs_dim, lat_dim, 0.0);
    vW_dec_obs_ = math::Matrix(cfg_.obs_dim, lat_dim, 0.0);
    mb_dec_obs_ = math::Vector(cfg_.obs_dim, 0.0);
    vb_dec_obs_ = math::Vector(cfg_.obs_dim, 0.0);

    mW_dec_rew1_ = math::Matrix(kRewardHiddenDim, lat_dim, 0.0);
    vW_dec_rew1_ = math::Matrix(kRewardHiddenDim, lat_dim, 0.0);
    mb_dec_rew1_ = math::Vector(kRewardHiddenDim, 0.0);
    vb_dec_rew1_ = math::Vector(kRewardHiddenDim, 0.0);
    mw_dec_rew2_ = math::Vector(kRewardHiddenDim, 0.0);
    vw_dec_rew2_ = math::Vector(kRewardHiddenDim, 0.0);
  }
  ++adam_step_;
  constexpr double b1 = 0.9, b2 = 0.999, eps = 1e-8;
  const double bc1 = 1.0 - std::pow(b1, static_cast<double>(adam_step_));
  const double bc2 = 1.0 - std::pow(b2, static_cast<double>(adam_step_));

  auto adam_span = [&](std::span<double> w, std::span<const double> g,
                       std::span<double> m, std::span<double> v) {
    for (std::size_t i = 0; i < w.size(); ++i) {
      const double gi = std::clamp(g[i], -5.0, 5.0);
      m[i] = b1 * m[i] + (1.0 - b1) * gi;
      v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
      w[i] -= lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + eps);
    }
  };

  adam_span(W_prior_mu_.span(), dW_prior_mu.span(), mW_prior_mu_.span(), vW_prior_mu_.span());
  adam_span(b_prior_mu_.span(), db_prior_mu.span(), mb_prior_mu_.span(), vb_prior_mu_.span());
  adam_span(W_prior_std_.span(), dW_prior_std.span(), mW_prior_std_.span(), vW_prior_std_.span());
  adam_span(b_prior_std_.span(), db_prior_std.span(), mb_prior_std_.span(), vb_prior_std_.span());
  adam_span(W_post_mu_.span(), dW_post_mu.span(), mW_post_mu_.span(), vW_post_mu_.span());
  adam_span(b_post_mu_.span(), db_post_mu.span(), mb_post_mu_.span(), vb_post_mu_.span());
  adam_span(W_post_std_.span(), dW_post_std.span(), mW_post_std_.span(), vW_post_std_.span());
  adam_span(b_post_std_.span(), db_post_std.span(), mb_post_std_.span(), vb_post_std_.span());
  adam_span(W_dec_obs_.span(), dW_dec_obs.span(), mW_dec_obs_.span(), vW_dec_obs_.span());
  adam_span(b_dec_obs_.span(), db_dec_obs.span(), mb_dec_obs_.span(), vb_dec_obs_.span());
  adam_span(W_dec_rew1_.span(), dW_dec_rew1.span(), mW_dec_rew1_.span(), vW_dec_rew1_.span());
  adam_span(b_dec_rew1_.span(), db_dec_rew1.span(), mb_dec_rew1_.span(), vb_dec_rew1_.span());
  adam_span(w_dec_rew2_.span(), dw_dec_rew2.span(), mw_dec_rew2_.span(), vw_dec_rew2_.span());

  {
    const double gi = std::clamp(db_dec_rew2, -5.0, 5.0);
    mb_dec_rew2_ = b1 * mb_dec_rew2_ + (1.0 - b1) * gi;
    vb_dec_rew2_ = b2 * vb_dec_rew2_ + (1.0 - b2) * gi * gi;
    b_dec_rew2_ -= lr * (mb_dec_rew2_ / bc1) / (std::sqrt(vb_dec_rew2_ / bc2) + eps);
  }

  det_core_.apply_adam_grads(cfc_grads, lr);
  return avg_loss;
}

arch::SimulationHypothesis LatentWorldModel::rollout(
    const math::Vector& initial_state, const std::vector<math::Vector>& candidate_actions) {
  if (initial_state.size() != cfg_.det_dim + cfg_.stoch_dim) {
    throw std::invalid_argument("LatentWorldModel::rollout initial_state dimension mismatch");
  }
  if (!initial_state.is_finite()) {
    throw std::invalid_argument("LatentWorldModel::rollout non-finite initial_state");
  }
  for (const auto& act : candidate_actions) {
    if (act.size() != cfg_.action_dim || !act.is_finite()) {
      throw std::invalid_argument("LatentWorldModel::rollout invalid or non-finite action");
    }
  }
  arch::SimulationHypothesis hyp;

  math::Vector h_sim(cfg_.det_dim), h_next(cfg_.det_dim), z_sim(cfg_.stoch_dim);
  for (std::size_t i = 0; i < cfg_.det_dim; ++i) h_sim[i] = initial_state[i];
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) z_sim[i] = initial_state[cfg_.det_dim + i];

  double total_rew = 0.0;
  double total_var = 0.0;
  math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
  math::Vector mu_p, std_p, obs_hat;

  for (const auto& act : candidate_actions) {
    if (act.size() != cfg_.action_dim) {
      throw std::invalid_argument("LatentWorldModel::rollout action dimension mismatch");
    }
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_sim[i];
    for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = act[i];

    det_core_.step_from_state(cfc_in, 0.1, h_sim, h_next);
    std::copy(h_next.span().begin(), h_next.span().end(), h_sim.span().begin());
    compute_prior(h_sim, mu_p, std_p);
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
      z_sim[i] = mu_p[i];
      total_var += std_p[i] * std_p[i];
    }

    double r_hat = 0.0;
    decode_obs_and_reward(h_sim, z_sim, obs_hat, r_hat);
    total_rew += r_hat;

    math::Vector lat(cfg_.det_dim + cfg_.stoch_dim);
    for (std::size_t i = 0; i < cfg_.det_dim; ++i) lat[i] = h_sim[i];
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) lat[cfg_.det_dim + i] = z_sim[i];
    hyp.trajectory_states.push_back(std::move(lat));
  }

  hyp.predicted_reward = total_rew;
  hyp.expected_free_energy = total_var - total_rew;
  hyp.accepted = (total_rew > 0.0);
  return hyp;
}

std::vector<math::Vector> LatentWorldModel::plan_cem(std::size_t horizon,
                                                     std::size_t num_candidates,
                                                     std::size_t top_elites,
                                                     std::size_t cem_iters, double action_min,
                                                     double action_max, double dt,
                                                     double* out_best_score) {
  if (horizon == 0 || num_candidates == 0 || top_elites == 0 || top_elites > num_candidates) {
    throw std::invalid_argument("LatentWorldModel::plan_cem invalid parameters");
  }

  const std::size_t D = cfg_.action_dim;
  std::vector<math::Vector> mean_plan(horizon, math::Vector(D, 0.0));
  std::vector<math::Vector> std_plan(horizon, math::Vector(D, 0.5 * (action_max - action_min)));

  struct Candidate {
    std::vector<math::Vector> actions;
    double score = 0.0;
  };
  std::vector<Candidate> pop(num_candidates);
  for (auto& cand : pop) {
    cand.actions.assign(horizon, math::Vector(D, 0.0));
  }

  double best_overall = -std::numeric_limits<double>::infinity();
  std::vector<math::Vector> best_plan = mean_plan;

  math::Vector h_sim(cfg_.det_dim), h_next(cfg_.det_dim), z_sim(cfg_.stoch_dim);
  math::Vector cfc_in(cfg_.stoch_dim + D);
  math::Vector mu_p, std_p, obs_hat;

  for (std::size_t iter = 0; iter < cem_iters; ++iter) {
    for (std::size_t c = 0; c < num_candidates; ++c) {
      std::copy(h_.span().begin(), h_.span().end(), h_sim.span().begin());
      std::copy(z_.span().begin(), z_.span().end(), z_sim.span().begin());
      double score = 0.0;

      for (std::size_t t = 0; t < horizon; ++t) {
        for (std::size_t d = 0; d < D; ++d) {
          const double a = rng_.normal(mean_plan[t][d], std_plan[t][d]);
          pop[c].actions[t][d] = std::clamp(a, action_min, action_max);
        }
        for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_sim[i];
        for (std::size_t i = 0; i < D; ++i) cfc_in[cfg_.stoch_dim + i] = pop[c].actions[t][i];

        det_core_.step_from_state(cfc_in, dt, h_sim, h_next);
        std::copy(h_next.span().begin(), h_next.span().end(), h_sim.span().begin());
        compute_prior(h_sim, mu_p, std_p);
        std::copy(mu_p.span().begin(), mu_p.span().end(), z_sim.span().begin());

        double r_hat = 0.0;
        decode_obs_and_reward(h_sim, z_sim, obs_hat, r_hat);
        score += r_hat;
      }
      pop[c].score = score;
      if (score > best_overall) {
        best_overall = score;
        best_plan = pop[c].actions;
      }
    }

    std::sort(pop.begin(), pop.end(), [](const Candidate& a, const Candidate& b) {
      return a.score > b.score;
    });

    // Refit Gaussian mean and stddev to top_elites
    for (std::size_t t = 0; t < horizon; ++t) {
      for (std::size_t d = 0; d < D; ++d) {
        double m = 0.0;
        for (std::size_t e = 0; e < top_elites; ++e) {
          m += pop[e].actions[t][d];
        }
        m /= static_cast<double>(top_elites);
        double v = 0.0;
        for (std::size_t e = 0; e < top_elites; ++e) {
          const double diff = pop[e].actions[t][d] - m;
          v += diff * diff;
        }
        v /= static_cast<double>(top_elites);
        mean_plan[t][d] = m;
        std_plan[t][d] = std::max(0.05, std::sqrt(v));
      }
    }
  }

  if (out_best_score) {
    *out_best_score = best_overall;
  }
  return best_plan;
}

double LatentWorldModel::estimate_prior_uncertainty() const {
  math::Vector mu_p, std_p;
  compute_prior(h_, mu_p, std_p);
  double sq = 0.0;
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    sq += std_p[i] * std_p[i];
  }
  return std::sqrt(sq / static_cast<double>(cfg_.stoch_dim));
}

double LatentWorldModel::epistemic_novelty(const math::Vector& obs) const {
  if (obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::epistemic_novelty dimension mismatch");
  }
  if (!obs.is_finite()) {
    throw std::invalid_argument("LatentWorldModel::epistemic_novelty non-finite observation");
  }
  math::Vector mu_p, std_p, mu_q, std_q;
  compute_prior(h_, mu_p, std_p);
  compute_posterior(h_, obs, mu_q, std_q);
  double kl = 0.0;
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) {
    const double vp = std_p[i] * std_p[i];
    const double vq = std_q[i] * std_q[i];
    const double dm = mu_q[i] - mu_p[i];
    kl += 0.5 * (std::log(vp / vq) + (vq + dm * dm) / vp - 1.0);
  }
  return std::max(0.0, kl);
}

math::Vector LatentWorldModel::imagine_observation(
    const std::vector<math::Vector>& candidate_actions, double dt, double* out_total_reward) const {
  math::Vector h_sim = h_;
  math::Vector h_next(cfg_.det_dim, 0.0);
  math::Vector z_sim = z_;
  math::Vector obs_hat(cfg_.obs_dim, 0.0);
  double dummy_rew = 0.0;
  decode_obs_and_reward(h_sim, z_sim, obs_hat, dummy_rew);

  math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
  math::Vector mu_p, std_p;
  double total_rew = 0.0;
  for (const auto& act : candidate_actions) {
    if (act.size() != cfg_.action_dim) {
      throw std::invalid_argument("LatentWorldModel::imagine_observation action dim mismatch");
    }
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_sim[i];
    for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = act[i];
    det_core_.step_from_state(cfc_in, dt, h_sim, h_next);
    std::copy(h_next.span().begin(), h_next.span().end(), h_sim.span().begin());
    compute_prior(h_sim, mu_p, std_p);
    std::copy(mu_p.span().begin(), mu_p.span().end(), z_sim.span().begin());
    double r_hat = 0.0;
    decode_obs_and_reward(h_sim, z_sim, obs_hat, r_hat);
    total_rew += r_hat;
  }
  if (out_total_reward) {
    *out_total_reward = total_rew;
  }
  return obs_hat;
}

math::Vector LatentWorldModel::imagine_and_advance(
    const std::vector<math::Vector>& candidate_actions, double dt, double* out_total_reward) {
  math::Vector obs_hat(cfg_.obs_dim, 0.0);
  double dummy_rew = 0.0;
  decode_obs_and_reward(h_, z_, obs_hat, dummy_rew);

  math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
  double total_rew = 0.0;
  for (const auto& act : candidate_actions) {
    if (act.size() != cfg_.action_dim) {
      throw std::invalid_argument("LatentWorldModel::imagine_and_advance action dim mismatch");
    }
    for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_[i];
    for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = act[i];
    det_core_.step(cfc_in, dt, h_);
    math::Vector mu_p, std_p;
    compute_prior(h_, mu_p, std_p);
    std::copy(mu_p.span().begin(), mu_p.span().end(), z_.span().begin());
    double r_hat = 0.0;
    decode_obs_and_reward(h_, z_, obs_hat, r_hat);
    total_rew += r_hat;
  }
  if (out_total_reward) {
    *out_total_reward = total_rew;
  }
  has_last_sensed_obs_ = false;
  return obs_hat;
}

std::vector<math::Vector> LatentWorldModel::plan_cem_toward_goal(
    const math::Vector& goal_obs, double goal_weight, std::size_t horizon,
    std::size_t num_candidates, std::size_t top_elites, std::size_t cem_iters,
    double action_min, double action_max, double dt, double* out_best_score,
    math::Vector* out_final_obs, double reward_weight, bool use_empirical_hazard) {
  if (goal_obs.size() != cfg_.obs_dim || horizon == 0 || num_candidates == 0 || top_elites == 0 ||
      top_elites > num_candidates) {
    throw std::invalid_argument("LatentWorldModel::plan_cem_toward_goal invalid parameters");
  }

  const std::size_t D = cfg_.action_dim;
  std::vector<math::Vector> mean_plan(horizon, math::Vector(D, 0.0));
  std::vector<math::Vector> std_plan(horizon, math::Vector(D, 0.5 * (action_max - action_min)));

  struct Candidate {
    std::vector<math::Vector> actions;
    math::Vector final_obs;
    double score = 0.0;
  };
  std::vector<Candidate> pop(num_candidates);
  for (auto& cand : pop) {
    cand.actions.assign(horizon, math::Vector(D, 0.0));
    cand.final_obs = math::Vector(cfg_.obs_dim, 0.0);
  }

  double best_overall = -std::numeric_limits<double>::infinity();
  std::vector<math::Vector> best_plan = mean_plan;
  math::Vector best_final_obs(cfg_.obs_dim, 0.0);

  math::Vector h_sim(cfg_.det_dim), h_next(cfg_.det_dim), z_sim(cfg_.stoch_dim);
  math::Vector cfc_in(cfg_.stoch_dim + D);
  math::Vector mu_p(cfg_.stoch_dim), obs_hat(cfg_.obs_dim, 0.0);
  math::Vector lat_buf(cfg_.det_dim + cfg_.stoch_dim);
  math::Vector r_hid_buf(kRewardHiddenDim);

  // Offset-free closed-loop MPC anchoring + adaptive dimension weighting (ignoring
  // ambiguous mode dimensions and preventing fast-derivative dims from overpowering spatial targets)
  math::Vector obs_offset(cfg_.obs_dim, 0.0);
  if (has_last_sensed_obs_ && last_sensed_obs_.size() == cfg_.obs_dim) {
    math::Vector obs_now_hat;
    double rew_now_hat = 0.0;
    decode_obs_and_reward(h_, z_, obs_now_hat, rew_now_hat);
    for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
      obs_offset[k] = std::clamp(last_sensed_obs_[k] - obs_now_hat[k], -2.5, 2.5);
    }
  }

  math::Vector dim_w(cfg_.obs_dim, 1.0);
  math::Vector innov_corr_vec(cfg_.obs_dim, 0.0);
  math::Vector innov_snr_vec(cfg_.obs_dim, 0.0);
  for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
    if (is_mode_dimension(k)) {
      const double span_d = obs_max_[k] - obs_min_[k];
      const double lo_dist = std::abs(goal_obs[k] - obs_min_[k]);
      const double hi_dist = std::abs(goal_obs[k] - obs_max_[k]);
      const bool ambig = (lo_dist > 0.25 * span_d && hi_dist > 0.25 * span_d);
      dim_w[k] = ambig ? 0.0 : 2.0;
    } else {
      dim_w[k] = (use_empirical_hazard && dim_weight(k) <= 0.5)
                     ? 0.55
                     : std::max(0.25, dim_weight(k));
      if (has_online_prior_innov_ && dim_weight(k) > 0.5) {
        const double m = online_prior_innov_[k];
        const double m2 = m * m;
        const double var = std::max(0.0, online_prior_innov_sq_[k] - m2);
        const double snr_w = m2 / (m2 + var + 0.025);
        innov_snr_vec[k] = snr_w;
        innov_corr_vec[k] = 0.58 * snr_w * m;
      }
    }
  }

  const bool use_rls =
      (rls_updates_ >= rls_feat_dim_ + 4 && rls_feat_dim_ == 1 + cfg_.obs_dim + D);
  double w_dyn_global = 0.0;
  if (dyn_updates_ >= dyn_feat_dim_ + 8 && dyn_feat_dim_ == 1 + 2 * cfg_.obs_dim + D) {
    if (has_dyn_pred_mse_ && has_rssm_obs_mse_) {
      w_dyn_global = std::clamp(
          rssm_obs_mse_ema_ / (rssm_obs_mse_ema_ + dyn_pred_mse_ema_ + 1e-4), 0.0, 0.88);
    } else if (has_dyn_pred_mse_ && dyn_pred_mse_ema_ < 0.08) {
      w_dyn_global = 0.75;
    }
  }
  const bool use_dyn_model = (w_dyn_global > 0.0);
  const bool use_act_dyn =
      (act_dyn_updates_ >= D + 1 && act_dyn_feat_dim_ == 1 + D);
  double w_act_dyn = 0.0;
  if (use_act_dyn) {
    if (has_act_dyn_mse_ && has_rssm_obs_mse_) {
      w_act_dyn = std::clamp(
          rssm_obs_mse_ema_ / (rssm_obs_mse_ema_ + act_dyn_mse_ema_ + 1e-4), 0.25, 0.94);
    } else {
      w_act_dyn = 0.80;
    }
    if (use_dyn_model && has_dyn_pred_mse_ && has_act_dyn_mse_ &&
        dyn_pred_mse_ema_ < act_dyn_mse_ema_ * 0.80) {
      w_act_dyn *= 0.35;
    }
  }
  const double eff_rew_w =
      (use_act_dyn && act_dyn_surge_streak_ >= 1) ? (0.15 * reward_weight) : reward_weight;
  const double goal_target_risk =
      (use_empirical_hazard && !hazard_samples_.empty()) ? estimate_point_risk(goal_obs) : 0.0;
  std::vector<double> phi_sim(rls_feat_dim_, 0.0);
  std::vector<double> dyn_phi_sim(dyn_feat_dim_, 0.0);
  std::vector<double> act_phi_sim(act_dyn_feat_dim_, 0.0);
  math::Vector sim_obs(cfg_.obs_dim, 0.0);
  math::Vector dyn_sim_obs(cfg_.obs_dim, 0.0);
  math::Vector act_sim_obs(cfg_.obs_dim, 0.0);

  for (std::size_t iter = 0; iter < cem_iters; ++iter) {
    for (std::size_t c = 0; c < num_candidates; ++c) {
      std::copy(h_.span().begin(), h_.span().end(), h_sim.span().begin());
      std::copy(z_.span().begin(), z_.span().end(), z_sim.span().begin());
      if (has_last_sensed_obs_ && last_sensed_obs_.size() == cfg_.obs_dim) {
        std::copy(last_sensed_obs_.span().begin(), last_sensed_obs_.span().end(),
                  sim_obs.span().begin());
        std::copy(last_sensed_obs_.span().begin(), last_sensed_obs_.span().end(),
                  dyn_sim_obs.span().begin());
        std::copy(last_sensed_obs_.span().begin(), last_sensed_obs_.span().end(),
                  act_sim_obs.span().begin());
      } else {
        sim_obs.zero();
        dyn_sim_obs.zero();
        act_sim_obs.zero();
      }
      double score = 0.0;
      double step_disc = 1.0;

      for (std::size_t t = 0; t < horizon; ++t) {
        for (std::size_t d = 0; d < D; ++d) {
          const double a = rng_.normal(mean_plan[t][d], std_plan[t][d]);
          pop[c].actions[t][d] = std::clamp(a, action_min, action_max);
        }
        for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_sim[i];
        for (std::size_t i = 0; i < D; ++i) cfc_in[cfg_.stoch_dim + i] = pop[c].actions[t][i];

        det_core_.step_from_state(cfc_in, dt, h_sim, h_next);
        std::copy(h_next.span().begin(), h_next.span().end(), h_sim.span().begin());
        compute_prior_mu_inplace(h_sim, mu_p);
        std::copy(mu_p.span().begin(), mu_p.span().end(), z_sim.span().begin());

        double r_hat = 0.0;
        decode_obs_and_reward_inplace(h_sim, z_sim, lat_buf, r_hid_buf, obs_hat, r_hat);
        if (use_rls) {
          phi_sim[0] = 1.0;
          for (std::size_t i = 0; i < cfg_.obs_dim; ++i) {
            phi_sim[1 + i] = std::tanh(sim_obs[i]);
          }
          for (std::size_t i = 0; i < D; ++i) {
            phi_sim[1 + cfg_.obs_dim + i] = pop[c].actions[t][i];
          }
        }
        if (use_dyn_model) {
          dyn_phi_sim[0] = 1.0;
          for (std::size_t i = 0; i < cfg_.obs_dim; ++i) {
            if (is_mode_dimension(i)) {
              dyn_phi_sim[1 + i] = 0.0;
              dyn_phi_sim[1 + cfg_.obs_dim + i] = 0.0;
            } else {
              dyn_phi_sim[1 + i] = dyn_sim_obs[i];
              dyn_phi_sim[1 + cfg_.obs_dim + i] = std::tanh(dyn_sim_obs[i]);
            }
          }
          for (std::size_t i = 0; i < D; ++i) {
            dyn_phi_sim[1 + 2 * cfg_.obs_dim + i] = pop[c].actions[t][i];
          }
        }
        if (use_act_dyn) {
          act_phi_sim[0] = 1.0;
          for (std::size_t i = 0; i < D; ++i) {
            act_phi_sim[1 + i] = pop[c].actions[t][i];
          }
        }
        double dist_sq = 0.0;
        double goal_space_sq = 0.0;
        math::Vector anchored_obs(cfg_.obs_dim, 0.0);
        for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
          double dyn_corr = innov_corr_vec[k];
          if (use_rls && !is_mode_dimension(k) && innov_snr_vec[k] > 0.15) {
            const double* w_row = rls_W_.row_ptr(k);
            double rls_step = 0.0;
            for (std::size_t j = 0; j < rls_feat_dim_; ++j) {
              rls_step += w_row[j] * phi_sim[j];
            }
            rls_step = std::clamp(rls_step, -0.22, 0.22);
            dyn_corr += 0.50 * innov_snr_vec[k] * rls_step;
          }
          const double base_k = obs_hat[k] + obs_offset[k] + dyn_corr;
          double anchored_k = base_k;
          if (use_dyn_model && !is_mode_dimension(k)) {
            const double* dw_row = dyn_W_.row_ptr(k);
            double dyn_next_k = 0.0;
            for (std::size_t j = 0; j < dyn_feat_dim_; ++j) {
              dyn_next_k += dw_row[j] * dyn_phi_sim[j];
            }
            if (has_obs_stats_) {
              dyn_next_k = std::clamp(dyn_next_k, obs_min_[k] - 0.15, obs_max_[k] + 0.15);
            }
            dyn_sim_obs[k] = dyn_next_k;
            anchored_k = (1.0 - w_dyn_global) * base_k + w_dyn_global * dyn_next_k;
          } else {
            dyn_sim_obs[k] = obs_hat[k];
          }
          if (use_act_dyn && !is_mode_dimension(k)) {
            const double* aw_row = act_dyn_W_.row_ptr(k);
            double d_pred = 0.0;
            for (std::size_t j = 0; j < act_dyn_feat_dim_; ++j) {
              d_pred += aw_row[j] * act_phi_sim[j];
            }
            const double lim = std::max(2.5, std::abs(goal_obs[k]) + 1.0);
            act_sim_obs[k] = std::clamp(act_sim_obs[k] + d_pred, -lim, lim);
            anchored_k = (1.0 - w_act_dyn) * anchored_k + w_act_dyn * act_sim_obs[k];
          }
          anchored_obs[k] = is_mode_dimension(k) ? obs_hat[k] : anchored_k;
          if (dim_w[k] <= 0.0) continue;
          const double diff = anchored_k - goal_obs[k];
          dist_sq += dim_w[k] * diff * diff;
          if (dim_w[k] > 0.5) {
            goal_space_sq += diff * diff;
          }
        }
        double emp_haz = 0.0;
        if (use_empirical_hazard && !hazard_samples_.empty()) {
          const double raw_haz = estimate_point_risk(anchored_obs);
          const double target_tol =
              (goal_target_risk > 0.05)
                  ? (goal_target_risk * std::exp(-goal_space_sq / (2.0 * 0.42 * 0.42)))
                  : 0.0;
          emp_haz = std::max(0.0, raw_haz - target_tol);
        }
        std::copy(anchored_obs.span().begin(), anchored_obs.span().end(), sim_obs.span().begin());
        score += step_disc * (eff_rew_w * r_hat - 4.2 * emp_haz - goal_weight * dist_sq);
        step_disc *= 0.94;
      }
      for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
        pop[c].final_obs[k] = sim_obs[k];
      }
      pop[c].score = score;
      if (score > best_overall) {
        best_overall = score;
        best_plan = pop[c].actions;
        std::copy(pop[c].final_obs.span().begin(), pop[c].final_obs.span().end(),
                  best_final_obs.span().begin());
      }
    }

    std::sort(pop.begin(), pop.end(), [](const Candidate& a, const Candidate& b) {
      return a.score > b.score;
    });

    for (std::size_t t = 0; t < horizon; ++t) {
      for (std::size_t d = 0; d < D; ++d) {
        double m = 0.0;
        for (std::size_t e = 0; e < top_elites; ++e) {
          m += pop[e].actions[t][d];
        }
        m /= static_cast<double>(top_elites);
        double v = 0.0;
        for (std::size_t e = 0; e < top_elites; ++e) {
          const double diff = pop[e].actions[t][d] - m;
          v += diff * diff;
        }
        v /= static_cast<double>(top_elites);
        mean_plan[t][d] = m;
        std_plan[t][d] = std::max(0.05, std::sqrt(v));
      }
    }
  }

  if (out_best_score) {
    *out_best_score = best_overall;
  }
  if (out_final_obs) {
    *out_final_obs = std::move(best_final_obs);
  }
  return best_plan;
}

double LatentWorldModel::reward_std() const noexcept {
  if (rew_cnt_ < 2) return 1.0;
  return std::sqrt(std::max(1e-6, rew_m2_ / static_cast<double>(rew_cnt_ - 1)));
}

void LatentWorldModel::update_obs_stats(const math::Vector& obs, const math::Vector* prev_obs) {
  ++obs_stat_cnt_;
  const double n = static_cast<double>(obs_stat_cnt_);
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    const double v = obs[d];
    if (!has_obs_stats_) {
      obs_min_[d] = v;
      obs_max_[d] = v;
      obs_mean_[d] = v;
      obs_m2_[d] = 0.0;
    } else {
      obs_min_[d] = std::min(obs_min_[d], v);
      obs_max_[d] = std::max(obs_max_[d], v);
      const double diff = v - obs_mean_[d];
      obs_mean_[d] += diff / n;
      obs_m2_[d] += diff * (v - obs_mean_[d]);
    }
    if (prev_obs && prev_obs->size() == cfg_.obs_dim) {
      const double delta = v - (*prev_obs)[d];
      const double ad = std::abs(delta);
      delta_abs_sum_[d] += ad;
      delta_sq_sum_[d] += delta * delta;
      if (trans_cnt_ > 0) {
        delta_autocorr_num_[d] += delta * prev_delta_[d];
      }
      prev_delta_[d] = delta;
      if (ad < 1e-4) {
        ++zero_step_cnt_[d];
      }
      const double span_d = std::max(0.5, obs_max_[d] - obs_min_[d]);
      if (ad > 0.35 * span_d) {
        ++large_jump_cnt_[d];
      }
    }
  }
  has_obs_stats_ = true;
}

bool LatentWorldModel::is_mode_dimension(std::size_t dim) const noexcept {
  if (dim >= cfg_.obs_dim || trans_cnt_ < 20) return false;
  const double span_d = obs_max_[dim] - obs_min_[dim];
  if (span_d <= 0.25) return false;
  const double zero_frac = static_cast<double>(zero_step_cnt_[dim]) / static_cast<double>(trans_cnt_);
  return (zero_frac > 0.85) && (large_jump_cnt_[dim] >= 1);
}

bool LatentWorldModel::has_mode_transition_between(const math::Vector& a,
                                                   const math::Vector& b) const noexcept {
  if (a.size() != cfg_.obs_dim || b.size() != cfg_.obs_dim) return false;
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    if (!is_mode_dimension(d)) continue;
    const double span_d = std::max(0.25, obs_max_[d] - obs_min_[d]);
    if (std::abs(a[d] - b[d]) > 0.35 * span_d) {
      return true;
    }
  }
  return false;
}

bool LatentWorldModel::goal_mode_satisfied(const math::Vector& obs,
                                           const math::Vector& goal_obs) const noexcept {
  if (obs.size() != cfg_.obs_dim || goal_obs.size() != cfg_.obs_dim) return true;
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    if (!is_mode_dimension(d)) continue;
    const double span_d = obs_max_[d] - obs_min_[d];
    if (span_d <= 0.25) continue;
    const double lo_dist = std::abs(goal_obs[d] - obs_min_[d]);
    const double hi_dist = std::abs(goal_obs[d] - obs_max_[d]);
    const bool ambig = (lo_dist > 0.25 * span_d && hi_dist > 0.25 * span_d);
    if (ambig) continue;
    if (std::abs(obs[d] - goal_obs[d]) > 0.35 * span_d) {
      return false;
    }
  }
  return true;
}

bool LatentWorldModel::modes_differ(const math::Vector& a, const math::Vector& b) const noexcept {
  return has_mode_transition_between(a, b);
}

double LatentWorldModel::dim_weight(std::size_t d) const noexcept {
  if (d >= cfg_.obs_dim || trans_cnt_ < 20) return 1.0;
  if (is_mode_dimension(d)) return 0.0;  // Mode dimensions handled via hard regime separation
  // Smooth/slow positional dimensions (positive step autocorrelation) dominate spatial topology
  // over fast-varying derivative dimensions driven directly by control noise.
  const double ac = delta_autocorr_num_[d] / std::max(1e-9, delta_sq_sum_[d]);
  if (ac > 0.20) return 1.0;
  if (ac < 0.05) return 0.12;
  return 0.12 + (ac - 0.05) * (0.88 / 0.15);
}

double LatentWorldModel::continuous_dist(const math::Vector& a, const math::Vector& b,
                                         bool weighted) const noexcept {
  const std::size_t n = std::min({cfg_.obs_dim, a.size(), b.size()});
  double sq = 0.0;
  double wsum = 0.0;
  for (std::size_t d = 0; d < n; ++d) {
    if (is_mode_dimension(d)) continue;
    const double w = weighted ? dim_weight(d) : 1.0;
    const double diff = a[d] - b[d];
    sq += w * diff * diff;
    wsum += w;
  }
  if (weighted && wsum > 1e-9) {
    return std::sqrt(sq / wsum * 2.0);
  }
  return std::sqrt(sq);
}

std::size_t LatentWorldModel::find_or_insert_node(const math::Vector& obs) {
  double best_dist = std::numeric_limits<double>::infinity();
  std::size_t best_id = graph_nodes_.size();

  double mean_span = 0.0;
  std::size_t cont_cnt = 0;
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    if (!is_mode_dimension(d) && dim_weight(d) > 0.5) {
      mean_span += std::max(0.5, obs_max_[d] - obs_min_[d]);
      ++cont_cnt;
    }
  }
  mean_span = (cont_cnt > 0) ? (mean_span / static_cast<double>(cont_cnt)) : 2.0;
  const double merge_radius = std::clamp(0.11 * mean_span, 0.24, 0.38);

  for (std::size_t i = 0; i < graph_nodes_.size(); ++i) {
    if (modes_differ(obs, graph_nodes_[i].centroid)) continue;
    const double d = continuous_dist(obs, graph_nodes_[i].centroid, true);
    if (d < best_dist) {
      best_dist = d;
      best_id = i;
    }
  }

  if (best_id < graph_nodes_.size() && (best_dist <= merge_radius || graph_nodes_.size() >= kMaxGraphNodes)) {
    TransitionNode& node = graph_nodes_[best_id];
    const double alpha = 1.0 / static_cast<double>(std::min<std::size_t>(node.visits + 1, 16));
    if (best_dist <= merge_radius) {
      for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
        if (is_mode_dimension(d)) continue;
        node.centroid[d] += alpha * (obs[d] - node.centroid[d]);
      }
    }
    return best_id;
  }

  TransitionNode node;
  node.centroid = obs;
  node.visits = 0;
  node.sum_rew = 0.0;
  node.min_rew = 0.0;
  graph_nodes_.push_back(std::move(node));
  graph_adj_.emplace_back();
  return graph_nodes_.size() - 1;
}

void LatentWorldModel::record_transition(const math::Vector& prev_obs, const math::Vector& action,
                                         const math::Vector& next_obs, double reward) {
  record_transition_impl(prev_obs, action, next_obs, reward, true);
}

void LatentWorldModel::record_empirical_observation(const math::Vector& prev_obs,
                                                     const math::Vector& action,
                                                     const math::Vector& next_obs,
                                                     double reward) {
  record_transition_impl(prev_obs, action, next_obs, reward, false);
}

void LatentWorldModel::record_transition_impl(const math::Vector& prev_obs,
                                              const math::Vector& action,
                                              const math::Vector& next_obs,
                                              double reward,
                                              bool update_parametric_dyn) {
  if (prev_obs.size() != cfg_.obs_dim || next_obs.size() != cfg_.obs_dim ||
      action.size() != cfg_.action_dim) {
    return;
  }
  if (!prev_obs.is_finite() || !next_obs.is_finite() || !action.is_finite() ||
      !std::isfinite(reward)) {
    return;
  }

  if (!has_obs_stats_) {
    update_obs_stats(prev_obs, nullptr);
  }
  update_obs_stats(next_obs, &prev_obs);
  ++trans_cnt_;

  // Prequentially score and RLS-update persistent continuous transition predictor dyn_W_
  if (update_parametric_dyn && dyn_feat_dim_ == 1 + 2 * cfg_.obs_dim + cfg_.action_dim &&
      !has_mode_transition_between(prev_obs, next_obs)) {
    std::vector<double> dphi(dyn_feat_dim_, 0.0);
    dphi[0] = 1.0;
    for (std::size_t i = 0; i < cfg_.obs_dim; ++i) {
      if (is_mode_dimension(i)) continue;
      dphi[1 + i] = prev_obs[i];
      dphi[1 + cfg_.obs_dim + i] = std::tanh(prev_obs[i]);
    }
    for (std::size_t i = 0; i < cfg_.action_dim; ++i) {
      dphi[1 + 2 * cfg_.obs_dim + i] = action[i];
    }

    double step_sq_err = 0.0;
    std::size_t step_dims = 0;
    for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
      if (is_mode_dimension(k)) continue;
      const double* w_row = dyn_W_.row_ptr(k);
      double pred = 0.0;
      for (std::size_t j = 0; j < dyn_feat_dim_; ++j) pred += w_row[j] * dphi[j];
      const double e = next_obs[k] - pred;
      step_sq_err += e * e;
      ++step_dims;
    }
    if (dyn_updates_ >= 4 && step_dims > 0) {
      const double step_mse = step_sq_err / static_cast<double>(step_dims);
      dyn_pred_mse_ema_ = has_dyn_pred_mse_ ? (0.94 * dyn_pred_mse_ema_ + 0.06 * step_mse) : step_mse;
      has_dyn_pred_mse_ = true;
    }

    constexpr double kDynLam = 0.999;
    std::vector<double> Pphi(dyn_feat_dim_, 0.0);
    double denom = kDynLam;
    for (std::size_t i = 0; i < dyn_feat_dim_; ++i) {
      double s = 0.0;
      const double* p_row = dyn_P_.row_ptr(i);
      for (std::size_t j = 0; j < dyn_feat_dim_; ++j) s += p_row[j] * dphi[j];
      Pphi[i] = s;
      denom += dphi[i] * s;
    }
    if (denom > 1e-8) {
      const double inv_den = 1.0 / denom;
      for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
        if (is_mode_dimension(k)) continue;
        double* w_row = dyn_W_.row_ptr(k);
        double pred = 0.0;
        for (std::size_t j = 0; j < dyn_feat_dim_; ++j) pred += w_row[j] * dphi[j];
        const double err = std::clamp(next_obs[k] - pred, -2.5, 2.5);
        for (std::size_t j = 0; j < dyn_feat_dim_; ++j) {
          w_row[j] = std::clamp(w_row[j] + (Pphi[j] * inv_den) * err, -6.0, 6.0);
        }
      }
      const double inv_lam = 1.0 / kDynLam;
      bool dyn_finite = true;
      for (std::size_t i = 0; i < dyn_feat_dim_; ++i) {
        double* p_row = dyn_P_.row_ptr(i);
        const double gi = Pphi[i] * inv_den;
        for (std::size_t j = 0; j < dyn_feat_dim_; ++j) {
          const double upd = (p_row[j] - gi * Pphi[j]) * inv_lam;
          if (!std::isfinite(upd)) {
            dyn_finite = false;
          }
          p_row[j] = upd;
        }
      }
      if (!dyn_finite) {
        dyn_P_.zero();
        for (std::size_t i = 0; i < dyn_feat_dim_; ++i) dyn_P_(i, i) = 5.0;
      } else {
        for (std::size_t i = 0; i < dyn_feat_dim_; ++i) {
          for (std::size_t j = i + 1; j < dyn_feat_dim_; ++j) {
            const double sym = 0.5 * (dyn_P_(i, j) + dyn_P_(j, i));
            dyn_P_(i, j) = sym;
            dyn_P_(j, i) = sym;
          }
          if (dyn_P_(i, i) < 1e-5) dyn_P_(i, i) = 1e-5;
        }
        // Congruence-preserving diagonal cap: P <- D * P * D keeps P symmetric PSD
        std::vector<double> d_scale(dyn_feat_dim_, 1.0);
        bool need_scale = false;
        for (std::size_t i = 0; i < dyn_feat_dim_; ++i) {
          if (dyn_P_(i, i) > 10.0) {
            d_scale[i] = std::sqrt(10.0 / dyn_P_(i, i));
            need_scale = true;
          }
        }
        if (need_scale) {
          for (std::size_t i = 0; i < dyn_feat_dim_; ++i) {
            double* p_row = dyn_P_.row_ptr(i);
            for (std::size_t j = 0; j < dyn_feat_dim_; ++j) {
              p_row[j] *= d_scale[i] * d_scale[j];
            }
          }
        }
      }
      ++dyn_updates_;
    }
  }

  // Phase 0 (P0.3): Compact Innovation-Adaptive VFF-RLS action-coupling dynamics estimator
  // Learns Delta s_t = s_t - s_{t-1} ~= b + B * a_{t-1} purely from observed transitions
  // (zero target leakage, zero hardcoded sign-flip shortcuts).
  if (update_parametric_dyn && act_dyn_feat_dim_ == 1 + cfg_.action_dim &&
      !has_mode_transition_between(prev_obs, next_obs)) {
    std::vector<double> aphi(act_dyn_feat_dim_, 0.0);
    aphi[0] = 1.0;
    double act_norm_sq = 0.0;
    for (std::size_t i = 0; i < cfg_.action_dim; ++i) {
      aphi[1 + i] = action[i];
      act_norm_sq += action[i] * action[i];
    }
    const double act_norm = std::sqrt(act_norm_sq);

    double step_sq_err = 0.0;
    std::size_t step_dims = 0;
    for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
      if (is_mode_dimension(k)) continue;
      const double* w_row = act_dyn_W_.row_ptr(k);
      double pred_d = 0.0;
      for (std::size_t j = 0; j < act_dyn_feat_dim_; ++j) pred_d += w_row[j] * aphi[j];
      const double actual_d = next_obs[k] - prev_obs[k];
      const double e = actual_d - pred_d;
      step_sq_err += e * e;
      ++step_dims;
    }
    const double step_mse = (step_dims > 0) ? (step_sq_err / static_cast<double>(step_dims)) : 0.0;

    if (act_dyn_updates_ >= cfg_.action_dim + 2 && act_norm > 0.03) {
      const double surge_thresh = std::max(0.0020, 3.0 * act_dyn_err_base_ema_);
      if (step_mse > surge_thresh) {
        ++act_dyn_surge_streak_;
      } else {
        act_dyn_surge_streak_ = 0;
      }
    } else if (act_norm <= 0.03) {
      // Unexcited step provides no evidence of Jacobian shift
    }

    const double ratio = step_mse / std::max(1e-4, act_dyn_err_base_ema_);
    double lam = 0.96;
    if (act_dyn_surge_streak_ >= 2) {
      lam = 0.45;
      // Covariance reset on confirmed multi-step shift (stronger gain on action Jacobian than bias)
      act_dyn_P_(0, 0) = std::min(act_dyn_P_(0, 0), 0.08);
      for (std::size_t i = 1; i < act_dyn_feat_dim_; ++i) {
        act_dyn_P_(i, i) = std::max(act_dyn_P_(i, i), 4.0);
        for (std::size_t j = 0; j < act_dyn_feat_dim_; ++j) {
          if (i != j) {
            act_dyn_P_(i, j) *= 0.2;
            act_dyn_P_(j, i) *= 0.2;
          }
        }
      }
    } else {
      lam = std::clamp(0.96 - 0.35 * std::max(0.0, ratio - 1.5) / (ratio + 2.0), 0.55, 0.96);
    }
    last_act_dyn_lambda_ = lam;

    if (act_dyn_updates_ >= 2 && step_dims > 0) {
      act_dyn_mse_ema_ = has_act_dyn_mse_ ? (0.72 * act_dyn_mse_ema_ + 0.28 * step_mse) : step_mse;
      has_act_dyn_mse_ = true;
      if (act_dyn_surge_streak_ == 0) {
        act_dyn_err_base_ema_ = 0.90 * act_dyn_err_base_ema_ + 0.10 * std::max(1e-4, step_mse);
      }
    }

    std::vector<double> Pphi(act_dyn_feat_dim_, 0.0);
    double denom = lam;
    for (std::size_t i = 0; i < act_dyn_feat_dim_; ++i) {
      double s = 0.0;
      const double* p_row = act_dyn_P_.row_ptr(i);
      for (std::size_t j = 0; j < act_dyn_feat_dim_; ++j) s += p_row[j] * aphi[j];
      Pphi[i] = s;
      denom += aphi[i] * s;
    }
    if (denom > 1e-8) {
      const double inv_den = 1.0 / denom;
      for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
        if (is_mode_dimension(k)) continue;
        double* w_row = act_dyn_W_.row_ptr(k);
        double pred_d = 0.0;
        for (std::size_t j = 0; j < act_dyn_feat_dim_; ++j) pred_d += w_row[j] * aphi[j];
        const double actual_d = next_obs[k] - prev_obs[k];
        const double err = std::clamp(actual_d - pred_d, -2.5, 2.5);
        for (std::size_t j = 0; j < act_dyn_feat_dim_; ++j) {
          w_row[j] = std::clamp(w_row[j] + (Pphi[j] * inv_den) * err, -6.0, 6.0);
        }
      }
      const double inv_lam = 1.0 / lam;
      bool ad_finite = true;
      for (std::size_t i = 0; i < act_dyn_feat_dim_; ++i) {
        double* p_row = act_dyn_P_.row_ptr(i);
        const double gi = Pphi[i] * inv_den;
        for (std::size_t j = 0; j < act_dyn_feat_dim_; ++j) {
          const double upd = (p_row[j] - gi * Pphi[j]) * inv_lam;
          if (!std::isfinite(upd)) ad_finite = false;
          p_row[j] = upd;
        }
      }
      if (!ad_finite) {
        act_dyn_P_.zero();
        act_dyn_P_(0, 0) = 0.25;
        for (std::size_t i = 1; i < act_dyn_feat_dim_; ++i) act_dyn_P_(i, i) = 4.0;
      } else {
        for (std::size_t i = 0; i < act_dyn_feat_dim_; ++i) {
          for (std::size_t j = i + 1; j < act_dyn_feat_dim_; ++j) {
            const double sym = 0.5 * (act_dyn_P_(i, j) + act_dyn_P_(j, i));
            act_dyn_P_(i, j) = sym;
            act_dyn_P_(j, i) = sym;
          }
          if (act_dyn_P_(i, i) < 1e-4) act_dyn_P_(i, i) = 1e-4;
        }
        std::vector<double> d_scale(act_dyn_feat_dim_, 1.0);
        bool need_scale = false;
        for (std::size_t i = 0; i < act_dyn_feat_dim_; ++i) {
          const double cap = (i == 0) ? 1.5 : 10.0;
          if (act_dyn_P_(i, i) > cap) {
            d_scale[i] = std::sqrt(cap / act_dyn_P_(i, i));
            need_scale = true;
          }
        }
        if (need_scale) {
          for (std::size_t i = 0; i < act_dyn_feat_dim_; ++i) {
            double* p_row = act_dyn_P_.row_ptr(i);
            for (std::size_t j = 0; j < act_dyn_feat_dim_; ++j) {
              p_row[j] *= d_scale[i] * d_scale[j];
            }
          }
        }
      }
      ++act_dyn_updates_;
    }
  }

  // Online reward statistics (Welford)
  ++rew_cnt_;
  const double dr = reward - rew_mean_;
  rew_mean_ += dr / static_cast<double>(rew_cnt_);
  rew_m2_ += dr * (reward - rew_mean_);

  const bool mode_switch = has_mode_transition_between(prev_obs, next_obs);
  const double disp = continuous_dist(prev_obs, next_obs, true);

  const std::size_t u = find_or_insert_node(prev_obs);
  const std::size_t v = find_or_insert_node(next_obs);

  auto& nu = graph_nodes_[u];
  ++nu.out_steps;
  nu.sum_disp += disp;
  if (disp < 0.06 && !mode_switch) {
    ++nu.stall_cnt;
  }

  auto& nv = graph_nodes_[v];
  if (nv.visits == 0) {
    nv.min_rew = reward;
  } else {
    nv.min_rew = std::min(nv.min_rew, reward);
  }
  ++nv.visits;
  nv.sum_rew += reward;

  // Record sharp negative-reward observations as empirical hazard points (mode-aware!)
  const double r_std = reward_std();
  const bool is_hazard =
      (rew_cnt_ >= 20) ? (reward < rew_mean_ - 0.65 * r_std && reward < -2.6) : (reward < -3.0);
  if (is_hazard) {
    const double pen = std::max(0.5, rew_mean_ - reward);
    // Midpoint captures the crossing region where penalty was incurred
    math::Vector haz_pos = next_obs;
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      if (!is_mode_dimension(d)) {
        haz_pos[d] = 0.5 * (prev_obs[d] + next_obs[d]);
      } else {
        haz_pos[d] = prev_obs[d];
      }
    }
    bool merged = false;
    for (auto& h : hazard_samples_) {
      if (!modes_differ(h.obs, haz_pos) && continuous_dist(h.obs, haz_pos, true) < 0.16) {
        h.penalty = std::max(h.penalty, pen);
        merged = true;
        break;
      }
    }
    if (!merged) {
      if (hazard_samples_.size() < kMaxHazardSamples) {
        hazard_samples_.push_back(HazardSample{std::move(haz_pos), pen});
      } else {
        // Replace weakest recorded hazard sample
        std::size_t min_idx = 0;
        for (std::size_t i = 1; i < hazard_samples_.size(); ++i) {
          if (hazard_samples_[i].penalty < hazard_samples_[min_idx].penalty) {
            min_idx = i;
          }
        }
        if (pen > hazard_samples_[min_idx].penalty) {
          hazard_samples_[min_idx] = HazardSample{std::move(haz_pos), pen};
        }
      }
    }
  }

  if (mode_switch) {
    math::Vector dir(cfg_.obs_dim, 0.0);
    double dnorm = 0.0;
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      if (is_mode_dimension(d)) continue;
      dir[d] = next_obs[d] - prev_obs[d];
      dnorm += dir[d] * dir[d];
    }
    dnorm = std::sqrt(dnorm);
    if (dnorm > 1e-9) {
      for (std::size_t d = 0; d < cfg_.obs_dim; ++d) dir[d] /= dnorm;
    }

    bool merged_sw = false;
    for (auto& sc : switch_clusters_) {
      if (!modes_differ(sc.target_centroid, next_obs) &&
          continuous_dist(sc.target_centroid, next_obs, true) < 1.25) {
        ++sc.count;
        const double a = 1.0 / static_cast<double>(sc.count);
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          if (!is_mode_dimension(d)) {
            sc.target_centroid[d] += a * (next_obs[d] - sc.target_centroid[d]);
            sc.min_obs[d] = std::min(sc.min_obs[d], next_obs[d]);
            sc.max_obs[d] = std::max(sc.max_obs[d], next_obs[d]);
            sc.inward_dir[d] += a * (dir[d] - sc.inward_dir[d]);
          } else {
            sc.target_centroid[d] = next_obs[d];
            sc.min_obs[d] = next_obs[d];
            sc.max_obs[d] = next_obs[d];
          }
        }
        merged_sw = true;
        break;
      }
    }
    if (!merged_sw && switch_clusters_.size() < 8) {
      switch_clusters_.push_back(SwitchCluster{next_obs, next_obs, next_obs, dir, 1});
    }
  }

  // Add or update directed edge u -> v
  std::size_t found_e = graph_edges_.size();
  for (std::size_t ei : graph_adj_[u]) {
    if (graph_edges_[ei].to == v) {
      found_e = ei;
      break;
    }
  }
  if (found_e < graph_edges_.size()) {
    auto& e = graph_edges_[found_e];
    ++e.count;
    e.sum_rew += reward;
    e.min_rew = std::min(e.min_rew, reward);
    e.sum_disp += disp;
    e.is_mode_switch = e.is_mode_switch || mode_switch;
    if (mode_switch) {
      ++e.switch_count;
      if (e.switch_target_obs.size() != cfg_.obs_dim) {
        e.switch_target_obs = next_obs;
      } else {
        const double a = 1.0 / static_cast<double>(e.switch_count);
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          if (!is_mode_dimension(d)) {
            e.switch_target_obs[d] += a * (next_obs[d] - e.switch_target_obs[d]);
          } else {
            e.switch_target_obs[d] = next_obs[d];
          }
        }
      }
    }
    if (reward >= e.mean_rew() - 0.5 || mode_switch) {
      e.last_action = action;
    }
  } else {
    TransitionEdge e;
    e.from = u;
    e.to = v;
    e.count = 1;
    e.sum_rew = reward;
    e.min_rew = reward;
    e.sum_disp = disp;
    e.is_mode_switch = mode_switch;
    e.last_action = action;
    if (mode_switch) {
      e.switch_count = 1;
      e.switch_target_obs = next_obs;
    }
    const std::size_t ei = graph_edges_.size();
    graph_edges_.push_back(std::move(e));
    graph_adj_[u].push_back(ei);
  }
}

double LatentWorldModel::estimate_point_risk(const math::Vector& pt) const noexcept {
  if (hazard_samples_.empty() || pt.size() != cfg_.obs_dim) {
    return 0.0;
  }
  double max_local = 0.0;
  for (const auto& h : hazard_samples_) {
    if (modes_differ(pt, h.obs)) continue;
    const double d = continuous_dist(pt, h.obs, true);
    if (d < 0.42) {
      const double w = std::exp(-(d * d) / (2.0 * 0.16 * 0.16));
      max_local = std::max(max_local, h.penalty * w);
    }
  }
  return max_local;
}

double LatentWorldModel::estimate_segment_risk(const math::Vector& a, const math::Vector& b,
                                               std::size_t samples) const noexcept {
  if (hazard_samples_.empty() || a.size() != cfg_.obs_dim || b.size() != cfg_.obs_dim ||
      samples == 0) {
    return 0.0;
  }

  // Evaluate continuous metric displacement vector (mode dimensions held fixed to a[d])
  double len_sq = 0.0;
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    if (is_mode_dimension(d)) continue;
    const double wd = dim_weight(d);
    const double u = b[d] - a[d];
    len_sq += wd * u * u;
  }
  if (len_sq <= 1e-12) {
    return estimate_point_risk(a);
  }

  // 1) Exact analytical continuous closest approach to every hazard in the same metric
  //    (zero tunneling on large jumps, 100% invariant to caller's sample count).
  double peak_risk = 0.0;
  math::Vector pt(cfg_.obs_dim, 0.0);
  for (const auto& h : hazard_samples_) {
    if (modes_differ(a, h.obs)) continue;
    double proj = 0.0;
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      if (is_mode_dimension(d)) continue;
      const double wd = dim_weight(d);
      proj += wd * (h.obs[d] - a[d]) * (b[d] - a[d]);
    }
    const double t_star = std::clamp(proj / len_sq, 0.0, 1.0);
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      pt[d] = is_mode_dimension(d) ? a[d] : ((1.0 - t_star) * a[d] + t_star * b[d]);
    }
    const double d_min = continuous_dist(pt, h.obs, true);
    if (d_min < 0.42) {
      const double w = std::exp(-(d_min * d_min) / (2.0 * 0.16 * 0.16));
      peak_risk = std::max(peak_risk, h.penalty * w);
    }
  }

  // 2) Normalized continuous path-integral mean using fixed trapezoidal quadrature over [0, 1]
  //    so grazing risk reflects true exposure fraction independently of step discretization.
  constexpr std::size_t kTrapNodes = 33;
  double trap_sum = 0.0;
  for (std::size_t s = 0; s < kTrapNodes; ++s) {
    const double alpha = static_cast<double>(s) / static_cast<double>(kTrapNodes - 1);
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      pt[d] = is_mode_dimension(d) ? a[d] : ((1.0 - alpha) * a[d] + alpha * b[d]);
    }
    const double wt = (s == 0 || s + 1 == kTrapNodes) ? 0.5 : 1.0;
    trap_sum += wt * estimate_point_risk(pt);
  }
  const double mean_risk = trap_sum / static_cast<double>(kTrapNodes - 1);

  return 0.75 * peak_risk + 0.25 * mean_risk;
}

LatentWorldModel::GraphPathResult LatentWorldModel::plan_graph_waypoints(
    const math::Vector& start_obs, const math::Vector& goal_obs,
    const std::vector<math::Vector>& avoid_points, double avoid_radius) const {
  GraphPathResult res;
  const std::size_t N = graph_nodes_.size();
  if (N < 2 || start_obs.size() != cfg_.obs_dim || goal_obs.size() != cfg_.obs_dim) {
    return res;
  }

  // Detect ambiguous/neutral mode dimensions in goal_obs (e.g., goal[d] midway between min & max)
  std::vector<bool> goal_dim_ambiguous(cfg_.obs_dim, false);
  for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
    if (!is_mode_dimension(d)) continue;
    const double span_d = obs_max_[d] - obs_min_[d];
    const double lo_dist = std::abs(goal_obs[d] - obs_min_[d]);
    const double hi_dist = std::abs(goal_obs[d] - obs_max_[d]);
    if (lo_dist > 0.25 * span_d && hi_dist > 0.25 * span_d) {
      goal_dim_ambiguous[d] = true;
    }
  }

  auto goal_dist_fn = [&](const math::Vector& obs) -> double {
    double sq = 0.0;
    double wsum = 0.0;
    for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
      if (is_mode_dimension(d)) {
        if (!goal_dim_ambiguous[d]) {
          const double span_d = std::max(0.25, obs_max_[d] - obs_min_[d]);
          if (std::abs(obs[d] - goal_obs[d]) > 0.35 * span_d) {
            sq += 4.0;
            wsum += 1.0;
          }
        }
        continue;
      }
      const double w = dim_weight(d);
      const double diff = obs[d] - goal_obs[d];
      sq += w * diff * diff;
      wsum += w;
    }
    return (wsum > 1e-9) ? std::sqrt(sq / wsum * 2.0) : std::sqrt(sq);
  };

  // Pick closest graph node matching start_obs mode signature
  std::size_t start_id = N;
  double best_sd = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < N; ++i) {
    if (modes_differ(start_obs, graph_nodes_[i].centroid)) continue;
    const double d = continuous_dist(start_obs, graph_nodes_[i].centroid, true);
    if (d < best_sd) {
      best_sd = d;
      start_id = i;
    }
  }
  if (start_id == N || best_sd > 1.2) {
    return res;
  }

  auto is_avoided = [&](std::size_t nid) -> bool {
    if (avoid_points.empty()) return false;
    for (const auto& ap : avoid_points) {
      if (ap.size() != cfg_.obs_dim) continue;
      if (!modes_differ(graph_nodes_[nid].centroid, ap) &&
          continuous_dist(graph_nodes_[nid].centroid, ap, true) < avoid_radius) {
        return true;
      }
    }
    return false;
  };

  const double r_std = reward_std();
  const double haz_thresh = rew_mean_ - 1.5 * r_std;

  // Helper: run Dijkstra over directed empirical transition graph with optional penalized edges
  auto run_dijkstra = [&](const std::vector<bool>& penalized_edges,
                          double& out_best_total,
                          std::vector<std::size_t>& out_nodes,
                          std::vector<std::size_t>& out_edges,
                          double& out_risk_score) -> bool {
    const double kInf = std::numeric_limits<double>::infinity();
    std::vector<double> dist(N, kInf);
    std::vector<std::size_t> parent(N, N);
    std::vector<std::size_t> parent_edge(N, graph_edges_.size());
    using QItem = std::pair<double, std::size_t>;
    std::priority_queue<QItem, std::vector<QItem>, std::greater<QItem>> pq;

    dist[start_id] = 0.0;
    pq.push({0.0, start_id});

    while (!pq.empty()) {
      const auto [d_u, u] = pq.top();
      pq.pop();
      if (d_u > dist[u] + 1e-12) continue;

      for (std::size_t ei : graph_adj_[u]) {
        const auto& e = graph_edges_[ei];
        const std::size_t v = e.to;
        if (v == u) continue;

        const double mr = e.mean_rew();
        const double step_rew_cost = -std::clamp(mr, -25.0, 5.0) * 0.65;
        const double edge_eff_rew =
            (e.count >= 4) ? (0.75 * mr + 0.25 * e.min_rew) : e.min_rew;
        const double edge_haz_pen =
            (edge_eff_rew < haz_thresh) ? std::min(32.0, (rew_mean_ - edge_eff_rew) * 1.45) : 0.0;
        const double node_eff_rew =
            (graph_nodes_[v].visits >= 4)
                ? (0.75 * graph_nodes_[v].mean_rew() + 0.25 * graph_nodes_[v].min_rew)
                : graph_nodes_[v].min_rew;
        const double node_haz_pen =
            (node_eff_rew < haz_thresh)
                ? std::min(24.0, (rew_mean_ - node_eff_rew) * 0.95)
                : 0.0;
        const double seg_risk =
            e.is_mode_switch ? 0.0
                             : estimate_segment_risk(graph_nodes_[u].centroid,
                                                     graph_nodes_[v].centroid, 5);
        const double seg_pen = std::min(16.0, 1.4 * seg_risk);
        const double stall_pen = (!e.is_mode_switch && e.mean_disp() < 0.06) ? 4.5 : 0.0;
        const double avoid_pen = is_avoided(v) ? 35.0 : 0.0;
        const double alt_pen = (!penalized_edges.empty() && penalized_edges[ei]) ? 18.0 : 0.0;
        const double cost = std::max(0.25, 1.0 + step_rew_cost) + edge_haz_pen + node_haz_pen +
                            seg_pen + stall_pen + avoid_pen + alt_pen;

        if (d_u + cost < dist[v]) {
          dist[v] = d_u + cost;
          parent[v] = u;
          parent_edge[v] = ei;
          pq.push({dist[v], v});
        }
      }

      // Metric-continuity bridge: between safe visited nodes in the SAME continuous mode within
      // short local distance, permit verified hazard-free continuous traversal even if sparse
      // exploration did not record that exact directed edge yet.
      const double u_eff_rew =
          (graph_nodes_[u].visits >= 4)
              ? (0.75 * graph_nodes_[u].mean_rew() + 0.25 * graph_nodes_[u].min_rew)
              : graph_nodes_[u].min_rew;
      if (u_eff_rew >= haz_thresh &&
          graph_nodes_[u].stall_cnt * 2 <= std::max<std::size_t>(1, graph_nodes_[u].out_steps)) {
        for (std::size_t v = 0; v < N; ++v) {
          if (v == u || graph_nodes_[v].visits == 0) continue;
          const double v_eff_rew =
              (graph_nodes_[v].visits >= 4)
                  ? (0.75 * graph_nodes_[v].mean_rew() + 0.25 * graph_nodes_[v].min_rew)
                  : graph_nodes_[v].min_rew;
          if (v_eff_rew < haz_thresh ||
              modes_differ(graph_nodes_[u].centroid, graph_nodes_[v].centroid)) {
            continue;
          }
          const double d_uv = continuous_dist(graph_nodes_[u].centroid, graph_nodes_[v].centroid, true);
          if (d_uv > 0.72 || d_uv < 1e-4) continue;
          const double seg_r =
              estimate_segment_risk(graph_nodes_[u].centroid, graph_nodes_[v].centroid, 7);
          if (seg_r > 0.45) continue;
          const double mr_v = graph_nodes_[v].mean_rew();
          const double step_rew_cost = -std::clamp(mr_v, -25.0, 5.0) * 0.65;
          const double avoid_pen = is_avoided(v) ? 35.0 : 0.0;
          const double cost = 1.4 + 1.5 * d_uv + std::max(0.0, step_rew_cost) +
                              1.8 * seg_r + avoid_pen;
          if (d_u + cost < dist[v]) {
            dist[v] = d_u + cost;
            parent[v] = u;
            parent_edge[v] = graph_edges_.size();
            pq.push({dist[v], v});
          }
        }
      }
    }

    std::size_t best_goal = N;
    out_best_total = kInf;
    const double start_gd = goal_dist_fn(graph_nodes_[start_id].centroid);
    for (std::size_t i = 0; i < N; ++i) {
      if (i == start_id || !std::isfinite(dist[i])) continue;
      const double gd = goal_dist_fn(graph_nodes_[i].centroid);
      if (gd >= start_gd - 0.05) continue;
      const double total = dist[i] + 22.0 * gd;
      if (total < out_best_total) {
        out_best_total = total;
        best_goal = i;
      }
    }
    if (best_goal == N || best_goal == start_id) return false;

    out_nodes.clear();
    out_edges.clear();
    std::size_t cur = best_goal;
    while (cur != start_id && cur != N) {
      out_nodes.push_back(cur);
      out_edges.push_back(parent_edge[cur]);
      cur = parent[cur];
    }
    std::reverse(out_nodes.begin(), out_nodes.end());
    std::reverse(out_edges.begin(), out_edges.end());

    // Compute unpenalized empirical risk+distance score for fair multi-plan comparison
    double raw_risk = 0.0;
    double raw_rew_cost = 0.0;
    for (std::size_t k = 0; k < out_edges.size(); ++k) {
      const std::size_t ei = out_edges[k];
      if (ei < graph_edges_.size()) {
        const auto& e = graph_edges_[ei];
        raw_rew_cost += std::max(0.25, 1.0 - std::clamp(e.mean_rew(), -25.0, 5.0) * 0.65);
        if (!e.is_mode_switch) {
          raw_risk += estimate_segment_risk(graph_nodes_[e.from].centroid,
                                            graph_nodes_[e.to].centroid, 5);
          if (e.min_rew < haz_thresh) raw_risk += std::min(10.0, rew_mean_ - e.min_rew);
        }
      } else {
        const std::size_t to_n = out_nodes[k];
        raw_rew_cost += 1.6 + std::max(0.0, -std::clamp(graph_nodes_[to_n].mean_rew(), -25.0, 5.0) * 0.65);
      }
    }
    out_risk_score = raw_rew_cost + 2.0 * raw_risk + 10.0 * goal_dist_fn(graph_nodes_[best_goal].centroid);
    return true;
  };

  double total1 = 0.0, score1 = 0.0;
  std::vector<std::size_t> nodes1, edges1;
  if (!run_dijkstra({}, total1, nodes1, edges1, score1)) {
    return res;
  }

  // Generate an alternative route by penalizing the riskiest/midpoint edge of Route 1,
  // and keep whichever route has strictly lower empirical risk-adjusted score.
  std::vector<std::size_t>* chosen_nodes = &nodes1;
  std::vector<std::size_t>* chosen_edges = &edges1;
  double chosen_cost = total1;

  double total2 = 0.0, score2 = 0.0;
  std::vector<std::size_t> nodes2, edges2;
  if (!edges1.empty()) {
    std::vector<bool> pen(graph_edges_.size(), false);
    std::size_t worst_k = edges1.size() / 2;
    double worst_r = -1.0;
    for (std::size_t k = 0; k < edges1.size(); ++k) {
      if (edges1[k] >= graph_edges_.size()) continue;
      const auto& e = graph_edges_[edges1[k]];
      if (e.is_mode_switch) continue;
      const double er = estimate_segment_risk(graph_nodes_[e.from].centroid,
                                              graph_nodes_[e.to].centroid, 5) -
                        e.min_rew;
      if (er > worst_r) {
        worst_r = er;
        worst_k = k;
      }
    }
    if (worst_r > 0.5 && edges1[worst_k] < graph_edges_.size()) {
      pen[edges1[worst_k]] = true;
      if (run_dijkstra(pen, total2, nodes2, edges2, score2) && score2 + 0.25 < score1) {
        chosen_nodes = &nodes2;
        chosen_edges = &edges2;
        chosen_cost = total2;
      }
    }
  }

  res.found = true;
  res.path_cost = chosen_cost;
  for (std::size_t k = 0; k < chosen_nodes->size(); ++k) {
    const std::size_t ei = (*chosen_edges)[k];
    if (ei >= graph_edges_.size()) {
      res.waypoints.push_back(graph_nodes_[(*chosen_nodes)[k]].centroid);
      res.first_actions.push_back(math::Vector(cfg_.action_dim, 0.0));
      res.is_switch_target.push_back(false);
      continue;
    }
    const auto& e = graph_edges_[ei];
    const bool sw = e.is_mode_switch;
    if (sw) res.contains_mode_switch = true;
    // Use de-biased interior centroid of the mode-switch cluster when available
    // (cancels entry-boundary hit-density skew without domain priors)
    if (sw && e.switch_target_obs.size() == cfg_.obs_dim) {
      math::Vector best_sw = e.switch_target_obs;
      std::size_t best_cnt = 0;
      const SwitchCluster* best_sc = nullptr;
      for (const auto& sc : switch_clusters_) {
        if (!modes_differ(sc.target_centroid, e.switch_target_obs) &&
            continuous_dist(sc.target_centroid, e.switch_target_obs, true) < 1.25 &&
            sc.count > best_cnt) {
          best_cnt = sc.count;
          best_sc = &sc;
        }
      }
      if (best_sc != nullptr && best_sc->min_obs.size() == cfg_.obs_dim) {
        double in_norm = 0.0;
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          if (!is_mode_dimension(d)) {
            in_norm += best_sc->inward_dir[d] * best_sc->inward_dir[d];
          }
        }
        in_norm = std::sqrt(in_norm);
        for (std::size_t d = 0; d < cfg_.obs_dim; ++d) {
          if (is_mode_dimension(d)) {
            best_sw[d] = best_sc->target_centroid[d];
          } else {
            const double bbox_mid = 0.5 * (best_sc->min_obs[d] + best_sc->max_obs[d]);
            const double in_u = (in_norm > 1e-6) ? (best_sc->inward_dir[d] / in_norm) : 0.0;
            const double span = best_sc->max_obs[d] - best_sc->min_obs[d];
            const double interior =
                0.15 * best_sc->target_centroid[d] + 0.85 * bbox_mid + 0.12 * std::min(0.6, span) * in_u;
            best_sw[d] = std::clamp(interior, best_sc->min_obs[d], best_sc->max_obs[d]);
          }
        }
      } else if (best_sc != nullptr) {
        best_sw = best_sc->target_centroid;
      }
      res.waypoints.push_back(std::move(best_sw));
    } else {
      res.waypoints.push_back(graph_nodes_[(*chosen_nodes)[k]].centroid);
    }
    res.first_actions.push_back(e.last_action);
    res.is_switch_target.push_back(sw);
  }
  return res;
}

}  // namespace redqueen::simulation
