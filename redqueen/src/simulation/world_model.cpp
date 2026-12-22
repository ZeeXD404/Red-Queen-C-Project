#include "redqueen/simulation/world_model.hpp"

#include "redqueen/math/activations.hpp"
#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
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
  w_dec_rew2_ = math::Vector(kRewardHiddenDim, 0.0);
  for (std::size_t i = 0; i < kRewardHiddenDim; ++i) {
    w_dec_rew2_[i] = rng_.normal(0.0, 1.0 / std::sqrt(static_cast<double>(kRewardHiddenDim)));
  }
  b_dec_rew2_ = 0.0;

  h_ = math::Vector(cfg_.det_dim, 0.0);
  z_ = math::Vector(cfg_.stoch_dim, 0.0);
}

void LatentWorldModel::reset_state() {
  det_core_.reset_state();
  h_.zero();
  z_.zero();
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

void LatentWorldModel::observe_initial(const math::Vector& initial_obs) {
  if (initial_obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::observe_initial dimension mismatch");
  }
  det_core_.reset_state();
  h_.zero();
  math::Vector mu_post, std_post;
  compute_posterior(h_, initial_obs, mu_post, std_post);
  std::copy(mu_post.span().begin(), mu_post.span().end(), z_.span().begin());
}

void LatentWorldModel::observe(const math::Vector& prev_action, const math::Vector& obs, double dt) {
  if (prev_action.size() != cfg_.action_dim || obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::observe dimension mismatch");
  }
  math::Vector cfc_in(cfg_.stoch_dim + cfg_.action_dim);
  for (std::size_t i = 0; i < cfg_.stoch_dim; ++i) cfc_in[i] = z_[i];
  for (std::size_t i = 0; i < cfg_.action_dim; ++i) cfc_in[cfg_.stoch_dim + i] = prev_action[i];

  det_core_.step(cfc_in, dt, h_);
  math::Vector mu_post, std_post;
  compute_posterior(h_, obs, mu_post, std_post);
  std::copy(mu_post.span().begin(), mu_post.span().end(), z_.span().begin());
}

WorldModelLoss LatentWorldModel::observe_and_learn(const math::Vector& prev_action,
                                                   const math::Vector& obs, double reward,
                                                   double dt, double lr) {
  if (prev_action.size() != cfg_.action_dim || obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::observe_and_learn dimension mismatch");
  }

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

    math::axpy(-0.5 * lr * c_rew, r_hid.span(), w_dec_rew2_.span());
    b_dec_rew2_ -= 0.5 * lr * c_rew;
    math::ger(-0.5 * lr, d_pre.span(), lat.span(), W_dec_rew1_);
    math::axpy(-0.5 * lr, d_pre.span(), b_dec_rew1_.span());
  };

  rew_backprop(lat_post, c_rew_post, d_lat_post);
  rew_backprop(lat_prior, c_rew_prior, d_lat_prior);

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

WorldModelLoss LatentWorldModel::learn_trajectory(const math::Vector& initial_obs,
                                                  const std::vector<math::Vector>& actions,
                                                  const std::vector<math::Vector>& observations,
                                                  const std::vector<double>& rewards,
                                                  double dt, double lr) {
  const std::size_t T = actions.size();
  if (T == 0 || observations.size() != T || rewards.size() != T || initial_obs.size() != cfg_.obs_dim) {
    throw std::invalid_argument("LatentWorldModel::learn_trajectory invalid sequence lengths");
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
  }

  const double denom = static_cast<double>(ol_len * num_anchors);
  avg_loss.obs_mse = ol_obs_mse_sum / denom;
  avg_loss.reward_mse = ol_rew_mse_sum / denom;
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
  return obs_hat;
}

std::vector<math::Vector> LatentWorldModel::plan_cem_toward_goal(
    const math::Vector& goal_obs, double goal_weight, std::size_t horizon,
    std::size_t num_candidates, std::size_t top_elites, std::size_t cem_iters,
    double action_min, double action_max, double dt, double* out_best_score,
    math::Vector* out_final_obs) {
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
  math::Vector mu_p, std_p, obs_hat(cfg_.obs_dim, 0.0);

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
        double dist_sq = 0.0;
        for (std::size_t k = 0; k < cfg_.obs_dim; ++k) {
          const double diff = obs_hat[k] - goal_obs[k];
          dist_sq += diff * diff;
        }
        score += r_hat - goal_weight * dist_sq;
      }
      std::copy(obs_hat.span().begin(), obs_hat.span().end(), pop[c].final_obs.span().begin());
      pop[c].score = score;
      if (score > best_overall) {
        best_overall = score;
        best_plan = pop[c].actions;
        std::copy(obs_hat.span().begin(), obs_hat.span().end(), best_final_obs.span().begin());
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

}  // namespace redqueen::simulation
