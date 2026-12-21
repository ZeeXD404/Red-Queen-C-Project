#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"
#include "redqueen/neural/cfc_cell.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace redqueen::simulation {

struct WorldModelConfig {
  std::size_t obs_dim = 4;
  std::size_t action_dim = 2;
  std::size_t det_dim = 24;   // Deterministic CfC state h_t
  std::size_t stoch_dim = 8;  // Stochastic latent state z_t
  double kl_beta = 0.05;
  double std_floor = 0.05;
  std::uint64_t seed = 202608ULL;
};

struct WorldModelLoss {
  double obs_mse = 0.0;
  double reward_mse = 0.0;
  double kl_div = 0.0;
  double total = 0.0;
};

// Non-Transformer Recurrent State-Space Model (RSSM, Hafner et al. 2019 PlaNet)
// with Closed-Form Continuous-Time (CfC) deterministic backbone and CEM mental planner.
class LatentWorldModel final : public arch::ISimulationEngine {
 public:
  explicit LatentWorldModel(const WorldModelConfig& cfg = {});

  void reset_state();

  // Updates posterior state from real observation & previous action, and trains world model online.
  WorldModelLoss observe_and_learn(const math::Vector& prev_action, const math::Vector& obs,
                                   double reward, double dt, double lr);

  // Trains RSSM + CfC transition model over a sequence with exact BPTT + open-loop imagination consistency (Hafner et al. 2019).
  WorldModelLoss learn_trajectory(const math::Vector& initial_obs,
                                  const std::vector<math::Vector>& actions,
                                  const std::vector<math::Vector>& observations,
                                  const std::vector<double>& rewards,
                                  double dt, double lr);

  // Initializes latent state from initial observation at t=0 without transition step
  void observe_initial(const math::Vector& initial_obs);

  // Advances state with posterior without learning (for real-time tracking during evaluation)
  void observe(const math::Vector& prev_action, const math::Vector& obs, double dt);

  // Executes open-loop imagination rollout from current (or given) state using candidate actions
  arch::SimulationHypothesis rollout(const math::Vector& initial_state,
                                       const std::vector<math::Vector>& candidate_actions) override;

  // Cross-Entropy Method (CEM) mental planning over action horizon H inside latent world model
  std::vector<math::Vector> plan_cem(std::size_t horizon, std::size_t num_candidates,
                                     std::size_t top_elites, std::size_t cem_iters,
                                     double action_min, double action_max, double dt,
                                     double* out_best_score = nullptr);

  // Goal-directed CEM mental planning combining learned world-model reward and goal attraction
  std::vector<math::Vector> plan_cem_toward_goal(const math::Vector& goal_obs, double goal_weight,
                                                 std::size_t horizon, std::size_t num_candidates,
                                                 std::size_t top_elites, std::size_t cem_iters,
                                                 double action_min, double action_max, double dt,
                                                 double* out_best_score = nullptr,
                                                 math::Vector* out_final_obs = nullptr);

  // Imagines terminal observation & cumulative reward for a sequence of actions from current state
  math::Vector imagine_observation(const std::vector<math::Vector>& candidate_actions, double dt,
                                   double* out_total_reward = nullptr) const;
  math::Vector imagine_and_advance(const std::vector<math::Vector>& candidate_actions, double dt,
                                   double* out_total_reward = nullptr);

  // Epistemic uncertainty from prior latent variance and prior-posterior KL divergence
  double estimate_prior_uncertainty() const;
  double epistemic_novelty(const math::Vector& obs) const;

  // Current concatenated latent state [h_t, z_t]
  math::Vector current_latent() const;
  std::size_t latent_dim() const noexcept { return cfg_.det_dim + cfg_.stoch_dim; }

 private:
  void compute_prior(const math::Vector& h, math::Vector& mu, math::Vector& std) const;
  void compute_posterior(const math::Vector& h, const math::Vector& obs, math::Vector& mu,
                         math::Vector& std) const;
  void decode_obs_and_reward(const math::Vector& h, const math::Vector& z, math::Vector& out_obs,
                             double& out_reward) const;

  WorldModelConfig cfg_;
  math::DeterministicRng rng_;
  neural::ContinuousTimeModel det_core_;

  // Prior network: h -> (mu_prior, raw_std_prior)
  math::Matrix W_prior_mu_, W_prior_std_;
  math::Vector b_prior_mu_, b_prior_std_;

  // Posterior network: [h, obs] -> (mu_post, raw_std_post)
  math::Matrix W_post_mu_, W_post_std_;
  math::Vector b_post_mu_, b_post_std_;

  // Observation & nonlinear MLP Reward decoders: [h, z] -> obs_hat, reward_hat
  math::Matrix W_dec_obs_;
  math::Vector b_dec_obs_;
  static constexpr std::size_t kRewardHiddenDim = 32;
  math::Matrix W_dec_rew1_;
  math::Vector b_dec_rew1_;
  math::Vector w_dec_rew2_;
  double b_dec_rew2_ = 0.0;

  // Adam moment buffers for RSSM projection/decoder weights
  math::Matrix mW_prior_mu_, vW_prior_mu_, mW_prior_std_, vW_prior_std_;
  math::Matrix mW_post_mu_, vW_post_mu_, mW_post_std_, vW_post_std_;
  math::Matrix mW_dec_obs_, vW_dec_obs_, mW_dec_rew1_, vW_dec_rew1_;
  math::Vector mb_prior_mu_, vb_prior_mu_, mb_prior_std_, vb_prior_std_;
  math::Vector mb_post_mu_, vb_post_mu_, mb_post_std_, vb_post_std_;
  math::Vector mb_dec_obs_, vb_dec_obs_, mb_dec_rew1_, vb_dec_rew1_;
  math::Vector mw_dec_rew2_, vw_dec_rew2_;
  double mb_dec_rew2_ = 0.0, vb_dec_rew2_ = 0.0;
  std::size_t adam_step_ = 0;

  math::Vector h_;
  math::Vector z_;
};

}  // namespace redqueen::simulation
