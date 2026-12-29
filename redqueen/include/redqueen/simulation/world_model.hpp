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
                                                 math::Vector* out_final_obs = nullptr,
                                                 double reward_weight = 1.0,
                                                 bool use_empirical_hazard = false);

  // Imagines terminal observation & cumulative reward for a sequence of actions from current state
  math::Vector imagine_observation(const std::vector<math::Vector>& candidate_actions, double dt,
                                   double* out_total_reward = nullptr) const;
  math::Vector imagine_and_advance(const std::vector<math::Vector>& candidate_actions, double dt,
                                   double* out_total_reward = nullptr);

  // Epistemic uncertainty from prior latent variance and prior-posterior KL divergence
  double estimate_prior_uncertainty() const;
  double epistemic_novelty(const math::Vector& obs) const;

  // Domain-agnostic Episodic Transition Topology Graph (complements smooth linear RSSM decoding
  // on discontinuous dynamics, rare mode switches, and high-penalty regions without domain priors).
  struct TransitionNode {
    math::Vector centroid;
    std::size_t visits = 0;
    double sum_rew = 0.0;
    double min_rew = 0.0;
    double sum_disp = 0.0;
    std::size_t out_steps = 0;
    std::size_t stall_cnt = 0;
    double mean_rew() const noexcept {
      return (visits > 0) ? (sum_rew / static_cast<double>(visits)) : 0.0;
    }
  };

  struct TransitionEdge {
    std::size_t from = 0;
    std::size_t to = 0;
    std::size_t count = 0;
    std::size_t switch_count = 0;
    double sum_rew = 0.0;
    double min_rew = 0.0;
    double sum_disp = 0.0;
    bool is_mode_switch = false;
    math::Vector last_action;
    math::Vector switch_target_obs;
    double mean_rew() const noexcept {
      return (count > 0) ? (sum_rew / static_cast<double>(count)) : 0.0;
    }
    double mean_disp() const noexcept {
      return (count > 0) ? (sum_disp / static_cast<double>(count)) : 0.0;
    }
  };

  struct HazardSample {
    math::Vector obs;
    double penalty = 0.0;
  };

  struct SwitchCluster {
    math::Vector target_centroid;
    math::Vector min_obs;
    math::Vector max_obs;
    math::Vector inward_dir;
    std::size_t count = 0;
  };

  struct GraphPathResult {
    bool found = false;
    std::vector<math::Vector> waypoints;
    std::vector<math::Vector> first_actions;
    std::vector<bool> is_switch_target;
    double path_cost = 0.0;
    bool contains_mode_switch = false;
  };

  void record_transition(const math::Vector& prev_obs, const math::Vector& action,
                         const math::Vector& next_obs, double reward);
  // Records empirical transition graph, mode switches, and hazard samples WITHOUT updating
  // parametric RLS/neural transition weights (allows test-time safety awareness under frozen weights).
  void record_empirical_observation(const math::Vector& prev_obs, const math::Vector& action,
                                    const math::Vector& next_obs, double reward);
  bool is_mode_dimension(std::size_t dim) const noexcept;
  bool has_mode_transition_between(const math::Vector& a, const math::Vector& b) const noexcept;
  bool goal_mode_satisfied(const math::Vector& obs, const math::Vector& goal_obs) const noexcept;
  double estimate_point_risk(const math::Vector& pt) const noexcept;
  double estimate_segment_risk(const math::Vector& a, const math::Vector& b,
                               std::size_t samples = 9) const noexcept;
  GraphPathResult plan_graph_waypoints(const math::Vector& start_obs, const math::Vector& goal_obs,
                                       const std::vector<math::Vector>& avoid_points = {},
                                       double avoid_radius = 0.42) const;
  std::size_t graph_node_count() const noexcept { return graph_nodes_.size(); }
  std::size_t graph_edge_count() const noexcept { return graph_edges_.size(); }
  double dim_weight(std::size_t d) const noexcept;
  double reward_mean() const noexcept { return rew_mean_; }
  double reward_std() const noexcept;
  double reward_model_mse() const noexcept { return ema_reward_mse_; }
  // Phase 0 (P0.3): innovation-adaptive action-coupling dynamics diagnostics
  std::size_t act_dyn_updates() const noexcept { return act_dyn_updates_; }
  double act_dyn_mse_ema() const noexcept { return act_dyn_mse_ema_; }
  double last_act_dyn_lambda() const noexcept { return last_act_dyn_lambda_; }
  std::size_t act_dyn_surge_streak() const noexcept { return act_dyn_surge_streak_; }
  bool act_dyn_ready() const noexcept { return act_dyn_updates_ >= cfg_.action_dim + 1; }
  bool has_hazard_samples() const noexcept { return !hazard_samples_.empty(); }
  bool has_obs_stats() const noexcept { return has_obs_stats_; }
  double obs_min_bound(std::size_t d) const noexcept {
    return (has_obs_stats_ && d < obs_min_.size()) ? obs_min_[d] : -1.5;
  }
  double obs_max_bound(std::size_t d) const noexcept {
    return (has_obs_stats_ && d < obs_max_.size()) ? obs_max_[d] : 1.5;
  }

  // Stage 6.2: Continual learning transition replay & synaptic stabilization (EWC)
  void set_ewc_lambda(double lambda);
  double ewc_lambda() const noexcept { return ewc_lambda_; }
  void accumulate_importance(double decay = 0.94);
  void snapshot_consolidation_anchor(double ema_blend = 0.35);
  void clear_importance();
  double fisher_importance_sum() const noexcept;
  WorldModelLoss consolidate_transition_replay(const math::Vector& prev_obs,
                                               const math::Vector& action,
                                               const math::Vector& next_obs,
                                               double reward, double dt, double lr);

  // Current concatenated latent state [h_t, z_t]
  math::Vector current_latent() const;
  std::size_t latent_dim() const noexcept { return cfg_.det_dim + cfg_.stoch_dim; }
  const std::vector<double>& obs_min() const noexcept { return obs_min_; }
  const std::vector<double>& obs_max() const noexcept { return obs_max_; }

 private:
  void ensure_ewc_buffers();
  void compute_prior(const math::Vector& h, math::Vector& mu, math::Vector& std) const;
  void compute_prior_mu_inplace(const math::Vector& h, math::Vector& mu) const;
  void compute_posterior(const math::Vector& h, const math::Vector& obs, math::Vector& mu,
                         math::Vector& std) const;
  void decode_obs_and_reward(const math::Vector& h, const math::Vector& z, math::Vector& out_obs,
                             double& out_reward) const;
  void decode_obs_and_reward_inplace(const math::Vector& h, const math::Vector& z,
                                     math::Vector& lat_buf, math::Vector& r_hid_buf,
                                     math::Vector& out_obs, double& out_reward) const;
  void update_obs_stats(const math::Vector& obs, const math::Vector* prev_obs);
  void record_transition_impl(const math::Vector& prev_obs, const math::Vector& action,
                              const math::Vector& next_obs, double reward,
                              bool update_parametric_dyn);
  std::size_t find_or_insert_node(const math::Vector& obs);
  bool modes_differ(const math::Vector& a, const math::Vector& b) const noexcept;
  double continuous_dist(const math::Vector& a, const math::Vector& b,
                         bool weighted = false) const noexcept;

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

  // Online Episodic Transition Topology Graph state (bounded fixed capacity)
  static constexpr std::size_t kMaxGraphNodes = 260;
  static constexpr std::size_t kMaxHazardSamples = 200;
  std::vector<double> obs_min_;
  std::vector<double> obs_max_;
  std::vector<double> obs_mean_;
  std::vector<double> obs_m2_;
  std::vector<double> prev_delta_;
  std::vector<double> delta_autocorr_num_;
  std::vector<double> delta_sq_sum_;
  std::vector<double> delta_abs_sum_;
  std::vector<std::size_t> zero_step_cnt_;
  std::vector<std::size_t> large_jump_cnt_;
  bool has_obs_stats_ = false;
  std::size_t obs_stat_cnt_ = 0;
  std::size_t trans_cnt_ = 0;
  double rew_mean_ = 0.0;
  double rew_m2_ = 0.0;
  std::size_t rew_cnt_ = 0;
  double ema_reward_mse_ = 0.0;
  bool has_ema_reward_mse_ = false;

  math::Vector prev_obs_graph_;
  bool has_prev_obs_graph_ = false;
  math::Vector last_sensed_obs_;
  bool has_last_sensed_obs_ = false;
  math::Vector online_prior_innov_;
  math::Vector online_prior_innov_sq_;
  bool has_online_prior_innov_ = false;
  std::size_t rls_feat_dim_ = 0;
  math::Matrix rls_W_;
  math::Matrix rls_P_;
  std::size_t rls_updates_ = 0;
  std::size_t dyn_feat_dim_ = 0;
  math::Matrix dyn_W_;
  math::Matrix dyn_P_;
  std::size_t dyn_updates_ = 0;
  double dyn_pred_mse_ema_ = 1.0;
  bool has_dyn_pred_mse_ = false;
  double rssm_obs_mse_ema_ = 1.0;
  bool has_rssm_obs_mse_ = false;
  // Phase 0 (P0.3): compact action-delta Jacobian estimator (Delta s ~= b + B a) with VFF-RLS
  std::size_t act_dyn_feat_dim_ = 0;
  math::Matrix act_dyn_W_;
  math::Matrix act_dyn_P_;
  std::size_t act_dyn_updates_ = 0;
  double act_dyn_mse_ema_ = 0.05;
  double act_dyn_err_base_ema_ = 0.01;
  bool has_act_dyn_mse_ = false;
  std::size_t act_dyn_surge_streak_ = 0;
  double last_act_dyn_lambda_ = 0.96;
  std::vector<TransitionNode> graph_nodes_;
  std::vector<TransitionEdge> graph_edges_;
  std::vector<std::vector<std::size_t>> graph_adj_;
  std::vector<HazardSample> hazard_samples_;
  std::vector<SwitchCluster> switch_clusters_;

  // Stage 6.2 EWC buffers (allocated lazily)
  double ewc_lambda_ = 0.0;
  bool ewc_initialized_ = false;
  bool has_anchor_ = false;
  bool has_last_grad_ = false;
  math::Matrix omega_W_prior_mu_, omega_W_post_mu_, omega_W_dec_obs_, omega_W_dec_rew1_;
  math::Vector omega_b_prior_mu_, omega_b_post_mu_, omega_b_dec_obs_, omega_b_dec_rew1_, omega_w_dec_rew2_;
  double omega_b_dec_rew2_ = 0.0;
  math::Matrix star_W_prior_mu_, star_W_post_mu_, star_W_dec_obs_, star_W_dec_rew1_;
  math::Vector star_b_prior_mu_, star_b_post_mu_, star_b_dec_obs_, star_b_dec_rew1_, star_w_dec_rew2_;
  double star_b_dec_rew2_ = 0.0;
  math::Matrix last_gW_prior_mu_, last_gW_post_mu_, last_gW_dec_obs_, last_gW_dec_rew1_;
  math::Vector last_gb_prior_mu_, last_gb_post_mu_, last_gb_dec_obs_, last_gb_dec_rew1_, last_gw_dec_rew2_;
  double last_gb_dec_rew2_ = 0.0;
};

}  // namespace redqueen::simulation
