#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::control {

class SelfEvaluator final : public arch::ISelfEvaluator {
 public:
  explicit SelfEvaluator(double ema_alpha = 0.1, double anomaly_z_threshold = 2.5);

  arch::EvaluationReport evaluate(const arch::CognitiveState& state) override;

  arch::PlasticitySignal suggest_plasticity(const arch::EvaluationReport& report,
                                            double base_lr) const noexcept;

  void reset();

 private:
  double ema_alpha_ = 0.1;
  double anomaly_z_threshold_ = 2.5;
  double running_mean_err_ = 0.0;
  double running_var_err_ = 1e-4;
  std::uint64_t count_ = 0;
};

// =========================================================================
// Adaptive Internal Representation (Priority 2)
// Self-organizing encoder over raw observable telemetry with:
//   - online input statistics whitening (no manual normalization constants)
//   - Sanger/Oja decorrelating Hebbian + outcome-modulated error learning
//   - autonomous residual/aliasing-driven dimension growth & dormant pruning
// =========================================================================
struct AdaptiveRepConfig {
  std::size_t raw_dim = 12;
  std::size_t init_dim = 4;
  std::size_t min_dim = 2;
  std::size_t max_dim = 24;
  double growth_residual_thresh = 0.22;
  double prune_var_thresh = 5e-4;
  std::uint64_t seed = 202615ULL;
};

class AdaptiveRepresentation {
 public:
  explicit AdaptiveRepresentation(const AdaptiveRepConfig& cfg = {});

  // Encodes raw observable vector into padded max_dim vector (only [0..active_dim-1] active).
  math::Vector encode(const math::Vector& raw_input) const;

  // Adapts normalization, encoder/decoder weights, and triggers structural growth or pruning.
  // Returns true if active dimensionality changed (growth or pruning).
  struct AdaptOutcome {
    math::Vector latent_rep;
    double recon_error = 0.0;
    double aliasing_score = 0.0;
    bool grew = false;
    bool pruned = false;
    std::size_t changed_dim_idx = 0;
    std::size_t active_dim = 0;
  };
  AdaptOutcome adapt(const math::Vector& raw_input, double outcome_td_signal, double lr);

  // Dynamically appends new raw sensory/telemetry channels without losing learned weights
  void expand_input_channel(std::size_t add_channels = 1);

  std::size_t active_dim() const noexcept { return active_dim_; }
  std::size_t max_dim() const noexcept { return cfg_.max_dim; }
  std::size_t raw_dim() const noexcept { return cfg_.raw_dim; }
  std::size_t growth_events() const noexcept { return growth_events_; }
  std::size_t prune_events() const noexcept { return prune_events_; }
  std::size_t input_expansion_events() const noexcept { return input_expansions_; }
  double recon_error_ema() const noexcept { return recon_err_ema_; }
  double aliasing_ema() const noexcept { return aliasing_ema_; }

 private:
  math::Vector normalize_raw(const math::Vector& raw_input) const;

  AdaptiveRepConfig cfg_;
  math::DeterministicRng rng_;
  std::size_t active_dim_ = 4;

  math::Vector raw_mean_;
  math::Vector raw_var_;
  std::uint64_t obs_count_ = 0;

  math::Matrix W_enc_;  // max_dim x raw_dim
  math::Vector b_enc_;  // max_dim
  math::Matrix W_dec_;  // raw_dim x max_dim

  math::Vector unit_var_ema_;
  std::vector<std::uint64_t> unit_age_;
  math::Vector prev_z_;
  bool has_prev_z_ = false;
  double recon_err_ema_ = 0.0;
  double aliasing_ema_ = 0.0;
  double recon_err_at_last_growth_ = 1.0;
  std::size_t steps_since_struct_ = 0;
  std::size_t growth_events_ = 0;
  std::size_t prune_events_ = 0;
  std::size_t input_expansions_ = 0;
};

// =========================================================================
// Dynamic Cognitive Topology & Adaptive Operators
// Connects core computational hubs (obs, mem, neural, wm, hyp, sim) with
// runtime-spawned nonlinear operator nodes and learnable directed edges.
// Topology grows when persistent residual/epistemic bottlenecks arise and
// prunes weak low-utility operators to maintain metabolic efficiency.
// =========================================================================
struct AdaptiveOperatorNode {
  std::size_t id = 0;
  std::vector<double> in_weights;   // directed weighted connections from prior hubs/operators
  std::vector<double> out_weights;  // feedback weights toward core modulation channels
  double bias = 0.0;
  double activation = 0.0;
  double activity_ema = 0.0;
  double utility_ema = 0.0;
  std::uint64_t age = 0;
  std::string origin_reason;
};

struct DynamicTopologyConfig {
  std::size_t num_hubs = 6;       // initial hubs [obs_norm, mem_fam, neural_err, wm_occ, hyp_err, ep_unc]
  std::size_t max_hubs = 16;      // dynamic hub expansion ceiling
  std::size_t init_operators = 2;
  std::size_t max_operators = 16;
  std::size_t min_operators = 1;
  double edge_prune_thresh = 0.015;
  std::uint64_t seed = 202699ULL;
};

class DynamicCognitiveGraph {
 public:
  explicit DynamicCognitiveGraph(const DynamicTopologyConfig& cfg = {});

  // Computes directed modulation vector (size = num_hubs) from current hub signals
  math::Vector forward(const math::Vector& hub_signals);

  // Local three-factor plasticity over directed edges & operator parameters
  void adapt(const math::Vector& hub_signals, double td_delta, double residual_err, double lr);

  // Dynamically spawns a new nonlinear cognitive operator node driven by an objective
  bool spawn_operator(const math::Vector& hub_signals, const std::string& reason);

  // Prunes redundant/low-utility operators and weak directed connections
  std::size_t prune_weak_operators();

  // Dynamically spawns a new hub node beyond initial num_hubs (preserves existing weights)
  bool expand_hub(const std::string& reason);

  // Prunes the most recently expanded hub back down toward initial_num_hubs_
  bool prune_last_expanded_hub();

  std::size_t hub_count() const noexcept { return cfg_.num_hubs; }
  std::size_t initial_hub_count() const noexcept { return initial_num_hubs_; }
  std::size_t hub_expansions() const noexcept { return hub_expansions_; }
  std::size_t hub_prunes() const noexcept { return hub_prunes_; }
  std::size_t operator_count() const noexcept { return operators_.size(); }
  std::size_t active_edge_count() const noexcept;
  std::size_t spawn_events() const noexcept { return spawn_events_; }
  std::size_t prune_events() const noexcept { return prune_events_; }
  double topology_density() const noexcept;
  const std::vector<AdaptiveOperatorNode>& operators() const noexcept { return operators_; }

 private:
  DynamicTopologyConfig cfg_;
  std::size_t initial_num_hubs_ = 6;
  math::DeterministicRng rng_;
  std::vector<AdaptiveOperatorNode> operators_;
  std::vector<double> hub_out_adj_;  // num_hubs x num_hubs direct hub-to-hub routing
  std::size_t next_op_id_ = 0;
  std::size_t spawn_events_ = 0;
  std::size_t prune_events_ = 0;
  std::size_t hub_expansions_ = 0;
  std::size_t hub_prunes_ = 0;
};

// =========================================================================
// Open-Ended Strategy Prototype & Continuous Control (Priorities 1 & 4)
// Gains vector g in [0, 1]^6 modulates cognitive resource allocation:
//   0: associative memory recall gain
//   1: neural predictive & temporal plasticity gain
//   2: world-model internal simulation / rollout depth gain
//   3: hypothesis testing & structural synthesis gain
//   4: hippocampal-neocortical consolidation replay gain
//   5: epistemic novelty / exploration drive gain
// =========================================================================
inline constexpr std::size_t kNumCognitiveGains = 6;

struct LearnedStrategy {
  std::size_t id = 0;
  std::string name;
  math::Vector gains;             // size = kNumCognitiveGains in [0, 1]
  math::Vector context_centroid;  // adaptive representation centroid
  double utility_ema = 0.0;
  double td_advantage_ema = 0.0;
  std::size_t usage_count = 0;
  std::uint64_t last_used_step = 0;
};

struct ContinuousPolicyDecision {
  math::Vector gains;             // executed continuous cognitive allocation vector [0..1]^6
  std::size_t matched_strategy_id = 0;
  bool was_exploratory = false;
  bool strategy_crystallized = false;
  double predicted_value = 0.0;
};

struct ControlChannelRecord {
  std::size_t id = 0;
  std::string label;
  std::string origin_reason;
  double baseline_score = 0.0;
  double validated_score = 0.0;
  double utility_ema = 0.0;
  std::size_t usage_count = 0;
  bool accepted = false;
  bool retained = false;
  bool pruned = false;
};

struct ControllerConfig {
  std::size_t state_feature_dim = 8;
  std::size_t hidden_dim = 24;
  std::size_t num_actions = 7;
  std::size_t continuous_gain_dim = kNumCognitiveGains;
  std::size_t max_continuous_gain_dim = 16;
  std::size_t max_strategies = 24;
  double gamma = 0.92;
  double lr_actor = 0.04;
  double lr_critic = 0.08;
  double trace_lambda = 0.75;
  double temperature = 0.5;
  bool use_metabolic_resting_bias = true;
  std::uint64_t seed = 202606ULL;
};

// PBWM-inspired Two-Layer Nonlinear Actor-Critic Basal Ganglia Controller
// Supports both discrete gating (backward compatible) and continuous open-ended
// cognitive strategy synthesis with true temporal TD(lambda) eligibility traces.
class PbwmController final : public arch::ICognitiveController {
 public:
  explicit PbwmController(const ControllerConfig& cfg = {});

  arch::ControlAction select_action(const arch::CognitiveState& state,
                                      const arch::EvaluationReport& eval) override;

  std::size_t select_from_features(const math::Vector& features, bool explore = true);

  double learn_td(const math::Vector& prev_features, std::size_t prev_action, double reward,
                  const math::Vector& next_features, bool terminal);

  double learn_q_td(const math::Vector& prev_features, std::size_t prev_action, double reward,
                    const math::Vector& next_features, bool terminal);

  std::size_t select_epsilon_greedy(const math::Vector& features, double epsilon);
  std::size_t select_epsilon_greedy_subset(const math::Vector& features, std::size_t active_actions,
                                           double epsilon);

  // Continuous open-ended cognitive allocation & emergent strategy discovery
  ContinuousPolicyDecision select_continuous_strategy(const math::Vector& features,
                                                      double exploration_std,
                                                      std::uint64_t step);

  // True temporal transition update (s_t, g_t, r_t, s_{t+1}, terminal) using TD(lambda) traces.
  // Returns TD error delta; also evaluates whether (g_t, advantage) warrants crystallizing or
  // pruning a strategy prototype in StrategyLibrary.
  double learn_temporal_continuous(const math::Vector& prev_features,
                                   const math::Vector& prev_gains,
                                   std::size_t prev_strat_id,
                                   double reward,
                                   const math::Vector& next_features,
                                   bool terminal,
                                   bool allow_crystallize,
                                   std::uint64_t step,
                                   bool* out_crystallized = nullptr,
                                   const math::Vector* channel_grad = nullptr);

  // Initializes incoming actor/critic weights cleanly when AdaptiveRepresentation spawns a new dim
  void on_representation_dim_grown(std::size_t new_dim_idx);

  // Demand-driven expansion/pruning of cognitive control channels beyond kNumCognitiveGains
  int expand_control_channel(const std::string& label,
                             const std::string& origin_reason,
                             double rest_bias = -0.30,
                             double baseline_score = 0.0);
  bool prune_control_channel(std::size_t channel_idx);
  void record_channel_utility(std::size_t channel_idx, double marginal_delta, double score);

  void reset_traces();
  void set_temperature(double temp) noexcept { cfg_.temperature = std::max(temp, 0.05); }
  double last_td_error() const noexcept { return last_td_error_; }
  std::size_t channel_dim() const noexcept { return cfg_.continuous_gain_dim; }
  std::size_t initial_channel_dim() const noexcept { return initial_gain_dim_; }
  std::size_t expanded_channel_count() const noexcept { return channel_expansions_; }
  std::size_t channel_prunes() const noexcept { return channel_prunes_; }
  const std::vector<ControlChannelRecord>& channel_records() const noexcept { return channel_records_; }
  const std::vector<LearnedStrategy>& strategy_library() const noexcept { return strategies_; }
  std::size_t strategy_crystallizations() const noexcept { return crystallizations_; }
  std::size_t strategy_prunes() const noexcept { return strategy_prunes_; }

 private:
  void forward_actor_hidden(const math::Vector& features, math::Vector& out_h, math::Vector& out_hp) const;
  void forward_critic_hidden(const math::Vector& features, math::Vector& out_h, math::Vector& out_hp) const;
  math::Vector extract_cognitive_features(const arch::CognitiveState& state,
                                          const arch::EvaluationReport& eval) const;
  math::Vector compute_continuous_raw(const math::Vector& h, const math::Vector& features) const;
  math::Vector compute_continuous_mean(const math::Vector& h, const math::Vector& features) const;

  ControllerConfig cfg_;
  math::DeterministicRng rng_;

  // Decoupled conjunctive hidden representations for Actor and Critic
  math::Matrix W_hid_actor_;
  math::Vector b_hid_actor_;
  math::Matrix W_hid_critic_;
  math::Vector b_hid_critic_;

  // Discrete Actor & Continuous Actor heads + Critic head
  math::Matrix W_actor_;
  math::Vector b_actor_;
  math::Matrix W_cont_actor_;
  math::Vector b_cont_actor_;
  math::Vector b_rest_cont_;
  math::Vector w_critic_;
  double b_critic_ = 0.0;

  // TD(lambda) eligibility traces (discrete + continuous actor + critic)
  math::Matrix e_hid_actor_;
  math::Vector e_bhid_actor_;
  math::Matrix e_hid_critic_;
  math::Vector e_bhid_critic_;
  math::Matrix e_actor_;
  math::Matrix e_cont_actor_;
  math::Vector e_bcont_actor_;
  math::Vector e_critic_;

  // Direct context-to-gain residual skip weights, direct critic skip, & causal transition predictor
  math::Matrix W_direct_cont_;  // continuous_gain_dim x state_feature_dim
  math::Matrix e_direct_cont_;
  math::Vector w_direct_critic_;  // state_feature_dim
  math::Vector e_direct_critic_;
  math::Matrix W_trans_pred_;   // state_feature_dim x (state_feature_dim + continuous_gain_dim)
  double trans_var_ema_ = 0.25;
  double trans_err_ema_ = 0.05;
  double causal_continuity_ema_ = 0.85;
  std::uint64_t transition_count_ = 0;

  // Emergent Strategy Archive (no predefined task recipes!)
  std::vector<LearnedStrategy> strategies_;
  std::size_t next_strat_id_ = 0;
  std::size_t crystallizations_ = 0;
  std::size_t strategy_prunes_ = 0;
  double rolling_utility_ema_ = 0.0;
  double act_dev_ema_ = 0.18;
  double last_exploration_std_ = 0.15;
  math::Vector last_noise_z_;
  bool has_last_noise_z_ = false;

  double last_td_error_ = 0.0;
  std::size_t initial_gain_dim_ = kNumCognitiveGains;
  std::size_t channel_expansions_ = 0;
  std::size_t channel_prunes_ = 0;
  std::vector<ControlChannelRecord> channel_records_;
};

}  // namespace redqueen::control
