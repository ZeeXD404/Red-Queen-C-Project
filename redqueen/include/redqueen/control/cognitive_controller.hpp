#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>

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

struct ControllerConfig {
  std::size_t state_feature_dim = 8;
  std::size_t hidden_dim = 24;
  std::size_t num_actions = 7;
  double gamma = 0.92;
  double lr_actor = 0.04;
  double lr_critic = 0.08;
  double trace_lambda = 0.75;
  double temperature = 0.5;
  std::uint64_t seed = 202606ULL;
};

// PBWM-inspired Two-Layer Nonlinear Actor-Critic Basal Ganglia Controller (O'Reilly & Frank 2006)
// Learns conjunctive Go/NoGo gating and cognitive control policies via TD(lambda) eligibility traces.
class PbwmController final : public arch::ICognitiveController {
 public:
  explicit PbwmController(const ControllerConfig& cfg = {});

  arch::ControlAction select_action(const arch::CognitiveState& state,
                                      const arch::EvaluationReport& eval) override;

  std::size_t select_from_features(const math::Vector& features, bool explore = true);

  double learn_td(const math::Vector& prev_features, std::size_t prev_action, double reward,
                  const math::Vector& next_features, bool terminal);

  // Off-policy Basal Ganglia action-value TD(0) update: delta = r + gamma * max_a' Q(s', a') - Q(s, a)
  double learn_q_td(const math::Vector& prev_features, std::size_t prev_action, double reward,
                    const math::Vector& next_features, bool terminal);

  std::size_t select_epsilon_greedy(const math::Vector& features, double epsilon);
  std::size_t select_epsilon_greedy_subset(const math::Vector& features, std::size_t active_actions,
                                           double epsilon);

  void reset_traces();
  void set_temperature(double temp) noexcept { cfg_.temperature = std::max(temp, 0.05); }
  double last_td_error() const noexcept { return last_td_error_; }

 private:
  void forward_actor_hidden(const math::Vector& features, math::Vector& out_h, math::Vector& out_hp) const;
  void forward_critic_hidden(const math::Vector& features, math::Vector& out_h, math::Vector& out_hp) const;
  math::Vector extract_cognitive_features(const arch::CognitiveState& state,
                                          const arch::EvaluationReport& eval) const;

  ControllerConfig cfg_;
  math::DeterministicRng rng_;

  // Decoupled conjunctive hidden representations for Actor and Critic
  math::Matrix W_hid_actor_;
  math::Vector b_hid_actor_;
  math::Matrix W_hid_critic_;
  math::Vector b_hid_critic_;

  // Actor & Critic heads
  math::Matrix W_actor_;
  math::Vector b_actor_;
  math::Vector w_critic_;
  double b_critic_ = 0.0;

  // TD(lambda) eligibility traces
  math::Matrix e_hid_actor_;
  math::Vector e_bhid_actor_;
  math::Matrix e_hid_critic_;
  math::Vector e_bhid_critic_;
  math::Matrix e_actor_;
  math::Vector e_critic_;

  double last_td_error_ = 0.0;
};

}  // namespace redqueen::control
