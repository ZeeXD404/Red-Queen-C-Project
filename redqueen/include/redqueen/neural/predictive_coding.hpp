#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/activations.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <vector>

namespace redqueen::neural {

struct PredictiveCodingConfig {
  // Layer dimensions from bottom (layer 0 = sensory/target) to top (layer L = latent/input)
  std::vector<std::size_t> layer_dims;
  math::ActivationKind hidden_activation = math::ActivationKind::Tanh;
  std::size_t inference_steps = 30;
  double inference_lr = 0.2;
  double weight_decay = 1e-4;
  double max_grad_norm = 5.0;
  std::uint64_t seed = 202601ULL;
};

// Hierarchical Predictive Coding Network (Rao & Ballard 1999; Whittington & Bogacz 2017)
// Top layer L predicts down to layer 0: mu_l = W_{l+1} * f(x_{l+1}) + b_l.
// Inference relaxes internal x_1..x_{L-1} to minimize Variational Free Energy F = 0.5 * sum ||x_l - mu_l||^2.
// Learning updates W_{l+1}, b_l purely locally via Hebbian product eps_l * f(x_{l+1})^T.
class PredictiveCodingNetwork final : public arch::IPredictiveSystem {
 public:
  explicit PredictiveCodingNetwork(const PredictiveCodingConfig& cfg);

  // Generative forward pass from top (input) to bottom (predicted observation)
  void predict(const math::Vector& top_input, math::Vector& out_bottom_pred);

  // IPredictiveSystem: unclamped bottom inference (returns free energy)
  double infer(const math::Vector& observation, math::Vector& out_top_state) override;

  // IPredictiveSystem: clamps top=input, bottom=target, relaxes states, applies local Hebbian update
  // Returns Variational Free Energy F before update
  double learn_step(const math::Vector& input, const math::Vector& target, double lr) override;

  // Exposes relaxation trace for energy monotonicity testing
  double relax_supervised(const math::Vector& input, const math::Vector& target,
                          std::vector<double>* energy_trace = nullptr);

  // Structural plasticity: recycles silent/dead hidden units and grows hidden capacity
  // when persistent free energy exceeds growth_fe_thresh (bounded by max_hidden_dim).
  // Returns true if hidden topology changed.
  bool structural_reorganize(double growth_fe_thresh = 0.08, std::size_t max_hidden_dim = 64,
                             std::size_t growth_step = 4);

  // Stage 6.2: Online diagonal Fisher / EWC synaptic stabilization
  void set_ewc_lambda(double lambda);
  double ewc_lambda() const noexcept { return ewc_lambda_; }
  void accumulate_fisher_importance(double decay = 0.94);
  void snapshot_consolidation_anchor(double ema_blend = 0.35);
  void clear_importance();
  double fisher_importance_sum() const noexcept;

  double last_free_energy() const noexcept { return last_free_energy_; }
  double free_energy_ema() const noexcept { return fe_ema_; }
  std::size_t num_layers() const noexcept { return cfg_.layer_dims.size(); }
  std::size_t layer_dim(std::size_t layer_idx) const { return cfg_.layer_dims.at(layer_idx); }
  std::size_t neurogenesis_events() const noexcept { return neurogenesis_events_; }
  const math::Matrix& weights(std::size_t edge_idx) const { return weights_.at(edge_idx); }
  const math::Vector& state(std::size_t layer_idx) const { return x_.at(layer_idx); }
  const math::Vector& error(std::size_t layer_idx) const { return eps_.at(layer_idx); }

 private:
  void forward_init_from_top(const math::Vector& top_input);
  double compute_errors_and_energy();
  void ensure_ewc_buffers();

  PredictiveCodingConfig cfg_;
  math::DeterministicRng struct_rng_;
  // L = layer_dims.size() - 1; edges k in [0, L-1] map layer k+1 -> layer k
  std::vector<math::Matrix> weights_;
  std::vector<math::Vector> biases_;
  std::vector<math::Vector> x_;       // Neural state per layer [0..L]
  std::vector<math::Vector> fx_;      // f(x_l) per layer
  std::vector<math::Vector> fpx_;     // f'(x_l) per layer
  std::vector<math::Vector> mu_;      // Top-down prediction for layer [0..L-1]
  std::vector<math::Vector> eps_;     // Prediction error x_l - mu_l for layer [0..L-1]
  std::vector<math::Vector> dx_buf_;  // Scratch buffer for relaxation update
  math::Vector hidden_activity_ema_;  // Activity norm EMA for layer 1 (if hidden layer exists)
  double last_free_energy_ = 0.0;
  double fe_ema_ = 0.0;
  std::size_t learn_steps_ = 0;
  std::size_t neurogenesis_events_ = 0;

  double ewc_lambda_ = 0.0;
  bool ewc_initialized_ = false;
  bool has_anchor_ = false;
  std::vector<math::Matrix> omega_W_;
  std::vector<math::Vector> omega_b_;
  std::vector<math::Matrix> star_W_;
  std::vector<math::Vector> star_b_;
};

}  // namespace redqueen::neural
