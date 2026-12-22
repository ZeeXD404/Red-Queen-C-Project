#pragma once

#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>

namespace redqueen::neural {

struct EpropConfig {
  std::size_t input_dim = 4;
  std::size_t hidden_dim = 64;
  std::size_t output_dim = 2;

  // Membrane & threshold adaptation constants (Bellec et al. 2020 ALIF)
  double alpha = 0.85;       // Membrane decay exp(-dt / tau_m)
  double rho = 0.96;         // Threshold adaptation decay exp(-dt / tau_a)
  double kappa = 0.85;       // Output filter decay
  double beta = 0.25;        // Threshold adaptation strength (0 => standard LIF)
  double v_th = 0.6;         // Baseline firing threshold
  double damp_gamma = 0.3;   // Surrogate gradient damping factor
  double weight_decay = 1e-4;
  std::uint64_t seed = 202603ULL;
};

// Causal Online Three-Factor Eligibility Propagation (e-prop, Bellec et al. 2020).
// Maintains local synaptic eligibility traces without storing or unrolling history (NO BPTT).
class EpropRecurrentNetwork {
 public:
  explicit EpropRecurrentNetwork(const EpropConfig& cfg);

  void reset_state();

  // Advances 1 causal step; computes output y_hat and updates eligibility traces locally.
  void step(const math::Vector& input, math::Vector& out_pred);

  // Computes learning signal L_j^t from target error and applies three-factor local update.
  // If apply_update is false, performs forward step + trace update only (for evaluation).
  double step_and_learn(const math::Vector& input, const math::Vector& target, bool apply_update,
                        double lr_rec, double lr_out);

  // Applies three-factor local plasticity using the state & eligibility traces from the most recent step().
  double learn_after_step(const math::Vector& target, double lr_rec, double lr_out);

  double last_firing_rate() const noexcept { return last_firing_rate_; }
  const EpropConfig& config() const noexcept { return cfg_; }

 private:
  EpropConfig cfg_;

  math::Matrix W_in_;   // hidden x input
  math::Matrix W_rec_;  // hidden x hidden (diagonal forced 0)
  math::Matrix W_out_;  // output x hidden
  math::Vector b_out_;

  // Neuron state
  math::Vector v_;         // Membrane potential
  math::Vector a_;         // Adaptive threshold state
  math::Vector z_;         // Binary spike [0, 1]
  math::Vector z_prev_;    // Previous spike
  math::Vector psi_;       // Surrogate gradient at current step
  math::Vector y_filt_;    // Filtered spike activity for readout

  // Local eligibility state variables (no time history unrolling!)
  math::Vector eps_v_in_;   // Filtered input trace (size input_dim)
  math::Vector eps_v_rec_;  // Filtered recurrent spike trace (size hidden_dim)
  math::Matrix eps_a_in_;   // Adaptive trace (hidden x input)
  math::Matrix eps_a_rec_;  // Adaptive trace (hidden x hidden)
  math::Matrix e_in_;       // Local eligibility trace (hidden x input)
  math::Matrix e_rec_;      // Local eligibility trace (hidden x hidden)

  math::Vector learning_sig_;
  math::Vector pred_buf_;
  math::Vector err_buf_;
  double last_firing_rate_ = 0.0;
};

}  // namespace redqueen::neural
