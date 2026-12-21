#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>

namespace redqueen::neural {

enum class ContinuousCellMode {
  ClosedFormCfC,   // Hasani et al. (2022) closed-form continuous-time approximation
  ExactRK4LTC      // Hasani et al. (2021) ODE integrated via 4th-order Runge-Kutta
};

struct ContinuousCellConfig {
  std::size_t input_dim = 4;
  std::size_t hidden_dim = 32;
  std::size_t output_dim = 1;
  ContinuousCellMode mode = ContinuousCellMode::ClosedFormCfC;
  std::size_t rk4_substeps = 4;
  double base_tau = 1.0;
  std::uint64_t seed = 202602ULL;
};

// Continuous-time Neural Cell implementing CfC and RK4-LTC dynamics + online linear readout
// with causal finite-difference / eligibility parameter adaptation for irregular dt sequences.
class ContinuousTimeModel final : public arch::INeuralCore {
 public:
  explicit ContinuousTimeModel(const ContinuousCellConfig& cfg);

  void step(const math::Vector& input, double dt, math::Vector& out_state) override;
  void reset_state() override;
  std::size_t state_dim() const noexcept override { return cfg_.hidden_dim; }

  void predict_output(const math::Vector& input, double dt, math::Vector& out_pred);

  // Trains readout online with exact delta rule + adapts recurrent time-gate via causal perturbation/SPSA
  // Returns squared output error at this step
  double online_learn_step(const math::Vector& input, double dt, const math::Vector& target,
                           double lr_readout, double lr_backbone);

  const math::Vector& hidden_state() const noexcept { return h_; }
  const ContinuousCellConfig& config() const noexcept { return cfg_; }

 private:
  void eval_cfc_step(const math::Vector& input, double dt, const math::Vector& h_in, math::Vector& h_out) const;
  void eval_ltc_rk4_step(const math::Vector& input, double dt, const math::Vector& h_in, math::Vector& h_out) const;

  ContinuousCellConfig cfg_;
  math::DeterministicRng rng_;

  // Parameters for gates [input_dim + hidden_dim] -> hidden_dim
  math::Matrix W_f_, W_g_, W_h_;
  math::Vector b_f_, b_g_, b_h_;

  // Readout: output_dim x hidden_dim
  math::Matrix W_out_;
  math::Vector b_out_;

  math::Vector h_;
  math::Vector h_next_;
  math::Vector concat_buf_;
};

}  // namespace redqueen::neural
