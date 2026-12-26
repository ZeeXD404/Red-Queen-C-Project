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
  void step_from_state(const math::Vector& input, double dt, const math::Vector& h_in,
                       math::Vector& h_out) const;
  void reset_state() override;
  std::size_t state_dim() const noexcept override { return cfg_.hidden_dim; }

  void predict_output(const math::Vector& input, double dt, math::Vector& out_pred);

  // Trains readout online with exact delta rule + adapts recurrent time-gate via causal perturbation/SPSA
  // Returns squared output error at this step
  double online_learn_step(const math::Vector& input, double dt, const math::Vector& target,
                           double lr_readout, double lr_backbone);

  // Applies single-step CfC gate gradient given upstream dL/dh(t+dt) from world model / downstream decoder
  void learn_from_state_grad(const math::Vector& input, double dt, const math::Vector& h_prev,
                             const math::Vector& dh, double lr_backbone);

  struct CfcStepCache {
    math::Vector h_in;
    math::Vector cat;
    math::Vector f_raw;
    math::Vector g;
    math::Vector hh;
    math::Vector time_gate;
    double dt = 0.1;
  };

  struct CfcParamGrads {
    math::Matrix dW_f, dW_g, dW_h;
    math::Vector db_f, db_g, db_h;
    void zero();
  };

  CfcParamGrads make_zero_grads() const;
  void eval_cfc_cached(const math::Vector& input, double dt, const math::Vector& h_in,
                       math::Vector& h_out, CfcStepCache& cache) const;
  void accum_cfc_grad(const CfcStepCache& cache, const math::Vector& dh_out, CfcParamGrads& grads,
                      math::Vector& d_input, math::Vector& d_h_in) const;
  void apply_adam_grads(const CfcParamGrads& grads, double lr, double weight_decay = 0.0);

  const math::Vector& hidden_state() const noexcept { return h_; }
  const ContinuousCellConfig& config() const noexcept { return cfg_; }

 private:
  void eval_cfc_step(const math::Vector& input, double dt, const math::Vector& h_in, math::Vector& h_out) const;
  void eval_ltc_rk4_step(const math::Vector& input, double dt, const math::Vector& h_in, math::Vector& h_out) const;
  void learn_ltc_rk4_grad(const math::Vector& input, double dt, const math::Vector& h_prev,
                          const math::Vector& dh, double lr_backbone);

  ContinuousCellConfig cfg_;
  math::DeterministicRng rng_;

  // Parameters for gates [input_dim + hidden_dim] -> hidden_dim
  math::Matrix W_f_, W_g_, W_h_;
  math::Vector b_f_, b_g_, b_h_;

  // Lazy-allocated Adam moment buffers for CfC gates
  math::Matrix mW_f_, vW_f_, mW_g_, vW_g_, mW_h_, vW_h_;
  math::Vector mb_f_, vb_f_, mb_g_, vb_g_, mb_h_, vb_h_;
  std::size_t adam_step_ = 0;

  // Readout: output_dim x hidden_dim
  math::Matrix W_out_;
  math::Vector b_out_;

  math::Vector h_;
  math::Vector h_next_;
  math::Vector concat_buf_;
};

}  // namespace redqueen::neural
