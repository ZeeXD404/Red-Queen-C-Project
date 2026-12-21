#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/math/tensor.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/memory/working_memory.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::engine {

struct RedQueenConfig {
  std::size_t obs_dim = 4;
  std::size_t target_dim = 4;
  std::size_t latent_dim = 16;
  std::size_t action_dim = 2;
  std::size_t vsa_dim = 2048;
  std::size_t wm_slots = 8;
  std::size_t wm_dim = 16;
  std::size_t spike_hidden_dim = 32;
  std::size_t pc_hidden_dim = 24;
  std::size_t wm_det_dim = 24;
  std::size_t wm_stoch_dim = 8;
  arch::CognitiveBudget budget{};
  std::uint64_t seed = 202610ULL;
};

struct CognitiveCycleResult {
  arch::CognitiveState state;
  arch::EvaluationReport eval;
  arch::ControlAction action = arch::ControlAction::Perceive;
  arch::PlasticitySignal plasticity;
  double prediction_mse = 0.0;
  double post_update_mse = 0.0;
  double step_latency_ms = 0.0;
  std::size_t tracked_live_bytes = 0;
  std::size_t os_vm_rss_kb = 0;
  bool within_budget = true;
};

// Integrated Non-Transformer Artificial Cognitive Architecture combining all 10 verified subsystems:
// Predictive Coding + CfC Continuous Dynamics + Causal e-prop ALIF + Gated Working Memory +
// Polynomial DAM / CLS Consolidation + VSA/HDC Reasoning + Symbolic Math + CfC-RSSM Imagination +
// Basal-Ganglia PBWM Control + Surprise-Modulated Self-Evaluation.
class RedQueenAgent {
 public:
  explicit RedQueenAgent(const RedQueenConfig& cfg = {});

  // Executes one complete perception -> self-evaluation -> metacognitive gating ->
  // surprise-modulated local plasticity -> memory consolidation cycle.
  CognitiveCycleResult cognitive_step(const math::Vector& observation,
                                      const math::Vector& target,
                                      double dt,
                                      double base_lr,
                                      bool enable_plasticity = true);

  // Consolidates hippocampal DAM episodes into neocortical predictive network via interleaved replay.
  double consolidate(std::size_t num_replays, double lr);

  // Symbolic math & empirical law discovery via MathProcessor + working memory registration.
  bool solve_math(const std::string& expr, double& out_result);
  reasoning::PolynomialHypothesis discover_law(const std::vector<double>& xs,
                                               const std::vector<double>& ys,
                                               std::size_t max_degree = 3);

  // Hyperdimensional relational reasoning + episodic verification.
  void register_relation(const std::string& subj, const std::string& rel, const std::string& obj);
  std::vector<reasoning::CleanupResult> query_relation(const std::string& subj,
                                                       const std::string& rel,
                                                       std::size_t top_k = 3);

  // Mental simulation via CfC-RSSM World Model + CEM planning.
  std::vector<math::Vector> imagine_plan(const math::Vector& current_obs,
                                         std::size_t horizon,
                                         std::size_t candidates,
                                         std::size_t elites,
                                         std::size_t iters,
                                         double act_min,
                                         double act_max,
                                         double dt);

  void reset_temporal_state();

  // Accessors to integrated subsystems for scientific ablation & telemetry
  neural::PredictiveCodingNetwork& predictive_net() noexcept { return pc_net_; }
  neural::ContinuousTimeModel& cfc_core() noexcept { return cfc_core_; }
  neural::EpropRecurrentNetwork& eprop_core() noexcept { return eprop_core_; }
  memory::WorkingMemory& working_memory() noexcept { return working_memory_; }
  memory::ComplementaryLearningSystem& ltm() noexcept { return cls_; }
  reasoning::VsaReasoningEngine& vsa() noexcept { return vsa_; }
  reasoning::MathProcessor& math_proc() noexcept { return math_proc_; }
  simulation::LatentWorldModel& world_model() noexcept { return world_model_; }
  control::PbwmController& controller() noexcept { return controller_; }
  control::SelfEvaluator& self_eval() noexcept { return self_eval_; }
  const RedQueenConfig& config() const noexcept { return cfg_; }
  std::uint64_t step_count() const noexcept { return step_count_; }

 private:
  RedQueenConfig cfg_;
  neural::PredictiveCodingNetwork pc_net_;
  neural::ContinuousTimeModel cfc_core_;
  neural::EpropRecurrentNetwork eprop_core_;
  memory::WorkingMemory working_memory_;
  memory::ComplementaryLearningSystem cls_;
  reasoning::VsaReasoningEngine vsa_;
  reasoning::MathProcessor math_proc_;
  simulation::LatentWorldModel world_model_;
  control::PbwmController controller_;
  control::SelfEvaluator self_eval_;

  math::Vector vsa_kb_;
  bool has_vsa_kb_ = false;
  std::uint64_t step_count_ = 0;
  double sim_time_sec_ = 0.0;
};

}  // namespace redqueen::engine
