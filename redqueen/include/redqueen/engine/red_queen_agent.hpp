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
#include <utility>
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

enum class CognitiveStrategy : std::uint8_t {
  FastAssociativeRecall = 0,
  PredictiveInference = 1,
  DeliberateSimulation = 2,
  HypothesisRevision = 3
};

enum class HypothesisKind : std::uint8_t {
  NeuralPredictive = 0,
  PolynomialLaw = 1,
  SymbolicExpression = 2
};

struct ConceptPrototype {
  std::size_t id = 0;
  std::string symbol_name;
  math::Vector obs_centroid;
  math::Vector latent_centroid;
  math::Vector expected_target;
  std::size_t activation_count = 0;
};

struct ActiveHypothesis {
  HypothesisKind kind = HypothesisKind::NeuralPredictive;
  reasoning::PolynomialHypothesis poly;
  reasoning::MathProcessor::SymbolicHypothesis symbolic;
  double bic = 0.0;
  double rolling_mse = 0.0;
  std::size_t falsification_streak = 0;
  std::size_t revisions_count = 0;

  double eval_scalar(double x) const noexcept;
  std::string formula_summary() const;
};

struct SubgoalPlanResult {
  math::Vector chosen_subgoal;
  math::Vector first_action;
  double imagined_total_score = 0.0;
  double direct_imagined_score = 0.0;
  bool subgoal_used = false;
};

struct DeliberationInput {
  math::Vector observation;
  math::Vector target;       // Optional: empty triggers causal self-supervised next-obs learning when obs_dim==target_dim
  math::Vector prev_action;  // Optional: previous action for world-model tracking
  math::Vector goal_obs;     // Optional: desired future observation for simulation planning
  double scalar_probe = 0.0;
  bool has_scalar_probe = false;
  double dt = 0.1;
  double base_lr = 0.04;
  bool enable_plasticity = true;
  bool use_spiking_pathway = true;  // Ablation switch: integrates e-prop spiking output into predictions & decisions
  bool allow_concept_minting = true;
  double concept_resonance_threshold = 0.78;
  double meta_exploration = 0.08;
  double compute_cost_weight = 0.12;
  bool force_strategy = false;
  CognitiveStrategy forced_strategy = CognitiveStrategy::PredictiveInference;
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

struct DeliberationResult {
  CognitiveCycleResult base_cycle;
  CognitiveStrategy chosen_strategy = CognitiveStrategy::PredictiveInference;
  std::size_t active_concept_id = 0;
  bool has_active_concept = false;
  bool concept_minted = false;
  double concept_similarity = 0.0;
  double dam_familiarity = 0.0;
  double epistemic_uncertainty = 0.0;
  double spiking_weight = 0.0;
  double spiking_firing_rate = 0.0;
  bool hypothesis_falsified = false;
  bool hypothesis_revised = false;
  HypothesisKind active_hypothesis_kind = HypothesisKind::NeuralPredictive;
  std::size_t hypothesis_degree = 0;
  std::string hypothesis_formula;
  double scalar_prediction = 0.0;
  double scalar_error = 0.0;
  double metacognitive_utility = 0.0;
  math::Vector output_prediction;
  math::Vector planned_action;
  bool used_fast_recall = false;
  bool used_world_model_sim = false;
  bool used_math_discovery = false;
  bool used_vsa_binding = false;
  bool used_self_supervision = false;
};

// Integrated Non-Transformer Artificial Cognitive Architecture combining all 10 verified subsystems:
// Predictive Coding + CfC Continuous Dynamics + Causal e-prop ALIF + Gated Working Memory +
// Polynomial DAM / CLS Consolidation + VSA/HDC Reasoning + Symbolic AST Math + CfC-RSSM Imagination +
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

  // Unified 10-subsystem closed cognitive loop combining emergent concepts, open-ended hypothesis revision,
  // metacognitive strategy routing (PBWM Q-TD), spiking-PC precision fusion, DAM fast recall,
  // World-Model imagination, and targetless self-supervised learning.
  DeliberationResult deliberate_step(const DeliberationInput& input);

  // Consolidates hippocampal DAM episodes into neocortical predictive network via interleaved replay.
  double consolidate(std::size_t num_replays, double lr);

  // Symbolic math & empirical law discovery via MathProcessor + working memory registration.
  bool solve_math(const std::string& expr, double& out_result);
  reasoning::PolynomialHypothesis discover_law(const std::vector<double>& xs,
                                               const std::vector<double>& ys,
                                               std::size_t max_degree = 3);

  // Hyperdimensional relational reasoning + episodic verification + cross-domain operator transfer.
  void register_relation(const std::string& subj, const std::string& rel, const std::string& obj);
  std::vector<reasoning::CleanupResult> query_relation(const std::string& subj,
                                                       const std::string& rel,
                                                       std::size_t top_k = 3);
  math::Vector infer_relational_operator(
      const std::vector<std::pair<std::string, std::string>>& domain_pairs);
  std::vector<reasoning::CleanupResult> apply_relational_operator(
      const math::Vector& rel_op, const std::string& query_symbol, std::size_t top_k = 3) const;

  // Mental simulation via CfC-RSSM World Model + CEM planning.
  std::vector<math::Vector> imagine_plan(const math::Vector& current_obs,
                                         std::size_t horizon,
                                         std::size_t candidates,
                                         std::size_t elites,
                                         std::size_t iters,
                                         double act_min,
                                         double act_max,
                                         double dt);

  // Goal-directed subgoal evaluation with explicit waypoints (kept for compatibility).
  SubgoalPlanResult plan_with_subgoals(const math::Vector& current_obs,
                                       const math::Vector& final_goal,
                                       std::size_t horizon_per_stage,
                                       double action_min,
                                       double action_max,
                                       double dt,
                                       const std::vector<math::Vector>& candidate_waypoints);

  // Autonomous Subgoal Discovery & Planning (NO programmer-supplied waypoints!):
  // Evolves continuous bottleneck subgoals inside LatentWorldModel + emergent concepts via hierarchical CEM.
  SubgoalPlanResult plan_autonomous_subgoals(const math::Vector& current_obs,
                                             const math::Vector& final_goal,
                                             std::size_t horizon_per_stage,
                                             double action_min,
                                             double action_max,
                                             double dt,
                                             const math::Vector& subgoal_min,
                                             const math::Vector& subgoal_max);

  void reset_temporal_state();
  void reset_hypothesis_state();

  const std::vector<ConceptPrototype>& discovered_concepts() const noexcept { return concepts_; }
  const ActiveHypothesis& active_hypothesis() const noexcept { return active_hyp_; }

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
  std::size_t match_or_form_concept(const math::Vector& obs, const math::Vector& latent,
                                    const math::Vector* target_opt, double resonance_threshold,
                                    bool allow_mint, double& out_sim, bool& out_minted,
                                    bool& out_vsa_bound);
  math::Vector project_vector_to_vsa(const math::Vector& v) const;
  void revise_hypothesis_bic();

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

  // Unified cognition state: emergent concepts, autonomous hypothesis buffer, metacognitive Q-TD state
  std::vector<ConceptPrototype> concepts_;
  bool has_prev_concept_ = false;
  std::size_t prev_concept_id_ = 0;
  math::Matrix vsa_proj_;  // Seeded random projection (vsa_dim x obs_dim) for continuous grounding

  // Spiking/PC precision tracking + causal previous observation for targetless self-supervision
  double pc_err_ema_ = 0.25;
  double eprop_err_ema_ = 0.25;
  math::Vector prev_obs_;
  math::Vector prev_spike_pred_;
  bool has_prev_obs_ = false;

  ActiveHypothesis active_hyp_;
  std::vector<double> hyp_xs_;
  std::vector<double> hyp_ys_;
  double hyp_err_ema_ = 0.01;
  bool collecting_post_falsification_ = false;

  math::Vector prev_meta_feat_;
  std::size_t prev_meta_action_ = 1;
  bool has_prev_meta_ = false;
};

}  // namespace redqueen::engine
