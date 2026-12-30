#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/learning/continual_learning.hpp"
#include "redqueen/math/tensor.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/memory/working_memory.hpp"
#include "redqueen/mkb/mkb_bridge.hpp"
#include "redqueen/mkb/mkb_cognitive_engine.hpp"
#include "redqueen/mkb/mkb_rule_discovery.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_decoders.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/reasoning/multi_hop_reasoner.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace redqueen::diag {
class DiagnosticSession;
}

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
  std::size_t meta_init_rep_dim = 4;
  std::size_t meta_max_rep_dim = 24;
  std::size_t meta_max_operators = 16;           // Configurable resource constraint
  std::size_t meta_max_auto_raw_expansions = 4;  // Configurable resource constraint
  reasoning::VsaCapacityConfig vsa_capacity{};
  learning::ContinualLearningConfig continual{};
  arch::CognitiveBudget budget{};
  bool enable_mkb_cognitive_coupling = false;
  std::uint64_t seed = 202610ULL;
};

// Compatibility/Telemetry enum describing dominant continuous allocation profile (NOT a closed control branch!)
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
  double radius_ema = 0.35;
  double transition_novelty = 0.0;
  std::size_t activation_count = 0;
  std::uint64_t last_active_step = 0;
};

enum class LearningObjectiveKind : std::uint8_t {
  None = 0,
  ReducePredictionResidual,
  ResolveStateAliasing,
  ExpandOperatorCapacity,
  CompressRedundantTopology,
  ExploreHighNovelty,
  RefineHypothesisResidual
};

struct LearningObjective {
  LearningObjectiveKind kind = LearningObjectiveKind::None;
  double urgency = 0.0;
  double learning_progress = 0.0;
  std::uint64_t created_step = 0;
  std::string rationale;
};

// Open-ended composable data-driven learning objective formulated outside the 6-case enum
struct DynamicObjective {
  std::size_t id = 0;
  std::string label;
  std::string rationale;
  std::string trigger_condition;
  // Composable priority weights over measurable epistemic/structural signals
  double w_residual = 0.0;
  double w_info_gain = 0.0;
  double w_causal_unc = 0.0;
  double w_stagnation = 0.0;
  double w_rep_failure = 0.0;
  double w_contradiction = 0.0;
  double priority_info_gain = 0.0;
  double composite_score = 0.0;
  double uncertainty_before = 0.0;
  double uncertainty_after = 0.0;
  double mse_before_window = 0.0;
  double mse_sum_window = 0.0;
  double mse_after_window = 0.0;
  double prof_lr_scale = 1.0;
  double prof_replay_boost = 0.0;
  double prof_hyp_urgency = 0.0;
  double prof_explore_scale = 1.0;
  std::uint64_t created_step = 0;
  std::size_t steps_active = 0;
  std::size_t action_impact_count = 0;
  bool resolved = false;
  bool effective = false;
};

// Unified lifecycle metadata record for open-ended discovered mechanisms at agent level
struct AgentMechanismRecord {
  std::size_t id = 0;
  std::string kind;              // "SensoryInteraction" | "TopologyOperator" | "ControlChannel"
  std::string structural_desc;
  std::string construction_history;
  std::string rationale;
  std::string trigger_condition;
  std::size_t complexity_cost = 1;
  double baseline_score = 0.0;
  double validated_score = 0.0;
  double generalization_score = 0.0;
  bool accepted = false;
  bool retained = false;
  std::size_t usage_count = 0;
  std::size_t reuse_count = 0;
  std::size_t prune_count = 0;
};

// ProceduralSkill definition is provided by redqueen/engine/procedural_gating.hpp

struct ActiveHypothesis {
  HypothesisKind kind = HypothesisKind::NeuralPredictive;
  reasoning::PolynomialHypothesis poly;
  reasoning::MathProcessor::SymbolicHypothesis symbolic;
  double bic = 0.0;
  double rolling_mse = 0.0;
  std::size_t falsification_streak = 0;
  std::size_t revisions_count = 0;
  bool inadequacy_triggered = false;

  double eval_scalar(double x) const noexcept;
  double eval_obs(
      const math::Vector& obs,
      const std::vector<reasoning::MathProcessor::SymbolicTerm>* macro_lib,
      const std::vector<reasoning::MathProcessor::LearnedOperatorPrimitive>* learned_ops = nullptr) const noexcept;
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
  double prev_reward = 0.0;  // Optional: scalar environment reward for world model online tracking
  math::Vector goal_obs;     // Optional: desired future observation for autonomous hierarchical planning
  double action_min = -1.0;
  double action_max = 1.0;
  double scalar_probe = 0.0;
  bool has_scalar_probe = false;
  double dt = 0.1;
  double base_lr = 0.04;
  bool enable_plasticity = true;
  bool episode_done = false;        // True only at actual episode boundary for temporal TD(lambda)
  bool use_spiking_pathway = true;  // Ablation switch: integrates e-prop spiking output
  bool use_cfc_pathway = true;      // Ablation switch: integrates CfC continuous temporal output
  bool allow_concept_minting = true;
  bool allow_adaptive_rep = true;
  bool allow_strategy_discovery = true;
  bool allow_structural_plasticity = true;
  bool allow_autonomous_subgoals = true;
  bool allow_dynamic_channels = true;
  bool allow_dynamic_objectives = true;
  bool allow_online_hazard_recording = true;
  double concept_resonance_threshold = 0.78;
  double meta_exploration = 0.10;
  double compute_cost_weight = 0.12;
  bool force_strategy = false;
  CognitiveStrategy forced_strategy = CognitiveStrategy::PredictiveInference;
  // Stage 6.1: Optional active memory retrieval controls (all defaulted for backward compatibility)
  std::string query_subject;
  std::string query_relation;
  bool allow_dam_retrieval = true;
  bool allow_wm_retrieval = true;
  bool allow_vsa_retrieval = true;
  // Stage 6.5: Explicit memory write isolation controls (separate from retrieval)
  bool allow_dam_write = true;
  bool allow_wm_write = true;
  bool allow_cl_bank_write = true;
  // Stage 6.5: Opt-in closed-loop environment reward blending into metacognitive utility
  // (default false to preserve legacy Stage 1-6.4.2.1 behavior byte-identically)
  bool enable_reward_in_meta_utility = false;
  double wm_min_similarity = 0.72;
  std::uint64_t wm_max_age_steps = 0;
  // Stage 6.3.1: Optional controlled HypothesisEngine integration controls
  bool allow_hypothesis_reasoning = true;
  bool enable_wm_reasoning_hint = true;
  bool enable_world_model_reasoning_hint = true;
  std::string reasoning_query_subject;
  std::string reasoning_query_goal;
  std::uint64_t experience_id = 0;
  // Stage 6.3.2: Closed-loop decision integration, safe abstention policy & tracing
  bool apply_reasoning_to_decision = true;  // Ablation Arm J toggle when false
  bool allow_decision_deferral = true;
  bool defer_action_on_insufficient_evidence = false;
  bool request_more_info_on_abstain = true;
  double safe_abstention_action_scale = 0.25;
  double reasoning_prediction_max_weight = 0.85;
  bool record_decision_trace = true;
  // Stage 6.4: Typed Multi-Hop Reasoning, Structural Transfer & Procedural Skill Gating
  std::string domain_id = "default";
  std::vector<std::string> context_tags;
  std::vector<std::string> active_constraints;
  std::vector<reasoning::TypedKnowledgeEdge> typed_relations;
  bool has_target_structure = false;
  reasoning::StructureGraph target_structure;
  reasoning::MultiHopSearchMode multi_hop_mode = reasoning::MultiHopSearchMode::BeamSearch;
  std::size_t multi_hop_beam_width = 5;
  std::size_t multi_hop_max_depth = 5;
  std::size_t multi_hop_max_expansions = 48;
  bool allow_multi_hop_reasoning = true;
  bool allow_structural_transfer = true;
  bool allow_procedural_skill_gating = true;
  bool allow_negative_transfer_guard = true;
  bool allow_transfer_role_mapping = true;
  bool allow_transitivity_checks = true;
  bool allow_type_checks = true;
  bool allow_intermediate_state_tracking = true;
  bool allow_multi_hop_cycle_dedup = true;
  bool allow_multi_hop_contradiction_checks = true;
  bool allow_multi_hop_confidence_propagation = true;
  double available_skill_budget = 1.0;

  // Stage 6.4.2: Runtime Causal Edge Gates & Counterfactual Output Substitution Hooks
  struct CausalEdgeControls {
    bool dam_to_hyp = true;
    bool wm_to_hyp = true;
    bool cl_to_hyp = true;
    bool dam_to_pred = true;
    bool wm_to_pred = true;
    bool vsa_to_pred = true;
    bool vsa_to_multihop = true;
    bool multihop_to_hyp = true;
    bool multihop_to_planner = true;
    bool transfer_to_planner = true;
    bool hyp_to_pred = true;
    bool hyp_to_planner = true;
    bool feedback_to_models = true;
    bool isolate_all_internal_edges = false;

    bool allow(bool flag) const noexcept { return !isolate_all_internal_edges && flag; }
  };
  CausalEdgeControls edge_controls{};

  // Counterfactual output substitution / perturbation hooks (paired-seed intervention)
  bool override_dam_output = false;
  math::Vector substituted_dam_value;
  std::string substituted_dam_tag;
  bool override_dam_conflict = false;
  bool substituted_dam_conflict = false;

  bool override_wm_output = false;
  math::Vector substituted_wm_value;
  std::string substituted_wm_tag;

  bool override_hyp_output = false;
  math::Vector substituted_hyp_value;
  std::string substituted_hyp_tag;

  bool override_multihop_states = false;
  std::vector<std::string> substituted_multihop_states;
  std::string substituted_multihop_tag;

  bool override_transfer_subgoal = false;
  math::Vector substituted_transfer_subgoal;
  std::string substituted_transfer_tag;

  // Phase 1.1.3: Native MKB cognitive integration controls & causal substitution hooks
  bool allow_mkb_attribute_retrieval = true;
  bool allow_mkb_relation_retrieval = true;
  bool allow_mkb_multihop_reasoning = true;
  bool allow_mkb_online_update = true;
  std::vector<mkb::BinaryAttributeId> mkb_query_attr_ids;
  mkb::BinaryConceptId mkb_query_target_concept = mkb::kInvalidMkbId;
  mkb::BinaryRelationTypeId mkb_query_relation_type = mkb::kInvalidMkbId;
  std::size_t mkb_multihop_max_depth = 3;
  bool override_mkb_target = false;
  math::Vector substituted_mkb_target;
  bool override_mkb_contradiction = false;
  mkb::ContradictionStatus substituted_mkb_contradiction = mkb::ContradictionStatus::None;
};

struct InformationFlowRecord {
  std::string source_component;
  std::string destination_component;
  std::string input_fingerprint;
  std::string output_fingerprint;
  std::string causal_dep_id;
  double decision_impact = 0.0;
  std::uint64_t step = 0;
  std::string provenance;
  bool edge_enabled = true;
  std::string intervention_mode = "normal";
};

enum class DecisionStage : std::uint8_t {
  ObserveInput = 1,
  RetrieveMemory = 2,
  WorldModelPrior = 3,
  HypothesisReason = 4,
  ComputeBaseline = 5,
  SelectFinalDecision = 6,
  ObserveOutcome = 7,
  ResolveAndRevise = 8
};

struct DecisionTrace {
  std::uint64_t cycle_id = 0;
  std::uint64_t observation_id = 0;
  std::uint64_t timestamp_step = 0;
  bool temporal_order_valid = true;
  std::vector<std::uint8_t> stage_sequence;

  std::vector<std::string> memory_refs;
  std::vector<std::string> vsa_refs;
  std::vector<std::string> world_model_refs;
  std::vector<std::uint64_t> retrieved_hypothesis_ids;
  std::vector<std::uint64_t> generated_hypothesis_ids;
  std::vector<std::uint64_t> evidence_refs;
  std::vector<std::uint64_t> outcome_evidence_refs;
  std::uint64_t winning_hypothesis_id = 0;
  std::uint64_t pending_prediction_id = 0;

  math::Vector baseline_prediction;
  math::Vector reasoning_prediction;
  math::Vector final_prediction;

  double reasoning_confidence = 0.0;
  double epistemic_uncertainty = 1.0;
  double ood_uncertainty = 0.0;
  std::string knowledge_state;
  reasoning::AbstentionDecision reasoning_decision =
      reasoning::AbstentionDecision::InsufficientEvidence;

  bool reasoning_invoked = false;
  bool reasoning_applied = false;
  bool abstained = false;
  bool action_deferred = false;
  bool info_requested = false;

  std::vector<std::string> candidate_strategies;
  math::Vector baseline_strategy_gains;
  math::Vector final_strategy_gains;
  std::string baseline_decision;
  std::string final_decision;
  bool decision_changed = false;
  std::string decision_change_reason;

  math::Vector baseline_action;
  math::Vector selected_action;

  bool has_outcome = false;
  std::string outcome_ref;
  double pre_outcome_prediction_error = 0.0;
  double baseline_prediction_error = 0.0;
  double prediction_error = 0.0;
  std::size_t hypothesis_revisions_after = 0;
  bool hypothesis_revised_from_outcome = false;
  bool target_leakage_detected = false;
  std::vector<reasoning::ReasoningStep> reasoning_steps;

  // Stage 6.4 Closed-Loop Trace Fields
  bool multi_hop_invoked = false;
  bool multi_hop_found = false;
  bool multi_hop_abstained = false;
  std::string multi_hop_conclusion;
  std::string multi_hop_composed_relation;
  double multi_hop_confidence = 0.0;
  std::size_t multi_hop_hops_used = 0;
  std::vector<std::string> multi_hop_intermediate_states;
  std::vector<std::string> multi_hop_provenance;

  bool structural_transfer_invoked = false;
  std::string transfer_source_schema_id;
  reasoning::TransferDecision transfer_decision =
      reasoning::TransferDecision::DeferInsufficientStructuralMatch;
  bool transfer_validation_passed = false;
  double transfer_surface_similarity = 0.0;
  double transfer_structural_similarity = 0.0;
  double transfer_functional_equivalence = 0.0;
  double transfer_causal_equivalence = 0.0;
  bool negative_transfer_rejected = false;

  bool skill_gate_invoked = false;
  SkillGateOutcome skill_gate_outcome = SkillGateOutcome::Defer;
  std::size_t selected_skill_id = 0;
  std::string selected_skill_name;
  std::string skill_gate_reason;

  bool post_outcome_transfer_updated = false;
  bool post_outcome_skill_updated = false;

  // Stage 6.4.1 Role-Mapping Provenance & Closed-Loop Component Attribution
  bool transfer_role_mapping_applied = false;
  bool transfer_dimension_mismatch = false;
  bool transfer_scalar_rescaled = false;
  bool transfer_requires_more_info = false;
  std::vector<std::string> transfer_missing_source_roles;
  std::vector<std::string> transfer_additional_target_roles;
  std::vector<std::size_t> transfer_unsupported_dimensions;
  std::size_t transfer_vector_provenance_count = 0;
  std::vector<std::string> active_components_chain;
  std::vector<std::string> component_influence_notes;
  // Stage 6.4.2 Runtime Information Flow Trace
  std::vector<InformationFlowRecord> info_flows;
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
  math::Vector strategy_gains;         // Continuous 6D cognitive allocation vector [0..1]
  std::size_t matched_strategy_id = 0;
  std::size_t strategy_library_size = 0;
  bool strategy_crystallized = false;

  std::size_t active_rep_dim = 0;
  bool rep_grew = false;
  bool rep_pruned = false;
  double rep_recon_error = 0.0;

  std::size_t active_concept_id = 0;
  bool has_active_concept = false;
  bool concept_minted = false;
  double concept_similarity = 0.0;
  double dam_familiarity = 0.0;
  double epistemic_uncertainty = 0.0;

  double pc_weight = 0.0;
  double spiking_weight = 0.0;
  double cfc_weight = 0.0;
  double spiking_firing_rate = 0.0;

  bool hypothesis_falsified = false;
  bool hypothesis_revised = false;
  bool hypothesis_inadequacy_detected = false;
  bool learned_operator_synthesized = false;
  HypothesisKind active_hypothesis_kind = HypothesisKind::NeuralPredictive;
  std::size_t hypothesis_degree = 0;
  std::size_t macro_library_size = 0;
  std::size_t learned_op_library_size = 0;
  std::string hypothesis_formula;
  double scalar_prediction = 0.0;
  double scalar_error = 0.0;
  double metacognitive_utility = 0.0;
  double temporal_td_error = 0.0;

  std::size_t topology_operators = 0;
  std::size_t topology_edges = 0;
  bool topology_spawned = false;
  bool topology_pruned = false;
  LearningObjectiveKind active_objective = LearningObjectiveKind::None;
  double learning_progress = 0.0;
  std::size_t procedural_skill_count = 0;

  math::Vector output_prediction;
  math::Vector planned_action;
  enum class ActionSource : std::uint8_t {
    None = 0,
    CemPlanner = 1,
    SkillGateApproved = 2,
    SkillGateAdapted = 3,
    DeferredScaled = 4
  };
  ActionSource action_source = ActionSource::None;
  std::string action_arbitration_reason;
  bool autonomous_subgoal_active = false;
  math::Vector active_subgoal;

  bool used_fast_recall = false;
  bool used_world_model_sim = false;
  bool used_math_discovery = false;
  bool used_vsa_binding = false;
  bool used_self_supervision = false;

  // Stage 6.1: Active Working Memory, VSA KB, and DAM conflict/stability telemetry
  bool wm_retrieval_hit = false;
  bool wm_retrieval_ambiguous = false;
  bool wm_retrieval_conflict = false;
  std::size_t wm_retrieved_slot = 0;
  double wm_retrieval_sim = 0.0;
  double wm_retrieval_confidence = 0.0;
  bool wm_used_in_prediction = false;

  bool vsa_retrieval_hit = false;
  bool vsa_used_in_prediction = false;
  reasoning::VsaQueryStatus vsa_query_status = reasoning::VsaQueryStatus::NoMatch;
  std::string vsa_retrieval_symbol;
  double vsa_retrieval_confidence = 0.0;
  bool vsa_retrieval_ambiguous = false;
  bool vsa_retrieval_conflict = false;
  std::vector<reasoning::CleanupResult> vsa_candidates;

  bool dam_conflict_detected = false;
  std::size_t dam_version_count = 0;
  double dam_log_abs_energy = -std::numeric_limits<double>::infinity();

  // Stage 6.3.1: HypothesisEngine main-cycle integration telemetry
  bool reasoning_invoked = false;
  reasoning::AbstentionDecision reasoning_decision = reasoning::AbstentionDecision::InsufficientEvidence;
  double reasoning_confidence = 0.0;
  double reasoning_epistemic_uncertainty = 1.0;
  double reasoning_ood_uncertainty = 0.0;
  bool reasoning_abstained = false;
  std::uint64_t reasoning_winning_hyp_id = 0;
  std::size_t reasoning_trace_steps = 0;
  std::size_t reasoning_wm_hints = 0;
  std::size_t reasoning_dam_hints = 0;
  std::size_t reasoning_vsa_links = 0;
  bool reasoning_world_model_used = false;
  std::string reasoning_knowledge_state;

  // Stage 6.3.2: Closed-loop decision influence, abstention policy & trace attribution
  bool reasoning_applied_to_decision = false;
  bool decision_changed = false;
  bool decision_abstention_applied = false;
  bool action_deferred = false;
  bool info_requested = false;
  std::string decision_change_reason;
  math::Vector baseline_prediction;
  math::Vector baseline_strategy_gains;
  CognitiveStrategy baseline_chosen_strategy = CognitiveStrategy::PredictiveInference;
  math::Vector baseline_action;
  std::uint64_t reasoning_pending_pred_id = 0;
  double pre_outcome_prediction_mse = 0.0;
  double resolved_prediction_mse = -1.0;
  std::size_t reasoning_outcome_revisions = 0;
  DecisionTrace decision_trace;

  // Stage 6.4 Multi-Hop, Structural Transfer & Procedural Skill Gating Telemetry
  bool multi_hop_invoked = false;
  bool multi_hop_found = false;
  bool multi_hop_abstained = false;
  reasoning::AbstentionDecision multi_hop_decision =
      reasoning::AbstentionDecision::InsufficientEvidence;
  std::string multi_hop_conclusion;
  std::string multi_hop_composed_relation;
  double multi_hop_confidence = 0.0;
  std::size_t multi_hop_hops_used = 0;
  std::size_t multi_hop_nodes_expanded = 0;
  std::size_t multi_hop_branches_pruned = 0;
  std::size_t multi_hop_cycles_rejected = 0;
  std::size_t multi_hop_invalid_transitivity_rejected = 0;
  std::size_t multi_hop_type_mismatch_rejected = 0;
  std::vector<std::string> multi_hop_intermediate_states;
  std::vector<std::string> multi_hop_provenance;

  bool structural_transfer_invoked = false;
  std::string transfer_source_schema_id;
  reasoning::TransferDecision transfer_decision =
      reasoning::TransferDecision::DeferInsufficientStructuralMatch;
  bool transfer_validation_passed = false;
  double transfer_surface_similarity = 0.0;
  double transfer_structural_similarity = 0.0;
  double transfer_functional_equivalence = 0.0;
  double transfer_causal_equivalence = 0.0;
  bool negative_transfer_rejected = false;
  std::vector<std::string> transfer_rejection_reasons;

  bool skill_gate_invoked = false;
  SkillGateOutcome skill_gate_outcome = SkillGateOutcome::Defer;
  std::size_t selected_skill_id = 0;
  std::string selected_skill_name;
  std::string skill_gate_reason;
  std::size_t skills_evaluated = 0;
  std::size_t skills_approved = 0;
  std::size_t skills_adapted = 0;
  std::size_t skills_deferred = 0;
  std::size_t skills_rejected = 0;
  std::size_t skills_requested_info = 0;

  bool post_outcome_transfer_updated = false;
  bool post_outcome_skill_updated = false;

  // Stage 6.4.1 Role-Mapping Provenance Telemetry
  bool transfer_role_mapping_applied = false;
  bool transfer_dimension_mismatch = false;
  bool transfer_scalar_rescaled = false;
  bool transfer_requires_more_info = false;
  std::vector<std::string> transfer_missing_source_roles;
  std::vector<std::string> transfer_additional_target_roles;
  std::vector<std::size_t> transfer_unsupported_dimensions;
  std::size_t transfer_vector_provenance_count = 0;
  // Stage 6.4.2 Runtime Information Flow Summary
  std::vector<InformationFlowRecord> info_flows;

  // Phase 1 (MKB): Unified Binary Concept Memory & Unknown Gate Telemetry
  mkb::BinaryConceptId active_mkb_concept_id = mkb::kInvalidMkbId;
  mkb::EpistemicState mkb_epistemic_state = mkb::EpistemicState::Unknown;
  mkb::ContradictionStatus mkb_contradiction_status = mkb::ContradictionStatus::None;
  std::size_t mkb_conflict_groups = 0;
  std::size_t mkb_conflict_sources = 0;
  std::vector<std::uint64_t> mkb_conflict_provenance_ids;
  double mkb_unified_uncertainty = 1.0;
  bool mkb_gate_used = false;
  bool mkb_decoded_prediction_used = false;
  // Phase 1.1.3: Native MKB attribute/relation/multi-hop retrieval & end-to-end flow trace
  mkb::MkbAttributeQueryResult mkb_attr_result;
  mkb::MkbRelationQueryResult mkb_rel_result;
  mkb::MkbMultiHopResult mkb_multihop_result;
  mkb::MkbInformationFlowTrace mkb_flow_trace;
};

// Reengineered Open-Ended Non-Transformer Cognitive Architecture:
// Combines Adaptive Representations, Composable Continuous Cognitive Strategies,
// True Temporal TD(lambda) Metacognition, Multivariate AST+Macro Hypothesis Synthesis,
// Autonomous Goal/Subgoal Discovery, and 3-Way Precision-Fused Structural Plasticity.
class RedQueenAgent {
 public:
  explicit RedQueenAgent(const RedQueenConfig& cfg = {});

  CognitiveCycleResult cognitive_step(const math::Vector& observation,
                                      const math::Vector& target,
                                      double dt,
                                      double base_lr,
                                      bool enable_plasticity = true);

  DeliberationResult deliberate_step(const DeliberationInput& input);

  double consolidate(std::size_t num_replays, double lr);
  double consolidate_budgeted(std::size_t max_replays, double lr, double budget_ms = -1.0);
  void snapshot_consolidation_anchors();
  void set_continual_config(const learning::ContinualLearningConfig& cfg);
  bool resolve_dam_conflict(std::uint64_t record_id, std::uint64_t selected_version,
                            const std::string& reason);

  bool solve_math(const std::string& expr, double& out_result);
  reasoning::PolynomialHypothesis discover_law(const std::vector<double>& xs,
                                               const std::vector<double>& ys,
                                               std::size_t max_degree = 3);

  void register_relation(const std::string& subj, const std::string& rel, const std::string& obj);
  void register_relation_with_meta(const std::string& subj, const std::string& rel,
                                   const std::string& obj, double confidence = 1.0,
                                   const std::string& provenance = "direct");
  reasoning::VsaWriteResult register_relation_checked(const std::string& subj,
                                                      const std::string& rel,
                                                      const std::string& obj,
                                                      double confidence = 1.0,
                                                      const std::string& provenance = "direct",
                                                      bool reasoning_critical = false);
  bool mark_fact_reasoning_critical(const std::string& subj, const std::string& rel,
                                    const std::string& obj, bool critical = true);
  bool resolve_relation_conflict(const std::string& subj, const std::string& rel,
                                 const std::string& chosen_obj, const std::string& reason);
  std::vector<reasoning::CleanupResult> query_relation(const std::string& subj,
                                                       const std::string& rel,
                                                       std::size_t top_k = 3);
  reasoning::VsaQueryResult query_relation_detailed(const std::string& subj,
                                                    const std::string& rel,
                                                    std::size_t top_k = 5) const;
  void bind_symbol_effect(const std::string& symbol_name, const math::Vector& target_effect);
  void store_working_memory_context(const math::Vector& key_obs,
                                    const math::Vector& content_target,
                                    double gate = 1.0,
                                    double salience = 1.2,
                                    double confidence = 1.0);
  const std::vector<reasoning::VsaFactRecord>& vsa_facts() const noexcept { return vsa_facts_; }
  std::size_t vsa_conflict_count() const noexcept;
  reasoning::VsaStorageStats vsa_storage_stats() const noexcept;
  std::size_t vsa_estimated_memory_bytes() const noexcept;
  void reconcile_vsa_kb();
  const math::Vector& vsa_kb_vector() const noexcept { return vsa_kb_; }
  math::Vector infer_relational_operator(
      const std::vector<std::pair<std::string, std::string>>& domain_pairs);
  std::vector<reasoning::CleanupResult> apply_relational_operator(
      const math::Vector& rel_op, const std::string& query_symbol, std::size_t top_k = 3) const;

  std::vector<math::Vector> imagine_plan(const math::Vector& current_obs,
                                         std::size_t horizon,
                                         std::size_t candidates,
                                         std::size_t elites,
                                         std::size_t iters,
                                         double act_min,
                                         double act_max,
                                         double dt);

  SubgoalPlanResult plan_with_subgoals(const math::Vector& current_obs,
                                       const math::Vector& final_goal,
                                       std::size_t horizon_per_stage,
                                       double action_min,
                                       double action_max,
                                       double dt,
                                       const std::vector<math::Vector>& candidate_waypoints);

  // Uses learned internal state manifold bounds when subgoal_min/subgoal_max are empty
  SubgoalPlanResult plan_autonomous_subgoals(const math::Vector& current_obs,
                                             const math::Vector& final_goal,
                                             std::size_t horizon_per_stage,
                                             double action_min,
                                             double action_max,
                                             double dt,
                                             const math::Vector& subgoal_min = {},
                                             const math::Vector& subgoal_max = {});

  void reset_temporal_state();
  void reset_hypothesis_state();
  void reset_subgoal_state();

  const std::vector<ConceptPrototype>& discovered_concepts() const noexcept { return concepts_; }
  const ActiveHypothesis& active_hypothesis() const noexcept { return active_hyp_; }
  std::size_t hypothesis_scope_count() const noexcept { return hyp_bank_.size(); }
  std::size_t active_hypothesis_scope_index() const noexcept { return active_hyp_scope_idx_; }
  const control::AdaptiveRepresentation& representation() const noexcept { return rep_encoder_; }
  control::AdaptiveRepresentation& representation() noexcept { return rep_encoder_; }
  const control::DynamicCognitiveGraph& cognitive_graph() const noexcept { return cognitive_graph_; }
  control::DynamicCognitiveGraph& cognitive_graph() noexcept { return cognitive_graph_; }
  const std::vector<ProceduralSkill>& procedural_skills() const noexcept { return procedural_skills_; }
  std::uint64_t register_typed_relation(reasoning::TypedKnowledgeEdge edge);
  void register_relation_schema(const reasoning::RelationTypeSchema& schema);
  void register_structure_schema(reasoning::StructureGraph schema);
  std::size_t register_procedural_skill(ProceduralSkill skill);
  reasoning::MultiHopReasoner& multi_hop_reasoner() noexcept { return multi_hop_kb_; }
  const reasoning::MultiHopReasoner& multi_hop_reasoner() const noexcept { return multi_hop_kb_; }
  reasoning::StructuralAdapter& structural_adapter() noexcept { return structural_adapter_; }
  const reasoning::StructuralAdapter& structural_adapter() const noexcept { return structural_adapter_; }
  const std::vector<SkillGateDecision>& last_skill_gate_decisions() const noexcept {
    return last_skill_gate_decisions_;
  }
  const LearningObjective& last_objective() const noexcept { return last_objective_; }
  const std::vector<DynamicObjective>& dynamic_objectives() const noexcept { return dynamic_objectives_; }
  const std::vector<AgentMechanismRecord>& agent_mechanism_records() const noexcept {
    return mechanism_records_;
  }
  void expand_representation_channels(std::size_t extra_channels);

  neural::PredictiveCodingNetwork& predictive_net() noexcept { return pc_net_; }
  const neural::PredictiveCodingNetwork& predictive_net() const noexcept { return pc_net_; }
  neural::ContinuousTimeModel& cfc_core() noexcept { return cfc_core_; }
  const neural::ContinuousTimeModel& cfc_core() const noexcept { return cfc_core_; }
  neural::EpropRecurrentNetwork& eprop_core() noexcept { return eprop_core_; }
  const neural::EpropRecurrentNetwork& eprop_core() const noexcept { return eprop_core_; }
  memory::WorkingMemory& working_memory() noexcept { return working_memory_; }
  const memory::WorkingMemory& working_memory() const noexcept { return working_memory_; }
  memory::ComplementaryLearningSystem& ltm() noexcept { return cls_; }
  const memory::ComplementaryLearningSystem& ltm() const noexcept { return cls_; }
  reasoning::VsaReasoningEngine& vsa() noexcept { return vsa_; }
  const reasoning::VsaReasoningEngine& vsa() const noexcept { return vsa_; }
  reasoning::MathProcessor& math_proc() noexcept { return math_proc_; }
  const reasoning::MathProcessor& math_proc() const noexcept { return math_proc_; }
  simulation::LatentWorldModel& world_model() noexcept { return world_model_; }
  const simulation::LatentWorldModel& world_model() const noexcept { return world_model_; }
  control::PbwmController& controller() noexcept { return controller_; }
  const control::PbwmController& controller() const noexcept { return controller_; }
  control::SelfEvaluator& self_eval() noexcept { return self_eval_; }
  const control::SelfEvaluator& self_eval() const noexcept { return self_eval_; }
  // Stage 6.3: Multi-hypothesis reasoning & epistemic abstention over active memory/VSA/WM/DAM
  reasoning::ReasoningResult reason_about(
      const math::Vector& observation,
      const std::vector<reasoning::RelationalLink>& extra_links = {},
      const std::string& query_subject = "",
      const std::string& query_goal = "");
  void evaluate_hypothesis_outcome(const math::Vector& observation,
                                   const math::Vector& actual_outcome,
                                   const std::string& source_id = "env",
                                   const std::string& dependency_group = "env",
                                   double reliability = 1.0,
                                   bool is_conflict = false);
  reasoning::HypothesisEngine& hypothesis_engine() noexcept { return hyp_engine_; }
  const reasoning::HypothesisEngine& hypothesis_engine() const noexcept { return hyp_engine_; }
  const DecisionTrace& last_decision_trace() const noexcept { return last_decision_trace_; }
  static bool validate_decision_trace(const DecisionTrace& trace,
                                      const reasoning::HypothesisEngine* engine_opt = nullptr,
                                      std::string* out_error = nullptr);

  learning::ConsolidationBank& continual_bank() noexcept { return cl_bank_; }
  const learning::ConsolidationBank& continual_bank() const noexcept { return cl_bank_; }
  learning::ContinualLearningStats continual_stats() const noexcept { return cl_bank_.stats(); }
  const RedQueenConfig& config() const noexcept { return cfg_; }
  std::uint64_t step_count() const noexcept { return step_count_; }

  // Phase 1: Binary Concept Memory (MKB) API integrated with Cognitive Core
  mkb::MkbConceptStore& mkb_store() noexcept { return mkb_store_; }
  const mkb::MkbConceptStore& mkb_store() const noexcept { return mkb_store_; }
  mkb::SemanticDecoder& mkb_semantic_decoder() noexcept { return mkb_semantic_decoder_; }
  const mkb::SemanticDecoder& mkb_semantic_decoder() const noexcept { return mkb_semantic_decoder_; }
  mkb::LexicalDecoder& mkb_lexical_decoder() noexcept { return mkb_lexical_decoder_; }
  const mkb::LexicalDecoder& mkb_lexical_decoder() const noexcept { return mkb_lexical_decoder_; }
  mkb::MkbUncertaintyGate& mkb_gate() noexcept { return mkb_gate_; }
  const mkb::MkbUncertaintyGate& mkb_gate() const noexcept { return mkb_gate_; }

  mkb::SemanticFeatureState decode_mkb_concept(mkb::BinaryConceptId cid) const;
  mkb::CompositionResult compose_mkb_concepts(mkb::BinaryConceptId concept_a,
                                              mkb::BinaryRelationTypeId rel_type,
                                              mkb::BinaryConceptId concept_b,
                                              bool persist_if_novel = false,
                                              const std::vector<double>& empirical_obs_opt = {},
                                              const std::vector<double>& empirical_target_opt = {});
  mkb::MkbGateEvaluation evaluate_mkb_gate(const math::Vector& obs) const;
  mkb::MkbResult<mkb::BinaryConceptId> ingest_perception_concept(
      const mkb::PerceptionConceptInput& inp);
  // Phase 1.1.3: Explicit native MKB retrieval & reasoning API (safe standalone or coupled)
  mkb::UnifiedMkbConceptView inspect_mkb_concept(mkb::BinaryConceptId cid) const;
  mkb::MkbAttributeQueryResult query_mkb_attributes(
      mkb::BinaryConceptId cid,
      const std::vector<mkb::BinaryAttributeId>& attr_ids = {}) const;
  mkb::MkbRelationQueryResult query_mkb_relations(
      mkb::BinaryConceptId cid,
      mkb::BinaryRelationTypeId rel_type = mkb::kInvalidMkbId,
      bool include_incoming = true) const;
  mkb::MkbMultiHopResult reason_mkb_multihop(
      mkb::BinaryConceptId start_concept,
      mkb::BinaryConceptId goal_concept = mkb::kInvalidMkbId,
      mkb::BinaryRelationTypeId target_rel_type = mkb::kInvalidMkbId,
      std::size_t max_depth = 3) const;
  // Phase 1.1.4: Native experience-based composition rule discovery engine
  mkb::MkbRuleDiscoveryEngine& mkb_rule_discovery() noexcept { return mkb_rule_discovery_; }
  const mkb::MkbRuleDiscoveryEngine& mkb_rule_discovery() const noexcept { return mkb_rule_discovery_; }

  // Optional non-owning diagnostic session (zero behavior/RNG impact when null or OFF).
  void attach_diagnostics(diag::DiagnosticSession* diag) noexcept { diag_ = diag; }
  void detach_diagnostics() noexcept { diag_ = nullptr; }
  diag::DiagnosticSession* diagnostics() const noexcept { return diag_; }

 private:
  std::size_t match_or_form_concept(const math::Vector& obs, const math::Vector& latent,
                                    const math::Vector* target_opt, double resonance_threshold,
                                    bool allow_mint, double novelty_signal, double& out_sim,
                                    bool& out_minted, bool& out_vsa_bound,
                                    bool allow_wm_write = true);
  void merge_or_prune_concepts();
  math::Vector project_vector_to_vsa(const math::Vector& v) const;
  void revise_hypothesis_open_ended();
  void select_or_create_hyp_scope(const math::Vector& hyp_probe, bool allow_create);
  void save_active_hyp_scope();
  void load_active_hyp_scope(std::size_t idx);
  LearningObjective formulate_learning_objective(double pred_err, double recon_err,
                                                 double aliasing, double ep_unc,
                                                 double hyp_err);
  void record_procedural_skill(const math::Vector& start_obs, const math::Vector& goal_obs,
                               const math::Vector& chosen_subgoal, const math::Vector& first_act,
                               double score_gain);

  RedQueenConfig cfg_;
  neural::PredictiveCodingNetwork pc_net_;
  neural::ContinuousTimeModel cfc_core_;
  neural::EpropRecurrentNetwork eprop_core_;
  memory::WorkingMemory working_memory_;
  memory::ComplementaryLearningSystem cls_;
  reasoning::VsaReasoningEngine vsa_;
  reasoning::MathProcessor math_proc_;
  simulation::LatentWorldModel world_model_;
  control::AdaptiveRepresentation rep_encoder_;
  control::DynamicCognitiveGraph cognitive_graph_;
  control::PbwmController controller_;
  control::SelfEvaluator self_eval_;

  void cap_vsa_kb_norm(double max_norm = 16.0);
  void sync_vsa_kb_view();
  void add_vsa_nonfact_binding(const math::Vector& vec, double scale = 1.0);
  void rebuild_vsa_kb_from_facts();
  void touch_vsa_facts(const std::string& subj, const std::string& rel);
  void release_fact_symbol_refs(const reasoning::VsaFactRecord& f,
                                const std::string& keep_s,
                                const std::string& keep_r,
                                const std::string& keep_o);
  double compute_vsa_fact_retention_score(const reasoning::VsaFactRecord& f) const noexcept;
  bool lookup_symbol_effect(const std::string& sym, math::Vector& out_effect) const;

  math::Vector vsa_kb_;
  math::Vector vsa_nonfact_kb_;
  math::Vector vsa_facts_raw_;
  bool has_vsa_kb_ = false;
  std::vector<reasoning::VsaFactRecord> vsa_facts_;
  std::unordered_map<std::string, std::size_t> vsa_fact_sym_refs_;
  std::unordered_map<std::string, bool> vsa_pinned_syms_;
  std::size_t vsa_kb_mutations_since_reconcile_ = 0;
  mutable reasoning::VsaStorageStats vsa_stats_;
  std::uint64_t next_vsa_fact_id_ = 1;
  std::unordered_map<std::string, math::Vector> symbol_effects_;
  std::uint64_t step_count_ = 0;
  double sim_time_sec_ = 0.0;

  std::vector<ConceptPrototype> concepts_;
  std::size_t next_concept_id_ = 0;
  bool has_prev_concept_ = false;
  std::size_t prev_concept_id_ = 0;
  math::Matrix vsa_proj_;

  // 3-Way Neural Precision Tracking (PC + e-prop ALIF + CfC continuous cell)
  double pc_err_ema_ = 0.25;
  double eprop_err_ema_ = 0.25;
  double cfc_err_ema_ = 0.25;
  math::Vector prev_obs_;
  math::Vector prev_spike_pred_;
  math::Vector prev_cfc_pred_;
  bool has_prev_obs_ = false;

  // Multivariate Open-Ended Hypothesis State (Context-Scoped Hypothesis Bank)
  struct ScopedHypothesis {
    std::size_t id = 0;
    ActiveHypothesis hyp;
    math::Vector centroid;
    math::Vector m2_spread;
    std::size_t sample_count = 0;
    std::vector<math::Vector> obs_buf;
    std::vector<double> ys_buf;
    double err_ema = 0.01;
    bool collecting_post_falsification = false;
    std::size_t steps_since_rev = 100;
    std::uint64_t last_used_step = 0;
  };
  ActiveHypothesis active_hyp_;
  std::vector<math::Vector> hyp_obs_;
  std::vector<double> hyp_ys_;
  double hyp_err_ema_ = 0.01;
  bool collecting_post_falsification_ = false;
  std::size_t steps_since_hyp_rev_ = 100;
  std::vector<ScopedHypothesis> hyp_bank_;
  std::size_t active_hyp_scope_idx_ = 0;
  std::size_t next_hyp_scope_id_ = 0;
  bool active_hyp_in_scope_ = true;

  // True Temporal Metacognition State (s_t, g_t -> s_{t+1})
  math::Vector prev_meta_feat_;
  math::Vector prev_meta_gains_;
  math::Vector prev_channel_grad_;
  std::size_t prev_strat_id_ = 0;
  double prev_action_cost_ = 0.0;
  double prev_utility_ = 0.0;
  bool has_prev_meta_ = false;

  // Autonomous Goal / Subgoal Discovery & Learned Manifold Bounds
  math::Vector obs_min_;
  math::Vector obs_max_;
  math::Vector obs_mean_;
  math::Vector obs_m2_;
  std::size_t obs_count_ = 0;
  bool has_obs_bounds_ = false;
  math::Vector active_subgoal_;
  bool has_active_subgoal_ = false;
  bool active_subgoal_is_switch_ = false;
  math::Vector prev_subgoal_obs_;
  bool has_prev_subgoal_obs_ = false;
  std::vector<math::Vector> planned_waypoints_;
  std::vector<bool> planned_waypoint_is_switch_;
  std::size_t waypoint_cursor_ = 0;
  std::vector<math::Vector> stalled_subgoals_;
  double prev_goal_dist_ = 0.0;
  bool has_prev_goal_dist_ = false;
  std::size_t goal_stagnation_steps_ = 0;
  double prev_subgoal_dist_ = 0.0;
  bool has_prev_subgoal_dist_ = false;
  std::size_t subgoal_stagnation_steps_ = 0;
  std::size_t subgoal_active_steps_ = 0;
  std::size_t subgoal_replans_ = 0;

  // Self-Generated Learning Objectives (competitive learning-progress portfolio)
  double err_fast_ema_ = 0.25;
  double err_slow_ema_ = 0.25;
  double lp_ema_ = 0.0;
  std::array<double, 7> obj_lp_ema_{};
  double mem_fam_acc_ema_ = 0.75;
  double mem_nov_acc_ema_ = 0.25;
  double neural_acc_ema_ = 0.55;
  std::size_t steps_since_plastic_reorg_ = 0;
  std::size_t steps_since_topo_change_ = 0;
  LearningObjective last_objective_;
  math::Vector prev_err_;

  // Autonomous Procedural Macro Skill Library
  std::vector<ProceduralSkill> procedural_skills_;
  std::size_t next_skill_id_ = 0;

  // Autonomous Runtime Sensory/Interaction Channel Expansion
  std::vector<std::pair<std::size_t, std::size_t>> discovered_raw_pairs_;
  std::vector<math::Vector> recent_obs_buf_;
  std::vector<double> recent_err_buf_;
  std::size_t steps_since_raw_expand_ = 0;
  std::size_t max_auto_raw_expansions_ = 4;

  // Open-Ended Dynamic Objectives, Control Channels & Mechanism Discovery Lifecycle Records
  struct TelemetrySample {
    double res = 0.0;
    double ig = 0.0;
    double cu = 0.0;
    double st = 0.0;
    double rf = 0.0;
    double ct = 0.0;
    double mse = 0.0;
  };
  struct ObjectiveExpEntry {
    std::array<double, 6> sig_weights{};
    double lr_scale = 1.0;
    double replay_boost = 0.0;
    double hyp_urgency = 0.0;
    double explore_scale = 1.0;
    double eff_ema = 0.5;
    std::size_t uses = 0;
  };
  std::vector<DynamicObjective> dynamic_objectives_;
  std::vector<TelemetrySample> obj_signal_hist_;
  std::vector<ObjectiveExpEntry> objective_experience_memory_;
  std::size_t last_seen_stalled_count_ = 0;
  std::size_t last_seen_hyp_revs_ = 0;
  std::size_t stagnation_streak_ = 0;
  std::size_t steps_since_channel_expand_ = 0;
  double prev_err_fast_for_obj_ = 0.25;
  std::vector<AgentMechanismRecord> mechanism_records_;
  learning::ConsolidationBank cl_bank_;
  math::DeterministicRng cl_rng_;
  reasoning::HypothesisEngine hyp_engine_;
  DecisionTrace last_decision_trace_;
  bool reasoning_in_progress_ = false;
  math::Vector last_reasoned_obs_;
  bool has_last_reasoned_obs_ = false;
  std::uint64_t next_auto_exp_id_ = 1;
  reasoning::MultiHopReasoner multi_hop_kb_;
  reasoning::StructuralAdapter structural_adapter_;
  std::vector<SkillGateDecision> last_skill_gate_decisions_;
  bool has_active_transfer_cand_ = false;
  reasoning::TransferCandidate active_transfer_cand_;
  std::size_t last_executed_skill_idx_ = std::numeric_limits<std::size_t>::max();
  bool wm_write_allowed_in_cycle_ = true;
  diag::DiagnosticSession* diag_ = nullptr;

  // Phase 1/1.1: Binary Concept Memory (MKB) subsystems (isolated behind enable_mkb_cognitive_coupling)
  void ensure_mkb_schemas_initialized();
  mkb::MkbConceptStore mkb_store_;
  mkb::MkbRuleDiscoveryEngine mkb_rule_discovery_;
  mkb::SemanticDecoder mkb_semantic_decoder_{true};
  mkb::LexicalDecoder mkb_lexical_decoder_{true};
  mkb::MkbUncertaintyGate mkb_gate_;
  bool mkb_schemas_initialized_ = false;
  mkb::BinaryRelationTypeId mkb_rel_transits_to_ = mkb::kInvalidMkbId;
  mkb::BinaryRelationTypeId mkb_rel_has_attr_ = mkb::kInvalidMkbId;
  mkb::BinaryRelationTypeId mkb_rel_is_a_ = mkb::kInvalidMkbId;
  mkb::BinaryAttributeId mkb_attr_consolidated_stability_ = mkb::kInvalidMkbId;
  std::unordered_map<std::uint64_t, mkb::BinaryRelationTypeId> mkb_rel_name_map_;
};

}  // namespace redqueen::engine
