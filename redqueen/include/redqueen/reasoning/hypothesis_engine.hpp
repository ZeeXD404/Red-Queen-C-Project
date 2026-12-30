#pragma once

#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::reasoning {

enum class HypothesisStatus : std::uint8_t {
  Candidate = 0,
  Supported = 1,
  WeaklySupported = 2,
  Contradicted = 3,
  Ambiguous = 4,
  Rejected = 5,
  Unresolved = 6,
  ConfirmedWithinObservedScope = 7
};

enum class EvidenceKind : std::uint8_t {
  Supporting = 0,
  Contradicting = 1,
  Neutral = 2,
  Missing = 3,
  Unreliable = 4,
  Correlated = 5,
  Independent = 6
};

// Stage 6.3.1 (Phase B): Explicit separation of evidence roles to prevent self-supporting bias.
enum class EvidenceRole : std::uint8_t {
  Generation = 0,          // Data used to spawn the hypothesis (NEVER counts as independent support)
  Fitting = 1,             // Data used to update weights (NEVER counts as independent support)
  Validation = 2,          // Held-out / post-prediction validation observation
  IndependentSupport = 3,  // Verified independent observation confirming prediction
  Contradiction = 4,       // Evidence contradicting hypothesis prediction
  Provisional = 5          // Unverified / memory-hint evidence awaiting confirmation
};

enum class EvidenceValidationStatus : std::uint8_t {
  Provisional = 0,
  Verified = 1,
  SelfOriginBlocked = 2,
  DuplicateBlocked = 3,
  CorrelatedDiscounted = 4,
  Unreliable = 5
};

enum class AbstentionDecision : std::uint8_t {
  Prediction = 0,
  TentativePrediction = 1,
  Ambiguous = 2,
  InsufficientEvidence = 3,
  OutOfDistribution = 4,
  NoiseSuspected = 5,
  Abstain = 6,
  Known = 7,
  ContradictoryEvidence = 8
};

enum class RevisionAction : std::uint8_t {
  Created = 0,
  ConfidenceUpdated = 1,
  Revised = 2,
  Replaced = 3,
  Rejected = 4,
  ContextExceptionAdded = 5,
  Reopened = 6
};

enum class ReasoningOp : std::uint8_t {
  ObserveInput = 0,
  RetrieveMemory = 1,
  RetrieveVsaRelation = 2,
  WorldModelRollout = 3,
  GenerateHypothesis = 4,
  EvaluateEvidence = 5,
  DetectConflict = 6,
  CompareCompetitors = 7,
  CheckFalsification = 8,
  EstimateUncertainty = 9,
  AbstainOrCommit = 10
};

struct ReasoningEvent {
  std::string name;     // e.g. "hypothesis.generated", "reasoning.abstained"
  std::string status;   // "OK" | "WARN"
  std::string subject;
  std::string reason;
  std::string payload_json;
};

struct HypothesisEvidence {
  std::uint64_t evidence_id = 0;
  std::uint64_t step = 0;
  std::uint64_t source_experience_id = 0;     // Cross-store origin identity (WM / DAM / CL bank)
  std::uint64_t content_signature_hash = 0;   // Diagnostic fingerprint (never used alone for dedup)
  std::uint64_t hypothesis_id = 0;
  std::string source_id = "obs";
  std::string dependency_group = "default";
  EvidenceKind kind = EvidenceKind::Independent;
  EvidenceRole role = EvidenceRole::Provisional;
  EvidenceValidationStatus validation_status = EvidenceValidationStatus::Provisional;
  math::Vector observation;
  math::Vector outcome;
  double reliability = 1.0;
  double residual = 0.0;
  double log_likelihood_ratio = 0.0;
  double correlation_discount = 1.0;
  bool independent = true;
  bool is_duplicate_blocked = false;
  bool is_self_origin = false;
  std::string provenance = "observed";
};

struct HypothesisRevisionRecord {
  std::uint64_t step = 0;
  RevisionAction action = RevisionAction::Created;
  HypothesisStatus old_status = HypothesisStatus::Candidate;
  HypothesisStatus new_status = HypothesisStatus::Candidate;
  double old_confidence = 0.0;
  double new_confidence = 0.0;
  std::uint64_t trigger_evidence_id = 0;
  std::string reason;
};

struct HypothesisEntry {
  std::uint64_t id = 0;
  std::uint64_t parent_id = 0;
  std::uint64_t created_step = 0;
  std::uint64_t last_updated_step = 0;
  std::uint64_t creation_experience_id = 0;
  HypothesisStatus status = HypothesisStatus::Candidate;
  bool is_null_model = false;
  std::string origin = "observation_error";
  std::string provenance = "derived";
  std::string domain_id;  // Phase 0 (P0.1): optional explicit domain/task scope

  math::Vector representation;      // Normalized structural/context representation
  math::Vector context_centroid;    // Observed context scope center
  math::Vector context_m2;          // Welford variance tracker within scope
  math::Vector creation_observation;
  math::Vector creation_outcome;
  std::vector<std::uint64_t> fitting_experience_ids;
  std::size_t scope_samples = 0;
  double context_radius = 2.0;

  // Learned linear/affine predictive law: target[d] = bias[d] + sum_j W[d, j] * obs[j]
  // No hardcoded answers or predetermined formulas.
  std::vector<double> weights;      // target_dim * (obs_dim + 1)
  math::Vector last_prediction;
  double residual_var_ema = 0.25;
  double cumulative_log_lik = 0.0;
  double recent_mse_ema = 0.25;
  double validation_mse_ema = 0.25;
  std::size_t validation_count = 0;

  double prior = 0.5;
  double confidence = 0.5;
  double predictive_uncertainty = 0.5;
  double epistemic_uncertainty = 1.0;
  double evidence_reliability_mean = 0.0;
  double ood_uncertainty = 0.0;
  double effective_support_n = 0.0;
  double effective_contradict_n = 0.0;
  double contradiction_ratio = 0.0;
  std::size_t independent_sources = 0;
  std::size_t consecutive_contradictions = 0;
  std::size_t self_support_blocked_count = 0;
  std::size_t provisional_evidence_count = 0;
  bool conflict_detected = false;

  std::vector<HypothesisEvidence> evidence_log;
  std::vector<HypothesisRevisionRecord> revision_history;
  std::vector<math::Vector> exception_contexts;
};

struct MemoryHint {
  math::Vector observation;
  math::Vector outcome;
  std::uint64_t source_experience_id = 0;
  std::string store_origin = "unknown";  // "wm" | "dam" | "cl_bank" | "world_model"
  double reliability = 0.8;
  std::string source_id = "memory";
  std::string dependency_group = "memory";
  std::string origin = "memory_retrieval";
  bool has_conflict = false;
  bool provisional = true;
};

struct RelationalLink {
  std::string subject;
  std::string relation;
  std::string object;
  double confidence = 1.0;
  std::string source_id = "vsa_kb";
  bool has_conflict = false;
};

// Stage 6.3.1 (Phase F): Bounded multi-branch relational search path record.
struct RelationalBranch {
  std::vector<std::string> nodes;
  std::vector<std::string> relations;
  std::vector<std::string> source_ids;
  double raw_confidence = 1.0;
  double score = 1.0;
  bool has_conflict = false;
  bool hit_cycle = false;
  bool reached_goal = false;
  bool pruned = false;
  std::string prune_reason;
};

// Stage 6.3.1 (Phase G): Decomposed uncertainty components (never conflated into one scalar).
struct UncertaintyBreakdown {
  double predictive_uncertainty = 1.0;
  double epistemic_uncertainty = 1.0;
  double evidence_reliability = 0.0;
  double hypothesis_confidence = 0.0;
  double ood_uncertainty = 0.0;
  std::string knowledge_state = "InsufficientEvidence";
};

// Stage 6.3.1 (Phase C): Explicit predict-before-observe tracking record.
struct PendingPrediction {
  std::uint64_t prediction_id = 0;
  std::uint64_t hypothesis_id = 0;
  std::uint64_t source_experience_id = 0;
  std::uint64_t step = 0;
  math::Vector observation;
  math::Vector predicted_outcome;
  std::string domain_id;  // Phase 0 (P0.1)
  double confidence = 0.0;
  UncertaintyBreakdown uncertainty;
  bool resolved = false;
};

struct ReliabilityBin {
  double lower = 0.0;
  double upper = 0.0;
  double mean_confidence = 0.0;
  double empirical_accuracy = 0.0;
  std::size_t count = 0;
};

struct ReasoningStep {
  std::size_t step_index = 0;
  std::size_t parent_step_id = 0;
  bool has_parent_step = false;
  ReasoningOp op = ReasoningOp::ObserveInput;
  std::string input_ref;
  std::string output_ref;
  std::vector<std::uint64_t> evidence_ids;
  std::vector<std::uint64_t> hypothesis_ids;
  std::vector<std::string> memory_refs;
  std::vector<std::string> vsa_refs;
  std::vector<std::string> world_model_refs;
  double confidence = 0.0;
  double uncertainty = 0.0;
  double prediction_error = 0.0;
  bool has_prediction_error = false;
  bool cycle_guarded = false;
  std::string execution_status = "OK";  // "OK" | "WARN" | "SKIPPED" | "ABSTAINED" | "BLOCKED"
  std::string rejection_reason;
  std::string notes;
  std::string conflict_classification;
  std::string conflict_resolution_outcome;
};

struct ReasoningQuery {
  std::uint64_t step = 0;
  std::uint64_t experience_id = 0;
  math::Vector observation;
  math::Vector context_signature;
  std::string domain_id;  // Phase 0 (P0.1): optional explicit task/domain scope
  std::vector<MemoryHint> memory_hints;
  std::vector<RelationalLink> relational_links;
  std::string target_query_subject;
  std::string target_query_goal;
  // Optional World Model context prediction supplied by agent
  bool has_world_model_prediction = false;
  math::Vector world_model_prediction;
  double world_model_uncertainty = 0.0;
  std::string world_model_ref;
  // Optional feedback supplied with query
  bool has_expected_outcome = false;
  math::Vector observed_outcome;
  std::string outcome_source_id = "env";
  std::string outcome_dependency_group = "env";
  double outcome_reliability = 1.0;
};

struct ReasoningResult {
  AbstentionDecision decision = AbstentionDecision::InsufficientEvidence;
  math::Vector predicted_outcome;
  std::uint64_t winning_hypothesis_id = 0;
  HypothesisStatus winning_status = HypothesisStatus::Unresolved;
  double winning_confidence = 0.0;
  double calibrated_confidence = 0.0;
  double runner_up_confidence = 0.0;
  double margin = 0.0;
  double epistemic_uncertainty = 1.0;
  double ood_distance = 0.0;
  double null_model_posterior = 1.0;
  UncertaintyBreakdown uncertainty;

  bool ambiguity_detected = false;
  bool conflict_detected = false;
  bool invalid_evidence_detected = false;
  std::uint8_t contradiction_status_code = 0;
  bool noise_suspected = false;
  bool insufficient_evidence = true;
  bool ood_detected = false;
  bool cycle_detected = false;
  bool world_model_used = false;
  std::size_t duplicate_evidence_blocked = 0;
  std::size_t self_support_blocked = 0;
  std::size_t hypotheses_evaluated = 0;
  std::size_t hypotheses_generated = 0;
  std::size_t hypotheses_rejected = 0;
  std::size_t hypotheses_revised = 0;
  std::size_t relational_hops_used = 0;
  std::size_t branches_expanded = 0;
  std::size_t branches_pruned = 0;
  double relational_chain_confidence = 0.0;
  std::string relational_conclusion;
  std::vector<RelationalBranch> explored_branches;
  std::string rationale;

  std::vector<ReasoningStep> trace;
  std::vector<ReasoningEvent> events;
};

struct CalibrationStats {
  std::size_t total_evaluated = 0;
  std::size_t non_abstained = 0;
  std::size_t abstained = 0;
  std::size_t wrong_non_abstained = 0;
  std::size_t false_confident = 0;
  std::size_t true_abstention_opportunities = 0;
  std::size_t correct_abstentions = 0;
  std::size_t clean_opportunities = 0;
  std::size_t false_abstentions = 0;

  double brier_score = 0.0;
  double ece = 0.0;
  double coverage = 0.0;
  double selective_risk = 0.0;
  double false_confidence_rate = 0.0;
  double correct_abstention_rate = 0.0;
  double false_abstention_rate = 0.0;
  std::vector<ReliabilityBin> reliability_bins;
};

struct HypothesisEngineConfig {
  std::size_t obs_dim = 4;
  std::size_t target_dim = 4;
  std::size_t max_hypotheses = 16;
  std::size_t max_evidence_per_hypothesis = 48;
  std::size_t max_reasoning_steps = 12;
  std::size_t max_revision_history = 24;
  std::size_t max_pending_predictions = 64;

  double ambiguity_margin = 0.14;
  double abstention_uncertainty_threshold = 0.58;
  double min_effective_evidence = 2.0;
  double ood_distance_threshold = 3.2;
  double noise_dominance_threshold = 0.42;
  double falsification_residual_thresh = 0.65;
  double contradiction_reject_ratio = 0.62;
  double confirmation_min_eff_evidence = 5.0;
  double confirmation_min_confidence = 0.72;
  double context_match_radius = 1.8;
  double learn_rate = 0.18;
  double ridge_decay = 0.002;
  double evidence_decay = 0.96;

  // Multi-branch search bounds (Phase F)
  std::size_t branch_beam_width = 6;
  std::size_t branch_max_depth = 6;
  std::size_t branch_max_expansions = 32;

  // Explicit causal ablation switches (Stage 6.3 + Stage 6.3.1)
  bool enable_generation = true;
  bool enable_evidence_eval = true;
  bool enable_conflict_handling = true;
  bool enable_abstention = true;
  bool enable_memory_retrieval = true;
  bool enable_correlation_discount = true;
  bool enable_auto_correlation_detection = true;
  bool enable_independent_validation = true;
  bool enable_hypothesis_competition = true;
  bool enable_uncertainty_assessment = true;
  bool enable_multi_branch_reasoning = true;
  bool enable_vsa_integration = true;
  bool enable_world_model_integration = true;
  bool enable_null_model = true;
  bool enable_revision = true;

  std::uint64_t seed = 202663ULL;
};

const char* hypothesis_status_name(HypothesisStatus s) noexcept;
const char* abstention_decision_name(AbstentionDecision d) noexcept;
const char* evidence_kind_name(EvidenceKind k) noexcept;
const char* evidence_role_name(EvidenceRole r) noexcept;
const char* evidence_validation_status_name(EvidenceValidationStatus s) noexcept;

// Non-Transformer Multi-Hypothesis Reasoning & Evidence Evaluation Engine (Stage 6.3 + 6.3.1).
class HypothesisEngine {
 public:
  explicit HypothesisEngine(const HypothesisEngineConfig& cfg = {});

  void set_config(const HypothesisEngineConfig& cfg);
  const HypothesisEngineConfig& config() const noexcept { return cfg_; }
  void reset();

  // Generates, evaluates, competes, and decides/abstains with full inspectable DAG trace.
  ReasoningResult reason(const ReasoningQuery& query);

  // Stage 6.3.1 (Phase C): Predict before observing the outcome (prevents train/test leakage).
  PendingPrediction predict_and_record(const math::Vector& observation,
                                       std::uint64_t step,
                                       std::uint64_t source_experience_id = 0,
                                       const std::string& domain_id = "");

  // Stage 6.3.2 (Phase D): Record pre-outcome pending prediction directly from closed-loop ReasoningResult.
  std::uint64_t record_pending_prediction(const ReasoningQuery& query,
                                          const ReasoningResult& res);

  // Resolves a recorded pending prediction against actual outcome & updates validation metrics.
  double resolve_prediction(std::uint64_t prediction_id,
                            const math::Vector& actual_outcome,
                            std::uint64_t step,
                            const std::string& source_id = "env",
                            const std::string& dependency_group = "env",
                            double reliability = 1.0,
                            std::vector<ReasoningEvent>* out_events = nullptr,
                            bool is_conflict = false,
                            bool allow_model_update = false);

  // Explicit post-prediction outcome feedback for hypothesis revision/falsification & calibration.
  std::vector<ReasoningEvent> observe_outcome(std::uint64_t step,
                                              const math::Vector& observation,
                                              const math::Vector& actual_outcome,
                                              const std::string& source_id = "env",
                                              const std::string& dependency_group = "env",
                                              double reliability = 1.0,
                                              bool is_conflict = false,
                                              std::uint64_t source_experience_id = 0,
                                              EvidenceRole requested_role = EvidenceRole::Validation,
                                              bool allow_model_update = true,
                                              const std::string& domain_id = "");

  // Stage 6.3.1 (Phase E): Verifies DAG integrity, ID validity, and temporal ordering of a trace.
  bool validate_reasoning_trace(const ReasoningResult& res,
                                std::string* out_error = nullptr) const;

  // Explicit falsification/revision check on a hypothesis by ID.
  bool force_register_context_exception(std::uint64_t hypothesis_id,
                                        const math::Vector& context_obs,
                                        std::uint64_t step,
                                        const std::string& reason);

  // Calibration tracking against ground-truth labels / abstention expectation.
  void record_calibration_sample(double predicted_confidence,
                                 bool outcome_correct,
                                 bool abstained,
                                 bool should_abstain);
  CalibrationStats calibration_stats() const noexcept;
  void reset_calibration();

  // Creates a hypothesis directly from a sample (records Generation origin; 0 self-support!).
  std::uint64_t create_hypothesis_from_observation(const math::Vector& obs,
                                                   const math::Vector& outcome,
                                                   std::uint64_t step,
                                                   const std::string& origin,
                                                   const std::string& provenance,
                                                   std::uint64_t parent_id = 0,
                                                   double prior = 0.5,
                                                   std::uint64_t creation_experience_id = 0,
                                                   const std::string& domain_id = "");

  const std::vector<HypothesisEntry>& hypotheses() const noexcept { return hypotheses_; }
  const std::vector<PendingPrediction>& pending_predictions() const noexcept { return pending_preds_; }
  const PendingPrediction* find_pending_prediction(std::uint64_t prediction_id) const noexcept;
  bool has_hypothesis(std::uint64_t hypothesis_id) const noexcept;
  bool has_evidence(std::uint64_t evidence_id) const noexcept;
  std::size_t active_hypothesis_count() const noexcept;
  std::size_t rejected_hypothesis_count() const noexcept;
  std::size_t evidence_count_total() const noexcept;
  std::uint64_t total_generated() const noexcept { return total_generated_; }
  std::uint64_t total_rejected() const noexcept { return total_rejected_; }
  std::uint64_t total_revised() const noexcept { return total_revised_; }
  std::uint64_t total_abstained() const noexcept { return total_abstained_; }
  std::uint64_t total_duplicates_blocked() const noexcept { return total_duplicates_blocked_; }
  std::uint64_t total_self_support_blocked() const noexcept { return total_self_support_blocked_; }

 private:
  void ensure_null_model();
  math::Vector predict_with_hypothesis(const HypothesisEntry& h, const math::Vector& obs) const;
  void update_hypothesis_model(HypothesisEntry& h, const math::Vector& obs,
                               const math::Vector& outcome, double weight,
                               std::uint64_t exp_id);
  void update_global_obs_stats(const math::Vector& obs);
  void update_global_outcome_stats(const math::Vector& outcome);
  double compute_ood_distance(const math::Vector& obs) const noexcept;
  double compute_ood_uncertainty(double ood_dist) const noexcept;
  void recompute_hypothesis_evidence_stats(HypothesisEntry& h);
  void update_posteriors_and_statuses(const math::Vector& obs, std::uint64_t step,
                                      std::vector<ReasoningEvent>& events,
                                      const std::string& domain_id = "");
  void enforce_capacity();
  bool is_duplicate_evidence(const HypothesisEntry& h, const HypothesisEvidence& ev,
                             bool& out_self_origin) const noexcept;
  bool matches_creation_pair(const HypothesisEntry& h, const math::Vector& obs,
                             const math::Vector& outcome, std::uint64_t exp_id,
                             std::uint64_t step) const noexcept;
  static std::uint64_t compute_pair_signature(const math::Vector& obs,
                                              const math::Vector& outcome) noexcept;
  static std::string content_correlation_group(const math::Vector& obs,
                                               const math::Vector& outcome);
  void append_revision(HypothesisEntry& h, std::uint64_t step, RevisionAction action,
                       HypothesisStatus old_s, HypothesisStatus new_s, double old_c, double new_c,
                       std::uint64_t ev_id, const std::string& reason);
  void append_evidence(HypothesisEntry& h, HypothesisEvidence ev);
  double scope_distance(const HypothesisEntry& h, const math::Vector& obs) const noexcept;
  bool is_in_exception_context(const HypothesisEntry& h, const math::Vector& obs) const noexcept;
  bool is_context_match(const HypothesisEntry& h, const math::Vector& obs,
                        const std::string& domain_id) const noexcept;

  struct CalibrationSample {
    double confidence = 0.0;
    bool correct = false;
    bool abstained = false;
    bool should_abstain = false;
  };

  static constexpr std::size_t kMaxCalibrationSamples = 1024;
  HypothesisEngineConfig cfg_;
  std::vector<HypothesisEntry> hypotheses_;
  std::vector<PendingPrediction> pending_preds_;
  std::vector<CalibrationSample> cal_samples_;
  std::size_t cal_write_idx_ = 0;
  math::Vector obs_mean_;
  math::Vector obs_m2_;
  std::size_t obs_count_ = 0;
  math::Vector out_mean_;
  math::Vector out_m2_;
  std::size_t out_count_ = 0;
  std::uint64_t next_hyp_id_ = 1;
  std::uint64_t next_ev_id_ = 1;
  std::uint64_t next_pred_id_ = 1;
  std::uint64_t total_generated_ = 0;
  std::uint64_t total_rejected_ = 0;
  std::uint64_t total_revised_ = 0;
  std::uint64_t total_abstained_ = 0;
  std::uint64_t total_duplicates_blocked_ = 0;
  std::uint64_t total_self_support_blocked_ = 0;
  math::DeterministicRng rng_;
};

}  // namespace redqueen::reasoning
