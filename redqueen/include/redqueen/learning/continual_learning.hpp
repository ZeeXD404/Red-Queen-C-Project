#pragma once

#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace redqueen::learning {

enum class ReplaySelectionMode : std::uint8_t {
  SelectivePriority = 0,  // Multi-factor utility, diversity, surprise, conflict-aware prioritization
  UniformRandom = 1,      // Ablation: uniform random sampling from admitted non-conflicting records
  FifoRecency = 2,        // Ablation: oldest-first / stratified FIFO without utility scoring
  RecentOnly = 3,         // Ablation: bias toward most recent experiences
  NoReplay = 4            // Ablation: replay disabled (isolation check)
};

enum class ConsolidationTarget : std::uint8_t {
  CorticalPredictive = 0,   // PredictiveCodingNetwork & CLS neocortex
  ContinuousDynamics = 1,   // ContinuousTimeModel (CfC/LTC)
  SpikingEligibility = 2,   // EpropRecurrentNetwork (ALIF e-prop)
  WorldModelDynamics = 3,   // LatentWorldModel (RSSM + transitions)
  SymbolicSemantic = 4,     // VSA Knowledge Base promotion (verified high-support patterns)
  ConflictDeferred = 5      // Deferred due to unresolved conflict / low provenance
};

struct ContinualLearningConfig {
  ReplaySelectionMode replay_mode = ReplaySelectionMode::SelectivePriority;
  bool enable_synaptic_stabilization = true;  // Diagonal Fisher / EWC regularization
  bool enable_cross_subsystem_routing = true;
  bool protect_diverse_anchors = true;

  std::size_t max_experiences = 384;
  std::size_t max_memory_bytes = 8ULL * 1024ULL * 1024ULL;
  std::size_t replays_per_online_step = 3;
  std::size_t max_replays_per_consolidate = 32;
  std::size_t max_world_model_replays_per_cycle = 8;
  double consolidation_budget_ms = 25.0;  // Soft ceiling per explicit consolidate() call

  // Synaptic stabilization coefficients (calibrated per core)
  double ewc_lambda_pc = 0.35;
  double ewc_lambda_cfc = 0.25;
  double ewc_lambda_eprop = 0.20;
  double ewc_lambda_wm = 0.15;
  double fisher_decay = 0.94;
  double anchor_ema_blend = 0.35;

  // Priority weights (non-heuristic normalized multi-factor score)
  double w_surprise = 0.20;
  double w_prediction_error = 0.18;
  double w_confidence = 0.15;
  double w_relevance = 0.12;
  double w_novelty = 0.14;
  double w_repetition = 0.08;
  double w_diversity = 0.13;
};

enum class ExperienceType : std::uint8_t {
  Supervised = 0,
  Transition = 1,
  Episodic = 2,
  Conflicting = 3
};

enum class ConflictStatus : std::uint8_t {
  None = 0,
  Unresolved = 1,
  ResolvedSelected = 2,
  ResolvedRejected = 3
};

struct ExperienceIdentityTolerance {
  double obs_rel_tol = 0.03;
  double tgt_rel_tol = 0.05;
  double act_rel_tol = 0.03;
  double prev_obs_rel_tol = 0.03;
  double next_obs_rel_tol = 0.03;
  double ctx_rel_tol = 0.05;
  double reward_abs_tol = 1e-4;
  double dt_abs_tol = 1e-4;
};

struct ExperienceRecord {
  std::uint64_t record_id = 0;
  std::uint64_t step_created = 0;
  std::uint64_t step_last_seen = 0;
  std::uint64_t step_last_replayed = 0;
  std::uint64_t support_count = 1;
  std::uint64_t replay_count = 0;

  ExperienceType experience_type = ExperienceType::Supervised;
  std::uint64_t task_domain_id = 0;

  math::Vector observation;
  math::Vector target;
  math::Vector action;
  math::Vector context_signature;  // Autonomous manifold/domain signature (no hardcoded task label!)
  bool has_transition = false;
  math::Vector prev_observation;
  math::Vector next_observation;
  double dt = 0.1;
  double reward = 0.0;

  double prediction_error = 0.0;
  double surprise = 0.0;
  double novelty = 0.0;
  double confidence = 0.5;
  double outcome_quality = 0.5;
  double relevance_score = 0.5;
  double domain_diversity = 0.5;
  double stability_score = 1.0;
  double priority_score = 0.0;

  // Cross-subsystem links (explicit version & conflict-group identity)
  std::int64_t wm_slot = -1;
  std::uint64_t dam_record_id = 0;
  std::uint64_t dam_version_id = 0;
  std::uint64_t conflict_group_id = 0;
  std::uint64_t selected_version_id = 0;
  std::uint64_t rejected_version_id = 0;
  std::uint64_t vsa_fact_id = 0;
  std::size_t concept_id = 0;
  bool has_concept = false;

  bool conflict_flag = false;
  bool conflict_resolved = false;
  ConflictStatus conflict_status = ConflictStatus::None;
  bool anchor_protected = false;
  bool vsa_promoted = false;
  std::string provenance = "observed";
  std::string resolution_reason;
  std::vector<std::string> provenance_history;
  std::uint64_t content_hash = 0;

  std::size_t estimated_bytes() const noexcept;
};

struct ConflictResolutionSummary {
  bool found = false;
  std::uint64_t dam_record_id = 0;
  std::uint64_t conflict_group_id = 0;
  std::uint64_t selected_version_id = 0;
  std::uint64_t selected_experience_id = 0;
  std::size_t selected_count = 0;
  std::size_t rejected_count = 0;
  std::string reason;
};

struct IngestionResult {
  bool admitted = false;
  bool deduplicated = false;
  bool rejected_invalid = false;
  bool deferred_conflict = false;
  bool evicted_other = false;
  std::uint64_t record_id = 0;
  std::uint64_t conflict_group_id = 0;
  double priority_score = 0.0;
  std::string reason;
};

struct ReplayBatchSelection {
  std::vector<std::size_t> indices;
  std::vector<std::string> reasons;
  std::size_t deferred_conflict_count = 0;
  std::size_t excluded_rejected_count = 0;
  std::size_t skipped_low_priority = 0;
};

struct ContinualLearningStats {
  std::size_t bank_size = 0;
  std::size_t anchor_protected_count = 0;
  std::size_t unresolved_conflict_count = 0;
  std::size_t resolved_selected_count = 0;
  std::size_t resolved_rejected_count = 0;
  std::size_t estimated_memory_bytes = 0;

  std::uint64_t total_seen = 0;
  std::uint64_t total_admitted = 0;
  std::uint64_t total_deduped = 0;
  std::uint64_t total_evicted = 0;
  std::uint64_t total_rejected_invalid = 0;
  std::uint64_t total_deferred_conflict = 0;
  std::uint64_t total_replayed = 0;
  std::uint64_t consolidation_cycles = 0;
  std::uint64_t stabilization_snapshots = 0;
  std::uint64_t symbolic_promotions = 0;

  double last_replay_loss = 0.0;
  double mean_priority_score = 0.0;
  std::string last_routing_decision;
};

// Autonomous context signature builder from observation + scale (domain-agnostic, zero task labels).
math::Vector build_autonomous_context_signature(const math::Vector& obs,
                                                std::size_t concept_id = 0,
                                                bool has_concept = false);

// Deterministic 64-bit content hash (for indexing/diagnostics ONLY; never used alone for deduplication).
std::uint64_t compute_experience_content_hash(const ExperienceRecord& rec) noexcept;

// Strict content-based experience identity comparison (immune to hash collisions).
bool are_experiences_compatible(const ExperienceRecord& a,
                                const ExperienceRecord& b,
                                const ExperienceIdentityTolerance& tol = {},
                                std::string* out_diff = nullptr);

// Selective Priority Consolidation Bank (B2, B3, B7 + Stage 6.2.1-6.2.3 Integrity Repair)
class ConsolidationBank {
 public:
  explicit ConsolidationBank(const ContinualLearningConfig& cfg = {});

  void set_config(const ContinualLearningConfig& cfg);
  const ContinualLearningConfig& config() const noexcept { return cfg_; }

  IngestionResult ingest(ExperienceRecord rec);

  // Explicit version-linked conflict resolution (A1: matches by DAM record ID & version ID, NEVER cosine).
  ConflictResolutionSummary resolve_conflict_by_version(std::uint64_t dam_record_id,
                                                        std::uint64_t selected_version_id,
                                                        const std::string& reason,
                                                        std::uint64_t conflict_group_id = 0);

  // Explicit conflict-group resolution (A1: selects one experience ID, rejects all other group members).
  ConflictResolutionSummary resolve_conflict_by_group(std::uint64_t conflict_group_id,
                                                      std::uint64_t selected_experience_id,
                                                      const std::string& reason);

  // Legacy compatibility wrapper: resolves matching unresolved groups safely (selects single best per group,
  // marks competing records ResolvedRejected, NEVER re-enables rejected or multiple competing versions).
  std::size_t mark_conflict_resolved(const math::Vector& obs, double cosine_tol = 0.995);

  std::vector<ExperienceRecord> conflict_history_for_dam(std::uint64_t dam_record_id) const;
  std::vector<ExperienceRecord> conflict_history_for_group(std::uint64_t conflict_group_id) const;

  ReplayBatchSelection select_replay_batch(std::size_t batch_size,
                                           std::uint64_t current_step,
                                           math::DeterministicRng& rng);

  void record_replayed(std::size_t idx, std::uint64_t step, double post_replay_err);
  void record_consolidation_cycle(double mean_loss, const std::string& routing_summary);
  void record_stabilization_snapshot() noexcept { ++stats_.stabilization_snapshots; }
  void record_symbolic_promotion(std::size_t idx) noexcept;

  const std::vector<ExperienceRecord>& records() const noexcept { return records_; }
  std::vector<ExperienceRecord>& records_mut() noexcept { return records_; }
  ContinualLearningStats stats() const noexcept;
  std::size_t estimated_memory_bytes() const noexcept;
  void clear();

 private:
  bool validate_record(const ExperienceRecord& rec, std::string& out_reason) const noexcept;
  double compute_domain_diversity(const ExperienceRecord& rec,
                                  std::ptrdiff_t skip_idx = -1) const noexcept;
  double compute_priority(const ExperienceRecord& rec) const noexcept;
  std::size_t select_eviction_victim() const noexcept;
  void enforce_capacity(bool& out_evicted);
  static bool is_excluded_from_replay(const ExperienceRecord& rec) noexcept;

  ContinualLearningConfig cfg_;
  std::vector<ExperienceRecord> records_;
  ContinualLearningStats stats_;
  std::uint64_t next_id_ = 1;
  std::uint64_t next_conflict_group_id_ = 1;
};

}  // namespace redqueen::learning
