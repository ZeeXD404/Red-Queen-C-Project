#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"
#include "redqueen/neural/predictive_coding.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace redqueen::memory {

enum class DamConflictPolicy : std::uint8_t {
  PreserveUnresolved = 0,  // Default safe policy: retain anchored value, record conflict & all versions
  UpdateIfHigherSurprise = 1  // Legacy compatibility for explicit high-surprise updates (still preserves old version!)
};

enum class DamVersionRole : std::uint8_t {
  Current = 0,
  Historical = 1,
  ConflictCandidate = 2
};

enum class DamOverflowPolicy : std::uint8_t {
  RejectWhenProtectedFull = 0,         // Default safe: evict only unprotected Historical versions; reject when all protected
  CompactLowestPriorityCandidate = 1   // Explicit opt-in: compact lowest-priority non-Current entry & mark history_truncated
};

struct DamVersionEntry {
  std::uint64_t version = 1;
  math::Vector value_pattern;
  double surprise_score = 0.0;
  double confidence = 1.0;
  std::uint64_t timestamp_step = 0;
  std::uint64_t observation_count = 1;
  std::string provenance = "direct";
  bool active = false;
  bool is_current = false;
  DamVersionRole role = DamVersionRole::Historical;
  bool protected_conflict = false;
  bool rejected = false;
  std::uint64_t conflict_group_id = 0;
  std::string resolution_note;
  double retention_priority = 1.0;
  // Phase 0 (P0.2): distinct verified source provenances & their recorded confidences
  // (prevents exact duplicates from inflating independent corroboration counts).
  std::vector<std::string> independent_sources;
  std::vector<double> independent_source_confidences;
};

struct DamConflictInfo {
  std::uint64_t record_id = 0;
  std::uint64_t version_count = 1;
  std::uint64_t versions_retained = 1;
  std::uint64_t versions_evicted_delta = 0;
  std::uint64_t versions_rejected_delta = 0;
  bool exact_duplicate = false;
  bool conflict_detected = false;
  bool contradiction_detected = false;
  bool active_value_changed = false;
  bool rejected = false;
  bool history_truncated = false;
  double value_cosine = 1.0;
  double value_l2_delta = 0.0;
  double confidence_spread = 0.0;
  std::string status = "NEW";  // NEW | REINFORCED | CONFLICT_UNRESOLVED | RESOLVED | REJECTED_CAPACITY
  std::string resolution_basis;
  std::string truncation_reason;
};

struct DamRetrievalResult {
  bool found = false;
  std::uint64_t matched_id = 0;
  std::uint64_t current_version = 0;
  math::Vector key;
  math::Vector raw_key;
  math::Vector value;
  double energy = 0.0;
  double log_abs_energy = -std::numeric_limits<double>::infinity();
  double best_cos = 0.0;
  double second_cos = 0.0;
  double margin = 0.0;
  double confidence = 0.0;
  bool ambiguous = false;
  bool has_conflict = false;
  bool contradiction = false;
  bool history_truncated = false;
  std::size_t version_count = 0;
  std::size_t total_seen_versions = 0;
  std::size_t evicted_versions = 0;
  std::size_t rejected_versions = 0;
  std::string conflict_status = "NO_MATCH";
  std::string truncation_reason;
  std::string resolution_reason;
  std::vector<DamVersionEntry> versions;
};

struct DamRetentionStats {
  std::size_t pattern_count = 0;
  std::size_t total_versions_retained = 0;
  std::uint64_t total_versions_seen = 0;
  std::uint64_t versions_evicted = 0;
  std::uint64_t versions_rejected = 0;
  std::uint64_t patterns_evicted = 0;
  std::uint64_t patterns_rejected = 0;
  std::size_t truncated_record_count = 0;
  std::size_t unresolved_conflict_count = 0;
};

struct DamEvidenceSupport {
  bool found = false;
  std::uint64_t matched_id = 0;
  math::Vector raw_key;
  math::Vector consensus_value;
  double best_cos = 0.0;
  double radial_rel_dist = 0.0;
  bool radial_ood = false;
  bool ambiguous = false;
  bool has_conflict = false;
  bool contradiction = false;
  double mean_confidence = 0.0;
  double min_confidence = 0.0;
  double max_confidence = 0.0;
  std::size_t observation_count = 0;
  std::size_t duplicate_count = 0;
  std::size_t independent_source_count = 0;
  std::vector<std::string> independent_sources;
};

struct DamConfig {
  std::size_t key_dim = 64;
  std::size_t value_dim = 64;
  std::size_t max_patterns = 4096;
  std::size_t max_versions_per_key = 16;
  // Polynomial interaction degree p > 2 (Krotov & Hopfield 2016 Dense Associative Memory)
  // Set p = 2 for classical quadratic Hopfield baseline comparison in ablations
  std::size_t poly_power = 6;
  std::size_t recall_steps = 8;
  double recall_step_size = 0.8;
  double min_recall_similarity = 0.15;
  double conflict_value_tol = 1e-6;
  double contradiction_cos_thresh = -0.2;
  double ambiguity_margin = 0.06;
  DamOverflowPolicy overflow_policy = DamOverflowPolicy::RejectWhenProtectedFull;
};

// Hippocampal Fast Episodic Store using Polynomial Dense Associative Memory (non-attention!)
class DenseAssociativeMemory final : public arch::ILongTermMemory {
 public:
  explicit DenseAssociativeMemory(const DamConfig& cfg);

  std::uint64_t store_episodic(const math::Vector& key, const math::Vector& value, double surprise,
                               std::uint64_t step) override;

  // Stage 6.1: Full metadata/conflict/versioning episodic store (never silently discards conflicting values).
  std::uint64_t store_episodic_with_meta(
      const math::Vector& key, const math::Vector& value, double surprise, std::uint64_t step,
      double confidence, const std::string& provenance,
      DamConflictPolicy policy = DamConflictPolicy::PreserveUnresolved,
      DamConflictInfo* out_info = nullptr);

  // Iterative energy-minimization attractor recall on key space, returning associated value
  bool retrieve_associative(const math::Vector& query, math::Vector& out_recalled) const override;

  // Also retrieves refined key attractor + associated value + polynomial energy
  bool recall_full(const math::Vector& query, math::Vector& out_key, math::Vector& out_value,
                   double& out_energy, double& out_best_cos) const;

  // Stage 6.1: Detailed retrieval with margin, ambiguity, log-space energy, conflict status, and versions.
  DamRetrievalResult recall_detailed(const math::Vector& query) const;

  // Phase 0 (P0.2): Summarizes independent verified corroboration vs duplicates, conflict & radial OOD.
  DamEvidenceSupport recall_evidence_summary(const math::Vector& query,
                                             double min_cos = 0.75,
                                             double max_radial_rel_dist = 0.45) const;

  // Explicit evidence-based conflict resolution retaining full version history.
  bool resolve_conflict(std::uint64_t record_id, std::uint64_t selected_version,
                        const std::string& reason);

  // Computes DAM energy E(s) = -(1/p) * sum_mu (max(0, xi_mu . s_hat))^p via overflow-safe log-sum-exp.
  double energy(const math::Vector& normalized_state) const;

  // Returns exact log(|E(s)|) = log(sum_mu o_mu^p) - log(p), preserving ordering even at tiny overlaps (e.g. 1e-100).
  // Returns -infinity when all positive overlaps are 0 (or memory is empty).
  double log_abs_energy(const math::Vector& normalized_state) const;

  std::vector<DamVersionEntry> version_history(std::uint64_t record_id) const;
  bool get_version(std::uint64_t record_id, std::uint64_t version, DamVersionEntry& out_entry) const;
  std::uint64_t current_version(std::uint64_t record_id) const noexcept;
  std::size_t conflict_count() const noexcept;
  std::size_t total_version_count() const noexcept;
  DamRetentionStats retention_stats() const noexcept;
  bool is_history_truncated(std::uint64_t record_id) const noexcept;
  std::string truncation_reason(std::uint64_t record_id) const;
  std::string resolution_reason(std::uint64_t record_id) const;

  std::size_t episodic_count() const noexcept override { return records_.size(); }
  const std::vector<arch::EpisodicRecord>& records() const noexcept { return records_; }
  const DamConfig& config() const noexcept { return cfg_; }
  void clear();

 private:
  DamConfig cfg_;
  std::vector<arch::EpisodicRecord> records_;
  std::unordered_map<std::uint64_t, std::vector<DamVersionEntry>> version_history_;
  std::unordered_map<std::uint64_t, std::string> resolution_reasons_;
  std::unordered_map<std::uint64_t, std::uint64_t> rec_total_seen_versions_;
  std::unordered_map<std::uint64_t, std::uint64_t> rec_evicted_versions_;
  std::unordered_map<std::uint64_t, std::uint64_t> rec_rejected_versions_;
  std::unordered_map<std::uint64_t, std::string> rec_truncated_reasons_;
  std::uint64_t total_versions_seen_ = 0;
  std::uint64_t versions_evicted_ = 0;
  std::uint64_t versions_rejected_ = 0;
  std::uint64_t patterns_evicted_ = 0;
  std::uint64_t patterns_rejected_ = 0;
  std::uint64_t next_id_ = 1;
};

// Complementary Learning Systems (McClelland, McNaughton, & O'Reilly 1995):
// Couples fast hippocampal DAM buffer with slow neocortical PredictiveCodingNetwork via interleaved replay.
class ComplementaryLearningSystem {
 public:
  ComplementaryLearningSystem(const DamConfig& dam_cfg, const neural::PredictiveCodingConfig& pc_cfg,
                              std::uint64_t seed = 202604ULL);

  // Encodes new experience into hippocampal DAM (if novel/surprising) and performs interleaved replay
  double learn_experience(const math::Vector& input, const math::Vector& target, double pc_lr,
                          std::size_t replay_samples, std::uint64_t step);

  // Stage 6.5: Explicit DAM write gate and exact returned DAM record ID (fixes provenance on in-place updates).
  double learn_experience_ex(const math::Vector& input, const math::Vector& target, double pc_lr,
                             std::size_t replay_samples, std::uint64_t step,
                             bool allow_dam_write, std::uint64_t* out_dam_record_id = nullptr);

  // Consolidates stored episodic traces into slow neocortical PC network
  double consolidate_replay(std::size_t num_replays, double pc_lr);

  // Consolidates stored episodic traces into an external/live PredictiveCodingNetwork
  double consolidate_replay_into(neural::PredictiveCodingNetwork& target_pc,
                                 std::size_t num_replays, double pc_lr);

  void predict(const math::Vector& input, math::Vector& out_pred);
  bool recall_episodic(const math::Vector& query, math::Vector& out_val) const;

  const DenseAssociativeMemory& hippocampus() const noexcept { return dam_; }
  DenseAssociativeMemory& hippocampus_mut() noexcept { return dam_; }
  const neural::PredictiveCodingNetwork& neocortex() const noexcept { return pc_; }

 private:
  DenseAssociativeMemory dam_;
  neural::PredictiveCodingNetwork pc_;
  math::DeterministicRng rng_;
};

}  // namespace redqueen::memory
