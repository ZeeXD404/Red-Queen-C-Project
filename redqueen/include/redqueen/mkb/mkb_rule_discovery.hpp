#pragma once

#include "redqueen/mkb/mkb_cognitive_engine.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace redqueen::mkb {

// Phase 1.1.4: Native experience-based composition rule discovery inside MKB.
// Strictly distinguishes correlation, association, temporal precedence, causal evidence,
// and promoted compositional rules. Never injects hardcoded benchmark rules.
enum class RuleEvidenceKind : std::uint8_t {
  Correlation = 0,
  Association = 1,
  Temporal = 2,
  CausalEvidence = 3,
  Compositional = 4
};

const char* rule_evidence_kind_name(RuleEvidenceKind kind) noexcept;

enum class RuleLifecycle : std::uint8_t {
  Proposed = 0,
  Active = 1,
  Revised = 2,
  Rejected = 3
};

const char* rule_lifecycle_name(RuleLifecycle lc) noexcept;

struct RuleRevisionEntry {
  std::uint64_t step = 0;
  RuleLifecycle from_lifecycle = RuleLifecycle::Proposed;
  RuleLifecycle to_lifecycle = RuleLifecycle::Proposed;
  RuleEvidenceKind from_kind = RuleEvidenceKind::Correlation;
  RuleEvidenceKind to_kind = RuleEvidenceKind::Correlation;
  double confidence_after = 0.0;
  double uncertainty_after = 1.0;
  std::uint8_t reason_code = 0;  // 1=proposed, 2=promoted, 3=reinforced, 4=revised, 5=rejected_counter, 6=rejected_temporal, 7=rejected_spurious, 8=rejected_shift
};

struct CompositionRuleKey {
  BinaryRelationTypeId r1 = kInvalidMkbId;
  BinaryRelationTypeId r2 = kInvalidMkbId;
  BinaryRelationTypeId composed_rel = kInvalidMkbId;

  bool operator<(const CompositionRuleKey& o) const noexcept {
    return std::tie(r1, r2, composed_rel) < std::tie(o.r1, o.r2, o.composed_rel);
  }
  bool operator==(const CompositionRuleKey& o) const noexcept {
    return r1 == o.r1 && r2 == o.r2 && composed_rel == o.composed_rel;
  }
};

struct DiscoveredCompositionRule {
  std::uint64_t rule_id = 0;
  CompositionRuleKey key{};
  RuleEvidenceKind kind = RuleEvidenceKind::Correlation;
  RuleLifecycle lifecycle = RuleLifecycle::Proposed;

  std::size_t support_count = 0;
  std::size_t counter_evidence_count = 0;
  std::size_t misleading_temporal_count = 0;
  std::size_t temporal_consistent_count = 0;
  std::size_t premise_pair_count = 0;

  std::size_t distinct_triples = 0;
  std::size_t distinct_sources = 0;
  std::size_t distinct_targets = 0;
  std::size_t distinct_domains = 0;

  std::size_t prediction_hits = 0;
  std::size_t prediction_misses = 0;
  double prediction_error_ema = 0.0;

  double conditional_precision = 0.0;
  double base_rate = 0.0;
  double lift_over_base = 0.0;
  double temporal_consistency = 0.0;
  double confidence = 0.0;
  double uncertainty = 1.0;
  double confidence_decay = 0.88;

  std::uint32_t scope_domain_code = 0;  // 0 = cross-domain once observed in >= 2 domains
  bool preserves_causal_order = true;
  bool installed_in_store = false;
  std::uint64_t created_step = 0;
  std::uint64_t last_updated_step = 0;

  std::vector<BinaryExperienceId> provenance_experience_ids;
  std::vector<RuleRevisionEntry> revision_history;
};

struct RuleDiscoveryConfig {
  std::size_t min_support = 4;
  std::size_t min_distinct_triples = 3;
  std::size_t min_distinct_sources = 2;
  std::size_t min_distinct_targets = 2;
  double min_precision = 0.78;
  double min_lift_over_base = 0.18;
  double min_temporal_consistency = 0.80;
  double max_counter_ratio = 0.20;
  double max_error_ema_for_active = 0.42;
  double shift_reject_error_ema = 0.55;
  double min_confidence_to_promote = 0.65;
  double ema_alpha = 0.25;
  bool require_temporal_order = true;
  std::size_t max_rules = 256;
  std::size_t max_provenance_per_rule = 64;
};

struct RuleDiscoveryCycleSummary {
  std::size_t candidate_rules_total = 0;
  std::size_t rules_proposed = 0;
  std::size_t rules_promoted = 0;
  std::size_t rules_revised = 0;
  std::size_t rules_rejected = 0;
  std::size_t rules_installed_in_store = 0;
  std::size_t rules_uninstalled_from_store = 0;
  std::size_t active_rules_total = 0;
};

// Native experience-driven rule discovery engine operating exclusively on binary IDs.
// It observes timestamped triples & 2-hop paths inside MkbConceptStore, maintains hypothesis
// statistics, filters spurious/temporal/contradictory/low-sample candidates, revises/rejects
// rules under counter-evidence or distribution shift, and installs validated compositional rules
// back into MkbConceptStore's BinaryRelationType::compositions table.
class MkbRuleDiscoveryEngine {
 public:
  explicit MkbRuleDiscoveryEngine(RuleDiscoveryConfig cfg = {});

  const RuleDiscoveryConfig& config() const noexcept { return cfg_; }
  void set_config(const RuleDiscoveryConfig& cfg) noexcept { cfg_ = cfg; }
  void clear();

  // Record a raw directed relation observation (with timestamp, polarity, domain, and provenance)
  // so base rates and temporal ordering are tracked purely from experience.
  void observe_triple(BinaryConceptId src,
                      BinaryRelationTypeId rel_type,
                      BinaryConceptId tgt,
                      Polarity polarity,
                      std::uint64_t step,
                      std::uint32_t domain_code = 0,
                      BinaryExperienceId exp_id = kInvalidMkbId);

  // Record an explicit hypothesis test outcome when an active rule predicts (src, r_tgt, tgt)
  // and reality either confirms or refutes it. Used for online error tracking and shift detection.
  void record_rule_outcome(const CompositionRuleKey& key,
                           bool matched_reality,
                           std::uint64_t step,
                           BinaryExperienceId exp_id = kInvalidMkbId);

  // Scan observed experience graph and/or current MkbConceptStore edges to propose, test,
  // revise, promote, and reject composition rules. Installs validated Active rules into `store`
  // when `install_into_store == true` and uninstalls rejected/demoted rules cleanly.
  RuleDiscoveryCycleSummary run_discovery_cycle(MkbConceptStore& store,
                                                std::uint64_t step,
                                                bool install_into_store = true);

  // Query discovered rules (deterministic order by RuleKey).
  const std::vector<DiscoveredCompositionRule>& rules() const noexcept { return rules_; }
  const DiscoveredCompositionRule* find_rule(const CompositionRuleKey& key) const noexcept;
  std::vector<const DiscoveredCompositionRule*> active_rules() const;
  std::vector<const DiscoveredCompositionRule*> rejected_rules() const;

  // Compute multi-hop inference strictly using store + currently installed rules.
  MkbMultiHopResult infer_multihop_with_discovered_rules(
      const MkbConceptStore& store,
      BinaryConceptId start_concept,
      BinaryConceptId goal_concept,
      BinaryRelationTypeId target_rel_type,
      std::size_t max_depth = 4,
      std::size_t max_expansions = 128,
      double min_edge_confidence = 0.20) const;

 private:
  struct ObservedTriple {
    BinaryConceptId src = kInvalidMkbId;
    BinaryRelationTypeId rel = kInvalidMkbId;
    BinaryConceptId tgt = kInvalidMkbId;
    Polarity polarity = Polarity::Affirmed;
    std::uint64_t step = 0;
    std::uint32_t domain_code = 0;
    BinaryExperienceId exp_id = kInvalidMkbId;
  };

  struct RuleAccum {
    std::size_t support = 0;
    std::size_t counter = 0;
    std::size_t temporal_ok = 0;
    std::size_t temporal_bad = 0;
    std::size_t premise_pairs = 0;
    std::set<std::tuple<BinaryConceptId, BinaryConceptId, BinaryConceptId>> triples;
    std::set<BinaryConceptId> sources;
    std::set<BinaryConceptId> targets;
    std::set<std::uint32_t> domains;
    std::vector<BinaryExperienceId> exp_ids;
    std::uint64_t first_step = 0;
    std::uint64_t last_step = 0;
  };

  struct PairKey {
    BinaryConceptId src = kInvalidMkbId;
    BinaryConceptId tgt = kInvalidMkbId;
    bool operator<(const PairKey& o) const noexcept {
      return std::tie(src, tgt) < std::tie(o.src, o.tgt);
    }
  };

  static bool install_rule_in_store(MkbConceptStore& store,
                                    const DiscoveredCompositionRule& rule);
  static bool uninstall_rule_from_store(MkbConceptStore& store,
                                        const CompositionRuleKey& key);
  void push_revision(DiscoveredCompositionRule& rule,
                     std::uint64_t step,
                     RuleLifecycle next_lc,
                     RuleEvidenceKind next_kind,
                     std::uint8_t reason_code);
  void append_provenance(std::vector<BinaryExperienceId>& dst,
                         BinaryExperienceId eid) const;

  RuleDiscoveryConfig cfg_{};
  std::uint64_t next_rule_id_ = 1;
  std::vector<ObservedTriple> observed_triples_;
  std::map<PairKey, std::map<BinaryRelationTypeId, ObservedTriple>> pair_latest_obs_;
  std::map<BinaryRelationTypeId, std::size_t> rel_affirmed_counts_;
  std::set<PairKey> observed_pairs_;
  std::vector<DiscoveredCompositionRule> rules_;
  std::map<CompositionRuleKey, std::size_t> rule_index_;
  // Tracks online prediction outcomes separately so shift/revision persists across cycles.
  struct OnlineStats {
    std::size_t hits = 0;
    std::size_t misses = 0;
    double error_ema = 0.0;
    bool has_obs = false;
    std::uint64_t last_step = 0;
    std::vector<BinaryExperienceId> exp_ids;
  };
  std::map<CompositionRuleKey, OnlineStats> online_stats_;
  std::map<std::pair<BinaryRelationTypeId, BinaryRelationTypeId>, std::uint64_t> shift_epoch_step_;
};

}  // namespace redqueen::mkb
