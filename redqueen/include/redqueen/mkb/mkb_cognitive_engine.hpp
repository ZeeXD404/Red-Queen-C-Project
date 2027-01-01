#pragma once

#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_decoders.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::mkb {

// Phase 1.1.3: Unified concept view separating lexical surface form, binary identity,
// semantic numeric centroids, active versioned attributes, directed/inverse relations,
// provenance anchors, confidence, uncertainty, and contradiction status.
struct UnifiedMkbConceptView {
  bool found = false;
  BinaryConceptId concept_id = kInvalidMkbId;
  std::string lexical_form;  // Only populated when LexicalDecoder has an explicit binding
  std::uint64_t vsa_symbol_hash = 0;
  std::vector<double> obs_centroid;
  std::vector<double> latent_centroid;
  std::vector<double> expected_target;
  std::vector<ConceptAttributeBinding> active_attributes;
  std::vector<BinaryRelationRecord> outgoing_relations;
  std::vector<BinaryRelationRecord> incoming_relations;
  std::vector<std::uint64_t> dam_record_ids;
  std::vector<BinaryExperienceId> experience_ids;
  std::uint64_t activation_count = 0;
  double confidence = 0.0;
  double uncertainty = 1.0;
  EpistemicState epistemic_state = EpistemicState::Unknown;
  ContradictionSummary contradiction{};
};

struct MkbAttributeQueryResult {
  bool concept_found = false;
  BinaryConceptId concept_id = kInvalidMkbId;
  std::vector<ConceptAttributeBinding> matched_attributes;
  std::vector<BinaryAttributeId> missing_attribute_ids;
  bool has_conflict = false;
  ContradictionStatus contradiction_status = ContradictionStatus::None;
  double mean_confidence = 0.0;
  double epistemic_uncertainty = 1.0;
  EpistemicState epistemic_state = EpistemicState::Unknown;
};

struct MkbRelationQueryResult {
  bool concept_found = false;
  BinaryConceptId concept_id = kInvalidMkbId;
  std::vector<BinaryRelationRecord> outgoing;
  std::vector<BinaryRelationRecord> incoming;
  bool has_conflict = false;
  ContradictionStatus contradiction_status = ContradictionStatus::None;
  double epistemic_uncertainty = 1.0;
  std::vector<BinaryExperienceId> provenance_experience_ids;
};

struct MkbMultiHopStep {
  BinaryConceptId from_concept = kInvalidMkbId;
  BinaryRelationTypeId relation_type = kInvalidMkbId;
  BinaryConceptId to_concept = kInvalidMkbId;
  BinaryRelationId relation_id = kInvalidMkbId;
  double edge_confidence = 0.0;
  bool composed_step = false;
  bool conflicting_edge = false;
  Polarity polarity = Polarity::Affirmed;
  std::vector<BinaryExperienceId> experience_ids;
};

struct MkbMultiHopResult {
  bool path_found = false;
  bool cycle_detected = false;
  bool incomplete_path = false;
  bool conflict_detected = false;
  bool ambiguity_detected = false;
  bool uncertain_path = false;
  std::size_t hops_used = 0;
  std::size_t expansions_used = 0;
  std::size_t distractors_pruned = 0;
  double chain_confidence = 0.0;
  double epistemic_uncertainty = 1.0;
  BinaryConceptId start_concept = kInvalidMkbId;
  BinaryConceptId target_concept = kInvalidMkbId;
  BinaryConceptId competing_target_concept = kInvalidMkbId;
  BinaryRelationTypeId inferred_relation_type = kInvalidMkbId;
  EpistemicState epistemic_state = EpistemicState::InsufficientInfo;
  ContradictionStatus contradiction_status = ContradictionStatus::InsufficientEvidence;
  std::vector<MkbMultiHopStep> path;
  std::vector<BinaryConceptId> reached_concepts;
  std::vector<BinaryExperienceId> provenance_experience_ids;
};

// Explicit runtime trace of MKB -> Retrieval -> Reconstruction -> Reasoning ->
// Hypothesis Eval -> Deliberation -> Action/Conclusion -> Outcome Eval -> Learning Update.
struct MkbInformationFlowTrace {
  bool mkb_lookup_performed = false;
  BinaryConceptId concept_id = kInvalidMkbId;
  std::size_t attributes_retrieved = 0;
  std::size_t attributes_missing = 0;
  std::size_t relations_retrieved = 0;
  std::size_t multihop_paths_explored = 0;
  std::size_t multihop_hops_used = 0;
  bool multihop_path_found = false;
  bool multihop_cycle_detected = false;
  bool reconstruction_used = false;
  std::string reconstruction_source;  // "none" | "mkb_semantic_decode" | "substituted"
  bool reasoning_invoked = false;
  std::string reasoning_decision;
  ContradictionStatus contradiction_status = ContradictionStatus::None;
  bool hypothesis_eval_performed = false;
  double hypothesis_confidence = 0.0;
  bool deliberation_influenced = false;
  std::string deliberation_action_source;
  bool outcome_evaluated = false;
  double outcome_mse = 0.0;
  bool learning_update_performed = false;
  std::size_t learning_deltas = 0;
};

// Pure binary cognitive retrieval & multi-hop inference engine operating directly on MkbConceptStore.
class MkbCognitiveEngine {
 public:
  static UnifiedMkbConceptView build_unified_view(const MkbConceptStore& store,
                                                  const LexicalDecoder* lexical,
                                                  BinaryConceptId cid);

  static MkbAttributeQueryResult query_attributes(
      const MkbConceptStore& store,
      BinaryConceptId cid,
      const std::vector<BinaryAttributeId>& filter_attr_ids = {});

  static MkbRelationQueryResult query_relations(
      const MkbConceptStore& store,
      BinaryConceptId cid,
      BinaryRelationTypeId filter_rel_type = kInvalidMkbId,
      bool include_incoming = true);

  // Directed multi-hop traversal with transitivity, registered composition rules,
  // cycle detection, distractor pruning, contradiction detection, and uncertainty propagation.
  static MkbMultiHopResult reason_multihop(
      const MkbConceptStore& store,
      BinaryConceptId start_concept,
      BinaryConceptId goal_concept = kInvalidMkbId,
      BinaryRelationTypeId target_rel_type = kInvalidMkbId,
      std::size_t max_depth = 3,
      std::size_t max_expansions = 64,
      double min_edge_confidence = 0.25);

  // Online experiential attribute/relation update without silently wiping prior facts.
  static LearningUpdateSummary apply_online_update(
      MkbConceptStore& store,
      BinaryConceptId cid,
      std::uint64_t step,
      std::uint32_t source_code,
      const std::vector<double>& obs_vec,
      const std::vector<double>& target_vec,
      const std::vector<std::pair<BinaryAttributeId, std::pair<AttributeValue, Polarity>>>& attrs,
      const std::vector<std::tuple<BinaryRelationTypeId, BinaryConceptId, Polarity>>& rels,
      double confidence = 0.85,
      double evidence_weight = 1.0);
};

}  // namespace redqueen::mkb
