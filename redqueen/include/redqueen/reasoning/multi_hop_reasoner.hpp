#pragma once

#include "redqueen/math/tensor.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace redqueen::reasoning {

enum class MultiHopSearchMode : std::uint8_t {
  BeamSearch = 0,
  GreedySearch = 1,
  RelationRetrievalOnly = 2,
  NoSearchBaseline = 3
};

struct RelationCompositionRule {
  std::string second_relation;
  std::string composed_relation;
  double confidence_decay = 0.92;
  bool preserves_causal_order = true;
};

struct RelationTypeSchema {
  std::string relation_name;
  std::string subject_type = "*";
  std::string object_type = "*";
  bool is_transitive = false;
  bool is_symmetric = false;
  bool is_antisymmetric = true;
  bool is_reflexive = false;
  std::vector<std::string> incompatible_relations;
  std::vector<RelationCompositionRule> compositions;
  std::vector<std::string> precondition_tags;
  std::vector<std::string> effect_tags;
};

struct TypedKnowledgeEdge {
  std::uint64_t edge_id = 0;
  std::string subject;
  std::string subject_type = "*";
  std::string relation;
  std::string object;
  std::string object_type = "*";
  double confidence = 1.0;
  double evidence_weight = 1.0;
  std::string source_id = "kb";
  std::uint64_t experience_id = 0;
  std::string provenance = "direct";
  bool has_conflict = false;
  bool resolved = true;
  bool active = true;
  std::vector<std::string> preconditions;
  std::vector<std::string> effects;
  math::Vector vsa_vector;
};

struct MultiHopAblationFlags {
  bool enable_type_checks = true;
  bool enable_transitivity_checks = true;
  bool enable_intermediate_state_tracking = true;
  bool enable_cycle_dedup = true;
  bool enable_contradiction_checks = true;
  bool enable_confidence_propagation = true;
};

struct MultiHopQuery {
  std::string start_node;
  std::string start_type = "*";
  std::string target_goal;
  std::string target_relation;
  std::vector<std::string> initial_state_tags;
  std::vector<std::string> active_constraints;
  MultiHopSearchMode mode = MultiHopSearchMode::BeamSearch;
  std::size_t beam_width = 5;
  std::size_t max_depth = 5;
  std::size_t max_expansions = 48;
  double ambiguity_margin = 0.10;
  double min_confidence_threshold = 0.30;
  MultiHopAblationFlags ablation{};
};

struct HopStepRecord {
  std::size_t hop_index = 0;
  std::uint64_t edge_id = 0;
  std::string subject;
  std::string subject_type;
  std::string relation;
  std::string composed_relation_so_far;
  std::string object;
  std::string object_type;
  double edge_confidence = 1.0;
  double cumulative_confidence = 1.0;
  double vsa_alignment = 0.0;
  std::string source_id;
  std::uint64_t experience_id = 0;
  std::string provenance;
  bool has_conflict = false;
  std::vector<std::string> intermediate_state_tags;
};

struct MultiHopCandidatePath {
  std::vector<std::string> nodes;
  std::vector<std::string> node_types;
  std::vector<std::string> relations;
  std::vector<HopStepRecord> hops;
  std::vector<std::string> current_state_tags;
  std::string composed_relation;
  math::Vector vsa_state_vec;
  double raw_confidence = 1.0;
  double score = 1.0;
  bool has_conflict = false;
  bool hit_cycle = false;
  bool pruned = false;
  bool reached_goal = false;
  std::string prune_reason;
};

struct MultiHopResult {
  AbstentionDecision decision = AbstentionDecision::InsufficientEvidence;
  bool found = false;
  bool abstained = true;
  bool ambiguity_detected = false;
  bool contradiction_detected = false;
  bool cycle_detected = false;
  bool budget_exhausted = false;

  std::string conclusion_node;
  std::string conclusion_type;
  std::string composed_relation;
  double calibrated_confidence = 0.0;
  double runner_up_confidence = 0.0;
  double confidence_margin = 0.0;

  std::size_t hops_used = 0;
  std::size_t nodes_expanded = 0;
  std::size_t branches_pruned = 0;
  std::size_t cycles_rejected = 0;
  std::size_t duplicates_pruned = 0;
  std::size_t invalid_transitivity_rejected = 0;
  std::size_t type_mismatch_rejected = 0;
  std::size_t precondition_rejected = 0;
  std::size_t contradictions_found = 0;

  std::vector<std::string> final_intermediate_state_tags;
  std::vector<std::string> provenance_chain;
  std::vector<std::uint64_t> supporting_edge_ids;
  std::vector<std::string> rejection_reasons;
  std::vector<MultiHopCandidatePath> explored_paths;
  MultiHopCandidatePath best_path;
  std::string rationale;
};

class MultiHopReasoner {
 public:
  MultiHopReasoner();

  void register_default_schemas();
  void register_relation_schema(const RelationTypeSchema& schema);
  const RelationTypeSchema* find_schema(const std::string& relation) const noexcept;

  std::uint64_t add_edge(TypedKnowledgeEdge edge, VsaReasoningEngine* vsa_opt = nullptr);
  bool update_edge_confidence(std::uint64_t edge_id, double new_conf, bool resolved = true);
  void clear_edges();

  const std::vector<TypedKnowledgeEdge>& edges() const noexcept { return edges_; }

  MultiHopResult query(const MultiHopQuery& q,
                       const std::vector<TypedKnowledgeEdge>& transient_edges = {},
                       VsaReasoningEngine* vsa_opt = nullptr) const;

 private:
  bool types_compatible(const std::string& actual, const std::string& expected) const noexcept;
  bool check_composition(const std::string& prev_rel,
                         const std::string& next_rel,
                         std::string& out_composed,
                         double& out_decay,
                         std::string& out_reason) const;
  bool relations_incompatible(const std::string& rel_a,
                              const std::string& rel_b) const noexcept;
  static std::string canonical_state_key(const std::string& node,
                                         const std::string& composed_rel,
                                         const std::vector<std::string>& state_tags);

  std::unordered_map<std::string, RelationTypeSchema> schemas_;
  std::vector<TypedKnowledgeEdge> edges_;
  std::uint64_t next_edge_id_ = 1;
};

}  // namespace redqueen::reasoning
