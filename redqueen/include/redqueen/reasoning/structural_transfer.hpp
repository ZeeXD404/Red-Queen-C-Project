#pragma once

#include "redqueen/math/tensor.hpp"
#include "redqueen/reasoning/multi_hop_reasoner.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace redqueen::reasoning {

struct StructureNode {
  std::string name;
  std::string role;
  std::string semantic_type = "*";
  math::Vector feature_sig;
  bool is_goal_role = false;
  bool is_hazard_role = false;
  bool is_switch_role = false;
  std::vector<std::string> constraint_tags;
};

struct StructureEdge {
  std::size_t src_idx = 0;
  std::size_t dst_idx = 0;
  std::string relation;
  double weight = 1.0;
  double causal_sign = 1.0;  // +1 enabling/positive causal effect, -1 inhibiting/hazard
  bool is_causal = true;
  std::string precondition_tag;
  std::string effect_tag;
};

struct StructureGraph {
  std::string schema_id;
  std::string domain_id = "default";
  std::vector<StructureNode> nodes;
  std::vector<StructureEdge> edges;
  std::vector<std::string> preconditions;
  std::vector<std::string> invariants;
  // Optional explicit role names aligned 1:1 with transform_delta / subgoal_rel_delta coordinates.
  // When empty and vec.size() == nodes.size(), coordinate roles are taken directly from nodes[i].
  std::vector<std::string> coordinate_roles;
  math::Vector transform_delta;
  math::Vector subgoal_rel_delta;
  std::string provenance = "experienced";
  std::size_t validation_successes = 0;
  std::size_t validation_failures = 0;
  double reliability_ema = 0.70;
};

struct TransferMetrics {
  double surface_similarity = 0.0;
  double structural_similarity = 0.0;
  double functional_equivalence = 0.0;
  double causal_equivalence = 0.0;
};

struct RoleMappingEntry {
  std::size_t src_idx = 0;
  std::size_t tgt_idx = 0;
  std::string src_role;
  std::string tgt_role;
  double compatibility = 0.0;
};

struct VectorCoordinateProvenance {
  std::size_t src_dim = 0;
  std::size_t tgt_dim = 0;
  std::string src_role;
  std::string tgt_role;
  double value_in = 0.0;
  double value_out = 0.0;
  std::string status;  // "mapped" | "unmapped_source" | "additional_target_zero_filled" | "unsupported_source_dim" | "ablation_identity"
};

struct VectorMappingResult {
  math::Vector mapped_vector;
  std::vector<VectorCoordinateProvenance> provenance;
  std::vector<std::string> missing_source_roles;
  std::vector<std::string> additional_target_roles;
  std::vector<std::size_t> unsupported_dimensions;
  std::string mapping_mode = "none";  // "exact_node_bijection" | "explicit_coordinate_roles" | "partial_node_subspace" | "ablation_identity" | "empty"
  bool role_mapping_applied = false;
  bool dimension_mismatch = false;
  bool missing_nonzero_source_mass = false;
  bool was_scalar_rescaled = false;
  bool safe_transfer = true;
  bool requires_more_info = false;
  std::string error;
};

enum class TransferDecision : std::uint8_t {
  Apply = 0,
  Adapt = 1,
  RejectNegativeTransfer = 2,
  DeferInsufficientStructuralMatch = 3
};

struct TransferCandidate {
  std::string source_schema_id;
  std::string target_domain_id;
  std::string source_provenance;
  TransferMetrics metrics{};
  std::vector<RoleMappingEntry> role_mapping;
  math::Vector adapted_transform_delta;
  math::Vector adapted_subgoal_rel;
  VectorMappingResult transform_mapping;
  VectorMappingResult subgoal_mapping;
  std::vector<std::string> adapted_preconditions;
  std::vector<std::string> missing_source_roles;
  std::vector<std::string> additional_target_roles;
  std::vector<std::size_t> unsupported_dimensions;
  bool role_mapping_applied = false;
  bool dimension_mismatch = false;
  bool was_scalar_rescaled = false;
  bool requires_more_info = false;
  double negative_transfer_risk = 0.0;
  std::vector<std::string> negative_transfer_reasons;
  TransferDecision decision = TransferDecision::DeferInsufficientStructuralMatch;
  bool validation_passed = false;
  double confidence = 0.0;
  std::string validation_error;
  std::string notes;
};

struct DomainTransferRecord {
  std::size_t attempts = 0;
  std::size_t successes = 0;
  std::size_t failures = 0;
  double reliability_ema = 0.65;
};

class StructuralAdapter {
 public:
  void register_schema(StructureGraph schema);
  void clear();

  const std::vector<StructureGraph>& schemas() const noexcept { return schemas_; }

  static StructureGraph extract_from_typed_edges(const std::string& schema_id,
                                                 const std::string& domain_id,
                                                 const std::vector<TypedKnowledgeEdge>& edges,
                                                 const math::Vector& transform_delta = {},
                                                 const math::Vector& subgoal_rel_delta = {});

  TransferCandidate align_and_evaluate(const StructureGraph& source,
                                         const StructureGraph& target,
                                         const std::vector<std::string>& target_constraints = {},
                                         bool enable_negative_transfer_guard = true,
                                         bool enable_role_mapping = true) const;

  TransferCandidate find_best_transfer(const StructureGraph& target,
                                       const std::vector<std::string>& target_constraints = {},
                                       bool enable_negative_transfer_guard = true,
                                       bool enable_role_mapping = true) const;

  static VectorMappingResult map_vector_with_provenance(const math::Vector& src_vec,
                                                        const StructureGraph& source,
                                                        const StructureGraph& target,
                                                        const std::vector<int>& mapping,
                                                        bool enable_role_mapping = true);

  static bool validate_candidate(const TransferCandidate& cand,
                                 double min_structural_sim = 0.50,
                                 double min_causal_equiv = 0.48,
                                 std::string* out_error = nullptr);

  void record_transfer_outcome(const std::string& source_schema_id,
                               const std::string& target_domain_id,
                               double prediction_error,
                               bool success);

  DomainTransferRecord get_pair_record(const std::string& source_schema_id,
                                       const std::string& target_domain_id) const;

 private:
  static double compute_surface_similarity(const StructureGraph& a,
                                           const StructureGraph& b);
  static double compute_functional_equivalence(const StructureGraph& a,
                                               const StructureGraph& b,
                                               const std::vector<int>& mapping,
                                               bool enable_role_mapping = true);
  static math::Vector adapt_vector_by_mapping(const math::Vector& src_vec,
                                              const StructureGraph& a,
                                              const StructureGraph& b,
                                              const std::vector<int>& mapping,
                                              bool enable_role_mapping = true);

  std::vector<StructureGraph> schemas_;
  std::unordered_map<std::string, DomainTransferRecord> pair_ledger_;
};

const char* transfer_decision_name(TransferDecision d) noexcept;

}  // namespace redqueen::reasoning
