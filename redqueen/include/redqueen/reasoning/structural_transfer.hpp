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

enum class TransferDecision : std::uint8_t {
  Apply = 0,
  Adapt = 1,
  RejectNegativeTransfer = 2,
  DeferInsufficientStructuralMatch = 3
};

struct TransferCandidate {
  std::string source_schema_id;
  std::string target_domain_id;
  TransferMetrics metrics{};
  std::vector<RoleMappingEntry> role_mapping;
  math::Vector adapted_transform_delta;
  math::Vector adapted_subgoal_rel;
  std::vector<std::string> adapted_preconditions;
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
                                         bool enable_negative_transfer_guard = true) const;

  TransferCandidate find_best_transfer(const StructureGraph& target,
                                       const std::vector<std::string>& target_constraints = {},
                                       bool enable_negative_transfer_guard = true) const;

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
                                               const std::vector<int>& mapping);
  static math::Vector adapt_vector_by_mapping(const math::Vector& src_vec,
                                              const StructureGraph& a,
                                              const StructureGraph& b,
                                              const std::vector<int>& mapping);

  std::vector<StructureGraph> schemas_;
  std::unordered_map<std::string, DomainTransferRecord> pair_ledger_;
};

const char* transfer_decision_name(TransferDecision d) noexcept;

}  // namespace redqueen::reasoning
