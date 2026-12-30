#pragma once

#include "redqueen/math/tensor.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::engine {

struct SkillValidationRecord {
  std::uint64_t step = 0;
  std::string domain_id;
  bool success = false;
  double outcome_error = 0.0;
  std::string reason;
};

struct ProceduralSkill {
  std::size_t id = 0;
  math::Vector rel_goal_dir;     // goal - start observation delta
  math::Vector rel_subgoal;      // chosen_subgoal - start observation delta
  math::Vector first_action;     // initial action seed
  double expected_gain = 0.0;
  std::size_t usage_count = 0;

  // Stage 6.4.3 enriched procedural skill metadata
  std::string name;
  std::vector<std::string> preconditions;
  std::vector<std::string> required_context;
  std::vector<std::string> expected_intermediate_states;
  std::string expected_outcome;
  std::vector<std::string> constraints;
  std::vector<std::string> known_failure_conditions;
  double confidence = 0.65;
  std::string provenance = "direct_experience";
  std::string source_domain_id = "default";
  double required_budget = 0.25;
  std::size_t validation_successes = 0;
  std::size_t validation_failures = 0;
  double validation_ema = 0.65;
  std::vector<SkillValidationRecord> validation_history;
};

enum class SkillGateOutcome : std::uint8_t {
  Approve = 0,
  Adapt = 1,
  Defer = 2,
  Reject = 3,
  RequestMoreInformation = 4
};

struct SkillGateCheckSummary {
  bool preconditions_ok = true;
  bool context_match_ok = true;
  bool resources_ok = true;
  bool constraints_ok = true;
  bool validation_history_ok = true;
  bool uncertainty_and_transfer_ok = true;
  bool contradiction_ok = true;
  double goal_alignment_cosine = 1.0;
  double transfer_confidence = 1.0;
  std::string failure_detail;
};

struct SkillGateContext {
  math::Vector current_obs;
  math::Vector goal_obs;
  std::string domain_id = "default";
  std::vector<std::string> context_tags;
  std::vector<std::string> active_constraints;
  std::vector<std::string> observed_intermediate_states;
  double available_budget = 1.0;
  double epistemic_uncertainty = 0.0;
  double max_allowed_uncertainty = 0.72;
  double min_goal_alignment = 0.25;
  bool has_transfer_candidate = false;
  reasoning::TransferCandidate transfer_candidate{};
  // Phase 1.1.2: Explicit contradiction status propagation (independent of scalar uncertainty threshold)
  mkb::ContradictionStatus contradiction_status = mkb::ContradictionStatus::None;
  bool contradiction_relevant = true;
  double contradiction_severity = 0.0;
  std::string contradiction_detail;
};

struct SkillGateDecision {
  std::size_t skill_id = 0;
  std::string skill_name;
  SkillGateOutcome outcome = SkillGateOutcome::Defer;
  SkillGateCheckSummary checks{};
  bool executable = false;
  math::Vector adapted_rel_subgoal;
  math::Vector adapted_first_action;
  double score = 0.0;
  std::string reason;
};

SkillGateDecision evaluate_skill_gate(const ProceduralSkill& skill,
                                      const SkillGateContext& ctx);

void record_skill_validation_outcome(ProceduralSkill& skill,
                                     std::uint64_t step,
                                     const std::string& domain_id,
                                     bool success,
                                     double outcome_error,
                                     const std::string& reason);

const char* skill_gate_outcome_name(SkillGateOutcome o) noexcept;

}  // namespace redqueen::engine
