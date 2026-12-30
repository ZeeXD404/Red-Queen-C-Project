#include "redqueen/engine/procedural_gating.hpp"

#include <algorithm>
#include <cmath>

namespace redqueen::engine {

namespace {

bool has_tag(const std::vector<std::string>& tags, const std::string& needle) {
  return std::find(tags.begin(), tags.end(), needle) != tags.end();
}

double vec_cos(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na <= 1e-12 || nb <= 1e-12) return 0.0;
  return std::clamp(dot / (std::sqrt(na) * std::sqrt(nb)), -1.0, 1.0);
}

}  // namespace

const char* skill_gate_outcome_name(SkillGateOutcome o) noexcept {
  switch (o) {
    case SkillGateOutcome::Approve:
      return "Approve";
    case SkillGateOutcome::Adapt:
      return "Adapt";
    case SkillGateOutcome::Defer:
      return "Defer";
    case SkillGateOutcome::Reject:
      return "Reject";
    case SkillGateOutcome::RequestMoreInformation:
      return "RequestMoreInformation";
  }
  return "Unknown";
}

SkillGateDecision evaluate_skill_gate(const ProceduralSkill& skill,
                                      const SkillGateContext& ctx) {
  SkillGateDecision dec;
  dec.skill_id = skill.id;
  dec.skill_name = skill.name.empty() ? ("skill_" + std::to_string(skill.id)) : skill.name;
  dec.adapted_rel_subgoal = skill.rel_subgoal;
  dec.adapted_first_action = skill.first_action;

  // 1. Preconditions check
  std::vector<std::string> missing_pre;
  for (const auto& pre : skill.preconditions) {
    if (!has_tag(ctx.context_tags, pre) && !has_tag(ctx.observed_intermediate_states, pre)) {
      missing_pre.push_back(pre);
    }
  }
  if (!missing_pre.empty()) {
    dec.checks.preconditions_ok = false;
    dec.checks.failure_detail = "missing_precondition:" + missing_pre.front();
  }

  // 2. Context match check (required_context tags + goal delta cosine alignment)
  for (const auto& rc : skill.required_context) {
    if (!has_tag(ctx.context_tags, rc)) {
      dec.checks.context_match_ok = false;
      if (dec.checks.failure_detail.empty()) {
        dec.checks.failure_detail = "missing_required_context:" + rc;
      }
      break;
    }
  }
  double goal_align = 1.0;
  if (!ctx.goal_obs.empty() && ctx.current_obs.size() == ctx.goal_obs.size() &&
      skill.rel_goal_dir.size() == ctx.goal_obs.size()) {
    math::Vector cur_delta(ctx.goal_obs.size(), 0.0);
    for (std::size_t i = 0; i < cur_delta.size(); ++i) {
      cur_delta[i] = ctx.goal_obs[i] - ctx.current_obs[i];
    }
    goal_align = vec_cos(skill.rel_goal_dir, cur_delta);
    dec.checks.goal_alignment_cosine = goal_align;
    if (goal_align < ctx.min_goal_alignment) {
      dec.checks.context_match_ok = false;
      if (dec.checks.failure_detail.empty()) {
        dec.checks.failure_detail = "goal_direction_mismatch";
      }
    }
  }

  // 3. Resources / budget check
  if (ctx.available_budget + 1e-12 < skill.required_budget) {
    dec.checks.resources_ok = false;
    if (dec.checks.failure_detail.empty()) {
      dec.checks.failure_detail = "insufficient_budget";
    }
  }

  // 4. Constraints & known failure conditions check
  for (const auto& kf : skill.known_failure_conditions) {
    if (has_tag(ctx.context_tags, kf) || has_tag(ctx.active_constraints, kf)) {
      dec.checks.constraints_ok = false;
      dec.checks.failure_detail = "known_failure_condition:" + kf;
      break;
    }
  }
  if (dec.checks.constraints_ok) {
    for (const auto& sc : skill.constraints) {
      if (has_tag(ctx.active_constraints, "violates:" + sc) ||
          has_tag(ctx.context_tags, "violates:" + sc)) {
        dec.checks.constraints_ok = false;
        dec.checks.failure_detail = "skill_constraint_violated:" + sc;
        break;
      }
    }
    for (const auto& ac : ctx.active_constraints) {
      if (has_tag(skill.known_failure_conditions, "triggers:" + ac) ||
          ac == ("forbid_skill:" + dec.skill_name)) {
        dec.checks.constraints_ok = false;
        dec.checks.failure_detail = "active_constraint_forbids_skill:" + ac;
        break;
      }
    }
  }

  // 5. Validation history check
  const std::size_t total_val = skill.validation_successes + skill.validation_failures;
  if ((total_val >= 2 && skill.validation_ema < 0.35) ||
      (skill.validation_failures >= 2 && skill.validation_failures > skill.validation_successes * 2)) {
    dec.checks.validation_history_ok = false;
    if (dec.checks.failure_detail.empty()) {
      dec.checks.failure_detail = "poor_validation_history";
    }
  }

  // 6. Epistemic uncertainty & structural transfer compatibility check
  const bool cross_domain =
      !skill.source_domain_id.empty() && !ctx.domain_id.empty() &&
      skill.source_domain_id != ctx.domain_id;
  bool transfer_adapt_needed = false;
  if (ctx.epistemic_uncertainty > ctx.max_allowed_uncertainty) {
    dec.checks.uncertainty_and_transfer_ok = false;
    if (dec.checks.failure_detail.empty()) {
      dec.checks.failure_detail = "high_epistemic_uncertainty";
    }
  } else if (cross_domain) {
    if (!ctx.has_transfer_candidate) {
      dec.checks.uncertainty_and_transfer_ok = false;
      if (dec.checks.failure_detail.empty()) {
        dec.checks.failure_detail = "cross_domain_missing_structural_transfer_validation";
      }
    } else {
      dec.checks.transfer_confidence = ctx.transfer_candidate.confidence;
      if (ctx.transfer_candidate.decision == reasoning::TransferDecision::RejectNegativeTransfer) {
        dec.checks.constraints_ok = false;  // Hard negative-transfer block
        dec.checks.uncertainty_and_transfer_ok = false;
        dec.checks.failure_detail = "rejected_by_negative_transfer_guard";
      } else if (ctx.transfer_candidate.decision ==
                 reasoning::TransferDecision::DeferInsufficientStructuralMatch) {
        dec.checks.uncertainty_and_transfer_ok = false;
        dec.checks.failure_detail = "insufficient_structural_transfer_match";
      } else {
        if (!ctx.transfer_candidate.missing_source_roles.empty()) {
          dec.checks.uncertainty_and_transfer_ok = false;
          dec.checks.failure_detail = "incomplete_transfer_evidence_missing_role";
        } else if (!ctx.goal_obs.empty() && ctx.current_obs.size() == ctx.goal_obs.size() &&
                   !ctx.transfer_candidate.adapted_subgoal_rel.empty()) {
          math::Vector cur_delta(ctx.goal_obs.size(), 0.0);
          double delta_norm_sq = 0.0;
          for (std::size_t i = 0; i < cur_delta.size(); ++i) {
            cur_delta[i] = ctx.goal_obs[i] - ctx.current_obs[i];
            delta_norm_sq += cur_delta[i] * cur_delta[i];
          }
          double sub_norm_sq = 0.0;
          const std::size_t n_dir =
              std::min(ctx.transfer_candidate.adapted_subgoal_rel.size(), cur_delta.size());
          for (std::size_t i = 0; i < n_dir; ++i) {
            sub_norm_sq += ctx.transfer_candidate.adapted_subgoal_rel[i] *
                           ctx.transfer_candidate.adapted_subgoal_rel[i];
          }
          if (delta_norm_sq > 1e-9 && sub_norm_sq > 1e-9) {
            const double sub_align = vec_cos(ctx.transfer_candidate.adapted_subgoal_rel, cur_delta);
            if (sub_align < 0.0) {
              dec.checks.constraints_ok = false;
              dec.checks.uncertainty_and_transfer_ok = false;
              dec.checks.failure_detail = "transfer_subgoal_direction_reversed";
            } else if (sub_align < ctx.min_goal_alignment) {
              dec.checks.uncertainty_and_transfer_ok = false;
              dec.checks.failure_detail = "transfer_subgoal_direction_incompatible";
            }
          }
        }
        if (dec.checks.constraints_ok && dec.checks.uncertainty_and_transfer_ok &&
            ctx.transfer_candidate.decision == reasoning::TransferDecision::Adapt) {
          transfer_adapt_needed = true;
          if (!ctx.transfer_candidate.adapted_subgoal_rel.empty() &&
              ctx.transfer_candidate.adapted_subgoal_rel.size() == dec.adapted_rel_subgoal.size()) {
            dec.adapted_rel_subgoal = ctx.transfer_candidate.adapted_subgoal_rel;
          }
        }
      }
    }
  }

  // 7. Explicit Contradiction Safety Check (Phase 1.1.2)
  // Direct, MultiSource, Unresolved, and InvalidEvidence contradictions NEVER slip through
  // just because scalar epistemic_uncertainty < max_allowed_uncertainty.
  // Weak contradiction adds caution without auto-hard-blocking.
  // InsufficientEvidence is kept distinct from contradiction.
  bool weak_contradiction_caution = false;
  if (ctx.contradiction_relevant) {
    if (mkb::is_blocking_contradiction(ctx.contradiction_status)) {
      dec.checks.contradiction_ok = false;
      dec.checks.uncertainty_and_transfer_ok = false;
      if (dec.checks.failure_detail.empty()) {
        dec.checks.failure_detail =
            ctx.contradiction_detail.empty()
                ? (std::string("contradiction_blocked:") +
                   mkb::contradiction_status_name(ctx.contradiction_status))
                : ctx.contradiction_detail;
      }
    } else if (ctx.contradiction_status == mkb::ContradictionStatus::Weak) {
      weak_contradiction_caution = true;
    }
  }

  // Decision Arbitration (strict safety-first order)
  if (!dec.checks.constraints_ok || !dec.checks.validation_history_ok) {
    dec.outcome = SkillGateOutcome::Reject;
    dec.executable = false;
    dec.reason = dec.checks.failure_detail;
    dec.score = 0.0;
    return dec;
  }

  if (!dec.checks.contradiction_ok) {
    dec.outcome = (ctx.contradiction_status == mkb::ContradictionStatus::Unresolved)
                      ? SkillGateOutcome::Defer
                      : SkillGateOutcome::RequestMoreInformation;
    dec.executable = false;
    dec.reason = dec.checks.failure_detail;
    dec.score = 0.05 * skill.validation_ema;
    return dec;
  }

  if (ctx.epistemic_uncertainty > ctx.max_allowed_uncertainty ||
      (!dec.checks.preconditions_ok && !has_tag(ctx.context_tags, "preconditions_verified"))) {
    // Distinguish whether more information can verify preconditions/uncertainty vs plain defer.
    if (ctx.epistemic_uncertainty > ctx.max_allowed_uncertainty ||
        (!skill.required_context.empty() && !dec.checks.context_match_ok)) {
      dec.outcome = SkillGateOutcome::RequestMoreInformation;
    } else {
      dec.outcome = SkillGateOutcome::Defer;
    }
    dec.executable = false;
    dec.reason = dec.checks.failure_detail.empty() ? "gate_request_info_or_defer"
                                                   : dec.checks.failure_detail;
    dec.score = 0.1 * skill.validation_ema;
    return dec;
  }

  if (!dec.checks.resources_ok || !dec.checks.uncertainty_and_transfer_ok ||
      (!dec.checks.context_match_ok && goal_align < 0.0)) {
    dec.outcome = SkillGateOutcome::Defer;
    dec.executable = false;
    dec.reason = dec.checks.failure_detail;
    dec.score = 0.15 * skill.validation_ema;
    return dec;
  }

  const double caution_scale = weak_contradiction_caution ? 0.85 : 1.0;

  if (transfer_adapt_needed ||
      (dec.checks.preconditions_ok && !dec.checks.context_match_ok && goal_align >= ctx.min_goal_alignment)) {
    dec.outcome = SkillGateOutcome::Adapt;
    dec.executable = true;
    if (!ctx.goal_obs.empty() && ctx.current_obs.size() == ctx.goal_obs.size() &&
        dec.adapted_rel_subgoal.size() == ctx.goal_obs.size() &&
        ctx.transfer_candidate.adapted_subgoal_rel.empty()) {
      // Gently blend subgoal delta toward current goal direction when adapting within tolerance.
      for (std::size_t i = 0; i < dec.adapted_rel_subgoal.size(); ++i) {
        dec.adapted_rel_subgoal[i] =
            0.70 * dec.adapted_rel_subgoal[i] + 0.30 * (ctx.goal_obs[i] - ctx.current_obs[i]);
      }
    }
    dec.reason = weak_contradiction_caution
                     ? "adapted_with_weak_contradiction_caution"
                     : (transfer_adapt_needed ? "adapted_via_structural_transfer" : "adapted_to_context");
    dec.score = std::clamp(
        skill.confidence * skill.validation_ema * std::max(0.2, goal_align) *
            dec.checks.transfer_confidence * caution_scale,
        0.0, 1.0);
    return dec;
  }

  dec.outcome = SkillGateOutcome::Approve;
  dec.executable = true;
  dec.reason = weak_contradiction_caution
                   ? "approved_with_weak_contradiction_caution"
                   : "all_six_skill_gate_checks_passed";
  dec.score = std::clamp(
      skill.confidence * skill.validation_ema * std::max(0.3, goal_align) * caution_scale,
      0.0, 1.0);
  return dec;
}

void record_skill_validation_outcome(ProceduralSkill& skill,
                                     std::uint64_t step,
                                     const std::string& domain_id,
                                     bool success,
                                     double outcome_error,
                                     const std::string& reason) {
  if (success) {
    ++skill.validation_successes;
  } else {
    ++skill.validation_failures;
  }
  const double target_score =
      success ? std::clamp(std::exp(-1.5 * std::max(0.0, outcome_error)), 0.55, 1.0) : 0.05;
  skill.validation_ema = 0.72 * skill.validation_ema + 0.28 * target_score;
  skill.confidence = std::clamp(0.75 * skill.confidence + 0.25 * target_score, 0.05, 0.99);

  if (skill.validation_history.size() >= 24) {
    skill.validation_history.erase(skill.validation_history.begin());
  }
  skill.validation_history.push_back({step, domain_id, success, outcome_error, reason});
}

}  // namespace redqueen::engine
