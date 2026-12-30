#include "redqueen/mkb/mkb_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace redqueen::mkb {

namespace {
bool is_finite_obs(const std::vector<double>& v) noexcept {
  for (double x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

double safe_l2_norm(const std::vector<double>& v, std::size_t limit) noexcept {
  const std::size_t n = std::min(v.size(), limit);
  double m = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(v[i])) return std::numeric_limits<double>::quiet_NaN();
    m = std::max(m, std::fabs(v[i]));
  }
  if (m == 0.0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double q = v[i] / m;
    s += q * q;
  }
  const double out = m * std::sqrt(s);
  return std::isfinite(out) ? out : std::numeric_limits<double>::infinity();
}
}  // namespace

MkbGateEvaluation MkbUncertaintyGate::evaluate_observation(const MkbConceptStore& store,
                                                           const std::vector<double>& obs_query,
                                                           std::uint32_t domain_code,
                                                           bool filter_domain) const {
  MkbGateEvaluation out;
  if (obs_query.empty()) {
    out.state = EpistemicState::InsufficientInfo;
    out.contradiction_status = ContradictionStatus::InsufficientEvidence;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }
  if (!is_finite_obs(obs_query)) {
    out.state = EpistemicState::Unknown;
    out.invalid_input = true;
    out.contradiction_status = ContradictionStatus::InvalidEvidence;
    out.contradiction.status = ContradictionStatus::InvalidEvidence;
    out.contradiction.conflict_severity = 1.0;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }
  if (store.concepts().empty()) {
    out.state = EpistemicState::Unknown;
    out.contradiction_status = ContradictionStatus::InsufficientEvidence;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }

  const auto nn = store.find_nearest_concept(obs_query, cfg_.known_min_cosine, domain_code, filter_domain);
  if (!nn.found) {
    out.state = EpistemicState::OutOfDistribution;
    out.contradiction_status = ContradictionStatus::None;
    out.similarity = std::isfinite(nn.cosine) ? nn.cosine : 0.0;
    out.distance = std::isfinite(nn.l2_dist) ? nn.l2_dist : 1.0;
    out.entropy = 1.0;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }

  const ConceptRecord* rec = store.find_concept(nn.concept_id);
  if (!rec) {
    out.state = EpistemicState::Unknown;
    out.contradiction_status = ContradictionStatus::InvalidEvidence;
    out.invalid_input = true;
    return out;
  }

  out.matched = true;
  out.concept_id = nn.concept_id;
  out.similarity = nn.cosine;
  out.distance = nn.l2_dist;

  // Overflow-safe radial scale check to detect scaled OOD points sitting along a known direction.
  const double c_norm = safe_l2_norm(rec->obs_centroid, obs_query.size());
  const double rel_l2 = (std::isfinite(c_norm) && c_norm > 1e-12)
                            ? (nn.l2_dist / c_norm)
                            : nn.l2_dist;

  double store_unc = 0.5;
  const EpistemicState base_state = store.evaluate_epistemic_state(nn.concept_id, &store_unc);
  if (!std::isfinite(store_unc)) store_unc = 1.0;
  out.contradiction = store.evaluate_contradiction_status(nn.concept_id);
  out.contradiction_status = out.contradiction.status;
  out.has_conflict = is_blocking_contradiction(out.contradiction_status) ||
                     (base_state == EpistemicState::Contradictory);
  if (out.has_conflict) {
    out.conflict_penalty = cfg_.conflict_penalty_weight;
  } else if (out.contradiction_status == ContradictionStatus::Weak) {
    out.conflict_penalty = std::min(0.10, 0.30 * cfg_.conflict_penalty_weight);
  } else {
    out.conflict_penalty = 0.0;
  }

  // Binary entropy proxy from top-2 cosine margin & store epistemic uncertainty.
  const double margin_term = std::clamp(nn.margin / 0.25, 0.0, 1.0);
  out.entropy = std::clamp(1.0 - 0.5 * margin_term - 0.5 * (1.0 - store_unc), 0.0, 1.0);

  if (out.contradiction_status == ContradictionStatus::InvalidEvidence) {
    out.state = EpistemicState::Unknown;
    out.invalid_input = true;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }

  if (!std::isfinite(rel_l2) || rel_l2 > cfg_.ood_max_l2_rel) {
    out.state = EpistemicState::OutOfDistribution;
    const double excess = std::isfinite(rel_l2) ? std::min(1.0, rel_l2 - cfg_.ood_max_l2_rel) : 1.0;
    out.unified_uncertainty = std::clamp(0.78 + 0.20 * excess, 0.78, 1.0);
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }

  out.unified_uncertainty = std::clamp(
      0.40 * (1.0 - nn.cosine) + 0.35 * store_unc + 0.25 * out.entropy + out.conflict_penalty,
      0.0, 1.0);

  if (is_blocking_contradiction(out.contradiction_status)) {
    out.state = EpistemicState::Contradictory;
    out.should_abstain = true;
    out.requires_more_info = true;
  } else if (nn.ambiguous && nn.margin < cfg_.ambiguity_margin) {
    out.state = EpistemicState::Ambiguous;
    out.should_abstain = true;
    out.requires_more_info = true;
  } else if (out.unified_uncertainty > cfg_.abstain_uncertainty_threshold) {
    out.state = EpistemicState::WeakEvidence;
    out.should_abstain = true;
    out.requires_more_info = true;
  } else if (base_state == EpistemicState::InsufficientInfo) {
    out.state = EpistemicState::InsufficientInfo;
    out.should_abstain = true;
    out.requires_more_info = true;
  } else {
    out.state = EpistemicState::Known;
    out.should_abstain = false;
    out.requires_more_info = false;
  }
  return out;
}

MkbGateEvaluation MkbUncertaintyGate::evaluate_concept_id(const MkbConceptStore& store,
                                                          BinaryConceptId cid) const {
  MkbGateEvaluation out;
  const ConceptRecord* rec = store.find_concept(store.resolve_canonical_id(cid));
  if (!rec) {
    out.state = EpistemicState::Unknown;
    out.contradiction_status = ContradictionStatus::InvalidEvidence;
    out.invalid_input = true;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }
  out.matched = true;
  out.concept_id = rec->concept_id;
  out.similarity = 1.0;
  out.distance = 0.0;
  double unc = 0.5;
  out.state = store.evaluate_epistemic_state(rec->concept_id, &unc);
  if (!std::isfinite(unc)) unc = 1.0;
  out.contradiction = store.evaluate_contradiction_status(rec->concept_id);
  out.contradiction_status = out.contradiction.status;
  if (out.contradiction_status == ContradictionStatus::InvalidEvidence) {
    out.invalid_input = true;
    out.state = EpistemicState::Unknown;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }
  out.has_conflict = is_blocking_contradiction(out.contradiction_status) ||
                     (out.state == EpistemicState::Contradictory);
  if (out.has_conflict) {
    out.conflict_penalty = cfg_.conflict_penalty_weight;
  } else if (out.contradiction_status == ContradictionStatus::Weak) {
    out.conflict_penalty = std::min(0.10, 0.30 * cfg_.conflict_penalty_weight);
  }
  out.entropy = std::clamp(unc, 0.0, 1.0);
  out.unified_uncertainty = std::clamp(unc + out.conflict_penalty, 0.0, 1.0);
  out.should_abstain = is_blocking_contradiction(out.contradiction_status) ||
                       (out.state != EpistemicState::Known) ||
                       (out.unified_uncertainty > cfg_.abstain_uncertainty_threshold);
  out.requires_more_info = out.should_abstain;
  return out;
}

}  // namespace redqueen::mkb
