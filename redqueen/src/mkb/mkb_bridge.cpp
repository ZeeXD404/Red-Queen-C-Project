#include "redqueen/mkb/mkb_bridge.hpp"

#include <algorithm>
#include <cmath>

namespace redqueen::mkb {

MkbGateEvaluation MkbUncertaintyGate::evaluate_observation(const MkbConceptStore& store,
                                                           const std::vector<double>& obs_query,
                                                           std::uint32_t domain_code,
                                                           bool filter_domain) const {
  MkbGateEvaluation out;
  if (obs_query.empty() || store.concepts().empty()) {
    out.state = EpistemicState::Unknown;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }

  const auto nn = store.find_nearest_concept(obs_query, cfg_.known_min_cosine, domain_code, filter_domain);
  if (!nn.found) {
    out.state = EpistemicState::OutOfDistribution;
    out.similarity = nn.cosine;
    out.distance = nn.l2_dist;
    out.entropy = 1.0;
    out.unified_uncertainty = 1.0;
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }

  const ConceptRecord* rec = store.find_concept(nn.concept_id);
  if (!rec) {
    out.state = EpistemicState::Unknown;
    return out;
  }

  out.matched = true;
  out.concept_id = nn.concept_id;
  out.similarity = nn.cosine;
  out.distance = nn.l2_dist;

  // Radial scale check to detect scaled OOD points sitting along a known direction.
  double q_norm = 0.0, c_norm = 0.0;
  for (std::size_t i = 0; i < obs_query.size(); ++i) {
    q_norm += obs_query[i] * obs_query[i];
    if (i < rec->obs_centroid.size()) c_norm += rec->obs_centroid[i] * rec->obs_centroid[i];
  }
  q_norm = std::sqrt(q_norm);
  c_norm = std::sqrt(c_norm);
  const double rel_l2 = (c_norm > 1e-6) ? (nn.l2_dist / c_norm) : nn.l2_dist;

  double store_unc = 0.5;
  const EpistemicState base_state = store.evaluate_epistemic_state(nn.concept_id, &store_unc);
  out.has_conflict = (base_state == EpistemicState::Contradictory);
  out.conflict_penalty = out.has_conflict ? cfg_.conflict_penalty_weight : 0.0;

  // Binary entropy proxy from top-2 cosine margin & store epistemic uncertainty.
  const double margin_term = std::clamp(nn.margin / 0.25, 0.0, 1.0);
  out.entropy = std::clamp(1.0 - 0.5 * margin_term - 0.5 * (1.0 - store_unc), 0.0, 1.0);

  if (rel_l2 > cfg_.ood_max_l2_rel) {
    out.state = EpistemicState::OutOfDistribution;
    out.unified_uncertainty = std::clamp(0.78 + 0.20 * std::min(1.0, rel_l2 - cfg_.ood_max_l2_rel), 0.78, 1.0);
    out.should_abstain = true;
    out.requires_more_info = true;
    return out;
  }

  out.unified_uncertainty = std::clamp(
      0.40 * (1.0 - nn.cosine) + 0.35 * store_unc + 0.25 * out.entropy + out.conflict_penalty,
      0.0, 1.0);

  if (out.has_conflict) {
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
  out.has_conflict = (out.state == EpistemicState::Contradictory);
  out.conflict_penalty = out.has_conflict ? cfg_.conflict_penalty_weight : 0.0;
  out.entropy = unc;
  out.unified_uncertainty = std::clamp(unc + out.conflict_penalty, 0.0, 1.0);
  out.should_abstain = (out.state != EpistemicState::Known) ||
                       (out.unified_uncertainty > cfg_.abstain_uncertainty_threshold);
  out.requires_more_info = out.should_abstain;
  return out;
}

}  // namespace redqueen::mkb
