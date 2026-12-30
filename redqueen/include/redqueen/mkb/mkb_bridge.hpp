#pragma once

#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_decoders.hpp"

#include <cstdint>
#include <vector>

namespace redqueen::mkb {

// Unified MKB Boundary / Unknown Gate (Phase 1 P1.4).
// Produces one calibrated score combining distance, ambiguity, attribute conflict,
// and evidence uncertainty so reason_about(), deliberate_step(), and evaluate_skill_gate()
// share a single consistent epistemic decision boundary.
struct MkbGateEvaluation {
  bool matched = false;
  BinaryConceptId concept_id = kInvalidMkbId;
  EpistemicState state = EpistemicState::Unknown;
  double similarity = 0.0;
  double distance = 1.0;
  double entropy = 1.0;
  double conflict_penalty = 0.0;
  double unified_uncertainty = 1.0;
  bool should_abstain = true;
  bool requires_more_info = false;
  bool has_conflict = false;
  bool invalid_input = false;
  ContradictionStatus contradiction_status = ContradictionStatus::None;
  ContradictionSummary contradiction{};
};

struct MkbGateConfig {
  double known_min_cosine = 0.65;
  double ood_max_l2_rel = 1.80;
  double ambiguity_margin = 0.05;
  double abstain_uncertainty_threshold = 0.72;
  double conflict_penalty_weight = 0.35;
};

class MkbUncertaintyGate {
 public:
  explicit MkbUncertaintyGate(MkbGateConfig cfg = {}) noexcept : cfg_(cfg) {}

  MkbGateEvaluation evaluate_observation(const MkbConceptStore& store,
                                         const std::vector<double>& obs_query,
                                         std::uint32_t domain_code = 0,
                                         bool filter_domain = false) const;

  MkbGateEvaluation evaluate_concept_id(const MkbConceptStore& store,
                                        BinaryConceptId cid) const;

  const MkbGateConfig& config() const noexcept { return cfg_; }
  void set_config(const MkbGateConfig& cfg) noexcept { cfg_ = cfg; }

 private:
  MkbGateConfig cfg_;
};

// Phase 3 readiness interface: accepts pre-extracted perception feature vectors & uncertainty
// directly into MKB as binary experience/concept entries.
// NOTE: Vision, OCR, audio DSP, STT, and TTS frontends are NOT implemented in Phase 1.
struct PerceptionConceptInput {
  std::uint32_t modality_source_code = 0x9001U;  // e.g. vision/ocr/audio tag (interface only)
  std::uint32_t domain_code = 0;
  std::vector<double> feature_vector;
  std::vector<std::pair<BinaryAttributeId, std::pair<AttributeValue, Polarity>>> observed_attributes;
  double confidence = 0.7;
  double epistemic_uncertainty = 0.3;
  std::uint64_t step = 0;
};

}  // namespace redqueen::mkb
