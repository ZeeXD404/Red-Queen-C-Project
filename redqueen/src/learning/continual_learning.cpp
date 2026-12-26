#include "redqueen/learning/continual_learning.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace redqueen::learning {

namespace {

bool is_vec_valid(const math::Vector& v, bool require_nonempty) noexcept {
  if (require_nonempty && v.empty()) {
    return false;
  }
  return v.empty() || v.is_finite();
}

double sq_dist_scaled(const math::Vector& a, const math::Vector& b) noexcept {
  if (a.size() != b.size() || a.empty()) {
    return 1.0;
  }
  double sq = 0.0;
  double na = 0.0;
  double nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    sq += d * d;
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const double denom = 1.0 + 0.5 * (na + nb);
  return sq / denom;
}

}  // namespace

std::size_t ExperienceRecord::estimated_bytes() const noexcept {
  return sizeof(ExperienceRecord) +
         (observation.size() + target.size() + action.size() + context_signature.size() +
          prev_observation.size() + next_observation.size()) *
             sizeof(double) +
         provenance.capacity();
}

math::Vector build_autonomous_context_signature(const math::Vector& obs,
                                                std::size_t concept_id,
                                                bool has_concept) {
  // Compact scale-aware & unit-direction signature [unit_obs..., log_scale, concept_phase]
  const std::size_t od = obs.size();
  math::Vector sig(od + 2, 0.0);
  if (od == 0 || !obs.is_finite()) {
    return sig;
  }
  const double n = math::l2_norm(obs.span());
  if (n > 1e-12) {
    const double inv = 1.0 / n;
    for (std::size_t i = 0; i < od; ++i) {
      sig[i] = obs[i] * inv;
    }
  }
  sig[od] = std::tanh(0.25 * std::log1p(n));
  sig[od + 1] = has_concept ? std::tanh(0.1 * static_cast<double>((concept_id % 32) + 1)) : 0.0;
  return sig;
}

ConsolidationBank::ConsolidationBank(const ContinualLearningConfig& cfg) : cfg_(cfg) {
  if (cfg_.max_experiences == 0) {
    cfg_.max_experiences = 1;
  }
  records_.reserve(std::min<std::size_t>(cfg_.max_experiences, 256));
}

void ConsolidationBank::set_config(const ContinualLearningConfig& cfg) {
  cfg_ = cfg;
  if (cfg_.max_experiences == 0) {
    cfg_.max_experiences = 1;
  }
  bool dummy = false;
  enforce_capacity(dummy);
}

bool ConsolidationBank::validate_record(const ExperienceRecord& rec,
                                        std::string& out_reason) const noexcept {
  if (!is_vec_valid(rec.observation, true) || !is_vec_valid(rec.target, true) ||
      !is_vec_valid(rec.action, false) || !is_vec_valid(rec.context_signature, false) ||
      (rec.has_transition &&
       (!is_vec_valid(rec.prev_observation, false) || !is_vec_valid(rec.next_observation, true) ||
        (!rec.prev_observation.empty() &&
         rec.prev_observation.size() != rec.next_observation.size()) ||
        rec.next_observation.size() != rec.observation.size()))) {
    out_reason = "non_finite_empty_or_mismatched_vector";
    return false;
  }
  if (!std::isfinite(rec.dt) || rec.dt < 0.0 || !std::isfinite(rec.reward) ||
      !std::isfinite(rec.prediction_error) || rec.prediction_error < 0.0 ||
      !std::isfinite(rec.surprise) || rec.surprise < 0.0 ||
      !std::isfinite(rec.novelty) || rec.novelty < 0.0 ||
      !std::isfinite(rec.confidence) || !std::isfinite(rec.outcome_quality) ||
      !std::isfinite(rec.relevance_score) || !std::isfinite(rec.stability_score)) {
    out_reason = "non_finite_or_negative_scalar_metric";
    return false;
  }
  if (!records_.empty()) {
    if (rec.observation.size() != records_[0].observation.size() ||
        rec.target.size() != records_[0].target.size()) {
      out_reason = "schema_dimension_mismatch";
      return false;
    }
  }
  return true;
}

double ConsolidationBank::compute_domain_diversity(const ExperienceRecord& rec,
                                                   std::ptrdiff_t skip_idx) const noexcept {
  if (records_.empty() || (records_.size() == 1 && skip_idx == 0)) {
    return 1.0;
  }
  // Measure minimum normalized distance to any OTHER record in the bank.
  // Isolated / distinct domain regions get high diversity ~ 1.0; dense repeated regions get lower.
  double min_dist = 1.0;
  for (std::size_t i = 0; i < records_.size(); ++i) {
    if (static_cast<std::ptrdiff_t>(i) == skip_idx) {
      continue;
    }
    const double d_obs = sq_dist_scaled(rec.observation, records_[i].observation);
    const double d_sig = (!rec.context_signature.empty() &&
                          rec.context_signature.size() == records_[i].context_signature.size())
                             ? sq_dist_scaled(rec.context_signature, records_[i].context_signature)
                             : d_obs;
    const double d = 0.7 * d_obs + 0.3 * d_sig;
    if (d < min_dist) {
      min_dist = d;
    }
  }
  return std::clamp(std::sqrt(min_dist) * 1.4, 0.05, 1.0);
}

double ConsolidationBank::compute_priority(const ExperienceRecord& rec) const noexcept {
  const double f_surp = std::tanh(rec.surprise);
  const double f_pe = std::tanh(rec.prediction_error * 1.5);
  const double f_conf = std::clamp(rec.confidence, 0.0, 1.0);
  const double f_rel = std::clamp(rec.relevance_score, 0.0, 1.0);
  const double f_nov = std::tanh(rec.novelty);
  const double f_rep = std::min(1.0, std::log1p(static_cast<double>(rec.support_count)) / 2.5);
  const double f_div = std::clamp(rec.domain_diversity, 0.0, 1.0);
  const double f_stab = std::clamp(rec.stability_score, 0.0, 1.0);

  double base = cfg_.w_surprise * f_surp + cfg_.w_prediction_error * f_pe +
                cfg_.w_confidence * f_conf + cfg_.w_relevance * f_rel +
                cfg_.w_novelty * f_nov + cfg_.w_repetition * f_rep +
                cfg_.w_diversity * f_div + 0.05 * f_stab;

  if (rec.provenance == "verified" || rec.provenance == "ground_truth") {
    base *= 1.15;
  } else if (rec.provenance == "noisy" || rec.provenance == "low_trust") {
    base *= 0.60;
  }
  if (rec.anchor_protected) {
    base += 0.20;
  }
  if (rec.conflict_flag && !rec.conflict_resolved) {
    // Unresolved conflicts stay visible for conflict resolution, never boosted into blind replay
    base *= 0.25;
  }
  return std::clamp(base, 0.0, 2.0);
}

IngestionResult ConsolidationBank::ingest(ExperienceRecord rec) {
  ++stats_.total_seen;
  IngestionResult out;

  std::string err_reason;
  if (!validate_record(rec, err_reason)) {
    ++stats_.total_rejected_invalid;
    out.rejected_invalid = true;
    out.reason = err_reason;
    return out;
  }

  rec.confidence = std::clamp(rec.confidence, 0.0, 1.0);
  rec.outcome_quality = std::clamp(rec.outcome_quality, 0.0, 1.0);
  rec.relevance_score = std::clamp(rec.relevance_score, 0.0, 1.0);
  rec.stability_score = std::clamp(rec.stability_score, 0.05, 1.0);
  if (rec.context_signature.empty()) {
    rec.context_signature =
        build_autonomous_context_signature(rec.observation, rec.concept_id, rec.has_concept);
  }
  bool unresolved_conflict = rec.conflict_flag && !rec.conflict_resolved;
  if (unresolved_conflict) {
    ++stats_.total_deferred_conflict;
  }

  // Deduplication check against closely matching observation & target (avoids redundant burst bloat)
  const double obs_norm = math::l2_norm(rec.observation.span());
  const double tgt_norm = math::l2_norm(rec.target.span());
  for (std::size_t i = 0; i < records_.size(); ++i) {
    auto& ex = records_[i];
    double d_obs_sq = 0.0;
    for (std::size_t k = 0; k < rec.observation.size(); ++k) {
      const double d = ex.observation[k] - rec.observation[k];
      d_obs_sq += d * d;
    }
    if (std::sqrt(d_obs_sq) <= 0.03 * (1.0 + obs_norm)) {
      double d_tgt_sq = 0.0;
      for (std::size_t k = 0; k < rec.target.size(); ++k) {
        const double d = ex.target[k] - rec.target[k];
        d_tgt_sq += d * d;
      }
      if (std::sqrt(d_tgt_sq) <= 0.05 * (1.0 + tgt_norm)) {
        ++ex.support_count;
        ex.step_last_seen = std::max(ex.step_last_seen, rec.step_created);
        ex.confidence = std::clamp(0.75 * ex.confidence + 0.25 * rec.confidence, 0.0, 1.0);
        ex.outcome_quality = 0.7 * ex.outcome_quality + 0.3 * rec.outcome_quality;
        ex.surprise = 0.6 * ex.surprise + 0.4 * rec.surprise;
        ex.prediction_error = 0.6 * ex.prediction_error + 0.4 * rec.prediction_error;
        ex.relevance_score = std::max(ex.relevance_score, rec.relevance_score);
        if (rec.anchor_protected) ex.anchor_protected = true;
        if (unresolved_conflict) {
          ex.conflict_flag = true;
          ex.conflict_resolved = false;
        }
        ex.priority_score = compute_priority(ex);
        ++stats_.total_deduped;
        out.admitted = true;
        out.deduplicated = true;
        out.deferred_conflict = unresolved_conflict;
        out.record_id = ex.record_id;
        out.priority_score = ex.priority_score;
        out.reason = unresolved_conflict ? "dedup_conflict_deferred" : "deduplicated_reinforced";
        return out;
      } else if (!ex.conflict_resolved && !rec.conflict_resolved) {
        // Competing target at essentially the same observation -> flag unresolved conflict cleanly!
        ex.conflict_flag = true;
        ex.conflict_resolved = false;
        ex.priority_score = compute_priority(ex);
        if (!unresolved_conflict) {
          ++stats_.total_deferred_conflict;
          unresolved_conflict = true;
        }
        rec.conflict_flag = true;
        rec.conflict_resolved = false;
      }
    }
  }

  rec.record_id = next_id_++;
  rec.step_last_seen = rec.step_created;
  rec.domain_diversity = compute_domain_diversity(rec);
  if (cfg_.protect_diverse_anchors && rec.domain_diversity >= 0.55 && !unresolved_conflict) {
    rec.anchor_protected = true;
  }
  rec.priority_score = compute_priority(rec);

  bool evicted = false;
  if (records_.size() >= cfg_.max_experiences) {
    enforce_capacity(evicted);
  }
  records_.push_back(std::move(rec));
  // Enforce byte ceiling after insertion as well
  enforce_capacity(evicted);

  ++stats_.total_admitted;
  out.admitted = true;
  out.evicted_other = evicted;
  out.deferred_conflict = unresolved_conflict;
  out.record_id = records_.back().record_id;
  out.priority_score = records_.back().priority_score;
  out.reason = unresolved_conflict ? "admitted_conflict_deferred"
                                   : (records_.back().anchor_protected ? "admitted_diverse_anchor"
                                                                       : "admitted_priority");
  return out;
}

std::size_t ConsolidationBank::select_eviction_victim() const noexcept {
  if (records_.empty()) {
    return 0;
  }
  // Never evict anchor_protected while unprotected non-conflict or older redundant slots exist.
  std::size_t best_victim = 0;
  double worst_score = std::numeric_limits<double>::infinity();
  bool found_unprotected = false;

  for (std::size_t i = 0; i < records_.size(); ++i) {
    const auto& r = records_[i];
    const bool is_prot = r.anchor_protected || (r.conflict_flag && !r.conflict_resolved);
    if (!found_unprotected && !is_prot) {
      found_unprotected = true;
      worst_score = r.priority_score;
      best_victim = i;
    } else if (found_unprotected == !is_prot) {
      const double adj = r.priority_score + 0.02 * std::min(1.0, static_cast<double>(r.support_count));
      if (adj < worst_score) {
        worst_score = adj;
        best_victim = i;
      }
    }
  }
  return best_victim;
}

void ConsolidationBank::enforce_capacity(bool& out_evicted) {
  while (!records_.empty() &&
         (records_.size() > cfg_.max_experiences ||
          estimated_memory_bytes() > cfg_.max_memory_bytes)) {
    const std::size_t victim = select_eviction_victim();
    records_.erase(records_.begin() + static_cast<std::ptrdiff_t>(victim));
    ++stats_.total_evicted;
    out_evicted = true;
  }
}

std::size_t ConsolidationBank::mark_conflict_resolved(const math::Vector& obs, double cosine_tol) {
  if (obs.empty() || !obs.is_finite()) {
    return 0;
  }
  std::size_t updated = 0;
  const double on = math::l2_norm(obs.span());
  for (auto& r : records_) {
    if (r.observation.size() != obs.size()) continue;
    const double rn = math::l2_norm(r.observation.span());
    const double cos_s = (on > 1e-12 && rn > 1e-12)
                             ? math::cosine_similarity(obs.span(), r.observation.span())
                             : 0.0;
    if (cos_s >= cosine_tol && r.conflict_flag) {
      r.conflict_resolved = true;
      r.priority_score = compute_priority(r);
      ++updated;
    }
  }
  return updated;
}

ReplayBatchSelection ConsolidationBank::select_replay_batch(std::size_t batch_size,
                                                            std::uint64_t current_step,
                                                            math::DeterministicRng& rng) {
  ReplayBatchSelection sel;
  if (cfg_.replay_mode == ReplaySelectionMode::NoReplay || batch_size == 0 || records_.empty()) {
    return sel;
  }

  std::vector<std::size_t> eligible;
  eligible.reserve(records_.size());
  for (std::size_t i = 0; i < records_.size(); ++i) {
    if (records_[i].conflict_flag && !records_[i].conflict_resolved) {
      ++sel.deferred_conflict_count;
      continue;
    }
    eligible.push_back(i);
  }
  if (eligible.empty()) {
    return sel;
  }

  const std::size_t target_k = std::min(batch_size, eligible.size());
  if (cfg_.replay_mode == ReplaySelectionMode::UniformRandom) {
    for (std::size_t s = 0; s < target_k; ++s) {
      const std::size_t idx = eligible[static_cast<std::size_t>(rng.next_u64() % eligible.size())];
      sel.indices.push_back(idx);
      sel.reasons.push_back("uniform_random");
    }
    return sel;
  }

  if (cfg_.replay_mode == ReplaySelectionMode::FifoRecency) {
    for (std::size_t s = 0; s < target_k; ++s) {
      sel.indices.push_back(eligible[s]);
      sel.reasons.push_back("fifo_oldest");
    }
    return sel;
  }

  if (cfg_.replay_mode == ReplaySelectionMode::RecentOnly) {
    for (std::size_t s = 0; s < target_k; ++s) {
      const std::size_t idx = eligible[eligible.size() - 1 - s];
      sel.indices.push_back(idx);
      sel.reasons.push_back("recent_only");
    }
    return sel;
  }

  // SelectivePriority: balanced greedy selection maximizing composite utility + replay-gap + diversity coverage
  struct ScoredIdx {
    std::size_t idx = 0;
    double score = 0.0;
    std::string reason;
  };
  std::vector<ScoredIdx> ranked;
  ranked.reserve(eligible.size());
  for (std::size_t idx : eligible) {
    const auto& r = records_[idx];
    const std::uint64_t age_rep =
        (current_step >= r.step_last_replayed) ? (current_step - r.step_last_replayed) : 0ULL;
    const double rep_gap_bonus = 0.12 * std::tanh(static_cast<double>(age_rep) / 25.0);
    const double anti_starve = 0.15 / (1.0 + 0.35 * static_cast<double>(r.replay_count));
    const double total = r.priority_score + rep_gap_bonus + anti_starve;
    std::string rsn = r.anchor_protected ? "diverse_anchor"
                                         : (r.surprise > 0.5 ? "high_surprise" : "priority_score");
    ranked.push_back({idx, total, std::move(rsn)});
  }
  std::stable_sort(ranked.begin(), ranked.end(),
                   [](const ScoredIdx& a, const ScoredIdx& b) { return a.score > b.score; });

  // Interleave top-ranked diverse/high-priority items with domain-spread items (deterministically)
  std::vector<bool> picked(records_.size(), false);
  for (std::size_t pass = 0; pass < target_k && sel.indices.size() < target_k; ++pass) {
    std::size_t chosen_rank = 0;
    double best_marg = -1e18;
    const std::size_t probe_cap = std::min<std::size_t>(ranked.size(), target_k * 4 + 8);
    for (std::size_t r_pos = 0; r_pos < probe_cap; ++r_pos) {
      const std::size_t cand_idx = ranked[r_pos].idx;
      if (picked[cand_idx]) continue;
      // Diversity separation against already-selected batch items
      double min_batch_sep = 1.0;
      for (std::size_t prev_idx : sel.indices) {
        const double d = sq_dist_scaled(records_[cand_idx].observation, records_[prev_idx].observation);
        if (d < min_batch_sep) min_batch_sep = d;
      }
      const double marg = ranked[r_pos].score + (sel.indices.empty() ? 0.0 : 0.35 * std::sqrt(min_batch_sep));
      if (marg > best_marg) {
        best_marg = marg;
        chosen_rank = r_pos;
      }
    }
    const std::size_t chosen_idx = ranked[chosen_rank].idx;
    picked[chosen_idx] = true;
    sel.indices.push_back(chosen_idx);
    sel.reasons.push_back(ranked[chosen_rank].reason);
  }
  if (eligible.size() > sel.indices.size()) {
    sel.skipped_low_priority = eligible.size() - sel.indices.size();
  }
  return sel;
}

void ConsolidationBank::record_replayed(std::size_t idx, std::uint64_t step, double post_replay_err) {
  if (idx >= records_.size()) return;
  auto& r = records_[idx];
  ++r.replay_count;
  r.step_last_replayed = step;
  if (std::isfinite(post_replay_err) && post_replay_err >= 0.0) {
    r.prediction_error = 0.7 * r.prediction_error + 0.3 * post_replay_err;
    r.stability_score = std::clamp(0.85 * r.stability_score + 0.15 / (1.0 + post_replay_err), 0.1, 1.0);
  }
  r.priority_score = compute_priority(r);
  ++stats_.total_replayed;
}

void ConsolidationBank::record_consolidation_cycle(double mean_loss,
                                                   const std::string& routing_summary) {
  ++stats_.consolidation_cycles;
  stats_.last_replay_loss = std::isfinite(mean_loss) ? mean_loss : 0.0;
  stats_.last_routing_decision = routing_summary;
}

void ConsolidationBank::record_symbolic_promotion(std::size_t idx) noexcept {
  if (idx < records_.size()) {
    records_[idx].vsa_promoted = true;
    records_[idx].anchor_protected = true;
    records_[idx].priority_score = compute_priority(records_[idx]);
    ++stats_.symbolic_promotions;
  }
}

std::size_t ConsolidationBank::estimated_memory_bytes() const noexcept {
  std::size_t total = sizeof(ConsolidationBank) + records_.capacity() * sizeof(ExperienceRecord);
  for (const auto& r : records_) {
    total += r.estimated_bytes() - sizeof(ExperienceRecord);
  }
  return total;
}

ContinualLearningStats ConsolidationBank::stats() const noexcept {
  ContinualLearningStats s = stats_;
  s.bank_size = records_.size();
  s.estimated_memory_bytes = estimated_memory_bytes();
  double psum = 0.0;
  for (const auto& r : records_) {
    if (r.anchor_protected) ++s.anchor_protected_count;
    if (r.conflict_flag && !r.conflict_resolved) ++s.unresolved_conflict_count;
    psum += r.priority_score;
  }
  s.mean_priority_score = records_.empty() ? 0.0 : (psum / static_cast<double>(records_.size()));
  return s;
}

void ConsolidationBank::clear() {
  records_.clear();
  stats_ = ContinualLearningStats{};
  next_id_ = 1;
}

}  // namespace redqueen::learning
