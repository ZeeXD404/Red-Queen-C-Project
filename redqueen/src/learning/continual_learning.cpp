#include "redqueen/learning/continual_learning.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace redqueen::learning {

namespace {

constexpr std::size_t kMaxProvenanceHistory = 16;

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

bool vecs_close(const math::Vector& a, const math::Vector& b, double rel_tol) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  if (a.empty()) {
    return true;
  }
  double d_sq = 0.0;
  const double nb = math::l2_norm(b.span());
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    d_sq += d * d;
  }
  return std::sqrt(d_sq) <= rel_tol * (1.0 + nb);
}

void append_provenance(std::vector<std::string>& hist, const std::string& entry) {
  if (entry.empty()) {
    return;
  }
  if (!hist.empty() && hist.back() == entry) {
    return;
  }
  if (hist.size() >= kMaxProvenanceHistory) {
    hist.erase(hist.begin());
  }
  hist.push_back(entry);
}

void fnv_mix(std::uint64_t& h, std::uint64_t v) noexcept {
  constexpr std::uint64_t kPrime = 1099511628211ULL;
  h ^= v;
  h *= kPrime;
}

void fnv_mix_vec(std::uint64_t& h, const math::Vector& v) noexcept {
  fnv_mix(h, static_cast<std::uint64_t>(v.size()));
  for (std::size_t i = 0; i < v.size(); ++i) {
    const double val = std::isfinite(v[i]) ? v[i] : 0.0;
    const auto q = static_cast<std::int64_t>(std::llround(val * 100.0));
    fnv_mix(h, static_cast<std::uint64_t>(q));
  }
}

std::size_t unbiased_uniform_index(math::DeterministicRng& rng, std::size_t bound) noexcept {
  if (bound <= 1) {
    return 0;
  }
  const std::uint64_t b = static_cast<std::uint64_t>(bound);
  const std::uint64_t threshold = (0ULL - b) % b;
  while (true) {
    const std::uint64_t r = rng.next_u64();
    if (r >= threshold) {
      return static_cast<std::size_t>(r % b);
    }
  }
}

bool is_unresolved_conflict(const ExperienceRecord& r) noexcept {
  return r.conflict_status == ConflictStatus::Unresolved ||
         (r.conflict_flag && !r.conflict_resolved &&
          r.conflict_status != ConflictStatus::ResolvedRejected &&
          r.conflict_status != ConflictStatus::ResolvedSelected);
}

}  // namespace

std::size_t ExperienceRecord::estimated_bytes() const noexcept {
  std::size_t hist_bytes = provenance_history.capacity() * sizeof(std::string);
  for (const auto& s : provenance_history) {
    hist_bytes += s.capacity();
  }
  return sizeof(ExperienceRecord) +
         (observation.size() + target.size() + action.size() + context_signature.size() +
          prev_observation.size() + next_observation.size()) *
             sizeof(double) +
         provenance.capacity() + resolution_reason.capacity() + hist_bytes;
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

std::uint64_t compute_experience_content_hash(const ExperienceRecord& rec) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  fnv_mix(h, static_cast<std::uint64_t>(rec.experience_type));
  fnv_mix(h, rec.task_domain_id);
  fnv_mix(h, rec.dam_record_id);
  fnv_mix(h, rec.dam_version_id);
  fnv_mix(h, static_cast<std::uint64_t>(rec.has_transition ? 1 : 0));
  fnv_mix_vec(h, rec.observation);
  fnv_mix_vec(h, rec.target);
  fnv_mix_vec(h, rec.action);
  fnv_mix_vec(h, rec.context_signature);
  if (rec.has_transition) {
    fnv_mix_vec(h, rec.prev_observation);
    fnv_mix_vec(h, rec.next_observation);
    fnv_mix(h, static_cast<std::uint64_t>(std::llround((std::isfinite(rec.reward) ? rec.reward : 0.0) * 10000.0)));
    fnv_mix(h, static_cast<std::uint64_t>(std::llround((std::isfinite(rec.dt) ? rec.dt : 0.0) * 10000.0)));
  }
  return h;
}

bool are_experiences_compatible(const ExperienceRecord& a,
                                const ExperienceRecord& b,
                                const ExperienceIdentityTolerance& tol,
                                std::string* out_diff) {
  auto fail = [&](const char* reason) {
    if (out_diff) *out_diff = reason;
    return false;
  };
  if (a.conflict_status == ConflictStatus::ResolvedRejected ||
      b.conflict_status == ConflictStatus::ResolvedRejected) {
    return fail("rejected_version_never_merged");
  }
  if (a.has_transition != b.has_transition) {
    return fail("transition_flag_mismatch");
  }
  if (a.experience_type != b.experience_type &&
      a.experience_type != ExperienceType::Conflicting &&
      b.experience_type != ExperienceType::Conflicting) {
    return fail("experience_type_mismatch");
  }
  if (a.task_domain_id != b.task_domain_id) {
    return fail("task_domain_mismatch");
  }
  if (a.dam_record_id != 0 && b.dam_record_id != 0 && a.dam_record_id != b.dam_record_id) {
    return fail("dam_record_id_mismatch");
  }
  if (a.dam_version_id != 0 && b.dam_version_id != 0 && a.dam_version_id != b.dam_version_id) {
    return fail("dam_version_id_mismatch");
  }
  if (!vecs_close(a.observation, b.observation, tol.obs_rel_tol)) {
    return fail("observation_mismatch");
  }
  if (!vecs_close(a.target, b.target, tol.tgt_rel_tol)) {
    return fail("target_mismatch");
  }
  if (!a.context_signature.empty() && !b.context_signature.empty() &&
      !vecs_close(a.context_signature, b.context_signature, tol.ctx_rel_tol)) {
    return fail("context_signature_mismatch");
  }
  if (!vecs_close(a.action, b.action, tol.act_rel_tol)) {
    return fail("action_mismatch");
  }
  if (a.has_transition) {
    if (!vecs_close(a.prev_observation, b.prev_observation, tol.prev_obs_rel_tol)) {
      return fail("prev_observation_mismatch");
    }
    if (!vecs_close(a.next_observation, b.next_observation, tol.next_obs_rel_tol)) {
      return fail("next_observation_mismatch");
    }
    if (std::abs(a.reward - b.reward) > tol.reward_abs_tol) {
      return fail("reward_mismatch");
    }
    if (std::abs(a.dt - b.dt) > tol.dt_abs_tol) {
      return fail("dt_mismatch");
    }
  }
  if (out_diff) *out_diff = "compatible";
  return true;
}

bool ConsolidationBank::is_excluded_from_replay(const ExperienceRecord& rec) noexcept {
  return rec.conflict_status == ConflictStatus::Unresolved ||
         rec.conflict_status == ConflictStatus::ResolvedRejected ||
         (rec.conflict_flag && !rec.conflict_resolved);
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
  if (rec.conflict_status == ConflictStatus::ResolvedRejected) {
    return 0.0;
  }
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
  if (is_unresolved_conflict(rec)) {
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
  if (rec.provenance_history.empty()) {
    append_provenance(rec.provenance_history, rec.provenance);
  }

  // Normalize experience_type and conflict_status consistently.
  bool unresolved_conflict =
      (rec.conflict_status == ConflictStatus::Unresolved) ||
      (rec.conflict_flag && !rec.conflict_resolved &&
       rec.conflict_status != ConflictStatus::ResolvedRejected &&
       rec.conflict_status != ConflictStatus::ResolvedSelected);

  if (rec.conflict_status == ConflictStatus::ResolvedRejected) {
    rec.conflict_flag = true;
    rec.conflict_resolved = true;
    rec.experience_type = ExperienceType::Conflicting;
    unresolved_conflict = false;
  } else if (rec.conflict_status == ConflictStatus::ResolvedSelected) {
    rec.conflict_flag = true;
    rec.conflict_resolved = true;
    unresolved_conflict = false;
  } else if (unresolved_conflict) {
    rec.conflict_flag = true;
    rec.conflict_resolved = false;
    rec.conflict_status = ConflictStatus::Unresolved;
    rec.experience_type = ExperienceType::Conflicting;
  } else if (rec.has_transition && rec.experience_type == ExperienceType::Supervised) {
    rec.experience_type = ExperienceType::Transition;
  }

  if (rec.content_hash == 0) {
    rec.content_hash = compute_experience_content_hash(rec);
  }
  if (unresolved_conflict) {
    ++stats_.total_deferred_conflict;
  }

  const ExperienceIdentityTolerance tol{};
  // Full content-based deduplication & conflict-grouping (NEVER trusts hash alone!)
  for (std::size_t i = 0; i < records_.size(); ++i) {
    auto& ex = records_[i];

    // Never merge a conflicting/unresolved/rejected incoming or existing record as a plain duplicate
    // unless both are truly identical versions of the same identity.
    const bool ex_rejected = (ex.conflict_status == ConflictStatus::ResolvedRejected);
    const bool rec_rejected = (rec.conflict_status == ConflictStatus::ResolvedRejected);
    const bool ex_unresolved = is_unresolved_conflict(ex);
    const bool compatible_content =
        !ex_rejected && !rec_rejected &&
        are_experiences_compatible(ex, rec, tol, nullptr);

    if (compatible_content) {
      // Never silently merge an unresolved conflict into a clean record or vice versa
      if (ex_unresolved == unresolved_conflict) {
        ++ex.support_count;
        // Preserve original temporal ordering (step_created never overwritten!)
        ex.step_last_seen = std::max(ex.step_last_seen, rec.step_created);
        ex.confidence = std::clamp(0.75 * ex.confidence + 0.25 * rec.confidence, 0.0, 1.0);
        ex.outcome_quality = 0.7 * ex.outcome_quality + 0.3 * rec.outcome_quality;
        ex.surprise = 0.6 * ex.surprise + 0.4 * rec.surprise;
        ex.prediction_error = 0.6 * ex.prediction_error + 0.4 * rec.prediction_error;
        ex.relevance_score = std::max(ex.relevance_score, rec.relevance_score);
        if (rec.anchor_protected) ex.anchor_protected = true;
        append_provenance(ex.provenance_history, rec.provenance);
        if (ex.dam_record_id == 0 && rec.dam_record_id != 0) ex.dam_record_id = rec.dam_record_id;
        if (ex.dam_version_id == 0 && rec.dam_version_id != 0) ex.dam_version_id = rec.dam_version_id;
        ex.priority_score = compute_priority(ex);
        ++stats_.total_deduped;
        out.admitted = true;
        out.deduplicated = true;
        out.deferred_conflict = unresolved_conflict;
        out.record_id = ex.record_id;
        out.conflict_group_id = ex.conflict_group_id;
        out.priority_score = ex.priority_score;
        out.reason = unresolved_conflict ? "dedup_conflict_deferred" : "deduplicated_reinforced";
        return out;
      }
      // Same content, but one is unresolved and the other isn't: keep separate and group explicitly
    }

    // Competing target detection inside the same domain/type/DAM key neighborhood
    const bool same_dam_scope =
        (rec.dam_record_id == 0 && ex.dam_record_id == 0) ||
        (rec.dam_record_id != 0 && ex.dam_record_id == rec.dam_record_id);
    const bool same_domain = (ex.task_domain_id == rec.task_domain_id);
    const bool same_obs = vecs_close(ex.observation, rec.observation, tol.obs_rel_tol);
    const bool same_tgt = vecs_close(ex.target, rec.target, tol.tgt_rel_tol);
    const bool same_transition_ctx =
        (ex.has_transition == rec.has_transition) &&
        (!ex.has_transition ||
         (vecs_close(ex.prev_observation, rec.prev_observation, tol.prev_obs_rel_tol) &&
          vecs_close(ex.action, rec.action, tol.act_rel_tol)));

    if (!ex_rejected && !rec_rejected && same_dam_scope && same_domain && same_obs &&
        same_transition_ctx && !same_tgt &&
        ex.conflict_status != ConflictStatus::ResolvedSelected &&
        rec.conflict_status != ConflictStatus::ResolvedSelected) {
      std::uint64_t gid = ex.conflict_group_id;
      if (gid == 0) {
        gid = (rec.conflict_group_id != 0) ? rec.conflict_group_id : next_conflict_group_id_++;
      }
      ex.conflict_group_id = gid;
      ex.conflict_flag = true;
      ex.conflict_resolved = false;
      ex.conflict_status = ConflictStatus::Unresolved;
      ex.experience_type = ExperienceType::Conflicting;
      ex.anchor_protected = false;
      append_provenance(ex.provenance_history, "conflict_detected");
      ex.priority_score = compute_priority(ex);

      rec.conflict_group_id = gid;
      rec.conflict_flag = true;
      rec.conflict_resolved = false;
      rec.conflict_status = ConflictStatus::Unresolved;
      rec.experience_type = ExperienceType::Conflicting;
      append_provenance(rec.provenance_history, "conflict_detected");
      if (!unresolved_conflict) {
        ++stats_.total_deferred_conflict;
        unresolved_conflict = true;
      }
    }
  }

  if (unresolved_conflict && rec.conflict_group_id == 0) {
    rec.conflict_group_id = next_conflict_group_id_++;
  }

  rec.record_id = next_id_++;
  rec.step_last_seen = rec.step_created;
  rec.domain_diversity = compute_domain_diversity(rec);
  if (cfg_.protect_diverse_anchors && rec.domain_diversity >= 0.55 &&
      !unresolved_conflict && rec.conflict_status != ConflictStatus::ResolvedRejected) {
    rec.anchor_protected = true;
  }
  rec.priority_score = compute_priority(rec);

  bool evicted = false;
  if (records_.size() >= cfg_.max_experiences) {
    enforce_capacity(evicted);
  }
  records_.push_back(std::move(rec));
  enforce_capacity(evicted);

  ++stats_.total_admitted;
  out.admitted = true;
  out.evicted_other = evicted;
  out.deferred_conflict = unresolved_conflict;
  out.record_id = records_.back().record_id;
  out.conflict_group_id = records_.back().conflict_group_id;
  out.priority_score = records_.back().priority_score;
  out.reason = unresolved_conflict ? "admitted_conflict_deferred"
                                   : (records_.back().conflict_status == ConflictStatus::ResolvedRejected
                                          ? "admitted_rejected_history"
                                          : (records_.back().anchor_protected ? "admitted_diverse_anchor"
                                                                              : "admitted_priority"));
  return out;
}

std::size_t ConsolidationBank::select_eviction_victim() const noexcept {
  if (records_.empty()) {
    return 0;
  }
  // Evict ResolvedRejected first; never evict anchor_protected or unresolved conflicts while unprotected exist.
  for (std::size_t i = 0; i < records_.size(); ++i) {
    if (records_[i].conflict_status == ConflictStatus::ResolvedRejected) {
      return i;
    }
  }

  std::size_t best_victim = 0;
  double worst_score = std::numeric_limits<double>::infinity();
  bool found_unprotected = false;

  for (std::size_t i = 0; i < records_.size(); ++i) {
    const auto& r = records_[i];
    const bool is_prot = r.anchor_protected || is_unresolved_conflict(r);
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

ConflictResolutionSummary ConsolidationBank::resolve_conflict_by_version(
    std::uint64_t dam_record_id,
    std::uint64_t selected_version_id,
    const std::string& reason,
    std::uint64_t conflict_group_id) {
  ConflictResolutionSummary sum;
  sum.dam_record_id = dam_record_id;
  sum.conflict_group_id = conflict_group_id;
  sum.selected_version_id = selected_version_id;
  sum.reason = reason;
  if (dam_record_id == 0 || selected_version_id == 0) {
    return sum;
  }

  // First verify that the selected version exists in this DAM record scope (and group if specified).
  bool has_selected = false;
  for (const auto& r : records_) {
    if (r.dam_record_id != dam_record_id) continue;
    if (conflict_group_id != 0 && r.conflict_group_id != conflict_group_id) continue;
    if (r.dam_version_id == selected_version_id) {
      has_selected = true;
      sum.selected_experience_id = r.record_id;
      if (sum.conflict_group_id == 0) sum.conflict_group_id = r.conflict_group_id;
      break;
    }
  }
  if (!has_selected) {
    return sum;
  }

  sum.found = true;
  for (auto& r : records_) {
    if (r.dam_record_id != dam_record_id) continue;
    if (conflict_group_id != 0 && r.conflict_group_id != conflict_group_id) continue;
    if (r.dam_version_id == selected_version_id) {
      r.conflict_flag = true;
      r.conflict_resolved = true;
      r.conflict_status = ConflictStatus::ResolvedSelected;
      r.selected_version_id = selected_version_id;
      r.rejected_version_id = 0;
      r.resolution_reason = reason;
      append_provenance(r.provenance_history, "resolved_selected:" + reason);
      r.priority_score = compute_priority(r);
      ++sum.selected_count;
    } else if (r.dam_version_id != 0 || is_unresolved_conflict(r) ||
               r.conflict_status == ConflictStatus::ResolvedSelected ||
               r.conflict_status == ConflictStatus::ResolvedRejected) {
      r.conflict_flag = true;
      r.conflict_resolved = true;
      r.conflict_status = ConflictStatus::ResolvedRejected;
      r.selected_version_id = selected_version_id;
      r.rejected_version_id = (r.dam_version_id != 0) ? r.dam_version_id : r.record_id;
      r.anchor_protected = false;
      r.resolution_reason = reason;
      append_provenance(r.provenance_history, "resolved_rejected:" + reason);
      r.priority_score = compute_priority(r);
      ++sum.rejected_count;
    }
  }
  return sum;
}

ConflictResolutionSummary ConsolidationBank::resolve_conflict_by_group(
    std::uint64_t conflict_group_id,
    std::uint64_t selected_experience_id,
    const std::string& reason) {
  ConflictResolutionSummary sum;
  sum.conflict_group_id = conflict_group_id;
  sum.selected_experience_id = selected_experience_id;
  sum.reason = reason;
  if (conflict_group_id == 0 || selected_experience_id == 0) {
    return sum;
  }

  std::uint64_t sel_ver = 0;
  std::uint64_t dam_id = 0;
  bool has_selected = false;
  for (const auto& r : records_) {
    if (r.conflict_group_id == conflict_group_id && r.record_id == selected_experience_id) {
      has_selected = true;
      sel_ver = r.dam_version_id;
      dam_id = r.dam_record_id;
      break;
    }
  }
  if (!has_selected) {
    return sum;
  }

  sum.found = true;
  sum.dam_record_id = dam_id;
  sum.selected_version_id = sel_ver;
  for (auto& r : records_) {
    if (r.conflict_group_id != conflict_group_id) continue;
    if (r.record_id == selected_experience_id) {
      r.conflict_flag = true;
      r.conflict_resolved = true;
      r.conflict_status = ConflictStatus::ResolvedSelected;
      r.selected_version_id = sel_ver;
      r.rejected_version_id = 0;
      r.resolution_reason = reason;
      append_provenance(r.provenance_history, "group_selected:" + reason);
      r.priority_score = compute_priority(r);
      ++sum.selected_count;
    } else {
      r.conflict_flag = true;
      r.conflict_resolved = true;
      r.conflict_status = ConflictStatus::ResolvedRejected;
      r.selected_version_id = sel_ver;
      r.rejected_version_id = (r.dam_version_id != 0) ? r.dam_version_id : r.record_id;
      r.anchor_protected = false;
      r.resolution_reason = reason;
      append_provenance(r.provenance_history, "group_rejected:" + reason);
      r.priority_score = compute_priority(r);
      ++sum.rejected_count;
    }
  }
  return sum;
}

std::size_t ConsolidationBank::mark_conflict_resolved(const math::Vector& obs, double cosine_tol) {
  if (obs.empty() || !obs.is_finite()) {
    return 0;
  }
  // Safe legacy behavior: collect ONLY unresolved records in the neighborhood, group them by
  // conflict_group_id (or fall back to dam_record_id / single group), select at most ONE winner
  // per group, and mark all competing records ResolvedRejected. Never re-enable rejected records!
  std::vector<std::size_t> matched;
  const double on = math::l2_norm(obs.span());
  for (std::size_t i = 0; i < records_.size(); ++i) {
    const auto& r = records_[i];
    if (!is_unresolved_conflict(r)) continue;
    if (r.observation.size() != obs.size()) continue;
    const double rn = math::l2_norm(r.observation.span());
    const double cos_s = (on > 1e-12 && rn > 1e-12)
                             ? math::cosine_similarity(obs.span(), r.observation.span())
                             : 0.0;
    if (cos_s >= cosine_tol) {
      matched.push_back(i);
    }
  }
  if (matched.empty()) {
    return 0;
  }

  std::vector<bool> handled(matched.size(), false);
  std::size_t updated = 0;
  for (std::size_t a = 0; a < matched.size(); ++a) {
    if (handled[a]) continue;
    const std::uint64_t gid = records_[matched[a]].conflict_group_id;
    const std::uint64_t did = records_[matched[a]].dam_record_id;
    std::vector<std::size_t> group_pos;
    for (std::size_t b = a; b < matched.size(); ++b) {
      if (handled[b]) continue;
      const auto& rb = records_[matched[b]];
      const bool same_g = (gid != 0) ? (rb.conflict_group_id == gid)
                                     : (did != 0 && rb.dam_record_id == did);
      if (b == a || same_g) {
        handled[b] = true;
        group_pos.push_back(matched[b]);
      }
    }

    // Pick single highest-confidence/support/newest candidate as winner in this group.
    std::size_t best_idx = group_pos[0];
    for (std::size_t k = 1; k < group_pos.size(); ++k) {
      const auto& cand = records_[group_pos[k]];
      const auto& best = records_[best_idx];
      const bool better =
          (cand.confidence > best.confidence + 1e-9) ||
          (std::abs(cand.confidence - best.confidence) <= 1e-9 &&
           cand.support_count > best.support_count) ||
          (std::abs(cand.confidence - best.confidence) <= 1e-9 &&
           cand.support_count == best.support_count &&
           cand.step_last_seen > best.step_last_seen);
      if (better) {
        best_idx = group_pos[k];
      }
    }

    const std::uint64_t win_ver = records_[best_idx].dam_version_id;
    for (std::size_t idx : group_pos) {
      auto& r = records_[idx];
      r.conflict_flag = true;
      r.conflict_resolved = true;
      r.selected_version_id = win_ver;
      r.resolution_reason = "legacy_safe_single_winner";
      if (idx == best_idx) {
        r.conflict_status = ConflictStatus::ResolvedSelected;
        r.rejected_version_id = 0;
        append_provenance(r.provenance_history, "legacy_resolved_selected");
      } else {
        r.conflict_status = ConflictStatus::ResolvedRejected;
        r.rejected_version_id = (r.dam_version_id != 0) ? r.dam_version_id : r.record_id;
        r.anchor_protected = false;
        append_provenance(r.provenance_history, "legacy_resolved_rejected");
      }
      r.priority_score = compute_priority(r);
      ++updated;
    }
  }
  return updated;
}

std::vector<ExperienceRecord> ConsolidationBank::conflict_history_for_dam(
    std::uint64_t dam_record_id) const {
  std::vector<ExperienceRecord> out;
  if (dam_record_id == 0) return out;
  for (const auto& r : records_) {
    if (r.dam_record_id == dam_record_id) {
      out.push_back(r);
    }
  }
  return out;
}

std::vector<ExperienceRecord> ConsolidationBank::conflict_history_for_group(
    std::uint64_t conflict_group_id) const {
  std::vector<ExperienceRecord> out;
  if (conflict_group_id == 0) return out;
  for (const auto& r : records_) {
    if (r.conflict_group_id == conflict_group_id) {
      out.push_back(r);
    }
  }
  return out;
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
    const auto& r = records_[i];
    if (r.conflict_status == ConflictStatus::ResolvedRejected) {
      ++sel.excluded_rejected_count;
      continue;
    }
    if (is_excluded_from_replay(r)) {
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
    // A3: Unbiased partial Fisher-Yates sampling WITHOUT replacement
    for (std::size_t s = 0; s < target_k; ++s) {
      const std::size_t j = s + unbiased_uniform_index(rng, eligible.size() - s);
      std::swap(eligible[s], eligible[j]);
      sel.indices.push_back(eligible[s]);
      sel.reasons.push_back("uniform_random_no_replacement");
    }
    if (eligible.size() > sel.indices.size()) {
      sel.skipped_low_priority = eligible.size() - sel.indices.size();
    }
    return sel;
  }

  if (cfg_.replay_mode == ReplaySelectionMode::FifoRecency) {
    for (std::size_t s = 0; s < target_k; ++s) {
      sel.indices.push_back(eligible[s]);
      sel.reasons.push_back("fifo_oldest");
    }
    if (eligible.size() > sel.indices.size()) {
      sel.skipped_low_priority = eligible.size() - sel.indices.size();
    }
    return sel;
  }

  if (cfg_.replay_mode == ReplaySelectionMode::RecentOnly) {
    for (std::size_t s = 0; s < target_k; ++s) {
      const std::size_t idx = eligible[eligible.size() - 1 - s];
      sel.indices.push_back(idx);
      sel.reasons.push_back("recent_only");
    }
    if (eligible.size() > sel.indices.size()) {
      sel.skipped_low_priority = eligible.size() - sel.indices.size();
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

  std::vector<bool> picked(records_.size(), false);
  for (std::size_t pass = 0; pass < target_k && sel.indices.size() < target_k; ++pass) {
    std::size_t chosen_rank = 0;
    double best_marg = -1e18;
    const std::size_t probe_cap = std::min<std::size_t>(ranked.size(), target_k * 4 + 8);
    for (std::size_t r_pos = 0; r_pos < probe_cap; ++r_pos) {
      const std::size_t cand_idx = ranked[r_pos].idx;
      if (picked[cand_idx]) continue;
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
    if (is_unresolved_conflict(r)) ++s.unresolved_conflict_count;
    if (r.conflict_status == ConflictStatus::ResolvedSelected) ++s.resolved_selected_count;
    if (r.conflict_status == ConflictStatus::ResolvedRejected) ++s.resolved_rejected_count;
    psum += r.priority_score;
  }
  s.mean_priority_score = records_.empty() ? 0.0 : (psum / static_cast<double>(records_.size()));
  return s;
}

void ConsolidationBank::clear() {
  records_.clear();
  stats_ = ContinualLearningStats{};
  next_id_ = 1;
  next_conflict_group_id_ = 1;
}

}  // namespace redqueen::learning
