#include "redqueen/memory/associative_memory.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace redqueen::memory {

namespace {

math::Vector normalize_copy(const math::Vector& v) {
  math::Vector out(v.size());
  const double norm = math::l2_norm(v.span());
  if (norm > 1e-12) {
    const double inv = 1.0 / norm;
    for (std::size_t i = 0; i < v.size(); ++i) {
      out[i] = v[i] * inv;
    }
  }
  return out;
}

double fast_pos_pow(double x, std::size_t p) noexcept {
  if (x <= 0.0) {
    return 0.0;
  }
  double res = 1.0;
  double base = x;
  std::size_t exp = p;
  while (exp > 0) {
    if (exp & 1U) {
      res *= base;
    }
    base *= base;
    exp >>= 1U;
  }
  return res;
}

double compute_l2_delta(const math::Vector& a, const math::Vector& b) noexcept {
  const std::size_t n = std::min(a.size(), b.size());
  double sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    sq += d * d;
  }
  return std::sqrt(sq);
}

double compute_value_cosine(const math::Vector& a, const math::Vector& b) noexcept {
  const double na = math::l2_norm(a.span());
  const double nb = math::l2_norm(b.span());
  if (na <= 1e-12 && nb <= 1e-12) {
    return 1.0;
  }
  if (na <= 1e-12 || nb <= 1e-12) {
    return 0.0;
  }
  return math::cosine_similarity(a.span(), b.span());
}

double compute_retention_priority(double confidence, double surprise, std::uint64_t obs_count) noexcept {
  return std::clamp(confidence, 0.05, 1.0) * (1.0 + 0.12 * std::log1p(static_cast<double>(obs_count))) +
         0.15 * std::clamp(surprise, 0.0, 5.0);
}

bool is_verifiable_dam_source(const std::string& prov) noexcept {
  return !prov.empty() && prov != "self_sup_transition";
}

bool record_independent_source(DamVersionEntry& entry, const std::string& prov, double conf) {
  if (!is_verifiable_dam_source(prov)) {
    return false;
  }
  for (std::size_t i = 0; i < entry.independent_sources.size(); ++i) {
    if (entry.independent_sources[i] == prov) {
      return false;  // Duplicate report from the same provenance!
    }
  }
  entry.independent_sources.push_back(prov);
  entry.independent_source_confidences.push_back(std::clamp(conf, 0.0, 1.0));
  return true;
}

}  // namespace

DenseAssociativeMemory::DenseAssociativeMemory(const DamConfig& cfg) : cfg_(cfg) {
  if (cfg_.key_dim == 0 || cfg_.value_dim == 0 || cfg_.max_patterns == 0 ||
      cfg_.max_versions_per_key == 0 || cfg_.poly_power < 2) {
    throw std::invalid_argument("DenseAssociativeMemory: invalid configuration");
  }
  records_.reserve(std::min<std::size_t>(cfg_.max_patterns, 256));
}

std::uint64_t DenseAssociativeMemory::store_episodic(const math::Vector& key,
                                                     const math::Vector& value, double surprise,
                                                     std::uint64_t step) {
  return store_episodic_with_meta(key, value, surprise, step, 1.0, "direct",
                                  DamConflictPolicy::UpdateIfHigherSurprise, nullptr);
}

std::uint64_t DenseAssociativeMemory::store_episodic_with_meta(
    const math::Vector& key, const math::Vector& value, double surprise, std::uint64_t step,
    double confidence, const std::string& provenance, DamConflictPolicy policy,
    DamConflictInfo* out_info) {
  if (key.size() != cfg_.key_dim || value.size() != cfg_.value_dim) {
    throw std::invalid_argument("DenseAssociativeMemory::store_episodic dimension mismatch");
  }
  if (!key.is_finite() || !value.is_finite() || !std::isfinite(surprise) ||
      !std::isfinite(confidence)) {
    throw std::invalid_argument("DenseAssociativeMemory::store_episodic non-finite input");
  }
  const double clamped_conf = std::clamp(confidence, 0.0, 1.0);
  const math::Vector norm_key = normalize_copy(key);
  const double key_norm = math::l2_norm(key.span());

  for (auto& existing : records_) {
    const double cos_sim = math::dot(existing.key_pattern.span(), norm_key.span());
    if (cos_sim > 0.9999) {
      double diff_sq = 0.0;
      for (std::size_t i = 0; i < key.size(); ++i) {
        const double d = existing.raw_key_pattern[i] - key[i];
        diff_sq += d * d;
      }
      if (std::sqrt(diff_sq) <= 1e-6 * (1.0 + key_norm)) {
        auto& hist = version_history_[existing.id];
        if (hist.empty()) {
          DamVersionEntry base;
          base.version = existing.version;
          base.value_pattern = existing.value_pattern;
          base.surprise_score = existing.surprise_score;
          base.confidence = existing.confidence;
          base.timestamp_step = existing.timestamp_step;
          base.observation_count = existing.observation_count;
          base.provenance = existing.provenance;
          base.active = true;
          base.is_current = true;
          base.role = existing.has_conflict ? DamVersionRole::Current : DamVersionRole::Current;
          base.protected_conflict = existing.has_conflict;
          base.retention_priority =
              compute_retention_priority(base.confidence, base.surprise_score, base.observation_count);
          record_independent_source(base, base.provenance, base.confidence);
          hist.push_back(std::move(base));
        }

        const double val_norm = std::max(math::l2_norm(value.span()),
                                         math::l2_norm(existing.value_pattern.span()));
        const double l2_delta = compute_l2_delta(existing.value_pattern, value);
        const double val_cos = compute_value_cosine(existing.value_pattern, value);
        const bool same_val = (l2_delta <= cfg_.conflict_value_tol * (1.0 + val_norm));

        // Also check if incoming value matches any previously stored version (repeated observation)
        int matched_hist_idx = -1;
        for (std::size_t vi = 0; vi < hist.size(); ++vi) {
          const double vn = std::max(math::l2_norm(value.span()),
                                     math::l2_norm(hist[vi].value_pattern.span()));
          if (compute_l2_delta(hist[vi].value_pattern, value) <=
              cfg_.conflict_value_tol * (1.0 + vn)) {
            matched_hist_idx = static_cast<int>(vi);
            break;
          }
        }

        DamConflictInfo info;
        info.record_id = existing.id;
        info.value_cosine = val_cos;
        info.value_l2_delta = l2_delta;
        info.history_truncated = (rec_truncated_reasons_.find(existing.id) != rec_truncated_reasons_.end());
        info.truncation_reason = truncation_reason(existing.id);

        if (same_val || matched_hist_idx >= 0) {
          info.exact_duplicate = true;
          info.conflict_detected = existing.has_conflict;
          info.status = existing.has_conflict ? "CONFLICT_UNRESOLVED" : "REINFORCED";
          info.resolution_basis =
              same_val ? "identical_value_reinforced" : "matched_prior_version_reinforced";
          if (matched_hist_idx >= 0) {
            auto& entry = hist[static_cast<std::size_t>(matched_hist_idx)];
            ++entry.observation_count;
            const bool added_indep = record_independent_source(entry, provenance, clamped_conf);
            entry.surprise_score = std::max(entry.surprise_score, surprise);
            const double blend_w = added_indep ? 0.50 : 0.25;
            entry.confidence = std::clamp(
                1.0 - (1.0 - entry.confidence) * (1.0 - blend_w * clamped_conf), 0.0, 1.0);
            entry.timestamp_step = step;
            entry.retention_priority =
                compute_retention_priority(entry.confidence, entry.surprise_score, entry.observation_count);
            if (same_val) {
              existing.confidence = entry.confidence;
              existing.surprise_score = std::max(existing.surprise_score, surprise);
              existing.timestamp_step = step;
              existing.observation_count = entry.observation_count;
            }
          }
          info.version_count = hist.size();
          info.versions_retained = hist.size();
          if (out_info) *out_info = info;
          return existing.id;
        }

        // Distinct conflicting value for the exact same key: NEVER silently discard old or protected versions!
        ++total_versions_seen_;
        ++rec_total_seen_versions_[existing.id];
        const bool is_contradiction =
            (val_cos < cfg_.contradiction_cos_thresh) ||
            (cfg_.value_dim == 1 && existing.value_pattern[0] * value[0] < -1e-9);

        // Protect currently active version when entering/continuing an unresolved conflict.
        for (auto& h : hist) {
          if (h.active || h.is_current) {
            h.active = true;
            h.is_current = true;
            h.role = DamVersionRole::Current;
            h.protected_conflict = true;
          } else if (h.protected_conflict) {
            h.role = DamVersionRole::ConflictCandidate;
          } else {
            h.role = DamVersionRole::Historical;
          }
        }

        // Enforce max_versions_per_key explicitly without silent erasure of Current or ConflictCandidate entries.
        std::size_t evicted_delta = 0;
        if (hist.size() >= cfg_.max_versions_per_key) {
          // 1) First look for an unprotected Historical version (not current, not part of active unresolved conflict).
          std::size_t drop_idx = hist.size();
          double min_prio = std::numeric_limits<double>::infinity();
          std::uint64_t oldest_step = std::numeric_limits<std::uint64_t>::max();
          for (std::size_t vi = 0; vi < hist.size(); ++vi) {
            const auto& h = hist[vi];
            if (h.active || h.is_current || h.protected_conflict || h.role != DamVersionRole::Historical) {
              continue;
            }
            if (h.retention_priority < min_prio ||
                (std::abs(h.retention_priority - min_prio) <= 1e-12 && h.timestamp_step < oldest_step)) {
              min_prio = h.retention_priority;
              oldest_step = h.timestamp_step;
              drop_idx = vi;
            }
          }

          if (drop_idx < hist.size()) {
            hist.erase(hist.begin() + static_cast<std::ptrdiff_t>(drop_idx));
            evicted_delta = 1;
            ++versions_evicted_;
            ++rec_evicted_versions_[existing.id];
            rec_truncated_reasons_[existing.id] = "evicted_oldest_historical_version";
          } else if (cfg_.overflow_policy == DamOverflowPolicy::CompactLowestPriorityCandidate &&
                     hist.size() >= 2) {
            // Opt-in compaction when all remaining entries are protected candidates: preserve Current!
            std::size_t compact_idx = hist.size();
            double min_c_prio = std::numeric_limits<double>::infinity();
            std::uint64_t min_c_step = std::numeric_limits<std::uint64_t>::max();
            for (std::size_t vi = 0; vi < hist.size(); ++vi) {
              const auto& h = hist[vi];
              if (h.active || h.is_current) continue;
              if (h.retention_priority < min_c_prio ||
                  (std::abs(h.retention_priority - min_c_prio) <= 1e-12 && h.timestamp_step < min_c_step)) {
                min_c_prio = h.retention_priority;
                min_c_step = h.timestamp_step;
                compact_idx = vi;
              }
            }
            if (compact_idx < hist.size()) {
              hist.erase(hist.begin() + static_cast<std::ptrdiff_t>(compact_idx));
              evicted_delta = 1;
              ++versions_evicted_;
              ++rec_evicted_versions_[existing.id];
              rec_truncated_reasons_[existing.id] = "compacted_lowest_priority_conflict_candidate";
            }
          } else {
            // Reject cleanly without overwriting or dropping protected unresolved conflict entries!
            ++versions_rejected_;
            ++rec_rejected_versions_[existing.id];
            rec_truncated_reasons_[existing.id] = "version_capacity_full_all_protected";
            info.version_count = hist.size();
            info.versions_retained = hist.size();
            info.versions_evicted_delta = 0;
            info.versions_rejected_delta = 1;
            info.conflict_detected = true;
            info.contradiction_detected = is_contradiction;
            info.active_value_changed = false;
            info.rejected = true;
            info.history_truncated = true;
            info.status = "REJECTED_CAPACITY";
            info.resolution_basis = "protected_conflict_history_full";
            info.truncation_reason = "version_capacity_full_all_protected";
            if (out_info) *out_info = info;
            return existing.id;
          }
        }

        const std::uint64_t new_ver = existing.version + 1;
        existing.version = new_ver;
        existing.has_conflict = true;

        DamVersionEntry next_entry;
        next_entry.version = new_ver;
        next_entry.value_pattern = value;
        next_entry.surprise_score = surprise;
        next_entry.confidence = clamped_conf;
        next_entry.timestamp_step = step;
        next_entry.observation_count = 1;
        next_entry.provenance = provenance;
        next_entry.active = false;
        next_entry.is_current = false;
        next_entry.role = DamVersionRole::ConflictCandidate;
        next_entry.protected_conflict = true;
        next_entry.retention_priority = compute_retention_priority(clamped_conf, surprise, 1);
        record_independent_source(next_entry, provenance, clamped_conf);

        // Provisional active update only under explicit legacy high-surprise policy,
        // while keeping existing.has_conflict = true and preserving old versions in history.
        bool changed_active = false;
        std::string basis = "preserved_anchored_unresolved";
        if (policy == DamConflictPolicy::UpdateIfHigherSurprise &&
            surprise > existing.surprise_score * 1.5) {
          for (auto& h : hist) {
            h.active = false;
            h.is_current = false;
            if (h.protected_conflict) h.role = DamVersionRole::ConflictCandidate;
          }
          next_entry.active = true;
          next_entry.is_current = true;
          next_entry.role = DamVersionRole::Current;
          existing.value_pattern = value;
          existing.raw_key_pattern = key;
          existing.surprise_score = surprise;
          existing.confidence = clamped_conf;
          existing.timestamp_step = step;
          existing.provenance = provenance;
          changed_active = true;
          basis = "legacy_high_surprise_provisional_keep_unresolved";
        } else {
          // Keep existing surprise ceiling updated without destroying anchored value
          existing.surprise_score = std::max(existing.surprise_score, surprise);
        }

        hist.push_back(std::move(next_entry));

        double min_c = 1.0, max_c = 0.0;
        for (const auto& h : hist) {
          min_c = std::min(min_c, h.confidence);
          max_c = std::max(max_c, h.confidence);
        }
        resolution_reasons_[existing.id] = basis;

        info.version_count = hist.size();
        info.versions_retained = hist.size();
        info.versions_evicted_delta = evicted_delta;
        info.versions_rejected_delta = 0;
        info.conflict_detected = true;
        info.contradiction_detected = is_contradiction;
        info.active_value_changed = changed_active;
        info.history_truncated = (rec_truncated_reasons_.find(existing.id) != rec_truncated_reasons_.end());
        info.truncation_reason = truncation_reason(existing.id);
        info.confidence_spread = std::max(0.0, max_c - min_c);
        info.status = "CONFLICT_UNRESOLVED";
        info.resolution_basis = basis;
        if (out_info) *out_info = info;
        return existing.id;
      }
    }
  }

  // Inserting a brand-new pattern key: enforce bounded pattern storage without silently evicting unresolved conflicts.
  std::size_t evict_idx = records_.size();
  if (records_.size() >= cfg_.max_patterns) {
    double min_score = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < records_.size(); ++i) {
      if (records_[i].has_conflict) continue;  // Never silently evict unresolved conflict records!
      const std::uint64_t age =
          (step >= records_[i].timestamp_step) ? (step - records_[i].timestamp_step) : 0ULL;
      const double age_penalty = 1e-4 * static_cast<double>(age);
      const double score = records_[i].surprise_score - age_penalty;
      if (score < min_score) {
        min_score = score;
        evict_idx = i;
      }
    }
    if (evict_idx >= records_.size()) {
      ++patterns_rejected_;
      if (out_info) {
        DamConflictInfo info;
        info.record_id = 0;
        info.version_count = 0;
        info.versions_retained = 0;
        info.rejected = true;
        info.status = "REJECTED_CAPACITY";
        info.resolution_basis = "pattern_capacity_full_all_protected";
        info.truncation_reason = "pattern_capacity_full_all_protected";
        *out_info = info;
      }
      return 0ULL;
    }
  }

  arch::EpisodicRecord rec;
  rec.id = next_id_++;
  rec.key_pattern = norm_key;
  rec.raw_key_pattern = key;
  rec.value_pattern = value;
  rec.surprise_score = surprise;
  rec.confidence = clamped_conf;
  rec.version = 1;
  rec.observation_count = 1;
  rec.timestamp_step = step;
  rec.provenance = provenance;
  rec.has_conflict = false;

  DamVersionEntry init_ver;
  init_ver.version = 1;
  init_ver.value_pattern = value;
  init_ver.surprise_score = surprise;
  init_ver.confidence = clamped_conf;
  init_ver.timestamp_step = step;
  init_ver.observation_count = 1;
  init_ver.provenance = provenance;
  init_ver.active = true;
  init_ver.is_current = true;
  init_ver.role = DamVersionRole::Current;
  init_ver.protected_conflict = false;
  init_ver.retention_priority = compute_retention_priority(clamped_conf, surprise, 1);
  record_independent_source(init_ver, provenance, clamped_conf);

  const std::uint64_t inserted_id = rec.id;
  if (records_.size() < cfg_.max_patterns) {
    records_.push_back(std::move(rec));
  } else {
    const std::uint64_t evicted_id = records_[evict_idx].id;
    auto ev_it = version_history_.find(evicted_id);
    if (ev_it != version_history_.end()) {
      versions_evicted_ += ev_it->second.size();
    }
    ++patterns_evicted_;
    version_history_.erase(evicted_id);
    resolution_reasons_.erase(evicted_id);
    rec_total_seen_versions_.erase(evicted_id);
    rec_evicted_versions_.erase(evicted_id);
    rec_rejected_versions_.erase(evicted_id);
    rec_truncated_reasons_.erase(evicted_id);
    records_[evict_idx] = std::move(rec);
  }
  version_history_[inserted_id] = {std::move(init_ver)};
  ++total_versions_seen_;
  rec_total_seen_versions_[inserted_id] = 1;
  rec_evicted_versions_[inserted_id] = 0;
  rec_rejected_versions_[inserted_id] = 0;

  if (out_info) {
    DamConflictInfo info;
    info.record_id = inserted_id;
    info.version_count = 1;
    info.versions_retained = 1;
    info.status = "NEW";
    info.resolution_basis = "initial_encoding";
    *out_info = info;
  }
  return inserted_id;
}

double DenseAssociativeMemory::log_abs_energy(const math::Vector& normalized_state) const {
  if (normalized_state.size() != cfg_.key_dim) {
    throw std::invalid_argument("DenseAssociativeMemory::log_abs_energy dimension mismatch");
  }
  if (!normalized_state.is_finite()) {
    throw std::invalid_argument("DenseAssociativeMemory::log_abs_energy non-finite input");
  }
  if (records_.empty()) {
    return -std::numeric_limits<double>::infinity();
  }
  const double p = static_cast<double>(cfg_.poly_power);
  double max_overlap = 0.0;
  for (const auto& rec : records_) {
    const double overlap = math::dot(rec.key_pattern.span(), normalized_state.span());
    if (!std::isfinite(overlap)) {
      throw std::overflow_error("DenseAssociativeMemory::log_abs_energy non-finite overlap");
    }
    if (overlap > max_overlap) {
      max_overlap = overlap;
    }
  }
  if (max_overlap <= 0.0) {
    return -std::numeric_limits<double>::infinity();
  }
  // Factor out max_overlap in log-space:
  // log(sum_mu o_mu^p) = p * log(max_overlap) + log(sum_mu exp(p * log(o_mu / max_overlap)))
  // Every exponent is <= 0, eliminating both overflow and intermediate underflow!
  double ratio_sum = 0.0;
  for (const auto& rec : records_) {
    const double overlap = math::dot(rec.key_pattern.span(), normalized_state.span());
    if (overlap <= 0.0) {
      continue;
    }
    const double log_ratio = p * std::log(overlap / max_overlap);
    if (log_ratio > -740.0) {
      ratio_sum += std::exp(log_ratio);
    }
  }
  if (ratio_sum <= 0.0) {
    return -std::numeric_limits<double>::infinity();
  }
  return p * std::log(max_overlap) + std::log(ratio_sum) - std::log(p);
}

double DenseAssociativeMemory::energy(const math::Vector& normalized_state) const {
  const double log_abs = log_abs_energy(normalized_state);
  if (!std::isfinite(log_abs)) {
    return 0.0;
  }
  const double max_log = std::log(std::numeric_limits<double>::max());
  if (log_abs >= max_log) {
    return -std::numeric_limits<double>::max();
  }
  const double min_log = std::log(std::numeric_limits<double>::min());
  if (log_abs <= min_log) {
    return 0.0;
  }
  return -std::exp(log_abs);
}

bool DenseAssociativeMemory::recall_full(const math::Vector& query, math::Vector& out_key,
                                         math::Vector& out_value, double& out_energy,
                                         double& out_best_cos) const {
  const auto res = recall_detailed(query);
  out_key = res.key;
  out_energy = res.energy;
  out_best_cos = res.best_cos;
  if (!res.found) {
    if (out_value.size() != cfg_.value_dim) {
      out_value = math::Vector(cfg_.value_dim, 0.0);
    } else {
      out_value.zero();
    }
    return false;
  }
  out_value = res.value;
  return true;
}

DamRetrievalResult DenseAssociativeMemory::recall_detailed(const math::Vector& query) const {
  if (query.size() != cfg_.key_dim) {
    throw std::invalid_argument("DenseAssociativeMemory::recall_full dimension mismatch");
  }
  if (!query.is_finite()) {
    throw std::invalid_argument("DenseAssociativeMemory::recall_full non-finite query");
  }
  DamRetrievalResult out;
  if (records_.empty()) {
    return out;
  }

  math::Vector state = normalize_copy(query);
  math::Vector grad_accum(cfg_.key_dim, 0.0);
  const std::size_t M = records_.size();
  std::vector<double> overlaps(M, 0.0);

  auto compute_margin_beta = [&](double& out_best, double& out_second,
                                 std::size_t& out_best_idx) -> double {
    double c1 = -std::numeric_limits<double>::infinity();
    double c2 = -std::numeric_limits<double>::infinity();
    std::size_t b_idx = 0;
    for (std::size_t i = 0; i < M; ++i) {
      if (overlaps[i] > c1) {
        c2 = c1;
        c1 = overlaps[i];
        b_idx = i;
      } else if (overlaps[i] > c2) {
        c2 = overlaps[i];
      }
    }
    out_best = c1;
    out_second = std::isfinite(c2) ? c2 : 0.0;
    out_best_idx = b_idx;
    if (M <= 1 || !std::isfinite(c2)) {
      return static_cast<double>(cfg_.poly_power) * 4.0;
    }
    const double gap = std::max(0.015, c1 - c2);
    const double scale = static_cast<double>(cfg_.poly_power) *
                         std::log(std::max(4.0, static_cast<double>(M)));
    return std::min(512.0, scale / gap);
  };

  // Energy minimization dynamics:
  // - For classical p == 2: classical linear Hopfield update (max(0, xi . s))
  // - For DAM p > 2: margin-adaptive LogSumExp Hopfield energy prevents clustered-distractor collapse
  const std::size_t grad_pow = cfg_.poly_power - 1;
  for (std::size_t step = 0; step < cfg_.recall_steps; ++step) {
    grad_accum.zero();
    for (std::size_t i = 0; i < M; ++i) {
      overlaps[i] = math::dot(records_[i].key_pattern.span(), state.span());
    }
    if (cfg_.poly_power == 2) {
      for (std::size_t i = 0; i < M; ++i) {
        const double w = fast_pos_pow(overlaps[i], grad_pow);
        if (w > 0.0) {
          math::axpy(w, records_[i].key_pattern.span(), grad_accum.span());
        }
      }
    } else {
      double best_c = 0.0, second_c = 0.0;
      std::size_t best_idx = 0;
      const double beta = compute_margin_beta(best_c, second_c, best_idx);
      for (std::size_t i = 0; i < M; ++i) {
        if (overlaps[i] <= 0.0) continue;
        const double exponent = beta * (overlaps[i] - best_c);
        if (exponent > -40.0) {
          const double w = std::exp(exponent);
          math::axpy(w, records_[i].key_pattern.span(), grad_accum.span());
        }
      }
    }
    const double g_norm = math::l2_norm(grad_accum.span());
    if (g_norm < 1e-12) {
      break;
    }
    const double step_sz = cfg_.recall_step_size / (1.0 + 0.15 * static_cast<double>(step));
    math::Vector next_state = state;
    math::axpy(step_sz / g_norm, grad_accum.span(), next_state.span());
    next_state = normalize_copy(next_state);
    double move_sq = 0.0;
    for (std::size_t d = 0; d < cfg_.key_dim; ++d) {
      const double diff = next_state[d] - state[d];
      move_sq += diff * diff;
    }
    state = std::move(next_state);
    if (std::sqrt(move_sq) < 1e-6) {
      break;
    }
  }

  out.key = state;
  out.log_abs_energy = log_abs_energy(state);
  out.energy = energy(state);

  for (std::size_t i = 0; i < M; ++i) {
    overlaps[i] = math::dot(records_[i].key_pattern.span(), state.span());
  }
  double best_cos = -1.0, second_cos = 0.0;
  std::size_t best_idx = 0;
  const double beta = compute_margin_beta(best_cos, second_cos, best_idx);
  out.best_cos = best_cos;
  out.second_cos = second_cos;
  out.margin = (M >= 2) ? std::max(0.0, best_cos - second_cos) : std::max(0.0, best_cos);
  if (best_cos < cfg_.min_recall_similarity) {
    out.conflict_status = "NO_MATCH";
    return out;
  }

  // Radial disambiguation: when multiple patterns lie on nearly collinear rays
  // (e.g., [0.5,...], [8,...], [16,...]), tie-break and evaluate ambiguity using Euclidean distance.
  const double q_norm = math::l2_norm(query.span());
  std::vector<double> rad_d2(M, std::numeric_limits<double>::infinity());
  double best_rad_d2 = std::numeric_limits<double>::infinity();
  double second_rad_d2 = std::numeric_limits<double>::infinity();
  std::size_t near_collinear_count = 0;
  for (std::size_t i = 0; i < M; ++i) {
    if (best_cos - overlaps[i] <= 5e-3 && records_[i].raw_key_pattern.size() == cfg_.key_dim) {
      double d2 = 0.0;
      for (std::size_t d = 0; d < cfg_.key_dim; ++d) {
        const double diff = query[d] - records_[i].raw_key_pattern[d];
        d2 += diff * diff;
      }
      rad_d2[i] = d2;
      ++near_collinear_count;
      if (d2 < best_rad_d2) {
        second_rad_d2 = best_rad_d2;
        best_rad_d2 = d2;
        best_idx = i;
      } else if (d2 < second_rad_d2) {
        second_rad_d2 = d2;
      }
    }
  }

  const auto& best_rec = records_[best_idx];
  out.found = true;
  out.matched_id = best_rec.id;
  out.current_version = current_version(best_rec.id);
  out.raw_key = best_rec.raw_key_pattern;
  out.has_conflict = best_rec.has_conflict;

  const double best_key_norm =
      best_rec.raw_key_pattern.empty() ? 1.0 : math::l2_norm(best_rec.raw_key_pattern.span());
  const double rad_scale = std::max({1.0, q_norm, best_key_norm});
  double radial_rel_gap = 0.0;
  if (near_collinear_count >= 2 && std::isfinite(best_rad_d2) && std::isfinite(second_rad_d2)) {
    radial_rel_gap = (std::sqrt(second_rad_d2) - std::sqrt(best_rad_d2)) / rad_scale;
  }
  const bool radial_disambiguated = (radial_rel_gap > 0.25);

  out.ambiguous = (M >= 2 && second_cos >= cfg_.min_recall_similarity &&
                   out.margin < cfg_.ambiguity_margin && !radial_disambiguated);

  auto hit_it = version_history_.find(best_rec.id);
  if (hit_it != version_history_.end()) {
    out.versions = hit_it->second;
    out.version_count = out.versions.size();
  } else {
    out.version_count = 1;
  }
  {
    auto sit = rec_total_seen_versions_.find(best_rec.id);
    out.total_seen_versions = (sit != rec_total_seen_versions_.end()) ? sit->second : out.version_count;
    auto eit = rec_evicted_versions_.find(best_rec.id);
    out.evicted_versions = (eit != rec_evicted_versions_.end()) ? eit->second : 0;
    auto rit = rec_rejected_versions_.find(best_rec.id);
    out.rejected_versions = (rit != rec_rejected_versions_.end()) ? rit->second : 0;
    out.history_truncated = is_history_truncated(best_rec.id);
    out.truncation_reason = truncation_reason(best_rec.id);
    out.resolution_reason = resolution_reason(best_rec.id);
  }

  if (out.has_conflict && out.versions.size() >= 2) {
    for (std::size_t i = 0; i < out.versions.size(); ++i) {
      for (std::size_t j = i + 1; j < out.versions.size(); ++j) {
        const double vc = compute_value_cosine(out.versions[i].value_pattern,
                                               out.versions[j].value_pattern);
        if (vc < cfg_.contradiction_cos_thresh ||
            (cfg_.value_dim == 1 &&
             out.versions[i].value_pattern[0] * out.versions[j].value_pattern[0] < -1e-9)) {
          out.contradiction = true;
          break;
        }
      }
      if (out.contradiction) break;
    }
    out.conflict_status = "CONFLICT_UNRESOLVED";
    // Do NOT silently blend conflicting values across neighbors or versions.
    out.value = best_rec.value_pattern;
  } else if (radial_disambiguated) {
    out.value = math::Vector(cfg_.value_dim, 0.0);
    double weight_sum = 0.0;
    const double scale2 = rad_scale * rad_scale;
    for (std::size_t i = 0; i < M; ++i) {
      if (overlaps[i] <= 0.0 || !std::isfinite(rad_d2[i])) continue;
      const double exponent = beta * (overlaps[i] - best_cos);
      const double rad_pen = 16.0 * std::max(0.0, rad_d2[i] - best_rad_d2) / scale2;
      if (exponent - rad_pen > -40.0) {
        const double w = std::exp(exponent - rad_pen);
        math::axpy(w, records_[i].value_pattern.span(), out.value.span());
        weight_sum += w;
      }
    }
    if (weight_sum > 1e-12) {
      const double inv = 1.0 / weight_sum;
      for (std::size_t i = 0; i < out.value.size(); ++i) {
        out.value[i] *= inv;
      }
    } else {
      out.value = best_rec.value_pattern;
    }
    out.conflict_status = "CLEAR";
  } else {
    out.value = math::Vector(cfg_.value_dim, 0.0);
    double weight_sum = 0.0;
    if (cfg_.poly_power == 2) {
      for (std::size_t i = 0; i < M; ++i) {
        const double w = fast_pos_pow(overlaps[i], grad_pow);
        if (w > 0.0) {
          math::axpy(w, records_[i].value_pattern.span(), out.value.span());
          weight_sum += w;
        }
      }
    } else {
      for (std::size_t i = 0; i < M; ++i) {
        if (overlaps[i] <= 0.0) continue;
        const double exponent = beta * (overlaps[i] - best_cos);
        if (exponent > -40.0) {
          const double w = std::exp(exponent);
          math::axpy(w, records_[i].value_pattern.span(), out.value.span());
          weight_sum += w;
        }
      }
    }
    if (weight_sum > 1e-12) {
      const double inv = 1.0 / weight_sum;
      for (std::size_t i = 0; i < out.value.size(); ++i) {
        out.value[i] *= inv;
      }
    } else {
      out.value = best_rec.value_pattern;
    }
    out.conflict_status = out.ambiguous ? "AMBIGUOUS" : "CLEAR";
  }

  const double eff_margin =
      radial_disambiguated ? std::max(out.margin, std::clamp(radial_rel_gap, 0.0, 1.0)) : out.margin;
  const double margin_factor =
      (M >= 2) ? std::clamp(eff_margin / std::max(0.04, cfg_.ambiguity_margin), 0.15, 1.0) : 1.0;
  double conf = best_rec.confidence * std::clamp(best_cos, 0.0, 1.0) * margin_factor;
  if (out.has_conflict) {
    conf *= 0.25;
  } else if (out.ambiguous) {
    conf *= 0.6;
  }
  out.confidence = std::clamp(conf, 0.0, 1.0);
  return out;
}

DamEvidenceSupport DenseAssociativeMemory::recall_evidence_summary(
    const math::Vector& query,
    double min_cos,
    double max_radial_rel_dist) const {
  DamEvidenceSupport sup;
  const auto det = recall_detailed(query);
  sup.best_cos = det.best_cos;
  if (!det.found || det.raw_key.size() != cfg_.key_dim) {
    return sup;
  }
  const double key_norm = std::max(1.0, math::l2_norm(det.raw_key.span()));
  const double rad_dist = compute_l2_delta(query, det.raw_key);
  sup.radial_rel_dist = rad_dist / key_norm;
  sup.radial_ood = (sup.radial_rel_dist > max_radial_rel_dist);
  sup.matched_id = det.matched_id;
  sup.raw_key = det.raw_key;
  sup.has_conflict = det.has_conflict;
  sup.contradiction = det.contradiction;
  sup.ambiguous = det.ambiguous;
  if (det.best_cos < min_cos) {
    return sup;
  }
  sup.found = true;
  sup.consensus_value = det.value;

  const DamVersionEntry* cur = nullptr;
  for (const auto& v : det.versions) {
    if (v.is_current || v.active) {
      cur = &v;
      break;
    }
  }
  if (!cur && !det.versions.empty()) {
    cur = &det.versions.front();
  }
  if (cur) {
    sup.observation_count = static_cast<std::size_t>(cur->observation_count);
    sup.independent_sources = cur->independent_sources;
    if (sup.independent_sources.empty() && is_verifiable_dam_source(cur->provenance)) {
      sup.independent_sources.push_back(cur->provenance);
    }
    sup.independent_source_count = sup.independent_sources.size();
    sup.duplicate_count = (sup.observation_count > sup.independent_source_count)
                              ? (sup.observation_count - sup.independent_source_count)
                              : 0;
    if (!cur->independent_source_confidences.empty()) {
      double s = 0.0;
      double mn = 1.0;
      double mx = 0.0;
      for (double c : cur->independent_source_confidences) {
        s += c;
        mn = std::min(mn, c);
        mx = std::max(mx, c);
      }
      sup.mean_confidence = s / static_cast<double>(cur->independent_source_confidences.size());
      sup.min_confidence = mn;
      sup.max_confidence = mx;
    } else {
      sup.mean_confidence = cur->confidence;
      sup.min_confidence = cur->confidence;
      sup.max_confidence = cur->confidence;
    }
  }
  return sup;
}

bool DenseAssociativeMemory::resolve_conflict(std::uint64_t record_id,
                                              std::uint64_t selected_version,
                                              const std::string& reason) {
  auto hist_it = version_history_.find(record_id);
  if (hist_it == version_history_.end()) {
    return false;
  }
  auto& hist = hist_it->second;
  std::size_t sel_idx = hist.size();
  for (std::size_t i = 0; i < hist.size(); ++i) {
    if (hist[i].version == selected_version) {
      sel_idx = i;
      break;
    }
  }
  if (sel_idx >= hist.size()) {
    return false;
  }
  for (auto& rec : records_) {
    if (rec.id == record_id) {
      const std::string eff_reason = reason.empty() ? "explicit_resolution" : reason;
      for (auto& h : hist) {
        const bool was_conflict_or_active = (h.role == DamVersionRole::ConflictCandidate ||
                                             h.protected_conflict || h.is_current || h.active);
        h.active = false;
        h.is_current = false;
        h.role = DamVersionRole::Historical;
        h.protected_conflict = false;
        if (was_conflict_or_active && h.version != selected_version) {
          h.rejected = true;
          h.resolution_note = "rejected_in_favor_of_v" + std::to_string(selected_version) +
                              ": " + eff_reason;
        }
      }
      hist[sel_idx].active = true;
      hist[sel_idx].is_current = true;
      hist[sel_idx].role = DamVersionRole::Current;
      hist[sel_idx].protected_conflict = false;
      hist[sel_idx].rejected = false;
      hist[sel_idx].resolution_note = "selected_v" + std::to_string(selected_version) +
                                      ": " + eff_reason;
      rec.value_pattern = hist[sel_idx].value_pattern;
      rec.confidence = hist[sel_idx].confidence;
      rec.surprise_score = hist[sel_idx].surprise_score;
      rec.provenance = hist[sel_idx].provenance;
      rec.has_conflict = false;
      resolution_reasons_[record_id] = eff_reason;
      return true;
    }
  }
  return false;
}

std::uint64_t DenseAssociativeMemory::current_version(std::uint64_t record_id) const noexcept {
  const auto it = version_history_.find(record_id);
  if (it == version_history_.end() || it->second.empty()) {
    return 0;
  }
  for (const auto& h : it->second) {
    if (h.is_current || h.active) {
      return h.version;
    }
  }
  return it->second.back().version;
}

std::vector<DamVersionEntry> DenseAssociativeMemory::version_history(
    std::uint64_t record_id) const {
  auto it = version_history_.find(record_id);
  if (it == version_history_.end()) {
    return {};
  }
  return it->second;
}

bool DenseAssociativeMemory::get_version(std::uint64_t record_id, std::uint64_t version,
                                         DamVersionEntry& out_entry) const {
  auto it = version_history_.find(record_id);
  if (it == version_history_.end()) {
    return false;
  }
  for (const auto& entry : it->second) {
    if (entry.version == version) {
      out_entry = entry;
      return true;
    }
  }
  return false;
}

std::size_t DenseAssociativeMemory::conflict_count() const noexcept {
  std::size_t cnt = 0;
  for (const auto& rec : records_) {
    if (rec.has_conflict) ++cnt;
  }
  return cnt;
}

std::size_t DenseAssociativeMemory::total_version_count() const noexcept {
  std::size_t total = 0;
  for (const auto& [_, hist] : version_history_) {
    total += hist.size();
  }
  return total;
}

DamRetentionStats DenseAssociativeMemory::retention_stats() const noexcept {
  DamRetentionStats s;
  s.pattern_count = records_.size();
  s.total_versions_retained = total_version_count();
  s.total_versions_seen = total_versions_seen_;
  s.versions_evicted = versions_evicted_;
  s.versions_rejected = versions_rejected_;
  s.patterns_evicted = patterns_evicted_;
  s.patterns_rejected = patterns_rejected_;
  s.truncated_record_count = rec_truncated_reasons_.size();
  s.unresolved_conflict_count = conflict_count();
  return s;
}

bool DenseAssociativeMemory::is_history_truncated(std::uint64_t record_id) const noexcept {
  return rec_truncated_reasons_.find(record_id) != rec_truncated_reasons_.end();
}

std::string DenseAssociativeMemory::truncation_reason(std::uint64_t record_id) const {
  auto it = rec_truncated_reasons_.find(record_id);
  return (it != rec_truncated_reasons_.end()) ? it->second : "";
}

std::string DenseAssociativeMemory::resolution_reason(std::uint64_t record_id) const {
  auto it = resolution_reasons_.find(record_id);
  return (it != resolution_reasons_.end()) ? it->second : "";
}

bool DenseAssociativeMemory::retrieve_associative(const math::Vector& query,
                                                  math::Vector& out_recalled) const {
  math::Vector dummy_key;
  double dummy_e = 0.0;
  double dummy_cos = 0.0;
  return recall_full(query, dummy_key, out_recalled, dummy_e, dummy_cos);
}

void DenseAssociativeMemory::clear() {
  records_.clear();
  version_history_.clear();
  resolution_reasons_.clear();
  rec_total_seen_versions_.clear();
  rec_evicted_versions_.clear();
  rec_rejected_versions_.clear();
  rec_truncated_reasons_.clear();
  total_versions_seen_ = 0;
  versions_evicted_ = 0;
  versions_rejected_ = 0;
  patterns_evicted_ = 0;
  patterns_rejected_ = 0;
  next_id_ = 1;
}

ComplementaryLearningSystem::ComplementaryLearningSystem(
    const DamConfig& dam_cfg, const neural::PredictiveCodingConfig& pc_cfg, std::uint64_t seed)
    : dam_(dam_cfg), pc_(pc_cfg), rng_(seed) {}

double ComplementaryLearningSystem::learn_experience(const math::Vector& input,
                                                     const math::Vector& target, double pc_lr,
                                                     std::size_t replay_samples,
                                                     std::uint64_t step) {
  return learn_experience_ex(input, target, pc_lr, replay_samples, step, true, nullptr);
}

double ComplementaryLearningSystem::learn_experience_ex(const math::Vector& input,
                                                        const math::Vector& target, double pc_lr,
                                                        std::size_t replay_samples,
                                                        std::uint64_t step,
                                                        bool allow_dam_write,
                                                        std::uint64_t* out_dam_record_id) {
  if (out_dam_record_id) {
    *out_dam_record_id = 0;
  }
  // 1) Measure initial prediction surprise before updating neocortex
  math::Vector pred(target.size());
  pc_.predict(input, pred);
  math::Vector err(target.size());
  math::sub(target.span(), pred.span(), err.span());
  const double surprise = math::l2_norm(err.span());

  // 2) Fast hippocampal encoding in DAM (gated cleanly for write-isolation ablations)
  if (allow_dam_write) {
    const std::uint64_t rec_id = dam_.store_episodic(input, target, surprise, step);
    if (out_dam_record_id) {
      *out_dam_record_id = rec_id;
    }
  }

  // 3) Update neocortex on current experience
  double fe = pc_.learn_step(input, target, pc_lr);

  // 4) Interleaved hippocampal replay to prevent catastrophic forgetting
  if (replay_samples > 0) {
    consolidate_replay(replay_samples, pc_lr * 0.8);
  }
  return fe;
}

double ComplementaryLearningSystem::consolidate_replay(std::size_t num_replays, double pc_lr) {
  return consolidate_replay_into(pc_, num_replays, pc_lr);
}

double ComplementaryLearningSystem::consolidate_replay_into(
    neural::PredictiveCodingNetwork& target_pc, std::size_t num_replays, double pc_lr) {
  const std::size_t count = dam_.episodic_count();
  if (count == 0 || num_replays == 0 || !std::isfinite(pc_lr) || pc_lr <= 0.0) {
    return 0.0;
  }
  double fe_total = 0.0;
  const auto& recs = dam_.records();
  // Balanced replay: interleave temporally stratified episodes (preserving earlier tasks)
  // with stochastic uniform/high-surprise samples so newer bursts do not crowd out older memories.
  const std::size_t strata = std::min(num_replays, count);
  for (std::size_t i = 0; i < num_replays; ++i) {
    std::size_t idx = 0;
    if ((i & 1U) == 0U && strata >= 2) {
      const std::size_t s_id = i % strata;
      const std::size_t lo = (s_id * count) / strata;
      const std::size_t hi = ((s_id + 1U) * count) / strata;
      const std::size_t span = std::max<std::size_t>(1, hi - lo);
      idx = lo + static_cast<std::size_t>(rng_.next_u64() % span);
    } else {
      idx = static_cast<std::size_t>(rng_.next_u64() % count);
    }
    const auto& replay_in =
        recs[idx].raw_key_pattern.empty() ? recs[idx].key_pattern : recs[idx].raw_key_pattern;
    fe_total += target_pc.learn_step(replay_in, recs[idx].value_pattern, pc_lr);
  }
  return fe_total / static_cast<double>(num_replays);
}

void ComplementaryLearningSystem::predict(const math::Vector& input, math::Vector& out_pred) {
  pc_.predict(input, out_pred);
}

bool ComplementaryLearningSystem::recall_episodic(const math::Vector& query,
                                                  math::Vector& out_val) const {
  return dam_.retrieve_associative(query, out_val);
}

}  // namespace redqueen::memory
