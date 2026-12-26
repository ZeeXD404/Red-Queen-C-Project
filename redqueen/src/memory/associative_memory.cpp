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

}  // namespace

DenseAssociativeMemory::DenseAssociativeMemory(const DamConfig& cfg) : cfg_(cfg) {
  if (cfg_.key_dim == 0 || cfg_.value_dim == 0 || cfg_.max_patterns == 0 || cfg_.poly_power < 2) {
    throw std::invalid_argument("DenseAssociativeMemory: invalid configuration");
  }
  records_.reserve(std::min<std::size_t>(cfg_.max_patterns, 256));
}

std::uint64_t DenseAssociativeMemory::store_episodic(const math::Vector& key,
                                                     const math::Vector& value, double surprise,
                                                     std::uint64_t step) {
  if (key.size() != cfg_.key_dim || value.size() != cfg_.value_dim) {
    throw std::invalid_argument("DenseAssociativeMemory::store_episodic dimension mismatch");
  }
  if (!key.is_finite() || !value.is_finite() || !std::isfinite(surprise)) {
    throw std::invalid_argument("DenseAssociativeMemory::store_episodic non-finite input");
  }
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
        existing.value_pattern = value;
        existing.raw_key_pattern = key;
        existing.surprise_score = std::max(existing.surprise_score, surprise);
        existing.timestamp_step = step;
        return existing.id;
      }
    }
  }

  arch::EpisodicRecord rec;
  rec.id = next_id_++;
  rec.key_pattern = norm_key;
  rec.raw_key_pattern = key;
  rec.value_pattern = value;
  rec.surprise_score = surprise;
  rec.timestamp_step = step;

  const std::uint64_t inserted_id = rec.id;
  if (records_.size() < cfg_.max_patterns) {
    records_.push_back(std::move(rec));
  } else {
    // Bounded capacity eviction: replace oldest/lowest-surprise pattern
    std::size_t evict_idx = 0;
    double min_score = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < records_.size(); ++i) {
      const std::uint64_t age =
          (step >= records_[i].timestamp_step) ? (step - records_[i].timestamp_step) : 0ULL;
      const double age_penalty = 1e-4 * static_cast<double>(age);
      const double score = records_[i].surprise_score - age_penalty;
      if (score < min_score) {
        min_score = score;
        evict_idx = i;
      }
    }
    records_[evict_idx] = std::move(rec);
  }
  return inserted_id;
}

double DenseAssociativeMemory::energy(const math::Vector& normalized_state) const {
  double sum = 0.0;
  for (const auto& rec : records_) {
    const double overlap = math::dot(rec.key_pattern.span(), normalized_state.span());
    sum += fast_pos_pow(overlap, cfg_.poly_power);
  }
  return -sum / static_cast<double>(cfg_.poly_power);
}

bool DenseAssociativeMemory::recall_full(const math::Vector& query, math::Vector& out_key,
                                         math::Vector& out_value, double& out_energy,
                                         double& out_best_cos) const {
  if (query.size() != cfg_.key_dim) {
    throw std::invalid_argument("DenseAssociativeMemory::recall_full dimension mismatch");
  }
  if (!query.is_finite()) {
    throw std::invalid_argument("DenseAssociativeMemory::recall_full non-finite query");
  }
  if (records_.empty()) {
    return false;
  }

  math::Vector state = normalize_copy(query);
  math::Vector grad_accum(cfg_.key_dim, 0.0);
  const std::size_t M = records_.size();
  std::vector<double> overlaps(M, 0.0);

  auto compute_margin_beta = [&](double& out_best, std::size_t& out_best_idx) -> double {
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
      double best_c = 0.0;
      std::size_t best_idx = 0;
      const double beta = compute_margin_beta(best_c, best_idx);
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

  out_key = state;
  out_energy = energy(state);

  // Retrieve hetero-associative value using converged attractor state
  if (out_value.size() != cfg_.value_dim) {
    out_value = math::Vector(cfg_.value_dim, 0.0);
  } else {
    out_value.zero();
  }

  for (std::size_t i = 0; i < M; ++i) {
    overlaps[i] = math::dot(records_[i].key_pattern.span(), state.span());
  }
  double best_cos = -1.0;
  std::size_t best_idx = 0;
  const double beta = compute_margin_beta(best_cos, best_idx);
  out_best_cos = best_cos;
  if (best_cos < cfg_.min_recall_similarity) {
    return false;
  }

  double weight_sum = 0.0;
  if (cfg_.poly_power == 2) {
    for (std::size_t i = 0; i < M; ++i) {
      const double w = fast_pos_pow(overlaps[i], grad_pow);
      if (w > 0.0) {
        math::axpy(w, records_[i].value_pattern.span(), out_value.span());
        weight_sum += w;
      }
    }
  } else {
    for (std::size_t i = 0; i < M; ++i) {
      if (overlaps[i] <= 0.0) continue;
      const double exponent = beta * (overlaps[i] - best_cos);
      if (exponent > -40.0) {
        const double w = std::exp(exponent);
        math::axpy(w, records_[i].value_pattern.span(), out_value.span());
        weight_sum += w;
      }
    }
  }

  if (weight_sum > 1e-12) {
    const double inv = 1.0 / weight_sum;
    for (std::size_t i = 0; i < out_value.size(); ++i) {
      out_value[i] *= inv;
    }
  } else {
    std::copy(records_[best_idx].value_pattern.span().begin(),
              records_[best_idx].value_pattern.span().end(), out_value.span().begin());
  }
  return true;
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
  next_id_ = 1;
}

ComplementaryLearningSystem::ComplementaryLearningSystem(
    const DamConfig& dam_cfg, const neural::PredictiveCodingConfig& pc_cfg, std::uint64_t seed)
    : dam_(dam_cfg), pc_(pc_cfg), rng_(seed) {}

double ComplementaryLearningSystem::learn_experience(const math::Vector& input,
                                                     const math::Vector& target, double pc_lr,
                                                     std::size_t replay_samples,
                                                     std::uint64_t step) {
  // 1) Measure initial prediction surprise before updating neocortex
  math::Vector pred(target.size());
  pc_.predict(input, pred);
  math::Vector err(target.size());
  math::sub(target.span(), pred.span(), err.span());
  const double surprise = math::l2_norm(err.span());

  // 2) Fast hippocampal encoding in DAM
  dam_.store_episodic(input, target, surprise, step);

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
