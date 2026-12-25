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
  arch::EpisodicRecord rec;
  rec.id = next_id_++;
  rec.key_pattern = normalize_copy(key);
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

  // Energy minimization dynamics: s_{t+1} = norm(s_t + step * sum_mu (max(0, xi_mu . s_t))^{p-1} xi_mu)
  const std::size_t grad_pow = cfg_.poly_power - 1;
  for (std::size_t step = 0; step < cfg_.recall_steps; ++step) {
    grad_accum.zero();
    for (const auto& rec : records_) {
      const double overlap = math::dot(rec.key_pattern.span(), state.span());
      const double w = fast_pos_pow(overlap, grad_pow);
      if (w > 0.0) {
        math::axpy(w, rec.key_pattern.span(), grad_accum.span());
      }
    }
    const double g_norm = math::l2_norm(grad_accum.span());
    if (g_norm < 1e-12) {
      break;
    }
    // Normalized energy gradient step keeps attractor convergence scale-invariant
    math::axpy(cfg_.recall_step_size / g_norm, grad_accum.span(), state.span());
    state = normalize_copy(state);
  }

  out_key = state;
  out_energy = energy(state);

  // Retrieve hetero-associative value using converged attractor state
  if (out_value.size() != cfg_.value_dim) {
    out_value = math::Vector(cfg_.value_dim, 0.0);
  } else {
    out_value.zero();
  }

  double weight_sum = 0.0;
  double best_cos = -1.0;
  std::size_t best_idx = 0;
  for (std::size_t i = 0; i < records_.size(); ++i) {
    const double c = math::dot(records_[i].key_pattern.span(), state.span());
    if (c > best_cos) {
      best_cos = c;
      best_idx = i;
    }
    const double w = fast_pos_pow(c, grad_pow);
    if (w > 0.0) {
      math::axpy(w, records_[i].value_pattern.span(), out_value.span());
      weight_sum += w;
    }
  }
  out_best_cos = best_cos;
  if (best_cos < cfg_.min_recall_similarity) {
    return false;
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
  const std::size_t count = dam_.episodic_count();
  if (count == 0 || num_replays == 0) {
    return 0.0;
  }
  double fe_total = 0.0;
  const auto& recs = dam_.records();
  for (std::size_t i = 0; i < num_replays; ++i) {
    const std::size_t idx = static_cast<std::size_t>(rng_.next_u64() % count);
    const auto& replay_in =
        recs[idx].raw_key_pattern.empty() ? recs[idx].key_pattern : recs[idx].raw_key_pattern;
    fe_total += pc_.learn_step(replay_in, recs[idx].value_pattern, pc_lr);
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
