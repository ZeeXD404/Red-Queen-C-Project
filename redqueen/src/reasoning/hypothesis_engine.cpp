#include "redqueen/reasoning/hypothesis_engine.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <unordered_map>

namespace redqueen::reasoning {

namespace {

bool vec_finite(const math::Vector& v, std::size_t expected_dim) noexcept {
  return v.size() == expected_dim && v.is_finite();
}

double vec_mse(const math::Vector& a, const math::Vector& b) noexcept {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(n);
}

double vec_l2_diff(const math::Vector& a, const math::Vector& b) noexcept {
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

std::string json_esc(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

double safe_log(double x) noexcept {
  return std::log(std::max(x, 1e-12));
}

void add_unique_u64(std::vector<std::uint64_t>& dst, std::uint64_t v) {
  if (v == 0) return;
  if (std::find(dst.begin(), dst.end(), v) == dst.end()) {
    dst.push_back(v);
  }
}

void add_unique_str(std::vector<std::string>& dst, const std::string& s) {
  if (s.empty()) return;
  if (std::find(dst.begin(), dst.end(), s) == dst.end()) {
    dst.push_back(s);
  }
}

bool is_abstain_decision(AbstentionDecision d) noexcept {
  return d != AbstentionDecision::Prediction &&
         d != AbstentionDecision::TentativePrediction &&
         d != AbstentionDecision::Known;
}

}  // namespace

const char* hypothesis_status_name(HypothesisStatus s) noexcept {
  switch (s) {
    case HypothesisStatus::Candidate: return "Candidate";
    case HypothesisStatus::Supported: return "Supported";
    case HypothesisStatus::WeaklySupported: return "WeaklySupported";
    case HypothesisStatus::Contradicted: return "Contradicted";
    case HypothesisStatus::Ambiguous: return "Ambiguous";
    case HypothesisStatus::Rejected: return "Rejected";
    case HypothesisStatus::Unresolved: return "Unresolved";
    case HypothesisStatus::ConfirmedWithinObservedScope: return "ConfirmedWithinObservedScope";
  }
  return "Unresolved";
}

const char* abstention_decision_name(AbstentionDecision d) noexcept {
  switch (d) {
    case AbstentionDecision::Prediction: return "Prediction";
    case AbstentionDecision::TentativePrediction: return "TentativePrediction";
    case AbstentionDecision::Ambiguous: return "Ambiguous";
    case AbstentionDecision::InsufficientEvidence: return "InsufficientEvidence";
    case AbstentionDecision::OutOfDistribution: return "OutOfDistribution";
    case AbstentionDecision::NoiseSuspected: return "NoiseSuspected";
    case AbstentionDecision::Abstain: return "Abstain";
    case AbstentionDecision::Known: return "Known";
    case AbstentionDecision::ContradictoryEvidence: return "ContradictoryEvidence";
  }
  return "Abstain";
}

const char* evidence_kind_name(EvidenceKind k) noexcept {
  switch (k) {
    case EvidenceKind::Supporting: return "Supporting";
    case EvidenceKind::Contradicting: return "Contradicting";
    case EvidenceKind::Neutral: return "Neutral";
    case EvidenceKind::Missing: return "Missing";
    case EvidenceKind::Unreliable: return "Unreliable";
    case EvidenceKind::Correlated: return "Correlated";
    case EvidenceKind::Independent: return "Independent";
  }
  return "Neutral";
}

const char* evidence_role_name(EvidenceRole r) noexcept {
  switch (r) {
    case EvidenceRole::Generation: return "Generation";
    case EvidenceRole::Fitting: return "Fitting";
    case EvidenceRole::Validation: return "Validation";
    case EvidenceRole::IndependentSupport: return "IndependentSupport";
    case EvidenceRole::Contradiction: return "Contradiction";
    case EvidenceRole::Provisional: return "Provisional";
  }
  return "Provisional";
}

const char* evidence_validation_status_name(EvidenceValidationStatus s) noexcept {
  switch (s) {
    case EvidenceValidationStatus::Provisional: return "Provisional";
    case EvidenceValidationStatus::Verified: return "Verified";
    case EvidenceValidationStatus::SelfOriginBlocked: return "SelfOriginBlocked";
    case EvidenceValidationStatus::DuplicateBlocked: return "DuplicateBlocked";
    case EvidenceValidationStatus::CorrelatedDiscounted: return "CorrelatedDiscounted";
    case EvidenceValidationStatus::Unreliable: return "Unreliable";
  }
  return "Provisional";
}

std::uint64_t HypothesisEngine::compute_pair_signature(const math::Vector& obs,
                                                       const math::Vector& outcome) noexcept {
  // Deterministic 64-bit FNV-1a over quantized (obs, outcome) for diagnostics & auto-correlation ONLY.
  std::uint64_t h = 14695981039346656037ULL;
  auto mix_vec = [&](const math::Vector& v) {
    for (std::size_t i = 0; i < v.size(); ++i) {
      const double x = std::isfinite(v[i]) ? v[i] : 0.0;
      const auto q = static_cast<std::int64_t>(std::llround(x * 1000.0));
      const auto u = static_cast<std::uint64_t>(q);
      for (int b = 0; b < 8; ++b) {
        h ^= (u >> (b * 8)) & 0xFFULL;
        h *= 1099511628211ULL;
      }
    }
    h ^= static_cast<std::uint64_t>(v.size());
    h *= 1099511628211ULL;
  };
  mix_vec(obs);
  mix_vec(outcome);
  return h;
}

std::string HypothesisEngine::content_correlation_group(const math::Vector& obs,
                                                        const math::Vector& outcome) {
  std::uint64_t sig = compute_pair_signature(obs, outcome);
  char buf[24];
  buf[0] = 'c';
  buf[1] = 'g';
  buf[2] = '_';
  if (sig == 0) {
    buf[3] = '0';
    return std::string(buf, 4);
  }
  char tmp[16];
  int len = 0;
  static constexpr char kHex[] = "0123456789abcdef";
  while (sig > 0) {
    tmp[len++] = kHex[sig & 0xFULL];
    sig >>= 4;
  }
  for (int i = 0; i < len; ++i) {
    buf[3 + i] = tmp[len - 1 - i];
  }
  return std::string(buf, static_cast<std::size_t>(3 + len));
}

HypothesisEngine::HypothesisEngine(const HypothesisEngineConfig& cfg)
    : cfg_(cfg),
      obs_mean_(std::max<std::size_t>(1, cfg.obs_dim), 0.0),
      obs_m2_(std::max<std::size_t>(1, cfg.obs_dim), 0.0),
      out_mean_(std::max<std::size_t>(1, cfg.target_dim), 0.0),
      out_m2_(std::max<std::size_t>(1, cfg.target_dim), 0.0),
      rng_(cfg.seed) {
  cfg_.obs_dim = std::max<std::size_t>(1, cfg_.obs_dim);
  cfg_.target_dim = std::max<std::size_t>(1, cfg_.target_dim);
  cfg_.max_hypotheses = std::max<std::size_t>(2, cfg_.max_hypotheses);
  ensure_null_model();
}

void HypothesisEngine::set_config(const HypothesisEngineConfig& cfg) {
  const bool dim_changed = (cfg.obs_dim != cfg_.obs_dim || cfg.target_dim != cfg_.target_dim);
  cfg_ = cfg;
  cfg_.obs_dim = std::max<std::size_t>(1, cfg_.obs_dim);
  cfg_.target_dim = std::max<std::size_t>(1, cfg_.target_dim);
  cfg_.max_hypotheses = std::max<std::size_t>(2, cfg_.max_hypotheses);
  if (dim_changed) {
    reset();
  } else {
    ensure_null_model();
  }
}

void HypothesisEngine::reset() {
  hypotheses_.clear();
  pending_preds_.clear();
  cal_samples_.clear();
  cal_write_idx_ = 0;
  obs_mean_ = math::Vector(cfg_.obs_dim, 0.0);
  obs_m2_ = math::Vector(cfg_.obs_dim, 0.0);
  obs_count_ = 0;
  out_mean_ = math::Vector(cfg_.target_dim, 0.0);
  out_m2_ = math::Vector(cfg_.target_dim, 0.0);
  out_count_ = 0;
  next_hyp_id_ = 1;
  next_ev_id_ = 1;
  next_pred_id_ = 1;
  total_generated_ = 0;
  total_rejected_ = 0;
  total_revised_ = 0;
  total_abstained_ = 0;
  total_duplicates_blocked_ = 0;
  total_self_support_blocked_ = 0;
  rng_ = math::DeterministicRng(cfg_.seed);
  ensure_null_model();
}

void HypothesisEngine::ensure_null_model() {
  if (!cfg_.enable_null_model) {
    return;
  }
  for (const auto& h : hypotheses_) {
    if (h.is_null_model) return;
  }
  HypothesisEntry null_h;
  null_h.id = next_hyp_id_++;
  null_h.is_null_model = true;
  null_h.origin = "null_noise_model";
  null_h.provenance = "baseline_marginal";
  null_h.status = HypothesisStatus::Candidate;
  null_h.representation = math::Vector(cfg_.obs_dim, 0.0);
  null_h.context_centroid = math::Vector(cfg_.obs_dim, 0.0);
  null_h.context_m2 = math::Vector(cfg_.obs_dim, 0.0);
  null_h.weights.assign(cfg_.target_dim * (cfg_.obs_dim + 1), 0.0);
  null_h.last_prediction = math::Vector(cfg_.target_dim, 0.0);
  null_h.prior = 0.25;
  null_h.confidence = 0.5;
  null_h.residual_var_ema = 0.5;
  null_h.predictive_uncertainty = 0.85;
  null_h.epistemic_uncertainty = 0.85;
  hypotheses_.push_back(std::move(null_h));
}

math::Vector HypothesisEngine::predict_with_hypothesis(const HypothesisEntry& h,
                                                       const math::Vector& obs) const {
  if (h.is_null_model) {
    return (out_count_ > 0) ? out_mean_ : math::Vector(cfg_.target_dim, 0.0);
  }
  math::Vector pred(cfg_.target_dim, 0.0);
  const std::size_t stride = cfg_.obs_dim + 1;
  if (h.weights.size() < cfg_.target_dim * stride || obs.size() != cfg_.obs_dim) {
    return pred;
  }
  for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
    double y = h.weights[d * stride + cfg_.obs_dim];  // bias
    for (std::size_t j = 0; j < cfg_.obs_dim; ++j) {
      y += h.weights[d * stride + j] * obs[j];
    }
    pred[d] = std::isfinite(y) ? y : 0.0;
  }
  return pred;
}

void HypothesisEngine::update_hypothesis_model(HypothesisEntry& h,
                                               const math::Vector& obs,
                                               const math::Vector& outcome,
                                               double weight,
                                               std::uint64_t exp_id) {
  if (h.is_null_model || !vec_finite(obs, cfg_.obs_dim) || !vec_finite(outcome, cfg_.target_dim)) {
    return;
  }
  const std::size_t stride = cfg_.obs_dim + 1;
  if (h.weights.size() != cfg_.target_dim * stride) {
    h.weights.assign(cfg_.target_dim * stride, 0.0);
  }
  const double obs_norm_sq = math::dot(obs.span(), obs.span()) + 1.0;
  const double eff_lr = std::clamp(cfg_.learn_rate * weight, 0.005, 0.6) / obs_norm_sq;
  const math::Vector pred = predict_with_hypothesis(h, obs);
  for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
    const double err = std::clamp(outcome[d] - pred[d], -10.0, 10.0);
    for (std::size_t j = 0; j < cfg_.obs_dim; ++j) {
      double& w = h.weights[d * stride + j];
      w = (1.0 - cfg_.ridge_decay) * w + eff_lr * err * obs[j];
    }
    h.weights[d * stride + cfg_.obs_dim] += eff_lr * err;
  }
  if (exp_id != 0) {
    add_unique_u64(h.fitting_experience_ids, exp_id);
    if (h.fitting_experience_ids.size() > 64) {
      h.fitting_experience_ids.erase(h.fitting_experience_ids.begin());
    }
  }

  // Update Welford context centroid/spread for this hypothesis scope
  ++h.scope_samples;
  if (h.scope_samples == 1) {
    h.context_centroid = obs;
    h.context_m2 = math::Vector(cfg_.obs_dim, 0.0);
  } else {
    const double inv_n = 1.0 / static_cast<double>(h.scope_samples);
    for (std::size_t j = 0; j < cfg_.obs_dim; ++j) {
      const double delta = obs[j] - h.context_centroid[j];
      h.context_centroid[j] += delta * inv_n;
      h.context_m2[j] += delta * (obs[j] - h.context_centroid[j]);
    }
  }
  const double nrm = math::l2_norm(h.context_centroid.span());
  h.representation = math::Vector(cfg_.obs_dim, 0.0);
  if (nrm > 1e-12) {
    for (std::size_t j = 0; j < cfg_.obs_dim; ++j) h.representation[j] = h.context_centroid[j] / nrm;
  }
}

void HypothesisEngine::update_global_obs_stats(const math::Vector& obs) {
  if (!vec_finite(obs, cfg_.obs_dim)) return;
  ++obs_count_;
  const double inv_n = 1.0 / static_cast<double>(obs_count_);
  for (std::size_t j = 0; j < cfg_.obs_dim; ++j) {
    const double d1 = obs[j] - obs_mean_[j];
    obs_mean_[j] += d1 * inv_n;
    const double d2 = obs[j] - obs_mean_[j];
    obs_m2_[j] += d1 * d2;
  }
}

void HypothesisEngine::update_global_outcome_stats(const math::Vector& outcome) {
  if (!vec_finite(outcome, cfg_.target_dim)) return;
  ++out_count_;
  const double inv_n = 1.0 / static_cast<double>(out_count_);
  for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
    const double d1 = outcome[d] - out_mean_[d];
    out_mean_[d] += d1 * inv_n;
    const double d2 = outcome[d] - out_mean_[d];
    out_m2_[d] += d1 * d2;
  }
}

double HypothesisEngine::compute_ood_distance(const math::Vector& obs) const noexcept {
  if (obs_count_ < 6 || !vec_finite(obs, cfg_.obs_dim)) {
    return 0.0;
  }
  double z_sq = 0.0;
  for (std::size_t j = 0; j < cfg_.obs_dim; ++j) {
    const double var_j = obs_m2_[j] / static_cast<double>(std::max<std::size_t>(1, obs_count_ - 1));
    const double std_j = std::max(0.25, std::sqrt(std::max(0.0, var_j)));
    const double z = (obs[j] - obs_mean_[j]) / std_j;
    z_sq += z * z;
  }
  return std::sqrt(z_sq / static_cast<double>(cfg_.obs_dim));
}

double HypothesisEngine::compute_ood_uncertainty(double ood_dist) const noexcept {
  if (obs_count_ < 6) return 0.0;
  const double thresh = std::max(0.5, cfg_.ood_distance_threshold);
  // Smooth logistic ramp centered at ood_distance_threshold
  const double x = std::clamp((ood_dist - thresh) * 1.4, -12.0, 12.0);
  return 1.0 / (1.0 + std::exp(-x));
}

double HypothesisEngine::scope_distance(const HypothesisEntry& h, const math::Vector& obs) const noexcept {
  if (h.is_null_model || h.scope_samples == 0 || !vec_finite(obs, cfg_.obs_dim)) {
    return 0.0;
  }
  double d_sq = 0.0;
  for (std::size_t j = 0; j < cfg_.obs_dim; ++j) {
    const double var_j = (h.scope_samples > 3)
                             ? (h.context_m2[j] / static_cast<double>(h.scope_samples - 1))
                             : 0.75;
    const double scale = std::max(0.45, std::sqrt(std::max(0.0, var_j)));
    const double diff = (obs[j] - h.context_centroid[j]) / scale;
    d_sq += diff * diff;
  }
  return std::sqrt(d_sq / static_cast<double>(cfg_.obs_dim));
}

bool HypothesisEngine::is_in_exception_context(const HypothesisEntry& h,
                                               const math::Vector& obs) const noexcept {
  for (const auto& ex : h.exception_contexts) {
    if (vec_l2_diff(ex, obs) < 0.75) {
      return true;
    }
  }
  return false;
}

bool HypothesisEngine::is_context_match(const HypothesisEntry& h,
                                        const math::Vector& obs,
                                        const std::string& domain_id) const noexcept {
  if (h.is_null_model) {
    return true;
  }
  if (!domain_id.empty() && !h.domain_id.empty() && domain_id != h.domain_id) {
    return false;
  }
  if (is_in_exception_context(h, obs)) {
    return false;
  }
  if (h.scope_samples >= 1 && vec_finite(obs, cfg_.obs_dim) &&
      h.context_centroid.size() == cfg_.obs_dim) {
    const double sd = scope_distance(h, obs);
    if (sd > cfg_.context_match_radius * 1.35) {
      return false;
    }
    if (cfg_.obs_dim >= 2) {
      // Phase 0 (P0.1): Directional cosine isolation applies when a hypothesis has
      // localized observed support (tight task cluster). A hypothesis that has earned
      // broad empirical variance across multiple quadrants uses Mahalanobis scope distance.
      double mean_var = 0.0;
      if (h.scope_samples >= 6 && h.context_m2.size() == cfg_.obs_dim) {
        const double inv_df = 1.0 / static_cast<double>(h.scope_samples - 1);
        for (std::size_t j = 0; j < cfg_.obs_dim; ++j) {
          mean_var += std::max(0.0, h.context_m2[j] * inv_df);
        }
        mean_var /= static_cast<double>(cfg_.obs_dim);
      }
      const bool localized_cluster = (h.scope_samples < 6) || (mean_var < 0.05);
      if (localized_cluster) {
        const double n_obs = math::l2_norm(obs.span());
        const double n_cen = math::l2_norm(h.context_centroid.span());
        const double l2_d = vec_l2_diff(obs, h.context_centroid);
        if (n_obs > 1e-9 && n_cen > 1e-9) {
          const double cos_s = math::dot(obs.span(), h.context_centroid.span()) / (n_obs * n_cen);
          if (cos_s < 0.35 && l2_d > 0.70) {
            return false;
          }
        } else if (l2_d > 0.70) {
          return false;
        }
      }
    }
  }
  return true;
}

bool HypothesisEngine::matches_creation_pair(const HypothesisEntry& h,
                                             const math::Vector& obs,
                                             const math::Vector& outcome,
                                             std::uint64_t exp_id,
                                             std::uint64_t step) const noexcept {
  if (h.is_null_model) return false;
  if (exp_id != 0 && h.creation_experience_id != 0 && exp_id == h.creation_experience_id) {
    return true;
  }
  if (h.creation_observation.size() == obs.size() && h.creation_outcome.size() == outcome.size() &&
      step == h.created_step &&
      vec_l2_diff(h.creation_observation, obs) < 1e-6 &&
      vec_l2_diff(h.creation_outcome, outcome) < 1e-6) {
    return true;
  }
  return false;
}

bool HypothesisEngine::is_duplicate_evidence(const HypothesisEntry& h,
                                             const HypothesisEvidence& ev,
                                             bool& out_self_origin) const noexcept {
  out_self_origin = false;
  // 1) Self-origin check against creation experience/pair
  if (cfg_.enable_independent_validation &&
      matches_creation_pair(h, ev.observation, ev.outcome, ev.source_experience_id, ev.step)) {
    out_self_origin = true;
    return true;
  }
  // 2) Cross-store duplicate check by explicit source_experience_id (WM / DAM / CL bank)
  for (const auto& prev : h.evidence_log) {
    if (ev.evidence_id != 0 && prev.evidence_id == ev.evidence_id) {
      return true;
    }
    if (cfg_.enable_independent_validation &&
        ev.source_experience_id != 0 && prev.source_experience_id != 0 &&
        prev.source_experience_id == ev.source_experience_id) {
      if (prev.role == EvidenceRole::Generation || prev.role == EvidenceRole::Fitting) {
        out_self_origin = true;
      }
      return true;
    }
    if (prev.source_id == ev.source_id && prev.step == ev.step &&
        vec_l2_diff(prev.observation, ev.observation) < 1e-6 &&
        vec_l2_diff(prev.outcome, ev.outcome) < 1e-6) {
      return true;
    }
  }
  // 3) Check fitting experience IDs so training data is never double-counted as independent validation
  if (cfg_.enable_independent_validation && ev.source_experience_id != 0 &&
      std::find(h.fitting_experience_ids.begin(), h.fitting_experience_ids.end(),
                ev.source_experience_id) != h.fitting_experience_ids.end()) {
    out_self_origin = true;
    return true;
  }
  return false;
}

void HypothesisEngine::append_revision(HypothesisEntry& h, std::uint64_t step,
                                       RevisionAction action, HypothesisStatus old_s,
                                       HypothesisStatus new_s, double old_c, double new_c,
                                       std::uint64_t ev_id, const std::string& reason) {
  if (h.revision_history.size() >= cfg_.max_revision_history) {
    h.revision_history.erase(h.revision_history.begin());
  }
  h.revision_history.push_back(
      {step, action, old_s, new_s, old_c, new_c, ev_id, reason});
}

void HypothesisEngine::append_evidence(HypothesisEntry& h, HypothesisEvidence ev) {
  if (h.evidence_log.size() >= cfg_.max_evidence_per_hypothesis) {
    h.evidence_log.erase(h.evidence_log.begin());
  }
  h.evidence_log.push_back(std::move(ev));
}

void HypothesisEngine::recompute_hypothesis_evidence_stats(HypothesisEntry& h) {
  struct GroupAgg {
    std::string key;
    double sup_sum = 0.0;
    double con_sum = 0.0;
    double rel_sum = 0.0;
    std::size_t sup_cnt = 0;
    std::size_t con_cnt = 0;
    double llr_sum = 0.0;
    std::size_t cnt = 0;
    bool has_indep_source = false;
  };
  std::vector<GroupAgg> groups;
  groups.reserve(std::min<std::size_t>(h.evidence_log.size(), 16));
  auto find_or_add_group = [&](const std::string& k) -> GroupAgg& {
    for (auto& entry : groups) {
      if (entry.key == k) return entry;
    }
    groups.push_back(GroupAgg{k, 0.0, 0.0, 0.0, 0, 0, 0.0, 0, false});
    return groups.back();
  };
  double rel_total = 0.0;
  std::size_t rel_count = 0;
  std::size_t prov_count = 0;
  std::size_t self_blocked = 0;

  for (const auto& ev : h.evidence_log) {
    if (ev.validation_status == EvidenceValidationStatus::SelfOriginBlocked || ev.is_self_origin) {
      ++self_blocked;
      if (cfg_.enable_independent_validation) {
        continue;
      }
    }
    if (ev.validation_status == EvidenceValidationStatus::DuplicateBlocked || ev.is_duplicate_blocked) {
      continue;
    }
    if (ev.role == EvidenceRole::Generation || ev.role == EvidenceRole::Fitting) {
      if (cfg_.enable_independent_validation) {
        continue;  // Generation & Fitting data NEVER inflate independent support!
      }
    }
    if (ev.role == EvidenceRole::Provisional && ev.kind != EvidenceKind::Contradicting) {
      ++prov_count;
      if (cfg_.enable_independent_validation) {
        continue;  // Unverified provisional hints cannot confirm a hypothesis!
      }
    }
    if (ev.kind == EvidenceKind::Missing || ev.kind == EvidenceKind::Unreliable ||
        ev.validation_status == EvidenceValidationStatus::Unreliable) {
      continue;
    }

    // Correlation key: uses dependency_group AND automatic content-similarity correlation when enabled.
    std::string gkey;
    if (cfg_.enable_correlation_discount) {
      gkey = ev.dependency_group.empty() ? ev.source_id : ev.dependency_group;
      if (cfg_.enable_auto_correlation_detection && !ev.observation.empty() && !ev.outcome.empty()) {
        // Content-identical observations share a content group even if caller uses different group names.
        for (const auto& other : h.evidence_log) {
          if (&other == &ev) continue;
          if (other.role == EvidenceRole::Generation || other.role == EvidenceRole::Fitting) continue;
          if (other.validation_status == EvidenceValidationStatus::DuplicateBlocked ||
              other.validation_status == EvidenceValidationStatus::SelfOriginBlocked) continue;
          if (other.observation.size() != ev.observation.size() ||
              other.outcome.size() != ev.outcome.size()) continue;
          if (std::abs(other.observation[0] - ev.observation[0]) >= 1e-6 ||
              std::abs(other.outcome[0] - ev.outcome[0]) >= 1e-6) continue;
          if (vec_l2_diff(other.observation, ev.observation) < 1e-6 &&
              vec_l2_diff(other.outcome, ev.outcome) < 1e-6) {
            gkey = content_correlation_group(ev.observation, ev.outcome);
            break;
          }
        }
      }
    } else {
      gkey = ev.source_id + "#" + std::to_string(ev.evidence_id);
    }

    auto& g = find_or_add_group(gkey);
    g.rel_sum += ev.reliability;
    g.llr_sum += ev.log_likelihood_ratio * ev.reliability;
    ++g.cnt;
    rel_total += ev.reliability;
    ++rel_count;

    if (ev.kind == EvidenceKind::Supporting ||
        (ev.kind == EvidenceKind::Independent && ev.log_likelihood_ratio >= 0.0) ||
        (ev.kind == EvidenceKind::Correlated && ev.log_likelihood_ratio >= 0.0)) {
      g.sup_sum += ev.reliability;
      ++g.sup_cnt;
    } else if (ev.kind == EvidenceKind::Contradicting ||
               ev.role == EvidenceRole::Contradiction ||
               (ev.kind == EvidenceKind::Independent && ev.log_likelihood_ratio < 0.0) ||
               (ev.kind == EvidenceKind::Correlated && ev.log_likelihood_ratio < 0.0)) {
      g.con_sum += ev.reliability;
      ++g.con_cnt;
    }
    if (ev.independent && ev.reliability >= 0.4 &&
        ev.role != EvidenceRole::Generation && ev.role != EvidenceRole::Fitting &&
        ev.role != EvidenceRole::Provisional) {
      g.has_indep_source = true;
    }
  }

  double eff_sup = 0.0;
  double eff_con = 0.0;
  double eff_llr = 0.0;
  std::size_t indep_count = 0;
  for (const auto& g : groups) {
    if (g.cnt == 0) continue;
    if (g.has_indep_source) ++indep_count;
    // Sub-linear damping inside a correlated dependency/content group:
    // 1 source = 1.0x; 10 correlated copies = ~1.27x (NOT 10x!)
    const double sup_factor =
        (g.sup_cnt > 0)
            ? (cfg_.enable_correlation_discount
                   ? ((g.sup_sum / static_cast<double>(g.sup_cnt)) *
                      (1.0 + 0.18 * std::log1p(static_cast<double>(g.sup_cnt - 1))))
                   : g.sup_sum)
            : 0.0;
    const double con_factor =
        (g.con_cnt > 0)
            ? (cfg_.enable_correlation_discount
                   ? ((g.con_sum / static_cast<double>(g.con_cnt)) *
                      (1.0 + 0.18 * std::log1p(static_cast<double>(g.con_cnt - 1))))
                   : g.con_sum)
            : 0.0;
    const double mean_llr = g.llr_sum / static_cast<double>(g.cnt);
    const double llr_scale =
        cfg_.enable_correlation_discount
            ? (1.0 + 0.18 * std::log1p(static_cast<double>(g.cnt - 1)))
            : static_cast<double>(g.cnt);
    eff_sup += sup_factor;
    eff_con += con_factor;
    eff_llr += mean_llr * llr_scale;
  }

  h.effective_support_n = eff_sup;
  h.effective_contradict_n = eff_con;
  h.independent_sources = indep_count;
  h.evidence_reliability_mean = (rel_count > 0) ? (rel_total / static_cast<double>(rel_count)) : 0.0;
  h.provisional_evidence_count = prov_count;
  h.self_support_blocked_count = self_blocked;
  h.cumulative_log_lik = std::clamp(eff_llr, -24.0, 24.0);
  const double tot = eff_sup + eff_con;
  h.contradiction_ratio = (tot > 1e-9) ? (eff_con / tot) : 0.0;
  h.conflict_detected = (eff_sup >= 0.7 && eff_con >= 0.7);
}

std::uint64_t HypothesisEngine::create_hypothesis_from_observation(
    const math::Vector& obs,
    const math::Vector& outcome,
    std::uint64_t step,
    const std::string& origin,
    const std::string& provenance,
    std::uint64_t parent_id,
    double prior,
    std::uint64_t creation_experience_id,
    const std::string& domain_id) {
  if (!cfg_.enable_generation || !vec_finite(obs, cfg_.obs_dim) ||
      !vec_finite(outcome, cfg_.target_dim)) {
    return 0;
  }

  HypothesisEntry h;
  h.id = next_hyp_id_++;
  h.parent_id = parent_id;
  h.created_step = step;
  h.last_updated_step = step;
  h.creation_experience_id = creation_experience_id;
  h.creation_observation = obs;
  h.creation_outcome = outcome;
  h.status = HypothesisStatus::Candidate;
  h.origin = origin;
  h.provenance = provenance;
  h.domain_id = domain_id;
  h.context_centroid = obs;
  h.context_m2 = math::Vector(cfg_.obs_dim, 0.0);
  h.scope_samples = 1;
  if (creation_experience_id != 0) {
    h.fitting_experience_ids.push_back(creation_experience_id);
  }
  const double nrm = math::l2_norm(obs.span());
  h.representation = math::Vector(cfg_.obs_dim, 0.0);
  if (nrm > 1e-12) {
    for (std::size_t j = 0; j < cfg_.obs_dim; ++j) h.representation[j] = obs[j] / nrm;
  }

  // Initialize predictive parameters directly from the observed (obs -> outcome) pair
  // (ridge-projected minimum-norm solution, zero hardcoded laws!)
  const std::size_t stride = cfg_.obs_dim + 1;
  h.weights.assign(cfg_.target_dim * stride, 0.0);
  const double denom = math::dot(obs.span(), obs.span()) + 1.0;
  for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
    for (std::size_t j = 0; j < cfg_.obs_dim; ++j) {
      h.weights[d * stride + j] = (outcome[d] * obs[j]) / denom;
    }
    h.weights[d * stride + cfg_.obs_dim] = outcome[d] / denom;
  }
  h.last_prediction = predict_with_hypothesis(h, obs);
  h.prior = std::clamp(prior, 0.05, 0.95);
  h.confidence = h.prior;
  h.residual_var_ema = 0.25;
  h.predictive_uncertainty = 0.70;
  h.epistemic_uncertainty = 0.95;  // Unvalidated until independent evidence arrives!
  h.evidence_reliability_mean = 0.0;

  // Stage 6.3.1 (Phase B): Record creation origin explicitly with role=Generation,
  // validation_status=SelfOriginBlocked (ZERO fake independent support!).
  HypothesisEvidence gen_ev;
  gen_ev.evidence_id = next_ev_id_++;
  gen_ev.step = step;
  gen_ev.source_experience_id = creation_experience_id;
  gen_ev.content_signature_hash = compute_pair_signature(obs, outcome);
  gen_ev.hypothesis_id = h.id;
  gen_ev.source_id = provenance;
  gen_ev.dependency_group = origin;
  gen_ev.kind = EvidenceKind::Neutral;
  gen_ev.role = EvidenceRole::Generation;
  gen_ev.validation_status = EvidenceValidationStatus::SelfOriginBlocked;
  gen_ev.observation = obs;
  gen_ev.outcome = outcome;
  gen_ev.reliability = 0.0;
  gen_ev.residual = 0.0;
  gen_ev.log_likelihood_ratio = 0.0;
  gen_ev.correlation_discount = 0.0;
  gen_ev.independent = false;
  gen_ev.is_self_origin = true;
  gen_ev.provenance = origin;
  h.evidence_log.push_back(std::move(gen_ev));
  h.self_support_blocked_count = 1;

  append_revision(h, step, RevisionAction::Created, HypothesisStatus::Candidate,
                  HypothesisStatus::Candidate, 0.0, h.confidence, 0, origin);

  const std::uint64_t id = h.id;
  hypotheses_.push_back(std::move(h));
  ++total_generated_;
  enforce_capacity();
  return id;
}

void HypothesisEngine::enforce_capacity() {
  while (hypotheses_.size() > cfg_.max_hypotheses) {
    std::size_t victim = hypotheses_.size();
    double worst_score = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
      if (hypotheses_[i].is_null_model) continue;
      double score = hypotheses_[i].confidence +
                     0.05 * hypotheses_[i].effective_support_n +
                     (hypotheses_[i].status == HypothesisStatus::Rejected ? -10.0 : 0.0) +
                     (hypotheses_[i].status == HypothesisStatus::ConfirmedWithinObservedScope ? 5.0 : 0.0);
      if (score < worst_score) {
        worst_score = score;
        victim = i;
      }
    }
    if (victim >= hypotheses_.size()) break;
    hypotheses_.erase(hypotheses_.begin() + static_cast<std::ptrdiff_t>(victim));
  }
}

void HypothesisEngine::update_posteriors_and_statuses(const math::Vector& obs,
                                                      std::uint64_t step,
                                                      std::vector<ReasoningEvent>& events,
                                                      const std::string& domain_id) {
  ensure_null_model();
  if (hypotheses_.empty()) return;

  const double ood_d = compute_ood_distance(obs);
  const double ood_u = compute_ood_uncertainty(ood_d);

  std::vector<bool> ctx_matches(hypotheses_.size(), true);
  std::vector<double> log_posts(hypotheses_.size(), -1e9);
  double max_lp = -1e18;
  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    const auto& h = hypotheses_[i];
    ctx_matches[i] = is_context_match(h, obs, domain_id);
    if (h.status == HypothesisStatus::Rejected) {
      log_posts[i] = -30.0;
    } else if (!cfg_.enable_hypothesis_competition) {
      // Ablation C: disable competition (flat uniform score across non-rejected candidates).
      log_posts[i] = 0.0;
    } else if (h.is_null_model) {
      double null_var = 0.25;
      if (out_count_ > 2) {
        double s = 0.0;
        for (std::size_t d = 0; d < cfg_.target_dim; ++d) {
          s += out_m2_[d] / static_cast<double>(out_count_ - 1);
        }
        null_var = std::max(0.05, s / static_cast<double>(cfg_.target_dim));
      }
      log_posts[i] = safe_log(h.prior) + h.cumulative_log_lik - 0.1 * safe_log(null_var);
    } else {
      const double sd = scope_distance(h, obs);
      const double scope_pen = (sd > cfg_.context_match_radius)
                                   ? (1.8 * (sd - cfg_.context_match_radius))
                                   : 0.0;
      const double exc_pen = is_in_exception_context(h, obs) ? 4.0 : 0.0;
      const double ctx_pen = ctx_matches[i] ? 0.0 : 3.5;
      const double con_pen = cfg_.enable_conflict_handling ? (1.2 * h.contradiction_ratio) : 0.0;
      log_posts[i] = safe_log(h.prior) + h.cumulative_log_lik - scope_pen - exc_pen - ctx_pen - con_pen;
    }
    if (log_posts[i] > max_lp) max_lp = log_posts[i];
  }

  double sum_exp = 0.0;
  for (double& lp : log_posts) {
    lp = std::exp(std::clamp(lp - max_lp, -40.0, 0.0));
    sum_exp += lp;
  }
  const double inv_sum = (sum_exp > 1e-18) ? (1.0 / sum_exp) : 0.0;

  double entropy = 0.0;
  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    const double p = log_posts[i] * inv_sum;
    if (p > 1e-12) entropy -= p * std::log(p);
  }
  const double max_ent = (hypotheses_.size() > 1) ? std::log(static_cast<double>(hypotheses_.size())) : 1.0;
  const double norm_ent = std::clamp(entropy / std::max(1e-6, max_ent), 0.0, 1.0);

  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    auto& h = hypotheses_[i];
    const double old_c = h.confidence;
    const HypothesisStatus old_s = h.status;
    h.confidence = std::clamp(log_posts[i] * inv_sum, 0.0, 1.0);
    h.last_updated_step = step;

    const double evid_lack = std::exp(-0.55 * h.effective_support_n);
    h.predictive_uncertainty = std::clamp(std::sqrt(std::max(0.0, h.residual_var_ema)) / 1.5, 0.0, 1.0);
    h.ood_uncertainty = ood_u;
    h.epistemic_uncertainty = std::clamp(
        0.42 * norm_ent + 0.38 * evid_lack + 0.20 * h.contradiction_ratio, 0.0, 1.0);

    if (h.status == HypothesisStatus::Rejected) {
      continue;
    }
    if (!h.is_null_model && !ctx_matches[i]) {
      // Phase 0 (P0.1): do NOT mutate an out-of-context hypothesis's lifecycle status
      // when evaluating a query belonging to another task/domain.
      continue;
    }
    if (!h.is_null_model) {
      if (cfg_.enable_conflict_handling &&
          h.effective_contradict_n >= 1.5 &&
          h.contradiction_ratio >= cfg_.contradiction_reject_ratio) {
        h.status = (h.consecutive_contradictions >= 2)
                       ? HypothesisStatus::Rejected
                       : HypothesisStatus::Contradicted;
      } else if (h.conflict_detected && h.contradiction_ratio >= 0.35) {
        h.status = HypothesisStatus::Ambiguous;
      } else if (h.effective_support_n >= cfg_.confirmation_min_eff_evidence &&
                 h.confidence >= cfg_.confirmation_min_confidence &&
                 h.contradiction_ratio < 0.15) {
        h.status = HypothesisStatus::ConfirmedWithinObservedScope;
      } else if (h.effective_support_n >= 1.5 && h.confidence >= 0.45) {
        h.status = HypothesisStatus::Supported;
      } else if (h.effective_support_n >= 0.6) {
        h.status = HypothesisStatus::WeaklySupported;
      } else {
        h.status = HypothesisStatus::Candidate;
      }
    }

    if (h.status == HypothesisStatus::Rejected && old_s != HypothesisStatus::Rejected) {
      ++total_rejected_;
      append_revision(h, step, RevisionAction::Rejected, old_s, h.status, old_c, h.confidence, 0,
                      "falsified_by_contradicting_evidence");
      events.push_back({"hypothesis.rejected", "WARN", "hyp_" + std::to_string(h.id),
                        "contradiction_ratio=" + std::to_string(h.contradiction_ratio),
                        "{\"id\":" + std::to_string(h.id) +
                            ",\"conf\":" + std::to_string(h.confidence) + "}"});
    } else if (old_s != h.status || std::abs(old_c - h.confidence) > 0.02) {
      append_revision(h, step, RevisionAction::ConfidenceUpdated, old_s, h.status, old_c,
                      h.confidence, 0, "posterior_update");
      events.push_back({"hypothesis.updated", "OK", "hyp_" + std::to_string(h.id),
                        hypothesis_status_name(h.status),
                        "{\"id\":" + std::to_string(h.id) +
                            ",\"conf\":" + std::to_string(h.confidence) +
                            ",\"unc\":" + std::to_string(h.epistemic_uncertainty) + "}"});
    }
  }
}

std::uint64_t HypothesisEngine::record_pending_prediction(const ReasoningQuery& query,
                                                       const ReasoningResult& res) {
  PendingPrediction pp;
  pp.prediction_id = next_pred_id_++;
  pp.hypothesis_id = res.winning_hypothesis_id;
  pp.source_experience_id = query.experience_id;
  pp.step = query.step;
  pp.observation = query.observation;
  pp.predicted_outcome = res.predicted_outcome;
  pp.domain_id = query.domain_id;
  pp.confidence = res.calibrated_confidence;
  pp.uncertainty = res.uncertainty;
  pp.resolved = false;

  if (pending_preds_.size() >= cfg_.max_pending_predictions) {
    pending_preds_.erase(pending_preds_.begin());
  }
  pending_preds_.push_back(std::move(pp));
  return pending_preds_.back().prediction_id;
}

PendingPrediction HypothesisEngine::predict_and_record(const math::Vector& observation,
                                                       std::uint64_t step,
                                                       std::uint64_t source_experience_id,
                                                       const std::string& domain_id) {
  ReasoningQuery q;
  q.step = step;
  q.experience_id = source_experience_id;
  q.observation = observation;
  q.domain_id = domain_id;
  const ReasoningResult r = reason(q);
  const std::uint64_t pid = record_pending_prediction(q, r);
  (void)pid;
  return pending_preds_.back();
}

double HypothesisEngine::resolve_prediction(std::uint64_t prediction_id,
                                            const math::Vector& actual_outcome,
                                            std::uint64_t step,
                                            const std::string& source_id,
                                            const std::string& dependency_group,
                                            double reliability,
                                            std::vector<ReasoningEvent>* out_events,
                                            bool is_conflict,
                                            bool allow_model_update) {
  for (auto& pp : pending_preds_) {
    if (pp.prediction_id != prediction_id || pp.resolved) continue;
    pp.resolved = true;
    const double mse = vec_mse(pp.predicted_outcome, actual_outcome);
    for (auto& h : hypotheses_) {
      if (h.id == pp.hypothesis_id) {
        h.validation_mse_ema = (h.validation_count == 0)
                                   ? mse
                                   : (0.75 * h.validation_mse_ema + 0.25 * mse);
        ++h.validation_count;
        break;
      }
    }
    const bool ok = (mse <= cfg_.falsification_residual_thresh * cfg_.falsification_residual_thresh);
    const bool ab = (pp.uncertainty.knowledge_state != "Known" &&
                     pp.uncertainty.knowledge_state != "Prediction" &&
                     pp.uncertainty.knowledge_state != "Tentative" &&
                     pp.uncertainty.knowledge_state != "TentativePrediction");
    const bool should_abstain = (pp.uncertainty.ood_uncertainty > 0.5);
    record_calibration_sample(pp.confidence, ok, ab, should_abstain);

    auto evs = observe_outcome(step, pp.observation, actual_outcome, source_id, dependency_group,
                               reliability, is_conflict, pp.source_experience_id,
                               EvidenceRole::Validation, allow_model_update, pp.domain_id);
    if (out_events) {
      out_events->insert(out_events->end(), evs.begin(), evs.end());
    }
    return mse;
  }
  return -1.0;
}

const PendingPrediction* HypothesisEngine::find_pending_prediction(
    std::uint64_t prediction_id) const noexcept {
  for (const auto& pp : pending_preds_) {
    if (pp.prediction_id == prediction_id) return &pp;
  }
  return nullptr;
}

bool HypothesisEngine::has_hypothesis(std::uint64_t hypothesis_id) const noexcept {
  for (const auto& h : hypotheses_) {
    if (h.id == hypothesis_id) return true;
  }
  return false;
}

bool HypothesisEngine::has_evidence(std::uint64_t evidence_id) const noexcept {
  for (const auto& h : hypotheses_) {
    for (const auto& ev : h.evidence_log) {
      if (ev.evidence_id == evidence_id) return true;
    }
  }
  return false;
}

std::vector<ReasoningEvent> HypothesisEngine::observe_outcome(
    std::uint64_t step,
    const math::Vector& observation,
    const math::Vector& actual_outcome,
    const std::string& source_id,
    const std::string& dependency_group,
    double reliability,
    bool is_conflict,
    std::uint64_t source_experience_id,
    EvidenceRole requested_role,
    bool allow_model_update,
    const std::string& domain_id) {
  std::vector<ReasoningEvent> events;
  if (!vec_finite(observation, cfg_.obs_dim) || !vec_finite(actual_outcome, cfg_.target_dim)) {
    return events;
  }
  const double rel = std::clamp(std::isfinite(reliability) ? reliability : 0.0, 0.0, 1.0);
  const std::uint64_t sig_hash = compute_pair_signature(observation, actual_outcome);
  update_global_obs_stats(observation);
  update_global_outcome_stats(actual_outcome);

  const double null_mse = (out_count_ > 1)
                              ? vec_mse(out_mean_, actual_outcome)
                              : vec_mse(math::Vector(cfg_.target_dim, 0.0), actual_outcome);
  double best_non_null_mse = std::numeric_limits<double>::infinity();
  std::size_t best_non_null_idx = hypotheses_.size();

  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    auto& h = hypotheses_[i];
    if (h.is_null_model) {
      if (cfg_.enable_evidence_eval) {
        HypothesisEvidence ev;
        ev.evidence_id = next_ev_id_++;
        ev.step = step;
        ev.source_experience_id = source_experience_id;
        ev.content_signature_hash = sig_hash;
        ev.hypothesis_id = h.id;
        ev.source_id = source_id;
        ev.dependency_group = dependency_group;
        ev.observation = observation;
        ev.outcome = actual_outcome;
        ev.reliability = rel;
        ev.residual = std::sqrt(null_mse);
        ev.role = requested_role;
        const double sigma2 = std::max(0.08, h.residual_var_ema);
        const double llr = std::clamp(0.45 * (sigma2 - null_mse) / sigma2, -1.8, 1.8);
        ev.log_likelihood_ratio = llr;
        ev.independent = (requested_role != EvidenceRole::Provisional &&
                          requested_role != EvidenceRole::Generation &&
                          requested_role != EvidenceRole::Fitting);
        ev.validation_status = (rel < 0.25) ? EvidenceValidationStatus::Unreliable
                                            : (ev.independent ? EvidenceValidationStatus::Verified
                                                              : EvidenceValidationStatus::Provisional);
        ev.kind = (rel < 0.25) ? EvidenceKind::Unreliable
                               : (llr >= 0.0 ? EvidenceKind::Supporting : EvidenceKind::Neutral);
        bool self_orig = false;
        if (!is_duplicate_evidence(h, ev, self_orig)) {
          append_evidence(h, std::move(ev));
          h.residual_var_ema = 0.85 * h.residual_var_ema + 0.15 * std::max(0.05, null_mse);
          recompute_hypothesis_evidence_stats(h);
        }
      }
      continue;
    }

    if (h.status == HypothesisStatus::Rejected) {
      continue;
    }

    const bool ctx_match = is_context_match(h, observation, domain_id);
    if (!ctx_match) {
      // Phase 0 (P0.1): strictly skip cross-task/out-of-context hypotheses so Task B
      // never contradicts, dilutes, or shifts weights/centroid of Task A.
      continue;
    }

    const math::Vector pred = predict_with_hypothesis(h, observation);
    const double mse = vec_mse(pred, actual_outcome);
    const double rmse = std::sqrt(mse);
    if (mse < best_non_null_mse) {
      best_non_null_mse = mse;
      best_non_null_idx = i;
    }

    if (!cfg_.enable_evidence_eval) {
      continue;
    }

    HypothesisEvidence ev;
    ev.evidence_id = next_ev_id_++;
    ev.step = step;
    ev.source_experience_id = source_experience_id;
    ev.content_signature_hash = sig_hash;
    ev.hypothesis_id = h.id;
    ev.source_id = source_id;
    ev.dependency_group = dependency_group;
    ev.observation = observation;
    ev.outcome = actual_outcome;
    ev.reliability = rel;
    ev.residual = rmse;
    ev.provenance = source_id;
    ev.role = requested_role;
    ev.independent = !is_conflict && (rel >= 0.4) &&
                     (requested_role != EvidenceRole::Generation &&
                      requested_role != EvidenceRole::Fitting &&
                      requested_role != EvidenceRole::Provisional);

    bool self_orig = false;
    if (is_duplicate_evidence(h, ev, self_orig)) {
      if (self_orig) {
        ++total_self_support_blocked_;
        ++h.self_support_blocked_count;
      } else {
        ++total_duplicates_blocked_;
      }
      continue;
    }

    const bool in_scope = ctx_match;

    const double ref_var = std::max(0.08, std::min(1.5, null_mse + 0.06));
    const double llr = std::clamp(0.8 * (ref_var - mse) / ref_var, -3.5, 3.0);
    ev.log_likelihood_ratio = llr;

    if (rel < 0.25) {
      ev.kind = EvidenceKind::Unreliable;
      ev.validation_status = EvidenceValidationStatus::Unreliable;
    } else if (is_conflict || (rmse > cfg_.falsification_residual_thresh && llr < -0.25 && in_scope)) {
      ev.kind = EvidenceKind::Contradicting;
      ev.role = EvidenceRole::Contradiction;
      ev.validation_status = EvidenceValidationStatus::Verified;
      ++h.consecutive_contradictions;
      events.push_back({"evidence.contradicted", "WARN", "hyp_" + std::to_string(h.id),
                        "rmse=" + std::to_string(rmse),
                        "{\"ev_id\":" + std::to_string(ev.evidence_id) +
                            ",\"source\":\"" + json_esc(source_id) + "\"}"});
    } else if (llr >= 0.0 || rmse <= 0.35) {
      if (requested_role == EvidenceRole::Provisional) {
        ev.kind = EvidenceKind::Neutral;
        ev.validation_status = EvidenceValidationStatus::Provisional;
      } else if (requested_role == EvidenceRole::Fitting ||
                 requested_role == EvidenceRole::Generation) {
        ev.kind = EvidenceKind::Neutral;
        ev.validation_status = EvidenceValidationStatus::SelfOriginBlocked;
        ++total_self_support_blocked_;
      } else {
        ev.kind = EvidenceKind::Supporting;
        ev.validation_status = EvidenceValidationStatus::Verified;
        h.consecutive_contradictions = 0;
        events.push_back({"evidence.supported", "OK", "hyp_" + std::to_string(h.id),
                          "rmse=" + std::to_string(rmse),
                          "{\"ev_id\":" + std::to_string(ev.evidence_id) +
                              ",\"source\":\"" + json_esc(source_id) + "\"}"});
      }
    } else {
      ev.kind = EvidenceKind::Neutral;
      ev.validation_status = EvidenceValidationStatus::Provisional;
    }

    const std::uint64_t ev_id = ev.evidence_id;
    append_evidence(h, std::move(ev));
    h.recent_mse_ema = 0.75 * h.recent_mse_ema + 0.25 * mse;
    h.residual_var_ema = 0.85 * h.residual_var_ema + 0.15 * std::max(0.02, mse);

    // Update model only when explicitly allowed, reliable, non-conflicting, and in-scope.
    if (allow_model_update && rel >= 0.25 && !is_conflict && in_scope &&
        requested_role != EvidenceRole::Provisional &&
        (rmse <= cfg_.falsification_residual_thresh * 1.1 || h.scope_samples < 3)) {
      update_hypothesis_model(h, observation, actual_outcome, rel, source_experience_id);
      h.last_prediction = predict_with_hypothesis(h, observation);
    }

    recompute_hypothesis_evidence_stats(h);

    if (cfg_.enable_revision && h.conflict_detected &&
        h.effective_contradict_n >= 1.0 && !in_scope) {
      h.exception_contexts.push_back(observation);
      if (h.exception_contexts.size() > 8) h.exception_contexts.erase(h.exception_contexts.begin());
      ++total_revised_;
      append_revision(h, step, RevisionAction::ContextExceptionAdded, h.status, h.status,
                      h.confidence, h.confidence, ev_id, "out_of_scope_exception");
      events.push_back({"reasoning.revised", "OK", "hyp_" + std::to_string(h.id),
                        "context_exception_added", "{}"});
    }
  }

  // Dynamic hypothesis generation when existing hypotheses fail to explain reliable observation.
  // Stage 6.3.1 (Phase B): NEVER seed the newly created hypothesis with self-supporting evidence!
  const bool unexplained =
      cfg_.enable_generation && rel >= 0.4 &&
      (best_non_null_idx >= hypotheses_.size() ||
       best_non_null_mse > cfg_.falsification_residual_thresh * cfg_.falsification_residual_thresh);
  if (unexplained) {
    const std::uint64_t parent_id =
        (best_non_null_idx < hypotheses_.size()) ? hypotheses_[best_non_null_idx].id : 0;
    const std::string origin = is_conflict ? "contradiction_branch" : "observation_error";
    const std::uint64_t new_id = create_hypothesis_from_observation(
        observation, actual_outcome, step, origin, source_id, parent_id, 0.55,
        source_experience_id, domain_id);
    if (new_id != 0) {
      events.push_back({"hypothesis.generated", "OK", "hyp_" + std::to_string(new_id), origin,
                        "{\"parent_id\":" + std::to_string(parent_id) +
                            ",\"source\":\"" + json_esc(source_id) + "\"}"});
      if (parent_id != 0 && cfg_.enable_revision) {
        for (auto& h : hypotheses_) {
          if (h.id == new_id) {
            ++total_revised_;
            append_revision(h, step, RevisionAction::Revised, HypothesisStatus::Candidate,
                            HypothesisStatus::Candidate, 0.55, 0.55, 0,
                            "branched_from_falsified_parent");
            events.push_back({"reasoning.revised", "OK", "hyp_" + std::to_string(new_id),
                              "branched_from_parent",
                              "{\"parent_id\":" + std::to_string(parent_id) + "}"});
            break;
          }
        }
      }
    }
  }

  update_posteriors_and_statuses(observation, step, events, domain_id);
  return events;
}

bool HypothesisEngine::force_register_context_exception(std::uint64_t hypothesis_id,
                                                        const math::Vector& context_obs,
                                                        std::uint64_t step,
                                                        const std::string& reason) {
  for (auto& h : hypotheses_) {
    if (h.id == hypothesis_id && vec_finite(context_obs, cfg_.obs_dim)) {
      h.exception_contexts.push_back(context_obs);
      if (h.exception_contexts.size() > 8) h.exception_contexts.erase(h.exception_contexts.begin());
      ++total_revised_;
      append_revision(h, step, RevisionAction::ContextExceptionAdded, h.status, h.status,
                      h.confidence, h.confidence, 0, reason);
      return true;
    }
  }
  return false;
}

ReasoningResult HypothesisEngine::reason(const ReasoningQuery& query) {
  ReasoningResult res;
  res.predicted_outcome = math::Vector(cfg_.target_dim, 0.0);
  if (!vec_finite(query.observation, cfg_.obs_dim)) {
    res.decision = AbstentionDecision::Abstain;
    res.rationale = "invalid_or_dimension_mismatch_observation";
    res.uncertainty.knowledge_state = "Abstain";
    ++total_abstained_;
    return res;
  }

  ensure_null_model();
  const std::uint64_t gen_before = total_generated_;
  const std::uint64_t rej_before = total_rejected_;
  const std::uint64_t rev_before = total_revised_;
  const std::uint64_t dup_before = total_duplicates_blocked_;
  const std::uint64_t self_before = total_self_support_blocked_;

  auto add_step = [&](ReasoningOp op, const std::string& in_ref, const std::string& out_ref,
                      double conf, double unc, const std::string& notes,
                      const std::string& exec_status = "OK",
                      bool cyc = false,
                      const std::vector<std::uint64_t>& ev_ids = {},
                      const std::vector<std::uint64_t>& hyp_ids = {},
                      const std::vector<std::string>& mem_refs = {},
                      const std::vector<std::string>& vsa_refs = {},
                      const std::vector<std::string>& wm_refs = {},
                      bool has_pe = false, double pe = 0.0,
                      const std::string& rej_reason = "") {
    if (res.trace.size() >= cfg_.max_reasoning_steps) return;
    ReasoningStep st;
    st.step_index = res.trace.size();
    st.has_parent_step = !res.trace.empty();
    st.parent_step_id = res.trace.empty() ? 0 : (res.trace.size() - 1);
    st.op = op;
    st.input_ref = in_ref;
    st.output_ref = out_ref;
    st.evidence_ids = ev_ids;
    st.hypothesis_ids = hyp_ids;
    st.memory_refs = mem_refs;
    st.vsa_refs = vsa_refs;
    st.world_model_refs = wm_refs;
    st.confidence = std::clamp(conf, 0.0, 1.0);
    st.uncertainty = std::clamp(unc, 0.0, 1.0);
    st.has_prediction_error = has_pe;
    st.prediction_error = pe;
    st.cycle_guarded = cyc;
    st.execution_status = exec_status;
    st.rejection_reason = rej_reason;
    st.notes = notes;
    res.trace.push_back(std::move(st));
    res.events.push_back({"reasoning.step_completed", cyc ? "WARN" : "OK",
                          "step_" + std::to_string(res.trace.size() - 1), notes,
                          "{\"op\":" + std::to_string(static_cast<int>(op)) +
                              ",\"conf\":" + std::to_string(conf) +
                              ",\"hyps\":" + std::to_string(hyp_ids.size()) +
                              ",\"evs\":" + std::to_string(ev_ids.size()) + "}"});
  };

  // Step 1: Observe input & compute OOD distance BEFORE updating global stats
  const double ood = compute_ood_distance(query.observation);
  const double ood_u = compute_ood_uncertainty(ood);
  res.ood_distance = ood;
  res.ood_detected = (obs_count_ >= 6) && (ood > cfg_.ood_distance_threshold);
  add_step(ReasoningOp::ObserveInput, "obs", "ood=" + std::to_string(ood),
           res.ood_detected ? (1.0 - ood_u) : 1.0, ood_u,
           res.ood_detected ? "out_of_distribution_detected" : "in_distribution",
           res.ood_detected ? "WARN" : "OK");

  // Step 2: Integrate optional memory hints (WM / DAM / ConsolidationBank) as Provisional!
  if (cfg_.enable_memory_retrieval && !query.memory_hints.empty()) {
    std::vector<std::string> mem_refs;
    std::vector<std::uint64_t> step_ev_ids;
    std::vector<std::uint64_t> step_hyp_ids;
    for (const auto& mh : query.memory_hints) {
      if (!vec_finite(mh.observation, cfg_.obs_dim) || !vec_finite(mh.outcome, cfg_.target_dim)) {
        continue;
      }
      add_unique_str(mem_refs, mh.store_origin + ":" + mh.source_id);
      const EvidenceRole role = mh.provisional ? EvidenceRole::Provisional
                                               : EvidenceRole::IndependentSupport;
      // Do NOT let a memory hint masquerade as independent support for the exact current query experience
      const bool same_as_query =
          (query.experience_id != 0 && mh.source_experience_id == query.experience_id);
      auto evs = observe_outcome(query.step, mh.observation, mh.outcome, mh.source_id,
                                 mh.dependency_group, mh.reliability, mh.has_conflict,
                                 mh.source_experience_id,
                                 same_as_query ? EvidenceRole::Generation : role,
                                 !mh.has_conflict, query.domain_id);
      res.events.insert(res.events.end(), evs.begin(), evs.end());
    }
    for (const auto& h : hypotheses_) {
      if (!h.is_null_model) add_unique_u64(step_hyp_ids, h.id);
      for (const auto& ev : h.evidence_log) {
        if (ev.step == query.step && ev.provenance != "observation_error") {
          add_unique_u64(step_ev_ids, ev.evidence_id);
        }
      }
    }
    add_step(ReasoningOp::RetrieveMemory,
             "hints=" + std::to_string(query.memory_hints.size()),
             "hyps=" + std::to_string(hypotheses_.size()), 0.85, 0.25,
             "memory_hints_integrated", "OK", false,
             step_ev_ids, step_hyp_ids, mem_refs);
  }

  // Step 3: World Model prediction reference (if supplied & enabled)
  if (cfg_.enable_world_model_integration && query.has_world_model_prediction &&
      vec_finite(query.world_model_prediction, cfg_.target_dim)) {
    res.world_model_used = true;
    std::vector<std::string> wm_refs;
    add_unique_str(wm_refs, query.world_model_ref.empty() ? "world_model" : query.world_model_ref);
    double wm_err = 0.0;
    bool has_err = false;
    if (query.has_expected_outcome && vec_finite(query.observed_outcome, cfg_.target_dim)) {
      wm_err = vec_mse(query.world_model_prediction, query.observed_outcome);
      has_err = true;
    }
    add_step(ReasoningOp::WorldModelRollout,
             "wm_state", "wm_pred",
             std::clamp(1.0 - query.world_model_uncertainty, 0.0, 1.0),
             std::clamp(query.world_model_uncertainty, 0.0, 1.0),
             "world_model_prior_integrated", "OK", false,
             {}, {}, {}, {}, wm_refs, has_err, wm_err);
  }

  // Step 4: VSA Relational Reasoning — Multi-Branch Beam Search vs Greedy Baseline (Phase F)
  if (cfg_.enable_memory_retrieval && cfg_.enable_vsa_integration &&
      !query.relational_links.empty()) {
    const std::string start_node = query.target_query_subject.empty()
                                       ? query.relational_links.front().subject
                                       : query.target_query_subject;
    const std::size_t max_hops = std::min<std::size_t>(cfg_.branch_max_depth,
                                                       std::min<std::size_t>(cfg_.max_reasoning_steps, 6));
    std::vector<std::string> vsa_refs;

    if (!cfg_.enable_multi_branch_reasoning) {
      // Legacy Greedy Baseline (preserved for Phase F / Phase I ablation comparison!)
      std::set<std::string> visited;
      std::string cur = start_node;
      double chain_conf = 1.0;
      std::size_t hops = 0;
      bool hit_cycle = false;
      bool hit_conflict = false;
      RelationalBranch gbranch;
      gbranch.nodes.push_back(cur);
      visited.insert(cur);
      while (hops < max_hops) {
        const RelationalLink* best_link = nullptr;
        std::size_t candidates_from_cur = 0;
        for (const auto& lnk : query.relational_links) {
          if (lnk.subject == cur) {
            if (lnk.has_conflict) hit_conflict = true;
            ++candidates_from_cur;
            if (!best_link || lnk.confidence > best_link->confidence) {
              best_link = &lnk;
            }
          }
        }
        if (!best_link) break;
        if (candidates_from_cur > 1) res.ambiguity_detected = true;
        if (visited.count(best_link->object) > 0) {
          hit_cycle = true;
          gbranch.hit_cycle = true;
          break;
        }
        cur = best_link->object;
        visited.insert(cur);
        gbranch.nodes.push_back(cur);
        gbranch.relations.push_back(best_link->relation);
        gbranch.source_ids.push_back(best_link->source_id);
        add_unique_str(vsa_refs, best_link->source_id + ":" + best_link->subject + "->" + best_link->object);
        chain_conf *= std::clamp(best_link->confidence, 0.0, 1.0);
        ++hops;
        if (!query.target_query_goal.empty() && cur == query.target_query_goal) {
          gbranch.reached_goal = true;
          break;
        }
      }
      gbranch.raw_confidence = (hops > 0) ? chain_conf : 0.0;
      gbranch.score = gbranch.raw_confidence * (hit_conflict ? 0.35 : 1.0);
      gbranch.has_conflict = hit_conflict;
      res.explored_branches.push_back(std::move(gbranch));
      res.branches_expanded = hops;
      res.cycle_detected = hit_cycle;
      res.conflict_detected = res.conflict_detected || hit_conflict;
      res.relational_hops_used = hops;
      res.relational_chain_confidence = (hops > 0) ? chain_conf : 0.0;
      res.relational_conclusion = (hops > 0) ? cur : "";
    } else {
      // Stage 6.3.1 (Phase F): Bounded Multi-Branch Search with Cycle/Conflict/Evidence-Aware Scoring
      std::vector<RelationalBranch> frontier;
      RelationalBranch init;
      init.nodes.push_back(start_node);
      init.raw_confidence = 1.0;
      init.score = 1.0;
      frontier.push_back(std::move(init));

      std::vector<RelationalBranch> completed;
      std::size_t expanded = 0;
      std::size_t pruned = 0;
      bool any_cycle = false;
      bool any_conflict = false;
      bool branch_ambiguity = false;

      for (std::size_t depth = 0; depth < max_hops && !frontier.empty() &&
                                  expanded < cfg_.branch_max_expansions;
           ++depth) {
        std::vector<RelationalBranch> next_frontier;
        for (const auto& br : frontier) {
          if (br.reached_goal || br.hit_cycle || br.pruned) {
            completed.push_back(br);
            continue;
          }
          const std::string& cur = br.nodes.back();
          std::vector<const RelationalLink*> outgoing;
          for (const auto& lnk : query.relational_links) {
            if (lnk.subject == cur) {
              outgoing.push_back(&lnk);
            }
          }
          if (outgoing.empty()) {
            completed.push_back(br);
            continue;
          }
          if (outgoing.size() > 1) {
            branch_ambiguity = true;
          }
          for (const auto* lnk : outgoing) {
            if (expanded >= cfg_.branch_max_expansions) {
              ++pruned;
              break;
            }
            ++expanded;
            RelationalBranch nb = br;
            const bool is_cyc =
                (std::find(nb.nodes.begin(), nb.nodes.end(), lnk->object) != nb.nodes.end());
            if (is_cyc) {
              nb.hit_cycle = true;
              nb.pruned = true;
              nb.prune_reason = "cycle_detected";
              any_cycle = true;
              ++pruned;
              completed.push_back(std::move(nb));
              continue;
            }
            const double edge_c = std::clamp(lnk->confidence, 0.0, 1.0);
            nb.nodes.push_back(lnk->object);
            nb.relations.push_back(lnk->relation);
            nb.source_ids.push_back(lnk->source_id);
            nb.raw_confidence *= edge_c;
            nb.has_conflict = nb.has_conflict || lnk->has_conflict;
            if (lnk->has_conflict) any_conflict = true;
            // Contradiction-aware global scoring
            const double conflict_pen = (cfg_.enable_conflict_handling && lnk->has_conflict) ? 0.35 : 1.0;
            nb.score *= edge_c * conflict_pen;
            add_unique_str(vsa_refs, lnk->source_id + ":" + lnk->subject + "->" + lnk->object);

            if (nb.score < 0.05) {
              nb.pruned = true;
              nb.prune_reason = "low_score_pruned";
              ++pruned;
              completed.push_back(std::move(nb));
              continue;
            }
            if (!query.target_query_goal.empty() && lnk->object == query.target_query_goal) {
              nb.reached_goal = true;
              completed.push_back(std::move(nb));
              continue;
            }
            next_frontier.push_back(std::move(nb));
          }
        }
        // Beam-width pruning keeping globally highest-scoring branches
        std::sort(next_frontier.begin(), next_frontier.end(),
                  [](const RelationalBranch& a, const RelationalBranch& b) {
                    if (std::abs(a.score - b.score) > 1e-12) return a.score > b.score;
                    return a.nodes.size() < b.nodes.size();
                  });
        if (next_frontier.size() > cfg_.branch_beam_width) {
          pruned += (next_frontier.size() - cfg_.branch_beam_width);
          next_frontier.resize(cfg_.branch_beam_width);
        }
        frontier = std::move(next_frontier);
      }
      for (auto& rem : frontier) completed.push_back(std::move(rem));

      // Pick best valid branch: prefer reached_goal & conflict-free & highest global score
      const RelationalBranch* best_br = nullptr;
      for (const auto& br : completed) {
        if (br.nodes.size() <= 1 || br.hit_cycle) continue;
        if (!best_br) {
          best_br = &br;
          continue;
        }
        const bool br_goal = br.reached_goal;
        const bool best_goal = best_br->reached_goal;
        if (br_goal != best_goal) {
          if (br_goal) best_br = &br;
          continue;
        }
        if (cfg_.enable_conflict_handling && br.has_conflict != best_br->has_conflict) {
          if (!br.has_conflict) best_br = &br;
          continue;
        }
        if (br.score > best_br->score + 1e-12) {
          best_br = &br;
        }
      }

      res.branches_expanded = expanded;
      res.branches_pruned = pruned;
      res.cycle_detected = any_cycle;
      res.conflict_detected = res.conflict_detected || any_conflict;
      if (branch_ambiguity && completed.size() > 1) {
        // Only flag ambiguity if no single conflict-free goal branch dominates
        res.ambiguity_detected = true;
      }
      if (best_br) {
        res.relational_hops_used = best_br->nodes.size() - 1;
        res.relational_chain_confidence = best_br->raw_confidence;
        res.relational_conclusion = best_br->nodes.back();
        if (best_br->has_conflict) res.conflict_detected = true;
      } else {
        res.relational_hops_used = 0;
        res.relational_chain_confidence = 0.0;
        res.relational_conclusion = "";
      }
      res.explored_branches = std::move(completed);
    }

    add_step(ReasoningOp::RetrieveVsaRelation,
             start_node,
             res.relational_conclusion.empty() ? "none" : res.relational_conclusion,
             res.relational_chain_confidence,
             1.0 - res.relational_chain_confidence,
             res.cycle_detected ? "cycle_detected_stopped"
                                : (res.conflict_detected ? "relational_conflict_detected"
                                                         : "relational_chain_ok"),
             res.cycle_detected ? "WARN" : "OK",
             res.cycle_detected,
             {}, {}, {}, vsa_refs);
  }

  // Step 5: If outcome feedback accompanies query, evaluate evidence & update hypotheses
  if (query.has_expected_outcome && vec_finite(query.observed_outcome, cfg_.target_dim)) {
    auto evs = observe_outcome(query.step, query.observation, query.observed_outcome,
                               query.outcome_source_id, query.outcome_dependency_group,
                               query.outcome_reliability, false, query.experience_id,
                               EvidenceRole::Validation, true, query.domain_id);
    res.events.insert(res.events.end(), evs.begin(), evs.end());
    std::vector<std::uint64_t> ev_ids;
    std::vector<std::uint64_t> hyp_ids;
    for (const auto& h : hypotheses_) {
      if (!h.is_null_model) add_unique_u64(hyp_ids, h.id);
      for (const auto& ev : h.evidence_log) {
        if (ev.step == query.step && ev.role != EvidenceRole::Generation) {
          add_unique_u64(ev_ids, ev.evidence_id);
        }
      }
    }
    add_step(ReasoningOp::EvaluateEvidence, "observed_outcome", "posteriors_updated",
             0.8, 0.2, "outcome_evidence_evaluated", "OK", false, ev_ids, hyp_ids);
  } else {
    update_posteriors_and_statuses(query.observation, query.step, res.events, query.domain_id);
  }

  // Step 6: Competition among hypotheses (including null/noise model!)
  double best_c = -1.0;
  double second_c = 0.0;
  std::size_t best_idx = 0;
  double null_post = 0.0;
  bool any_conflict = res.conflict_detected;
  std::size_t eval_cnt = 0;
  std::vector<std::uint64_t> evaluated_hyp_ids;
  std::vector<std::uint64_t> evaluated_ev_ids;

  std::vector<bool> comp_eligible(hypotheses_.size(), false);
  bool any_non_null_strict = false;
  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    const auto& h = hypotheses_[i];
    if (h.status == HypothesisStatus::Rejected) continue;
    if (h.is_null_model) {
      comp_eligible[i] = true;
    } else if (is_context_match(h, query.observation, query.domain_id)) {
      comp_eligible[i] = true;
      any_non_null_strict = true;
    }
  }
  // If the query lies strictly between multiple disjoint hypotheses (e.g. origin boundary),
  // include same-domain in-radius non-rejected hypotheses so ambiguity is detected honestly.
  // Never resurrect a single unvalidated 1-sample hypothesis (e.g. angular OOD opposite direction).
  if (!any_non_null_strict) {
    std::vector<std::size_t> fallback_idxs;
    for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
      const auto& h = hypotheses_[i];
      if (h.status == HypothesisStatus::Rejected || h.is_null_model) continue;
      if (!query.domain_id.empty() && !h.domain_id.empty() && query.domain_id != h.domain_id) {
        continue;
      }
      if (!is_in_exception_context(h, query.observation) &&
          scope_distance(h, query.observation) <= cfg_.context_match_radius * 1.35) {
        fallback_idxs.push_back(i);
      }
    }
    if (fallback_idxs.size() >= 2) {
      for (std::size_t idx : fallback_idxs) {
        comp_eligible[idx] = true;
      }
    } else if (fallback_idxs.size() == 1) {
      const auto& h = hypotheses_[fallback_idxs[0]];
      if (h.scope_samples >= 2 && h.effective_support_n >= 1.0) {
        comp_eligible[fallback_idxs[0]] = true;
      }
    }
  }

  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    const auto& h = hypotheses_[i];
    if (h.status == HypothesisStatus::Rejected || !comp_eligible[i]) continue;
    ++eval_cnt;
    add_unique_u64(evaluated_hyp_ids, h.id);
    for (const auto& ev : h.evidence_log) {
      if (ev.role == EvidenceRole::Validation || ev.role == EvidenceRole::IndependentSupport ||
          ev.role == EvidenceRole::Contradiction) {
        add_unique_u64(evaluated_ev_ids, ev.evidence_id);
      }
    }
    if (h.is_null_model) null_post = h.confidence;
    if (h.conflict_detected) any_conflict = true;
    if (h.confidence > best_c) {
      second_c = std::max(0.0, best_c);
      best_c = h.confidence;
      best_idx = i;
    } else if (h.confidence > second_c) {
      second_c = h.confidence;
    }
  }

  // Fallback if all non-rejected hypotheses were out-of-context (shouldn't happen when null model enabled)
  if (eval_cnt == 0) {
    for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
      const auto& h = hypotheses_[i];
      if (h.status == HypothesisStatus::Rejected) continue;
      if (h.confidence > best_c) {
        best_c = h.confidence;
        best_idx = i;
      }
    }
  }

  res.hypotheses_evaluated = eval_cnt;
  res.null_model_posterior = null_post;
  res.conflict_detected = any_conflict;

  if (any_conflict) {
    res.events.push_back({"hypothesis.conflict_detected", "WARN", "competition",
                          "competing_evidence_present",
                          "{\"eval_count\":" + std::to_string(eval_cnt) + "}"});
  }

  if (hypotheses_.empty() || eval_cnt == 0) {
    res.decision = AbstentionDecision::InsufficientEvidence;
    res.rationale = "no_active_hypotheses";
    res.insufficient_evidence = true;
    res.uncertainty.knowledge_state = "InsufficientEvidence";
    ++total_abstained_;
    return res;
  }

  const auto& winner = hypotheses_[best_idx];
  res.winning_hypothesis_id = winner.id;
  res.winning_status = winner.status;
  res.winning_confidence = std::clamp(best_c, 0.0, 1.0);
  res.runner_up_confidence = std::clamp(second_c, 0.0, 1.0);
  res.margin = std::max(0.0, res.winning_confidence - res.runner_up_confidence);
  res.predicted_outcome = predict_with_hypothesis(winner, query.observation);
  res.epistemic_uncertainty = winner.epistemic_uncertainty;

  double best_nn = 0.0;
  double second_nn = 0.0;
  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    const auto& h = hypotheses_[i];
    if (h.status == HypothesisStatus::Rejected || h.is_null_model) continue;
    if (!comp_eligible[i]) continue;
    if (h.confidence > best_nn) {
      second_nn = best_nn;
      best_nn = h.confidence;
    } else if (h.confidence > second_nn) {
      second_nn = h.confidence;
    }
  }
  const double nn_margin = std::max(0.0, best_nn - second_nn);
  const bool non_null_exists = (eval_cnt > (cfg_.enable_null_model ? 1 : 0));

  res.noise_suspected = cfg_.enable_null_model &&
                        (winner.is_null_model || null_post >= cfg_.noise_dominance_threshold);
  res.insufficient_evidence =
      (!non_null_exists) ||
      (!winner.is_null_model && winner.effective_support_n < cfg_.min_effective_evidence);
  res.ambiguity_detected =
      res.ambiguity_detected ||
      (non_null_exists && second_nn > 0.12 && nn_margin < cfg_.ambiguity_margin);

  if (res.ambiguity_detected) {
    res.events.push_back({"hypothesis.ambiguous", "WARN", "hyp_" + std::to_string(winner.id),
                          "margin=" + std::to_string(res.margin),
                          "{\"top\":" + std::to_string(res.winning_confidence) +
                              ",\"runner\":" + std::to_string(res.runner_up_confidence) + "}"});
  }

  // Stage 6.3.1 (Phase G): Decomposed uncertainty components
  res.uncertainty.predictive_uncertainty = winner.predictive_uncertainty;
  res.uncertainty.epistemic_uncertainty =
      res.ood_detected ? std::max(winner.epistemic_uncertainty, 0.85) : winner.epistemic_uncertainty;
  res.uncertainty.evidence_reliability = winner.evidence_reliability_mean;
  res.uncertainty.ood_uncertainty = ood_u;
  if (cfg_.enable_uncertainty_assessment) {
    const double rel_factor = winner.is_null_model ? 0.5 : (0.25 + 0.75 * winner.evidence_reliability_mean);
    res.uncertainty.hypothesis_confidence =
        std::clamp(res.winning_confidence * (1.0 - ood_u) * rel_factor, 0.0, 1.0);
  } else {
    res.uncertainty.hypothesis_confidence = res.winning_confidence;
  }
  res.calibrated_confidence = res.uncertainty.hypothesis_confidence;
  res.epistemic_uncertainty = res.uncertainty.epistemic_uncertainty;

  // Step 7: Epistemic abstention decision (NEVER force a confident wrong answer!)
  if (cfg_.enable_abstention && cfg_.enable_uncertainty_assessment) {
    if (res.ood_detected) {
      res.decision = AbstentionDecision::OutOfDistribution;
      res.rationale = "ood_distance_exceeded_threshold";
      res.uncertainty.knowledge_state = "OutOfDistribution";
    } else if (res.noise_suspected && non_null_exists &&
               (winner.is_null_model ? (out_count_ >= 4) : (winner.effective_support_n >= 1.5))) {
      res.decision = AbstentionDecision::NoiseSuspected;
      res.rationale = "null_noise_model_competitive";
      res.uncertainty.knowledge_state = "NoiseSuspected";
    } else if (res.insufficient_evidence) {
      res.decision = AbstentionDecision::InsufficientEvidence;
      res.rationale = "effective_evidence_below_minimum";
      res.uncertainty.knowledge_state = "InsufficientEvidence";
    } else if (res.ambiguity_detected) {
      res.decision = AbstentionDecision::Ambiguous;
      res.rationale = "competing_hypotheses_within_ambiguity_margin";
      res.uncertainty.knowledge_state = "Ambiguous";
    } else if (res.conflict_detected && winner.contradiction_ratio >= 0.30) {
      res.decision = AbstentionDecision::ContradictoryEvidence;
      res.rationale = "unresolved_contradicting_evidence";
      res.uncertainty.knowledge_state = "ContradictoryEvidence";
    } else if (res.epistemic_uncertainty >= cfg_.abstention_uncertainty_threshold) {
      res.decision = AbstentionDecision::Abstain;
      res.rationale = "high_epistemic_uncertainty";
      res.uncertainty.knowledge_state = "Abstain";
    } else if (winner.confidence >= cfg_.confirmation_min_confidence &&
               winner.effective_support_n >= cfg_.confirmation_min_eff_evidence &&
               winner.contradiction_ratio < 0.15) {
      res.decision = AbstentionDecision::Prediction;
      res.rationale = "well_supported_within_observed_scope";
      res.uncertainty.knowledge_state = "Known";
    } else {
      res.decision = AbstentionDecision::TentativePrediction;
      res.rationale = "moderate_support_tentative";
      res.uncertainty.knowledge_state = "Tentative";
    }
  } else {
    res.decision = AbstentionDecision::Prediction;
    res.rationale = cfg_.enable_abstention ? "uncertainty_assessment_disabled_ablation"
                                           : "abstention_disabled_ablation";
    res.uncertainty.knowledge_state = "Known";
  }

  const bool abstained = is_abstain_decision(res.decision);
  if (abstained) {
    ++total_abstained_;
    res.events.push_back({"reasoning.abstained", "WARN",
                          abstention_decision_name(res.decision), res.rationale,
                          "{\"conf\":" + std::to_string(res.calibrated_confidence) +
                              ",\"unc\":" + std::to_string(res.epistemic_uncertainty) +
                              ",\"ood\":" + std::to_string(res.ood_distance) + "}"});
  }

  add_step(ReasoningOp::CompareCompetitors, "active=" + std::to_string(eval_cnt),
           "winner=hyp_" + std::to_string(res.winning_hypothesis_id),
           res.winning_confidence, res.epistemic_uncertainty,
           "margin=" + std::to_string(res.margin), "OK", false,
           evaluated_ev_ids, evaluated_hyp_ids);

  // Explicit Conflict Detection & Evaluation step (emitted ONLY when conflict signals/artifacts exist)
  if (cfg_.enable_conflict_handling) {
    bool has_direct_contradiction = false;
    bool has_conflicting_evidence = false;
    bool has_same_evidence_diff_interp = false;
    bool has_relational_conflict = false;
    bool has_rejected_conflict = false;
    bool has_active_winner_conflict = false;

    std::vector<std::uint64_t> conflict_hyp_ids;
    std::vector<std::uint64_t> conflict_ev_ids;
    std::vector<std::string> conflict_mem_refs;
    std::vector<std::string> conflict_vsa_refs;

    for (const auto& h : hypotheses_) {
      if (h.is_null_model) continue;
      if (h.status == HypothesisStatus::Rejected && h.effective_contradict_n > 0.0) {
        has_rejected_conflict = true;
        has_direct_contradiction = true;
        add_unique_u64(conflict_hyp_ids, h.id);
        for (const auto& ev : h.evidence_log) {
          if (ev.kind == EvidenceKind::Contradicting || ev.kind == EvidenceKind::Supporting) {
            add_unique_u64(conflict_ev_ids, ev.evidence_id);
          }
        }
        continue;
      }
      const bool h_has_con = (h.effective_contradict_n > 0.0) ||
                             (h.status == HypothesisStatus::Contradicted) ||
                             h.conflict_detected;
      if (h_has_con) {
        add_unique_u64(conflict_hyp_ids, h.id);
        if (h.effective_support_n > 0.0 && h.effective_contradict_n > 0.0) {
          has_conflicting_evidence = true;
        } else {
          has_direct_contradiction = true;
        }
        for (const auto& ev : h.evidence_log) {
          if (ev.kind == EvidenceKind::Contradicting ||
              (h.effective_support_n > 0.0 && ev.kind == EvidenceKind::Supporting)) {
            add_unique_u64(conflict_ev_ids, ev.evidence_id);
          }
        }
      }
    }

    // Check same-experience / same-signature evidence interpreted differently across hypotheses
    for (std::size_t ia = 0; ia < hypotheses_.size(); ++ia) {
      const auto& ha = hypotheses_[ia];
      if (ha.is_null_model) continue;
      for (std::size_t ib = ia + 1; ib < hypotheses_.size(); ++ib) {
        const auto& hb = hypotheses_[ib];
        if (hb.is_null_model) continue;
        for (const auto& ea : ha.evidence_log) {
          for (const auto& eb : hb.evidence_log) {
            const bool same_exp =
                (ea.source_experience_id != 0 && ea.source_experience_id == eb.source_experience_id);
            const bool same_sig =
                (ea.content_signature_hash != 0 &&
                 ea.content_signature_hash == eb.content_signature_hash &&
                 ea.observation.size() == eb.observation.size() &&
                 vec_mse(ea.observation, eb.observation) < 1e-6);
            if (!same_exp && !same_sig) continue;
            const bool opposite_kind =
                ((ea.kind == EvidenceKind::Supporting && eb.kind == EvidenceKind::Contradicting) ||
                 (eb.kind == EvidenceKind::Supporting && ea.kind == EvidenceKind::Contradicting) ||
                 (ea.kind == EvidenceKind::Supporting && eb.kind == EvidenceKind::Neutral &&
                  eb.residual > 0.45 * cfg_.falsification_residual_thresh) ||
                 (eb.kind == EvidenceKind::Supporting && ea.kind == EvidenceKind::Neutral &&
                  ea.residual > 0.45 * cfg_.falsification_residual_thresh));
            if (opposite_kind) {
              has_same_evidence_diff_interp = true;
              add_unique_u64(conflict_hyp_ids, ha.id);
              add_unique_u64(conflict_hyp_ids, hb.id);
              add_unique_u64(conflict_ev_ids, ea.evidence_id);
              add_unique_u64(conflict_ev_ids, eb.evidence_id);
            }
          }
        }
      }
    }

    // Check conflicting memory hints
    for (std::size_t i = 0; i < query.memory_hints.size(); ++i) {
      const auto& ma = query.memory_hints[i];
      if (ma.has_conflict) {
        has_conflicting_evidence = true;
        add_unique_str(conflict_mem_refs, ma.store_origin + ":" + ma.source_id);
      }
      for (std::size_t j = i + 1; j < query.memory_hints.size(); ++j) {
        const auto& mb = query.memory_hints[j];
        if (vec_finite(ma.observation, cfg_.obs_dim) &&
            vec_finite(mb.observation, cfg_.obs_dim) &&
            vec_finite(ma.outcome, cfg_.target_dim) &&
            vec_finite(mb.outcome, cfg_.target_dim)) {
          const double obs_d = std::sqrt(vec_mse(ma.observation, mb.observation) *
                                         static_cast<double>(std::max<std::size_t>(1, cfg_.obs_dim)));
          const double out_d = std::sqrt(vec_mse(ma.outcome, mb.outcome));
          if (obs_d <= cfg_.context_match_radius * 0.5 && out_d > cfg_.falsification_residual_thresh) {
            has_conflicting_evidence = true;
            add_unique_str(conflict_mem_refs, ma.store_origin + ":" + ma.source_id);
            add_unique_str(conflict_mem_refs, mb.store_origin + ":" + mb.source_id);
          }
        }
      }
    }

    // Check relational link conflicts
    for (const auto& lnk : query.relational_links) {
      if (lnk.has_conflict) {
        has_relational_conflict = true;
        add_unique_str(conflict_vsa_refs, lnk.source_id + ":" + lnk.subject + "->" + lnk.object);
      }
    }
    if (res.ambiguity_detected && non_null_exists && !winner.is_null_model) {
      for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
        if (i == best_idx) continue;
        const auto& h = hypotheses_[i];
        if (h.status == HypothesisStatus::Rejected || h.is_null_model) continue;
        if (h.confidence > 0.12 &&
            std::sqrt(vec_mse(predict_with_hypothesis(h, query.observation), res.predicted_outcome)) >
                cfg_.falsification_residual_thresh) {
          add_unique_u64(conflict_hyp_ids, winner.id);
          add_unique_u64(conflict_hyp_ids, h.id);
          has_conflicting_evidence = true;
        }
      }
    }

    const bool any_conflict_eval = has_direct_contradiction || has_conflicting_evidence ||
                                   has_same_evidence_diff_interp || has_relational_conflict ||
                                   res.conflict_detected;
    if (any_conflict_eval) {
      has_active_winner_conflict =
          winner.conflict_detected ||
          (winner.contradiction_ratio >= 0.25) ||
          (winner.status == HypothesisStatus::Contradicted) ||
          (res.decision == AbstentionDecision::ContradictoryEvidence) ||
          (res.decision == AbstentionDecision::Ambiguous);

      bool clean_rel_bypass = false;
      if (has_relational_conflict && !res.explored_branches.empty()) {
        for (const auto& br : res.explored_branches) {
          if (br.reached_goal && !br.has_conflict && !br.hit_cycle) {
            clean_rel_bypass = true;
            break;
          }
        }
      }

      const bool conflict_resolved =
          !has_active_winner_conflict &&
          (res.decision == AbstentionDecision::Prediction ||
           res.decision == AbstentionDecision::TentativePrediction) &&
          (has_rejected_conflict || clean_rel_bypass ||
           (winner.effective_support_n >= 2.0 && winner.contradiction_ratio < 0.15));

      std::string classification;
      if (has_same_evidence_diff_interp) {
        classification = "same_evidence_different_interpretation";
      } else if (has_conflicting_evidence && !has_direct_contradiction) {
        classification = "conflicting_evidence";
      } else if (has_conflicting_evidence && has_direct_contradiction) {
        classification = (winner.effective_support_n > 0.0 && winner.effective_contradict_n > 0.0)
                             ? "conflicting_evidence"
                             : "direct_contradiction";
      } else if (has_direct_contradiction) {
        classification = "direct_contradiction";
      } else {
        classification = "relational_conflict";
      }

      std::string resolution_outcome;
      if (conflict_resolved) {
        resolution_outcome = has_rejected_conflict
                                 ? "resolved_rejected_conflicted_hypothesis"
                                 : (clean_rel_bypass ? "resolved_clean_branch_selected"
                                                     : "resolved");
      } else if (res.decision == AbstentionDecision::ContradictoryEvidence) {
        resolution_outcome = "unresolved_abstained_contradictory";
      } else if (res.decision == AbstentionDecision::Ambiguous) {
        resolution_outcome = "unresolved_deferred_ambiguous";
      } else {
        resolution_outcome = "unresolved_conflict";
      }

      add_step(ReasoningOp::DetectConflict,
               "hyps=" + std::to_string(conflict_hyp_ids.size()) +
                   ",evs=" + std::to_string(conflict_ev_ids.size()),
               classification + ":" + resolution_outcome,
               res.calibrated_confidence, res.epistemic_uncertainty,
               "class=" + classification + ";outcome=" + resolution_outcome,
               conflict_resolved ? "OK" : "WARN",
               false, conflict_ev_ids, conflict_hyp_ids, conflict_mem_refs, conflict_vsa_refs);
      if (!res.trace.empty() && res.trace.back().op == ReasoningOp::DetectConflict) {
        res.trace.back().conflict_classification = classification;
        res.trace.back().conflict_resolution_outcome = resolution_outcome;
      }
      res.events.push_back({"conflict.evaluated", conflict_resolved ? "OK" : "WARN",
                            classification, resolution_outcome,
                            "{\"hyps\":" + std::to_string(conflict_hyp_ids.size()) +
                                ",\"evs\":" + std::to_string(conflict_ev_ids.size()) +
                                ",\"resolved\":" + (conflict_resolved ? "true" : "false") + "}"});
    }
  }

  add_step(ReasoningOp::EstimateUncertainty, "winner=hyp_" + std::to_string(winner.id),
           res.uncertainty.knowledge_state,
           res.calibrated_confidence, res.epistemic_uncertainty,
           "ood_u=" + std::to_string(res.uncertainty.ood_uncertainty) +
               " pred_u=" + std::to_string(res.uncertainty.predictive_uncertainty),
           abstained ? "WARN" : "OK", false, evaluated_ev_ids, {winner.id});
  add_step(ReasoningOp::AbstainOrCommit, "decision", abstention_decision_name(res.decision),
           1.0 - res.epistemic_uncertainty, res.epistemic_uncertainty,
           res.rationale, abstained ? "ABSTAINED" : "OK", false,
           {}, {winner.id}, {}, {}, {}, false, 0.0, abstained ? res.rationale : "");

  res.hypotheses_generated = static_cast<std::size_t>(total_generated_ - gen_before);
  res.hypotheses_rejected = static_cast<std::size_t>(total_rejected_ - rej_before);
  res.hypotheses_revised = static_cast<std::size_t>(total_revised_ - rev_before);
  res.duplicate_evidence_blocked = static_cast<std::size_t>(total_duplicates_blocked_ - dup_before);
  res.self_support_blocked = static_cast<std::size_t>(total_self_support_blocked_ - self_before);
  return res;
}

bool HypothesisEngine::validate_reasoning_trace(const ReasoningResult& res,
                                                std::string* out_error) const {
  std::set<std::uint64_t> known_hyps;
  std::set<std::uint64_t> known_evs;
  for (const auto& h : hypotheses_) {
    known_hyps.insert(h.id);
    for (const auto& ev : h.evidence_log) {
      known_evs.insert(ev.evidence_id);
    }
  }
  for (std::size_t i = 0; i < res.trace.size(); ++i) {
    const auto& st = res.trace[i];
    if (st.step_index != i) {
      if (out_error) *out_error = "non_sequential_step_index";
      return false;
    }
    if (st.has_parent_step && st.parent_step_id >= st.step_index) {
      if (out_error) *out_error = "invalid_parent_dag_cycle";
      return false;
    }
    for (std::uint64_t hid : st.hypothesis_ids) {
      if (known_hyps.count(hid) == 0) {
        if (out_error) *out_error = "unknown_hypothesis_id:" + std::to_string(hid);
        return false;
      }
    }
    for (std::uint64_t eid : st.evidence_ids) {
      if (known_evs.count(eid) == 0) {
        if (out_error) *out_error = "unknown_evidence_id:" + std::to_string(eid);
        return false;
      }
    }
  }
  return true;
}

void HypothesisEngine::record_calibration_sample(double predicted_confidence,
                                                 bool outcome_correct,
                                                 bool abstained,
                                                 bool should_abstain) {
  const CalibrationSample s{std::clamp(predicted_confidence, 0.0, 1.0),
                            outcome_correct, abstained, should_abstain};
  if (cal_samples_.size() < kMaxCalibrationSamples) {
    cal_samples_.push_back(s);
  } else {
    cal_samples_[cal_write_idx_ % kMaxCalibrationSamples] = s;
    cal_write_idx_ = (cal_write_idx_ + 1) % kMaxCalibrationSamples;
  }
}

CalibrationStats HypothesisEngine::calibration_stats() const noexcept {
  CalibrationStats st;
  st.total_evaluated = cal_samples_.size();
  if (cal_samples_.empty()) return st;

  constexpr std::size_t kBins = 10;
  std::array<double, kBins> bin_conf{};
  std::array<double, kBins> bin_acc{};
  std::array<std::size_t, kBins> bin_cnt{};
  double brier_sum = 0.0;

  for (const auto& s : cal_samples_) {
    const double y = s.correct ? 1.0 : 0.0;
    const double err = s.confidence - y;
    brier_sum += err * err;

    const std::size_t b = std::min<std::size_t>(
        kBins - 1, static_cast<std::size_t>(std::floor(s.confidence * static_cast<double>(kBins))));
    bin_conf[b] += s.confidence;
    bin_acc[b] += y;
    ++bin_cnt[b];

    if (s.abstained) {
      ++st.abstained;
    } else {
      ++st.non_abstained;
      if (!s.correct) {
        ++st.wrong_non_abstained;
        if (s.confidence >= 0.70) ++st.false_confident;
      }
    }
    if (s.should_abstain) {
      ++st.true_abstention_opportunities;
      if (s.abstained) ++st.correct_abstentions;
    } else {
      ++st.clean_opportunities;
      if (s.abstained) ++st.false_abstentions;
    }
  }

  st.brier_score = brier_sum / static_cast<double>(st.total_evaluated);
  double ece = 0.0;
  st.reliability_bins.reserve(kBins);
  for (std::size_t b = 0; b < kBins; ++b) {
    ReliabilityBin rb;
    rb.lower = static_cast<double>(b) / static_cast<double>(kBins);
    rb.upper = static_cast<double>(b + 1) / static_cast<double>(kBins);
    rb.count = bin_cnt[b];
    if (bin_cnt[b] > 0) {
      const double cnt_d = static_cast<double>(bin_cnt[b]);
      rb.mean_confidence = bin_conf[b] / cnt_d;
      rb.empirical_accuracy = bin_acc[b] / cnt_d;
      ece += (cnt_d / static_cast<double>(st.total_evaluated)) *
             std::abs(rb.mean_confidence - rb.empirical_accuracy);
    }
    st.reliability_bins.push_back(rb);
  }
  st.ece = ece;
  st.coverage = static_cast<double>(st.non_abstained) / static_cast<double>(st.total_evaluated);
  st.selective_risk = (st.non_abstained > 0)
                          ? (static_cast<double>(st.wrong_non_abstained) /
                             static_cast<double>(st.non_abstained))
                          : 0.0;
  st.false_confidence_rate = (st.non_abstained > 0)
                                 ? (static_cast<double>(st.false_confident) /
                                    static_cast<double>(st.non_abstained))
                                 : 0.0;
  st.correct_abstention_rate = (st.true_abstention_opportunities > 0)
                                   ? (static_cast<double>(st.correct_abstentions) /
                                      static_cast<double>(st.true_abstention_opportunities))
                                   : 0.0;
  st.false_abstention_rate = (st.clean_opportunities > 0)
                                 ? (static_cast<double>(st.false_abstentions) /
                                    static_cast<double>(st.clean_opportunities))
                                 : 0.0;
  return st;
}

void HypothesisEngine::reset_calibration() {
  cal_samples_.clear();
}

std::size_t HypothesisEngine::active_hypothesis_count() const noexcept {
  std::size_t c = 0;
  for (const auto& h : hypotheses_) {
    if (h.status != HypothesisStatus::Rejected) ++c;
  }
  return c;
}

std::size_t HypothesisEngine::rejected_hypothesis_count() const noexcept {
  std::size_t c = 0;
  for (const auto& h : hypotheses_) {
    if (h.status == HypothesisStatus::Rejected) ++c;
  }
  return c;
}

std::size_t HypothesisEngine::evidence_count_total() const noexcept {
  std::size_t c = 0;
  for (const auto& h : hypotheses_) {
    c += h.evidence_log.size();
  }
  return c;
}

}  // namespace redqueen::reasoning
