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
  cal_samples_.clear();
  obs_mean_ = math::Vector(cfg_.obs_dim, 0.0);
  obs_m2_ = math::Vector(cfg_.obs_dim, 0.0);
  obs_count_ = 0;
  out_mean_ = math::Vector(cfg_.target_dim, 0.0);
  out_m2_ = math::Vector(cfg_.target_dim, 0.0);
  out_count_ = 0;
  next_hyp_id_ = 1;
  next_ev_id_ = 1;
  total_generated_ = 0;
  total_rejected_ = 0;
  total_revised_ = 0;
  total_abstained_ = 0;
  total_duplicates_blocked_ = 0;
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
                                               double weight) {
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

bool HypothesisEngine::is_duplicate_evidence(const HypothesisEntry& h,
                                             const HypothesisEvidence& ev) const noexcept {
  for (const auto& prev : h.evidence_log) {
    if (ev.evidence_id != 0 && prev.evidence_id == ev.evidence_id) {
      return true;
    }
    if (prev.source_id == ev.source_id && prev.step == ev.step &&
        vec_l2_diff(prev.observation, ev.observation) < 1e-6 &&
        vec_l2_diff(prev.outcome, ev.outcome) < 1e-6) {
      return true;
    }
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
  // Correlation-aware effective sample size accounting (no double-counting correlated sources!)
  struct GroupAgg {
    double sup_sum = 0.0;
    double con_sum = 0.0;
    double rel_sum = 0.0;
    std::size_t sup_cnt = 0;
    std::size_t con_cnt = 0;
    double llr_sum = 0.0;
    std::size_t cnt = 0;
  };
  std::map<std::string, GroupAgg> groups;
  std::set<std::string> indep_sources;

  for (const auto& ev : h.evidence_log) {
    if (ev.kind == EvidenceKind::Missing || ev.kind == EvidenceKind::Unreliable) {
      continue;
    }
    const std::string gkey = cfg_.enable_correlation_discount
                                 ? (ev.dependency_group.empty() ? ev.source_id : ev.dependency_group)
                                 : (ev.source_id + "#" + std::to_string(ev.evidence_id));
    auto& g = groups[gkey];
    g.rel_sum += ev.reliability;
    g.llr_sum += ev.log_likelihood_ratio * ev.reliability;
    ++g.cnt;
    if (ev.kind == EvidenceKind::Supporting ||
        (ev.kind == EvidenceKind::Independent && ev.log_likelihood_ratio >= 0.0) ||
        (ev.kind == EvidenceKind::Correlated && ev.log_likelihood_ratio >= 0.0)) {
      g.sup_sum += ev.reliability;
      ++g.sup_cnt;
    } else if (ev.kind == EvidenceKind::Contradicting ||
               (ev.kind == EvidenceKind::Independent && ev.log_likelihood_ratio < 0.0) ||
               (ev.kind == EvidenceKind::Correlated && ev.log_likelihood_ratio < 0.0)) {
      g.con_sum += ev.reliability;
      ++g.con_cnt;
    }
    if (ev.independent && ev.reliability >= 0.4) {
      indep_sources.insert(gkey);
    }
  }

  double eff_sup = 0.0;
  double eff_con = 0.0;
  double eff_llr = 0.0;
  for (const auto& [_, g] : groups) {
    if (g.cnt == 0) continue;
    // Sub-linear damping inside a correlated dependency group:
    // 1 source = 1.0x; 10 correlated copies = ~1.35x (NOT 10x!)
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
  h.independent_sources = indep_sources.size();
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
    double prior) {
  if (!cfg_.enable_generation || !vec_finite(obs, cfg_.obs_dim) ||
      !vec_finite(outcome, cfg_.target_dim)) {
    return 0;
  }

  HypothesisEntry h;
  h.id = next_hyp_id_++;
  h.parent_id = parent_id;
  h.created_step = step;
  h.last_updated_step = step;
  h.status = HypothesisStatus::Candidate;
  h.origin = origin;
  h.provenance = provenance;
  h.context_centroid = obs;
  h.context_m2 = math::Vector(cfg_.obs_dim, 0.0);
  h.scope_samples = 1;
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
  h.epistemic_uncertainty = 0.85;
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
    // Never evict the null/noise model. Evict oldest Rejected first, then lowest-confidence Candidate.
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
                                                      std::vector<ReasoningEvent>& events) {
  ensure_null_model();
  if (hypotheses_.empty()) return;

  // Softmax over log(prior) + cumulative_log_lik - scope_penalty (for non-null hypotheses)
  std::vector<double> log_posts(hypotheses_.size(), -1e9);
  double max_lp = -1e18;
  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    const auto& h = hypotheses_[i];
    if (h.status == HypothesisStatus::Rejected) {
      log_posts[i] = -30.0;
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
      const double con_pen = cfg_.enable_conflict_handling ? (1.2 * h.contradiction_ratio) : 0.0;
      log_posts[i] = safe_log(h.prior) + h.cumulative_log_lik - scope_pen - exc_pen - con_pen;
    }
    if (log_posts[i] > max_lp) max_lp = log_posts[i];
  }

  double sum_exp = 0.0;
  for (double& lp : log_posts) {
    lp = std::exp(std::clamp(lp - max_lp, -40.0, 0.0));
    sum_exp += lp;
  }
  const double inv_sum = (sum_exp > 1e-18) ? (1.0 / sum_exp) : 0.0;

  // Entropy of posterior for epistemic uncertainty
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
    h.epistemic_uncertainty = std::clamp(
        0.42 * norm_ent + 0.38 * evid_lack + 0.20 * h.contradiction_ratio, 0.0, 1.0);

    if (h.status == HypothesisStatus::Rejected) {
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

std::vector<ReasoningEvent> HypothesisEngine::observe_outcome(
    std::uint64_t step,
    const math::Vector& observation,
    const math::Vector& actual_outcome,
    const std::string& source_id,
    const std::string& dependency_group,
    double reliability,
    bool is_conflict) {
  std::vector<ReasoningEvent> events;
  if (!vec_finite(observation, cfg_.obs_dim) || !vec_finite(actual_outcome, cfg_.target_dim)) {
    return events;
  }
  const double rel = std::clamp(std::isfinite(reliability) ? reliability : 0.0, 0.0, 1.0);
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
        ev.source_id = source_id;
        ev.dependency_group = dependency_group;
        ev.observation = observation;
        ev.outcome = actual_outcome;
        ev.reliability = rel;
        ev.residual = std::sqrt(null_mse);
        // Null hypothesis log-likelihood relative to baseline noise floor
        const double sigma2 = std::max(0.08, h.residual_var_ema);
        const double llr = std::clamp(0.45 * (sigma2 - null_mse) / sigma2, -1.8, 1.8);
        ev.log_likelihood_ratio = llr;
        ev.independent = (source_id != dependency_group || dependency_group == "env");
        ev.kind = (rel < 0.25) ? EvidenceKind::Unreliable
                               : (llr >= 0.0 ? EvidenceKind::Supporting : EvidenceKind::Neutral);
        if (!is_duplicate_evidence(h, ev)) {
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

    // Check duplicate evidence before updating!
    HypothesisEvidence ev;
    ev.evidence_id = next_ev_id_++;
    ev.step = step;
    ev.source_id = source_id;
    ev.dependency_group = dependency_group;
    ev.observation = observation;
    ev.outcome = actual_outcome;
    ev.reliability = rel;
    ev.residual = rmse;
    ev.provenance = source_id;
    ev.independent = !is_conflict && (rel >= 0.4);

    if (is_duplicate_evidence(h, ev)) {
      ++total_duplicates_blocked_;
      continue;
    }

    const double sd = scope_distance(h, observation);
    const bool in_exc = is_in_exception_context(h, observation);
    const bool in_scope = !in_exc && ((sd <= cfg_.context_match_radius * 1.35) || (h.scope_samples < 3));

    if (in_exc) {
      // Explicit scope exception: do not update weights or falsify this hypothesis outside its scope.
      continue;
    }

    // Log-likelihood ratio compares hypothesis MSE against the null/noise marginal MSE
    const double ref_var = std::max(0.08, std::min(1.5, null_mse + 0.06));
    const double llr = std::clamp(0.8 * (ref_var - mse) / ref_var, -3.5, 3.0);
    ev.log_likelihood_ratio = llr;

    if (rel < 0.25) {
      ev.kind = EvidenceKind::Unreliable;
    } else if (is_conflict || (rmse > cfg_.falsification_residual_thresh && llr < -0.25 && in_scope)) {
      ev.kind = EvidenceKind::Contradicting;
      ++h.consecutive_contradictions;
      events.push_back({"evidence.contradicted", "WARN", "hyp_" + std::to_string(h.id),
                        "rmse=" + std::to_string(rmse),
                        "{\"ev_id\":" + std::to_string(ev.evidence_id) +
                            ",\"source\":\"" + json_esc(source_id) + "\"}"});
    } else if (llr >= 0.0 || rmse <= 0.35) {
      ev.kind = EvidenceKind::Supporting;
      h.consecutive_contradictions = 0;
      events.push_back({"evidence.supported", "OK", "hyp_" + std::to_string(h.id),
                        "rmse=" + std::to_string(rmse),
                        "{\"ev_id\":" + std::to_string(ev.evidence_id) +
                            ",\"source\":\"" + json_esc(source_id) + "\"}"});
    } else {
      ev.kind = EvidenceKind::Neutral;
    }

    const std::uint64_t ev_id = ev.evidence_id;
    append_evidence(h, std::move(ev));
    h.recent_mse_ema = 0.75 * h.recent_mse_ema + 0.25 * mse;
    h.residual_var_ema = 0.85 * h.residual_var_ema + 0.15 * std::max(0.02, mse);

    // Update model only with reliable, non-conflicting, in-scope observations!
    if (rel >= 0.25 && !is_conflict && in_scope &&
        (rmse <= cfg_.falsification_residual_thresh * 1.1 || h.scope_samples < 3)) {
      update_hypothesis_model(h, observation, actual_outcome, rel);
      h.last_prediction = predict_with_hypothesis(h, observation);
    }

    recompute_hypothesis_evidence_stats(h);

    // Hypothesis revision vs replacement check (keep full revision history!)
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

  // Dynamic hypothesis generation when existing hypotheses fail to explain reliable observation
  const bool unexplained =
      cfg_.enable_generation && rel >= 0.4 &&
      (best_non_null_idx >= hypotheses_.size() ||
       best_non_null_mse > cfg_.falsification_residual_thresh * cfg_.falsification_residual_thresh);
  if (unexplained) {
    const std::uint64_t parent_id =
        (best_non_null_idx < hypotheses_.size()) ? hypotheses_[best_non_null_idx].id : 0;
    const std::string origin = is_conflict ? "contradiction_branch" : "observation_error";
    const std::uint64_t new_id = create_hypothesis_from_observation(
        observation, actual_outcome, step, origin, source_id, parent_id, 0.55);
    if (new_id != 0) {
      events.push_back({"hypothesis.generated", "OK", "hyp_" + std::to_string(new_id), origin,
                        "{\"parent_id\":" + std::to_string(parent_id) +
                            ",\"source\":\"" + json_esc(source_id) + "\"}"});
      // Seed the newly spawned hypothesis with the evidence that triggered it
      for (auto& h : hypotheses_) {
        if (h.id == new_id) {
          HypothesisEvidence sev;
          sev.evidence_id = next_ev_id_++;
          sev.step = step;
          sev.source_id = source_id;
          sev.dependency_group = dependency_group;
          sev.kind = EvidenceKind::Supporting;
          sev.observation = observation;
          sev.outcome = actual_outcome;
          sev.reliability = rel;
          sev.residual = 0.0;
          sev.log_likelihood_ratio = 0.85;
          sev.independent = true;
          sev.provenance = origin;
          append_evidence(h, std::move(sev));
          recompute_hypothesis_evidence_stats(h);
          if (parent_id != 0 && cfg_.enable_revision) {
            ++total_revised_;
            append_revision(h, step, RevisionAction::Revised, HypothesisStatus::Candidate,
                            HypothesisStatus::WeaklySupported, 0.55, 0.60, 0,
                            "branched_from_falsified_parent");
            events.push_back({"reasoning.revised", "OK", "hyp_" + std::to_string(new_id),
                              "branched_from_parent",
                              "{\"parent_id\":" + std::to_string(parent_id) + "}"});
          }
          break;
        }
      }
    }
  }

  update_posteriors_and_statuses(observation, step, events);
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
    ++total_abstained_;
    return res;
  }

  ensure_null_model();
  const std::uint64_t gen_before = total_generated_;
  const std::uint64_t rej_before = total_rejected_;
  const std::uint64_t rev_before = total_revised_;
  const std::uint64_t dup_before = total_duplicates_blocked_;

  auto add_step = [&](ReasoningOp op, const std::string& in_ref, const std::string& out_ref,
                      double conf, const std::string& notes, bool cyc = false) {
    if (res.trace.size() >= cfg_.max_reasoning_steps) return;
    ReasoningStep st;
    st.step_index = res.trace.size();
    st.op = op;
    st.input_ref = in_ref;
    st.output_ref = out_ref;
    st.confidence = conf;
    st.cycle_guarded = cyc;
    st.notes = notes;
    res.trace.push_back(std::move(st));
    res.events.push_back({"reasoning.step_completed", cyc ? "WARN" : "OK",
                          "step_" + std::to_string(res.trace.size() - 1), notes,
                          "{\"op\":" + std::to_string(static_cast<int>(op)) +
                              ",\"conf\":" + std::to_string(conf) + "}"});
  };

  // Step 1: Observe input & compute OOD distance BEFORE updating global stats
  const double ood = compute_ood_distance(query.observation);
  res.ood_distance = ood;
  res.ood_detected = (obs_count_ >= 6) && (ood > cfg_.ood_distance_threshold);
  add_step(ReasoningOp::ObserveInput, "obs", "ood=" + std::to_string(ood),
           res.ood_detected ? 0.2 : 1.0,
           res.ood_detected ? "out_of_distribution_detected" : "in_distribution");

  // Step 2: Integrate optional memory hints (WM / DAM / WorldModel) when enabled
  if (cfg_.enable_memory_retrieval && !query.memory_hints.empty()) {
    for (const auto& mh : query.memory_hints) {
      if (!vec_finite(mh.observation, cfg_.obs_dim) || !vec_finite(mh.outcome, cfg_.target_dim)) {
        continue;
      }
      auto evs = observe_outcome(query.step, mh.observation, mh.outcome, mh.source_id,
                                 mh.dependency_group, mh.reliability, mh.has_conflict);
      res.events.insert(res.events.end(), evs.begin(), evs.end());
    }
    add_step(ReasoningOp::RetrieveMemory,
             "hints=" + std::to_string(query.memory_hints.size()),
             "hyps=" + std::to_string(hypotheses_.size()), 0.85,
             "memory_hints_integrated");
  }

  // Step 3: Multi-step VSA relational reasoning with cycle/self-support/conflict guards
  if (cfg_.enable_memory_retrieval && !query.relational_links.empty()) {
    std::set<std::string> visited;
    std::string cur = query.target_query_subject.empty()
                          ? query.relational_links.front().subject
                          : query.target_query_subject;
    double chain_conf = 1.0;
    std::size_t hops = 0;
    bool hit_cycle = false;
    bool hit_conflict = false;
    visited.insert(cur);
    const std::size_t max_hops = std::min<std::size_t>(cfg_.max_reasoning_steps, 6);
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
      if (candidates_from_cur > 1) {
        res.ambiguity_detected = true;
      }
      if (visited.count(best_link->object) > 0) {
        hit_cycle = true;
        break;
      }
      cur = best_link->object;
      visited.insert(cur);
      chain_conf *= std::clamp(best_link->confidence, 0.0, 1.0);
      ++hops;
      if (!query.target_query_goal.empty() && cur == query.target_query_goal) {
        break;
      }
    }
    res.cycle_detected = hit_cycle;
    res.conflict_detected = res.conflict_detected || hit_conflict;
    res.relational_hops_used = hops;
    res.relational_chain_confidence = (hops > 0) ? chain_conf : 0.0;
    res.relational_conclusion = (hops > 0) ? cur : "";
    add_step(ReasoningOp::RetrieveVsaRelation,
             query.target_query_subject.empty() ? "chain_start" : query.target_query_subject,
             res.relational_conclusion.empty() ? "none" : res.relational_conclusion,
             res.relational_chain_confidence,
             hit_cycle ? "cycle_detected_stopped"
                       : (hit_conflict ? "relational_conflict_detected" : "relational_chain_ok"),
             hit_cycle);
  }

  // Step 4: If outcome feedback accompanies the query, evaluate evidence & update hypotheses
  if (query.has_expected_outcome && vec_finite(query.observed_outcome, cfg_.target_dim)) {
    auto evs = observe_outcome(query.step, query.observation, query.observed_outcome,
                               query.outcome_source_id, query.outcome_dependency_group,
                               query.outcome_reliability, false);
    res.events.insert(res.events.end(), evs.begin(), evs.end());
  } else {
    update_posteriors_and_statuses(query.observation, query.step, res.events);
  }

  // Step 5: Competition among hypotheses (including null/noise model!)
  double best_c = -1.0;
  double second_c = 0.0;
  std::size_t best_idx = 0;
  double null_post = 0.0;
  bool any_conflict = res.conflict_detected;
  std::size_t eval_cnt = 0;

  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    const auto& h = hypotheses_[i];
    if (h.status == HypothesisStatus::Rejected) continue;
    ++eval_cnt;
    if (h.is_null_model) {
      null_post = h.confidence;
    }
    if (h.conflict_detected) {
      any_conflict = true;
    }
    if (h.confidence > best_c) {
      second_c = std::max(0.0, best_c);
      best_c = h.confidence;
      best_idx = i;
    } else if (h.confidence > second_c) {
      second_c = h.confidence;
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

  // Also track top two NON-NULL causal hypotheses so ambiguity between explanations is never masked.
  double best_nn = 0.0;
  double second_nn = 0.0;
  for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
    const auto& h = hypotheses_[i];
    if (h.status == HypothesisStatus::Rejected || h.is_null_model) continue;
    if (h.confidence > best_nn) {
      second_nn = best_nn;
      best_nn = h.confidence;
    } else if (h.confidence > second_nn) {
      second_nn = h.confidence;
    }
  }
  const double nn_margin = std::max(0.0, best_nn - second_nn);

  // Check if winning hypothesis is the null/noise model or below noise dominance threshold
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

  // Step 6: Epistemic abstention decision (NEVER force a confident wrong answer!)
  if (cfg_.enable_abstention) {
    if (res.ood_detected) {
      res.decision = AbstentionDecision::OutOfDistribution;
      res.rationale = "ood_distance_exceeded_threshold";
      res.epistemic_uncertainty = std::max(res.epistemic_uncertainty, 0.85);
    } else if (res.noise_suspected && non_null_exists && winner.effective_support_n >= 1.5) {
      res.decision = AbstentionDecision::NoiseSuspected;
      res.rationale = "null_noise_model_competitive";
    } else if (res.insufficient_evidence) {
      res.decision = AbstentionDecision::InsufficientEvidence;
      res.rationale = "effective_evidence_below_minimum";
    } else if (res.ambiguity_detected) {
      res.decision = AbstentionDecision::Ambiguous;
      res.rationale = "competing_hypotheses_within_ambiguity_margin";
    } else if (res.epistemic_uncertainty >= cfg_.abstention_uncertainty_threshold ||
               (res.conflict_detected && winner.contradiction_ratio >= 0.30)) {
      res.decision = AbstentionDecision::Abstain;
      res.rationale = "high_epistemic_uncertainty_or_conflict";
    } else if (winner.confidence >= cfg_.confirmation_min_confidence &&
               winner.effective_support_n >= cfg_.confirmation_min_eff_evidence &&
               winner.contradiction_ratio < 0.15) {
      res.decision = AbstentionDecision::Prediction;
      res.rationale = "well_supported_within_observed_scope";
    } else {
      res.decision = AbstentionDecision::TentativePrediction;
      res.rationale = "moderate_support_tentative";
    }
  } else {
    res.decision = AbstentionDecision::Prediction;
    res.rationale = "abstention_disabled_ablation";
  }

  const bool abstained =
      (res.decision != AbstentionDecision::Prediction &&
       res.decision != AbstentionDecision::TentativePrediction);
  if (abstained) {
    ++total_abstained_;
    res.events.push_back({"reasoning.abstained", "WARN",
                          abstention_decision_name(res.decision), res.rationale,
                          "{\"conf\":" + std::to_string(res.winning_confidence) +
                              ",\"unc\":" + std::to_string(res.epistemic_uncertainty) +
                              ",\"ood\":" + std::to_string(res.ood_distance) + "}"});
  }

  add_step(ReasoningOp::CompareCompetitors, "active=" + std::to_string(eval_cnt),
           "winner=hyp_" + std::to_string(res.winning_hypothesis_id), res.winning_confidence,
           "margin=" + std::to_string(res.margin));
  add_step(ReasoningOp::AbstainOrCommit, "decision", abstention_decision_name(res.decision),
           1.0 - res.epistemic_uncertainty, res.rationale);

  res.hypotheses_generated = static_cast<std::size_t>(total_generated_ - gen_before);
  res.hypotheses_rejected = static_cast<std::size_t>(total_rejected_ - rej_before);
  res.hypotheses_revised = static_cast<std::size_t>(total_revised_ - rev_before);
  res.duplicate_evidence_blocked = static_cast<std::size_t>(total_duplicates_blocked_ - dup_before);
  return res;
}

void HypothesisEngine::record_calibration_sample(double predicted_confidence,
                                                 bool outcome_correct,
                                                 bool abstained,
                                                 bool should_abstain) {
  cal_samples_.push_back({std::clamp(predicted_confidence, 0.0, 1.0),
                          outcome_correct, abstained, should_abstain});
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
  for (std::size_t b = 0; b < kBins; ++b) {
    if (bin_cnt[b] == 0) continue;
    const double cnt_d = static_cast<double>(bin_cnt[b]);
    ece += (cnt_d / static_cast<double>(st.total_evaluated)) *
           std::abs((bin_conf[b] / cnt_d) - (bin_acc[b] / cnt_d));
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
