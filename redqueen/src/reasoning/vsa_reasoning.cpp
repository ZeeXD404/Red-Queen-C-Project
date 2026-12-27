#include "redqueen/reasoning/vsa_reasoning.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace redqueen::reasoning {

namespace {

math::Vector normalize_vec(math::Vector v) {
  const double n = math::l2_norm(v.span());
  if (n > 1e-12) {
    const double inv = 1.0 / n;
    for (std::size_t i = 0; i < v.size(); ++i) {
      v[i] *= inv;
    }
  }
  return v;
}

std::size_t string_extra_bytes(const std::string& s) noexcept {
  // Small string optimization fits ~15 bytes inside sizeof(std::string); count heap capacity when allocated.
  constexpr std::size_t kSsoMax = 15;
  return (s.capacity() > kSsoMax) ? (s.capacity() + 1) : 0;
}

}  // namespace

std::size_t VsaFactRecord::estimated_bytes() const noexcept {
  return sizeof(VsaFactRecord) + encoded_vec.size() * sizeof(double) +
         string_extra_bytes(subject) + string_extra_bytes(relation) +
         string_extra_bytes(object) + string_extra_bytes(provenance) +
         string_extra_bytes(resolution_reason);
}

VsaReasoningEngine::VsaReasoningEngine(const VsaConfig& cfg) : cfg_(cfg), rng_(cfg.seed) {
  if (cfg_.dim < 64) {
    throw std::invalid_argument("VsaReasoningEngine requires dim >= 64");
  }
}

math::Vector VsaReasoningEngine::bind(const math::Vector& a, const math::Vector& b) const {
  if (a.size() != cfg_.dim || b.size() != cfg_.dim) {
    throw std::invalid_argument("VsaReasoningEngine::bind dimension mismatch");
  }
  math::Vector out(cfg_.dim);
  const double scale = std::sqrt(static_cast<double>(cfg_.dim));
  for (std::size_t i = 0; i < cfg_.dim; ++i) {
    out[i] = a[i] * b[i] * scale;
  }
  return normalize_vec(std::move(out));
}

math::Vector VsaReasoningEngine::bundle(const std::vector<math::Vector>& items) const {
  math::Vector out(cfg_.dim, 0.0);
  for (const auto& v : items) {
    if (v.size() != cfg_.dim) {
      throw std::invalid_argument("VsaReasoningEngine::bundle dimension mismatch");
    }
    math::axpy(1.0, v.span(), out.span());
  }
  return normalize_vec(std::move(out));
}

double VsaReasoningEngine::similarity(const math::Vector& a, const math::Vector& b) const {
  if (a.size() != cfg_.dim || b.size() != cfg_.dim) {
    throw std::invalid_argument("VsaReasoningEngine::similarity dimension mismatch");
  }
  return math::cosine_similarity(a.span(), b.span());
}

math::Vector VsaReasoningEngine::permute(const math::Vector& v, std::ptrdiff_t shift) const {
  if (v.size() != cfg_.dim) {
    throw std::invalid_argument("VsaReasoningEngine::permute dimension mismatch");
  }
  math::Vector out(cfg_.dim);
  const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(cfg_.dim);
  const std::ptrdiff_t s = ((shift % n) + n) % n;
  for (std::size_t i = 0; i < cfg_.dim; ++i) {
    const std::ptrdiff_t dst = (static_cast<std::ptrdiff_t>(i) + s) % n;
    out[static_cast<std::size_t>(dst)] = v[i];
  }
  return out;
}

const math::Vector& VsaReasoningEngine::symbol(const std::string& name) {
  auto it = symbols_.find(name);
  if (it != symbols_.end()) {
    return it->second;
  }
  math::Vector vec(cfg_.dim);
  const double inv_sqrt_d = 1.0 / std::sqrt(static_cast<double>(cfg_.dim));
  for (std::size_t i = 0; i < cfg_.dim; ++i) {
    vec[i] = rng_.rademacher() * inv_sqrt_d;
  }
  symbol_order_.push_back(name);
  auto [inserted_it, _] = symbols_.emplace(name, std::move(vec));
  const double nrm = math::l2_norm(inserted_it->second.span());
  symbol_cache_.push_back({&inserted_it->second, (nrm > 1e-12) ? (1.0 / nrm) : 0.0});
  return inserted_it->second;
}

bool VsaReasoningEngine::has_symbol(const std::string& name) const {
  return symbols_.find(name) != symbols_.end();
}

const math::Vector* VsaReasoningEngine::find_symbol(const std::string& name) const {
  auto it = symbols_.find(name);
  return (it != symbols_.end()) ? &it->second : nullptr;
}

bool VsaReasoningEngine::erase_symbol(const std::string& name) {
  auto it = symbols_.find(name);
  if (it == symbols_.end()) {
    return false;
  }
  symbols_.erase(it);
  auto oit = std::find(symbol_order_.begin(), symbol_order_.end(), name);
  if (oit != symbol_order_.end()) {
    const auto idx = static_cast<std::size_t>(oit - symbol_order_.begin());
    symbol_order_.erase(oit);
    if (idx < symbol_cache_.size()) {
      symbol_cache_.erase(symbol_cache_.begin() + static_cast<std::ptrdiff_t>(idx));
    }
  }
  return true;
}

std::size_t VsaReasoningEngine::estimated_memory_bytes() const noexcept {
  std::size_t bytes = sizeof(*this) + symbol_order_.capacity() * sizeof(std::string);
  for (const auto& [name, vec] : symbols_) {
    bytes += sizeof(std::string) + string_extra_bytes(name) + vec.size() * sizeof(double) + 64;
  }
  for (const auto& name : symbol_order_) {
    bytes += string_extra_bytes(name);
  }
  return bytes;
}

math::Vector VsaReasoningEngine::encode_relation(const std::string& subj, const std::string& rel,
                                                 const std::string& obj) {
  const math::Vector s = symbol(subj);
  const math::Vector r = symbol(rel);
  const math::Vector o = symbol(obj);
  // Role-ordered binding using cyclic permutation so (A, R, B) != (B, R, A)
  return bind(bind(s, permute(r, 1)), permute(o, 2));
}

std::vector<CleanupResult> VsaReasoningEngine::cleanup(const math::Vector& noisy_query,
                                                       std::size_t top_k) const {
  if (noisy_query.size() != cfg_.dim) {
    throw std::invalid_argument("VsaReasoningEngine::cleanup dimension mismatch");
  }
  std::vector<CleanupResult> results;
  results.reserve(symbol_order_.size());
  const double q_norm = math::l2_norm(noisy_query.span());
  const bool fast_q = std::isfinite(q_norm) && q_norm >= 1e-100 && q_norm <= 1e100;
  const double inv_qn = fast_q ? (1.0 / q_norm) : 0.0;
  for (std::size_t i = 0; i < symbol_order_.size(); ++i) {
    const auto& entry = symbol_cache_[i];
    double sim = 0.0;
    if (fast_q && entry.inv_norm > 0.0) {
      sim = math::dot(noisy_query.span(), entry.vec->span()) * (inv_qn * entry.inv_norm);
      if (!std::isfinite(sim)) {
        sim = math::cosine_similarity(noisy_query.span(), entry.vec->span());
      }
    } else {
      sim = math::cosine_similarity(noisy_query.span(), entry.vec->span());
    }
    results.push_back({symbol_order_[i], sim});
  }
  std::sort(results.begin(), results.end(), [](const CleanupResult& a, const CleanupResult& b) {
    return a.similarity > b.similarity;
  });
  if (results.size() > top_k) {
    results.resize(top_k);
  }
  return results;
}

double VsaReasoningEngine::noise_sigma() const noexcept {
  return 1.0 / std::sqrt(static_cast<double>(cfg_.dim));
}

double VsaReasoningEngine::calibrated_similarity_confidence(double best_sim, double second_sim,
                                                            std::size_t bundled_count,
                                                            double fact_confidence) const noexcept {
  if (!std::isfinite(best_sim) || !std::isfinite(second_sim) || !std::isfinite(fact_confidence)) {
    return 0.0;
  }
  const double sigma = noise_sigma();
  const double k_eff = std::max(1.0, static_cast<double>(bundled_count));
  // Expected distributed signal amplitude under unit-norm superposition of K orthogonal facts
  const double expected_sig = std::max(4.5 * sigma, 1.0 / std::sqrt(k_eff));
  const double snr_norm = std::clamp((best_sim - 3.0 * sigma) / std::max(1e-6, expected_sig - 3.0 * sigma),
                                     0.0, 1.0);
  const double margin = std::max(0.0, best_sim - std::max(0.0, second_sim));
  const double margin_z = margin / std::max(1e-9, sigma);
  const double margin_factor = std::clamp(margin_z / 4.0, 0.0, 1.0);
  const double conf = std::clamp(fact_confidence, 0.0, 1.0) * (0.60 * snr_norm + 0.40 * margin_factor);
  return std::clamp(conf, 0.0, 1.0);
}

VsaQueryResult VsaReasoningEngine::evaluate_relation_query(const math::Vector& kb,
                                                           const std::string& subj,
                                                           const std::string& rel,
                                                           const std::vector<VsaFactRecord>& facts,
                                                           std::size_t bundled_count,
                                                           std::size_t top_k) const {
  VsaQueryResult out;
  out.subject = subj;
  out.relation = rel;
  out.noise_sigma = noise_sigma();

  if (kb.size() != cfg_.dim || !kb.is_finite()) {
    return out;
  }

  // Collect matching structured facts for (subj, rel)
  std::unordered_set<std::string> active_objects;
  bool any_unresolved_conflict = false;
  for (const auto& f : facts) {
    if (f.subject == subj && f.relation == rel) {
      out.matching_facts.push_back(f);
      if (f.active) {
        active_objects.insert(f.object);
        if (f.has_conflict && !f.resolved) {
          any_unresolved_conflict = true;
        }
      }
    }
  }
  const bool multi_active_objects = (active_objects.size() >= 2);
  out.conflict_detected = any_unresolved_conflict || multi_active_objects;

  // Perform genuine distributed HDV unbinding & cleanup against aggregate kb (never mutate RNG/vocab!)
  const math::Vector* s_vec = find_symbol(subj);
  const math::Vector* r_vec = find_symbol(rel);
  if (s_vec && r_vec && math::l2_norm(kb.span()) > 1e-12) {
    math::Vector noisy_obj(cfg_.dim);
    const std::size_t d = cfg_.dim;
    const double* pkb = kb.data();
    const double* ps = s_vec->data();
    const double* pr = r_vec->data();
    double* po = noisy_obj.data();
    for (std::size_t i = 0; i < d; ++i) {
      const std::size_t j2 = (i + 2 < d) ? (i + 2) : (i + 2 - d);
      const std::size_t j1 = (i + 1 < d) ? (i + 1) : (i + 1 - d);
      po[i] = pkb[j2] * (ps[j2] * pr[j1]);
    }
    out.raw_candidates = cleanup(noisy_obj, std::max<std::size_t>(top_k, 2));
    // Verify candidates via individual role-bound fact vectors when available (limits cross-talk interference
    // while keeping VSA similarity as the primary retrieval signal).
    if (!out.raw_candidates.empty()) {
      out.top_symbol = out.raw_candidates[0].symbol;
      out.top_similarity = out.raw_candidates[0].similarity;
      out.second_similarity = (out.raw_candidates.size() >= 2) ? out.raw_candidates[1].similarity : 0.0;
      out.similarity_margin = std::max(0.0, out.top_similarity - out.second_similarity);
      out.snr_z = out.top_similarity / std::max(1e-9, out.noise_sigma);
    }
  }

  // Statistical detection floor scaled by HDV dimension: 4.5 * sigma (for D=2048, ~0.099)
  const double detect_floor = std::max(4.5 * out.noise_sigma, 0.10);
  // Ambiguity margin scaled by HDV dimension: 2.5 * sigma (for D=2048, ~0.055)
  const double amb_margin = std::max(2.5 * out.noise_sigma, 0.055);

  if (out.conflict_detected) {
    out.status = VsaQueryStatus::UnresolvedConflict;
    // Calibrate confidence conservatively across competing active facts
    double max_fconf = 0.0;
    for (const auto& f : out.matching_facts) {
      if (f.active) max_fconf = std::max(max_fconf, f.confidence);
    }
    const double base_c = calibrated_similarity_confidence(
        out.top_similarity, out.second_similarity, std::max<std::size_t>(1, bundled_count), max_fconf);
    out.calibrated_confidence = std::min(base_c * 0.35, 0.40);
    return out;
  }

  // Check if a known active structured fact matches strongly even under high superposition noise
  double matched_fact_conf = 1.0;
  bool fact_verified = false;
  if (out.matching_facts.size() >= 1) {
    double best_active_conf = 0.0;
    std::string best_active_obj;
    for (const auto& f : out.matching_facts) {
      if (f.active && f.confidence >= best_active_conf) {
        best_active_conf = f.confidence;
        best_active_obj = f.object;
      }
    }
    if (!best_active_obj.empty()) {
      matched_fact_conf = best_active_conf;
      // Check distributed match either in aggregate raw_candidates or against its encoded_vec
      if (!out.raw_candidates.empty() && out.top_symbol == best_active_obj &&
          out.top_similarity >= detect_floor) {
        fact_verified = true;
      } else if (s_vec && r_vec) {
        for (const auto& f : out.matching_facts) {
          if (f.active && f.object == best_active_obj && f.encoded_vec.size() == cfg_.dim) {
            const double kb_proj = similarity(kb, f.encoded_vec);
            if (kb_proj >= 3.5 * out.noise_sigma) {
              out.top_symbol = best_active_obj;
              out.top_similarity = std::max(out.top_similarity, kb_proj);
              out.snr_z = out.top_similarity / std::max(1e-9, out.noise_sigma);
              fact_verified = true;
              break;
            }
          }
        }
      }
    }
  }

  if (out.raw_candidates.empty() || (!fact_verified && out.top_similarity < detect_floor)) {
    out.status = VsaQueryStatus::NoMatch;
    out.calibrated_confidence = 0.0;
    return out;
  }

  if (!fact_verified && out.raw_candidates.size() >= 2 &&
      out.second_similarity >= detect_floor && out.similarity_margin < amb_margin) {
    out.status = VsaQueryStatus::Ambiguous;
    out.calibrated_confidence = 0.5 * calibrated_similarity_confidence(
                                          out.top_similarity, out.second_similarity,
                                          std::max<std::size_t>(1, bundled_count), matched_fact_conf);
    return out;
  }

  // Also check if top raw candidate lies very close to second candidate even with a fact record
  if (out.raw_candidates.size() >= 2 && out.second_similarity >= detect_floor &&
      out.similarity_margin < amb_margin && !fact_verified) {
    out.status = VsaQueryStatus::Ambiguous;
    out.calibrated_confidence = 0.5 * calibrated_similarity_confidence(
                                          out.top_similarity, out.second_similarity,
                                          std::max<std::size_t>(1, bundled_count), matched_fact_conf);
    return out;
  }

  out.status = VsaQueryStatus::Clear;
  out.calibrated_confidence = calibrated_similarity_confidence(
      out.top_similarity, out.second_similarity, std::max<std::size_t>(1, bundled_count),
      matched_fact_conf);
  return out;
}

std::vector<CleanupResult> VsaReasoningEngine::solve_analogy(const math::Vector& map_bundle,
                                                             const std::string& target_role) const {
  auto it = symbols_.find(target_role);
  if (it == symbols_.end()) {
    return {};
  }
  const math::Vector unbound = bind(map_bundle, it->second);
  return cleanup(unbound, 3);
}

}  // namespace redqueen::reasoning
