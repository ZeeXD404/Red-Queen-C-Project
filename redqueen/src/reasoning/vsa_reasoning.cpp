#include "redqueen/reasoning/vsa_reasoning.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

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

}  // namespace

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
  for (std::ptrdiff_t i = 0; i < n; ++i) {
    out[static_cast<std::size_t>((i + s) % n)] = v[static_cast<std::size_t>(i)];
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
  return inserted_it->second;
}

bool VsaReasoningEngine::has_symbol(const std::string& name) const {
  return symbols_.find(name) != symbols_.end();
}

const math::Vector* VsaReasoningEngine::find_symbol(const std::string& name) const {
  auto it = symbols_.find(name);
  return (it != symbols_.end()) ? &it->second : nullptr;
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
  for (const auto& name : symbol_order_) {
    const auto& vec = symbols_.at(name);
    results.push_back({name, math::cosine_similarity(noisy_query.span(), vec.span())});
  }
  std::sort(results.begin(), results.end(), [](const CleanupResult& a, const CleanupResult& b) {
    return a.similarity > b.similarity;
  });
  if (results.size() > top_k) {
    results.resize(top_k);
  }
  return results;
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
