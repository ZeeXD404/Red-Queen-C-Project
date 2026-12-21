#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace redqueen::reasoning {

struct VsaConfig {
  std::size_t dim = 2048;
  std::uint64_t seed = 202605ULL;
};

struct CleanupResult {
  std::string symbol;
  double similarity = 0.0;
};

// Vector Symbolic Architecture / Hyperdimensional Computing (Kanerva 2009)
// Uses unit-norm bipolar vectors {-1/sqrt(D), +1/sqrt(D)}^D so Hadamard binding
// is associative, commutative, SIMD-fast, and exact self-inverse (u * u = 1/sqrt(D) identity).
class VsaReasoningEngine final : public arch::IReasoningEngine {
 public:
  explicit VsaReasoningEngine(const VsaConfig& cfg = {});

  math::Vector bind(const math::Vector& a, const math::Vector& b) const override;
  math::Vector bundle(const std::vector<math::Vector>& items) const override;
  double similarity(const math::Vector& a, const math::Vector& b) const override;

  // Cyclic shift permutation for order/sequence/role encoding
  math::Vector permute(const math::Vector& v, std::ptrdiff_t shift) const;

  // Registers or retrieves deterministic bipolar hypervector for a concept name
  const math::Vector& symbol(const std::string& name);
  bool has_symbol(const std::string& name) const;
  const math::Vector* find_symbol(const std::string& name) const;

  // Encodes a structured relational record (subj, rel, obj) into a composite distributed vector
  math::Vector encode_relation(const std::string& subj, const std::string& rel,
                               const std::string& obj);

  // Solves analogical / relational queries in distributed memory:
  // Given knowledge bundle KB and cue (a_rel_b_pair), unbinds and cleans up top-k matches
  std::vector<CleanupResult> cleanup(const math::Vector& noisy_query, std::size_t top_k = 3) const;

  // Analogical transfer: "a is to b as c is to ?" => c * (a^-1 * b) => cleanup
  std::vector<CleanupResult> solve_analogy(const math::Vector& map_bundle,
                                           const std::string& target_role) const;

  std::size_t dim() const noexcept { return cfg_.dim; }
  std::size_t vocab_size() const noexcept { return symbols_.size(); }

 private:
  VsaConfig cfg_;
  math::DeterministicRng rng_;
  std::unordered_map<std::string, math::Vector> symbols_;
  std::vector<std::string> symbol_order_;
};

}  // namespace redqueen::reasoning
