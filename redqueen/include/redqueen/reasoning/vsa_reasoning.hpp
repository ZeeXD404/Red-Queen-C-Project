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

enum class VsaQueryStatus : std::uint8_t {
  Clear = 0,
  Ambiguous = 1,
  NoMatch = 2,
  UnresolvedConflict = 3
};

enum class VsaOverflowPolicy : std::uint8_t {
  RejectWhenProtectedFull = 0,  // Default safe: evict lowest-score unprotected facts; reject when only protected remain
  StrictRejectOnCapacity = 1    // Never auto-evict once max_facts or max_memory_bytes is reached
};

struct VsaCapacityConfig {
  std::size_t max_facts = 2048;
  std::size_t max_memory_bytes = 32ULL * 1024ULL * 1024ULL;
  double kb_max_norm = 16.0;
  std::size_t auto_reconcile_interval = 256;
  VsaOverflowPolicy overflow_policy = VsaOverflowPolicy::RejectWhenProtectedFull;
};

struct VsaStorageStats {
  std::size_t fact_count = 0;
  std::size_t active_fact_count = 0;
  std::size_t protected_fact_count = 0;
  std::size_t unresolved_conflict_count = 0;
  std::size_t estimated_memory_bytes = 0;
  std::size_t vocab_size = 0;
  std::uint64_t total_writes = 0;
  std::uint64_t total_evicted = 0;
  std::uint64_t total_rejected = 0;
  std::uint64_t incremental_kb_updates = 0;
  std::uint64_t full_rebuilds = 0;
};

struct VsaWriteResult {
  bool stored = false;
  bool reinforced = false;
  bool conflict_triggered = false;
  bool rejected = false;
  std::size_t evicted_count = 0;
  std::size_t estimated_bytes = 0;
  std::uint64_t fact_id = 0;
  std::string reason;
};

struct VsaFactRecord {
  std::uint64_t id = 0;
  std::string subject;
  std::string relation;
  std::string object;
  double confidence = 1.0;
  std::uint64_t timestamp_step = 0;
  std::string provenance = "direct";
  std::uint64_t version = 1;
  std::uint64_t support_count = 1;
  std::uint64_t retrieval_count = 0;
  std::uint64_t last_accessed_step = 0;
  bool reasoning_critical = false;
  bool has_conflict = false;
  bool resolved = true;
  bool active = true;
  double kb_weight = 0.0;
  std::string resolution_reason;
  math::Vector encoded_vec;  // Role-bound distributed HDV for debundling & interference-aware verification

  std::size_t estimated_bytes() const noexcept;
};

struct VsaQueryResult {
  VsaQueryStatus status = VsaQueryStatus::NoMatch;
  std::string subject;
  std::string relation;
  std::string top_symbol;
  double top_similarity = 0.0;
  double second_similarity = 0.0;
  double similarity_margin = 0.0;
  double noise_sigma = 0.0;
  double snr_z = 0.0;
  double calibrated_confidence = 0.0;
  bool conflict_detected = false;
  std::vector<CleanupResult> raw_candidates;   // Decoded directly from aggregate distributed VSA KB
  std::vector<VsaFactRecord> matching_facts;   // Fact-level provenance, version, and conflict metadata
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
  bool erase_symbol(const std::string& name);

  // Encodes a structured relational record (subj, rel, obj) into a composite distributed vector
  math::Vector encode_relation(const std::string& subj, const std::string& rel,
                               const std::string& obj);

  // Solves analogical / relational queries in distributed memory:
  // Given knowledge bundle KB and cue (a_rel_b_pair), unbinds and cleans up top-k matches
  std::vector<CleanupResult> cleanup(const math::Vector& noisy_query, std::size_t top_k = 3) const;

  // Stage 6.1: Calibrated distributed query combining HDV unbinding/cleanup with
  // fact-level provenance, SNR-based noise floor (1/sqrt(D)), margin ambiguity detection,
  // and explicit contradiction detection.
  double noise_sigma() const noexcept;
  double calibrated_similarity_confidence(double best_sim, double second_sim,
                                          std::size_t bundled_count,
                                          double fact_confidence = 1.0) const noexcept;
  VsaQueryResult evaluate_relation_query(const math::Vector& kb,
                                         const std::string& subj,
                                         const std::string& rel,
                                         const std::vector<VsaFactRecord>& facts,
                                         std::size_t bundled_count,
                                         std::size_t top_k = 5) const;

  // Analogical transfer: "a is to b as c is to ?" => c * (a^-1 * b) => cleanup
  std::vector<CleanupResult> solve_analogy(const math::Vector& map_bundle,
                                           const std::string& target_role) const;

  std::size_t dim() const noexcept { return cfg_.dim; }
  std::size_t vocab_size() const noexcept { return symbols_.size(); }
  std::size_t estimated_memory_bytes() const noexcept;

 private:
  struct SymbolCacheEntry {
    const math::Vector* vec = nullptr;
    double inv_norm = 0.0;
  };

  VsaConfig cfg_;
  math::DeterministicRng rng_;
  std::unordered_map<std::string, math::Vector> symbols_;
  std::vector<std::string> symbol_order_;
  std::vector<SymbolCacheEntry> symbol_cache_;
};

}  // namespace redqueen::reasoning
