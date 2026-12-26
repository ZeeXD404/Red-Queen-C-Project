#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace redqueen::memory {

struct WmRetrievalCandidate {
  std::size_t slot_idx = 0;
  double similarity = 0.0;
  double salience = 0.0;
  double confidence = 1.0;
  double relevance_score = 0.0;
  std::uint64_t age_steps = 0;
  bool keyed = false;
};

struct WmRetrievalResult {
  bool found = false;
  bool keyed = false;
  bool ambiguous = false;
  bool has_conflict = false;
  std::size_t selected_slot = 0;
  double best_similarity = 0.0;
  double second_similarity = 0.0;
  double margin = 0.0;
  double salience = 0.0;
  double confidence = 0.0;
  math::Vector content;
  std::vector<WmRetrievalCandidate> candidates;
};

class WorkingMemory final : public arch::IWorkingMemory {
 public:
  WorkingMemory(std::size_t num_slots, std::size_t slot_dim, double salience_decay = 0.98);

  void write_slot(std::size_t slot_idx, const math::Vector& vec, double gate, double salience,
                  std::uint64_t step) override;

  // Stage 6.1: Encodes an explicit context key + payload vector into a gated WM slot.
  void write_slot_with_key(std::size_t slot_idx, const math::Vector& key,
                           const math::Vector& content, double gate, double salience,
                           std::uint64_t step, double confidence = 1.0);

  const arch::WorkingMemorySlot& read_slot(std::size_t slot_idx) const override;
  std::size_t capacity() const noexcept override { return slots_.size(); }
  std::size_t slot_dim() const noexcept { return slot_dim_; }

  // Decays salience of all occupied slots each cognitive step (simulates passive decay when unmaintained)
  void decay_step(double active_maintain_boost = 0.0);

  // Selects lowest-salience or unoccupied slot for gated encoding
  std::size_t select_eviction_slot() const noexcept;

  // Finds best matching occupied slot by cosine similarity; returns false if empty
  bool find_most_similar(const math::Vector& query, std::size_t& out_slot,
                         double& out_sim) const;

  // Stage 6.1: Relevance-, salience-, expiry-, ambiguity-, and conflict-aware active retrieval.
  // - Ignores unoccupied, zero-salience, and expired (when max_age_steps > 0) slots.
  // - Rejects irrelevant slots whose cosine similarity < min_similarity.
  // - Detects ambiguity when top-2 matching candidates lie within ambiguity_margin.
  // - Detects conflict when top-2 matching candidates strongly match the query yet carry diverging payloads.
  WmRetrievalResult retrieve_relevant(const math::Vector& query,
                                      double min_similarity = 0.25,
                                      double ambiguity_margin = 0.08,
                                      std::uint64_t current_step = 0,
                                      std::uint64_t max_age_steps = 0,
                                      bool keyed_only = false) const;

  std::size_t occupied_count() const noexcept;
  void clear();

 private:
  std::size_t slot_dim_ = 0;
  double salience_decay_ = 0.98;
  std::vector<arch::WorkingMemorySlot> slots_;
};

}  // namespace redqueen::memory
