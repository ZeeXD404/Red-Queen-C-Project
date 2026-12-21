#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace redqueen::memory {

class WorkingMemory final : public arch::IWorkingMemory {
 public:
  WorkingMemory(std::size_t num_slots, std::size_t slot_dim, double salience_decay = 0.98);

  void write_slot(std::size_t slot_idx, const math::Vector& vec, double gate, double salience,
                  std::uint64_t step) override;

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

  void clear();

 private:
  std::size_t slot_dim_ = 0;
  double salience_decay_ = 0.98;
  std::vector<arch::WorkingMemorySlot> slots_;
};

}  // namespace redqueen::memory
