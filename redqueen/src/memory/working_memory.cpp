#include "redqueen/memory/working_memory.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace redqueen::memory {

WorkingMemory::WorkingMemory(std::size_t num_slots, std::size_t slot_dim, double salience_decay)
    : slot_dim_(slot_dim), salience_decay_(salience_decay) {
  if (num_slots == 0 || slot_dim == 0) {
    throw std::invalid_argument("WorkingMemory requires num_slots > 0 and slot_dim > 0");
  }
  slots_.resize(num_slots);
  for (auto& s : slots_) {
    s.content = math::Vector(slot_dim_, 0.0);
  }
}

void WorkingMemory::write_slot(std::size_t slot_idx, const math::Vector& vec, double gate,
                               double salience, std::uint64_t step) {
  if (slot_idx >= slots_.size()) {
    throw std::out_of_range("WorkingMemory::write_slot index out of range");
  }
  if (vec.size() != slot_dim_) {
    throw std::invalid_argument("WorkingMemory::write_slot dimension mismatch");
  }
  if (!vec.is_finite() || !std::isfinite(gate) || !std::isfinite(salience)) {
    throw std::invalid_argument("WorkingMemory::write_slot non-finite input");
  }
  const double g = std::clamp(gate, 0.0, 1.0);
  auto& slot = slots_[slot_idx];
  if (!slot.occupied) {
    for (std::size_t i = 0; i < slot_dim_; ++i) {
      slot.content[i] = g * vec[i];
    }
    slot.salience = g * salience;
    slot.occupied = (g > 1e-4);
  } else {
    // Gated maintenance: g=0 keeps existing content intact (NoGo), g=1 replaces (Go)
    for (std::size_t i = 0; i < slot_dim_; ++i) {
      slot.content[i] = (1.0 - g) * slot.content[i] + g * vec[i];
    }
    slot.salience = (1.0 - g) * slot.salience + g * salience;
  }
  slot.gate_openness = g;
  slot.last_updated_step = step;
}

const arch::WorkingMemorySlot& WorkingMemory::read_slot(std::size_t slot_idx) const {
  if (slot_idx >= slots_.size()) {
    throw std::out_of_range("WorkingMemory::read_slot index out of range");
  }
  return slots_[slot_idx];
}

void WorkingMemory::decay_step(double active_maintain_boost) {
  for (auto& slot : slots_) {
    if (slot.occupied) {
      slot.salience = slot.salience * salience_decay_ + active_maintain_boost;
      if (slot.salience < 1e-6) {
        slot.occupied = false;
        slot.salience = 0.0;
        slot.content.zero();
      }
    }
  }
}

std::size_t WorkingMemory::select_eviction_slot() const noexcept {
  for (std::size_t i = 0; i < slots_.size(); ++i) {
    if (!slots_[i].occupied) {
      return i;
    }
  }
  std::size_t min_idx = 0;
  double min_sal = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < slots_.size(); ++i) {
    if (slots_[i].salience < min_sal) {
      min_sal = slots_[i].salience;
      min_idx = i;
    }
  }
  return min_idx;
}

bool WorkingMemory::find_most_similar(const math::Vector& query, std::size_t& out_slot,
                                      double& out_sim) const {
  if (query.size() != slot_dim_) {
    throw std::invalid_argument("WorkingMemory::find_most_similar dimension mismatch");
  }
  if (!query.is_finite()) {
    throw std::invalid_argument("WorkingMemory::find_most_similar non-finite query");
  }
  bool found = false;
  double best_sim = -std::numeric_limits<double>::infinity();
  std::size_t best_idx = 0;
  for (std::size_t i = 0; i < slots_.size(); ++i) {
    if (!slots_[i].occupied) {
      continue;
    }
    const double sim = math::cosine_similarity(query.span(), slots_[i].content.span());
    if (sim > best_sim) {
      best_sim = sim;
      best_idx = i;
      found = true;
    }
  }
  out_slot = best_idx;
  out_sim = found ? best_sim : 0.0;
  return found;
}

void WorkingMemory::clear() {
  for (auto& slot : slots_) {
    slot.content.zero();
    slot.salience = 0.0;
    slot.gate_openness = 0.0;
    slot.last_updated_step = 0;
    slot.occupied = false;
  }
}

}  // namespace redqueen::memory
