#include "redqueen/memory/working_memory.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace redqueen::memory {

WorkingMemory::WorkingMemory(std::size_t num_slots, std::size_t slot_dim, double salience_decay)
    : slot_dim_(slot_dim), salience_decay_(salience_decay) {
  if (num_slots == 0 || slot_dim == 0) {
    throw std::invalid_argument("WorkingMemory requires num_slots > 0 and slot_dim > 0");
  }
  if (!std::isfinite(salience_decay_) || salience_decay_ < 0.0 || salience_decay_ > 1.0) {
    throw std::invalid_argument("WorkingMemory requires salience_decay in [0, 1]");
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
  if (!vec.is_finite() || !std::isfinite(gate) || !std::isfinite(salience) || salience < 0.0) {
    throw std::invalid_argument("WorkingMemory::write_slot non-finite or negative input");
  }
  const double g = std::clamp(gate, 0.0, 1.0);
  auto& slot = slots_[slot_idx];
  if (!slot.occupied) {
    for (std::size_t i = 0; i < slot_dim_; ++i) {
      slot.content[i] = g * vec[i];
    }
    slot.key = math::Vector();
    slot.salience = g * salience;
    slot.confidence = 1.0;
    slot.occupied = (g > 1e-4 && slot.salience > 1e-6);
  } else {
    // Gated maintenance: g=0 keeps existing content intact (NoGo), g=1 replaces (Go)
    for (std::size_t i = 0; i < slot_dim_; ++i) {
      slot.content[i] = (1.0 - g) * slot.content[i] + g * vec[i];
    }
    if (g > 0.5) {
      slot.key = math::Vector();
      slot.confidence = 1.0;
    }
    slot.salience = (1.0 - g) * slot.salience + g * salience;
    if (slot.salience <= 1e-6) {
      slot.occupied = false;
      slot.salience = 0.0;
      slot.content.zero();
      slot.key = math::Vector();
    }
  }
  slot.gate_openness = g;
  slot.last_updated_step = step;
}

void WorkingMemory::write_slot_with_key(std::size_t slot_idx, const math::Vector& key,
                                        const math::Vector& content, double gate, double salience,
                                        std::uint64_t step, double confidence) {
  if (slot_idx >= slots_.size()) {
    throw std::out_of_range("WorkingMemory::write_slot_with_key index out of range");
  }
  if (key.size() != slot_dim_ || content.size() != slot_dim_) {
    throw std::invalid_argument("WorkingMemory::write_slot_with_key dimension mismatch");
  }
  if (!key.is_finite() || !content.is_finite() || !std::isfinite(gate) ||
      !std::isfinite(salience) || salience < 0.0 || !std::isfinite(confidence)) {
    throw std::invalid_argument("WorkingMemory::write_slot_with_key invalid input");
  }
  const double g = std::clamp(gate, 0.0, 1.0);
  const double c = std::clamp(confidence, 0.0, 1.0);
  auto& slot = slots_[slot_idx];
  if (!slot.occupied || slot.key.size() != slot_dim_) {
    if (g <= 1e-4) {
      return;
    }
    slot.key = math::Vector(slot_dim_, 0.0);
    for (std::size_t i = 0; i < slot_dim_; ++i) {
      slot.key[i] = g * key[i];
      slot.content[i] = g * content[i];
    }
    slot.salience = g * salience;
    slot.confidence = c;
    slot.occupied = (slot.salience > 1e-6);
  } else {
    for (std::size_t i = 0; i < slot_dim_; ++i) {
      slot.key[i] = (1.0 - g) * slot.key[i] + g * key[i];
      slot.content[i] = (1.0 - g) * slot.content[i] + g * content[i];
    }
    slot.salience = (1.0 - g) * slot.salience + g * salience;
    slot.confidence = (1.0 - g) * slot.confidence + g * c;
    if (slot.salience <= 1e-6) {
      slot.occupied = false;
      slot.salience = 0.0;
      slot.content.zero();
      slot.key = math::Vector();
    }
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
  if (!std::isfinite(active_maintain_boost)) {
    return;
  }
  for (auto& slot : slots_) {
    if (slot.occupied) {
      slot.salience = slot.salience * salience_decay_ + active_maintain_boost;
      if (slot.salience < 1e-6) {
        slot.occupied = false;
        slot.salience = 0.0;
        slot.confidence = 0.0;
        slot.content.zero();
        slot.key = math::Vector();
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
    const math::Vector& match_vec =
        (slots_[i].key.size() == slot_dim_) ? slots_[i].key : slots_[i].content;
    const double sim = math::cosine_similarity(query.span(), match_vec.span());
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

WmRetrievalResult WorkingMemory::retrieve_relevant(const math::Vector& query,
                                                   double min_similarity,
                                                   double ambiguity_margin,
                                                   std::uint64_t current_step,
                                                   std::uint64_t max_age_steps,
                                                   bool keyed_only) const {
  if (query.size() != slot_dim_) {
    throw std::invalid_argument("WorkingMemory::retrieve_relevant dimension mismatch");
  }
  if (!query.is_finite() || !std::isfinite(min_similarity) || !std::isfinite(ambiguity_margin)) {
    throw std::invalid_argument("WorkingMemory::retrieve_relevant non-finite input");
  }
  WmRetrievalResult res;
  const double q_norm = math::l2_norm(query.span());
  if (q_norm <= 1e-12) {
    return res;
  }

  for (std::size_t i = 0; i < slots_.size(); ++i) {
    const auto& s = slots_[i];
    if (!s.occupied || s.salience <= 1e-6) {
      continue;
    }
    const bool is_keyed = (s.key.size() == slot_dim_);
    if (keyed_only && !is_keyed) {
      continue;
    }
    if (!s.content.is_finite() || (is_keyed && !s.key.is_finite())) {
      continue;
    }
    const std::uint64_t age =
        (current_step >= s.last_updated_step) ? (current_step - s.last_updated_step) : 0ULL;
    if (max_age_steps > 0 && current_step > 0 && age > max_age_steps) {
      continue;
    }
    const math::Vector& match_vec = is_keyed ? s.key : s.content;
    if (math::l2_norm(match_vec.span()) <= 1e-12) {
      continue;
    }
    const double sim = math::cosine_similarity(query.span(), match_vec.span());
    if (!std::isfinite(sim) || sim < min_similarity) {
      continue;
    }
    const double sal_w = std::tanh(std::max(0.0, s.salience));
    const double conf = std::clamp(s.confidence, 0.0, 1.0);
    WmRetrievalCandidate cand;
    cand.slot_idx = i;
    cand.similarity = sim;
    cand.salience = s.salience;
    cand.confidence = conf;
    cand.relevance_score = sim * (0.5 + 0.5 * sal_w) * (0.5 + 0.5 * conf);
    cand.age_steps = age;
    cand.keyed = is_keyed;
    res.candidates.push_back(cand);
  }

  if (res.candidates.empty()) {
    return res;
  }

  std::sort(res.candidates.begin(), res.candidates.end(),
            [](const WmRetrievalCandidate& a, const WmRetrievalCandidate& b) {
              if (std::abs(a.relevance_score - b.relevance_score) > 1e-12) {
                return a.relevance_score > b.relevance_score;
              }
              return a.slot_idx < b.slot_idx;
            });

  const auto& top = res.candidates[0];
  res.found = true;
  res.keyed = top.keyed;
  res.selected_slot = top.slot_idx;
  res.best_similarity = top.similarity;
  res.salience = top.salience;
  res.content = slots_[top.slot_idx].content;

  if (res.candidates.size() >= 2) {
    const auto& sec = res.candidates[1];
    res.second_similarity = sec.similarity;
    res.margin = std::max(0.0, top.similarity - sec.similarity);
    const double rel_margin = std::max(0.0, top.relevance_score - sec.relevance_score);
    const double eff_margin = std::max(0.0, ambiguity_margin);
    if (res.margin < eff_margin && rel_margin < eff_margin) {
      res.ambiguous = true;
    }
    // Conflict check: both top candidates strongly match the query key yet disagree in content
    if (sec.similarity >= std::max(min_similarity, 0.70)) {
      const auto& c1 = slots_[top.slot_idx].content;
      const auto& c2 = slots_[sec.slot_idx].content;
      const double n1 = math::l2_norm(c1.span());
      const double n2 = math::l2_norm(c2.span());
      if (n1 > 1e-12 && n2 > 1e-12) {
        const double content_cos = math::cosine_similarity(c1.span(), c2.span());
        if (content_cos < 0.2) {
          res.has_conflict = true;
        }
      } else {
        double dsq = 0.0;
        for (std::size_t d = 0; d < slot_dim_; ++d) {
          const double diff = c1[d] - c2[d];
          dsq += diff * diff;
        }
        if (std::sqrt(dsq) > 0.25) {
          res.has_conflict = true;
        }
      }
    }
  } else {
    res.margin = std::max(0.0, top.similarity - min_similarity);
  }

  // Calibrated confidence accounts for similarity, margin, salience, and conflict state
  const double margin_factor =
      (res.candidates.size() >= 2) ? std::clamp(res.margin / std::max(0.05, ambiguity_margin), 0.15, 1.0) : 1.0;
  double conf = top.confidence * std::clamp(top.similarity, 0.0, 1.0) * margin_factor;
  if (res.has_conflict) {
    conf *= 0.25;
  }
  res.confidence = std::clamp(conf, 0.0, 1.0);
  return res;
}

std::size_t WorkingMemory::occupied_count() const noexcept {
  std::size_t cnt = 0;
  for (const auto& s : slots_) {
    if (s.occupied) ++cnt;
  }
  return cnt;
}

void WorkingMemory::clear() {
  for (auto& slot : slots_) {
    slot.content.zero();
    slot.key = math::Vector();
    slot.salience = 0.0;
    slot.gate_openness = 0.0;
    slot.confidence = 1.0;
    slot.last_updated_step = 0;
    slot.occupied = false;
  }
}

}  // namespace redqueen::memory
