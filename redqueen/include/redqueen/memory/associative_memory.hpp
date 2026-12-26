#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"
#include "redqueen/neural/predictive_coding.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace redqueen::memory {

struct DamConfig {
  std::size_t key_dim = 64;
  std::size_t value_dim = 64;
  std::size_t max_patterns = 4096;
  // Polynomial interaction degree p > 2 (Krotov & Hopfield 2016 Dense Associative Memory)
  // Set p = 2 for classical quadratic Hopfield baseline comparison in ablations
  std::size_t poly_power = 6;
  std::size_t recall_steps = 8;
  double recall_step_size = 0.8;
  double min_recall_similarity = 0.15;
};

// Hippocampal Fast Episodic Store using Polynomial Dense Associative Memory (non-attention!)
class DenseAssociativeMemory final : public arch::ILongTermMemory {
 public:
  explicit DenseAssociativeMemory(const DamConfig& cfg);

  std::uint64_t store_episodic(const math::Vector& key, const math::Vector& value, double surprise,
                               std::uint64_t step) override;

  // Iterative energy-minimization attractor recall on key space, returning associated value
  bool retrieve_associative(const math::Vector& query, math::Vector& out_recalled) const override;

  // Also retrieves refined key attractor + associated value + polynomial energy
  bool recall_full(const math::Vector& query, math::Vector& out_key, math::Vector& out_value,
                   double& out_energy, double& out_best_cos) const;

  // Computes DAM energy E(s) = -(1/p) * sum_mu (max(0, xi_mu . s_hat))^p
  double energy(const math::Vector& normalized_state) const;

  std::size_t episodic_count() const noexcept override { return records_.size(); }
  const std::vector<arch::EpisodicRecord>& records() const noexcept { return records_; }
  const DamConfig& config() const noexcept { return cfg_; }
  void clear();

 private:
  DamConfig cfg_;
  std::vector<arch::EpisodicRecord> records_;
  std::uint64_t next_id_ = 1;
};

// Complementary Learning Systems (McClelland, McNaughton, & O'Reilly 1995):
// Couples fast hippocampal DAM buffer with slow neocortical PredictiveCodingNetwork via interleaved replay.
class ComplementaryLearningSystem {
 public:
  ComplementaryLearningSystem(const DamConfig& dam_cfg, const neural::PredictiveCodingConfig& pc_cfg,
                              std::uint64_t seed = 202604ULL);

  // Encodes new experience into hippocampal DAM (if novel/surprising) and performs interleaved replay
  double learn_experience(const math::Vector& input, const math::Vector& target, double pc_lr,
                          std::size_t replay_samples, std::uint64_t step);

  // Consolidates stored episodic traces into slow neocortical PC network
  double consolidate_replay(std::size_t num_replays, double pc_lr);

  // Consolidates stored episodic traces into an external/live PredictiveCodingNetwork
  double consolidate_replay_into(neural::PredictiveCodingNetwork& target_pc,
                                 std::size_t num_replays, double pc_lr);

  void predict(const math::Vector& input, math::Vector& out_pred);
  bool recall_episodic(const math::Vector& query, math::Vector& out_val) const;

  const DenseAssociativeMemory& hippocampus() const noexcept { return dam_; }
  const neural::PredictiveCodingNetwork& neocortex() const noexcept { return pc_; }

 private:
  DenseAssociativeMemory dam_;
  neural::PredictiveCodingNetwork pc_;
  math::DeterministicRng rng_;
};

}  // namespace redqueen::memory
