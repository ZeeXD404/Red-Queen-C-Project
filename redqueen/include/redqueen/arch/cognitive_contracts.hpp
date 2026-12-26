#pragma once

#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::arch {

enum class ControlAction : std::uint8_t {
  Perceive = 0,
  EncodeWorkingMemory = 1,
  MaintainWorkingMemory = 2,
  RetrieveLongTermMemory = 3,
  SimulateInternal = 4,
  EvaluateAndCorrect = 5,
  ConsolidateMemory = 6
};

struct CognitiveBudget {
  std::size_t max_ram_bytes = 128ULL * 1024ULL * 1024ULL;
  std::size_t max_wm_slots = 16;
  std::size_t max_episodic_patterns = 4096;
  std::size_t default_vsa_dim = 2048;
  std::size_t max_concept_prototypes = 256;
  std::size_t max_meta_rep_dim = 24;
  std::size_t max_strategies = 24;
};

struct CognitiveState {
  std::uint64_t step_index = 0;
  double sim_time_sec = 0.0;
  math::Vector latent;       // NeuralCore state
  math::Vector prediction;   // Top-down predicted observation
  math::Vector error;        // Bottom-up prediction error
  double free_energy = 0.0;

  bool is_valid() const noexcept {
    return latent.is_finite() && prediction.is_finite() && error.is_finite() &&
           std::isfinite(free_energy) && free_energy >= 0.0;
  }
};

struct PlasticitySignal {
  double learning_rate = 0.0;
  double neuromodulator_delta = 0.0;  // TD-error / surprise signal
  double weight_decay = 0.0;
  bool consolidate_enabled = false;

  bool is_valid() const noexcept {
    return std::isfinite(learning_rate) && learning_rate >= 0.0 &&
           std::isfinite(neuromodulator_delta) &&
           std::isfinite(weight_decay) && weight_decay >= 0.0;
  }
};

struct WorkingMemorySlot {
  math::Vector content;
  math::Vector key;            // Optional explicit retrieval key (empty => match against content)
  double salience = 0.0;
  double gate_openness = 0.0;  // [0, 1] Go/NoGo continuous gate
  double confidence = 1.0;     // [0, 1] epistemic confidence of slot payload
  std::uint64_t last_updated_step = 0;
  bool occupied = false;
};

struct EpisodicRecord {
  std::uint64_t id = 0;
  math::Vector key_pattern;
  math::Vector raw_key_pattern;
  math::Vector value_pattern;
  double surprise_score = 0.0;
  double confidence = 1.0;
  std::uint64_t version = 1;
  std::uint64_t observation_count = 1;
  std::uint64_t timestamp_step = 0;
  std::string provenance = "direct";
  bool has_conflict = false;
};

struct SimulationHypothesis {
  std::uint64_t hypothesis_id = 0;
  std::vector<math::Vector> trajectory_states;
  double expected_free_energy = 0.0;
  double predicted_reward = 0.0;
  bool accepted = false;
};

struct EvaluationReport {
  double mean_prediction_error = 0.0;
  double calibration_error = 0.0;
  double surprise_spike = 0.0;
  bool anomaly_detected = false;
  bool state_valid = true;
};

// Pure interface contracts for the 10 modular subsystems

class INeuralCore {
 public:
  virtual ~INeuralCore() = default;
  virtual void step(const math::Vector& input, double dt, math::Vector& out_state) = 0;
  virtual void reset_state() = 0;
  virtual std::size_t state_dim() const noexcept = 0;
};

class IWorkingMemory {
 public:
  virtual ~IWorkingMemory() = default;
  virtual void write_slot(std::size_t slot_idx, const math::Vector& vec, double gate, double salience,
                          std::uint64_t step) = 0;
  virtual const WorkingMemorySlot& read_slot(std::size_t slot_idx) const = 0;
  virtual std::size_t capacity() const noexcept = 0;
};

class ILongTermMemory {
 public:
  virtual ~ILongTermMemory() = default;
  virtual std::uint64_t store_episodic(const math::Vector& key, const math::Vector& value,
                                       double surprise, std::uint64_t step) = 0;
  virtual bool retrieve_associative(const math::Vector& query, math::Vector& out_recalled) const = 0;
  virtual std::size_t episodic_count() const noexcept = 0;
};

class IPlasticityRule {
 public:
  virtual ~IPlasticityRule() = default;
  virtual void apply_update(const PlasticitySignal& signal) = 0;
};

class IReasoningEngine {
 public:
  virtual ~IReasoningEngine() = default;
  virtual math::Vector bind(const math::Vector& a, const math::Vector& b) const = 0;
  virtual math::Vector bundle(const std::vector<math::Vector>& items) const = 0;
  virtual double similarity(const math::Vector& a, const math::Vector& b) const = 0;
};

class IPredictiveSystem {
 public:
  virtual ~IPredictiveSystem() = default;
  virtual double infer(const math::Vector& observation, math::Vector& out_top_state) = 0;
  virtual double learn_step(const math::Vector& input, const math::Vector& target, double lr) = 0;
};

class ISimulationEngine {
 public:
  virtual ~ISimulationEngine() = default;
  virtual SimulationHypothesis rollout(const math::Vector& initial_state,
                                       const std::vector<math::Vector>& candidate_actions) = 0;
};

class IMathProcessor {
 public:
  virtual ~IMathProcessor() = default;
  virtual bool evaluate_expression(const std::string& expr, double& out_result) const = 0;
};

class ICognitiveController {
 public:
  virtual ~ICognitiveController() = default;
  virtual ControlAction select_action(const CognitiveState& state,
                                      const EvaluationReport& eval) = 0;
};

class ISelfEvaluator {
 public:
  virtual ~ISelfEvaluator() = default;
  virtual EvaluationReport evaluate(const CognitiveState& state) = 0;
};

}  // namespace redqueen::arch
