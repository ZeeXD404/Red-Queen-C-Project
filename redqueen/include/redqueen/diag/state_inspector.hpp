#pragma once

#include "redqueen/diag/diagnostics.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace redqueen::engine {
class RedQueenAgent;
}

namespace redqueen::diag {

// Pure read-only snapshot of Red Queen internal cognitive state.
// Capturing a snapshot never mutates agent state, memory stores, or RNG streams.
struct CognitiveStateSnapshot {
  std::uint64_t logical_seq = 0;
  std::uint64_t step_count = 0;
  std::string snapshot_hash;

  // Representation & sensory dimensions
  std::size_t rep_raw_dim = 0;
  std::size_t rep_active_dim = 0;
  std::size_t rep_max_dim = 0;
  std::size_t rep_growth_events = 0;
  std::size_t rep_prune_events = 0;
  std::size_t rep_input_expansions = 0;
  double rep_recon_error_ema = 0.0;
  double rep_aliasing_ema = 0.0;

  // Memory state
  std::size_t wm_capacity = 0;
  std::size_t wm_occupied = 0;
  double wm_salience_sum = 0.0;
  double wm_salience_max = 0.0;
  std::size_t dam_episodic_count = 0;
  std::size_t concept_count = 0;
  std::size_t procedural_skill_count = 0;

  // Neural learning & internal dynamics
  std::size_t pc_layers = 0;
  std::size_t pc_neurogenesis_events = 0;
  double pc_last_free_energy = 0.0;
  double pc_free_energy_ema = 0.0;
  double pc_state_l2 = 0.0;
  double pc_error_l2 = 0.0;
  double cfc_hidden_l2 = 0.0;
  double eprop_firing_rate_last = 0.0;
  double eprop_firing_rate_ema = 0.0;
  std::size_t eprop_active_synapses = 0;
  std::size_t eprop_total_pruned = 0;
  std::size_t eprop_total_rewired = 0;

  // Prediction & world model state
  std::size_t wm_graph_nodes = 0;
  std::size_t wm_graph_edges = 0;
  bool wm_has_hazards = false;
  double wm_reward_mean = 0.0;
  double wm_reward_std = 0.0;
  double wm_reward_mse = 0.0;
  double wm_latent_l2 = 0.0;

  // Reasoning & hypothesis state
  std::size_t vsa_dim = 0;
  std::size_t vsa_vocab_size = 0;
  std::string hyp_kind;
  std::string hyp_formula;
  double hyp_bic = 0.0;
  double hyp_rolling_mse = 0.0;
  std::size_t hyp_falsification_streak = 0;
  std::size_t hyp_revisions = 0;
  bool hyp_inadequacy_triggered = false;
  std::size_t math_macro_count = 0;
  std::size_t math_learned_op_count = 0;

  // Planning, controller, metacognition & topology
  double ctrl_last_td_error = 0.0;
  std::size_t ctrl_channel_dim = 0;
  std::size_t ctrl_initial_channel_dim = 0;
  std::size_t ctrl_expanded_channels = 0;
  std::size_t ctrl_pruned_channels = 0;
  std::size_t ctrl_strategy_count = 0;
  std::size_t ctrl_strategy_crystallizations = 0;
  std::size_t ctrl_strategy_prunes = 0;
  std::size_t topo_hub_count = 0;
  std::size_t topo_operator_count = 0;
  std::size_t topo_edge_count = 0;
  std::size_t topo_spawn_events = 0;
  std::size_t topo_prune_events = 0;

  // Objectives & synthesized mechanisms
  std::string last_objective_kind;
  double last_objective_urgency = 0.0;
  double last_objective_lp = 0.0;
  std::size_t dynamic_objective_count = 0;
  std::size_t dynamic_objective_resolved = 0;
  std::size_t agent_mechanism_count = 0;
  std::size_t agent_mechanism_retained = 0;
};

struct FieldDelta {
  std::string field;
  std::string before_value;
  std::string after_value;
  bool is_numeric = false;
  double numeric_delta = 0.0;
};

struct StateDiff {
  std::uint64_t before_step = 0;
  std::uint64_t after_step = 0;
  std::string before_hash;
  std::string after_hash;
  std::vector<FieldDelta> deltas;

  std::size_t changed_count() const noexcept { return deltas.size(); }
  bool identical() const noexcept { return deltas.empty(); }
};

// Bounded ring buffer storing recent state snapshots and computed transitions.
class StateHistoryBuffer {
 public:
  explicit StateHistoryBuffer(std::size_t max_entries = 128) : max_entries_(max_entries) {}

  void push(const CognitiveStateSnapshot& snap);
  std::size_t size() const noexcept { return history_.size(); }
  bool empty() const noexcept { return history_.empty(); }
  const std::deque<CognitiveStateSnapshot>& entries() const noexcept { return history_; }
  const CognitiveStateSnapshot& latest() const { return history_.back(); }
  void clear() { history_.clear(); }

 private:
  std::size_t max_entries_ = 128;
  std::deque<CognitiveStateSnapshot> history_;
};

// Safe read-only diagnostic inspector over RedQueenAgent.
class CognitiveStateInspector {
 public:
  static CognitiveStateSnapshot capture(const engine::RedQueenAgent& agent,
                                        std::uint64_t logical_seq = 0);
  static StateDiff diff(const CognitiveStateSnapshot& before,
                        const CognitiveStateSnapshot& after);
  static std::string snapshot_to_json(const CognitiveStateSnapshot& snap);
  static std::string diff_to_json(const StateDiff& d);
  static std::string compute_snapshot_hash(const CognitiveStateSnapshot& snap);
};

}  // namespace redqueen::diag
