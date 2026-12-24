#pragma once

#include "redqueen/core/fingerprint.hpp"
#include "redqueen/engine/red_queen_agent.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::diag {

struct ReplayConfigManifest {
  std::string experiment_id;
  std::string source_hash;
  std::string compiler_flags;
  std::string fp_contract;
  std::string external_deps = "stdlib+linux-posix";
  std::uint64_t seed = 0;
  std::string initial_state_hash;
  engine::RedQueenConfig agent_config{};
};

struct ReplayStepRecord {
  std::uint64_t step_index = 0;
  engine::DeliberationInput input{};
  std::string post_state_hash;
  redqueen::math::Vector output_prediction;
  redqueen::math::Vector planned_action;
  std::uint8_t chosen_strategy = 0;
  double prediction_mse = 0.0;
  double post_update_mse = 0.0;
  std::size_t active_rep_dim = 0;
  std::size_t concept_count = 0;
  std::string hypothesis_formula;
  std::uint64_t error_id = 0;
};

struct ReplayTrace {
  ReplayConfigManifest manifest;
  std::vector<ReplayStepRecord> steps;
  bool checksum_verified = false;
};

struct ReplayReport {
  bool reproduced = false;
  bool environment_matched = true;
  bool initial_state_matched = false;
  std::size_t total_steps = 0;
  std::size_t steps_checked = 0;
  std::int64_t first_divergent_step = -1;
  double max_prediction_diff = 0.0;
  double max_action_diff = 0.0;
  std::string expected_final_hash;
  std::string actual_final_hash;
  std::string divergence_detail;
  std::vector<std::string> environment_notes;

  std::string to_json() const;
};

// Records inputs, seeds, full config, initial state hash, and post-step outcomes for deterministic replay.
class ReplayRecorder {
 public:
  void begin(const std::string& experiment_id,
             const core::ExperimentFingerprint& fp,
             const engine::RedQueenAgent& agent);

  void record_step(const engine::DeliberationInput& input,
                   const engine::DeliberationResult& result,
                   const engine::RedQueenAgent& agent_after,
                   std::uint64_t error_id = 0);

  const ReplayTrace& trace() const noexcept { return trace_; }

  bool save_jsonl(const std::string& path,
                  bool prevent_overwrite = true,
                  std::string* out_error = nullptr) const;

  static bool load_jsonl(const std::string& path,
                         ReplayTrace& out_trace,
                         std::string* out_error = nullptr);

 private:
  ReplayTrace trace_;
  bool begun_ = false;
};

// Reconstructs a fresh RedQueenAgent from recorded manifest and verifies exact replay parity.
class ReplayRunner {
 public:
  static ReplayReport verify_environment(const ReplayConfigManifest& manifest,
                                         const core::ExperimentFingerprint& current_fp);

  static ReplayReport replay(const ReplayTrace& trace,
                             const core::ExperimentFingerprint* current_fp = nullptr,
                             double float_tol = 0.0,
                             DiagnosticSession* diag = nullptr);
};

}  // namespace redqueen::diag
