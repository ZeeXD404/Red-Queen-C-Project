#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/learning/continual_learning.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace redqueen;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& label, const std::string& detail = "") {
  if (cond) {
    ++g_pass;
    std::cout << "[PASS] " << label;
    if (!detail.empty()) std::cout << " (" << detail << ")";
    std::cout << "\n";
  } else {
    ++g_fail;
    std::cout << "[FAIL] " << label;
    if (!detail.empty()) std::cout << " (" << detail << ")";
    std::cout << "\n";
  }
}

math::Vector make_vec(std::initializer_list<double> vals) {
  math::Vector v(vals.size(), 0.0);
  std::size_t i = 0;
  for (double x : vals) v[i++] = x;
  return v;
}

double vec_mse(const math::Vector& a, const math::Vector& b) {
  if (a.size() != b.size() || a.empty()) return std::numeric_limits<double>::quiet_NaN();
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(a.size());
}

struct Sample {
  math::Vector x;
  math::Vector y;
};

// Task A/B overlapping nonlinear mappings matching iter2_audit / Exp A1b style
std::vector<Sample> make_overlapping_task(std::size_t n, int task_id, std::uint64_t seed) {
  math::DeterministicRng rng(seed);
  std::vector<Sample> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    math::Vector x(4, 0.0);
    for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.0, 1.0);
    math::Vector y(4, 0.0);
    if (task_id == 0) {
      y[0] = std::sin(1.4 * x[0]) + 0.4 * x[1];
      y[1] = std::cos(1.2 * x[1]) - 0.3 * x[2];
      y[2] = 0.8 * x[2] + 0.3 * x[0] * x[3];
      y[3] = std::tanh(1.5 * x[3] - 0.5 * x[0]);
    } else {
      y[0] = -std::sin(1.2 * x[0]) + 0.5 * x[2];
      y[1] = std::tanh(1.3 * x[0] + x[1]);
      y[2] = -0.6 * x[2] + 0.5 * x[1] * x[3];
      y[3] = std::cos(1.4 * x[3]) + 0.2 * x[0];
    }
    out.push_back({std::move(x), std::move(y)});
  }
  return out;
}

// Disjoint-subspace / context-cued tasks A..D (4 tasks in 8D input space, 4D target)
std::vector<Sample> make_disjoint_task(std::size_t n, int task_id, std::uint64_t seed) {
  math::DeterministicRng rng(seed);
  std::vector<Sample> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    math::Vector x(8, 0.0);
    const std::size_t base = static_cast<std::size_t>(task_id % 4) * 2;
    x[base] = rng.uniform(-1.0, 1.0);
    x[base + 1] = rng.uniform(-1.0, 1.0);
    const double u = x[base];
    const double v = x[base + 1];
    math::Vector y(4, 0.0);
    switch (task_id % 4) {
      case 0:
        y = make_vec({u, v, u * v, std::sin(u)});
        break;
      case 1:
        y = make_vec({-u, 0.8 * v, 0.5 * (u + v), std::cos(v)});
        break;
      case 2:
        y = make_vec({v, -u, u * u - 0.5, std::tanh(1.3 * u)});
        break;
      default:
        y = make_vec({0.7 * (u - v), 0.7 * (u + v), -u * v, std::sin(1.2 * v)});
        break;
    }
    out.push_back({std::move(x), std::move(y)});
  }
  return out;
}

// Exp A3: collinear scaled observations shifted along +[1,1,1,1] by 0, +8, +16
std::vector<Sample> make_collinear_shifted_task(std::size_t n, double shift, std::uint64_t seed) {
  math::DeterministicRng rng(seed);
  std::vector<Sample> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    math::Vector x(4, 0.0);
    for (std::size_t d = 0; d < 4; ++d) x[d] = shift + rng.uniform(-0.25, 0.25);
    math::Vector y(4, 0.0);
    if (shift < 4.0) {
      y = make_vec({0.8, -0.4, 0.2, 0.6});
    } else if (shift < 12.0) {
      y = make_vec({-0.7, 0.9, -0.3, 0.1});
    } else {
      y = make_vec({0.2, 0.5, 0.9, -0.8});
    }
    out.push_back({std::move(x), std::move(y)});
  }
  return out;
}

double eval_agent_mse(engine::RedQueenAgent& agent, const std::vector<Sample>& data) {
  double sum = 0.0;
  for (const auto& s : data) {
    engine::DeliberationInput in;
    in.observation = s.x;
    in.target = s.y;
    in.dt = 0.1;
    in.base_lr = 0.0;
    in.enable_plasticity = false;
    in.allow_concept_minting = false;
    in.allow_adaptive_rep = false;
    in.allow_strategy_discovery = false;
    in.allow_structural_plasticity = false;
    in.allow_dynamic_channels = false;
    in.allow_dynamic_objectives = false;
    in.allow_online_hazard_recording = false;
    const auto r = agent.deliberate_step(in);
    sum += vec_mse(r.output_prediction, s.y);
  }
  return data.empty() ? 0.0 : sum / static_cast<double>(data.size());
}

void train_agent_stream(engine::RedQueenAgent& agent, const std::vector<Sample>& data, double lr,
                        std::size_t epochs = 1, bool consolidate_after = true) {
  for (std::size_t ep = 0; ep < epochs; ++ep) {
    for (const auto& s : data) {
      engine::DeliberationInput in;
      in.observation = s.x;
      in.target = s.y;
      in.dt = 0.1;
      in.base_lr = lr;
      in.enable_plasticity = true;
      agent.deliberate_step(in);
    }
  }
  if (consolidate_after) {
    agent.consolidate_budgeted(24, lr * 0.5, 30.0);
  }
}

struct ClRunMetrics {
  double a_before_b = 0.0;
  double a_after_b = 0.0;
  double b_after_b = 0.0;
  double forgetting_a = 0.0;
  double mean_ab = 0.0;
};

ClRunMetrics run_overlapping_pair(learning::ReplaySelectionMode mode, bool ewc_on,
                                  std::uint64_t seed) {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.latent_dim = 16;
  cfg.seed = seed;
  cfg.continual.replay_mode = mode;
  cfg.continual.enable_synaptic_stabilization = ewc_on;
  cfg.continual.replays_per_online_step = (mode == learning::ReplaySelectionMode::NoReplay) ? 0 : 4;
  cfg.continual.max_replays_per_consolidate =
      (mode == learning::ReplaySelectionMode::NoReplay) ? 0 : 28;
  cfg.continual.max_experiences = 256;

  engine::RedQueenAgent agent(cfg);
  const auto train_a = make_overlapping_task(64, 0, seed + 11);
  const auto eval_a = make_overlapping_task(24, 0, seed + 101);
  const auto train_b = make_overlapping_task(64, 1, seed + 23);
  const auto eval_b = make_overlapping_task(24, 1, seed + 202);

  train_agent_stream(agent, train_a, 0.045, 2, true);
  agent.snapshot_consolidation_anchors();
  ClRunMetrics m;
  m.a_before_b = eval_agent_mse(agent, eval_a);

  train_agent_stream(agent, train_b, 0.045, 2, true);
  m.a_after_b = eval_agent_mse(agent, eval_a);
  m.b_after_b = eval_agent_mse(agent, eval_b);
  m.forgetting_a = m.a_after_b - m.a_before_b;
  m.mean_ab = 0.5 * (m.a_after_b + m.b_after_b);
  return m;
}

struct DisjointMetrics {
  std::array<double, 4> after_own{};
  std::array<double, 4> after_all{};
  double avg_forgetting = 0.0;
  double avg_final_mse = 0.0;
};

DisjointMetrics run_disjoint_4task(learning::ReplaySelectionMode mode, bool ewc_on,
                                   std::uint64_t seed) {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 8;
  cfg.target_dim = 4;
  cfg.latent_dim = 20;
  cfg.pc_hidden_dim = 32;
  cfg.seed = seed;
  cfg.continual.replay_mode = mode;
  cfg.continual.enable_synaptic_stabilization = ewc_on;
  cfg.continual.replays_per_online_step = (mode == learning::ReplaySelectionMode::NoReplay) ? 0 : 4;
  cfg.continual.max_replays_per_consolidate =
      (mode == learning::ReplaySelectionMode::NoReplay) ? 0 : 32;
  cfg.continual.max_experiences = 320;

  engine::RedQueenAgent agent(cfg);
  std::array<std::vector<Sample>, 4> trains;
  std::array<std::vector<Sample>, 4> evals;
  for (int t = 0; t < 4; ++t) {
    trains[static_cast<std::size_t>(t)] = make_disjoint_task(56, t, seed + 17 * (t + 1));
    evals[static_cast<std::size_t>(t)] = make_disjoint_task(20, t, seed + 300 + 19 * (t + 1));
  }

  DisjointMetrics m;
  for (int t = 0; t < 4; ++t) {
    const std::size_t idx = static_cast<std::size_t>(t);
    train_agent_stream(agent, trains[idx], 0.05, 2, true);
    agent.snapshot_consolidation_anchors();
    m.after_own[idx] = eval_agent_mse(agent, evals[idx]);
  }
  double sum_f = 0.0;
  double sum_all = 0.0;
  for (int t = 0; t < 4; ++t) {
    const std::size_t idx = static_cast<std::size_t>(t);
    m.after_all[idx] = eval_agent_mse(agent, evals[idx]);
    sum_f += std::max(0.0, m.after_all[idx] - m.after_own[idx]);
    sum_all += m.after_all[idx];
  }
  m.avg_forgetting = sum_f / 4.0;
  m.avg_final_mse = sum_all / 4.0;
  return m;
}

std::string replay_mode_name(learning::ReplaySelectionMode m) {
  switch (m) {
    case learning::ReplaySelectionMode::SelectivePriority: return "SelectivePriority";
    case learning::ReplaySelectionMode::UniformRandom: return "UniformRandom";
    case learning::ReplaySelectionMode::FifoRecency: return "FifoRecency";
    case learning::ReplaySelectionMode::RecentOnly: return "RecentOnly";
    case learning::ReplaySelectionMode::NoReplay: return "NoReplay";
  }
  return "Unknown";
}

void write_results_json(const std::string& path, const std::string& body) {
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  std::ofstream ofs(path);
  ofs << body;
}

}  // namespace

int main() {
  std::cout << "=== RED QUEEN STAGE 6.2 CONTINUAL LEARNING & MEMORY CONSOLIDATION TESTS ===\n";
  const auto fp = core::ExperimentFingerprint::capture(
      "stage6_2_continual_learning",
      "ContinualLearningConfig default + ablations (SelectivePriority/Uniform/FIFO/Recent/NoReplay, EWC ON/OFF)",
      "CL-1..CL-10",
      {202610ULL, 202620ULL, 202630ULL});

  std::ostringstream json;
  json << std::fixed << std::setprecision(6);
  json << "{\n";
  json << fp.to_json("  ") << ",\n";

  // ------------------------------------------------------------------
  // CL-1: Overlapping sequential tasks (Exp A1b / iter2_audit style)
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-1: Overlapping Sequential Tasks (Exp A1b, 3 seeds) ---\n";
  const std::vector<std::uint64_t> seeds = {202610ULL, 202620ULL, 202630ULL};
  double cl1_stab_a_before = 0.0, cl1_stab_a_after = 0.0, cl1_stab_b = 0.0, cl1_stab_forg = 0.0;
  double cl1_base_a_before = 0.0, cl1_base_a_after = 0.0, cl1_base_b = 0.0, cl1_base_forg = 0.0;
  for (std::uint64_t sd : seeds) {
    const auto s = run_overlapping_pair(learning::ReplaySelectionMode::SelectivePriority, true, sd);
    const auto b = run_overlapping_pair(learning::ReplaySelectionMode::NoReplay, false, sd);
    cl1_stab_a_before += s.a_before_b;
    cl1_stab_a_after += s.a_after_b;
    cl1_stab_b += s.b_after_b;
    cl1_stab_forg += s.forgetting_a;
    cl1_base_a_before += b.a_before_b;
    cl1_base_a_after += b.a_after_b;
    cl1_base_b += b.b_after_b;
    cl1_base_forg += b.forgetting_a;
  }
  const double inv_n = 1.0 / static_cast<double>(seeds.size());
  cl1_stab_a_before *= inv_n;
  cl1_stab_a_after *= inv_n;
  cl1_stab_b *= inv_n;
  cl1_stab_forg *= inv_n;
  cl1_base_a_before *= inv_n;
  cl1_base_a_after *= inv_n;
  cl1_base_b *= inv_n;
  cl1_base_forg *= inv_n;

  std::ostringstream d1;
  d1 << std::fixed << std::setprecision(4)
     << "stab: A=" << cl1_stab_a_before << "->" << cl1_stab_a_after
     << " B=" << cl1_stab_b << " forg=" << cl1_stab_forg
     << " | no_replay_no_ewc: A=" << cl1_base_a_before << "->" << cl1_base_a_after
     << " B=" << cl1_base_b << " forg=" << cl1_base_forg;
  check(std::isfinite(cl1_stab_a_after) && std::isfinite(cl1_stab_b) &&
            cl1_stab_a_after < cl1_base_a_after && cl1_stab_forg < cl1_base_forg,
        "CL-1: Overlapping task retention beats NoReplay+NoEWC", d1.str());
  json << "  \"cl1_overlapping\": {\n"
       << "    \"stabilized_a_before\": " << cl1_stab_a_before << ",\n"
       << "    \"stabilized_a_after\": " << cl1_stab_a_after << ",\n"
       << "    \"stabilized_b_after\": " << cl1_stab_b << ",\n"
       << "    \"stabilized_forgetting\": " << cl1_stab_forg << ",\n"
       << "    \"baseline_a_before\": " << cl1_base_a_before << ",\n"
       << "    \"baseline_a_after\": " << cl1_base_a_after << ",\n"
       << "    \"baseline_b_after\": " << cl1_base_b << ",\n"
       << "    \"baseline_forgetting\": " << cl1_base_forg << "\n"
       << "  },\n";

  // ------------------------------------------------------------------
  // CL-2: Exp A3 Collinear scaled shifts (0, +8, +16) & DAM radial disambiguation
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-2: Collinear Scaled Shifts (Exp A3: 0, +8, +16) ---\n";
  {
    memory::DamConfig dcfg;
    dcfg.key_dim = 4;
    dcfg.value_dim = 4;
    dcfg.poly_power = 6;
    dcfg.min_recall_similarity = 0.2;
    memory::DenseAssociativeMemory dam(dcfg);
    const math::Vector k0 = make_vec({1.0, 1.0, 1.0, 1.0});
    const math::Vector k8 = make_vec({9.0, 9.0, 9.0, 9.0});
    const math::Vector k16 = make_vec({17.0, 17.0, 17.0, 17.0});
    const math::Vector v0 = make_vec({0.8, -0.4, 0.2, 0.6});
    const math::Vector v8 = make_vec({-0.7, 0.9, -0.3, 0.1});
    const math::Vector v16 = make_vec({0.2, 0.5, 0.9, -0.8});
    dam.store_episodic_with_meta(k0, v0, 1.0, 1, 1.0, "shift0");
    dam.store_episodic_with_meta(k8, v8, 1.0, 2, 1.0, "shift8");
    dam.store_episodic_with_meta(k16, v16, 1.0, 3, 1.0, "shift16");
    const auto r0 = dam.recall_detailed(k0);
    const auto r8 = dam.recall_detailed(k8);
    const auto r16 = dam.recall_detailed(k16);
    const double dam_e0 = vec_mse(r0.value, v0);
    const double dam_e8 = vec_mse(r8.value, v8);
    const double dam_e16 = vec_mse(r16.value, v16);
    check(r0.found && r8.found && r16.found && dam_e0 < 0.05 && dam_e8 < 0.05 && dam_e16 < 0.05,
          "CL-2a: DAM radial shell disambiguation separates collinear keys (0, +8, +16)",
          "mse=" + std::to_string(dam_e0) + "," + std::to_string(dam_e8) + "," +
              std::to_string(dam_e16));

    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.seed = 202610ULL;
    engine::RedQueenAgent agent(cfg);
    const auto s0 = make_collinear_shifted_task(24, 0.0, 11);
    const auto s8 = make_collinear_shifted_task(24, 8.0, 22);
    const auto s16 = make_collinear_shifted_task(24, 16.0, 33);
    train_agent_stream(agent, s0, 0.04, 1, true);
    train_agent_stream(agent, s8, 0.04, 1, true);
    train_agent_stream(agent, s16, 0.04, 1, true);
    const double e0 = eval_agent_mse(agent, s0);
    const double e8 = eval_agent_mse(agent, s8);
    const double e16 = eval_agent_mse(agent, s16);
    const double mean_e = (e0 + e8 + e16) / 3.0;
    std::ostringstream d2;
    d2 << std::fixed << std::setprecision(4) << "e0=" << e0 << " e8=" << e8
       << " e16=" << e16 << " mean=" << mean_e;
    check(std::isfinite(mean_e) && mean_e < 2.0,
          "CL-2b: Agent collinear shift sequence avoids baseline explosion (127.4)", d2.str());
    json << "  \"cl2_collinear\": {\n"
         << "    \"dam_mse_0\": " << dam_e0 << ", \"dam_mse_8\": " << dam_e8
         << ", \"dam_mse_16\": " << dam_e16 << ",\n"
         << "    \"agent_mse_0\": " << e0 << ", \"agent_mse_8\": " << e8
         << ", \"agent_mse_16\": " << e16 << ", \"agent_mean_mse\": " << mean_e << "\n"
         << "  },\n";
  }

  // ------------------------------------------------------------------
  // CL-3: Disjoint subspace 4-task sequence A->B->C->D (3 seeds)
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-3: Disjoint 4-Task Sequence A->B->C->D (3 seeds) ---\n";
  double cl3_stab_forg = 0.0, cl3_stab_mse = 0.0;
  double cl3_base_forg = 0.0, cl3_base_mse = 0.0;
  for (std::uint64_t sd : seeds) {
    const auto s = run_disjoint_4task(learning::ReplaySelectionMode::SelectivePriority, true, sd);
    const auto b = run_disjoint_4task(learning::ReplaySelectionMode::NoReplay, false, sd);
    cl3_stab_forg += s.avg_forgetting;
    cl3_stab_mse += s.avg_final_mse;
    cl3_base_forg += b.avg_forgetting;
    cl3_base_mse += b.avg_final_mse;
  }
  cl3_stab_forg *= inv_n;
  cl3_stab_mse *= inv_n;
  cl3_base_forg *= inv_n;
  cl3_base_mse *= inv_n;
  std::ostringstream d3;
  d3 << std::fixed << std::setprecision(4)
     << "stab: forg=" << cl3_stab_forg << " final_mse=" << cl3_stab_mse
     << " | no_replay_no_ewc: forg=" << cl3_base_forg << " final_mse=" << cl3_base_mse;
  check(cl3_stab_forg < cl3_base_forg && cl3_stab_mse < cl3_base_mse,
        "CL-3: 4-task continual sequence reduces forgetting & final MSE", d3.str());
  json << "  \"cl3_disjoint_4task\": {\n"
       << "    \"stabilized_avg_forgetting\": " << cl3_stab_forg << ",\n"
       << "    \"stabilized_avg_final_mse\": " << cl3_stab_mse << ",\n"
       << "    \"baseline_avg_forgetting\": " << cl3_base_forg << ",\n"
       << "    \"baseline_avg_final_mse\": " << cl3_base_mse << "\n"
       << "  },\n";

  // ------------------------------------------------------------------
  // CL-4: Contradictory target conflict handling (Exp A2: A -> -A)
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-4: Contradictory Conflict Deferral & Explicit Resolution ---\n";
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.seed = 202610ULL;
    engine::RedQueenAgent agent(cfg);

    const math::Vector x_c = make_vec({0.6, -0.3, 0.4, 0.2});
    const math::Vector y_pos = make_vec({0.9, 0.7, -0.6, 0.5});
    const math::Vector y_neg = make_vec({-0.9, -0.7, 0.6, -0.5});

    for (int i = 0; i < 6; ++i) {
      agent.cognitive_step(x_c, y_pos, 0.1, 0.04, true);
    }
    const auto stats_before = agent.continual_stats();
    agent.cognitive_step(x_c, y_neg, 0.1, 0.04, true);
    const auto stats_conflict = agent.continual_stats();

    math::DeterministicRng rng(99);
    const auto sel = agent.continual_bank().select_replay_batch(16, agent.step_count(), rng);
    bool selected_conflicted = false;
    for (std::size_t idx : sel.indices) {
      const auto& rec = agent.continual_bank().records()[idx];
      if (rec.conflict_flag && !rec.conflict_resolved) selected_conflicted = true;
    }

    math::Vector dam_key(agent.ltm().hippocampus().config().key_dim, 0.0);
    for (std::size_t i = 0; i < x_c.size() && i < dam_key.size(); ++i) dam_key[i] = x_c[i];
    const auto dam_rec = agent.ltm().hippocampus().recall_detailed(dam_key);
    bool resolved_ok = false;
    if (dam_rec.found && dam_rec.has_conflict && dam_rec.versions.size() >= 2) {
      const std::uint64_t chosen_ver = dam_rec.versions.back().version;
      resolved_ok = agent.resolve_dam_conflict(dam_rec.matched_id, chosen_ver, "new_evidence");
    }
    const auto stats_after_res = agent.continual_stats();

    check(stats_conflict.total_deferred_conflict > stats_before.total_deferred_conflict &&
              stats_conflict.unresolved_conflict_count > 0 && !selected_conflicted,
          "CL-4a: Contradictory target (A -> -A) flagged & excluded from replay",
          "deferred=" + std::to_string(stats_conflict.total_deferred_conflict) +
              " unresolved=" + std::to_string(stats_conflict.unresolved_conflict_count));
    check(dam_rec.has_conflict && resolved_ok &&
              stats_after_res.unresolved_conflict_count < stats_conflict.unresolved_conflict_count,
          "CL-4b: Explicit DAM conflict resolution unblocks continual bank state",
          "dam_versions=" + std::to_string(dam_rec.versions.size()) +
              " unresolved_after=" + std::to_string(stats_after_res.unresolved_conflict_count));
    json << "  \"cl4_conflict\": {\n"
         << "    \"deferred_count\": " << stats_conflict.total_deferred_conflict << ",\n"
         << "    \"unresolved_before_resolve\": " << stats_conflict.unresolved_conflict_count << ",\n"
         << "    \"unresolved_after_resolve\": " << stats_after_res.unresolved_conflict_count << ",\n"
         << "    \"selected_conflicted_in_replay\": " << (selected_conflicted ? "true" : "false") << ",\n"
         << "    \"dam_has_conflict\": " << (dam_rec.has_conflict ? "true" : "false") << ",\n"
         << "    \"resolved_ok\": " << (resolved_ok ? "true" : "false") << "\n"
         << "  },\n";
  }

  // ------------------------------------------------------------------
  // CL-5: Full Ablation Matrix (5 Replay Modes x EWC ON/OFF on identical seeds)
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-5: Replay Strategy & EWC Ablation Matrix ---\n";
  const std::array<learning::ReplaySelectionMode, 5> modes = {
      learning::ReplaySelectionMode::SelectivePriority,
      learning::ReplaySelectionMode::UniformRandom,
      learning::ReplaySelectionMode::FifoRecency,
      learning::ReplaySelectionMode::RecentOnly,
      learning::ReplaySelectionMode::NoReplay};
  double ewc_on_forg = 0.0, ewc_off_forg = 0.0;
  double sel_prio_mse = 0.0, no_replay_mse = 0.0;
  json << "  \"cl5_ablations\": [\n";
  bool first_ab = true;
  for (auto mode : modes) {
    for (bool ewc : {true, false}) {
      double forg = 0.0, final_mse = 0.0, a_after = 0.0, b_after = 0.0;
      for (std::uint64_t sd : seeds) {
        const auto m = run_overlapping_pair(mode, ewc, sd);
        forg += m.forgetting_a;
        final_mse += m.mean_ab;
        a_after += m.a_after_b;
        b_after += m.b_after_b;
      }
      forg *= inv_n;
      final_mse *= inv_n;
      a_after *= inv_n;
      b_after *= inv_n;
      if (mode == learning::ReplaySelectionMode::SelectivePriority && ewc) {
        ewc_on_forg = forg;
        sel_prio_mse = final_mse;
      }
      if (mode == learning::ReplaySelectionMode::SelectivePriority && !ewc) {
        ewc_off_forg = forg;
      }
      if (mode == learning::ReplaySelectionMode::NoReplay && ewc) {
        no_replay_mse = final_mse;
      }
      std::cout << "  " << std::setw(18) << replay_mode_name(mode)
                << " | EWC=" << (ewc ? "ON " : "OFF")
                << " | A_after=" << std::setprecision(4) << a_after
                << " B_after=" << b_after
                << " forg=" << forg
                << " mean=" << final_mse << "\n";
      if (!first_ab) json << ",\n";
      first_ab = false;
      json << "    {\"mode\": \"" << replay_mode_name(mode) << "\", \"ewc\": "
           << (ewc ? "true" : "false") << ", \"a_after\": " << a_after
           << ", \"b_after\": " << b_after << ", \"forgetting\": " << forg
           << ", \"mean_ab\": " << final_mse << "}";
    }
  }
  json << "\n  ],\n";
  check(std::isfinite(sel_prio_mse) && sel_prio_mse < no_replay_mse,
        "CL-5a: SelectivePriority replay outperforms NoReplay (with EWC ON)",
        "sel=" + std::to_string(sel_prio_mse) + " no_replay=" + std::to_string(no_replay_mse));
  check(std::isfinite(ewc_on_forg) && std::isfinite(ewc_off_forg),
        "CL-5b: EWC ON/OFF ablation executed cleanly across all seeds",
        "ewc_on_forg=" + std::to_string(ewc_on_forg) +
            " ewc_off_forg=" + std::to_string(ewc_off_forg));

  // ------------------------------------------------------------------
  // CL-6: Subsystem-Specific Consolidation Hooks (PC, CfC, ALIF e-prop, WorldModel)
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-6: Subsystem Consolidation Hooks ---\n";
  {
    // 6a: PredictiveCodingNetwork EWC + structural_reorganize() buffer alignment
    neural::PredictiveCodingConfig pc_cfg;
    pc_cfg.layer_dims = {4, 12, 4};
    pc_cfg.seed = 101;
    neural::PredictiveCodingNetwork pc(pc_cfg);
    pc.set_ewc_lambda(0.4);
    for (int i = 0; i < 20; ++i) {
      pc.learn_step(make_vec({0.5, -0.2, 0.3, 0.1}), make_vec({0.2, 0.6, -0.4, 0.3}), 0.05);
      pc.accumulate_fisher_importance(0.94);
    }
    pc.snapshot_consolidation_anchor(0.5);
    const double pc_imp_before = pc.fisher_importance_sum();
    for (int i = 0; i < 30; ++i) {
      pc.learn_step(make_vec({0.9, -0.8, 0.7, -0.6}), make_vec({-0.9, 0.8, -0.7, 0.9}), 0.05);
    }
    pc.structural_reorganize(0.01, 24, 4);
    const double pc_fe_after =
        pc.learn_step(make_vec({0.5, -0.2, 0.3, 0.1}), make_vec({0.2, 0.6, -0.4, 0.3}), 0.05);
    check(pc_imp_before > 0.0 && std::isfinite(pc_fe_after) && std::isfinite(pc.fisher_importance_sum()),
          "CL-6a: PredictiveCodingNetwork EWC + structural_reorganize() stays aligned & finite",
          "imp=" + std::to_string(pc_imp_before) + " hidden=" + std::to_string(pc.layer_dim(1)));

    // 6b: ContinuousTimeModel irregular dt + preserve_live_state=true
    neural::ContinuousCellConfig cfc_cfg;
    cfc_cfg.input_dim = 4;
    cfc_cfg.hidden_dim = 12;
    cfc_cfg.output_dim = 4;
    cfc_cfg.seed = 202;
    neural::ContinuousTimeModel cfc(cfc_cfg);
    cfc.set_ewc_lambda(0.3);
    math::Vector h_tmp;
    cfc.step(make_vec({0.4, -0.3, 0.2, 0.5}), 0.07, h_tmp);
    const math::Vector h_live_before = cfc.hidden_state();
    cfc.accumulate_importance(0.94);
    cfc.snapshot_consolidation_anchor(0.5);
    const double cfc_replay_err = cfc.consolidate_replay_step(
        make_vec({-0.5, 0.8, -0.1, 0.2}), 0.25, make_vec({0.3, -0.4, 0.6, -0.1}),
        0.03, 0.005, true);
    const double cfc_state_drift = vec_mse(h_live_before, cfc.hidden_state());
    check(cfc_state_drift < 1e-18 && std::isfinite(cfc_replay_err),
          "CL-6b: CfC replay preserves live hidden state identically under irregular dt",
          "drift=" + std::to_string(cfc_state_drift));

    // 6c: EpropRecurrentNetwork ALIF + preserve_live_state=true + pruning protection
    neural::EpropConfig ep_cfg;
    ep_cfg.input_dim = 4;
    ep_cfg.hidden_dim = 16;
    ep_cfg.output_dim = 4;
    ep_cfg.seed = 303;
    neural::EpropRecurrentNetwork eprop(ep_cfg);
    eprop.set_ewc_lambda(0.25);
    for (int i = 0; i < 15; ++i) {
      eprop.step_and_learn(make_vec({0.5, 0.1, -0.4, 0.3}), make_vec({0.3, -0.2, 0.5, -0.1}),
                           true, 0.01, 0.04);
      eprop.accumulate_importance(0.94);
    }
    eprop.snapshot_consolidation_anchor(0.5);
    const double ep_imp = eprop.fisher_importance_sum();
    const double ep_replay_err = eprop.consolidate_replay_step(
        make_vec({-0.2, 0.7, 0.3, -0.5}), make_vec({0.1, 0.4, -0.2, 0.6}),
        0.005, 0.02, true, 2);
    const auto sp_stats = eprop.structural_plasticity_step(0.15, 1e-2, 0.05);
    check(ep_imp > 0.0 && std::isfinite(ep_replay_err) && sp_stats.active_rec_synapses > 0,
          "CL-6c: ALIF e-prop replay, EWC importance & pruning protection active",
          "imp=" + std::to_string(ep_imp) + " active_syn=" + std::to_string(sp_stats.active_rec_synapses));

    // 6d: LatentWorldModel state-preserving transition replay
    simulation::WorldModelConfig wm_cfg;
    wm_cfg.obs_dim = 4;
    wm_cfg.action_dim = 2;
    wm_cfg.det_dim = 12;
    wm_cfg.stoch_dim = 4;
    wm_cfg.seed = 404;
    simulation::LatentWorldModel wm(wm_cfg);
    wm.set_ewc_lambda(0.2);
    wm.observe_initial(make_vec({0.2, 0.3, -0.1, 0.4}));
    wm.observe_and_learn(make_vec({0.5, -0.2}), make_vec({0.3, 0.25, -0.05, 0.45}), 0.1, 0.1, 0.02);
    wm.accumulate_importance(0.94);
    wm.snapshot_consolidation_anchor(0.5);
    const math::Vector wm_latent_before = wm.current_latent();
    const std::size_t wm_nodes_before = wm.graph_node_count();
    const auto wm_loss = wm.consolidate_transition_replay(
        make_vec({-0.4, 0.1, 0.5, -0.2}), make_vec({0.3, 0.4}),
        make_vec({-0.3, 0.2, 0.4, -0.1}), 0.5, 0.1, 0.01);
    const double wm_drift = vec_mse(wm_latent_before, wm.current_latent());
    check(wm_drift < 1e-18 && wm.graph_node_count() == wm_nodes_before &&
              std::isfinite(wm_loss.total),
          "CL-6d: WorldModel transition replay does not corrupt live latent state or topology",
          "drift=" + std::to_string(wm_drift) + " nodes=" + std::to_string(wm_nodes_before));

    json << "  \"cl6_subsystems\": {\n"
         << "    \"pc_importance\": " << pc_imp_before << ", \"pc_hidden_after\": " << pc.layer_dim(1) << ",\n"
         << "    \"cfc_state_drift\": " << cfc_state_drift << ",\n"
         << "    \"eprop_importance\": " << ep_imp << ", \"eprop_active_syn\": " << sp_stats.active_rec_synapses << ",\n"
         << "    \"wm_state_drift\": " << wm_drift << ", \"wm_replay_loss\": " << wm_loss.total << "\n"
         << "  },\n";
  }

  // ------------------------------------------------------------------
  // CL-7: Cross-Subsystem Consolidation Routing (incl. VSA semantic promotion)
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-7: Cross-Subsystem Routing & VSA Promotion ---\n";
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.action_dim = 2;
    cfg.seed = 202610ULL;
    engine::RedQueenAgent agent(cfg);

    const math::Vector x = make_vec({0.4, -0.3, 0.5, -0.2});
    const math::Vector y = make_vec({0.5, 0.1, -0.4, 0.3});
    const math::Vector x_next = make_vec({0.45, -0.25, 0.48, -0.15});
    for (int i = 0; i < 8; ++i) {
      engine::DeliberationInput in;
      in.observation = (i % 2 == 0) ? x : x_next;
      in.target = y;
      in.prev_action = make_vec({0.2, -0.1});
      in.prev_reward = 0.4;
      in.dt = 0.1;
      in.base_lr = 0.04;
      agent.deliberate_step(in);
    }
    agent.consolidate_budgeted(24, 0.02, 40.0);
    const auto st = agent.continual_stats();
    check(st.total_replayed > 0 && st.consolidation_cycles > 0 &&
              st.last_routing_decision.find("pc=") != std::string::npos &&
              st.last_routing_decision.find("cfc=") != std::string::npos &&
              st.last_routing_decision.find("eprop=") != std::string::npos &&
              st.last_routing_decision.find("wm=") != std::string::npos &&
              st.last_routing_decision.find("vsa=") != std::string::npos,
          "CL-7: Cross-subsystem routing dispatches to PC, CfC, Eprop, WM, and VSA",
          st.last_routing_decision);
    json << "  \"cl7_routing\": {\n"
         << "    \"routing_summary\": \"" << st.last_routing_decision << "\",\n"
         << "    \"symbolic_promotions\": " << st.symbolic_promotions << ",\n"
         << "    \"total_replayed\": " << st.total_replayed << "\n"
         << "  },\n";
  }

  // ------------------------------------------------------------------
  // CL-8: Schema Validation & Near-Duplicate Compression
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-8: Schema Validation & Deduplication ---\n";
  {
    learning::ContinualLearningConfig ccfg;
    ccfg.max_experiences = 64;
    learning::ConsolidationBank bank(ccfg);

    learning::ExperienceRecord bad_nan;
    bad_nan.observation = make_vec({std::numeric_limits<double>::quiet_NaN(), 0.1});
    bad_nan.target = make_vec({0.2, 0.3});
    const auto r_nan = bank.ingest(bad_nan);

    learning::ExperienceRecord bad_inf;
    bad_inf.observation = make_vec({0.1, 0.2});
    bad_inf.target = make_vec({std::numeric_limits<double>::infinity(), 0.3});
    const auto r_inf = bank.ingest(bad_inf);

    learning::ExperienceRecord bad_empty;
    const auto r_empty = bank.ingest(bad_empty);

    learning::ExperienceRecord bad_dt;
    bad_dt.observation = make_vec({0.1, 0.2});
    bad_dt.target = make_vec({0.2, 0.3});
    bad_dt.dt = -0.5;
    const auto r_dt = bank.ingest(bad_dt);

    learning::ExperienceRecord bad_trans;
    bad_trans.observation = make_vec({0.1, 0.2});
    bad_trans.target = make_vec({0.2, 0.3});
    bad_trans.has_transition = true;
    bad_trans.prev_observation = make_vec({0.1});
    bad_trans.next_observation = make_vec({0.1, 0.2});
    const auto r_trans = bank.ingest(bad_trans);

    learning::ExperienceRecord valid;
    valid.observation = make_vec({0.5, -0.5, 0.2, 0.1});
    valid.target = make_vec({0.3, 0.4, -0.2, 0.1});
    valid.context_signature = learning::build_autonomous_context_signature(valid.observation, 0, false);
    valid.dt = 0.1;
    valid.confidence = 0.9;
    const auto r_ok1 = bank.ingest(valid);
    valid.step_created = 2;
    valid.observation[0] += 1e-4;
    const auto r_ok2 = bank.ingest(valid);

    const auto st = bank.stats();
    check(r_nan.rejected_invalid && r_inf.rejected_invalid && r_empty.rejected_invalid &&
              r_dt.rejected_invalid && r_trans.rejected_invalid &&
              r_ok1.admitted && r_ok2.deduplicated && st.bank_size == 1 &&
              bank.records()[0].support_count == 2,
          "CL-8: Rejects NaN/Inf/empty/negative-dt/dim-mismatch & deduplicates near-identical records",
          "rejected=" + std::to_string(st.total_rejected_invalid) +
              " deduped=" + std::to_string(st.total_deduped));
    json << "  \"cl8_validation\": {\n"
         << "    \"rejected_invalid\": " << st.total_rejected_invalid << ",\n"
         << "    \"deduplicated\": " << st.total_deduped << ",\n"
         << "    \"bank_size\": " << st.bank_size << "\n"
         << "  },\n";
  }

  // ------------------------------------------------------------------
  // CL-9: Bounded Scheduler & Long-Horizon Memory Plateau (5,000 steps)
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-9: Long-Horizon Boundedness (5,000 continual steps) ---\n";
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.seed = 202610ULL;
    cfg.continual.max_experiences = 128;
    cfg.continual.max_memory_bytes = 512ULL * 1024ULL;
    cfg.continual.max_replays_per_consolidate = 16;
    cfg.continual.consolidation_budget_ms = 10.0;
    cfg.continual.replays_per_online_step = 2;
    engine::RedQueenAgent agent(cfg);

    math::DeterministicRng rng(777);
    std::size_t max_bank_seen = 0;
    std::size_t max_bytes_seen = 0;
    for (std::size_t step = 0; step < 5000; ++step) {
      math::Vector x(4, 0.0);
      math::Vector y(4, 0.0);
      const double phase = static_cast<double>((step / 500) % 5) * 1.2;
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.0, 1.0);
      y[0] = std::sin(x[0] + phase);
      y[1] = std::cos(x[1] - phase);
      y[2] = std::tanh(x[2] + 0.3 * phase);
      y[3] = 0.5 * (x[3] - x[0]) * std::cos(phase);
      agent.cognitive_step(x, y, 0.1, 0.025, true);
      if ((step + 1) % 500 == 0) {
        agent.consolidate_budgeted(64, 0.015, 10.0);
      }
      const auto st = agent.continual_stats();
      max_bank_seen = std::max(max_bank_seen, st.bank_size);
      max_bytes_seen = std::max(max_bytes_seen, st.estimated_memory_bytes);
    }
    const auto final_st = agent.continual_stats();
    check(max_bank_seen <= cfg.continual.max_experiences &&
              max_bytes_seen <= cfg.continual.max_memory_bytes &&
              final_st.total_evicted > 0,
          "CL-9: 5,000-step stream stays strictly bounded in bank count & bytes",
          "max_bank=" + std::to_string(max_bank_seen) + "/" +
              std::to_string(cfg.continual.max_experiences) +
              " max_bytes=" + std::to_string(max_bytes_seen) +
              " evicted=" + std::to_string(final_st.total_evicted));
    json << "  \"cl9_bounded_horizon\": {\n"
         << "    \"steps\": 5000,\n"
         << "    \"max_bank_size\": " << max_bank_seen << ",\n"
         << "    \"max_memory_bytes\": " << max_bytes_seen << ",\n"
         << "    \"total_evicted\": " << final_st.total_evicted << ",\n"
         << "    \"total_replayed\": " << final_st.total_replayed << "\n"
         << "  },\n";
  }

  // ------------------------------------------------------------------
  // CL-10: Strict OFF == TRACE Determinism & cl.* Diagnostic Events
  // ------------------------------------------------------------------
  std::cout << "\n--- CL-10: OFF == TRACE Determinism & Diagnostic Events ---\n";
  {
    auto run_det = [](bool enable_trace, std::vector<std::string>& out_events) {
      engine::RedQueenConfig cfg;
      cfg.obs_dim = 4;
      cfg.target_dim = 4;
      cfg.seed = 202642ULL;
      engine::RedQueenAgent agent(cfg);

      diag::DiagnosticSession session;
      if (enable_trace) {
        diag::DiagConfig dcfg;
        dcfg.global_level = diag::DiagLevel::TRACE;
        dcfg.sink = diag::OutputSink::MemoryRing;
        const auto sfp = core::ExperimentFingerprint::capture("cl10_trace", "trace", "det", {202642ULL});
        session.begin_session(dcfg, sfp, 202642ULL);
        agent.attach_diagnostics(&session);
      }

      const auto data = make_overlapping_task(24, 0, 555);
      std::vector<double> preds;
      for (const auto& s : data) {
        engine::DeliberationInput in;
        in.observation = s.x;
        in.target = s.y;
        in.dt = 0.1;
        in.base_lr = 0.04;
        const auto r = agent.deliberate_step(in);
        for (std::size_t i = 0; i < r.output_prediction.size(); ++i) {
          preds.push_back(r.output_prediction[i]);
        }
      }
      agent.consolidate_budgeted(16, 0.02, 25.0);
      const auto st = agent.continual_stats();
      if (enable_trace) {
        for (const auto& ev : session.events_snapshot()) {
          if (ev.event_type.rfind("cl.", 0) == 0) out_events.push_back(ev.event_type);
        }
        session.end_session("COMPLETED");
      }
      return std::make_pair(preds, st);
    };

    std::vector<std::string> ev_off, ev_trace;
    const auto [preds_off, st_off] = run_det(false, ev_off);
    const auto [preds_trace, st_trace] = run_det(true, ev_trace);
    bool exact_preds = (preds_off.size() == preds_trace.size());
    if (exact_preds) {
      for (std::size_t i = 0; i < preds_off.size(); ++i) {
        if (preds_off[i] != preds_trace[i]) {
          exact_preds = false;
          break;
        }
      }
    }
    const bool exact_stats = (st_off.bank_size == st_trace.bank_size &&
                              st_off.total_replayed == st_trace.total_replayed &&
                              st_off.total_admitted == st_trace.total_admitted &&
                              st_off.consolidation_cycles == st_trace.consolidation_cycles);
    std::unordered_set<std::string> unique_cl_events(ev_trace.begin(), ev_trace.end());
    check(exact_preds && exact_stats &&
              unique_cl_events.count("cl.experience_admitted") > 0 &&
              unique_cl_events.count("cl.replay_selected") > 0 &&
              unique_cl_events.count("cl.consolidation_executed") > 0 &&
              unique_cl_events.count("cl.routing_decision") > 0,
          "CL-10: Exact bit-level OFF == TRACE determinism & cl.* event coverage",
          "unique_cl_events=" + std::to_string(unique_cl_events.size()) +
              " total_cl_events=" + std::to_string(ev_trace.size()));
    json << "  \"cl10_determinism\": {\n"
         << "    \"exact_predictions\": " << (exact_preds ? "true" : "false") << ",\n"
         << "    \"exact_stats\": " << (exact_stats ? "true" : "false") << ",\n"
         << "    \"unique_cl_events\": " << unique_cl_events.size() << ",\n"
         << "    \"total_cl_events\": " << ev_trace.size() << "\n"
         << "  },\n";
  }

  json << "  \"summary\": {\n"
       << "    \"passed\": " << g_pass << ",\n"
       << "    \"failed\": " << g_fail << "\n"
       << "  }\n";
  json << "}\n";
  write_results_json("logs/stage6_2_continual_results.json", json.str());

  std::cout << "\n=== STAGE 6.2 SUMMARY: " << g_pass << " PASSED, " << g_fail << " FAILED ===\n";
  return (g_fail == 0) ? 0 : 1;
}
