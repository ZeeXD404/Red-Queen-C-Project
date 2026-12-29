#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"

using namespace redqueen;

namespace {

math::Vector mk(std::initializer_list<double> xs) {
  math::Vector v(xs.size(), 0.0);
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

double mse(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(n);
}

double acc_from_mse(double e) {
  return std::max(0.0, 1.0 - std::min(1.0, std::sqrt(std::max(0.0, e))));
}

double mean_of(const std::vector<double>& xs) {
  if (xs.empty()) return 0.0;
  double s = 0.0;
  for (double x : xs) s += x;
  return s / static_cast<double>(xs.size());
}

double std_of(const std::vector<double>& xs) {
  if (xs.size() < 2) return 0.0;
  const double m = mean_of(xs);
  double s = 0.0;
  for (double x : xs) {
    const double d = x - m;
    s += d * d;
  }
  return std::sqrt(s / static_cast<double>(xs.size() - 1));
}

double paired_cohen_d(const std::vector<double>& a, const std::vector<double>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n < 2) return 0.0;
  std::vector<double> diff;
  diff.reserve(n);
  for (std::size_t i = 0; i < n; ++i) diff.push_back(a[i] - b[i]);
  const double sd = std_of(diff);
  if (sd < 1e-12) {
    const double md = mean_of(diff);
    return (md > 0.0) ? 1e6 : ((md < 0.0) ? -1e6 : 0.0);
  }
  return mean_of(diff) / sd;
}

std::string fmt(double x) {
  if (!std::isfinite(x)) return "0.0";
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(6) << x;
  return oss.str();
}

engine::RedQueenConfig base_cfg(std::uint64_t seed,
                                learning::ReplaySelectionMode rmode =
                                    learning::ReplaySelectionMode::SelectivePriority) {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.latent_dim = 12;
  cfg.action_dim = 2;
  cfg.vsa_dim = 1024;
  cfg.wm_slots = 8;
  cfg.wm_dim = 8;
  cfg.spike_hidden_dim = 24;
  cfg.pc_hidden_dim = 16;
  cfg.wm_det_dim = 16;
  cfg.wm_stoch_dim = 6;
  cfg.meta_init_rep_dim = 4;
  cfg.meta_max_rep_dim = 16;
  cfg.continual.replay_mode = rmode;
  cfg.continual.replays_per_online_step =
      (rmode == learning::ReplaySelectionMode::NoReplay) ? 0 : 3;
  cfg.continual.enable_synaptic_stabilization =
      (rmode != learning::ReplaySelectionMode::NoReplay);
  cfg.seed = seed;
  return cfg;
}

engine::DeliberationInput probe_inp(const math::Vector& obs, const std::string& domain = "default") {
  engine::DeliberationInput p;
  p.observation = obs;
  p.domain_id = domain;
  p.enable_plasticity = false;
  p.allow_autonomous_subgoals = false;
  p.allow_dam_write = false;
  p.allow_wm_write = false;
  p.allow_cl_bank_write = false;
  return p;
}

struct E9EnvResult {
  double dist_gain = 0.0;
  double outcome_improvement = 0.0;
  double success = 0.0;
  double strat_switches = 0.0;
  bool zero_target_leak = true;
};

// Replicates Stage 6.5 closed-loop polarity-reversal environment with zero target exposure.
E9EnvResult run_e9_env(std::uint64_t seed, int arm, double b00, double b01, double b10, double b11,
                       double noise_std, bool flip_midway) {
  auto cfg = base_cfg(seed);
  engine::RedQueenAgent ag(cfg);
  math::DeterministicRng rng(seed ^ 0xE9E9ULL);

  auto gauss = [&]() {
    if (noise_std <= 0.0) return 0.0;
    const double u1 = std::max(1e-12, rng.uniform(0.0, 1.0));
    const double u2 = rng.uniform(0.0, 1.0);
    return noise_std * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  };

  math::Vector state = mk({0.0, 0.0, 0.0, 0.0});
  const math::Vector goal = mk({1.2, -0.8, 0.0, 0.0});
  auto dist = [&]() {
    const double dx = goal[0] - state[0];
    const double dy = goal[1] - state[1];
    return std::sqrt(dx * dx + dy * dy);
  };

  math::Vector prev_act = mk({0.0, 0.0});
  double prev_rew = 0.0;
  double d_start_post = 0.0;
  double r_pre_sum = 0.0;
  double r_post_sum = 0.0;
  int r_pre_n = 0;
  int r_post_n = 0;
  bool has_prev_strat = false;
  engine::CognitiveStrategy prev_strat{};
  int switches = 0;
  bool no_leak = true;

  const int total_steps = 44;
  const int flip_step = 14;
  for (int t = 0; t < total_steps; ++t) {
    const bool after_flip = flip_midway && (t >= flip_step);
    const double cb00 = after_flip ? -b00 : b00;
    const double cb01 = after_flip ? -b01 : b01;
    const double cb10 = after_flip ? -b10 : b10;
    const double cb11 = after_flip ? -b11 : b11;
    if (t == flip_step) {
      d_start_post = dist();
    }

    math::Vector action = mk({0.0, 0.0});
    if (arm == 4) {
      // Simple fixed greedy baseline ignoring polarity/rotation change
      const double dx = goal[0] - state[0];
      const double dy = goal[1] - state[1];
      action = mk({std::clamp(dx, -0.9, 0.9), std::clamp(dy, -0.9, 0.9)});
    } else {
      engine::DeliberationInput in;
      in.observation = state;
      in.goal_obs = goal;
      in.prev_action = prev_act;
      in.prev_reward = prev_rew;
      in.allow_autonomous_subgoals = true;
      in.allow_online_hazard_recording = true;
      if (arm == 1) {
        in.enable_reward_in_meta_utility = true;
      } else if (arm == 2) {
        // NoFeedback
        in.enable_plasticity = false;
        in.edge_controls.feedback_to_models = false;
      } else if (arm == 3) {
        // NoCrossComponentInteraction
        in.edge_controls.isolate_all_internal_edges = true;
      }
      if (!in.target.empty()) no_leak = false;
      const auto r = ag.deliberate_step(in);
      action = r.planned_action.empty() ? mk({0.0, 0.0}) : r.planned_action;
      if (has_prev_strat && r.chosen_strategy != prev_strat) ++switches;
      prev_strat = r.chosen_strategy;
      has_prev_strat = true;
    }

    const double d_prev = dist();
    const double a0 = std::clamp(action[0], -1.0, 1.0);
    const double a1 = std::clamp(action[1], -1.0, 1.0);
    state[0] = std::clamp(state[0] + cb00 * a0 + cb01 * a1 + gauss(), -3.0, 3.0);
    state[1] = std::clamp(state[1] + cb10 * a0 + cb11 * a1 + gauss(), -3.0, 3.0);
    state[2] = a0;
    state[3] = a1;
    const double rew = d_prev - dist();
    prev_act = mk({a0, a1});
    prev_rew = rew;
    if (t >= flip_step && t < flip_step + 8) {
      r_pre_sum += rew;
      ++r_pre_n;
    } else if (t >= total_steps - 10) {
      r_post_sum += rew;
      ++r_post_n;
    }
  }
  const double d_end = dist();
  const double dg = d_start_post - d_end;
  const double imp = (r_post_n > 0 ? r_post_sum / r_post_n : 0.0) -
                     (r_pre_n > 0 ? r_pre_sum / r_pre_n : 0.0);
  E9EnvResult res;
  res.dist_gain = dg;
  res.outcome_improvement = imp;
  res.success = (dg > 0.10) ? 1.0 : 0.0;
  res.strat_switches = static_cast<double>(switches);
  res.zero_target_leak = no_leak;
  return res;
}

// Exact Stage 6.5 E-9 polarity-reversal + goal-switch protocol (zero target leakage).
std::pair<double, double> run_stage65_e9_env(std::uint64_t seed, int arm, bool heldout,
                                             bool& out_zero_leak) {
  engine::RedQueenAgent ag(base_cfg(seed));
  math::DeterministicRng rng(seed ^ (heldout ? 0x9999ULL : 0x3333ULL));
  const auto p1 = heldout ? mk({-0.75, 0.65, 0.10, -0.10}) : mk({0.80, 0.70, 0.05, 0.00});
  const auto p2 = heldout ? mk({0.75, -0.70, -0.10, 0.20}) : mk({-0.80, -0.75, 0.10, 0.00});
  auto l2d = [](const math::Vector& a, const math::Vector& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
      const double d = a[i] - b[i];
      s += d * d;
    }
    return std::sqrt(s);
  };
  auto gn = [&](double s) {
    const double u1 = std::max(1e-12, rng.uniform01());
    const double u2 = rng.uniform01();
    return s * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  };
  math::Vector st = mk({0.0, 0.0, 0.0, 0.0});
  math::Vector pa = mk({0.0, 0.0});
  double pr = 0.0, init_p2 = 0.0, p2e = 0.0, p2l = 0.0;
  for (int t = 0; t < 24; ++t) {
    const auto& g = (t < 10) ? p1 : p2;
    if (t == 10) init_p2 = l2d(st, p2);
    math::Vector act = mk({0.0, 0.0});
    if (arm == 4) {
      act[0] = std::clamp(g[0] - st[0], -0.4, 0.4);
      act[1] = std::clamp(g[1] - st[1], -0.4, 0.4);
    } else {
      engine::DeliberationInput in;
      in.observation = st;
      in.goal_obs = g;
      in.prev_action = pa;
      in.prev_reward = pr;
      in.allow_autonomous_subgoals = true;
      in.enable_reward_in_meta_utility = (arm == 1);
      if (arm == 2) {
        in.enable_plasticity = false;
        in.edge_controls.feedback_to_models = false;
      } else if (arm == 3) {
        in.edge_controls.isolate_all_internal_edges = true;
      }
      if (!in.target.empty()) out_zero_leak = false;
      const auto r = ag.deliberate_step(in);
      if (r.planned_action.size() == 2) act = r.planned_action;
    }
    const double db = l2d(st, g);
    const double sgn = (t < 10) ? 1.0 : -1.0;
    st[0] = std::clamp(st[0] + sgn * 0.25 * act[0] + gn(0.01), -1.5, 1.5);
    st[1] = std::clamp(st[1] + sgn * 0.25 * act[1] + gn(0.01), -1.5, 1.5);
    const double da = l2d(st, g);
    pr = (db - da) * 3.0;
    pa = act;
    if (t >= 10 && t < 14) p2e += da;
    if (t >= 20) p2l += da;
  }
  return {init_p2 - l2d(st, p2), (p2e / 4.0) - (p2l / 4.0)};
}

}  // namespace

int main(int argc, char** argv) {
  const std::string out_dir = (argc > 1) ? std::string(argv[1]) : std::string("redqueen/logs/phase0");
  const auto t0 = std::chrono::steady_clock::now();

  // =========================================================================
  // 1. E-9 Paired Cohen's d (20 seeds main + 10 seeds held-out rotated/scaled/noisy)
  // =========================================================================
  const int n_e9 = 20;
  const char* arm_names[5] = {"Full_Default", "Full_RewardWired", "NoFeedback",
                              "NoCrossComponentInteraction", "SimpleBaseline"};
  std::vector<double> e9_dg[5], e9_imp[5], e9_succ[5], e9_sw[5];
  bool e9_zero_leak = true;
  for (int s = 0; s < n_e9; ++s) {
    for (int a = 0; a < 5; ++a) {
      const auto r = run_e9_env(700000ULL + s, a, 0.25, 0.0, 0.0, 0.25, 0.0, true);
      e9_dg[a].push_back(r.dist_gain);
      e9_imp[a].push_back(r.outcome_improvement);
      e9_succ[a].push_back(r.success);
      e9_sw[a].push_back(r.strat_switches);
      e9_zero_leak = e9_zero_leak && r.zero_target_leak;
    }
  }
  const double d_dg_nf = paired_cohen_d(e9_dg[0], e9_dg[2]);
  const double d_dg_nc = paired_cohen_d(e9_dg[0], e9_dg[3]);
  const double d_imp_nf = paired_cohen_d(e9_imp[0], e9_imp[2]);
  const double d_imp_nc = paired_cohen_d(e9_imp[0], e9_imp[3]);
  const double d_dg_sb = paired_cohen_d(e9_dg[0], e9_dg[4]);

  // Held-out E-9 (rotated + coupled + noise)
  std::vector<double> ho_e9_dg[4];
  for (int s = 0; s < 10; ++s) {
    for (int a = 0; a < 4; ++a) {
      const auto r = run_e9_env(710000ULL + s, a, 0.0, 0.28, -0.28, 0.0, 0.015, true);
      ho_e9_dg[a].push_back(r.dist_gain);
    }
  }
  const double ho_d_dg_nf = paired_cohen_d(ho_e9_dg[0], ho_e9_dg[2]);
  const double ho_d_dg_nc = paired_cohen_d(ho_e9_dg[0], ho_e9_dg[3]);

  // Exact Stage 6.5 E-9 paired Cohen's d (main n=20, heldout n=10)
  std::vector<double> s65_dg[5], s65_oi[5], s65_hdg[5], s65_hoi[5];
  bool s65_zero_leak = true;
  for (int s = 0; s < 20; ++s) {
    for (int a : {0, 1, 2, 3, 4}) {
      const auto r = run_stage65_e9_env(6509000ULL + s, a, false, s65_zero_leak);
      s65_dg[a].push_back(r.first);
      s65_oi[a].push_back(r.second);
    }
  }
  for (int s = 0; s < 10; ++s) {
    for (int a : {0, 1, 2, 3, 4}) {
      const auto r = run_stage65_e9_env(6599000ULL + s, a, true, s65_zero_leak);
      s65_hdg[a].push_back(r.first);
      s65_hoi[a].push_back(r.second);
    }
  }
  const double s65_d_dg_nf = paired_cohen_d(s65_dg[0], s65_dg[2]);
  const double s65_d_dg_nc = paired_cohen_d(s65_dg[0], s65_dg[3]);
  const double s65_d_dg_sb = paired_cohen_d(s65_dg[0], s65_dg[4]);
  const double s65_d_oi_nf = paired_cohen_d(s65_oi[0], s65_oi[2]);
  const double s65_d_oi_nc = paired_cohen_d(s65_oi[0], s65_oi[3]);
  const double s65_hd_dg_nf = paired_cohen_d(s65_hdg[0], s65_hdg[2]);
  const double s65_hd_dg_nc = paired_cohen_d(s65_hdg[0], s65_hdg[3]);
  const double s65_hd_oi_nf = paired_cohen_d(s65_hoi[0], s65_hoi[2]);
  const double s65_hd_oi_nc = paired_cohen_d(s65_hoi[0], s65_hoi[3]);

  std::cout << "[P0.3 E-9 Stage6.5] Main d_dg(Full,NoFB)=" << fmt(s65_d_dg_nf)
            << " d_dg(Full,NoCross)=" << fmt(s65_d_dg_nc)
            << " d_oi(Full,NoCross)=" << fmt(s65_d_oi_nc)
            << " | HeldOut d_dg(Full,NoCross)=" << fmt(s65_hd_dg_nc)
            << " d_oi(Full,NoCross)=" << fmt(s65_hd_oi_nc) << "\n";
  std::cout << "[P0.3 E-9 Stress44] Main d(Full,NoFeedback)=" << fmt(d_dg_nf)
            << " d(Full,NoCross)=" << fmt(d_dg_nc)
            << " imp_d(Full,NoCross)=" << fmt(d_imp_nc)
            << " HeldOut d(Full,NoCross)=" << fmt(ho_d_dg_nc) << "\n";

  // =========================================================================
  // 2. Parametric (Non-DAM, Non-HypothesisEngine) Continual Learning Comparison
  //    Honestly separates episodic isolation from neural/replay stabilization.
  // =========================================================================
  auto run_param_cl = [&](learning::ReplaySelectionMode rmode, std::uint64_t seed) {
    engine::RedQueenAgent ag(base_cfg(seed, rmode));
    const std::vector<std::vector<math::Vector>> K = {
        {mk({0.90, 0.10, 0.00, 0.00}), mk({0.80, 0.25, 0.05, 0.00}), mk({0.85, -0.15, 0.05, 0.00})},
        {mk({0.00, 0.90, 0.10, 0.00}), mk({0.10, 0.85, -0.15, 0.05}), mk({-0.10, 0.88, 0.12, 0.00})},
        {mk({0.00, 0.05, 0.92, 0.10}), mk({0.05, -0.10, 0.88, 0.18}), mk({-0.05, 0.10, 0.90, -0.15})}};
    const std::vector<std::vector<math::Vector>> T = {
        {mk({0.80, -0.60, 0.20, 0.10}), mk({0.75, -0.55, 0.18, 0.12}), mk({0.82, -0.58, 0.16, 0.08})},
        {mk({-0.50, 0.85, 0.40, -0.20}), mk({-0.48, 0.82, 0.35, -0.18}), mk({-0.52, 0.80, 0.42, -0.22})},
        {mk({0.20, 0.25, -0.85, 0.75}), mk({0.18, 0.28, -0.82, 0.72}), mk({0.22, 0.22, -0.80, 0.78})}};
    auto eval_param = [&](std::size_t ti) {
      double s = 0.0;
      for (std::size_t i = 0; i < K[ti].size(); ++i) {
        auto p = probe_inp(K[ti][i]);
        p.allow_dam_retrieval = false;
        p.allow_wm_retrieval = false;
        p.allow_vsa_retrieval = false;
        p.allow_hypothesis_reasoning = false;
        s += acc_from_mse(mse(ag.deliberate_step(p).output_prediction, T[ti][i])) / K[ti].size();
      }
      return s;
    };
    double own[3] = {0, 0, 0};
    for (std::size_t ti = 0; ti < 3; ++ti) {
      for (int ep = 0; ep < 4; ++ep) {
        for (std::size_t i = 0; i < K[ti].size(); ++i) {
          engine::DeliberationInput in;
          in.observation = K[ti][i];
          in.target = T[ti][i];
          in.allow_autonomous_subgoals = false;
          ag.deliberate_step(in);
        }
      }
      if (rmode != learning::ReplaySelectionMode::NoReplay) ag.consolidate(10, 0.02);
      own[ti] = eval_param(ti);
    }
    const double f0 = eval_param(0);
    const double f1 = eval_param(1);
    const double f2 = eval_param(2);
    return std::pair<double, double>{(f0 + f1 + f2) / 3.0, 0.5 * ((own[0] - f0) + (own[1] - f1))};
  };

  std::vector<double> pcl_sel_ret, pcl_sel_fgt, pcl_nr_ret, pcl_nr_fgt;
  for (int s = 0; s < 5; ++s) {
    const auto r_sel = run_param_cl(learning::ReplaySelectionMode::SelectivePriority, 720000ULL + s);
    const auto r_nr = run_param_cl(learning::ReplaySelectionMode::NoReplay, 720000ULL + s);
    pcl_sel_ret.push_back(r_sel.first);
    pcl_sel_fgt.push_back(r_sel.second);
    pcl_nr_ret.push_back(r_nr.first);
    pcl_nr_fgt.push_back(r_nr.second);
  }
  std::cout << "[P0.4 Parametric-Only CL] Selective ret=" << fmt(mean_of(pcl_sel_ret))
            << " fgt=" << fmt(mean_of(pcl_sel_fgt))
            << " | NoReplay ret=" << fmt(mean_of(pcl_nr_ret))
            << " fgt=" << fmt(mean_of(pcl_nr_fgt)) << "\n";

  // =========================================================================
  // 3. Dedicated P0.1 / P0.2 Held-out & 6 Cross-Interaction Measurements
  // =========================================================================
  // P0.1 held-out domain_id isolation + same-domain revision
  double p01_ho_acc = 0.0;
  double p01_ho_interf = 0.0;
  for (int s = 0; s < 10; ++s) {
    reasoning::HypothesisEngineConfig hcfg;
    hcfg.obs_dim = 4; hcfg.target_dim = 4; hcfg.seed = 730000ULL + s;
    reasoning::HypothesisEngine he(hcfg);
    const auto obs = mk({0.55, 0.45, -0.1, 0.2});
    const auto tA = mk({0.85, -0.45, 0.2, 0.1});
    const auto tB = mk({-0.85, 0.45, -0.2, -0.1});
    for (int i = 0; i < 5; ++i) {
      he.observe_outcome(i + 1, obs, tA, "a" + std::to_string(i), "ga" + std::to_string(i),
                         0.95, false, i + 1, reasoning::EvidenceRole::Validation, true, "dA");
    }
    reasoning::ReasoningQuery qA; qA.observation = obs; qA.domain_id = "dA"; qA.step = 10;
    const double before = acc_from_mse(mse(he.reason(qA).predicted_outcome, tA));
    for (int i = 0; i < 5; ++i) {
      he.observe_outcome(20 + i, obs, tB, "b" + std::to_string(i), "gb" + std::to_string(i),
                         0.95, false, 20 + i, reasoning::EvidenceRole::Validation, true, "dB");
    }
    qA.step = 30;
    const double after = acc_from_mse(mse(he.reason(qA).predicted_outcome, tA));
    p01_ho_acc += after / 10.0;
    p01_ho_interf += std::max(0.0, before - after) / 10.0;
  }

  // P0.2 held-out calibration (single/dup/mixed/2-src/ang-OOD/rad-OOD/conflict)
  int p02_cases = 0, p02_ok = 0;
  for (int s = 0; s < 10; ++s) {
    const auto k = mk({0.6 + 0.02 * s, 0.3, -0.35, 0.2});
    const auto t = mk({0.65, -0.25, 0.45, 0.1});
    const auto opp = mk({-0.65, 0.25, -0.45, -0.1});
    // Single
    { engine::RedQueenAgent ag(base_cfg(740000ULL + s));
      ag.ltm().hippocampus_mut().store_episodic_with_meta(k, t, 0.1, 1, 0.95, "sA");
      ++p02_cases;
      if (ag.deliberate_step(probe_inp(k)).reasoning_decision ==
          reasoning::AbstentionDecision::InsufficientEvidence) ++p02_ok; }
    // 2 independent -> TentativePrediction, angular & radial OOD -> OutOfDistribution
    { engine::RedQueenAgent ag(base_cfg(741000ULL + s));
      ag.ltm().hippocampus_mut().store_episodic_with_meta(k, t, 0.1, 1, 0.95, "sA");
      ag.ltm().hippocampus_mut().store_episodic_with_meta(k, t, 0.1, 2, 0.93, "sB");
      ++p02_cases;
      if (ag.deliberate_step(probe_inp(k)).reasoning_decision ==
          reasoning::AbstentionDecision::TentativePrediction) ++p02_ok;
      ++p02_cases;
      if (ag.deliberate_step(probe_inp(mk({k[0] * 10.0, k[1] * 10.0, k[2] * 10.0, k[3] * 10.0})))
              .reasoning_decision == reasoning::AbstentionDecision::OutOfDistribution) ++p02_ok;
      ++p02_cases;
      if (ag.deliberate_step(probe_inp(mk({-k[0], -k[1], -k[2], -k[3]}))).reasoning_decision ==
          reasoning::AbstentionDecision::OutOfDistribution) ++p02_ok; }
    // Conflict
    { engine::RedQueenAgent ag(base_cfg(742000ULL + s));
      ag.ltm().hippocampus_mut().store_episodic_with_meta(k, t, 0.1, 1, 0.95, "sA");
      ag.ltm().hippocampus_mut().store_episodic_with_meta(k, opp, 0.1, 2, 0.95, "sB");
      ++p02_cases;
      if (ag.deliberate_step(probe_inp(k)).reasoning_decision ==
          reasoning::AbstentionDecision::ContradictoryEvidence) ++p02_ok; }
  }
  const double p02_cal_rate = static_cast<double>(p02_ok) / std::max(1, p02_cases);

  // 6 Cross-interaction flags
  bool x1 = (p01_ho_acc >= 0.90 && p02_cal_rate >= 0.95);
  bool x2 = false, x3 = false, x4 = false, x5 = false, x6 = false;
  {
    const auto r_e9 = run_e9_env(750001ULL, 0, 0.25, 0.0, 0.0, 0.25, 0.0, true);
    engine::RedQueenAgent ag(base_cfg(750002ULL));
    const auto obs = mk({0.5, 0.4, -0.3, 0.2});
    const auto t1 = mk({0.7, 0.7, 0.0, 0.0});
    const auto t2 = mk({-0.7, -0.6, 0.5, -0.2});
    for (int i = 0; i < 4; ++i) {
      engine::DeliberationInput in; in.observation = obs; in.target = t1; ag.deliberate_step(in);
    }
    const double eb = mse(ag.deliberate_step(probe_inp(obs)).output_prediction, t2);
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = obs; in.target = t2; ag.deliberate_step(in);
    }
    const double ea = mse(ag.deliberate_step(probe_inp(obs)).output_prediction, t2);
    x2 = (r_e9.success > 0.5 && ea < eb * 0.45);
  }
  {
    engine::RedQueenAgent ag(base_cfg(750003ULL));
    engine::ProceduralSkill sk;
    sk.name = "test_competing_skill"; sk.rel_goal_dir = mk({1.0, 0.0, 0.0, 0.0});
    sk.rel_subgoal = mk({0.5, 0.0, 0.0, 0.0}); sk.first_action = mk({0.9, 0.0});
    sk.confidence = 0.7; sk.validation_ema = 0.65; sk.source_domain_id = "default";
    ag.register_procedural_skill(sk);
    engine::DeliberationInput in;
    in.observation = mk({0.0, 0.0, 0.0, 0.0}); in.goal_obs = mk({1.2, 0.0, 0.0, 0.0});
    in.allow_procedural_skill_gating = true; in.allow_autonomous_subgoals = false;
    const auto r = ag.deliberate_step(in);
    x3 = (r.action_source != engine::DeliberationResult::ActionSource::None &&
          !r.action_arbitration_reason.empty());
  }
  {
    engine::RedQueenAgent ag(base_cfg(750004ULL));
    const auto kA = mk({0.88, 0.12, 0.0, 0.0}), tA = mk({0.75, -0.55, 0.25, 0.1});
    const auto kB = mk({0.05, 0.90, 0.08, 0.0}), tB = mk({-0.45, 0.8, 0.35, -0.15});
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = kA; in.target = tA; in.domain_id = "dA";
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    ag.consolidate(6, 0.02);
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = kB; in.target = tB; in.domain_id = "dB";
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    ag.consolidate(6, 0.02);
    const double x4_a = acc_from_mse(mse(ag.deliberate_step(probe_inp(kA, "dA")).output_prediction, tA));
    const double x4_b = acc_from_mse(mse(ag.deliberate_step(probe_inp(kB, "dB")).output_prediction, tB));
    std::cout << "[X4] dA_acc=" << fmt(x4_a) << " dB_acc=" << fmt(x4_b) << "\n";
    x4 = (x4_a >= 0.85 && x4_b >= 0.85);
  }
  {
    engine::RedQueenAgent ag(base_cfg(750005ULL));
    const auto o = mk({0.6, 0.2, 0.0, 0.0});
    for (int i = 0; i < 4; ++i) {
      engine::DeliberationInput in; in.observation = o; in.target = mk({0.8, 0.1, 0.0, 0.0});
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    const auto rev0 = ag.hypothesis_engine().total_revised();
    for (int i = 0; i < 5; ++i) {
      engine::DeliberationInput in; in.observation = o; in.target = mk({-0.8, -0.1, 0.0, 0.0});
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    const auto d = ag.ltm().hippocampus().recall_detailed(o);
    x5 = (d.has_conflict && d.versions.size() >= 2 && ag.hypothesis_engine().total_revised() >= rev0);
  }
  {
    auto mk_node = [](const std::string& nm, const std::string& rl, const std::string& st, bool g) {
      reasoning::StructureNode n;
      n.name = nm; n.role = rl; n.semantic_type = st; n.is_goal_role = g;
      return n;
    };
    reasoning::StructureGraph src; src.schema_id = "s"; src.domain_id = "src";
    src.nodes = {mk_node("a", "source", "entity", false),
                 mk_node("b", "relay", "entity", false),
                 mk_node("c", "goal", "entity", true)};
    reasoning::StructureEdge se1; se1.src_idx = 0; se1.dst_idx = 1; se1.relation = "causes";
    reasoning::StructureEdge se2; se2.src_idx = 1; se2.dst_idx = 2; se2.relation = "enables";
    src.edges = {se1, se2};
    src.transform_delta = mk({1.0, 0.0, 0.0});
    reasoning::StructuralAdapter ad; ad.register_schema(src);
    reasoning::StructureGraph t_ok; t_ok.schema_id = "ok"; t_ok.domain_id = "t";
    t_ok.nodes = {mk_node("x", "source", "entity", false),
                  mk_node("y", "relay", "entity", false),
                  mk_node("z", "goal", "entity", true)};
    reasoning::StructureEdge te1; te1.src_idx = 0; te1.dst_idx = 1; te1.relation = "causes";
    reasoning::StructureEdge te2; te2.src_idx = 1; te2.dst_idx = 2; te2.relation = "enables";
    t_ok.edges = {te1, te2};
    reasoning::StructureGraph t_no; t_no.schema_id = "no"; t_no.domain_id = "t2";
    t_no.nodes = {mk_node("u", "hub", "x", false),
                  mk_node("v", "n1", "y", false),
                  mk_node("w", "n2", "z", false),
                  mk_node("p", "n3", "q", false)};
    reasoning::StructureEdge be1; be1.src_idx = 0; be1.dst_idx = 1; be1.relation = "opposes"; be1.causal_sign = -1.0;
    reasoning::StructureEdge be2; be2.src_idx = 0; be2.dst_idx = 2; be2.relation = "opposes"; be2.causal_sign = -1.0;
    reasoning::StructureEdge be3; be3.src_idx = 0; be3.dst_idx = 3; be3.relation = "opposes"; be3.causal_sign = -1.0;
    t_no.edges = {be1, be2, be3};
    x6 = (ad.find_best_transfer(t_ok).decision !=
              reasoning::TransferDecision::DeferInsufficientStructuralMatch &&
          ad.find_best_transfer(t_no).decision ==
              reasoning::TransferDecision::DeferInsufficientStructuralMatch);
  }

  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();

  auto write_f = [&](const std::string& name, const std::string& body) {
    std::ofstream f(out_dir + "/" + name);
    f << body;
  };

  {
    std::ostringstream js;
    js << "{\n  \"phase\": \"0\",\n  \"main_seeds\": " << n_e9
       << ",\n  \"heldout_seeds\": 10,\n  \"zero_target_leakage\": "
       << (e9_zero_leak ? "true" : "false") << ",\n  \"arms\": {\n";
    for (int a = 0; a < 5; ++a) {
      js << "    \"" << arm_names[a] << "\": {\"success\": " << fmt(mean_of(e9_succ[a]))
         << ", \"dist_gain_mean\": " << fmt(mean_of(e9_dg[a]))
         << ", \"dist_gain_sd\": " << fmt(std_of(e9_dg[a]))
         << ", \"outcome_improvement_mean\": " << fmt(mean_of(e9_imp[a]))
         << ", \"outcome_improvement_sd\": " << fmt(std_of(e9_imp[a]))
         << ", \"strategy_switches_mean\": " << fmt(mean_of(e9_sw[a])) << "}"
         << (a < 4 ? "," : "") << "\n";
    }
    js << "  },\n  \"paired_cohen_d\": {\n"
       << "    \"dist_gain_Full_vs_NoFeedback\": " << fmt(d_dg_nf) << ",\n"
       << "    \"dist_gain_Full_vs_NoCrossComponentInteraction\": " << fmt(d_dg_nc) << ",\n"
       << "    \"outcome_improvement_Full_vs_NoFeedback\": " << fmt(d_imp_nf) << ",\n"
       << "    \"outcome_improvement_Full_vs_NoCrossComponentInteraction\": " << fmt(d_imp_nc) << ",\n"
       << "    \"dist_gain_Full_vs_SimpleBaseline\": " << fmt(d_dg_sb) << ",\n"
       << "    \"heldout_rotated_dist_gain_Full_vs_NoFeedback\": " << fmt(ho_d_dg_nf) << ",\n"
       << "    \"heldout_rotated_dist_gain_Full_vs_NoCrossComponentInteraction\": " << fmt(ho_d_dg_nc)
       << "\n  },\n  \"stage65_e9_paired_cohen_d\": {\n"
       << "    \"zero_target_leakage\": " << (s65_zero_leak ? "true" : "false") << ",\n"
       << "    \"main_dist_gain_Full_mean\": " << fmt(mean_of(s65_dg[0])) << ",\n"
       << "    \"main_dist_gain_NoFeedback_mean\": " << fmt(mean_of(s65_dg[2])) << ",\n"
       << "    \"main_dist_gain_NoCross_mean\": " << fmt(mean_of(s65_dg[3])) << ",\n"
       << "    \"main_dist_gain_SimpleBaseline_mean\": " << fmt(mean_of(s65_dg[4])) << ",\n"
       << "    \"main_d_dg_Full_vs_NoFeedback\": " << fmt(s65_d_dg_nf) << ",\n"
       << "    \"main_d_dg_Full_vs_NoCross\": " << fmt(s65_d_dg_nc) << ",\n"
       << "    \"main_d_dg_Full_vs_SimpleBaseline\": " << fmt(s65_d_dg_sb) << ",\n"
       << "    \"main_d_oi_Full_vs_NoFeedback\": " << fmt(s65_d_oi_nf) << ",\n"
       << "    \"main_d_oi_Full_vs_NoCross\": " << fmt(s65_d_oi_nc) << ",\n"
       << "    \"heldout_dist_gain_Full_mean\": " << fmt(mean_of(s65_hdg[0])) << ",\n"
       << "    \"heldout_dist_gain_NoFeedback_mean\": " << fmt(mean_of(s65_hdg[2])) << ",\n"
       << "    \"heldout_dist_gain_NoCross_mean\": " << fmt(mean_of(s65_hdg[3])) << ",\n"
       << "    \"heldout_d_dg_Full_vs_NoFeedback\": " << fmt(s65_hd_dg_nf) << ",\n"
       << "    \"heldout_d_dg_Full_vs_NoCross\": " << fmt(s65_hd_dg_nc) << ",\n"
       << "    \"heldout_d_oi_Full_vs_NoFeedback\": " << fmt(s65_hd_oi_nf) << ",\n"
       << "    \"heldout_d_oi_Full_vs_NoCross\": " << fmt(s65_hd_oi_nc)
       << "\n  }\n}\n";
    write_f("phase0_e9_cohen_d.json", js.str());
  }

  {
    std::ostringstream js;
    js << "{\n  \"phase\": \"0\",\n"
       << "  \"P0_1_domain_id_heldout\": {\"retention_acc\": " << fmt(p01_ho_acc)
       << ", \"interference\": " << fmt(p01_ho_interf) << "},\n"
       << "  \"P0_2_cold_episodic_calibration\": {\"pass_rate\": " << fmt(p02_cal_rate)
       << ", \"cases_passed\": " << p02_ok << ", \"cases_total\": " << p02_cases << "},\n"
       << "  \"P0_4_parametric_only_CL\": {\n"
       << "    \"SelectivePriority\": {\"retention\": " << fmt(mean_of(pcl_sel_ret))
       << ", \"forgetting\": " << fmt(mean_of(pcl_sel_fgt)) << "},\n"
       << "    \"NoReplay\": {\"retention\": " << fmt(mean_of(pcl_nr_ret))
       << ", \"forgetting\": " << fmt(mean_of(pcl_nr_fgt)) << "}\n  }\n}\n";
    write_f("phase0_heldout.json", js.str());
  }

  {
    std::ostringstream js;
    js << "{\n  \"phase\": \"0\",\n  \"cross_interactions\": {\n"
       << "    \"X1_E11_plus_N8\": " << (x1 ? "true" : "false") << ",\n"
       << "    \"X2_E9_plus_N5\": " << (x2 ? "true" : "false") << ",\n"
       << "    \"X3_E9_plus_skill_gate\": " << (x3 ? "true" : "false") << ",\n"
       << "    \"X4_E11_plus_CL65\": " << (x4 ? "true" : "false") << ",\n"
       << "    \"X5_hyp_revision_plus_episodic_evidence\": " << (x5 ? "true" : "false") << ",\n"
       << "    \"X6_CL_plus_structural_transfer\": " << (x6 ? "true" : "false") << "\n  }\n}\n";
    write_f("phase0_cross_interactions.json", js.str());
  }

  {
    const bool all_x = x1 && x2 && x3 && x4 && x5 && x6;
    const bool e9_s65_gate = (s65_d_dg_nc >= 0.8 && s65_d_dg_nf >= 0.8 &&
                              s65_hd_dg_nc >= 0.8 && s65_hd_dg_nf >= 0.8 && s65_zero_leak);
    const bool e9_stress_gate = (d_dg_nc >= 0.8 && d_dg_nf >= 0.8 && ho_d_dg_nc >= 0.8 && e9_zero_leak);
    std::ostringstream js;
    js << "{\n  \"phase\": \"0\",\n  \"elapsed_ms\": " << fmt(elapsed_ms)
       << ",\n  \"p01_domain_heldout_ok\": " << ((p01_ho_acc >= 0.90 && p01_ho_interf <= 0.10) ? "true" : "false")
       << ",\n  \"p02_calibration_ok\": " << (p02_cal_rate >= 0.95 ? "true" : "false")
       << ",\n  \"p03_e9_stage65_cohen_d_gate\": " << (e9_s65_gate ? "true" : "false")
       << ",\n  \"p03_e9_stress44_cohen_d_gate\": " << (e9_stress_gate ? "true" : "false")
       << ",\n  \"all_cross_interactions_ok\": " << (all_x ? "true" : "false") << "\n}\n";
    write_f("phase0_summary.json", js.str());
  }

  std::cout << "Phase 0 validation lab finished in " << fmt(elapsed_ms) << " ms (outputs in "
            << out_dir << ")\n";
  return 0;
}
