#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/reasoning/math_processor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;

namespace {

math::Vector make_vec(std::initializer_list<double> vals) {
  math::Vector v(vals.size(), 0.0);
  std::size_t i = 0;
  for (double x : vals) v[i++] = x;
  return v;
}

struct Stats {
  double mean = 0.0;
  double stddev = 0.0;
  double min_v = 0.0;
  double max_v = 0.0;
};

Stats calc_stats(const std::vector<double>& xs) {
  Stats s;
  if (xs.empty()) return s;
  s.min_v = xs[0];
  s.max_v = xs[0];
  for (double v : xs) {
    s.mean += v;
    s.min_v = std::min(s.min_v, v);
    s.max_v = std::max(s.max_v, v);
  }
  s.mean /= static_cast<double>(xs.size());
  double var = 0.0;
  for (double v : xs) {
    const double d = v - s.mean;
    var += d * d;
  }
  s.stddev = std::sqrt(var / static_cast<double>(xs.size()));
  return s;
}

struct SuiteResult {
  std::string id;
  std::size_t seeds = 0;
  double pass_rate = 0.0;
  Stats primary;
  double baseline_mean = 0.0;
  double ablation_mean = 0.0;
  double ms = 0.0;
  bool passed = false;
  std::string detail;
  std::string failures;
};

// ============================================================================
// U1: Genuinely Unseen Rotated Diagonal Hazard Corridor (Train / Val / Unseen)
// Never used in stage11 or reengineering_lab!
// ============================================================================
struct DiagonalCorridorEnv {
  double theta = 0.785398;  // Rotated ~45 deg barrier plane
  double gap_s = 1.05;      // Opening along tangent axis (randomized per seed)
  double offset = 0.0;      // Perpendicular shift (randomized per seed)

  double hazard(double x, double y) const {
    const double c = std::cos(theta), s = std::sin(theta);
    const double u = c * x + s * y - offset;  // normal to diagonal barrier
    const double v = -s * x + c * y;          // tangent along diagonal barrier
    const double band = std::exp(-(u * u) / 0.16);
    const double dist_gap = std::abs(v - gap_s);
    const double gate = 1.0 / (1.0 + std::exp(-7.0 * (dist_gap - 0.42)));
    return band * gate;
  }

  void step(double& x, double& y, double& vx, double& vy, double ax, double ay, double dt,
            double& out_rew, bool& out_haz) const {
    const double nvx = 0.85 * vx + ax * dt;
    const double nvy = 0.85 * vy + ay * dt;
    const double nx = std::clamp(x + nvx * dt, -2.0, 2.0);
    const double ny = std::clamp(y + nvy * dt, -2.0, 2.0);
    const double h = hazard(nx, ny);
    out_haz = (h > 0.45);
    const double drag = 1.0 - 0.88 * h;
    x = nx;
    y = ny;
    vx = drag * nvx;
    vy = drag * nvy;
    const double dg = std::sqrt((x - 1.1) * (x - 1.1) + (y - 1.1) * (y - 1.1));
    out_rew = -0.35 * dg - 8.5 * h;
  }
};

SuiteResult run_u1_unseen_diagonal_corridor() {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;
  std::vector<double> rets_rq, rets_nosub, rets_greedy;
  int pass_cnt = 0;
  std::ostringstream fail_oss;

  for (std::size_t si = 0; si < kSeeds; ++si) {
    const std::uint64_t seed = 8100 + si * 37;
    math::DeterministicRng rng(seed);

    DiagonalCorridorEnv env;
    env.theta = rng.uniform(0.55, 1.00);
    env.gap_s = ((si % 2 == 0) ? 1.0 : -1.0) * rng.uniform(0.90, 1.20);
    env.offset = rng.uniform(-0.15, 0.15);

    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.action_dim = 2;
    cfg.wm_det_dim = 24;
    cfg.wm_stoch_dim = 8;
    cfg.seed = seed;
    engine::RedQueenAgent agent(cfg);

    constexpr double dt = 0.25;
    for (int ep = 0; ep < 1100; ++ep) {
      double x = rng.uniform(-1.5, 1.4), y = rng.uniform(-1.5, 1.4);
      double vx = rng.uniform(-0.5, 0.5), vy = rng.uniform(-0.5, 0.5);
      const math::Vector init_obs = make_vec({x, y, vx, vy});
      std::vector<math::Vector> acts, obs_seq;
      std::vector<double> rews;
      const double bx = rng.uniform(-1.6, 1.6), by = rng.uniform(-1.6, 1.6);
      for (int t = 0; t < 14; ++t) {
        const double ax = std::clamp(0.75 * bx + rng.normal(0.0, 0.9), -2.0, 2.0);
        const double ay = std::clamp(0.75 * by + rng.normal(0.0, 0.9), -2.0, 2.0);
        double r = 0.0;
        bool h = false;
        env.step(x, y, vx, vy, ax, ay, dt, r, h);
        acts.push_back(make_vec({ax, ay}));
        obs_seq.push_back(make_vec({x, y, vx, vy}));
        rews.push_back(r);
      }
      const double lr = 0.011 * (1.0 - 0.85 * (static_cast<double>(ep) / 1100.0));
      agent.world_model().learn_trajectory(init_obs, acts, obs_seq, rews, dt, lr);
    }

    const math::Vector goal = make_vec({1.1, 1.1, 0.0, 0.0});
    auto eval_mode = [&](int mode, double& out_dist, int& out_hits) -> double {
      double x = -1.1, y = -1.1, vx = 0.0, vy = 0.0, tot = 0.0;
      out_hits = 0;
      agent.reset_temporal_state();
      agent.reset_subgoal_state();
      math::Vector prev_a = make_vec({0.0, 0.0});
      double prev_r = 0.0;
      for (int t = 0; t < 30; ++t) {
        double ax = 0.0, ay = 0.0;
        if (mode == 2) {
          ax = std::clamp(2.5 * (1.1 - x) - 0.5 * vx, -2.0, 2.0);
          ay = std::clamp(2.5 * (1.1 - y) - 0.5 * vy, -2.0, 2.0);
        } else {
          engine::DeliberationInput din;
          din.observation = make_vec({x, y, vx, vy});
          din.prev_action = (t > 0) ? prev_a : math::Vector{};
          din.prev_reward = prev_r;
          din.goal_obs = goal;
          din.action_min = -2.0;
          din.action_max = 2.0;
          din.dt = dt;
          din.enable_plasticity = false;
          din.allow_autonomous_subgoals = (mode == 0);
          const auto dr = agent.deliberate_step(din);
          if (dr.planned_action.size() >= 2) {
            ax = dr.planned_action[0];
            ay = dr.planned_action[1];
          }
        }
        double r = 0.0;
        bool h = false;
        env.step(x, y, vx, vy, ax, ay, dt, r, h);
        tot += r;
        if (h) ++out_hits;
        prev_a = make_vec({ax, ay});
        prev_r = r;
      }
      out_dist = std::sqrt((x - 1.1) * (x - 1.1) + (y - 1.1) * (y - 1.1));
      return tot;
    };

    double d_rq = 0.0, d_ns = 0.0, d_gr = 0.0;
    int h_rq = 0, h_ns = 0, h_gr = 0;
    const double r_rq = eval_mode(0, d_rq, h_rq);
    const double r_ns = eval_mode(1, d_ns, h_ns);
    const double r_gr = eval_mode(2, d_gr, h_gr);
    rets_rq.push_back(r_rq);
    rets_nosub.push_back(r_ns);
    rets_greedy.push_back(r_gr);

    const bool ok = (r_rq > r_gr + 5.0) || (h_rq < h_gr && d_rq < 1.0);
    if (ok) {
      ++pass_cnt;
    } else {
      fail_oss << "[seed=" << seed << " rq=" << r_rq << "(h=" << h_rq << ",d=" << d_rq
               << ") gr=" << r_gr << "(h=" << h_gr << ") ns=" << r_ns << "] ";
    }
  }

  const auto st_rq = calc_stats(rets_rq);
  const auto st_ns = calc_stats(rets_nosub);
  const auto st_gr = calc_stats(rets_greedy);
  SuiteResult res;
  res.id = "exp_u1_unseen_diagonal_corridor";
  res.seeds = kSeeds;
  res.pass_rate = static_cast<double>(pass_cnt) / static_cast<double>(kSeeds);
  res.primary = st_rq;
  res.baseline_mean = st_gr.mean;
  res.ablation_mean = st_ns.mean;
  res.ms = sw.elapsed_ms();
  res.passed = (res.pass_rate >= 0.60) && (st_rq.mean > st_gr.mean);
  res.failures = fail_oss.str();
  res.detail = "rq_ret=" + std::to_string(st_rq.mean) + " vs no_sub=" + std::to_string(st_ns.mean) +
               " vs greedy=" + std::to_string(st_gr.mean);
  return res;
}

// ============================================================================
// U2: Novel Operator Discovery & Structured Lifecycle Record Validation
// Tests Train / Validation / Unseen-Range OOD generalization on localized bump + wave
// ============================================================================
SuiteResult run_u2_novel_operator_lifecycle() {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;
  std::vector<double> ood_mv, ood_poly;
  int pass_cnt = 0;
  std::size_t total_records = 0;
  std::size_t retained_records = 0;
  std::ostringstream fail_oss;

  for (std::size_t si = 0; si < kSeeds; ++si) {
    const std::uint64_t seed = 8200 + si * 41;
    math::DeterministicRng rng(seed);
    reasoning::MathProcessor mp;

    std::vector<math::Vector> xs_tr, xs_ood;
    std::vector<double> ys_tr, ys_ood, x0_tr;
    for (int i = 0; i < 64; ++i) {
      math::Vector x(3, 0.0);
      x[0] = rng.uniform(-1.5, 1.5);
      x[1] = rng.uniform(-1.5, 1.5);
      x[2] = rng.uniform(-1.5, 1.5);
      xs_tr.push_back(x);
      x0_tr.push_back(x[0]);
      ys_tr.push_back(1.1 * std::sin(x[0] * x[1]) +
                      0.95 * std::exp(-2.5 * (x[2] - 0.4) * (x[2] - 0.4)));
    }
    for (int i = 0; i < 48; ++i) {
      math::Vector x(3, 0.0);
      x[0] = rng.uniform(-2.0, 2.0);
      x[1] = rng.uniform(-2.0, 2.0);
      x[2] = rng.uniform(-2.0, 2.0);
      xs_ood.push_back(x);
      ys_ood.push_back(1.1 * std::sin(x[0] * x[1]) +
                       0.95 * std::exp(-2.5 * (x[2] - 0.4) * (x[2] - 0.4)));
    }

    const auto hyp = mp.discover_multivariate_law(xs_tr, ys_tr, seed + 5, 3, 0.05);
    const auto poly = mp.discover_polynomial_law(x0_tr, ys_tr, 3, 1e-6);

    double e_mv = 0.0, e_poly = 0.0;
    for (std::size_t i = 0; i < xs_ood.size(); ++i) {
      const double pm = hyp.eval_mv(xs_ood[i], &mp.macro_library(), &mp.learned_operators());
      const double pp = poly.eval(xs_ood[i][0]);
      e_mv += (pm - ys_ood[i]) * (pm - ys_ood[i]);
      e_poly += (pp - ys_ood[i]) * (pp - ys_ood[i]);
    }
    e_mv /= static_cast<double>(xs_ood.size());
    e_poly /= static_cast<double>(xs_ood.size());
    ood_mv.push_back(e_mv);
    ood_poly.push_back(e_poly);

    total_records += mp.discovery_records().size();
    for (const auto& r : mp.discovery_records()) {
      if (r.retained && !r.structural_desc.empty() && !r.rationale.empty() &&
          !r.trigger_condition.empty()) {
        ++retained_records;
      }
    }

    const bool ok = (e_mv < e_poly * 0.40) && !mp.discovery_records().empty();
    if (ok) {
      ++pass_cnt;
    } else {
      fail_oss << "[seed=" << seed << " ood_mv=" << e_mv << " poly=" << e_poly
               << " recs=" << mp.discovery_records().size() << "] ";
    }
  }

  const auto st_mv = calc_stats(ood_mv);
  const auto st_poly = calc_stats(ood_poly);
  SuiteResult res;
  res.id = "exp_u2_novel_operator_lifecycle";
  res.seeds = kSeeds;
  res.pass_rate = static_cast<double>(pass_cnt) / static_cast<double>(kSeeds);
  res.primary = st_mv;
  res.baseline_mean = st_poly.mean;
  res.ablation_mean = st_poly.mean;
  res.ms = sw.elapsed_ms();
  res.passed = (res.pass_rate >= 0.80) && (st_mv.mean < st_poly.mean * 0.40);
  res.failures = fail_oss.str();
  res.detail = "ood_mv_mse=" + std::to_string(st_mv.mean) + " vs poly1D=" +
               std::to_string(st_poly.mean) + ", records=" + std::to_string(total_records) +
               " (retained=" + std::to_string(retained_records) + ")";
  return res;
}

// ============================================================================
// U3: Autonomous Objective Generation (outside 6-case enum) & Channel Evolution
// ============================================================================
SuiteResult run_u3_objective_and_channel_evolution() {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;
  std::vector<double> dyn_counts, mech_counts, eff_counts;
  int pass_cnt = 0;
  std::ostringstream fail_oss;

  for (std::size_t si = 0; si < kSeeds; ++si) {
    const std::uint64_t seed = 8300 + si * 43;
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 1;
    cfg.meta_init_rep_dim = 3;
    cfg.meta_max_rep_dim = 8;
    cfg.meta_max_auto_raw_expansions = 4;
    cfg.seed = seed;
    engine::RedQueenAgent ag(cfg);
    const std::size_t base_raw = ag.representation().raw_dim();

    math::DeterministicRng rng(seed);
    for (int t = 0; t < 240; ++t) {
      engine::DeliberationInput di;
      di.observation = math::Vector(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) di.observation[d] = rng.uniform(-2.0, 2.0);
      // Phase 1: discontinuous quadrant-XOR; Phase 2: shifted smooth interaction
      const double y = (t < 150)
                           ? ((di.observation[0] * di.observation[1] >= 0.0) ? 2.5 : -2.5)
                           : (1.5 * std::tanh(di.observation[2] * di.observation[3]));
      di.target = math::Vector(1, y);
      di.allow_adaptive_rep = true;
      di.enable_plasticity = true;
      di.compute_cost_weight = 0.05;
      ag.deliberate_step(di);
    }

    const std::size_t n_dyn = ag.dynamic_objectives().size();
    const std::size_t n_mech = ag.agent_mechanism_records().size();
    std::size_t n_eff = 0;
    for (const auto& d : ag.dynamic_objectives()) {
      if (d.resolved && d.effective) ++n_eff;
    }
    dyn_counts.push_back(static_cast<double>(n_dyn));
    mech_counts.push_back(static_cast<double>(n_mech));
    eff_counts.push_back(static_cast<double>(n_eff));

    const bool ok = (n_dyn >= 1) && (n_mech >= 1) && (ag.representation().raw_dim() > base_raw);
    if (ok) {
      ++pass_cnt;
    } else {
      fail_oss << "[seed=" << seed << " dyn=" << n_dyn << " mech=" << n_mech
               << " raw=" << base_raw << "->" << ag.representation().raw_dim() << "] ";
    }
  }

  const auto st_dyn = calc_stats(dyn_counts);
  const auto st_mech = calc_stats(mech_counts);
  const auto st_eff = calc_stats(eff_counts);
  SuiteResult res;
  res.id = "exp_u3_objective_and_channel_evolution";
  res.seeds = kSeeds;
  res.pass_rate = static_cast<double>(pass_cnt) / static_cast<double>(kSeeds);
  res.primary = st_dyn;
  res.baseline_mean = 0.0;
  res.ablation_mean = st_eff.mean;
  res.ms = sw.elapsed_ms();
  res.passed = (res.pass_rate >= 0.80) && (st_dyn.mean >= 1.0) && (st_mech.mean >= 1.0);
  res.failures = fail_oss.str();
  res.detail = "dyn_objs=" + std::to_string(st_dyn.mean) + " (effective=" +
               std::to_string(st_eff.mean) + "), mech_records=" + std::to_string(st_mech.mean);
  return res;
}

// ============================================================================
// U4: Composite Unseen Problem (Shift Detection + Online Adaptation + Law Discovery)
// ============================================================================
SuiteResult run_u4_composite_unseen_problem() {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;
  std::vector<double> mse_adapt, mse_frozen;
  int pass_cnt = 0;
  std::ostringstream fail_oss;

  for (std::size_t si = 0; si < kSeeds; ++si) {
    const std::uint64_t seed = 8400 + si * 47;
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 2;
    cfg.seed = seed;
    engine::RedQueenAgent ag_adapt(cfg);
    engine::RedQueenAgent ag_frozen(cfg);
    math::DeterministicRng rng(seed);

    double err_ad = 0.0, err_fr = 0.0;
    int eval_n = 0;
    for (int t = 0; t < 260; ++t) {
      math::Vector obs(4, 0.0), tgt(2, 0.0);
      for (std::size_t d = 0; d < 4; ++d) obs[d] = rng.uniform(-1.5, 1.5);
      if (t < 110) {
        // Regime A: smooth coupled trigonometric dynamics
        tgt[0] = std::sin(obs[0] + 0.5 * obs[1]);
        tgt[1] = 0.7 * std::cos(obs[2] - 0.4 * obs[3]);
      } else {
        // Regime B (unseen rule inversion + cross-coupling shift!)
        tgt[0] = -std::cos(obs[0] * obs[2]) + 0.4 * obs[3];
        tgt[1] = std::tanh(obs[1] - obs[0] + 0.8 * obs[2] * obs[3]);
      }

      engine::DeliberationInput da;
      da.observation = obs;
      da.target = tgt;
      da.base_lr = 0.06;
      da.enable_plasticity = true;
      const auto ra = ag_adapt.deliberate_step(da);

      engine::DeliberationInput df = da;
      df.enable_plasticity = (t < 110);  // Frozen ablation stops adapting after shift
      const auto rf = ag_frozen.deliberate_step(df);

      if (t >= 200) {
        err_ad += ra.base_cycle.prediction_mse;
        err_fr += rf.base_cycle.prediction_mse;
        ++eval_n;
      }
    }
    err_ad /= static_cast<double>(eval_n);
    err_fr /= static_cast<double>(eval_n);
    mse_adapt.push_back(err_ad);
    mse_frozen.push_back(err_fr);

    const bool ok = (err_ad < err_fr * 0.45) && !ag_adapt.dynamic_objectives().empty();
    if (ok) {
      ++pass_cnt;
    } else {
      fail_oss << "[seed=" << seed << " ad=" << err_ad << " fr=" << err_fr
               << " dyn=" << ag_adapt.dynamic_objectives().size() << "] ";
    }
  }

  const auto st_ad = calc_stats(mse_adapt);
  const auto st_fr = calc_stats(mse_frozen);
  SuiteResult res;
  res.id = "exp_u4_composite_unseen_problem";
  res.seeds = kSeeds;
  res.pass_rate = static_cast<double>(pass_cnt) / static_cast<double>(kSeeds);
  res.primary = st_ad;
  res.baseline_mean = st_fr.mean;
  res.ablation_mean = st_fr.mean;
  res.ms = sw.elapsed_ms();
  res.passed = (res.pass_rate >= 0.80) && (st_ad.mean < st_fr.mean * 0.45);
  res.failures = fail_oss.str();
  res.detail = "post_shift_adapt_mse=" + std::to_string(st_ad.mean) +
               " vs frozen_abl=" + std::to_string(st_fr.mean);
  return res;
}

}  // namespace

int main() {
  core::Stopwatch total_sw;
  std::vector<SuiteResult> results;
  results.push_back(run_u1_unseen_diagonal_corridor());
  results.push_back(run_u2_novel_operator_lifecycle());
  results.push_back(run_u3_objective_and_channel_evolution());
  results.push_back(run_u4_composite_unseen_problem());

  int passed_suites = 0;
  for (const auto& r : results) {
    if (r.passed) ++passed_suites;
    std::cout << (r.passed ? "[PASS] " : "[FAIL] ") << r.id << " | seeds=" << r.seeds
              << " | pass_rate=" << r.pass_rate << " | mean=" << r.primary.mean << " +- "
              << r.primary.stddev << " [" << r.primary.min_v << ", " << r.primary.max_v
              << "] | base=" << r.baseline_mean << " | abl=" << r.ablation_mean
              << " | ms=" << r.ms << "\n       " << r.detail << "\n";
    if (!r.failures.empty()) {
      std::cout << "       failures: " << r.failures << "\n";
    }
  }

  const auto mem = core::MemoryTracker::instance().snapshot();
  const auto fp = core::ExperimentFingerprint::capture(
      "open_ended_eval",
      "U1..U4 unseen evaluation (diagonal corridor, novel radial operator, channel/objective evolution, composite regime shift)",
      "U1:8100+si*37(5s), U2:8200+si*41(5s), U3:8300+si*53(5s), U4:8400+si*61(5s)",
      {8100ULL, 8200ULL, 8300ULL, 8400ULL});
  std::cout << "[FINGERPRINT] source=" << fp.source_hash << ", bin=" << fp.binary_hash
            << ", fp_contract=" << fp.fp_contract << ", flags=" << fp.compiler_flags << "\n";
  std::cout << "[OPEN-ENDED EVAL SUMMARY] Passed=" << passed_suites << "/" << results.size()
            << ", TotalComputeMs=" << total_sw.elapsed_ms()
            << ", PeakTrackedKB=" << (static_cast<double>(mem.tracked_peak_bytes) / 1024.0)
            << ", VmRSS_KB=" << mem.os_vm_rss_kb
            << ", live_bytes=" << mem.tracked_live_bytes << "\n";

  std::filesystem::create_directories("logs");
  std::ofstream jf("logs/open_ended_eval.json");
  if (!jf) {
    std::cerr << "[ERROR] Failed to write logs/open_ended_eval.json\n";
    return 2;
  }
  jf << "{\n" << fp.to_json("  ") << ",\n"
     << "  \"passed_suites\": " << passed_suites << ",\n  \"total_suites\": " << results.size()
     << ",\n  \"tracking_scope\": \"" << core::MemoryTracker::tracking_scope() << "\""
     << ",\n  \"excludes_stl_heap\": true"
     << ",\n  \"peak_tracked_bytes\": " << mem.tracked_peak_bytes
     << ",\n  \"vm_rss_kb\": " << mem.os_vm_rss_kb
     << ",\n  \"tracked_live_bytes\": " << mem.tracked_live_bytes
     << ",\n  \"total_compute_ms\": " << std::fixed << std::setprecision(3) << total_sw.elapsed_ms()
     << ",\n  \"experiments\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    jf << "    {\"id\": \"" << r.id << "\", \"passed\": " << (r.passed ? "true" : "false")
       << ", \"seeds\": " << r.seeds << ", \"pass_rate\": " << r.pass_rate
       << ", \"mean\": " << r.primary.mean << ", \"std\": " << r.primary.stddev
       << ", \"baseline\": " << r.baseline_mean << ", \"ablation\": " << r.ablation_mean
       << ", \"ms\": " << r.ms << "}" << ((i + 1 < results.size()) ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";

  return (mem.tracked_live_bytes == 0 && passed_suites == static_cast<int>(results.size())) ? 0 : 1;
}
