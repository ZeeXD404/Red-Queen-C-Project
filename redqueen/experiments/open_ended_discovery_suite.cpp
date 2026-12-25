#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace redqueen;

struct SuiteResult {
  std::string id;
  std::string title;
  int num_seeds = 0;
  int passes = 0;
  double pass_rate = 0.0;
  double mean = 0.0;
  double stddev = 0.0;
  double min_v = 0.0;
  double max_v = 0.0;
  double baseline_mean = 0.0;
  double ablation_mean = 0.0;
  double elapsed_ms = 0.0;
  bool passed = false;
  bool structural_passed = false;
  bool functional_passed = false;
  std::string status = "FAIL";
  std::string notes;
  std::string failures;
};

struct Stats {
  double mean = 0.0;
  double stddev = 0.0;
  double min_v = 0.0;
  double max_v = 0.0;
};

Stats calc_stats(const std::vector<double>& v) {
  Stats s;
  if (v.empty()) return s;
  s.min_v = *std::min_element(v.begin(), v.end());
  s.max_v = *std::max_element(v.begin(), v.end());
  s.mean = std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  double var = 0.0;
  for (double x : v) var += (x - s.mean) * (x - s.mean);
  s.stddev = std::sqrt(var / static_cast<double>(v.size()));
  return s;
}

math::Vector mk_vec(std::initializer_list<double> vals) {
  math::Vector v(vals.size(), 0.0);
  std::size_t i = 0;
  for (double x : vals) v[i++] = x;
  return v;
}

// Test A: Novel Operator Discovery (shifted radial nonlinear + coupled interaction)
// Train / Val / OOD Test split vs 1D polynomial baseline and constant mean baseline.
SuiteResult run_test_a() {
  core::Stopwatch sw;
  constexpr int kSeeds = 5;
  std::vector<double> ood_mse, poly_mse, mean_mse;
  int passes = 0;
  std::size_t total_recs = 0, total_retained = 0, total_prov = 0;
  std::ostringstream fails;

  auto target_fn = [](const math::Vector& x) {
    return 0.55 * x[0] + 1.9 * std::exp(-2.8 * (x[2] - 0.45) * (x[2] - 0.45)) + 0.35 * x[0] * x[1];
  };

  for (int s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 9101ULL + static_cast<std::uint64_t>(s * 37);
    math::DeterministicRng rng(seed);
    reasoning::MathProcessor mp;

    std::vector<math::Vector> x_tr, x_te;
    std::vector<double> y_tr, y_te, x0_tr;
    double y_mean = 0.0;
    for (int i = 0; i < 84; ++i) {
      math::Vector x(3, 0.0);
      for (std::size_t d = 0; d < 3; ++d) x[d] = rng.uniform(-1.5, 1.5);
      const double y = target_fn(x);
      x_tr.push_back(x);
      x0_tr.push_back(x[0]);
      y_tr.push_back(y);
      y_mean += y;
    }
    y_mean /= static_cast<double>(y_tr.size());
    for (int i = 0; i < 50; ++i) {
      math::Vector x(3, 0.0);
      for (std::size_t d = 0; d < 3; ++d) x[d] = rng.uniform(-1.9, 1.9);
      x_te.push_back(x);
      y_te.push_back(target_fn(x));
    }

    const auto hyp = mp.discover_multivariate_law(x_tr, y_tr, seed + 11, 3, 0.05);
    const auto poly = mp.discover_polynomial_law(x0_tr, y_tr, 3, 1e-6);

    double e_hyp = 0.0, e_poly = 0.0, e_mu = 0.0;
    for (std::size_t i = 0; i < x_te.size(); ++i) {
      const double ph = hyp.eval_mv(x_te[i], &mp.macro_library(), &mp.learned_operators());
      const double pp = poly.eval(x_te[i][0]);
      e_hyp += (ph - y_te[i]) * (ph - y_te[i]);
      e_poly += (pp - y_te[i]) * (pp - y_te[i]);
      e_mu += (y_mean - y_te[i]) * (y_mean - y_te[i]);
    }
    e_hyp /= static_cast<double>(x_te.size());
    e_poly /= static_cast<double>(x_te.size());
    e_mu /= static_cast<double>(x_te.size());
    ood_mse.push_back(e_hyp);
    poly_mse.push_back(e_poly);
    mean_mse.push_back(e_mu);

    const auto& recs = mp.discovery_records();
    total_recs += recs.size();
    bool has_prov = false;
    for (const auto& r : recs) {
      if (r.retained) ++total_retained;
      if (r.accepted && !r.construction_history.empty() && r.complexity_cost > 0) has_prov = true;
    }
    if (has_prov) ++total_prov;

    const bool ok = (e_hyp < 0.25) && (e_hyp < e_poly * 0.45) && has_prov;
    if (ok) {
      ++passes;
    } else {
      fails << "[seed=" << seed << " ood=" << e_hyp << " poly=" << e_poly
            << " lops=" << mp.learned_operators().size() << "] ";
    }
  }

  const auto st = calc_stats(ood_mse);
  SuiteResult res;
  res.id = "test_a_novel_operator_discovery";
  res.title = "Test A: Novel Radial+Coupled Operator Discovery (OOD)";
  res.num_seeds = kSeeds;
  res.passes = passes;
  res.pass_rate = static_cast<double>(passes) / kSeeds;
  res.mean = st.mean;
  res.stddev = st.stddev;
  res.min_v = st.min_v;
  res.max_v = st.max_v;
  res.baseline_mean = calc_stats(poly_mse).mean;
  res.ablation_mean = calc_stats(mean_mse).mean;
  res.elapsed_ms = sw.elapsed_ms();
  res.passed = (res.pass_rate >= 0.80);
  res.structural_passed = res.passed;
  res.functional_passed = res.passed;
  res.status = res.passed ? "PASS" : "FAIL";
  std::ostringstream n;
  n << "ood_mse=" << st.mean << " vs poly1D=" << res.baseline_mean
    << " vs const_mean=" << res.ablation_mean
    << ", records=" << total_recs << " (retained=" << total_retained
    << ", prov_seeds=" << total_prov << "/" << kSeeds << ")";
  res.notes = n.str();
  res.failures = fails.str();
  return res;
}

// Test B: Novel Representation Discovery (latent bottleneck growth vs fixed 2D)
SuiteResult run_test_b() {
  core::Stopwatch sw;
  constexpr int kSeeds = 5;
  std::vector<double> adapt_errs, fixed_errs, final_dims;
  int passes = 0;
  std::ostringstream fails;

  for (int s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 9201ULL + static_cast<std::uint64_t>(s * 41);
    math::DeterministicRng rng(seed);

    control::AdaptiveRepConfig acfg;
    acfg.raw_dim = 12;
    acfg.init_dim = 2;
    acfg.min_dim = 2;
    acfg.max_dim = 16;
    acfg.growth_residual_thresh = 0.22;
    acfg.seed = seed;
    control::AdaptiveRepresentation rep_adapt(acfg);

    control::AdaptiveRepConfig fcfg = acfg;
    fcfg.max_dim = 2;
    control::AdaptiveRepresentation rep_fixed(fcfg);

    auto make_sample = [&]() {
      double f[5];
      for (int i = 0; i < 5; ++i) f[i] = rng.normal(0.0, 1.0);
      math::Vector x(12, 0.0);
      x[0] = f[0];
      x[1] = f[1];
      x[2] = f[2];
      x[3] = f[3];
      x[4] = f[4];
      x[5] = std::sin(f[0] * f[1]);
      x[6] = f[2] * f[3] - 0.5 * f[4];
      x[7] = std::tanh(f[0] - f[2] + f[4]);
      x[8] = 0.7 * f[1] + 0.6 * f[3];
      x[9] = std::cos(f[1] + f[4]);
      x[10] = 0.5 * f[0] * f[0] - 0.3 * f[2];
      x[11] = f[3] * std::sin(f[4]);
      return x;
    };

    for (int t = 0; t < 180; ++t) {
      const auto x = make_sample();
      const double td = (t % 30 == 0) ? 0.8 : 0.2;
      rep_adapt.adapt(x, td, 0.05);
      rep_fixed.adapt(x, td, 0.05);
    }

    // Evaluate held-out tail reconstruction error
    double ea = 0.0, ef = 0.0;
    for (int t = 0; t < 40; ++t) {
      const auto x = make_sample();
      ea += rep_adapt.adapt(x, 0.0, 0.0).recon_error;
      ef += rep_fixed.adapt(x, 0.0, 0.0).recon_error;
    }
    ea /= 40.0;
    ef /= 40.0;
    adapt_errs.push_back(ea);
    fixed_errs.push_back(ef);
    final_dims.push_back(static_cast<double>(rep_adapt.active_dim()));

    const bool ok = (rep_adapt.active_dim() > 2) && (ea < ef * 0.80);
    if (ok) {
      ++passes;
    } else {
      fails << "[seed=" << seed << " dim=" << rep_adapt.active_dim()
            << " ea=" << ea << " ef=" << ef << "] ";
    }
  }

  const auto st = calc_stats(adapt_errs);
  SuiteResult res;
  res.id = "test_b_novel_representation_discovery";
  res.title = "Test B: Latent Representation Growth & Reconstruction (OOD)";
  res.num_seeds = kSeeds;
  res.passes = passes;
  res.pass_rate = static_cast<double>(passes) / kSeeds;
  res.mean = st.mean;
  res.stddev = st.stddev;
  res.min_v = st.min_v;
  res.max_v = st.max_v;
  res.baseline_mean = calc_stats(fixed_errs).mean;
  res.ablation_mean = calc_stats(fixed_errs).mean;
  res.elapsed_ms = sw.elapsed_ms();
  res.passed = (res.pass_rate >= 0.80);
  res.structural_passed = res.passed;
  res.functional_passed = res.passed;
  res.status = res.passed ? "PASS" : "FAIL";
  std::ostringstream n;
  n << "recon_adapt=" << st.mean << " vs fixed2D=" << res.baseline_mean
    << ", final_dim=" << calc_stats(final_dims).mean;
  res.notes = n.str();
  res.failures = fails.str();
  return res;
}

// Test C: Novel Control Mechanism Discovery (demand-driven expansion beyond static 6 channels & 6 hubs)
SuiteResult run_test_c() {
  core::Stopwatch sw;
  constexpr int kSeeds = 5;
  std::vector<double> ch_counts, hub_counts, adapt_mse, abl_mse;
  int passes = 0;
  std::ostringstream fails;

  for (int s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 9301ULL + static_cast<std::uint64_t>(s * 43);
    auto run_mode = [&](bool allow_dyn) {
      engine::RedQueenConfig rc;
      rc.obs_dim = 4;
      rc.target_dim = 1;
      rc.seed = seed;
      engine::RedQueenAgent ag(rc);
      math::DeterministicRng rng(seed);
      double tail_mse = 0.0;
      for (int t = 0; t < 160; ++t) {
        engine::DeliberationInput di;
        di.observation = math::Vector(4, 0.0);
        for (std::size_t d = 0; d < 4; ++d) di.observation[d] = rng.uniform(-1.6, 1.6);
        const auto& x = di.observation;
        double y = 0.0;
        if (t < 50) {
          y = 0.9 * std::sin(x[0] * x[1]) + 0.3 * x[2];
        } else if (t < 110) {
          y = 1.6 * std::cos(x[1] - x[3]) - 0.8 * x[0] * x[2];
        } else {
          y = 1.4 * std::tanh(x[0] * x[3]) + 0.9 * std::exp(-2.0 * x[2] * x[2]);
        }
        di.target = math::Vector(1, y);
        di.enable_plasticity = true;
        di.allow_dynamic_channels = allow_dyn;
        di.allow_dynamic_objectives = true;
        di.compute_cost_weight = 0.04;
        const auto dr = ag.deliberate_step(di);
        if (t >= 120) tail_mse += dr.base_cycle.prediction_mse;
      }
      struct Out {
        double mse;
        std::size_t ch;
        std::size_t hubs;
        std::size_t ch_recs;
      };
      std::size_t crecs = 0;
      for (const auto& r : ag.agent_mechanism_records()) {
        if (r.kind == "ControlChannel") ++crecs;
      }
      return Out{tail_mse / 40.0, ag.controller().channel_dim(),
                 ag.cognitive_graph().hub_count(), crecs};
    };

    const auto r_on = run_mode(true);
    const auto r_off = run_mode(false);
    ch_counts.push_back(static_cast<double>(r_on.ch));
    hub_counts.push_back(static_cast<double>(r_on.hubs));
    adapt_mse.push_back(r_on.mse);
    abl_mse.push_back(r_off.mse);

    const bool ok = (r_on.ch > 6) && (r_on.hubs > 6) && (r_on.ch_recs >= 1) &&
                    (r_off.ch == 6) && std::isfinite(r_on.mse);
    if (ok) {
      ++passes;
    } else {
      fails << "[seed=" << seed << " ch=" << r_on.ch << " hubs=" << r_on.hubs
            << " mse=" << r_on.mse << " abl=" << r_off.mse << "] ";
    }
  }

  const auto st = calc_stats(ch_counts);
  SuiteResult res;
  res.id = "test_c_novel_control_mechanism_discovery";
  res.title = "Test C: Demand-Driven Control Channel & Hub Expansion (>6)";
  res.num_seeds = kSeeds;
  res.passes = passes;
  res.pass_rate = static_cast<double>(passes) / kSeeds;
  res.mean = st.mean;
  res.stddev = st.stddev;
  res.min_v = st.min_v;
  res.max_v = st.max_v;
  res.baseline_mean = 6.0;
  const double dyn_mse_mean = calc_stats(adapt_mse).mean;
  res.ablation_mean = calc_stats(abl_mse).mean;
  res.elapsed_ms = sw.elapsed_ms();
  res.structural_passed = (res.pass_rate >= 0.80);
  // Lower tail MSE is better: dynamic channels/hubs must beat static-6 ablation
  res.functional_passed = std::isfinite(dyn_mse_mean) && std::isfinite(res.ablation_mean) &&
                          (dyn_mse_mean < res.ablation_mean);
  res.passed = res.structural_passed && res.functional_passed;
  res.status = res.passed ? "PASS" : (res.structural_passed ? "PARTIAL" : "FAIL");
  std::ostringstream n;
  n << "mean_ch=" << st.mean << " (base=6), mean_hubs=" << calc_stats(hub_counts).mean
    << ", tail_mse_dyn=" << dyn_mse_mean << " vs static6=" << res.ablation_mean
    << ", structural=" << (res.structural_passed ? "PASS" : "FAIL")
    << ", functional_vs_ablation=" << (res.functional_passed ? "PASS" : "FAIL");
  res.notes = n.str();
  res.failures = fails.str();
  return res;
}

// Test D: Novel Objective Discovery (composable weighted objectives + ablation)
SuiteResult run_test_d() {
  core::Stopwatch sw;
  constexpr int kSeeds = 5;
  std::vector<double> on_mse, off_mse, obj_counts, impacted_counts;
  int passes = 0;
  std::ostringstream fails;

  for (int s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 9401ULL + static_cast<std::uint64_t>(s * 47);
    auto run_mode = [&](bool allow_obj) {
      engine::RedQueenConfig rc;
      rc.obs_dim = 4;
      rc.target_dim = 1;
      rc.seed = seed;
      engine::RedQueenAgent ag(rc);
      math::DeterministicRng rng(seed);
      double mse_sum = 0.0;
      for (int t = 0; t < 150; ++t) {
        engine::DeliberationInput di;
        di.observation = math::Vector(4, 0.0);
        for (std::size_t d = 0; d < 4; ++d) di.observation[d] = rng.uniform(-1.5, 1.5);
        const auto& x = di.observation;
        double y = (t < 50) ? (0.8 * x[0] - 0.4 * x[1])
                            : (t < 100) ? (1.4 * std::sin(x[1] * x[2]) + 0.5 * x[3])
                                        : (1.2 * std::cos(x[0] + x[3]) - 0.7 * x[1] * x[1]);
        di.target = math::Vector(1, y);
        di.enable_plasticity = true;
        di.allow_dynamic_objectives = allow_obj;
        di.allow_dynamic_channels = true;
        di.compute_cost_weight = 0.05;
        const auto dr = ag.deliberate_step(di);
        if (t >= 55) mse_sum += dr.base_cycle.prediction_mse;
      }
      std::size_t imp = 0;
      for (const auto& o : ag.dynamic_objectives()) {
        const double wsum = o.w_residual + o.w_info_gain + o.w_causal_unc +
                            o.w_stagnation + o.w_rep_failure + o.w_contradiction;
        if (wsum > 0.0 && o.action_impact_count > 0) ++imp;
      }
      struct Out { double mse; std::size_t objs; std::size_t imp; };
      return Out{mse_sum / 95.0, ag.dynamic_objectives().size(), imp};
    };

    const auto r_on = run_mode(true);
    const auto r_off = run_mode(false);
    on_mse.push_back(r_on.mse);
    off_mse.push_back(r_off.mse);
    obj_counts.push_back(static_cast<double>(r_on.objs));
    impacted_counts.push_back(static_cast<double>(r_on.imp));

    const bool ok = (r_on.objs >= 1) && (r_on.imp >= 1) && (r_off.objs == 0) &&
                    std::isfinite(r_on.mse);
    if (ok) {
      ++passes;
    } else {
      fails << "[seed=" << seed << " objs=" << r_on.objs << " imp=" << r_on.imp
            << " on=" << r_on.mse << " off=" << r_off.mse << "] ";
    }
  }

  const auto st = calc_stats(on_mse);
  SuiteResult res;
  res.id = "test_d_novel_objective_discovery";
  res.title = "Test D: Composable Dynamic Objective Synthesis & Ablation";
  res.num_seeds = kSeeds;
  res.passes = passes;
  res.pass_rate = static_cast<double>(passes) / kSeeds;
  res.mean = st.mean;
  res.stddev = st.stddev;
  res.min_v = st.min_v;
  res.max_v = st.max_v;
  res.baseline_mean = calc_stats(off_mse).mean;
  res.ablation_mean = calc_stats(off_mse).mean;
  res.elapsed_ms = sw.elapsed_ms();
  res.structural_passed = (res.pass_rate >= 0.80);
  // Lower post-shift MSE is better: dynamic objectives must beat off ablation
  res.functional_passed = std::isfinite(st.mean) && std::isfinite(res.ablation_mean) &&
                          (st.mean < res.ablation_mean);
  res.passed = res.structural_passed && res.functional_passed;
  res.status = res.passed ? "PASS" : (res.structural_passed ? "PARTIAL" : "FAIL");
  std::ostringstream n;
  n << "post_shift_mse_on=" << st.mean << " vs off_abl=" << res.ablation_mean
    << ", mean_objs=" << calc_stats(obj_counts).mean
    << ", mean_impacted=" << calc_stats(impacted_counts).mean
    << ", structural=" << (res.structural_passed ? "PASS" : "FAIL")
    << ", functional_vs_ablation=" << (res.functional_passed ? "PASS" : "FAIL");
  res.notes = n.str();
  res.failures = fails.str();
  return res;
}

// Test E: Composite Unseen Problem (non-stationary dynamics + aliasing + barrier detour)
SuiteResult run_test_e() {
  core::Stopwatch sw;
  constexpr int kSeeds = 5;
  std::vector<double> rq_rets, ns_rets, gr_rets;
  int passes = 0;
  std::ostringstream fails;

  struct CorridorEnv {
    double gap_y = 0.0;
    bool haz_at(double x, double y) const {
      return (x > -0.22 && x < 0.22) && (std::abs(y - gap_y) > 0.42) && (std::abs(y) < 1.65);
    }
    void step(double& x, double& y, double& vx, double& vy, double ax, double ay, double dt,
              int t, double& rew, bool& haz) const {
      // Non-stationary gentle drift flips halfway through episode
      const double drift = (t < 25) ? 0.06 : -0.06;
      vx = std::clamp(0.75 * vx + (ax + drift) * 0.40, -0.60, 0.60);
      vy = std::clamp(0.75 * vy + ay * 0.40, -0.60, 0.60);
      const double nx = std::clamp(x + vx * dt, -1.8, 1.8);
      const double ny = std::clamp(y + vy * dt, -1.8, 1.8);
      haz = haz_at(nx, ny);
      if (haz) {
        vx *= -0.15;
        vy *= -0.15;
      } else {
        x = nx;
        y = ny;
      }
      const double dist = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
      rew = -0.35 * dist - (haz ? 6.0 : 0.0);
    }
  };

  for (int s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 9501ULL + static_cast<std::uint64_t>(s * 53);
    CorridorEnv env;
    env.gap_y = (s % 2 == 0) ? 0.85 : -0.85;

    auto run_ep = [&](int mode) {
      engine::RedQueenConfig rc;
      rc.obs_dim = 4;
      rc.action_dim = 2;
      rc.target_dim = 4;
      rc.seed = seed;
      engine::RedQueenAgent ag(rc);
      math::DeterministicRng rng(seed + 7);
      const double dt = 0.30;

      // Offline exploration transitions covering the workspace and safe corridor
      for (int ep = 0; ep < 32; ++ep) {
        double x = (ep < 16) ? rng.uniform(-1.3, 1.3) : rng.uniform(-0.9, 0.9);
        double y = (ep < 16) ? rng.uniform(-1.4, 1.4) : (env.gap_y + rng.uniform(-0.35, 0.35));
        double vx = 0.0, vy = 0.0;
        const math::Vector init_obs = mk_vec({x, y, vx, vy});
        std::vector<math::Vector> acts, obs_seq;
        std::vector<double> rews;
        for (int t = 0; t < 16; ++t) {
          const double ax = rng.uniform(-1.0, 1.0);
          const double ay = rng.uniform(-1.0, 1.0);
          double rw = 0.0; bool hz = false;
          env.step(x, y, vx, vy, ax, ay, dt, t, rw, hz);
          const math::Vector nxt = mk_vec({x, y, vx, vy});
          const math::Vector act = mk_vec({ax, ay});
          acts.push_back(act);
          obs_seq.push_back(nxt);
          rews.push_back(rw);
        }
        ag.world_model().learn_trajectory(init_obs, acts, obs_seq, rews, dt, 0.015);
      }

      double x = -1.1, y = 0.0, vx = 0.0, vy = 0.0, total = 0.0, prev_r = 0.0;
      math::Vector prev_a;
      const math::Vector goal = mk_vec({1.2, 0.0, 0.0, 0.0});
      ag.reset_temporal_state();
      ag.reset_subgoal_state();
      for (int t = 0; t < 50; ++t) {
        double ax = 0.0, ay = 0.0;
        if (mode == 2) {
          ax = std::clamp((1.2 - x) * 2.0, -1.0, 1.0);
          ay = std::clamp((0.0 - y) * 2.0, -1.0, 1.0);
        } else {
          engine::DeliberationInput di;
          di.observation = mk_vec({x, y, vx, vy});
          di.goal_obs = goal;
          di.prev_action = prev_a;
          di.prev_reward = prev_r;
          di.dt = dt;
          di.enable_plasticity = false;
          di.allow_autonomous_subgoals = (mode == 0);
          const auto dr = ag.deliberate_step(di);
          if (dr.planned_action.size() >= 2) { ax = dr.planned_action[0]; ay = dr.planned_action[1]; }
        }
        prev_a = mk_vec({ax, ay});
        bool hz = false;
        env.step(x, y, vx, vy, ax, ay, dt, t, prev_r, hz);
        total += prev_r;
      }
      const double dist = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
      struct Out { double ret; double dist; };
      return Out{total, dist};
    };

    const auto r_rq = run_ep(0);
    const auto r_ns = run_ep(1);
    const auto r_gr = run_ep(2);
    rq_rets.push_back(r_rq.ret);
    ns_rets.push_back(r_ns.ret);
    gr_rets.push_back(r_gr.ret);
    const bool ok = (r_rq.ret > r_gr.ret + 5.0) && (r_rq.dist < 1.15);
    if (ok) {
      ++passes;
    } else {
      fails << "[seed=" << seed << " rq=" << r_rq.ret << "(d=" << r_rq.dist
            << ") gr=" << r_gr.ret << " ns=" << r_ns.ret << "] ";
    }
  }

  const auto st = calc_stats(rq_rets);
  SuiteResult res;
  res.id = "test_e_composite_unseen_problem";
  res.title = "Test E: Composite Unseen Non-Stationary Barrier Problem";
  res.num_seeds = kSeeds;
  res.passes = passes;
  res.pass_rate = static_cast<double>(passes) / kSeeds;
  res.mean = st.mean;
  res.stddev = st.stddev;
  res.min_v = st.min_v;
  res.max_v = st.max_v;
  res.baseline_mean = calc_stats(gr_rets).mean;
  res.ablation_mean = calc_stats(ns_rets).mean;
  res.elapsed_ms = sw.elapsed_ms();
  res.passed = (res.pass_rate >= 0.60);
  res.structural_passed = res.passed;
  res.functional_passed = res.passed;
  res.status = res.passed ? "PASS" : "FAIL";
  std::ostringstream n;
  n << "rq_ret=" << st.mean << " vs greedy=" << res.baseline_mean
    << " vs no_sub_abl=" << res.ablation_mean;
  res.notes = n.str();
  res.failures = fails.str();
  return res;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\' || c == '"') { out.push_back('\\'); out.push_back(c); }
    else if (c == '\n') out += "\\n";
    else out.push_back(c);
  }
  return out;
}

}  // namespace

int main() {
  core::Stopwatch total_sw;
  std::vector<SuiteResult> results;
  results.push_back(run_test_a());
  results.push_back(run_test_b());
  results.push_back(run_test_c());
  results.push_back(run_test_d());
  results.push_back(run_test_e());

  int passed = 0;
  for (const auto& r : results) {
    if (r.passed) ++passed;
    const std::string tag = r.status.empty() ? (r.passed ? "PASS" : "FAIL") : r.status;
    std::cout << "[" << tag << "] " << r.id
              << " | seeds=" << r.num_seeds
              << " | pass_rate=" << r.pass_rate
              << " | mean=" << r.mean << " +- " << r.stddev
              << " [" << r.min_v << ", " << r.max_v << "]"
              << " | base=" << r.baseline_mean
              << " | abl=" << r.ablation_mean
              << " | ms=" << r.elapsed_ms << "\n";
    std::cout << "       " << r.notes << "\n";
    if (!r.failures.empty()) std::cout << "       failures: " << r.failures << "\n";
  }

  const auto fp = core::ExperimentFingerprint::capture(
      "open_ended_discovery_suite",
      "Phase 6 Tests A-E: novel operator, latent rep growth, dynamic channels/hubs >6, composable objectives, composite unseen problem",
      "A:9101+s*37(5s), B:9201+s*41(5s), C:9301+s*43(5s), D:9401+s*47(5s), E:9501+s*53(5s)",
      {9101ULL, 9201ULL, 9301ULL, 9401ULL, 9501ULL});
  std::cout << "[FINGERPRINT] source=" << fp.source_hash
            << ", bin=" << fp.binary_hash
            << ", fp_contract=" << fp.fp_contract
            << ", flags=" << fp.compiler_flags << "\n";

  const auto mem = core::MemoryTracker::instance().snapshot();
  const double total_ms = total_sw.elapsed_ms();
  std::cout << "[OPEN-ENDED DISCOVERY SUITE SUMMARY] Passed=" << passed << "/" << results.size()
            << ", TotalComputeMs=" << total_ms
            << ", PeakTrackedKB=" << (static_cast<double>(mem.tracked_peak_bytes) / 1024.0)
            << ", Scope=" << core::MemoryTracker::tracking_scope()
            << ", VmRSS_KB=" << mem.os_vm_rss_kb
            << ", tracked_live_bytes=" << mem.tracked_live_bytes << "\n";

  std::filesystem::create_directories("logs");
  std::ofstream jf("logs/open_ended_discovery_suite.json");
  if (jf) {
    jf << "{\n" << fp.to_json("  ") << ",\n";
    jf << "  \"passed\": " << passed << ",\n";
    jf << "  \"total\": " << results.size() << ",\n";
    jf << "  \"total_compute_ms\": " << std::setprecision(10) << total_ms << ",\n";
    jf << "  \"tracking_scope\": \"" << core::MemoryTracker::tracking_scope() << "\",\n";
    jf << "  \"excludes_stl_heap\": true,\n";
    jf << "  \"peak_tracked_bytes\": " << mem.tracked_peak_bytes << ",\n";
    jf << "  \"vm_rss_kb\": " << mem.os_vm_rss_kb << ",\n";
    jf << "  \"live_bytes\": " << mem.tracked_live_bytes << ",\n";
    jf << "  \"tests\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
      const auto& r = results[i];
      const std::string tag = r.status.empty() ? (r.passed ? "PASS" : "FAIL") : r.status;
      jf << "    {\"id\":\"" << r.id << "\",\"title\":\"" << json_escape(r.title)
         << "\",\"num_seeds\":" << r.num_seeds << ",\"passes\":" << r.passes
         << ",\"pass_rate\":" << r.pass_rate << ",\"mean\":" << r.mean
         << ",\"stddev\":" << r.stddev << ",\"min\":" << r.min_v << ",\"max\":" << r.max_v
         << ",\"baseline_mean\":" << r.baseline_mean << ",\"ablation_mean\":" << r.ablation_mean
         << ",\"elapsed_ms\":" << r.elapsed_ms
         << ",\"passed\":" << (r.passed ? "true" : "false")
         << ",\"status\":\"" << tag << "\""
         << ",\"structural_passed\":" << (r.structural_passed ? "true" : "false")
         << ",\"functional_passed\":" << (r.functional_passed ? "true" : "false")
         << ",\"notes\":\"" << json_escape(r.notes)
         << "\",\"failures\":\"" << json_escape(r.failures) << "\"}"
         << (i + 1 < results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";
  }

  return (passed == static_cast<int>(results.size()) && mem.tracked_live_bytes == 0) ? 0 : 1;
}
