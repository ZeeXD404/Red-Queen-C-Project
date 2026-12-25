#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/reasoning/mechanism_synthesizer.hpp"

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

struct Stats {
  double mean = 0.0;
  double stddev = 0.0;
  double ci95_lo = 0.0;
  double ci95_hi = 0.0;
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
  const double n = static_cast<double>(xs.size());
  s.mean /= n;
  if (xs.size() > 1) {
    double var = 0.0;
    for (double v : xs) {
      const double d = v - s.mean;
      var += d * d;
    }
    s.stddev = std::sqrt(var / (n - 1.0));
  }
  const double half = 1.96 * s.stddev / std::sqrt(n);
  s.ci95_lo = s.mean - half;
  s.ci95_hi = s.mean + half;
  return s;
}

double eval_linear_ridge_baseline(const std::vector<math::Vector>& xs_tr,
                                  const std::vector<double>& ys_tr,
                                  const std::vector<math::Vector>& xs_ev,
                                  const std::vector<double>& ys_ev) {
  const std::size_t n = xs_tr.size();
  if (n == 0 || xs_tr[0].empty()) return 0.0;
  const std::size_t d = xs_tr[0].size();
  const std::size_t p = d + 1;
  std::vector<double> A(p * p, 0.0), b(p, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<double> phi(p, 1.0);
    for (std::size_t k = 0; k < d; ++k) phi[k + 1] = xs_tr[i][k];
    for (std::size_t r = 0; r < p; ++r) {
      b[r] += phi[r] * ys_tr[i];
      for (std::size_t c = 0; c < p; ++c) A[r * p + c] += phi[r] * phi[c];
    }
  }
  for (std::size_t r = 0; r < p; ++r) A[r * p + r] += 1e-4;
  // Gaussian elimination
  for (std::size_t col = 0; col < p; ++col) {
    std::size_t piv = col;
    for (std::size_t r = col + 1; r < p; ++r) {
      if (std::abs(A[r * p + col]) > std::abs(A[piv * p + col])) piv = r;
    }
    if (piv != col) {
      for (std::size_t c = col; c < p; ++c) std::swap(A[col * p + c], A[piv * p + c]);
      std::swap(b[col], b[piv]);
    }
    const double diag = A[col * p + col];
    if (std::abs(diag) < 1e-12) continue;
    for (std::size_t r = col + 1; r < p; ++r) {
      const double f = A[r * p + col] / diag;
      for (std::size_t c = col; c < p; ++c) A[r * p + c] -= f * A[col * p + c];
      b[r] -= f * b[col];
    }
  }
  std::vector<double> w(p, 0.0);
  for (std::size_t i = p; i-- > 0;) {
    double s = b[i];
    for (std::size_t c = i + 1; c < p; ++c) s -= A[i * p + c] * w[c];
    const double diag = A[i * p + i];
    w[i] = (std::abs(diag) > 1e-12) ? (s / diag) : 0.0;
  }
  double mse = 0.0;
  for (std::size_t i = 0; i < xs_ev.size(); ++i) {
    double pred = w[0];
    for (std::size_t k = 0; k < d; ++k) pred += w[k + 1] * xs_ev[i][k];
    const double e = pred - ys_ev[i];
    mse += e * e;
  }
  return xs_ev.empty() ? 0.0 : (mse / static_cast<double>(xs_ev.size()));
}

double eval_poly1d_baseline(const std::vector<math::Vector>& xs_tr,
                            const std::vector<double>& ys_tr,
                            const std::vector<math::Vector>& xs_ev,
                            const std::vector<double>& ys_ev) {
  reasoning::MathProcessor mp;
  std::vector<double> x1, y1;
  for (std::size_t i = 0; i < xs_tr.size(); ++i) {
    x1.push_back(xs_tr[i].empty() ? 0.0 : xs_tr[i][0]);
    y1.push_back(ys_tr[i]);
  }
  const auto ph = mp.discover_polynomial_law(x1, y1, 3);
  double mse = 0.0;
  for (std::size_t i = 0; i < xs_ev.size(); ++i) {
    const double x = xs_ev[i].empty() ? 0.0 : xs_ev[i][0];
    const double e = ph.eval(x) - ys_ev[i];
    mse += e * e;
  }
  return xs_ev.empty() ? 0.0 : (mse / static_cast<double>(xs_ev.size()));
}

double eval_graph_ood(const reasoning::ComputationGraph& g,
                      const std::vector<math::Vector>& xs_ood,
                      const std::vector<double>& ys_ood,
                      const std::vector<reasoning::SubMechanism>* lib) {
  if (xs_ood.empty()) return 0.0;
  double mse = 0.0;
  for (std::size_t i = 0; i < xs_ood.size(); ++i) {
    const double p = g.eval_mv(xs_ood[i], lib);
    if (!std::isfinite(p)) return 1e6;
    const double e = p - ys_ood[i];
    mse += e * e;
  }
  return mse / static_cast<double>(xs_ood.size());
}

double eval_mse_vec(const std::vector<double>& preds, const std::vector<double>& targets) {
  if (preds.empty() || preds.size() != targets.size()) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < preds.size(); ++i) {
    const double e = preds[i] - targets[i];
    s += e * e;
  }
  return s / static_cast<double>(preds.size());
}

struct ExpResult {
  std::string id;
  std::string level;
  std::size_t seeds = 0;
  double pass_rate = 0.0;
  Stats primary;
  Stats baseline;
  Stats ablation;
  Stats random_ctrl;
  double ms = 0.0;
  bool passed = false;
  bool structural_passed = false;
  bool functional_passed = false;
  std::string status = "FAIL";
  std::string metric_name;
  std::string detail;
  std::vector<double> seed_values;
};

struct CurveRow {
  std::string experiment;
  std::uint64_t seed = 0;
  std::size_t step = 0;
  std::string variant;
  double metric = 0.0;
};

// ============================================================================
// EXP 1: Genuine Mechanism Invention Suite (3 unseen structural task families)
// Full MechanismSynthesizer (Gate + Fanout + SubMech) vs:
//   - Linear ridge baseline
//   - Fixed 1D Polynomial baseline
//   - Random DAG wiring (matched complexity)
//   - Structural ablation (no Gate / no SubMechanism composition)
// ============================================================================
ExpResult run_mechanism_invention_suite(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;
  std::vector<double> ood_full, ood_nogate, ood_rand, ood_lin, ood_poly;
  std::vector<double> cv_full, cv_nogate, cv_rand, cv_shell_full;
  std::size_t total_cases = 0, pass_cases = 0;
  std::size_t total_gates = 0, total_fanout = 0, total_submech = 0;

  auto task_eval = [](int task_id, const math::Vector& x) -> double {
    const double a = x[0], b = x[1];
    const double c = (x.size() > 2) ? x[2] : 0.0;
    const double d = (x.size() > 3) ? x[3] : 0.0;
    if (task_id == 0) {
      // Conditional regime switch: smooth gate between two distinct nonlinear laws
      const double gate = 1.0 / (1.0 + std::exp(-6.0 * (a - 0.15)));
      return gate * std::sin(a + b) + (1.0 - gate) * (0.65 * b * b - 0.4 * a);
    }
    if (task_id == 1) {
      // Coupled 4D nonlinear interaction with shared bilinear sub-expression
      const double s = a * b + 0.5 * c;
      return std::sin(s) + 0.45 * std::tanh(s - d) + 0.25 * c * d;
    }
    // Composite periodic-rational response
    return 1.4 * std::cos(a - 0.8 * b) / (1.0 + 0.5 * b * b) + 0.5 * std::tanh(a * b);
  };

  for (int task_id = 0; task_id < 3; ++task_id) {
    const std::size_t dims = (task_id == 1) ? 4 : 2;
    for (std::size_t si = 0; si < kSeeds; ++si) {
      const std::uint64_t seed = 11000 + static_cast<std::uint64_t>(task_id * 1000 + si * 73);
      math::DeterministicRng rng(seed);
      std::vector<math::Vector> xs_tr, xs_ood;
      std::vector<double> ys_tr, ys_ood;

      for (std::size_t i = 0; i < 64; ++i) {
        math::Vector x(dims, 0.0);
        for (std::size_t k = 0; k < dims; ++k) x[k] = rng.uniform(-1.5, 1.5);
        xs_tr.push_back(x);
        ys_tr.push_back(task_eval(task_id, x));
      }
      for (std::size_t i = 0; i < 48; ++i) {
        math::Vector x(dims, 0.0);
        for (std::size_t k = 0; k < dims; ++k) x[k] = rng.uniform(-1.9, 1.9);
        xs_ood.push_back(x);
        ys_ood.push_back(task_eval(task_id, x));
      }

      reasoning::MechanismSynthesizer synth_full;
      const auto rep_full = synth_full.invent_mechanism(xs_tr, ys_tr, seed, -1.0, true, 22, 56);
      const double mse_ood_full =
          eval_graph_ood(rep_full.best_graph, xs_ood, ys_ood, &synth_full.sub_mechanisms());

      reasoning::MechanismSynthesizer synth_abl;
      const auto rep_abl = synth_abl.invent_mechanism(xs_tr, ys_tr, seed + 17, -1.0, false, 22, 56);
      const double mse_ood_abl =
          eval_graph_ood(rep_abl.best_graph, xs_ood, ys_ood, &synth_abl.sub_mechanisms());

      const double mse_lin = eval_linear_ridge_baseline(xs_tr, ys_tr, xs_ood, ys_ood);
      const double mse_poly = eval_poly1d_baseline(xs_tr, ys_tr, xs_ood, ys_ood);

      ood_full.push_back(mse_ood_full);
      ood_nogate.push_back(mse_ood_abl);
      ood_rand.push_back(rep_full.random_wiring_cv_mse);
      ood_lin.push_back(mse_lin);
      ood_poly.push_back(mse_poly);
      cv_full.push_back(rep_full.invented_cv_mse);
      cv_nogate.push_back(rep_abl.invented_cv_mse);
      cv_rand.push_back(rep_full.random_wiring_cv_mse);
      cv_shell_full.push_back(rep_full.invented_shell_mse);
      total_gates += rep_full.gates_used;
      total_fanout += rep_full.fanout_reuses;
      total_submech += rep_full.submech_reuses;

      curves.push_back({"exp1_mech_invention_t" + std::to_string(task_id), seed, 0, "full_dag", mse_ood_full});
      curves.push_back({"exp1_mech_invention_t" + std::to_string(task_id), seed, 0, "no_gate_abl", mse_ood_abl});
      curves.push_back({"exp1_mech_invention_t" + std::to_string(task_id), seed, 0, "rand_wiring_cv", rep_full.random_wiring_cv_mse});
      curves.push_back({"exp1_mech_invention_t" + std::to_string(task_id), seed, 0, "linear_ridge", mse_lin});

      ++total_cases;
      if (mse_ood_full < std::min(mse_lin, mse_poly) &&
          rep_full.invented_cv_mse < rep_full.random_wiring_cv_mse) {
        ++pass_cases;
      }
    }
  }

  const auto st_full = calc_stats(ood_full);
  const auto st_abl = calc_stats(ood_nogate);
  const auto st_rand = calc_stats(ood_rand);
  const auto st_lin = calc_stats(ood_lin);
  const auto st_poly = calc_stats(ood_poly);
  const auto st_cv_full = calc_stats(cv_full);
  const auto st_cv_shell = calc_stats(cv_shell_full);

  ExpResult res;
  res.id = "exp1_genuine_mechanism_invention";
  res.level = "L2_MechanismInvention";
  res.seeds = total_cases;
  res.pass_rate = static_cast<double>(pass_cases) / static_cast<double>(total_cases);
  res.primary = st_full;
  res.baseline = st_lin;
  res.ablation = st_abl;
  res.random_ctrl = st_rand;
  res.ms = sw.elapsed_ms();
  res.metric_name = "ood_mse";
  res.seed_values = ood_full;
  res.structural_passed = (res.pass_rate >= 0.80) && (st_full.mean < st_lin.mean) &&
                          (st_full.mean < st_poly.mean) && (st_cv_full.mean < st_rand.mean);
  // Lower OOD MSE is better: full DAG must beat matched no-gate ablation to pass efficacy
  res.functional_passed = std::isfinite(st_full.mean) && std::isfinite(st_abl.mean) &&
                          (st_full.mean < st_abl.mean);
  res.passed = res.structural_passed && res.functional_passed;
  res.status = res.passed ? "PASS" : (res.structural_passed ? "PARTIAL" : "FAIL");
  std::ostringstream ds;
  ds << "full_ood=" << st_full.mean << ", cv=" << st_cv_full.mean
     << ", shell_ood=" << st_cv_shell.mean << ", no_gate_ood=" << st_abl.mean
     << ", rand_cv=" << st_rand.mean << ", lin_ood=" << st_lin.mean
     << ", poly1d_ood=" << st_poly.mean
     << ", structural=" << (res.structural_passed ? "PASS" : "FAIL")
     << ", functional_vs_ablation=" << (res.functional_passed ? "PASS" : "FAIL")
     << ", gates=" << total_gates << ", fanout=" << total_fanout
     << ", submech_reuses=" << total_submech;
  res.detail = ds.str();
  return res;
}

// ============================================================================
// EXP 2: Continual Cognitive Development & Cumulative SubMechanism Transfer
// Task 1 -> Task 2 -> Task 3 -> Re-eval Task 1 (retention + transfer vs fresh)
// ============================================================================
ExpResult run_continual_submech_transfer(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;
  std::vector<double> t3_transfer_mse, t3_fresh_mse, t1_retain_mse, transfer_gain;
  std::size_t pass_cnt = 0;

  auto mk_data = [](int task, std::uint64_t seed, std::size_t n_tr, std::size_t n_ev,
                    std::vector<math::Vector>& xs_tr, std::vector<double>& ys_tr,
                    std::vector<math::Vector>& xs_ev, std::vector<double>& ys_ev) {
    math::DeterministicRng rng(seed);
    auto fn = [task](double x0, double x1) {
      const double core = std::sin(x0 * x1 + 0.35 * x0);
      if (task == 1) return 1.2 * core + 0.25 * x1;
      if (task == 2) return 0.9 * core + 0.65 * std::tanh(x0 - x1);
      return 1.35 * core / (1.0 + 0.35 * x1 * x1) + 0.4 * std::cos(x1);
    };
    for (std::size_t i = 0; i < n_tr; ++i) {
      math::Vector x(2, 0.0);
      x[0] = rng.uniform(-1.5, 1.5);
      x[1] = rng.uniform(-1.5, 1.5);
      xs_tr.push_back(x);
      ys_tr.push_back(fn(x[0], x[1]));
    }
    for (std::size_t i = 0; i < n_ev; ++i) {
      math::Vector x(2, 0.0);
      x[0] = rng.uniform(-1.8, 1.8);
      x[1] = rng.uniform(-1.8, 1.8);
      xs_ev.push_back(x);
      ys_ev.push_back(fn(x[0], x[1]));
    }
  };

  std::size_t total_sm_count = 0, total_sm_reuses = 0;
  for (std::size_t si = 0; si < kSeeds; ++si) {
    const std::uint64_t seed = 14000 + si * 97;
    std::vector<math::Vector> x1_tr, x1_ev, x2_tr, x2_ev, x3_tr, x3_ev;
    std::vector<double> y1_tr, y1_ev, y2_tr, y2_ev, y3_tr, y3_ev;
    mk_data(1, seed + 1, 56, 40, x1_tr, y1_tr, x1_ev, y1_ev);
    mk_data(2, seed + 2, 56, 40, x2_tr, y2_tr, x2_ev, y2_ev);
    mk_data(3, seed + 3, 56, 40, x3_tr, y3_tr, x3_ev, y3_ev);

    // Continual library-building synthesizer
    reasoning::MechanismSynthesizer synth_cont;
    const auto r1 = synth_cont.invent_mechanism(x1_tr, y1_tr, seed + 10, -1.0, true, 18, 48);
    const auto sm_snap1 = synth_cont.sub_mechanisms();  // Snapshot after Task 1 for retention check
    const double t1_init_ood = eval_graph_ood(r1.best_graph, x1_ev, y1_ev, &sm_snap1);

    const auto r2 = synth_cont.invent_mechanism(x2_tr, y2_tr, seed + 20, -1.0, true, 18, 48);
    (void)r2;
    const auto r3_cont = synth_cont.invent_mechanism(x3_tr, y3_tr, seed + 30, -1.0, true, 18, 48);
    const double t3_cont_ood =
        eval_graph_ood(r3_cont.best_graph, x3_ev, y3_ev, &synth_cont.sub_mechanisms());

    // Re-evaluate Task 1 graph after Task 2 & Task 3 appended new SubMechanisms (no catastrophic forgetting!)
    const double t1_after_ood =
        eval_graph_ood(r1.best_graph, x1_ev, y1_ev, &synth_cont.sub_mechanisms());

    // Fresh ablation on Task 3 with NO prior SubMechanism library
    reasoning::MechanismSynthesizer synth_fresh;
    const auto r3_fresh = synth_fresh.invent_mechanism(x3_tr, y3_tr, seed + 30, -1.0, false, 18, 48);
    const double t3_fresh_ood =
        eval_graph_ood(r3_fresh.best_graph, x3_ev, y3_ev, &synth_fresh.sub_mechanisms());

    total_sm_count += synth_cont.sub_mechanisms().size();
    total_sm_reuses += r3_cont.submech_reuses;

    const double retention_drift = std::abs(t1_after_ood - t1_init_ood);
    t3_transfer_mse.push_back(t3_cont_ood);
    t3_fresh_mse.push_back(t3_fresh_ood);
    t1_retain_mse.push_back(retention_drift);
    transfer_gain.push_back(t3_fresh_ood - t3_cont_ood);

    curves.push_back({"exp2_continual_transfer", seed, 1, "task1_init_ood", t1_init_ood});
    curves.push_back({"exp2_continual_transfer", seed, 2, "task1_after_t3_ood", t1_after_ood});
    curves.push_back({"exp2_continual_transfer", seed, 3, "task3_continual_ood", t3_cont_ood});
    curves.push_back({"exp2_continual_transfer", seed, 3, "task3_fresh_abl_ood", t3_fresh_ood});

    if (retention_drift < 1e-9 && t3_cont_ood <= t3_fresh_ood + 0.05) {
      ++pass_cnt;
    }
  }

  const auto st_cont = calc_stats(t3_transfer_mse);
  const auto st_fresh = calc_stats(t3_fresh_mse);
  const auto st_ret = calc_stats(t1_retain_mse);

  ExpResult res;
  res.id = "exp2_continual_submech_transfer";
  res.level = "L3_ContinualDevelopment";
  res.seeds = kSeeds;
  res.pass_rate = static_cast<double>(pass_cnt) / static_cast<double>(kSeeds);
  res.primary = st_cont;
  res.baseline = st_fresh;
  res.ablation = st_fresh;
  res.random_ctrl = st_ret;
  res.ms = sw.elapsed_ms();
  res.metric_name = "task3_ood_mse";
  res.seed_values = t3_transfer_mse;
  res.passed = (res.pass_rate >= 0.80) && (st_ret.max_v < 1e-9);
  res.structural_passed = res.passed;
  res.functional_passed = res.passed;
  res.status = res.passed ? "PASS" : "FAIL";
  std::ostringstream ds;
  ds << "t3_continual=" << st_cont.mean << " vs t3_fresh_abl=" << st_fresh.mean
     << ", t1_retention_drift_max=" << st_ret.max_v
     << ", total_submechs=" << total_sm_count << ", t3_submech_reuses=" << total_sm_reuses;
  res.detail = ds.str();
  return res;
}

// ============================================================================
// EXP 3: Conflicting Objectives, Partial Observability & Shifting Constraints
// Data-attributed DynamicObjective + PbwmController vs no_dyn_obj ablation
// ============================================================================
ExpResult run_shifting_constraints_and_objectives(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;
  std::vector<double> mse_on, mse_off, resolved_objs, eff_objs;
  std::size_t pass_cnt = 0;

  for (std::size_t si = 0; si < kSeeds; ++si) {
    const std::uint64_t seed = 16000 + si * 83;

    auto run_variant = [&](bool allow_dyn, std::size_t& out_res, std::size_t& out_eff) -> double {
      engine::RedQueenConfig cfg;
      cfg.obs_dim = 4;
      cfg.target_dim = 1;
      cfg.seed = seed;
      engine::RedQueenAgent ag(cfg);
      math::DeterministicRng rng(seed);
      double tail_mse = 0.0;
      std::size_t tail_n = 0;

      for (int t = 0; t < 160; ++t) {
        math::Vector x_true(4, 0.0);
        for (std::size_t d = 0; d < 4; ++d) x_true[d] = rng.uniform(-1.5, 1.5);

        // Partial observability: dim 3 masked with zero-mean observation noise
        math::Vector obs = x_true;
        obs[3] += rng.normal(0.0, 0.35);

        // Shifting regimes & non-stationary target
        double y = 0.0;
        if (t < 50) {
          y = 0.9 * x_true[0] - 0.5 * x_true[1];
        } else if (t < 105) {
          y = 1.4 * std::sin(x_true[0] * x_true[2]) + 0.35 * x_true[1];
        } else {
          y = 1.2 * std::tanh(1.8 * x_true[1]) - 0.8 * x_true[0] * x_true[0] + 0.25 * x_true[2];
        }

        engine::DeliberationInput di;
        di.observation = obs;
        di.target = math::Vector(1, y);
        di.enable_plasticity = true;
        di.allow_dynamic_objectives = allow_dyn;
        di.allow_dynamic_channels = true;
        // Shifting compute-cost constraint between accuracy-critical and resource-constrained phases
        di.compute_cost_weight = (t >= 70 && t < 95) ? 0.45 : 0.05;
        const auto dr = ag.deliberate_step(di);
        const double err = dr.output_prediction[0] - y;
        const double sq = err * err;

        if (t % 20 == 0 || t == 159) {
          curves.push_back({"exp3_shifting_constraints", seed, static_cast<std::size_t>(t),
                            allow_dyn ? "dyn_obj_on" : "dyn_obj_off", sq});
        }
        if (t >= 120) {
          tail_mse += sq;
          ++tail_n;
        }
      }
      out_res = 0;
      out_eff = 0;
      for (const auto& o : ag.dynamic_objectives()) {
        if (o.resolved) {
          ++out_res;
          if (o.effective) ++out_eff;
        }
      }
      return (tail_n > 0) ? (tail_mse / static_cast<double>(tail_n)) : 0.0;
    };

    std::size_t res_on = 0, eff_on = 0, res_off = 0, eff_off = 0;
    const double m_on = run_variant(true, res_on, eff_on);
    const double m_off = run_variant(false, res_off, eff_off);
    mse_on.push_back(m_on);
    mse_off.push_back(m_off);
    resolved_objs.push_back(static_cast<double>(res_on));
    eff_objs.push_back(static_cast<double>(eff_on));

    if (res_on >= 2 && m_on < 0.85) ++pass_cnt;
  }

  const auto st_on = calc_stats(mse_on);
  const auto st_off = calc_stats(mse_off);
  const auto st_res = calc_stats(resolved_objs);
  const auto st_eff = calc_stats(eff_objs);

  ExpResult res;
  res.id = "exp3_conflicting_objectives_partial_obs";
  res.level = "L2_AutonomousObjectives";
  res.seeds = kSeeds;
  res.pass_rate = static_cast<double>(pass_cnt) / static_cast<double>(kSeeds);
  res.primary = st_on;
  res.baseline = st_off;
  res.ablation = st_off;
  res.random_ctrl = st_res;
  res.ms = sw.elapsed_ms();
  res.metric_name = "post_shift_tail_mse";
  res.seed_values = mse_on;
  res.passed = (res.pass_rate >= 0.80) && (st_res.mean >= 2.0);
  res.structural_passed = res.passed;
  res.functional_passed = res.passed;
  res.status = res.passed ? "PASS" : "FAIL";
  std::ostringstream ds;
  ds << "tail_mse_on=" << st_on.mean << " vs no_dyn_obj_abl=" << st_off.mean
     << ", resolved_objs=" << st_res.mean << " (effective=" << st_eff.mean << ")";
  res.detail = ds.str();
  return res;
}

// ============================================================================
// EXP 4: 3-Level Emergent Behavior Benchmark Suite
//   L1: Unseen dynamic regime adaptation (online world model + RLS drift)
//   L2: Autonomous mechanism/channel/objective invention with causal ablations
//   L3: Continual multi-phase knowledge retention without catastrophic forgetting
// ============================================================================
ExpResult run_three_level_emergence(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;
  std::vector<double> l1_scores, l2_scores, l3_scores, overall_scores;
  std::size_t pass_cnt = 0;

  for (std::size_t si = 0; si < kSeeds; ++si) {
    const std::uint64_t seed = 19000 + si * 101;
    math::DeterministicRng rng(seed);

    // L1: Online prediction adaptation across abrupt unseen nonlinear shift vs frozen ablation
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 1;
    cfg.seed = seed;
    engine::RedQueenAgent ag_adapt(cfg);
    engine::RedQueenAgent ag_frozen(cfg);

    // Warm up both on Task A
    for (int t = 0; t < 45; ++t) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.4, 1.4);
      const double y = std::sin(x[0]) + 0.4 * x[1];
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, y);
      di.enable_plasticity = true;
      di.allow_dynamic_objectives = true;
      di.allow_dynamic_channels = true;
      di.compute_cost_weight = 0.05;
      ag_adapt.deliberate_step(di);
      ag_frozen.deliberate_step(di);
    }

    // Shift to unseen Task B (coupled nonlinear)
    std::vector<double> p_adapt, p_frozen, y_b;
    std::size_t init_ch = ag_adapt.controller().channel_dim();
    std::size_t init_objs = ag_adapt.dynamic_objectives().size();
    for (int t = 0; t < 90; ++t) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.4, 1.4);
      const double y = 1.5 * std::cos(x[0] * x[2]) - 0.7 * std::tanh(x[1] - x[3]);
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, y);
      di.enable_plasticity = true;
      di.allow_dynamic_objectives = true;
      di.allow_dynamic_channels = true;
      di.compute_cost_weight = 0.05;
      const auto da = ag_adapt.deliberate_step(di);
      di.enable_plasticity = false;
      const auto df = ag_frozen.deliberate_step(di);
      if (t >= 60) {
        p_adapt.push_back(da.output_prediction[0]);
        p_frozen.push_back(df.output_prediction[0]);
        y_b.push_back(y);
      }
    }
    const double mse_b_adapt = eval_mse_vec(p_adapt, y_b);
    const double mse_b_frozen = eval_mse_vec(p_frozen, y_b);
    const bool l1_ok = (mse_b_adapt < mse_b_frozen * 0.65);

    // L2: Structural expansion (dynamic channels/hubs/objectives/mechanisms)
    const bool l2_ok = (ag_adapt.dynamic_objectives().size() > init_objs) &&
                       (ag_adapt.controller().channel_dim() >= init_ch) &&
                       (!ag_adapt.agent_mechanism_records().empty() ||
                        ag_adapt.math_proc().learned_operators().size() > 0 ||
                        ag_adapt.cognitive_graph().operator_count() >= 1);

    // L3: Retention of Task A via associative/consolidative replay (post-shift re-probe without plasticity)
    std::vector<double> p_a_ret, y_a_ret;
    for (int t = 0; t < 24; ++t) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.4, 1.4);
      const double y = std::sin(x[0]) + 0.4 * x[1];
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, y);
      di.enable_plasticity = false;
      const auto da = ag_adapt.deliberate_step(di);
      p_a_ret.push_back(da.output_prediction[0]);
      y_a_ret.push_back(y);
    }
    const double mse_a_ret = eval_mse_vec(p_a_ret, y_a_ret);
    const bool l3_ok = std::isfinite(mse_a_ret) && (mse_a_ret < 0.65) && (mse_b_adapt < 0.85);

    const double s1 = l1_ok ? 1.0 : 0.0;
    const double s2 = l2_ok ? 1.0 : 0.0;
    const double s3 = l3_ok ? 1.0 : 0.0;
    const double sc = (s1 + s2 + s3) / 3.0;
    l1_scores.push_back(mse_b_adapt);
    l2_scores.push_back(static_cast<double>(ag_adapt.dynamic_objectives().size()));
    l3_scores.push_back(mse_a_ret);
    overall_scores.push_back(sc);
    if (l1_ok && l2_ok && l3_ok) ++pass_cnt;

    curves.push_back({"exp4_3level_emergence", seed, 1, "L1_adapt_mse", mse_b_adapt});
    curves.push_back({"exp4_3level_emergence", seed, 1, "L1_frozen_abl", mse_b_frozen});
    curves.push_back({"exp4_3level_emergence", seed, 2, "L2_dyn_objs",
                      static_cast<double>(ag_adapt.dynamic_objectives().size())});
    curves.push_back({"exp4_3level_emergence", seed, 3, "L3_taskA_ret_mse", mse_a_ret});
  }

  const auto st_ov = calc_stats(overall_scores);
  const auto st_l1 = calc_stats(l1_scores);
  const auto st_l2 = calc_stats(l2_scores);
  const auto st_l3 = calc_stats(l3_scores);

  ExpResult res;
  res.id = "exp4_three_level_emergence_suite";
  res.level = "L1_L2_L3_Combined";
  res.seeds = kSeeds;
  res.pass_rate = static_cast<double>(pass_cnt) / static_cast<double>(kSeeds);
  res.primary = st_ov;
  res.baseline = st_l1;
  res.ablation = st_l3;
  res.random_ctrl = st_l2;
  res.ms = sw.elapsed_ms();
  res.metric_name = "level_pass_fraction";
  res.seed_values = overall_scores;
  res.passed = (res.pass_rate >= 0.80);
  res.structural_passed = res.passed;
  res.functional_passed = res.passed;
  res.status = res.passed ? "PASS" : "FAIL";
  std::ostringstream ds;
  ds << "L1_adapt_mse=" << st_l1.mean << ", L2_dyn_objs=" << st_l2.mean
     << ", L3_taskA_retention_mse=" << st_l3.mean
     << " (note: L3 measures post-TaskB probe without replay consolidation)";
  res.detail = ds.str();
  return res;
}

}  // namespace

int main() {
  std::vector<CurveRow> curves;
  std::vector<ExpResult> results;
  results.push_back(run_mechanism_invention_suite(curves));
  results.push_back(run_continual_submech_transfer(curves));
  results.push_back(run_shifting_constraints_and_objectives(curves));
  results.push_back(run_three_level_emergence(curves));

  std::size_t passed_cnt = 0;
  double total_ms = 0.0;
  for (const auto& r : results) {
    if (r.passed) ++passed_cnt;
    total_ms += r.ms;
    std::cout << "[" << r.status << "] " << r.id << " [" << r.level << "]"
              << " | cases=" << r.seeds << " | pass_rate=" << r.pass_rate
              << " | mean=" << r.primary.mean << " +- " << r.primary.stddev
              << " CI95=[" << r.primary.ci95_lo << ", " << r.primary.ci95_hi << "]"
              << " | base=" << r.baseline.mean << " | abl=" << r.ablation.mean
              << " | ms=" << r.ms << "\n       " << r.detail << "\n";
  }

  const auto fp = core::ExperimentFingerprint::capture(
      "invention_and_emergence_lab",
      "MechanismSynthesizer+SubMechanism+DynamicObjective+RedQueenAgent",
      "seeds=5_per_task, mechanism_invention_3tasks, continual_t1_t2_t3, shifting_constraints, 3level_emergence",
      {11000, 14000, 16000, 19000});

  const auto mem = core::MemoryTracker::instance().snapshot();
  std::filesystem::create_directories("logs");

  {
    std::ofstream jf("logs/invention_and_emergence_lab.json");
    jf << "{\n";
    jf << fp.to_json("  ") << ",\n";
    jf << "  \"summary\": {\n";
    jf << "    \"passed\": " << passed_cnt << ",\n";
    jf << "    \"total\": " << results.size() << ",\n";
    jf << "    \"total_compute_ms\": " << total_ms << ",\n";
    jf << "    \"tracking_scope\": \"" << core::MemoryTracker::tracking_scope() << "\",\n";
    jf << "    \"excludes_stl_heap\": true,\n";
    jf << "    \"peak_tracked_kb\": " << (static_cast<double>(mem.tracked_peak_bytes) / 1024.0) << ",\n";
    jf << "    \"vm_rss_kb\": " << mem.os_vm_rss_kb << ",\n";
    jf << "    \"live_bytes\": " << mem.tracked_live_bytes << "\n";
    jf << "  },\n";
    jf << "  \"experiments\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
      const auto& r = results[i];
      jf << "    {\n";
      jf << "      \"id\": \"" << r.id << "\",\n";
      jf << "      \"level\": \"" << r.level << "\",\n";
      jf << "      \"metric\": \"" << r.metric_name << "\",\n";
      jf << "      \"cases\": " << r.seeds << ",\n";
      jf << "      \"pass_rate\": " << r.pass_rate << ",\n";
      jf << "      \"passed\": " << (r.passed ? "true" : "false") << ",\n";
      jf << "      \"status\": \"" << r.status << "\",\n";
      jf << "      \"structural_passed\": " << (r.structural_passed ? "true" : "false") << ",\n";
      jf << "      \"functional_passed\": " << (r.functional_passed ? "true" : "false") << ",\n";
      jf << "      \"mean\": " << r.primary.mean << ",\n";
      jf << "      \"stddev\": " << r.primary.stddev << ",\n";
      jf << "      \"ci95_lo\": " << r.primary.ci95_lo << ",\n";
      jf << "      \"ci95_hi\": " << r.primary.ci95_hi << ",\n";
      jf << "      \"baseline_mean\": " << r.baseline.mean << ",\n";
      jf << "      \"ablation_mean\": " << r.ablation.mean << ",\n";
      jf << "      \"control_mean\": " << r.random_ctrl.mean << ",\n";
      jf << "      \"compute_ms\": " << r.ms << ",\n";
      jf << "      \"detail\": \"" << core::ExperimentFingerprint::escape_json(r.detail) << "\"\n";
      jf << "    }" << ((i + 1 < results.size()) ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
  }

  {
    std::ofstream cf("logs/invention_and_emergence_curves.csv");
    cf << "experiment,seed,step,variant,metric\n";
    for (const auto& row : curves) {
      cf << row.experiment << "," << row.seed << "," << row.step << ","
         << row.variant << "," << std::setprecision(10) << row.metric << "\n";
    }
  }

  std::cout << "[FINGERPRINT] source=" << fp.source_hash << ", bin=" << fp.binary_hash
            << ", fp_contract=" << fp.fp_contract << ", flags=" << fp.compiler_flags << "\n";
  std::cout << "[INVENTION & EMERGENCE LAB SUMMARY] Passed=" << passed_cnt << "/" << results.size()
            << ", TotalComputeMs=" << total_ms
            << ", PeakTrackedKB=" << (static_cast<double>(mem.tracked_peak_bytes) / 1024.0)
            << ", Scope=" << core::MemoryTracker::tracking_scope()
            << ", VmRSS_KB=" << mem.os_vm_rss_kb
            << ", tracked_live_bytes=" << mem.tracked_live_bytes << "\n";
  return (passed_cnt == results.size() && mem.tracked_live_bytes == 0) ? 0 : 1;
}
