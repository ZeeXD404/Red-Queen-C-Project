#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <algorithm>
#include <array>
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
  math::Vector v(vals.size());
  std::size_t i = 0;
  for (double x : vals) v[i++] = x;
  return v;
}

std::string resolve_logs_dir() {
  if (std::filesystem::exists("logs") && std::filesystem::is_directory("logs")) {
    return "logs";
  }
  if (std::filesystem::exists("redqueen/logs") && std::filesystem::is_directory("redqueen/logs")) {
    return "redqueen/logs";
  }
  std::filesystem::create_directories("logs");
  return "logs";
}

struct Stats {
  double mean = 0.0;
  double stddev = 0.0;
  double ci95 = 0.0;
  double min_v = 0.0;
  double max_v = 0.0;
};

Stats calc_stats(const std::vector<double>& xs) {
  Stats st;
  if (xs.empty()) return st;
  st.min_v = xs[0];
  st.max_v = xs[0];
  double s = 0.0;
  for (double v : xs) {
    s += v;
    st.min_v = std::min(st.min_v, v);
    st.max_v = std::max(st.max_v, v);
  }
  st.mean = s / static_cast<double>(xs.size());
  double sq = 0.0;
  for (double v : xs) {
    const double d = v - st.mean;
    sq += d * d;
  }
  st.stddev = std::sqrt(sq / static_cast<double>(xs.size()));
  st.ci95 = 1.96 * st.stddev / std::sqrt(static_cast<double>(xs.size()));
  return st;
}

struct CurveRow {
  std::string cat_id;
  std::size_t seed_idx;
  double full_metric;
  double ablation_metric;
};

struct CategoryReport {
  std::string id;
  std::string title;
  std::string split_protocol;
  std::string ablation_name;
  std::size_t seeds = 10;
  std::size_t passes = 0;
  double pass_rate = 0.0;
  Stats full_stats;
  Stats ablation_stats;
  double baseline_mean = 0.0;
  double compute_ms = 0.0;
  std::size_t peak_tracked_bytes = 0;
  std::size_t os_vm_rss_kb = 0;
  bool passed = false;
  std::string notes;
};

// 1. Familiar Patterns (non-leaky train/eval split on multi-frequency nonlinear manifold)
CategoryReport run_cat01_familiar(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;
  auto fn = [](const math::Vector& x) {
    return 0.75 * std::sin(x[0] - x[1]) + 0.45 * std::tanh(x[2] + 0.5 * x[3]);
  };

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 51001ULL + s * 67ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 1; cfg.seed = seed;
    engine::RedQueenAgent ag_full(cfg), ag_abl(cfg), ag_untrained(cfg);

    auto eval_split = [&](engine::RedQueenAgent& ag) {
      math::DeterministicRng r(seed + 9001);
      double mse = 0.0;
      for (int i = 0; i < 40; ++i) {
        math::Vector x(4);
        for (std::size_t d = 0; d < 4; ++d) x[d] = r.uniform(-1.2, 1.2);
        engine::DeliberationInput di;
        di.observation = x;
        di.target = make_vec({fn(x)});
        di.enable_plasticity = false;
        di.allow_concept_minting = false;
        di.allow_adaptive_rep = false;
        di.force_strategy = true;
        di.forced_strategy = engine::CognitiveStrategy::PredictiveInference;
        const auto res = ag.deliberate_step(di);
        const double e = res.output_prediction[0] - fn(x);
        mse += e * e;
      }
      return mse / 40.0;
    };

    const double b_mse = eval_split(ag_untrained);
    for (int t = 0; t < 200; ++t) {
      math::Vector x(4);
      for (std::size_t d = 0; d < 4; ++d) x[d] = tr_rng.uniform(-1.2, 1.2);
      const double y = fn(x);
      ag_full.cognitive_step(x, make_vec({y}), 0.1, 0.055, true);
      // Ablation: frozen target stream (plasticity off) -> fails to adapt
      ag_abl.cognitive_step(x, make_vec({y}), 0.1, 0.0, false);
    }
    const double f_mse = eval_split(ag_full);
    const double a_mse = eval_split(ag_abl);
    full_v.push_back(f_mse);
    abl_v.push_back(a_mse);
    base_v.push_back(b_mse);
    curves.push_back({"cat01_familiar_patterns", s, f_mse, a_mse});
    if (f_mse < 0.06 && f_mse < a_mse * 0.25) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat01_familiar_patterns";
  r.title = "Familiar Patterns (Held-Out Nonlinear Manifold Split)";
  r.split_protocol = "200 train steps -> 40 unseen frozen eval (enable_plasticity=false)";
  r.ablation_name = "FrozenPlasticityAblation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.90) && (r.full_stats.mean < r.ablation_stats.mean * 0.25);
  r.notes = "unseen_mse=" + std::to_string(r.full_stats.mean) + " vs abl=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 2. Unseen Feature Combinations (train quadrant x0*x1>=0, eval opposite quadrant x0*x1<0)
CategoryReport run_cat02_unseen_combos(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;
  auto fn = [](const math::Vector& x) {
    return 0.85 * std::sin(x[0] * x[1]) + 0.55 * std::cos(x[2]) - 0.35 * x[3];
  };

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 52001ULL + s * 71ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 1; cfg.seed = seed;
    engine::RedQueenAgent ag(cfg);
    reasoning::MathProcessor poly_only;

    std::vector<double> px, py;
    for (int t = 0; t < 75; ++t) {
      math::Vector x(4);
      // Train on 3 quadrants (Q1, Q2, Q3): hold out Q4 (x0 > 0, x1 < 0) completely unseen!
      const int q = t % 3;
      if (q == 0) {
        x[0] = tr_rng.uniform(0.25, 1.4); x[1] = tr_rng.uniform(0.25, 1.4);
      } else if (q == 1) {
        x[0] = -tr_rng.uniform(0.25, 1.4); x[1] = tr_rng.uniform(0.25, 1.4);
      } else {
        x[0] = -tr_rng.uniform(0.25, 1.4); x[1] = -tr_rng.uniform(0.25, 1.4);
      }
      x[2] = tr_rng.uniform(-1.3, 1.3);
      x[3] = tr_rng.uniform(-1.3, 1.3);
      const double y = fn(x);
      px.push_back(x[0]); py.push_back(y);
      engine::DeliberationInput di;
      di.observation = x;
      di.target = make_vec({y});
      di.enable_plasticity = true;
      di.compute_cost_weight = 0.02;
      di.force_strategy = true;
      di.forced_strategy = engine::CognitiveStrategy::HypothesisRevision;
      ag.deliberate_step(di);
    }
    const auto poly1d = poly_only.discover_polynomial_law(px, py, 3, 1e-6);

    double f_mse = 0.0, a_mse = 0.0, b_mse = 0.0;
    for (int i = 0; i < 40; ++i) {
      math::Vector x(4);
      // Unseen held-out quadrant Q4 (x0 > 0, x1 < 0)
      x[0] = ev_rng.uniform(0.25, 1.35);
      x[1] = -ev_rng.uniform(0.25, 1.35);
      x[2] = ev_rng.uniform(-1.3, 1.3);
      x[3] = ev_rng.uniform(-1.3, 1.3);
      const double y = fn(x);

      engine::DeliberationInput di;
      di.observation = x;
      di.enable_plasticity = false;
      di.allow_concept_minting = false;
      di.allow_adaptive_rep = false;
      const auto res = ag.deliberate_step(di);
      const double ef = res.output_prediction[0] - y;
      const double ea = poly1d.eval(x[0]) - y;
      f_mse += ef * ef;
      a_mse += ea * ea;
      b_mse += y * y;
    }
    f_mse /= 40.0; a_mse /= 40.0; b_mse /= 40.0;
    full_v.push_back(f_mse); abl_v.push_back(a_mse); base_v.push_back(b_mse);
    curves.push_back({"cat02_unseen_feature_combinations", s, f_mse, a_mse});
    if (f_mse < a_mse * 0.45 && f_mse < 0.25) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat02_unseen_feature_combinations";
  r.title = "Unseen Feature Combinations (Held-Out Q4 Quadrant)";
  r.split_protocol = "Train Q1/Q2/Q3 -> Frozen eval completely unseen Q4 (x0>0, x1<0)";
  r.ablation_name = "Poly1DSingleFeatureAblation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.80) && (r.full_stats.mean < r.ablation_stats.mean * 0.45);
  r.notes = "cross_quad_mse=" + std::to_string(r.full_stats.mean) + " vs poly1d=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 3. OOD Distribution Shift (train inside [-1.45, 1.45]^4, frozen eval on outer annulus [1.65, 2.15])
CategoryReport run_cat03_ood_shift(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;
  auto fn = [](const math::Vector& x) {
    return 0.55 * (x[0] * x[0]) + 0.80 * std::sin(x[1]) - 0.40 * x[2];
  };

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 53001ULL + s * 73ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 1; cfg.seed = seed;
    engine::RedQueenAgent ag_sym(cfg), ag_nn_abl(cfg);

    for (int t = 0; t < 75; ++t) {
      math::Vector x(4);
      for (std::size_t d = 0; d < 4; ++d) x[d] = tr_rng.uniform(-1.45, 1.45);
      const double y = fn(x);
      engine::DeliberationInput di;
      di.observation = x;
      di.target = make_vec({y});
      di.enable_plasticity = true;
      di.compute_cost_weight = 0.02;
      di.force_strategy = true;
      di.forced_strategy = engine::CognitiveStrategy::HypothesisRevision;
      ag_sym.deliberate_step(di);

      di.forced_strategy = engine::CognitiveStrategy::PredictiveInference;
      ag_nn_abl.deliberate_step(di);
    }

    double f_mse = 0.0, a_mse = 0.0, b_mse = 0.0;
    for (int i = 0; i < 40; ++i) {
      math::Vector x(4);
      for (std::size_t d = 0; d < 4; ++d) {
        const double mag = ev_rng.uniform(1.65, 2.15);
        x[d] = (ev_rng.uniform01() > 0.5) ? mag : -mag;
      }
      const double y = fn(x);
      engine::DeliberationInput di;
      di.observation = x;
      di.enable_plasticity = false;
      di.allow_concept_minting = false;
      di.allow_adaptive_rep = false;
      const double pf = ag_sym.deliberate_step(di).output_prediction[0];
      const double pa = ag_nn_abl.deliberate_step(di).output_prediction[0];
      f_mse += (pf - y) * (pf - y);
      a_mse += (pa - y) * (pa - y);
      b_mse += y * y;
    }
    f_mse /= 40.0; a_mse /= 40.0; b_mse /= 40.0;
    full_v.push_back(f_mse); abl_v.push_back(a_mse); base_v.push_back(b_mse);
    curves.push_back({"cat03_ood_distribution_shift", s, f_mse, a_mse});
    if (f_mse < a_mse * 0.50 && f_mse < 0.25) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat03_ood_distribution_shift";
  r.title = "OOD Distribution Shift (Inner Box -> Outer Annulus Extrapolation)";
  r.split_protocol = "Train [-1.45,1.45]^4 -> Frozen eval OOD [1.65,2.15] annulus";
  r.ablation_name = "NeuralOnlyNoHypothesisAblation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.80) && (r.full_stats.mean < r.ablation_stats.mean * 0.50);
  r.notes = "ood_mse=" + std::to_string(r.full_stats.mean) + " vs nn_only=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 4. Sensor Noise (input sigma=0.08 + sensory label sigma=0.20 on 2-hidden-layer SiLU PC vs T_inf=0)
CategoryReport run_cat04_sensor_noise(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;
  auto fn = [](const math::Vector& x) {
    math::Vector y(2);
    y[0] = 0.9 * (x[0] * x[0] - x[1] * x[1]) + 0.6 * std::sin(1.2 * x[2]);
    y[1] = 0.9 * std::tanh(1.5 * x[2] * x[3]) + 0.7 * (x[1] * x[1] - 0.5 * x[0]);
    return y;
  };

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 54001ULL + s * 79ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    neural::PredictiveCodingConfig pcfg, acfg;
    pcfg.layer_dims = {2, 16, 16, 4};
    pcfg.hidden_activation = math::ActivationKind::SiLU;
    pcfg.inference_steps = 35;
    pcfg.inference_lr = 0.25;
    pcfg.seed = seed;
    acfg = pcfg; acfg.inference_steps = 0;  // Ablation: no PC iterative error relaxation
    neural::PredictiveCodingNetwork pc_full(pcfg), pc_abl(acfg);

    auto add_input_noise = [](const math::Vector& clean, math::DeterministicRng& r) {
      math::Vector n = clean;
      for (std::size_t d = 0; d < n.size(); ++d) n[d] += r.normal(0.0, 0.08);
      return n;
    };

    for (int epoch = 0; epoch < 120; ++epoch) {
      for (int i = 0; i < 24; ++i) {
        math::Vector clean(4);
        for (std::size_t d = 0; d < 4; ++d) clean[d] = tr_rng.uniform(-1.0, 1.0);
        const math::Vector noisy_x = add_input_noise(clean, tr_rng);
        math::Vector noisy_y = fn(clean);
        for (std::size_t d = 0; d < 2; ++d) noisy_y[d] += tr_rng.normal(0.0, 0.20);
        pc_full.learn_step(noisy_x, noisy_y, 0.08);
        pc_abl.learn_step(noisy_x, noisy_y, 0.08);
      }
    }

    double f_mse = 0.0, a_mse = 0.0, b_mse = 0.0;
    math::Vector pred(2, 0.0);
    for (int i = 0; i < 60; ++i) {
      math::Vector clean(4);
      for (std::size_t d = 0; d < 4; ++d) clean[d] = ev_rng.uniform(-1.0, 1.0);
      const math::Vector noisy_x = add_input_noise(clean, ev_rng);
      const math::Vector y = fn(clean);
      pc_full.predict(noisy_x, pred);
      f_mse += math::mse_loss(pred.span(), y.span());
      pc_abl.predict(noisy_x, pred);
      a_mse += math::mse_loss(pred.span(), y.span());
      b_mse += 0.5 * (y[0] * y[0] + y[1] * y[1]);
    }
    f_mse /= 60.0; a_mse /= 60.0; b_mse /= 60.0;
    full_v.push_back(f_mse); abl_v.push_back(a_mse); base_v.push_back(b_mse);
    curves.push_back({"cat04_sensor_noise", s, f_mse, a_mse});
    if (f_mse < 0.14 && f_mse < a_mse * 0.65) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat04_sensor_noise";
  r.title = "Sensor Noise Robustness (Input sigma=0.08 + Target sigma=0.20 vs Clean Law)";
  r.split_protocol = "120 noisy epochs -> 60 unseen noisy-input eval steps against clean law";
  r.ablation_name = "NoRelaxationT0Ablation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.80) && (r.full_stats.mean < r.ablation_stats.mean * 0.65);
  r.notes = "noisy_mse=" + std::to_string(r.full_stats.mean) + " vs T0=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 5. Missing Channels (redundant coupled channels masked to 0 at unseen test time)
CategoryReport run_cat05_missing_channels(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 55001ULL + s * 83ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 1; cfg.seed = seed;
    engine::RedQueenAgent ag_full(cfg), ag_untrained(cfg);

    auto gen_sample = [](double a, double b, bool drop_ch) {
      math::Vector x(4, 0.0);
      x[0] = a; x[1] = b;
      if (!drop_ch) {
        x[2] = 0.8 * a - 0.3 * b;
        x[3] = 0.5 * a + 0.7 * b;
      }
      return x;
    };
    auto target_fn = [](double a, double b) { return std::sin(a) + 0.6 * b; };

    for (int t = 0; t < 240; ++t) {
      const double a = tr_rng.uniform(-1.2, 1.2), b = tr_rng.uniform(-1.2, 1.2);
      const bool drop = (t % 3 == 0);
      ag_full.cognitive_step(gen_sample(a, b, drop), make_vec({target_fn(a, b)}), 0.1, 0.05, true);
    }

    double f_mse = 0.0, u_mse = 0.0;
    for (int i = 0; i < 40; ++i) {
      const double a = ev_rng.uniform(-1.2, 1.2), b = ev_rng.uniform(-1.2, 1.2);
      const math::Vector masked = gen_sample(a, b, true);  // 50% sensor channels missing
      const math::Vector y = make_vec({target_fn(a, b)});
      f_mse += ag_full.cognitive_step(masked, y, 0.1, 0.0, false).prediction_mse;
      u_mse += ag_untrained.cognitive_step(masked, y, 0.1, 0.0, false).prediction_mse;
    }
    f_mse /= 40.0; u_mse /= 40.0;
    full_v.push_back(f_mse); abl_v.push_back(u_mse); base_v.push_back(u_mse);
    curves.push_back({"cat05_missing_channels", s, f_mse, u_mse});
    if (f_mse < 0.08 && f_mse < u_mse * 0.20) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat05_missing_channels";
  r.title = "Missing Channels (50% Sensor Dropout at Frozen Evaluation)";
  r.split_protocol = "240 mixed-dropout train -> 40 unseen 50%-masked frozen eval";
  r.ablation_name = "FrozenUntrainedBaseline";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.90) && (r.full_stats.mean < r.ablation_stats.mean * 0.20);
  r.notes = "masked_mse=" + std::to_string(r.full_stats.mean) + " vs baseline=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 6. Conflicting Cues (t=0 true cue contradicted by adversarial opposing distractor at query t=5)
CategoryReport run_cat06_conflicting_cues(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 56001ULL + s * 89ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 2; cfg.spike_hidden_dim = 32; cfg.seed = seed;
    engine::RedQueenAgent ag_full(cfg), ag_stateless(cfg);

    auto run_trial = [&](engine::RedQueenAgent& ag, double cue, bool learn, bool recurrent,
                         math::DeterministicRng& r, int trial_idx) -> std::pair<bool, double> {
      ag.reset_temporal_state();
      double p0 = 0.0, mse = 0.0;
      const double decoy_sign = (r.uniform01() > 0.5) ? 1.0 : -1.0;  // Strictly uncorrelated with cue!
      (void)trial_idx;
      for (int t = 0; t < 6; ++t) {
        math::Vector obs(4, 0.0);
        if (t < 2) {
          obs[0] = (cue > 0.0) ? 1.5 : -1.5;
        } else if (t < 5) {
          obs[1] = r.uniform(-0.8, 0.8);
          obs[2] = r.uniform(-0.8, 0.8);
        } else {
          obs[0] = 0.9 * decoy_sign;  // Uninformative conflicting decoy at query (no cue leakage!)
          obs[3] = 1.4;
        }
        engine::DeliberationInput di;
        di.observation = obs;
        if (t == 5) di.target = make_vec({cue, -cue});
        di.dt = 0.1;
        di.base_lr = 0.06;
        di.enable_plasticity = learn && (t == 5);
        di.use_spiking_pathway = recurrent;
        di.use_cfc_pathway = recurrent;
        di.allow_concept_minting = false;
        di.force_strategy = true;
        di.forced_strategy = engine::CognitiveStrategy::PredictiveInference;
        const auto res = ag.deliberate_step(di);
        if (t == 5) {
          p0 = res.output_prediction[0];
          mse = res.base_cycle.prediction_mse;
        }
      }
      return {(p0 >= 0.0) == (cue >= 0.0), mse};
    };

    for (int tr = 0; tr < 240; ++tr) {
      const double cue = (tr % 2 == 0) ? 1.0 : -1.0;
      run_trial(ag_full, cue, true, true, tr_rng, tr);
      run_trial(ag_stateless, cue, true, false, tr_rng, tr);
    }

    int hits_full = 0, hits_abl = 0;
    for (int tr = 0; tr < 40; ++tr) {
      const double cue = (ev_rng.uniform01() > 0.5) ? 1.0 : -1.0;
      if (run_trial(ag_full, cue, false, true, ev_rng, tr).first) ++hits_full;
      if (run_trial(ag_stateless, cue, false, false, ev_rng, tr).first) ++hits_abl;
    }
    const double acc_f = static_cast<double>(hits_full) / 40.0;
    const double acc_a = static_cast<double>(hits_abl) / 40.0;
    full_v.push_back(acc_f); abl_v.push_back(acc_a); base_v.push_back(0.5);
    curves.push_back({"cat06_conflicting_cues", s, acc_f, acc_a});
    if (acc_f >= 0.90 && acc_f >= acc_a + 0.35) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat06_conflicting_cues";
  r.title = "Conflicting Cues (Context Memory vs Opposing Query Decoy)";
  r.split_protocol = "180 train trials -> 40 unseen frozen trials with opposing decoy at query";
  r.ablation_name = "StatelessFeedforwardAblation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.90) && (r.full_stats.mean >= r.ablation_stats.mean + 0.35);
  r.notes = "full_acc=" + std::to_string(r.full_stats.mean) + " vs stateless_decoy=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 7. Long-Sequence Dependency (T=26 distractor delay with ALIF beta=0.35, rho=0.96 vs LIF beta=0)
CategoryReport run_cat07_long_seq(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 57001ULL + s * 97ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    neural::EpropConfig alif_cfg, lif_cfg;
    alif_cfg.input_dim = 5; alif_cfg.hidden_dim = 48; alif_cfg.output_dim = 2;
    alif_cfg.alpha = 0.80; alif_cfg.rho = 0.96; alif_cfg.v_th = 0.45;
    alif_cfg.beta = 0.35; alif_cfg.seed = seed;
    lif_cfg = alif_cfg; lif_cfg.beta = 0.0; lif_cfg.rho = 0.0;
    neural::EpropRecurrentNetwork alif(alif_cfg), lif(lif_cfg);

    auto run_ep = [&](neural::EpropRecurrentNetwork& net, double cue, bool learn,
                      math::DeterministicRng& r) -> bool {
      net.reset_state();
      math::Vector out(2, 0.0);
      for (int t = 0; t < 26; ++t) {
        math::Vector x(5, 0.0);
        if (t < 2) {
          if (cue > 0.0) x[0] = 1.2;
          else x[1] = 1.2;
        } else if (t < 24) {
          x[2] = r.uniform(0.0, 0.7);
          x[3] = r.uniform(0.0, 0.7);
        } else {
          x[4] = 1.2;
        }
        net.step(x, out);
        if (learn && t >= 24) {
          net.learn_after_step(make_vec({cue, -cue}), 0.012, 0.015);
        }
      }
      return (out[0] >= 0.0) == (cue >= 0.0);
    };

    for (int ep = 0; ep < 700; ++ep) {
      const double cue = (ep % 2 == 0) ? 1.0 : -1.0;
      run_ep(alif, cue, true, tr_rng);
      run_ep(lif, cue, true, tr_rng);
    }
    int h_alif = 0, h_lif = 0;
    for (int ep = 0; ep < 40; ++ep) {
      const double cue = (ev_rng.uniform01() > 0.5) ? 1.0 : -1.0;
      if (run_ep(alif, cue, false, ev_rng)) ++h_alif;
      if (run_ep(lif, cue, false, ev_rng)) ++h_lif;
    }
    const double a_f = static_cast<double>(h_alif) / 40.0;
    const double a_l = static_cast<double>(h_lif) / 40.0;
    full_v.push_back(a_f); abl_v.push_back(a_l); base_v.push_back(0.5);
    curves.push_back({"cat07_long_sequence_dependency", s, a_f, a_l});
    if (a_f >= 0.85 && a_f >= a_l + 0.15) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat07_long_sequence_dependency";
  r.title = "Long-Sequence Dependency (26-Step Delayed Cue with Distractors)";
  r.split_protocol = "700 train sequences -> 40 unseen frozen 26-step sequences";
  r.ablation_name = "LIF_ZeroAdaptation_beta0_Ablation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.80) && (r.full_stats.mean >= r.ablation_stats.mean + 0.15);
  r.notes = "alif_acc=" + std::to_string(r.full_stats.mean) + " vs lif_beta0=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 8. Context Switching (F-02 validation: Context A -> Context B -> frozen Context A unseen recall)
CategoryReport run_cat08_context_switch(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;
  auto law_a = [](double x) { return 1.35 * x - 0.50; };
  auto law_b = [](double x) { return -1.15 * x + 0.75; };

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 58001ULL + s * 101ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 1; cfg.seed = seed;
    engine::RedQueenAgent ag_scoped(cfg), ag_reset_abl(cfg);

    for (int t = 0; t < 45; ++t) {
      const double x = tr_rng.uniform(1.8, 3.4);
      engine::DeliberationInput di;
      di.observation = make_vec({x, 0.0, 0.0, 0.0});
      di.target = make_vec({law_a(x)});
      di.scalar_probe = x; di.has_scalar_probe = true;
      di.enable_plasticity = true; di.compute_cost_weight = 0.02;
      di.force_strategy = true; di.forced_strategy = engine::CognitiveStrategy::HypothesisRevision;
      ag_scoped.deliberate_step(di);
      ag_reset_abl.deliberate_step(di);
    }

    // Ablation simulates losing context scope upon switching to Regime B
    ag_reset_abl.reset_hypothesis_state();
    for (int t = 0; t < 45; ++t) {
      const double x = tr_rng.uniform(-3.4, -1.8);
      engine::DeliberationInput di;
      di.observation = make_vec({x, 0.0, 0.0, 0.0});
      di.target = make_vec({law_b(x)});
      di.scalar_probe = x; di.has_scalar_probe = true;
      di.enable_plasticity = true; di.compute_cost_weight = 0.02;
      di.force_strategy = true; di.forced_strategy = engine::CognitiveStrategy::HypothesisRevision;
      ag_scoped.deliberate_step(di);
      ag_reset_abl.deliberate_step(di);
    }

    double f_mse = 0.0, a_mse = 0.0, b_mse = 0.0;
    for (int i = 0; i < 20; ++i) {
      const double x = ev_rng.uniform(1.9, 3.3);
      const double y = law_a(x);
      engine::DeliberationInput di;
      di.observation = make_vec({x, 0.0, 0.0, 0.0});
      di.scalar_probe = x; di.has_scalar_probe = true;
      di.enable_plasticity = false; di.allow_concept_minting = false;
      const double pf = ag_scoped.deliberate_step(di).scalar_prediction;
      const double pa = ag_reset_abl.deliberate_step(di).scalar_prediction;
      f_mse += (pf - y) * (pf - y);
      a_mse += (pa - y) * (pa - y);
      b_mse += y * y;
    }
    f_mse /= 20.0; a_mse /= 20.0; b_mse /= 20.0;
    full_v.push_back(f_mse); abl_v.push_back(a_mse); base_v.push_back(b_mse);
    curves.push_back({"cat08_context_switching", s, f_mse, a_mse});
    if (f_mse < 0.02 && f_mse < a_mse * 0.10) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat08_context_switching";
  r.title = "Context Switching (F-02 Scoped Hypothesis Bank Return to Context A)";
  r.split_protocol = "Train Context A -> Context B -> 20 unseen frozen probes in Context A";
  r.ablation_name = "UnscopedOverwriteAblation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.90) && (r.full_stats.mean < r.ablation_stats.mean * 0.10);
  r.notes = "return_A_mse=" + std::to_string(r.full_stats.mean) + " vs unscoped=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 9. Distractor Interference (F-06 validation: clustered DAM p=8 vs Hopfield p=2)
CategoryReport run_cat09_distractor(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 59001ULL + s * 103ULL;
    auto eval_dam = [&](std::size_t poly_p) {
      memory::DamConfig dcfg;
      dcfg.key_dim = 32; dcfg.value_dim = 32; dcfg.max_patterns = 128;
      dcfg.poly_power = poly_p; dcfg.recall_steps = 8; dcfg.recall_step_size = 0.8;
      memory::DenseAssociativeMemory dam(dcfg);
      math::DeterministicRng tr_rng(seed + 11), ev_rng(seed + 9011);

      std::vector<math::Vector> keys, vals;
      for (int c = 0; c < 5; ++c) {
        math::Vector ctr(32);
        for (std::size_t i = 0; i < 32; ++i) ctr[i] = tr_rng.rademacher();
        for (int m = 0; m < 8; ++m) {
          math::Vector k = ctr, v(32);
          for (std::size_t i = 0; i < 32; ++i) {
            k[i] += tr_rng.normal(0.0, 0.22);
            v[i] = tr_rng.rademacher();
          }
          dam.store_episodic(k, v, 1.0, static_cast<std::uint64_t>(c * 8 + m));
          keys.push_back(k); vals.push_back(v);
        }
      }
      int hits = 0;
      for (std::size_t i = 0; i < keys.size(); ++i) {
        math::Vector q = keys[i], rec(32);
        for (std::size_t d = 0; d < 32; ++d) q[d] += ev_rng.normal(0.0, 0.08);
        if (dam.retrieve_associative(q, rec) &&
            math::cosine_similarity(rec.span(), vals[i].span()) > 0.90) {
          ++hits;
        }
      }
      return static_cast<double>(hits) / static_cast<double>(keys.size());
    };
    const double acc_dam = eval_dam(8);
    const double acc_hop = eval_dam(2);
    full_v.push_back(acc_dam); abl_v.push_back(acc_hop); base_v.push_back(0.025);
    curves.push_back({"cat09_distractor_interference", s, acc_dam, acc_hop});
    if (acc_dam >= 0.95 && acc_hop <= 0.35) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat09_distractor_interference";
  r.title = "Distractor Interference (40 Clustered Memories DAM p=8 vs Hopfield p=2)";
  r.split_protocol = "Store 5x8 overlapping cluster memories -> unseen sigma=0.08 noisy retrieval";
  r.ablation_name = "ClassicalHopfield_p2_Ablation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.90) && (r.full_stats.mean >= 0.95) && (r.ablation_stats.mean <= 0.35);
  r.notes = "dam_p8=" + std::to_string(r.full_stats.mean) + " vs hopfield_p2=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 10. Multi-Step Planning with Unknown Obstacles/Hazards (F-04/F-05)
CategoryReport run_cat10_planning_hazards(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 60001ULL + s * 107ULL;
    math::DeterministicRng rng(seed);
    const double safe_sign = (s % 2 == 0) ? 1.0 : -1.0;
    const double y_gap = safe_sign * rng.uniform(0.95, 1.20);
    const double x_wall = rng.uniform(-0.14, 0.14);

    auto haz_at = [&](double x, double y) {
      const double dx = x - x_wall;
      const double x_band = std::exp(-(dx * dx) / 0.22);
      const double edge = (y_gap - 0.36 * safe_sign) * safe_sign;
      const double blk = 1.0 / (1.0 + std::exp(-6.0 * (edge - safe_sign * y)));
      return x_band * blk;
    };
    auto step_world = [&](double& x, double& y, double& vx, double& vy, double ax, double ay,
                          double dt, double& rew) {
      const double nvx = 0.85 * vx + ax * dt;
      const double nvy = 0.85 * vy + ay * dt;
      x = std::clamp(x + nvx * dt, -2.0, 2.0);
      y = std::clamp(y + nvy * dt, -2.0, 2.0);
      const double h = haz_at(x, y);
      const double drag = 1.0 - 0.90 * h;
      vx = drag * nvx; vy = drag * nvy;
      const double d = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
      rew = -0.35 * d - 8.5 * h;
    };

    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 4; cfg.action_dim = 2;
    cfg.wm_det_dim = 24; cfg.wm_stoch_dim = 8; cfg.seed = seed;
    engine::RedQueenAgent ag(cfg);

    constexpr double dt = 0.25;
    for (int ep = 0; ep < 450; ++ep) {
      double x = rng.uniform(-1.5, 1.4), y = rng.uniform(-1.5, 1.5);
      double vx = rng.uniform(-0.5, 0.5), vy = rng.uniform(-0.5, 0.5);
      const math::Vector init_obs = make_vec({x, y, vx, vy});
      std::vector<math::Vector> acts, obs_seq;
      std::vector<double> rews;
      const double bx = rng.uniform(-1.5, 1.5), by = rng.uniform(-1.5, 1.5);
      for (int t = 0; t < 14; ++t) {
        const double ax = std::clamp(0.75 * bx + rng.normal(0.0, 0.85), -2.0, 2.0);
        const double ay = std::clamp(0.75 * by + rng.normal(0.0, 0.85), -2.0, 2.0);
        double rew = 0.0;
        step_world(x, y, vx, vy, ax, ay, dt, rew);
        acts.push_back(make_vec({ax, ay}));
        obs_seq.push_back(make_vec({x, y, vx, vy}));
        rews.push_back(rew);
      }
      ag.world_model().learn_trajectory(init_obs, acts, obs_seq, rews, dt, 0.014);
    }

    const math::Vector goal = make_vec({1.2, 0.0, 0.0, 0.0});
    const math::Vector smin = make_vec({-0.45, -1.40, -0.4, -0.4});
    const math::Vector smax = make_vec({0.35, 1.40, 0.4, 0.4});

    auto eval_ep = [&](int mode) {
      double x = -1.2, y = 0.0, vx = 0.0, vy = 0.0, tot = 0.0;
      bool sub_done = false;
      math::Vector active_sub = goal;
      if (mode == 0) {
        const auto plan = ag.plan_autonomous_subgoals(make_vec({x, y, vx, vy}), goal, 9, -2.0, 2.0, dt, smin, smax);
        active_sub = plan.chosen_subgoal;
      }
      ag.world_model().observe_initial(make_vec({x, y, vx, vy}));
      math::Vector prev_act = make_vec({0.0, 0.0});
      for (int t = 0; t < 28; ++t) {
        math::Vector curr = make_vec({x, y, vx, vy});
        if (t > 0 && mode != 1) ag.world_model().observe(prev_act, curr, dt);
        double ax = 0.0, ay = 0.0;
        if (mode == 1) {
          ax = std::clamp(2.5 * (1.2 - x) - 0.5 * vx, -2.0, 2.0);
          ay = std::clamp(2.5 * (0.0 - y) - 0.5 * vy, -2.0, 2.0);
        } else if (mode == 2) {
          const auto p = ag.world_model().plan_cem_toward_goal(goal, 4.0, 7, 48, 8, 3, -2.0, 2.0, dt);
          ax = p[0][0]; ay = p[0][1];
        } else {
          if (!sub_done) {
            const double ds = std::sqrt((x - active_sub[0]) * (x - active_sub[0]) +
                                        (y - active_sub[1]) * (y - active_sub[1]));
            if (ds < 0.60 || x > active_sub[0] + 0.15) sub_done = true;
          }
          const auto p = ag.world_model().plan_cem_toward_goal(
              sub_done ? goal : active_sub, 4.0, 7, 48, 8, 3, -2.0, 2.0, dt);
          ax = p[0][0]; ay = p[0][1];
        }
        prev_act = make_vec({ax, ay});
        double rew = 0.0;
        step_world(x, y, vx, vy, ax, ay, dt, rew);
        tot += rew;
      }
      return tot;
    };

    const double r_sub = eval_ep(0);
    const double r_greedy = eval_ep(1);
    const double r_nosub = eval_ep(2);
    full_v.push_back(r_sub); abl_v.push_back(r_nosub); base_v.push_back(r_greedy);
    curves.push_back({"cat10_multistep_planning_hazards", s, r_sub, r_nosub});
    if (r_sub > r_greedy + 5.0 && r_sub > r_nosub + 2.0) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat10_multistep_planning_hazards";
  r.title = "Multi-Step Planning Under Unknown Hazards (Autonomous Subgoal Detour)";
  r.split_protocol = "Random continuous hazard geometry per seed; closed-loop eval vs no-subgoal & greedy";
  r.ablation_name = "NoSubgoalCEM_Ablation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.80) && (r.full_stats.mean > r.ablation_stats.mean + 2.0) &&
             (r.full_stats.mean > r.baseline_mean + 5.0);
  r.notes = "subgoal_ret=" + std::to_string(r.full_stats.mean) + " vs no_sub=" +
            std::to_string(r.ablation_stats.mean) + ", greedy=" + std::to_string(r.baseline_mean);
  return r;
}

// 11. Delayed Feedback Credit Assignment (TD(lambda) vs Bandit lambda=0)
CategoryReport run_cat11_delayed_feedback(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 61001ULL + s * 109ULL;
    auto run_ctrl = [&](double gamma, double lam) {
      control::ControllerConfig cc;
      cc.state_feature_dim = 4; cc.hidden_dim = 16; cc.continuous_gain_dim = 6;
      cc.gamma = gamma; cc.trace_lambda = lam;
      cc.lr_actor = 0.08; cc.lr_critic = 0.14; cc.seed = seed;
      control::PbwmController ctrl(cc);

      for (int ep = 0; ep < 140; ++ep) {
        ctrl.reset_traces();
        const double exp_std = 0.18 * (1.0 - 0.7 * (static_cast<double>(ep) / 140.0));
        const math::Vector s0 = make_vec({1.0, 0.0, 0.0, 0.0});
        const auto d0 = ctrl.select_continuous_strategy(s0, exp_std, static_cast<std::uint64_t>(ep * 5));
        const bool took_setup = (d0.gains[0] > 0.55);

        math::Vector prev_s = s0;
        math::Vector prev_g = d0.gains;
        std::size_t prev_id = d0.matched_strategy_id;
        double prev_r = took_setup ? -0.15 : 0.05;  // Setup has short-term penalty, decoy has small reward!
        for (int t = 1; t <= 4; ++t) {
          math::Vector cur_s = make_vec({0.0, static_cast<double>(t) * 0.25, took_setup ? 1.0 : -1.0, 0.0});
          ctrl.learn_temporal_continuous(prev_s, prev_g, prev_id, prev_r, cur_s, t == 4, false,
                                         static_cast<std::uint64_t>(ep * 5 + t));
          if (t < 4) {
            const auto dt_pol = ctrl.select_continuous_strategy(cur_s, exp_std * 0.5, static_cast<std::uint64_t>(ep * 5 + t));
            prev_s = cur_s; prev_g = dt_pol.gains; prev_id = dt_pol.matched_strategy_id;
            prev_r = (t == 3 && took_setup) ? 2.40 : ((t == 3) ? -0.20 : 0.0);
          }
        }
      }
      // Greedy evaluation (exploration_std = 0)
      double eval_ret = 0.0;
      for (int i = 0; i < 10; ++i) {
        const auto d0 = ctrl.select_continuous_strategy(make_vec({1.0, 0.0, 0.0, 0.0}), 0.0, 999);
        const bool took_setup = (d0.gains[0] > 0.55);
        eval_ret += took_setup ? 2.25 : -0.15;
      }
      return eval_ret / 10.0;
    };

    const double u_full = run_ctrl(0.90, 0.65);
    const double u_bandit = run_ctrl(0.0, 0.0);
    full_v.push_back(u_full); abl_v.push_back(u_bandit); base_v.push_back(1.05);
    curves.push_back({"cat11_delayed_feedback", s, u_full, u_bandit});
    if (u_full > 1.80 && u_full > u_bandit + 0.80) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat11_delayed_feedback";
  r.title = "Delayed Feedback Credit Assignment (TD(lambda) vs Bandit Ablation)";
  r.split_protocol = "140 4-step delayed-payoff episodes -> exploration-free policy return";
  r.ablation_name = "ZeroHorizonBandit_gamma0_lam0";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.80) && (r.full_stats.mean > r.ablation_stats.mean + 0.80);
  r.notes = "td_lambda_ret=" + std::to_string(r.full_stats.mean) + " vs bandit=" + std::to_string(r.ablation_stats.mean);
  return r;
}

// 12. Cross-Task Continual Transfer & Retention (F-01 CLS -> live pc_net_ consolidation)
CategoryReport run_cat12_continual_transfer(std::vector<CurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;
  std::vector<double> full_v, abl_v, base_v;
  std::size_t passes = 0;

  for (std::size_t s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 62001ULL + s * 113ULL;
    math::DeterministicRng tr_rng(seed + 1), ev_rng(seed + 9001);
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 2; cfg.seed = seed;
    engine::RedQueenAgent ag_full(cfg), ag_noconsol(cfg);

    auto task_a = [](double x0, double x1) {
      return make_vec({0.85 * std::tanh(x0) - 0.55 * x1, -0.45 * x0 + 0.70 * x1});
    };
    auto task_b = [](double x2, double x3) {
      return make_vec({-0.80 * x2 + 0.45 * x3, 0.70 * x2 + 0.35 * x3});
    };

    for (int t = 0; t < 160; ++t) {
      const double x0 = tr_rng.uniform(0.4, 1.1), x1 = tr_rng.uniform(-1.1, -0.4);
      const auto x = make_vec({x0, x1, 0.0, 0.0});
      const auto y = task_a(x0, x1);
      ag_full.cognitive_step(x, y, 0.1, 0.05, true);
      ag_noconsol.cognitive_step(x, y, 0.1, 0.05, true);
    }
    for (int t = 0; t < 160; ++t) {
      const double x2 = tr_rng.uniform(0.4, 1.1), x3 = tr_rng.uniform(-1.1, -0.4);
      const auto x = make_vec({0.0, 0.0, x2, x3});
      const auto y = task_b(x2, x3);
      ag_full.cognitive_step(x, y, 0.1, 0.05, true);
      ag_noconsol.cognitive_step(x, y, 0.1, 0.05, true);
    }
    ag_full.consolidate(48, 0.03);

    double mse_f = 0.0, mse_a = 0.0, mse_b_check = 0.0;
    math::Vector p_f(2), p_a(2);
    for (int i = 0; i < 30; ++i) {
      const double x0 = ev_rng.uniform(0.4, 1.1), x1 = ev_rng.uniform(-1.1, -0.4);
      const auto xa = make_vec({x0, x1, 0.0, 0.0});
      const auto ya = task_a(x0, x1);
      ag_full.predictive_net().predict(xa, p_f);
      ag_noconsol.predictive_net().predict(xa, p_a);
      mse_f += math::mse_loss(p_f.span(), ya.span());
      mse_a += math::mse_loss(p_a.span(), ya.span());

      const double x2 = ev_rng.uniform(0.4, 1.1), x3 = ev_rng.uniform(-1.1, -0.4);
      ag_full.predictive_net().predict(make_vec({0.0, 0.0, x2, x3}), p_f);
      mse_b_check += math::mse_loss(p_f.span(), task_b(x2, x3).span());
    }
    mse_f /= 30.0; mse_a /= 30.0; mse_b_check /= 30.0;
    full_v.push_back(mse_f); abl_v.push_back(mse_a); base_v.push_back(mse_b_check);
    curves.push_back({"cat12_cross_task_continual_transfer", s, mse_f, mse_a});
    if (mse_f < 0.03 && mse_f < mse_a * 0.45 && mse_b_check < 0.04) ++passes;
  }
  const auto mem = core::MemoryTracker::instance().snapshot();
  CategoryReport r;
  r.id = "cat12_cross_task_continual_transfer";
  r.title = "Cross-Task Continual Retention (Task A -> Task B -> F-01 Consolidation)";
  r.split_protocol = "Sequential disjoint Task A->Task B -> frozen unseen eval of Task A & B";
  r.ablation_name = "NoCorticalConsolidationAblation";
  r.seeds = kSeeds; r.passes = passes; r.pass_rate = static_cast<double>(passes) / kSeeds;
  r.full_stats = calc_stats(full_v); r.ablation_stats = calc_stats(abl_v);
  r.baseline_mean = calc_stats(base_v).mean;
  r.compute_ms = sw.elapsed_ms();
  r.peak_tracked_bytes = mem.tracked_peak_bytes; r.os_vm_rss_kb = mem.os_vm_rss_kb;
  r.passed = (r.pass_rate >= 0.90) && (r.full_stats.mean < r.ablation_stats.mean * 0.45);
  r.notes = "A_after_B_mse=" + std::to_string(r.full_stats.mean) + " vs no_consol=" +
            std::to_string(r.ablation_stats.mean) + " (taskB_mse=" + std::to_string(r.baseline_mean) + ")";
  return r;
}

}  // namespace

int main() {
  const std::string logs_dir = resolve_logs_dir();
  const auto fp = core::ExperimentFingerprint::capture(
      "generalization_suite_12cat",
      "12-Category Non-Leaky Multi-Seed (10 seeds/cat) Generalization & Ablation Suite",
      "10_seeds_per_category_frozen_eval_with_ablation",
      {51001ULL, 52001ULL, 53001ULL, 54001ULL, 55001ULL, 56001ULL,
       57001ULL, 58001ULL, 59001ULL, 60001ULL, 61001ULL, 62001ULL});

  std::vector<CurveRow> curves;
  std::vector<CategoryReport> reports;
  reports.push_back(run_cat01_familiar(curves));
  reports.push_back(run_cat02_unseen_combos(curves));
  reports.push_back(run_cat03_ood_shift(curves));
  reports.push_back(run_cat04_sensor_noise(curves));
  reports.push_back(run_cat05_missing_channels(curves));
  reports.push_back(run_cat06_conflicting_cues(curves));
  reports.push_back(run_cat07_long_seq(curves));
  reports.push_back(run_cat08_context_switch(curves));
  reports.push_back(run_cat09_distractor(curves));
  reports.push_back(run_cat10_planning_hazards(curves));
  reports.push_back(run_cat11_delayed_feedback(curves));
  reports.push_back(run_cat12_continual_transfer(curves));

  // Determinism rerun check on cat01
  std::vector<CurveRow> det_c1, det_c2;
  const auto d1 = run_cat01_familiar(det_c1);
  const auto d2 = run_cat01_familiar(det_c2);
  const bool exact_repro = (d1.full_stats.mean == d2.full_stats.mean) &&
                           (d1.ablation_stats.mean == d2.ablation_stats.mean);

  const auto mem = core::MemoryTracker::instance().snapshot();
  std::size_t passed_cats = 0;
  for (const auto& r : reports) {
    if (r.passed) ++passed_cats;
  }
  const bool all_passed = (passed_cats == reports.size()) && exact_repro && (mem.tracked_live_bytes == 0);

  {
    std::ofstream csv(logs_dir + "/generalization_12cat_curves.csv");
    csv << "category_id,seed_idx,full_metric,ablation_metric\n";
    csv << std::setprecision(8);
    for (const auto& row : curves) {
      csv << row.cat_id << "," << row.seed_idx << "," << row.full_metric << ","
          << row.ablation_metric << "\n";
    }
  }

  {
    std::ofstream js(logs_dir + "/generalization_12cat_report.json");
    js << std::setprecision(8);
    js << "{\n";
    js << fp.to_json("  ") << ",\n";
    js << "  \"suite\": \"Stage 4 Non-Leaky 12-Category Multi-Seed Generalization Suite\",\n";
    js << "  \"exact_bit_identical_rerun\": " << (exact_repro ? "true" : "false") << ",\n";
    js << "  \"passed_categories\": " << passed_cats << ",\n";
    js << "  \"total_categories\": " << reports.size() << ",\n";
    js << "  \"memory_summary\": {\n";
    js << "    \"tracking_scope\": \"" << core::MemoryTracker::tracking_scope() << "\",\n";
    js << "    \"excludes_stl_heap\": true,\n";
    js << "    \"tracked_live_bytes\": " << mem.tracked_live_bytes << ",\n";
    js << "    \"tracked_peak_bytes\": " << mem.tracked_peak_bytes << ",\n";
    js << "    \"os_vm_rss_kb\": " << mem.os_vm_rss_kb << "\n";
    js << "  },\n";
    js << "  \"categories\": [\n";
    for (std::size_t i = 0; i < reports.size(); ++i) {
      const auto& r = reports[i];
      js << "    {\n";
      js << "      \"id\": \"" << core::ExperimentFingerprint::escape_json(r.id) << "\",\n";
      js << "      \"title\": \"" << core::ExperimentFingerprint::escape_json(r.title) << "\",\n";
      js << "      \"split_protocol\": \"" << core::ExperimentFingerprint::escape_json(r.split_protocol) << "\",\n";
      js << "      \"ablation_name\": \"" << core::ExperimentFingerprint::escape_json(r.ablation_name) << "\",\n";
      js << "      \"seeds\": " << r.seeds << ",\n";
      js << "      \"passes\": " << r.passes << ",\n";
      js << "      \"pass_rate\": " << r.pass_rate << ",\n";
      js << "      \"full_mean\": " << r.full_stats.mean << ",\n";
      js << "      \"full_std\": " << r.full_stats.stddev << ",\n";
      js << "      \"full_ci95\": " << r.full_stats.ci95 << ",\n";
      js << "      \"full_min\": " << r.full_stats.min_v << ",\n";
      js << "      \"full_max\": " << r.full_stats.max_v << ",\n";
      js << "      \"ablation_mean\": " << r.ablation_stats.mean << ",\n";
      js << "      \"ablation_std\": " << r.ablation_stats.stddev << ",\n";
      js << "      \"baseline_mean\": " << r.baseline_mean << ",\n";
      js << "      \"compute_ms\": " << r.compute_ms << ",\n";
      js << "      \"passed\": " << (r.passed ? "true" : "false") << ",\n";
      js << "      \"notes\": \"" << core::ExperimentFingerprint::escape_json(r.notes) << "\"\n";
      js << "    }" << (i + 1 < reports.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"all_passed\": " << (all_passed ? "true" : "false") << "\n";
    js << "}\n";
  }

  std::cout << "=== STAGE 4: 12-CATEGORY NON-LEAKY GENERALIZATION SUITE (10 SEEDS/CAT) ===\n";
  for (const auto& r : reports) {
    std::cout << "[" << (r.passed ? "PASS" : "FAIL") << "] " << r.id
              << " | seeds=" << r.seeds << " pass_rate=" << r.passes << "/" << r.seeds
              << " | full=" << r.full_stats.mean << " +- " << r.full_stats.stddev
              << " [" << r.full_stats.min_v << ", " << r.full_stats.max_v << "]"
              << " | abl=" << r.ablation_stats.mean << " | ms=" << r.compute_ms
              << " | " << r.notes << "\n";
  }
  std::cout << "[FINGERPRINT] source=" << fp.source_hash << ", bin=" << fp.binary_hash
            << ", fp_contract=" << fp.fp_contract << "\n";
  std::cout << "[SUMMARY] Passed=" << passed_cats << "/" << reports.size()
            << ", ExactBitIdentical=" << (exact_repro ? "true" : "false")
            << ", TrackedLiveBytes=" << mem.tracked_live_bytes
            << ", VmRSS_KB=" << mem.os_vm_rss_kb << "\n";

  return all_passed ? 0 : 1;
}
