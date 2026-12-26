#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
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

struct StatSummary {
  double mean = 0.0;
  double stddev = 0.0;
  double min_v = 0.0;
  double max_v = 0.0;
};

StatSummary compute_stats(const std::vector<double>& vals) {
  StatSummary s;
  if (vals.empty()) return s;
  s.min_v = vals[0];
  s.max_v = vals[0];
  double sum = 0.0;
  for (double v : vals) {
    sum += v;
    s.min_v = std::min(s.min_v, v);
    s.max_v = std::max(s.max_v, v);
  }
  s.mean = sum / static_cast<double>(vals.size());
  double var = 0.0;
  for (double v : vals) {
    const double d = v - s.mean;
    var += d * d;
  }
  s.stddev = std::sqrt(var / static_cast<double>(vals.size()));
  return s;
}

struct ExperimentResult {
  std::string id;
  std::string title;
  std::string research_question;
  std::size_t num_seeds = 0;
  double primary_mean = 0.0;
  double primary_std = 0.0;
  double primary_min = 0.0;
  double primary_max = 0.0;
  double baseline_mean = 0.0;
  double ablation_mean = 0.0;
  double secondary_metric = 0.0;
  double pass_rate = 0.0;
  double total_compute_ms = 0.0;
  std::size_t peak_tracked_bytes = 0;
  std::size_t os_vm_rss_kb = 0;
  bool passed = false;
  bool structural_passed = false;
  bool functional_passed = false;
  std::string status = "FAIL";
  std::string failure_cases;
  std::string notes;
};

struct LabCurveRow {
  std::string exp_id;
  std::uint64_t seed = 0;
  int step = 0;
  double m1 = 0.0;
  double m2 = 0.0;
};

// ============================================================================
// Experiment A: Cognitive Strategy Emergence (Priority 1)
// Compares emergent continuous composable strategies vs no-discovery ablation,
// untrained baseline, and legacy 4-archetype distance check.
// ============================================================================
ExperimentResult run_exp_a(std::vector<LabCurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;

  const std::array<math::Vector, 4> legacy_archetypes = {
      make_vec({0.95, 0.05, 0.0, 0.0, 0.0, 0.0}),
      make_vec({0.10, 0.90, 0.0, 0.05, 0.45, 0.10}),
      make_vec({0.10, 0.70, 0.95, 0.05, 0.35, 0.40}),
      make_vec({0.05, 0.75, 0.10, 0.95, 0.55, 0.35}),
  };

  auto min_dist_from_legacy = [&](const math::Vector& g) {
    double md = std::numeric_limits<double>::infinity();
    for (const auto& leg : legacy_archetypes) {
      double d2 = 0.0;
      for (std::size_t k = 0; k < std::min(g.size(), leg.size()); ++k) {
        const double d = g[k] - leg[k];
        d2 += d * d;
      }
      md = std::min(md, std::sqrt(d2));
    }
    return md;
  };

  std::vector<double> utils_v2, utils_abl_nodisc, utils_base_untrained, div_scores;
  int seed_passes = 0;
  std::ostringstream fail_oss;

  for (std::size_t s_idx = 0; s_idx < kSeeds; ++s_idx) {
    const std::uint64_t seed = 2026 + s_idx * 17;
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 2;
    cfg.seed = seed;

    engine::RedQueenAgent ag_v2(cfg);
    engine::RedQueenAgent ag_nodisc(cfg);
    engine::RedQueenAgent ag_base(cfg);
    math::DeterministicRng rng(seed + 100);

    std::vector<math::Vector> fam_obs = {
        make_vec({2.0, 0.0, 0.0, 0.0}),
        make_vec({0.0, 2.0, 0.0, 0.0}),
        make_vec({-2.0, 0.0, 0.0, 0.0}),
    };
    std::vector<math::Vector> fam_tgt = {
        make_vec({0.95, -0.80}),
        make_vec({-0.85, 0.85}),
        make_vec({0.75, 0.70}),
    };
    for (int rep = 0; rep < 3; ++rep) {
      for (std::size_t i = 0; i < fam_obs.size(); ++i) {
        for (auto* ag : {&ag_v2, &ag_nodisc, &ag_base}) {
          ag->ltm().learn_experience(fam_obs[i], fam_tgt[i], 0.08, 2, i + 1);
        }
      }
    }

    double u_v2 = 0.0, u_nodisc = 0.0, u_base = 0.0;
    int eval_cnt = 0;
    for (int t = 0; t < 360; ++t) {
      const int regime = (t / 60) % 3;
      math::Vector obs(4, 0.0), tgt(2, 0.0);
      if (regime == 0) {
        const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % fam_obs.size());
        for (std::size_t d = 0; d < 4; ++d) obs[d] = fam_obs[idx][d] + rng.normal(0.0, 0.03);
        tgt = fam_tgt[idx];
      } else if (regime == 1) {
        for (std::size_t d = 0; d < 4; ++d) obs[d] = rng.uniform(-1.4, 1.4);
        tgt[0] = std::tanh(0.9 * obs[0] * obs[1] + 0.5 * obs[2]);
        tgt[1] = std::tanh(0.8 * std::sin(2.0 * obs[0]) - 0.6 * obs[3]);
      } else {
        // Regime 2: shifted hybrid pattern mixing familiar anchor + smooth offset
        const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % fam_obs.size());
        for (std::size_t d = 0; d < 4; ++d) obs[d] = fam_obs[idx][d] + rng.normal(0.0, 0.12);
        tgt[0] = fam_tgt[idx][0] + 0.22 * std::tanh(obs[2] - obs[3]);
        tgt[1] = fam_tgt[idx][1] - 0.22 * std::tanh(obs[0] + obs[1]);
      }

      const double eps = (t < 120) ? 0.38 : ((t < 240) ? 0.16 : 0.03);

      engine::DeliberationInput in_v2;
      in_v2.observation = obs;
      in_v2.target = tgt;
      in_v2.base_lr = 0.07;
      in_v2.meta_exploration = eps;
      in_v2.compute_cost_weight = 0.35;
      in_v2.allow_strategy_discovery = true;
      const auto r_v2 = ag_v2.deliberate_step(in_v2);

      engine::DeliberationInput in_nodisc = in_v2;
      in_nodisc.allow_strategy_discovery = false;
      const auto r_nodisc = ag_nodisc.deliberate_step(in_nodisc);

      engine::DeliberationInput in_base = in_v2;
      in_base.enable_plasticity = false;
      in_base.meta_exploration = 0.35;
      const auto r_base = ag_base.deliberate_step(in_base);

      if (t >= 200) {
        u_v2 += r_v2.metacognitive_utility;
        u_nodisc += r_nodisc.metacognitive_utility;
        u_base += r_base.metacognitive_utility;
        ++eval_cnt;
      }
      if (s_idx == 0 && (t % 45 == 44)) {
        curves.push_back({"exp_a_strategy_emergence", seed, t + 1, r_v2.metacognitive_utility,
                          static_cast<double>(r_v2.strategy_library_size)});
      }
    }

    u_v2 /= static_cast<double>(eval_cnt);
    u_nodisc /= static_cast<double>(eval_cnt);
    u_base /= static_cast<double>(eval_cnt);

    // Measure novelty of emergent strategies relative to the 4 legacy canonical vectors
    double max_novel_dist = 0.0;
    const auto& lib = ag_v2.controller().strategy_library();
    for (std::size_t k = 2; k < lib.size(); ++k) {
      max_novel_dist = std::max(max_novel_dist, min_dist_from_legacy(lib[k].gains));
    }

    utils_v2.push_back(u_v2);
    utils_abl_nodisc.push_back(u_nodisc);
    utils_base_untrained.push_back(u_base);
    div_scores.push_back(max_novel_dist);

    const bool ok = (ag_v2.controller().strategy_crystallizations() >= 1) &&
                    (max_novel_dist > 0.25) && (u_v2 > u_base + 0.08);
    if (ok) {
      ++seed_passes;
    } else {
      fail_oss << "[seed=" << seed << " cryst=" << ag_v2.controller().strategy_crystallizations()
               << " dist=" << max_novel_dist << " u_v2=" << u_v2 << " u_base=" << u_base << "] ";
    }
  }

  const auto st_v2 = compute_stats(utils_v2);
  const auto st_nodisc = compute_stats(utils_abl_nodisc);
  const auto st_base = compute_stats(utils_base_untrained);
  const auto st_div = compute_stats(div_scores);
  const auto mem = core::MemoryTracker::instance().snapshot();

  ExperimentResult res;
  res.id = "exp_a_strategy_emergence";
  res.title = "Experiment A: Emergent Continuous Strategy Synthesis";
  res.research_question =
      "Can continuous policy gains + context-localized crystallization form novel hybrid strategies distinct from fixed legacy 4 archetypes?";
  res.num_seeds = kSeeds;
  res.primary_mean = st_v2.mean;
  res.primary_std = st_v2.stddev;
  res.primary_min = st_v2.min_v;
  res.primary_max = st_v2.max_v;
  res.baseline_mean = st_base.mean;
  res.ablation_mean = st_nodisc.mean;
  res.secondary_metric = st_div.mean;
  res.pass_rate = static_cast<double>(seed_passes) / static_cast<double>(kSeeds);
  res.total_compute_ms = sw.elapsed_ms();
  res.peak_tracked_bytes = mem.tracked_peak_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.structural_passed = (res.pass_rate >= 0.80) && (st_v2.mean > st_base.mean + 0.10);
  // Higher utility is better: emergent discovery must beat no-discovery ablation
  res.functional_passed = std::isfinite(st_v2.mean) && std::isfinite(st_nodisc.mean) &&
                          (st_v2.mean > st_nodisc.mean);
  res.passed = res.structural_passed && res.functional_passed;
  res.status = res.passed ? "PASS" : (res.structural_passed ? "PARTIAL" : "FAIL");
  res.failure_cases = fail_oss.str();
  res.notes = "v2_util=" + std::to_string(st_v2.mean) + " vs no_disc_abl=" +
              std::to_string(st_nodisc.mean) + " vs untrained_base=" + std::to_string(st_base.mean) +
              ", legacy_L2_dist=" + std::to_string(st_div.mean) +
              ", structural=" + (res.structural_passed ? "PASS" : "FAIL") +
              ", functional_vs_ablation=" + (res.functional_passed ? "PASS" : "FAIL");
  return res;
}

// ============================================================================
// Experiment B: Adaptive Internal Representation Growth (Priority 2)
// Tests init_dim=2 -> adaptive growth under aliasing & high-rank shift vs Fixed-2D ablation.
// ============================================================================
ExperimentResult run_exp_b(std::vector<LabCurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;

  std::vector<double> adaptive_dims, adaptive_utils, fixed_utils, growth_counts;
  int seed_passes = 0;
  std::ostringstream fail_oss;

  for (std::size_t s_idx = 0; s_idx < kSeeds; ++s_idx) {
    const std::uint64_t seed = 3026 + s_idx * 23;
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 6;
    cfg.target_dim = 2;
    cfg.meta_init_rep_dim = 2;
    cfg.meta_max_rep_dim = 12;
    cfg.seed = seed;

    engine::RedQueenAgent ag_adapt(cfg);
    engine::RedQueenAgent ag_fixed(cfg);
    math::DeterministicRng rng(seed + 11);

    // Phase 1 (0..49): Low-rank 2D regime
    // Phase 2 (50..219): State-aliased high-rank regime where dims 0..1 are deceptive
    // while familiarity/uncertainty/goal distances determine accuracy-cost utility!
    double u_ad_late = 0.0, u_fx_late = 0.0;
    int late_cnt = 0;
    for (int t = 0; t < 220; ++t) {
      math::Vector obs(6, 0.0), tgt(2, 0.0);
      if (t < 50) {
        const double z0 = rng.uniform(-1.0, 1.0);
        const double z1 = rng.uniform(-1.0, 1.0);
        obs[0] = z0;
        obs[1] = z1;
        obs[2] = 0.2 * z0;
        tgt[0] = std::tanh(z0 + 0.5 * z1);
        tgt[1] = std::tanh(z1 - 0.5 * z0);
      } else {
        for (std::size_t d = 0; d < 6; ++d) obs[d] = rng.uniform(-1.5, 1.5);
        tgt[0] = std::tanh(obs[0] * obs[3] - 0.7 * obs[4]);
        tgt[1] = std::tanh(obs[1] * obs[5] + 0.6 * obs[2]);
        // Periodically store episodic anchors in mode 2 to induce DAM vs neural aliasing
        if (t % 3 == 0) {
          obs = make_vec({1.8, -1.8, 0.5 * ((t / 3) % 2 ? 1.0 : -1.0), 0.0, 1.2, -1.2});
          tgt = make_vec({0.85 * ((t / 3) % 2 ? 1.0 : -1.0), -0.75});
        }
      }

      engine::DeliberationInput in_ad;
      in_ad.observation = obs;
      in_ad.target = tgt;
      in_ad.base_lr = 0.07;
      in_ad.meta_exploration = (t < 110) ? 0.30 : 0.04;
      in_ad.compute_cost_weight = 0.35;
      in_ad.allow_adaptive_rep = true;
      const auto r_ad = ag_adapt.deliberate_step(in_ad);

      engine::DeliberationInput in_fx = in_ad;
      in_fx.allow_adaptive_rep = false;
      const auto r_fx = ag_fixed.deliberate_step(in_fx);

      if (t >= 140) {
        u_ad_late += r_ad.metacognitive_utility;
        u_fx_late += r_fx.metacognitive_utility;
        ++late_cnt;
      }
      if (s_idx == 0 && (t % 30 == 29)) {
        curves.push_back({"exp_b_rep_growth", seed, t + 1, static_cast<double>(r_ad.active_rep_dim),
                          r_ad.rep_recon_error});
      }
    }

    u_ad_late /= static_cast<double>(late_cnt);
    u_fx_late /= static_cast<double>(late_cnt);
    const std::size_t fdim = ag_adapt.representation().active_dim();
    const std::size_t gev = ag_adapt.representation().growth_events();

    adaptive_dims.push_back(static_cast<double>(fdim));
    growth_counts.push_back(static_cast<double>(gev));
    adaptive_utils.push_back(u_ad_late);
    fixed_utils.push_back(u_fx_late);

    const bool ok = (gev >= 1) && (fdim > 2) &&
                    (ag_adapt.representation().recon_error_ema() < 0.75);
    if (ok) {
      ++seed_passes;
    } else {
      fail_oss << "[seed=" << seed << " fdim=" << fdim << " gev=" << gev << " u_ad=" << u_ad_late
               << " u_fx=" << u_fx_late << "] ";
    }
  }

  const auto st_dim = compute_stats(adaptive_dims);
  const auto st_u_ad = compute_stats(adaptive_utils);
  const auto st_u_fx = compute_stats(fixed_utils);
  const auto st_g = compute_stats(growth_counts);
  const auto mem = core::MemoryTracker::instance().snapshot();

  ExperimentResult res;
  res.id = "exp_b_rep_growth";
  res.title = "Experiment B: Adaptive Representation Growth & Compression";
  res.research_question =
      "Does self-organizing latent dimension growth resolve residual/aliasing bottlenecks beyond frozen initial capacity?";
  res.num_seeds = kSeeds;
  res.primary_mean = st_dim.mean;
  res.primary_std = st_dim.stddev;
  res.primary_min = st_dim.min_v;
  res.primary_max = st_dim.max_v;
  res.baseline_mean = 2.0;
  res.ablation_mean = st_u_fx.mean;
  res.secondary_metric = st_u_ad.mean;
  res.pass_rate = static_cast<double>(seed_passes) / static_cast<double>(kSeeds);
  res.total_compute_ms = sw.elapsed_ms();
  res.peak_tracked_bytes = mem.tracked_peak_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.structural_passed = (res.pass_rate >= 0.80) && (st_dim.mean > 2.5) && (st_g.mean >= 1.0);
  // Higher utility is better: adaptive rep growth must beat fixed-2D ablation
  res.functional_passed = std::isfinite(st_u_ad.mean) && std::isfinite(st_u_fx.mean) &&
                          (st_u_ad.mean > st_u_fx.mean);
  res.passed = res.structural_passed && res.functional_passed;
  res.status = res.passed ? "PASS" : (res.structural_passed ? "PARTIAL" : "FAIL");
  res.failure_cases = fail_oss.str();
  res.notes = "init_dim=2 -> final_active_dim=" + std::to_string(st_dim.mean) +
              " (growth_events=" + std::to_string(st_g.mean) + "), adapt_util=" +
              std::to_string(st_u_ad.mean) + " vs fixed2D_abl_util=" + std::to_string(st_u_fx.mean) +
              ", structural=" + (res.structural_passed ? "PASS" : "FAIL") +
              ", functional_vs_ablation=" + (res.functional_passed ? "PASS" : "FAIL");
  return res;
}

// ============================================================================
// Experiment C: Open-Ended Multivariate Hypothesis Discovery & Macro Reuse (Priority 3)
// ============================================================================
ExperimentResult run_exp_c(std::vector<LabCurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 5;

  std::vector<double> ood_mse_macro, ood_mse_nomacro, ood_mse_poly1d, inadeq_rate;
  int seed_passes = 0;
  std::ostringstream fail_oss;

  for (std::size_t s_idx = 0; s_idx < kSeeds; ++s_idx) {
    const std::uint64_t seed = 4026 + s_idx * 29;
    math::DeterministicRng rng(seed + 19);

    reasoning::MathProcessor mp_macro;
    reasoning::MathProcessor mp_nomacro;

    // Task 1: Novel 3-variable nonlinear law: y1 = 1.4*sin(x0*x1) - 0.6*cos(x1) + 0.25*x2
    std::vector<math::Vector> xs1;
    std::vector<double> ys1;
    std::vector<double> x0s1;
    for (int i = 0; i < 60; ++i) {
      math::Vector x(3, 0.0);
      x[0] = rng.uniform(-1.5, 1.5);
      x[1] = rng.uniform(-1.5, 1.5);
      x[2] = rng.uniform(-1.5, 1.5);
      xs1.push_back(x);
      x0s1.push_back(x[0]);
      ys1.push_back(1.4 * std::sin(x[0] * x[1]) - 0.6 * std::cos(x[1]) + 0.25 * x[2]);
    }
    const auto hyp1 = mp_macro.discover_multivariate_law(xs1, ys1, seed + 1, 3, 0.06);

    // Task 2 (OOD transfer): Composite law sharing underlying structure: y2 = 0.85*sin(x0*x1) + 0.4*x0*x2
    std::vector<math::Vector> xs2, xs2_ood;
    std::vector<double> ys2, ys2_ood;
    std::vector<double> x0s2;
    for (int i = 0; i < 56; ++i) {
      math::Vector x(3, 0.0);
      x[0] = rng.uniform(-1.4, 1.4);
      x[1] = rng.uniform(-1.4, 1.4);
      x[2] = rng.uniform(-1.4, 1.4);
      xs2.push_back(x);
      x0s2.push_back(x[0]);
      ys2.push_back(0.85 * std::sin(x[0] * x[1]) + 0.4 * x[0] * x[2]);
    }
    for (int i = 0; i < 40; ++i) {
      math::Vector x(3, 0.0);
      x[0] = rng.uniform(-2.0, 2.0);
      x[1] = rng.uniform(-2.0, 2.0);
      x[2] = rng.uniform(-2.0, 2.0);
      xs2_ood.push_back(x);
      ys2_ood.push_back(0.85 * std::sin(x[0] * x[1]) + 0.4 * x[0] * x[2]);
    }

    const auto hyp2_macro = mp_macro.discover_multivariate_law(xs2, ys2, seed + 2, 3, 0.06);
    const auto hyp2_nomacro = mp_nomacro.discover_multivariate_law(xs2, ys2, seed + 2, 3, 0.06);
    const auto hyp2_poly1d = mp_nomacro.discover_polynomial_law(x0s2, ys2, 3, 1e-6);

    double m_mac = 0.0, m_nomac = 0.0, m_p1d = 0.0;
    for (std::size_t i = 0; i < xs2_ood.size(); ++i) {
      const double pm =
          hyp2_macro.eval_mv(xs2_ood[i], &mp_macro.macro_library(), &mp_macro.learned_operators());
      const double pnm = hyp2_nomacro.eval_mv(xs2_ood[i], &mp_nomacro.macro_library(),
                                              &mp_nomacro.learned_operators());
      const double pp = hyp2_poly1d.eval(xs2_ood[i][0]);
      m_mac += (pm - ys2_ood[i]) * (pm - ys2_ood[i]);
      m_nomac += (pnm - ys2_ood[i]) * (pnm - ys2_ood[i]);
      m_p1d += (pp - ys2_ood[i]) * (pp - ys2_ood[i]);
    }
    m_mac /= static_cast<double>(xs2_ood.size());
    m_nomac /= static_cast<double>(xs2_ood.size());
    m_p1d /= static_cast<double>(xs2_ood.size());

    ood_mse_macro.push_back(m_mac);
    ood_mse_nomacro.push_back(m_nomac);
    ood_mse_poly1d.push_back(m_p1d);
    inadeq_rate.push_back((hyp1.inadequacy_detected || hyp2_macro.inadequacy_detected) ? 1.0 : 0.0);

    if (s_idx == 0) {
      curves.push_back({"exp_c_hypothesis", seed, 1, hyp1.mse, m_mac});
      curves.push_back({"exp_c_hypothesis", seed, 2, m_nomac, m_p1d});
    }

    const bool ok = (m_mac < 0.05) && (m_mac < m_p1d * 0.25) && !mp_macro.macro_library().empty();
    if (ok) {
      ++seed_passes;
    } else {
      fail_oss << "[seed=" << seed << " ood_mac=" << m_mac << " p1d=" << m_p1d
               << " macros=" << mp_macro.macro_library().size() << "] ";
    }
  }

  const auto st_mac = compute_stats(ood_mse_macro);
  const auto st_nomac = compute_stats(ood_mse_nomacro);
  const auto st_p1d = compute_stats(ood_mse_poly1d);
  const auto st_inad = compute_stats(inadeq_rate);
  const auto mem = core::MemoryTracker::instance().snapshot();

  ExperimentResult res;
  res.id = "exp_c_hypothesis_discovery";
  res.title = "Experiment C: Open-Ended Multivariate Discovery & Macro Reuse";
  res.research_question =
      "Can MathProcessor detect candidate inadequacy, synthesize multivariate OOD causal laws, and extract reusable MacroCall abstractions?";
  res.num_seeds = kSeeds;
  res.primary_mean = st_mac.mean;
  res.primary_std = st_mac.stddev;
  res.primary_min = st_mac.min_v;
  res.primary_max = st_mac.max_v;
  res.baseline_mean = st_p1d.mean;
  res.ablation_mean = st_nomac.mean;
  res.secondary_metric = st_inad.mean;
  res.pass_rate = static_cast<double>(seed_passes) / static_cast<double>(kSeeds);
  res.total_compute_ms = sw.elapsed_ms();
  res.peak_tracked_bytes = mem.tracked_peak_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.passed = (res.pass_rate >= 0.80) && (st_mac.mean < st_p1d.mean * 0.25);
  res.failure_cases = fail_oss.str();
  res.notes = "ood_mv_macro_mse=" + std::to_string(st_mac.mean) + " vs no_macro=" +
              std::to_string(st_nomac.mean) + " vs poly1D_base=" + std::to_string(st_p1d.mean) +
              ", inadequacy_trigger_rate=" + std::to_string(st_inad.mean);
  return res;
}

// ============================================================================
// Experiment D: Autonomous Subgoal Planning Inside Closed-Loop deliberate_step()
// ZERO external plan_autonomous_subgoals, ZERO sub_min/sub_max, ZERO subgoal_reached!
// ============================================================================
struct BarrierEnv {
  double safe_sign = 1.0;
  double y_gap = 1.05;
  double x_wall = 0.0;

  double hazard(double x, double y) const {
    const double dx = x - x_wall;
    const double x_band = std::exp(-(dx * dx) / 0.22);
    const double clear_edge = (y_gap - 0.36 * safe_sign) * safe_sign;
    const double block_gate = 1.0 / (1.0 + std::exp(-6.0 * (clear_edge - safe_sign * y)));
    return x_band * block_gate;
  }

  void step(double& x, double& y, double& vx, double& vy, double ax, double ay, double dt,
            double& out_rew, bool& out_haz) const {
    const double nvx = 0.85 * vx + ax * dt;
    const double nvy = 0.85 * vy + ay * dt;
    const double nx = std::clamp(x + nvx * dt, -2.0, 2.0);
    const double ny = std::clamp(y + nvy * dt, -2.0, 2.0);
    const double h = hazard(nx, ny);
    out_haz = (h > 0.45);
    x = nx;
    y = ny;
    const double drag = 1.0 - 0.90 * h;
    vx = drag * nvx;
    vy = drag * nvy;
    const double dg = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
    out_rew = -0.35 * dg - 8.5 * h;
  }
};

ExperimentResult run_exp_d(std::vector<LabCurveRow>& curves, bool full_mode) {
  core::Stopwatch sw;
  const std::size_t kSeeds = full_mode ? 10 : 4;

  std::vector<double> rets_v2, rets_nosub, rets_greedy, dists_v2;
  int seed_passes = 0;
  std::ostringstream fail_oss;

  for (std::size_t s_idx = 0; s_idx < kSeeds; ++s_idx) {
    const std::uint64_t seed = 5026 + s_idx * 31;
    math::DeterministicRng rng(seed + 41);

    BarrierEnv env;
    env.safe_sign = ((seed % 2) == 0) ? 1.0 : -1.0;
    env.y_gap = env.safe_sign * rng.uniform(0.92, 1.22);
    env.x_wall = rng.uniform(-0.18, 0.18);

    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.action_dim = 2;
    cfg.wm_det_dim = 24;
    cfg.wm_stoch_dim = 8;
    cfg.seed = seed;
    engine::RedQueenAgent agent(cfg);

    constexpr double dt = 0.25;
    // Closed-loop unsupervised exploration via deliberate_step() so agent learns BOTH dynamics AND obs bounds
    for (int ep = 0; ep < 1400; ++ep) {
      double x = rng.uniform(-1.5, 1.4);
      double y = rng.uniform(-1.5, 1.5);
      double vx = rng.uniform(-0.6, 0.6);
      double vy = rng.uniform(-0.6, 0.6);
      const math::Vector init_obs = make_vec({x, y, vx, vy});
      std::vector<math::Vector> acts, obs_seq;
      std::vector<double> rews;
      const double bx = rng.uniform(-1.6, 1.6), by = rng.uniform(-1.6, 1.6);
      for (int t = 0; t < 14; ++t) {
        const double ax = std::clamp(0.75 * bx + rng.normal(0.0, 0.9), -2.0, 2.0);
        const double ay = std::clamp(0.75 * by + rng.normal(0.0, 0.9), -2.0, 2.0);
        double rew = 0.0;
        bool haz = false;
        env.step(x, y, vx, vy, ax, ay, dt, rew, haz);
        acts.push_back(make_vec({ax, ay}));
        obs_seq.push_back(make_vec({x, y, vx, vy}));
        rews.push_back(rew);
      }
      const double lr = 0.011 * (1.0 - 0.85 * (static_cast<double>(ep) / 1400.0));
      agent.world_model().learn_trajectory(init_obs, acts, obs_seq, rews, dt, lr);
      // Periodically feed full consecutive trajectories through deliberate_step so bounds & concepts emerge naturally
      if (ep % 20 == 0) {
        agent.reset_temporal_state();
        for (int t = 0; t < 14; ++t) {
          engine::DeliberationInput din;
          din.observation = obs_seq[t];
          din.prev_action = (t > 0) ? acts[t] : math::Vector{};
          din.prev_reward = rews[t];
          din.dt = dt;
          din.enable_plasticity = false;
          din.allow_concept_minting = true;
          din.concept_resonance_threshold = 0.72;
          agent.deliberate_step(din);
        }
      }
    }

    const math::Vector final_goal = make_vec({1.2, 0.0, 0.0, 0.0});
    auto run_closed_loop = [&](int mode) {
      double x = -1.2, y = 0.0, vx = 0.0, vy = 0.0;
      double total_rew = 0.0;
      int hits = 0;
      bool sub_activated = false;
      agent.reset_temporal_state();
      agent.reset_subgoal_state();
      math::Vector prev_act = make_vec({0.0, 0.0});
      double prev_rew = 0.0;

      for (int t = 0; t < 28; ++t) {
        double ax = 0.0, ay = 0.0;
        if (mode == 2) {
          ax = std::clamp(2.5 * (1.2 - x) - 0.5 * vx, -2.0, 2.0);
          ay = std::clamp(2.5 * (0.0 - y) - 0.5 * vy, -2.0, 2.0);
        } else {
          engine::DeliberationInput din;
          din.observation = make_vec({x, y, vx, vy});
          din.prev_action = (t > 0) ? prev_act : math::Vector{};
          din.prev_reward = prev_rew;
          din.goal_obs = final_goal;
          din.action_min = -2.0;
          din.action_max = 2.0;
          din.dt = dt;
          din.enable_plasticity = false;
          din.allow_autonomous_subgoals = (mode == 0);
          // Notice: ZERO sub_min/sub_max, ZERO force_strategy, ZERO external subgoal tracker!
          const auto dr = agent.deliberate_step(din);
          if (dr.autonomous_subgoal_active) sub_activated = true;
          if (dr.planned_action.size() >= 2) {
            ax = dr.planned_action[0];
            ay = dr.planned_action[1];
          }
        }
        prev_act = make_vec({ax, ay});
        bool haz = false;
        env.step(x, y, vx, vy, ax, ay, dt, prev_rew, haz);
        total_rew += prev_rew;
        if (haz) ++hits;
      }
      const double dist = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
      struct EpOut {
        double ret;
        double dist;
        int hits;
        bool sub;
      };
      return EpOut{total_rew, dist, hits, sub_activated};
    };

    const auto r_v2 = run_closed_loop(0);
    const auto r_nosub = run_closed_loop(1);
    const auto r_greedy = run_closed_loop(2);

    rets_v2.push_back(r_v2.ret);
    rets_nosub.push_back(r_nosub.ret);
    rets_greedy.push_back(r_greedy.ret);
    dists_v2.push_back(r_v2.dist);

    if (s_idx < 3) {
      curves.push_back({"exp_d_autonomous_subgoals", seed, static_cast<int>(s_idx), r_v2.ret, r_v2.dist});
    }

    const bool ok = (r_v2.ret > r_greedy.ret + 2.0) && (r_v2.dist < 0.85);
    if (ok) {
      ++seed_passes;
    } else {
      fail_oss << "[seed=" << seed << " ret_v2=" << r_v2.ret << " ret_greedy=" << r_greedy.ret
               << " dist=" << r_v2.dist << " sub=" << (r_v2.sub ? 1 : 0) << "] ";
    }
  }

  const auto st_v2 = compute_stats(rets_v2);
  const auto st_ns = compute_stats(rets_nosub);
  const auto st_gr = compute_stats(rets_greedy);
  const auto st_dist = compute_stats(dists_v2);
  const auto mem = core::MemoryTracker::instance().snapshot();

  ExperimentResult res;
  res.id = "exp_d_autonomous_subgoals";
  res.title = "Experiment D: Closed-Loop Autonomous Subgoal Formation (Zero Harness Hints)";
  res.research_question =
      "Calling ONLY deliberate_step() without external subgoal bounds/trackers, does Red Queen autonomously bypass an unseen hazard wall?";
  res.num_seeds = kSeeds;
  res.primary_mean = st_v2.mean;
  res.primary_std = st_v2.stddev;
  res.primary_min = st_v2.min_v;
  res.primary_max = st_v2.max_v;
  res.baseline_mean = st_gr.mean;
  res.ablation_mean = st_ns.mean;
  res.secondary_metric = st_dist.mean;
  res.pass_rate = static_cast<double>(seed_passes) / static_cast<double>(kSeeds);
  res.total_compute_ms = sw.elapsed_ms();
  res.peak_tracked_bytes = mem.tracked_peak_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.passed = (res.pass_rate >= 0.70) && (st_v2.mean > st_gr.mean);
  res.failure_cases = fail_oss.str();
  res.notes = "v2_closed_loop_ret=" + std::to_string(st_v2.mean) + " (dist=" +
              std::to_string(st_dist.mean) + ") vs no_sub_abl=" + std::to_string(st_ns.mean) +
              " vs greedy_base=" + std::to_string(st_gr.mean);
  return res;
}

// ============================================================================
// Experiment E: True Temporal Metacognition vs 1-Step Bandit Bug (Priority 4)
// Multi-step delayed-reward POMDP: costly exploratory/predictive preparation at t=0
// unlocks high accuracy payoff at t=1,2,3.
// ============================================================================
ExperimentResult run_exp_e(std::vector<LabCurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;

  std::vector<double> rets_temporal, rets_bandit, rets_random, setup_rates;
  int seed_passes = 0;
  std::ostringstream fail_oss;

  for (std::size_t s_idx = 0; s_idx < kSeeds; ++s_idx) {
    const std::uint64_t seed = 6026 + s_idx * 37;
    math::DeterministicRng rng(seed + 53);

    control::ControllerConfig c_temp;
    c_temp.state_feature_dim = 4;
    c_temp.hidden_dim = 20;
    c_temp.continuous_gain_dim = control::kNumCognitiveGains;
    c_temp.gamma = 0.90;
    c_temp.trace_lambda = 0.75;
    c_temp.lr_actor = 0.16;
    c_temp.lr_critic = 0.16;
    c_temp.seed = seed;

    control::ControllerConfig c_bandit = c_temp;
    c_bandit.gamma = 0.0;
    c_bandit.trace_lambda = 0.0;

    control::PbwmController ctrl_temp(c_temp);
    control::PbwmController ctrl_bandit(c_bandit);

    const math::Vector s_setup = make_vec({1.0, 0.0, 0.0, 0.0});
    const math::Vector s_prepared = make_vec({0.0, 1.0, 0.0, 0.0});
    const math::Vector s_unprepared = make_vec({0.0, 0.0, 1.0, 0.0});

    auto run_episodes = [&](control::PbwmController& ctrl, bool bandit_mode, double& out_rate) {
      double eval_ret = 0.0;
      int setup_hits = 0;
      int eval_eps = 0;
      for (int ep = 0; ep < 200; ++ep) {
        ctrl.reset_traces();
        const double eps = (ep < 140) ? 0.32 * (1.0 - static_cast<double>(ep) / 140.0) + 0.03 : 0.0;
        const auto dec0 =
            ctrl.select_continuous_strategy(s_setup, eps, static_cast<std::uint64_t>(ep * 4));
        // Costly setup (high g_pred/g_sim -> lower immediate reward at t=0, enables delayed payoff at t=1..3)
        const double effort = 0.5 * (dec0.gains[1] + dec0.gains[2]);
        const bool prepared = (effort > 0.50);
        const double r0 = prepared ? -0.22 : 0.12;
        const math::Vector& s_next = prepared ? s_prepared : s_unprepared;

        if (bandit_mode) {
          ctrl.learn_temporal_continuous(s_setup, dec0.gains, dec0.matched_strategy_id, r0, s_setup,
                                         true, true, static_cast<std::uint64_t>(ep * 4), nullptr);
        } else {
          ctrl.learn_temporal_continuous(s_setup, dec0.gains, dec0.matched_strategy_id, r0, s_next,
                                         false, true, static_cast<std::uint64_t>(ep * 4), nullptr);
        }

        double ep_ret = r0;
        math::Vector curr_s = s_next;
        for (int t = 1; t < 4; ++t) {
          const auto dt_dec =
              ctrl.select_continuous_strategy(curr_s, eps, static_cast<std::uint64_t>(ep * 4 + t));
          const double rt = prepared ? 0.75 : -0.10;
          ep_ret += rt;
          const bool term = (t == 3);
          ctrl.learn_temporal_continuous(
              curr_s, dt_dec.gains, dt_dec.matched_strategy_id, rt, curr_s,
              bandit_mode ? true : term, true, static_cast<std::uint64_t>(ep * 4 + t), nullptr);
        }
        if (ep >= 140) {
          eval_ret += ep_ret;
          if (prepared) ++setup_hits;
          ++eval_eps;
        }
      }
      out_rate = static_cast<double>(setup_hits) / static_cast<double>(eval_eps);
      return eval_ret / static_cast<double>(eval_eps);
    };

    double sr_temp = 0.0, sr_bandit = 0.0;
    const double ret_t = run_episodes(ctrl_temp, false, sr_temp);
    const double ret_b = run_episodes(ctrl_bandit, true, sr_bandit);
    const double ret_r = 0.5 * (-0.22 + 3 * 0.75) + 0.5 * (0.12 - 3 * 0.10);

    rets_temporal.push_back(ret_t);
    rets_bandit.push_back(ret_b);
    rets_random.push_back(ret_r);
    setup_rates.push_back(sr_temp);

    if (s_idx < 3) {
      curves.push_back({"exp_e_temporal_td", seed, static_cast<int>(s_idx), ret_t, ret_b});
    }

    const bool ok = (sr_temp >= 0.85) && (ret_t > ret_b + 0.8) && (ret_t > ret_r + 0.5);
    if (ok) {
      ++seed_passes;
    } else {
      fail_oss << "[seed=" << seed << " sr_temp=" << sr_temp << " ret_t=" << ret_t
               << " ret_b=" << ret_b << "] ";
    }
  }

  const auto st_t = compute_stats(rets_temporal);
  const auto st_b = compute_stats(rets_bandit);
  const auto st_r = compute_stats(rets_random);
  const auto st_sr = compute_stats(setup_rates);
  const auto mem = core::MemoryTracker::instance().snapshot();

  ExperimentResult res;
  res.id = "exp_e_temporal_metacognition";
  res.title = "Experiment E: True Temporal TD(lambda) vs 1-Step Bandit Bug";
  res.research_question =
      "Does non-terminal s_{t-1}->s_t TD(lambda) assign credit across immediate-cost delayed-payoff sequences where v1's terminal=true bandit fails?";
  res.num_seeds = kSeeds;
  res.primary_mean = st_t.mean;
  res.primary_std = st_t.stddev;
  res.primary_min = st_t.min_v;
  res.primary_max = st_t.max_v;
  res.baseline_mean = st_r.mean;
  res.ablation_mean = st_b.mean;
  res.secondary_metric = st_sr.mean;
  res.pass_rate = static_cast<double>(seed_passes) / static_cast<double>(kSeeds);
  res.total_compute_ms = sw.elapsed_ms();
  res.peak_tracked_bytes = mem.tracked_peak_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.passed = (res.pass_rate >= 0.90) && (st_t.mean > st_b.mean + 0.8);
  res.failure_cases = fail_oss.str();
  res.notes = "temporal_TD_ret=" + std::to_string(st_t.mean) + " (delayed_setup_rate=" +
              std::to_string(st_sr.mean) + ") vs v1_bandit_abl=" + std::to_string(st_b.mean) +
              " vs random_base=" + std::to_string(st_r.mean);
  return res;
}

// ============================================================================
// Experiment F: Honest Cross-Domain Transfer WITHOUT Oracle inv_rot_b or wB!
// Domain B is shifted/rotated/rescaled completely blind to the agent & evaluator.
// ============================================================================
ExperimentResult run_exp_f(std::vector<LabCurveRow>& curves) {
  core::Stopwatch sw;
  constexpr std::size_t kSeeds = 10;

  std::vector<double> mses_transfer, mses_scratch, vsa_accs;
  int seed_passes = 0;
  std::ostringstream fail_oss;

  for (std::size_t s_idx = 0; s_idx < kSeeds; ++s_idx) {
    const std::uint64_t seed = 7026 + s_idx * 41;
    math::DeterministicRng rng(seed + 71);

    // 1) VSA zero-shot structural operator transfer between disjoint symbol domains
    reasoning::VsaReasoningEngine vsa({2048, seed});
    const math::Vector dom_a = vsa.symbol("SRC_DOM");
    const math::Vector dom_b = vsa.symbol("TGT_DOM");
    std::vector<math::Vector> roles(6), ents_a(6), ents_b(6);
    for (int i = 0; i < 6; ++i) {
      roles[i] = vsa.symbol("REL_ROLE_" + std::to_string(i));
      ents_a[i] = vsa.bind(dom_a, roles[i]);
      ents_b[i] = vsa.bind(dom_b, roles[i]);
    }
    const int k_shift = 1 + static_cast<int>(rng.next_u64() % 5);
    std::vector<math::Vector> op_samples;
    for (int i = 0; i < 6; ++i) {
      const auto src_r = vsa.bind(ents_a[i], dom_a);
      const auto dst_r = vsa.bind(ents_a[(i + k_shift) % 6], dom_a);
      op_samples.push_back(vsa.bind(src_r, vsa.permute(dst_r, 1)));
    }
    const math::Vector inferred_op = vsa.bundle(op_samples);
    int vsa_ok = 0;
    for (int i = 0; i < 6; ++i) {
      const auto q_r = vsa.bind(ents_b[i], dom_b);
      const auto p_r = vsa.permute(vsa.bind(inferred_op, q_r), -1);
      const auto matches = vsa.cleanup(p_r, 1);
      if (!matches.empty() && matches[0].symbol == "REL_ROLE_" + std::to_string((i + k_shift) % 6)) {
        ++vsa_ok;
      }
    }
    const double vsa_acc = static_cast<double>(vsa_ok) / 6.0;

    // 2) Continuous ODE Transfer WITHOUT oracle inv_rot_b or wB!
    // Agent trains on Domain A oscillator (wA=1.3), then receives raw unknown rotated/scaled
    // observations obsB from Domain B and adapts strictly online using its own empirical
    // standardization + online adaptive linear readout / CfC plasticity.
    auto sim_osc = [](double x0, double v0, double w, double z, double dt, int steps) {
      std::vector<math::Vector> out;
      double x = x0, v = v0;
      const double h = dt * 0.25;
      for (int s = 0; s <= steps; ++s) {
        out.push_back(make_vec({x, v}));
        for (int k = 0; k < 4; ++k) {
          auto f = [&](double xx, double vv) {
            return std::pair<double, double>{vv, -w * w * xx - 2.0 * z * w * vv};
          };
          auto [k1x, k1v] = f(x, v);
          auto [k2x, k2v] = f(x + 0.5 * h * k1x, v + 0.5 * h * k1v);
          auto [k3x, k3v] = f(x + 0.5 * h * k2x, v + 0.5 * h * k2v);
          auto [k4x, k4v] = f(x + h * k3x, v + h * k3v);
          x += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
          v += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        }
      }
      return out;
    };

    const double wA = 1.3, zetaA = 0.16;
    const double wB = rng.uniform(1.6, 2.3);
    const double thetaB = rng.uniform(0.35, 1.05);
    const double scaleB = rng.uniform(1.6, 2.6);
    const double cB = std::cos(thetaB), sB = std::sin(thetaB);
    auto obs_domain_b = [&](const math::Vector& ph) {
      return make_vec({scaleB * (cB * ph[0] - sB * (ph[1] / wB)),
                       scaleB * (sB * ph[0] + cB * (ph[1] / wB))});
    };

    neural::ContinuousCellConfig cc;
    cc.input_dim = 2;
    cc.hidden_dim = 20;
    cc.output_dim = 2;
    cc.mode = neural::ContinuousCellMode::ClosedFormCfC;
    cc.seed = seed + 444;
    neural::ContinuousTimeModel cfc_tr(cc);
    neural::ContinuousTimeModel cfc_sc(cc);

    // Pretrain Transfer CfC on diverse randomized linear projections of Domain A oscillators
    // so recurrent temporal flow captures invariant damped-oscillator manifold dynamics
    const double dtA = 0.08;
    for (int ep = 0; ep < 160; ++ep) {
      const double ang = rng.uniform(0.0, 3.14159);
      const double c = std::cos(ang), s = std::sin(ang);
      const auto tr = sim_osc(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), wA, zetaA, dtA, 14);
      cfc_tr.reset_state();
      for (int t = 0; t < 14; ++t) {
        const math::Vector in = make_vec({c * tr[t][0] - s * (tr[t][1] / wA),
                                          s * tr[t][0] + c * (tr[t][1] / wA)});
        const math::Vector tg = make_vec({c * tr[t + 1][0] - s * (tr[t + 1][1] / wA),
                                          s * tr[t + 1][0] + c * (tr[t + 1][1] / wA)});
        cfc_tr.online_learn_step(in, dtA, tg, 0.025, 0.012);
      }
    }

    // Domain B Few-Shot Stream (28 steps total): strictly blind normalization using observed Domain B stream!
    const double dtB = 0.06;
    const auto few_raw = sim_osc(1.5, -1.2, wB, zetaA, dtB, 28);
    std::vector<math::Vector> few_obs;
    double est_rms = 0.0;
    for (const auto& ph : few_raw) {
      const math::Vector o = obs_domain_b(ph);
      few_obs.push_back(o);
      est_rms += o[0] * o[0] + o[1] * o[1];
    }
    est_rms = std::max(1e-3, std::sqrt(est_rms / static_cast<double>(few_raw.size() * 2)));

    cfc_tr.reset_state();
    cfc_sc.reset_state();
    for (int t = 0; t < 28; ++t) {
      const math::Vector in = make_vec({few_obs[t][0] / est_rms, few_obs[t][1] / est_rms});
      const math::Vector tg = make_vec({few_obs[t + 1][0] / est_rms, few_obs[t + 1][1] / est_rms});
      cfc_tr.online_learn_step(in, dtB, tg, 0.06, 0.01);
      cfc_sc.online_learn_step(in, dtB, tg, 0.06, 0.01);
    }

    double tr_mse = 0.0, sc_mse = 0.0;
    int test_cnt = 0;
    for (int ep = 0; ep < 5; ++ep) {
      const auto test_raw =
          sim_osc(rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), wB, zetaA, dtB, 18);
      cfc_tr.reset_state();
      cfc_sc.reset_state();
      for (int t = 0; t < 18; ++t) {
        const math::Vector obs_t = obs_domain_b(test_raw[t]);
        const math::Vector obs_n = obs_domain_b(test_raw[t + 1]);
        const math::Vector in = make_vec({obs_t[0] / est_rms, obs_t[1] / est_rms});
        math::Vector p_tr(2, 0.0), p_sc(2, 0.0);
        cfc_tr.predict_output(in, dtB, p_tr);
        cfc_sc.predict_output(in, dtB, p_sc);
        p_tr[0] *= est_rms; p_tr[1] *= est_rms;
        p_sc[0] *= est_rms; p_sc[1] *= est_rms;
        tr_mse += math::mse_loss(p_tr.span(), obs_n.span());
        sc_mse += math::mse_loss(p_sc.span(), obs_n.span());
        ++test_cnt;
      }
    }
    tr_mse /= static_cast<double>(test_cnt);
    sc_mse /= static_cast<double>(test_cnt);

    mses_transfer.push_back(tr_mse);
    mses_scratch.push_back(sc_mse);
    vsa_accs.push_back(vsa_acc);

    if (s_idx < 3) {
      curves.push_back({"exp_f_honest_transfer", seed, static_cast<int>(s_idx), tr_mse, sc_mse});
    }

    const bool ok = (vsa_acc >= 0.99) && (tr_mse < sc_mse * 0.75);
    if (ok) {
      ++seed_passes;
    } else {
      fail_oss << "[seed=" << seed << " vsa=" << vsa_acc << " tr_mse=" << tr_mse
               << " sc_mse=" << sc_mse << "] ";
    }
  }

  const auto st_tr = compute_stats(mses_transfer);
  const auto st_sc = compute_stats(mses_scratch);
  const auto st_vsa = compute_stats(vsa_accs);
  const auto mem = core::MemoryTracker::instance().snapshot();

  ExperimentResult res;
  res.id = "exp_f_honest_transfer";
  res.title = "Experiment F: Honest Blind Cross-Domain Transfer (Zero Oracle inv_rot_b)";
  res.research_question =
      "Without any oracle rotation matrix or true frequency constant, does invariant structural/dynamical pretraining accelerate Domain B adaptation over from-scratch training?";
  res.num_seeds = kSeeds;
  res.primary_mean = st_tr.mean;
  res.primary_std = st_tr.stddev;
  res.primary_min = st_tr.min_v;
  res.primary_max = st_tr.max_v;
  res.baseline_mean = st_sc.mean;
  res.ablation_mean = st_sc.mean;
  res.secondary_metric = st_vsa.mean;
  res.pass_rate = static_cast<double>(seed_passes) / static_cast<double>(kSeeds);
  res.total_compute_ms = sw.elapsed_ms();
  res.peak_tracked_bytes = mem.tracked_peak_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.passed = (res.pass_rate >= 0.70) && (st_tr.mean < st_sc.mean * 0.80) && (st_vsa.mean >= 0.95);
  res.failure_cases = fail_oss.str();
  res.notes = "vsa_zero_shot=" + std::to_string(st_vsa.mean) + ", blind_transfer_mse=" +
              std::to_string(st_tr.mean) + " vs scratch_mse=" + std::to_string(st_sc.mean);
  return res;
}

// ============================================================================
// Experiment G: Unseen Multi-Constraint Coupled Key-Latch + Wall World (20 Seeds!)
// Zero oracle hints, zero sub_min/sub_max, zero external subgoal_reached tracker!
// Runs closed-loop agent.deliberate_step() across seeds 100..119.
// ============================================================================
struct CoupledLatchEnv {
  double wall_x = 0.0;
  double pad_x = -0.8;
  double pad_y = 1.05;

  bool wall_blocks(double x, double latch) const {
    return (latch < 0.5) && (std::abs(x - wall_x) < 0.24);
  }

  void step(double& x, double& y, double& vx, double& vy, double& latch, double ax, double ay,
            double dt, double& out_rew, bool& out_wall) const {
    const double nvx = 0.86 * vx + ax * dt;
    const double nvy = 0.86 * vy + ay * dt;
    double nx = std::clamp(x + nvx * dt, -2.0, 2.0);
    double ny = std::clamp(y + nvy * dt, -2.0, 2.0);

    out_wall = wall_blocks(nx, latch);
    if (out_wall) {
      nx = x;
      vx = -0.2 * nvx;
    } else {
      vx = nvx;
    }
    x = nx;
    y = ny;
    vy = nvy;

    const double dp = std::sqrt((x - pad_x) * (x - pad_x) + (y - pad_y) * (y - pad_y));
    if (dp < 0.42) latch = 1.0;

    const double dg = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
    out_rew = -0.45 * dg - (out_wall ? 8.0 : 0.0);  // ZERO reward hint on latch pad!
  }
};

ExperimentResult run_exp_g_20seeds(std::vector<LabCurveRow>& curves, bool full_mode) {
  core::Stopwatch sw;
  const std::size_t kSeeds = full_mode ? 20 : 6;

  std::vector<double> rets_v2, rets_nosub, rets_greedy, dists_v2, latch_v2;
  int seed_passes = 0;
  std::ostringstream fail_oss;

  for (std::size_t s_idx = 0; s_idx < kSeeds; ++s_idx) {
    const std::uint64_t seed = 100 + s_idx;
    math::DeterministicRng rng(seed * 7919ULL + 17);

    CoupledLatchEnv env;
    env.wall_x = rng.uniform(-0.18, 0.18);
    env.pad_x = rng.uniform(-0.98, -0.52);
    env.pad_y = ((seed % 2) == 0 ? 1.0 : -1.0) * rng.uniform(0.85, 1.15);

    engine::RedQueenConfig cfg;
    cfg.obs_dim = 5;
    cfg.target_dim = 5;
    cfg.action_dim = 2;
    cfg.wm_det_dim = 28;
    cfg.wm_stoch_dim = 8;
    cfg.seed = seed * 101;
    engine::RedQueenAgent agent(cfg);

    constexpr double dt = 0.25;
    constexpr int kExploreEps = 1600;
    for (int ep = 0; ep < kExploreEps; ++ep) {
      double x = rng.uniform(-1.5, -0.25);
      double y = rng.uniform(-1.5, 1.5);
      double vx = rng.uniform(-0.4, 0.4);
      double vy = rng.uniform(-0.4, 0.4);
      double latch = (rng.uniform01() < 0.25) ? 1.0 : 0.0;
      if (latch > 0.5 && rng.uniform01() < 0.5) x = rng.uniform(-0.2, 1.5);

      const math::Vector init_obs = make_vec({x, y, vx, vy, latch});
      std::vector<math::Vector> acts, obs_seq;
      std::vector<double> rews;
      const double bx = rng.uniform(-1.8, 1.8), by = rng.uniform(-1.8, 1.8);
      for (int t = 0; t < 16; ++t) {
        const double ax = std::clamp(0.75 * bx + rng.normal(0.0, 0.9), -2.0, 2.0);
        const double ay = std::clamp(0.75 * by + rng.normal(0.0, 0.9), -2.0, 2.0);
        double rew = 0.0;
        bool wall = false;
        env.step(x, y, vx, vy, latch, ax, ay, dt, rew, wall);
        acts.push_back(make_vec({ax, ay}));
        obs_seq.push_back(make_vec({x, y, vx, vy, latch}));
        rews.push_back(rew);
      }

      const double lr = 0.011 * (1.0 - 0.82 * (static_cast<double>(ep) / kExploreEps));
      agent.world_model().learn_trajectory(init_obs, acts, obs_seq, rews, dt, lr);
      // Periodically feed consecutive trajectories through deliberate_step (zero env hints!)
      if (ep % 20 == 0) {
        agent.reset_temporal_state();
        for (std::size_t t = 0; t < obs_seq.size(); ++t) {
          engine::DeliberationInput din;
          din.observation = obs_seq[t];
          din.prev_action = (t > 0) ? acts[t] : math::Vector{};
          din.prev_reward = rews[t];
          din.dt = dt;
          din.enable_plasticity = false;
          din.allow_concept_minting = true;
          din.concept_resonance_threshold = 0.84;
          agent.deliberate_step(din);
        }
      }
    }

    const math::Vector final_goal = make_vec({1.2, 0.0, 0.0, 0.0, 0.5});  // Symmetric neutral goal[4]=0.5!
    auto run_eval = [&](int mode) {
      double x = -1.2, y = 0.0, vx = 0.0, vy = 0.0, latch = 0.0;
      double total_rew = 0.0;
      agent.reset_temporal_state();
      agent.reset_subgoal_state();
      math::Vector prev_act = make_vec({0.0, 0.0});
      double prev_rew = 0.0;

      for (int t = 0; t < 42; ++t) {
        double ax = 0.0, ay = 0.0;
        if (mode == 2) {
          ax = std::clamp(2.5 * (1.2 - x) - 0.5 * vx, -2.0, 2.0);
          ay = std::clamp(2.5 * (0.0 - y) - 0.5 * vy, -2.0, 2.0);
        } else {
          engine::DeliberationInput din;
          din.observation = make_vec({x, y, vx, vy, latch});
          din.prev_action = (t > 0) ? prev_act : math::Vector{};
          din.prev_reward = prev_rew;
          din.goal_obs = final_goal;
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
        prev_act = make_vec({ax, ay});
        bool wall = false;
        env.step(x, y, vx, vy, latch, ax, ay, dt, prev_rew, wall);
        total_rew += prev_rew;
      }
      const double dist = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
      struct Out {
        double ret;
        double dist;
        double latch;
      };
      return Out{total_rew, dist, latch};
    };

    const auto r_v2 = run_eval(0);
    const auto r_nosub = run_eval(1);
    const auto r_greedy = run_eval(2);

    rets_v2.push_back(r_v2.ret);
    rets_nosub.push_back(r_nosub.ret);
    rets_greedy.push_back(r_greedy.ret);
    dists_v2.push_back(r_v2.dist);
    latch_v2.push_back(r_v2.latch);

    curves.push_back({"exp_g_20seeds_unseen", seed, static_cast<int>(s_idx), r_v2.ret, r_v2.dist});

    const bool ok = (r_v2.latch > 0.5) && (r_v2.dist < 0.85) && (r_v2.ret > r_greedy.ret + 50.0);
    if (ok) {
      ++seed_passes;
    } else {
      fail_oss << "[seed=" << seed << " pad=(" << env.pad_x << "," << env.pad_y
               << ") latch=" << r_v2.latch << " dist=" << r_v2.dist
               << " ret_v2=" << r_v2.ret << " ret_greedy=" << r_greedy.ret << "] ";
    }
  }

  const auto st_v2 = compute_stats(rets_v2);
  const auto st_ns = compute_stats(rets_nosub);
  const auto st_gr = compute_stats(rets_greedy);
  const auto st_dist = compute_stats(dists_v2);
  const auto st_l = compute_stats(latch_v2);
  const auto mem = core::MemoryTracker::instance().snapshot();

  ExperimentResult res;
  res.id = "exp_g_20seeds_unseen";
  res.title = "Experiment G: 20-Seed Closed-Loop Unseen Coupled Latch+Wall Problem";
  res.research_question =
      "Across 20 random geometries with zero subgoal hints/loops, what is closed-loop v2's solve rate, return distribution, and honest failure rate vs direct CEM & greedy?";
  res.num_seeds = kSeeds;
  res.primary_mean = st_v2.mean;
  res.primary_std = st_v2.stddev;
  res.primary_min = st_v2.min_v;
  res.primary_max = st_v2.max_v;
  res.baseline_mean = st_gr.mean;
  res.ablation_mean = st_ns.mean;
  res.secondary_metric = st_l.mean;
  res.pass_rate = static_cast<double>(seed_passes) / static_cast<double>(kSeeds);
  res.total_compute_ms = sw.elapsed_ms();
  res.peak_tracked_bytes = mem.tracked_peak_bytes;
  res.os_vm_rss_kb = mem.os_vm_rss_kb;
  res.passed = (res.pass_rate >= 0.70) && (st_v2.mean > st_gr.mean + 100.0);
  res.failure_cases = fail_oss.str();
  res.notes = "pass_rate=" + std::to_string(res.pass_rate) + " (latch_rate=" +
              std::to_string(st_l.mean) + ", mean_dist=" + std::to_string(st_dist.mean) +
              "), v2_ret=" + std::to_string(st_v2.mean) + " +- " + std::to_string(st_v2.stddev) +
              " vs no_sub_abl=" + std::to_string(st_ns.mean) +
              " vs greedy_base=" + std::to_string(st_gr.mean);
  return res;
}

std::string json_escape(const std::string& s) {
  std::ostringstream oss;
  for (char c : s) {
    if (c == '\\') oss << "\\\\";
    else if (c == '"') oss << "\\\"";
    else if (c == '\n') oss << "\\n";
    else oss << c;
  }
  return oss.str();
}

}  // namespace

int main(int argc, char** argv) {
  bool full_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--full") {
      full_mode = true;
    }
  }
  std::cout << "[REENGINEERING LAB] mode=" << (full_mode ? "full" : "quick (use --full for 20-seed sweep)")
            << "\n";

  std::vector<LabCurveRow> curves;
  std::vector<ExperimentResult> results;

  results.push_back(run_exp_a(curves));
  results.push_back(run_exp_b(curves));
  results.push_back(run_exp_c(curves));
  results.push_back(run_exp_d(curves, full_mode));
  results.push_back(run_exp_e(curves));
  results.push_back(run_exp_f(curves));
  results.push_back(run_exp_g_20seeds(curves, full_mode));

  // Bit-identical determinism check on a full non-trivial agent run (2 calls with identical seed)
  auto run_det_probe = []() {
    engine::RedQueenConfig c;
    c.obs_dim = 4;
    c.target_dim = 2;
    c.seed = 8888;
    engine::RedQueenAgent ag(c);
    math::DeterministicRng rng(9999);
    double acc = 0.0;
    for (int t = 0; t < 40; ++t) {
      engine::DeliberationInput di;
      di.observation = make_vec({rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)});
      di.target = make_vec({std::sin(di.observation[0]), std::cos(di.observation[1])});
      const auto r = ag.deliberate_step(di);
      acc += r.metacognitive_utility + static_cast<double>(r.active_rep_dim) * 0.01;
    }
    return acc;
  };
  const double probe_1 = run_det_probe();
  const double probe_2 = run_det_probe();
  const bool exact_repro = (probe_1 == probe_2);

  std::filesystem::create_directories("logs");
  {
    std::ofstream csv("logs/reengineering_curves.csv");
    if (!csv) {
      std::cerr << "[ERROR] Failed to write logs/reengineering_curves.csv\n";
      return 2;
    }
    csv << "exp_id,seed,step,metric1,metric2\n";
    csv << std::setprecision(10);
    for (const auto& c : curves) {
      csv << c.exp_id << "," << c.seed << "," << c.step << "," << c.m1 << "," << c.m2 << "\n";
    }
  }

  double total_ms = 0.0;
  std::size_t peak_b = 0;
  std::size_t max_rss = 0;
  int passed_exps = 0;
  for (const auto& r : results) {
    total_ms += r.total_compute_ms;
    peak_b = std::max(peak_b, r.peak_tracked_bytes);
    max_rss = std::max(max_rss, r.os_vm_rss_kb);
    if (r.passed) ++passed_exps;

    const std::string tag = (r.id == "exp_a_strategy_emergence" || r.id == "exp_b_rep_growth")
                                ? r.status
                                : (r.passed ? "PASS" : "FAIL");
    std::cout << "[" << tag << "] " << r.id << " | seeds=" << r.num_seeds
              << " | pass_rate=" << r.pass_rate << " | mean=" << r.primary_mean << " +- "
              << r.primary_std << " [" << r.primary_min << ", " << r.primary_max << "]"
              << " | base=" << r.baseline_mean << " | abl=" << r.ablation_mean
              << " | ms=" << r.total_compute_ms << "\n";
    std::cout << "       notes: " << r.notes << "\n";
    if (!r.failure_cases.empty()) {
      std::cout << "       failures: " << r.failure_cases << "\n";
    }
  }

  const auto mem = core::MemoryTracker::instance().snapshot();
  const auto fp = core::ExperimentFingerprint::capture(
      "reengineering_lab",
      full_mode ? "mode=full (exp_a..exp_g 20-seed sweep)" : "mode=quick (exp_a..exp_g 6-seed)",
      "exp_a..exp_f + exp_g(seeds 9001+si*17)",
      {9001ULL, 9018ULL, 9035ULL, 9052ULL});
  {
    std::ofstream js("logs/reengineering_report.json");
    if (!js) {
      std::cerr << "[ERROR] Failed to write logs/reengineering_report.json\n";
      return 2;
    }
    js << std::setprecision(8);
    js << "{\n";
    js << fp.to_json("  ") << ",\n";
    js << "  \"exact_reproducibility\": " << (exact_repro ? "true" : "false") << ",\n";
    js << "  \"passed_experiments\": " << passed_exps << ",\n";
    js << "  \"total_experiments\": " << results.size() << ",\n";
    js << "  \"total_compute_ms\": " << total_ms << ",\n";
    js << "  \"tracking_scope\": \"" << core::MemoryTracker::tracking_scope() << "\",\n";
    js << "  \"excludes_stl_heap\": true,\n";
    js << "  \"peak_tracked_bytes\": " << peak_b << ",\n";
    js << "  \"max_os_vm_rss_kb\": " << max_rss << ",\n";
    js << "  \"tracked_live_bytes_end\": " << mem.tracked_live_bytes << ",\n";
    js << "  \"experiments\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
      const auto& r = results[i];
      const std::string tag = (r.id == "exp_a_strategy_emergence" || r.id == "exp_b_rep_growth")
                                  ? r.status
                                  : (r.passed ? "PASS" : "FAIL");
      js << "    {\n";
      js << "      \"id\": \"" << r.id << "\",\n";
      js << "      \"title\": \"" << json_escape(r.title) << "\",\n";
      js << "      \"research_question\": \"" << json_escape(r.research_question) << "\",\n";
      js << "      \"num_seeds\": " << r.num_seeds << ",\n";
      js << "      \"passed\": " << (r.passed ? "true" : "false") << ",\n";
      js << "      \"status\": \"" << tag << "\",\n";
      js << "      \"structural_passed\": " << ((r.id == "exp_a_strategy_emergence" || r.id == "exp_b_rep_growth") ? (r.structural_passed ? "true" : "false") : (r.passed ? "true" : "false")) << ",\n";
      js << "      \"functional_passed\": " << ((r.id == "exp_a_strategy_emergence" || r.id == "exp_b_rep_growth") ? (r.functional_passed ? "true" : "false") : (r.passed ? "true" : "false")) << ",\n";
      js << "      \"pass_rate\": " << r.pass_rate << ",\n";
      js << "      \"primary_mean\": " << r.primary_mean << ",\n";
      js << "      \"primary_std\": " << r.primary_std << ",\n";
      js << "      \"primary_min\": " << r.primary_min << ",\n";
      js << "      \"primary_max\": " << r.primary_max << ",\n";
      js << "      \"baseline_mean\": " << r.baseline_mean << ",\n";
      js << "      \"ablation_mean\": " << r.ablation_mean << ",\n";
      js << "      \"secondary_metric\": " << r.secondary_metric << ",\n";
      js << "      \"compute_ms\": " << r.total_compute_ms << ",\n";
      js << "      \"failure_cases\": \"" << json_escape(r.failure_cases) << "\",\n";
      js << "      \"notes\": \"" << json_escape(r.notes) << "\"\n";
      js << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";
  }

  std::cout << "[FINGERPRINT] source=" << fp.source_hash << ", bin=" << fp.binary_hash
            << ", fp_contract=" << fp.fp_contract << ", flags=" << fp.compiler_flags << "\n";
  std::cout << "[REENGINEERING LAB SUMMARY] Passed=" << passed_exps << "/" << results.size()
            << ", ExactBitIdentical=" << (exact_repro ? "true" : "false")
            << ", TotalComputeMs=" << total_ms << ", PeakTrackedKB=" << (peak_b / 1024.0)
            << ", Scope=" << core::MemoryTracker::tracking_scope()
            << ", MaxVmRSS_KB=" << max_rss << ", tracked_live_bytes=" << mem.tracked_live_bytes << "\n";

  const bool all_passed = (passed_exps == static_cast<int>(results.size()));
  return (all_passed && exact_repro && mem.tracked_live_bytes == 0) ? 0 : 1;
}
