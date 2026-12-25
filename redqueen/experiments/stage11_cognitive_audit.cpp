#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;

namespace {

math::Vector make_vec(std::initializer_list<double> vals) {
  math::Vector v(vals.size());
  std::size_t i = 0;
  for (double x : vals) {
    v[i++] = x;
  }
  return v;
}

struct Stage11Result {
  std::string id;
  std::string pillar;
  std::string condition;
  double primary_metric = 0.0;
  double baseline_metric = 0.0;
  double ablation_metric = 0.0;
  double unseen_score = 0.0;
  double compute_ms = 0.0;
  std::size_t peak_tracked_bytes = 0;
  std::size_t os_vm_rss_kb = 0;
  bool passed = false;
  std::string notes;
};

struct CurvePoint {
  std::string id;
  int step = 0;
  double metric_a = 0.0;
  double metric_b = 0.0;
};

// =========================================================================
// 11.1 Emergent Concept Formation (Unsupervised, No Pre-registered Labels)
// =========================================================================
Stage11Result run_exp_11_1(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.latent_dim = 16;
  cfg.seed = seed + 101;
  engine::RedQueenAgent agent(cfg);
  engine::RedQueenAgent ablation_no_mint(cfg);

  math::DeterministicRng rng(seed + 1001);

  constexpr std::size_t K = 4;
  std::vector<math::Vector> centers(K, math::Vector(4, 0.0));
  std::vector<math::Vector> targets(K, math::Vector(2, 0.0));
  for (std::size_t k = 0; k < K; ++k) {
    const double s = (k % 2 == 0) ? 1.8 : -1.8;
    const double offset = rng.uniform(-0.25, 0.25);
    centers[k][k] = s + offset;
    centers[k][(k + 1) % 4] = 0.45 * ((k < 2) ? 1.0 : -1.0);
    targets[k][0] = std::tanh(0.6 * centers[k][0] - 0.5 * centers[k][1]);
    targets[k][1] = std::tanh(0.5 * centers[k][2] + 0.6 * centers[k][3]);
  }

  for (int step = 0; step < 120; ++step) {
    const std::size_t k = static_cast<std::size_t>(rng.next_u64() % K);
    math::Vector obs(4);
    for (std::size_t d = 0; d < 4; ++d) {
      obs[d] = centers[k][d] + rng.normal(0.0, 0.14);
    }

    engine::DeliberationInput in;
    in.observation = obs;
    in.target = targets[k];
    in.dt = 0.1;
    in.base_lr = 0.05;
    in.allow_concept_minting = true;
    in.concept_resonance_threshold = 0.78;
    in.force_strategy = true;
    in.forced_strategy = engine::CognitiveStrategy::PredictiveInference;
    const auto res = agent.deliberate_step(in);

    in.allow_concept_minting = false;
    ablation_no_mint.deliberate_step(in);

    if (step % 20 == 19) {
      curves.push_back({"exp_11_1", step + 1, static_cast<double>(agent.discovered_concepts().size()),
                        res.base_cycle.prediction_mse});
    }
  }

  const std::size_t num_concepts = agent.discovered_concepts().size();
  std::vector<std::vector<std::size_t>> contingency(
      std::max<std::size_t>(1, num_concepts), std::vector<std::size_t>(K, 0));
  double unseen_mse = 0.0;
  double abl_mse = 0.0;
  constexpr int N_TEST = 80;
  for (int i = 0; i < N_TEST; ++i) {
    const std::size_t k = static_cast<std::size_t>(i % static_cast<int>(K));
    math::Vector obs(4);
    for (std::size_t d = 0; d < 4; ++d) {
      obs[d] = centers[k][d] + rng.normal(0.0, 0.15);
    }
    engine::DeliberationInput in;
    in.observation = obs;
    in.target = targets[k];
    in.enable_plasticity = false;
    in.allow_concept_minting = false;
    in.concept_resonance_threshold = 0.78;
    in.force_strategy = true;
    in.forced_strategy = engine::CognitiveStrategy::PredictiveInference;

    const auto r_ag = agent.deliberate_step(in);
    const auto r_ab = ablation_no_mint.deliberate_step(in);
    unseen_mse += r_ag.base_cycle.prediction_mse;
    abl_mse += r_ab.base_cycle.prediction_mse;
    if (r_ag.has_active_concept && r_ag.active_concept_id < num_concepts) {
      ++contingency[r_ag.active_concept_id][k];
    }
  }
  unseen_mse /= static_cast<double>(N_TEST);
  abl_mse /= static_cast<double>(N_TEST);

  std::size_t correct_cluster_votes = 0;
  for (std::size_t c = 0; c < num_concepts; ++c) {
    std::size_t best_k_cnt = 0;
    for (std::size_t k = 0; k < K; ++k) {
      best_k_cnt = std::max(best_k_cnt, contingency[c][k]);
    }
    correct_cluster_votes += best_k_cnt;
  }
  const double purity = static_cast<double>(correct_cluster_votes) / static_cast<double>(N_TEST);
  const double random_baseline_purity = 1.0 / static_cast<double>(K);
  const std::size_t no_mint_concepts = ablation_no_mint.discovered_concepts().size();

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_1_concept_formation";
  out.pillar = "Concept Formation";
  out.condition = "4 randomized 4D clusters, unlabeled experience, unseen test N=80";
  out.primary_metric = purity;
  out.baseline_metric = random_baseline_purity;
  out.ablation_metric = static_cast<double>(no_mint_concepts);
  out.unseen_score = unseen_mse;
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.passed = (purity >= 0.90) && (num_concepts >= 3 && num_concepts <= 8) &&
               (no_mint_concepts == 0) && (agent.vsa().vocab_size() >= num_concepts);
  std::ostringstream oss;
  oss << "purity=" << purity << ", minted_concepts=" << num_concepts
      << ", vsa_vocab=" << agent.vsa().vocab_size() << ", unseen_mse=" << unseen_mse;
  out.notes = oss.str();
  return out;
}

// =========================================================================
// 11.2 Open-Ended Autonomous Hypothesis Synthesis & Unforced Revision
// =========================================================================
Stage11Result run_exp_11_2(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.seed = seed + 202;

  engine::RedQueenAgent agent_auto(cfg);
  engine::RedQueenAgent agent_poly_only(cfg);
  engine::RedQueenAgent agent_neural_only(cfg);

  math::DeterministicRng rng(seed + 2002);

  // Phase 0: Cubic polynomial law
  const double p0_c0 = rng.uniform(-0.35, 0.35);
  const double p0_c1 = rng.uniform(-0.7, 0.7);
  const double p0_c2 = rng.uniform(-0.4, 0.4);
  const double p0_c3 = (rng.uniform01() > 0.5 ? 1.0 : -1.0) * rng.uniform(0.45, 0.75);

  // Phase 1: Novel Gaussian-damped sinusoidal law (NOT in any hardcoded polynomial/harmonic template)
  const double p1_a0 = rng.uniform(-0.25, 0.25);
  const double p1_a1 = rng.uniform(0.95, 1.35);
  const double p1_b = rng.uniform(0.45, 0.85);
  const double p1_w = rng.uniform(1.8, 2.5);

  // Phase 2: Novel Tanh + Rational law (NOT polynomial, NOT pure harmonic)
  const double p2_k0 = rng.uniform(-0.25, 0.25);
  const double p2_k1 = rng.uniform(0.9, 1.4);
  const double p2_k2 = rng.uniform(1.0, 1.6);
  const double p2_k3 = (rng.uniform01() > 0.5 ? 1.0 : -1.0) * rng.uniform(0.8, 1.3);

  auto eval_true_law = [&](int phase, double x) {
    if (phase == 0) {
      return p0_c0 + p0_c1 * x + p0_c2 * x * x + p0_c3 * x * x * x;
    }
    if (phase == 1) {
      return p1_a0 + p1_a1 * std::exp(-p1_b * x * x) * std::cos(p1_w * x);
    }
    return p2_k0 + (p2_k1 * x) / (1.0 + p2_k2 * x * x) + p2_k3 * std::tanh(1.5 * x);
  };

  std::size_t falsifications = 0;
  std::size_t revisions = 0;
  std::size_t auto_rev_steps = 0;
  bool phase1_symbolic_discovered = false;
  bool phase2_symbolic_discovered = false;

  double auto_post_mse = 0.0;
  double poly_only_post_mse = 0.0;
  double neural_post_mse = 0.0;
  int eval_cnt = 0;

  // Buffers for the programmer-restricted Polynomial-Only ablation baseline
  std::vector<double> poly_xs, poly_ys;
  reasoning::PolynomialHypothesis poly_baseline_hyp;
  bool poly_baseline_fitted = false;
  double poly_err_ema = 0.01;
  int poly_streak = 0;
  reasoning::MathProcessor poly_proc;

  constexpr int TOTAL_STEPS = 225;
  for (int t = 0; t < TOTAL_STEPS; ++t) {
    const int phase = (t < 75) ? 0 : ((t < 150) ? 1 : 2);
    const double x = rng.uniform(-1.5, 1.5);
    const double y = eval_true_law(phase, x) + rng.normal(0.0, 0.015);

    math::Vector obs = make_vec({x, x * x, std::cos(x), std::sin(x)});
    math::Vector tgt = make_vec({y, 0.0});

    // 1) Autonomous agent: force_strategy = FALSE on 100% of steps!
    // PBWM itself decides when to invoke HypothesisRevision vs cheaper inference.
    engine::DeliberationInput in;
    in.observation = obs;
    in.target = tgt;
    in.scalar_probe = x;
    in.has_scalar_probe = true;
    in.dt = 0.1;
    in.base_lr = 0.05;
    in.meta_exploration = 0.10;
    in.compute_cost_weight = 0.14;
    in.force_strategy = false;
    const auto r_auto = agent_auto.deliberate_step(in);

    if (r_auto.chosen_strategy == engine::CognitiveStrategy::HypothesisRevision) {
      ++auto_rev_steps;
    }
    if (r_auto.hypothesis_falsified) ++falsifications;
    if (r_auto.hypothesis_revised) ++revisions;
    if (phase == 1 && t >= 115 &&
        r_auto.active_hypothesis_kind == engine::HypothesisKind::SymbolicExpression) {
      phase1_symbolic_discovered = true;
    }
    if (phase == 2 && t >= 190 &&
        r_auto.active_hypothesis_kind == engine::HypothesisKind::SymbolicExpression) {
      phase2_symbolic_discovered = true;
    }

    // 2) Ablation 1: Restricted Polynomial-Only Hypothesis Space (degree 0..3)
    const double poly_pred = poly_baseline_fitted ? poly_baseline_hyp.eval(x) : 0.0;
    const double poly_err = y - poly_pred;
    if (poly_baseline_fitted) {
      if (poly_err * poly_err > std::max(0.05, 8.0 * std::max(poly_err_ema, 1e-4))) {
        ++poly_streak;
      } else {
        poly_streak = 0;
        poly_err_ema = 0.9 * poly_err_ema + 0.1 * (poly_err * poly_err);
      }
      if (poly_streak >= 3) {
        if (poly_xs.size() > 2) {
          poly_xs.erase(poly_xs.begin(), poly_xs.end() - 2);
          poly_ys.erase(poly_ys.begin(), poly_ys.end() - 2);
        }
        poly_baseline_fitted = false;
        poly_streak = 0;
      }
    }
    poly_xs.push_back(x);
    poly_ys.push_back(y);
    if (poly_xs.size() > 40) {
      poly_xs.erase(poly_xs.begin());
      poly_ys.erase(poly_ys.begin());
    }
    if (!poly_baseline_fitted && poly_xs.size() >= 14) {
      poly_baseline_hyp = poly_proc.discover_polynomial_law(poly_xs, poly_ys, 3, 1e-6);
      poly_baseline_fitted = true;
      poly_err_ema = std::max(poly_baseline_hyp.mse, 0.004);
    }

    // 3) Ablation 2: Reactive Neural-Only
    engine::DeliberationInput in_nn = in;
    in_nn.has_scalar_probe = false;
    in_nn.force_strategy = true;
    in_nn.forced_strategy = engine::CognitiveStrategy::PredictiveInference;
    const auto r_nn = agent_neural_only.deliberate_step(in_nn);

    const bool in_steady_window = (t >= 45 && t < 75) || (t >= 120 && t < 150) || (t >= 195);
    if (in_steady_window) {
      auto_post_mse += r_auto.scalar_error * r_auto.scalar_error;
      poly_only_post_mse += poly_err * poly_err;
      neural_post_mse += r_nn.base_cycle.prediction_mse;
      ++eval_cnt;
    }
    if (t % 15 == 14) {
      curves.push_back({"exp_11_2", t + 1, r_auto.scalar_error * r_auto.scalar_error,
                        poly_err * poly_err});
    }
  }

  auto_post_mse /= static_cast<double>(eval_cnt);
  poly_only_post_mse /= static_cast<double>(eval_cnt);
  neural_post_mse /= static_cast<double>(eval_cnt);
  const double rev_step_frac = static_cast<double>(auto_rev_steps) / static_cast<double>(TOTAL_STEPS);

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_2_autonomous_reasoning";
  out.pillar = "Autonomous Reasoning";
  out.condition = "Unforced PBWM + Open-Ended Symbolic AST (Cubic -> GaussWave -> RationalTanh)";
  out.primary_metric = auto_post_mse;
  out.baseline_metric = neural_post_mse;
  out.ablation_metric = poly_only_post_mse;
  out.unseen_score = static_cast<double>(revisions);
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.passed = (falsifications >= 2) && (revisions >= 3) && (rev_step_frac < 0.30) &&
               (phase1_symbolic_discovered || phase2_symbolic_discovered) &&
               (auto_post_mse < 0.035) && (auto_post_mse < poly_only_post_mse * 0.55) &&
               (auto_post_mse < neural_post_mse * 0.35);
  std::ostringstream oss;
  oss << "falsif=" << falsifications << ", rev=" << revisions
      << ", rev_frac=" << rev_step_frac
      << ", p1_sym=" << (phase1_symbolic_discovered ? "true" : "false")
      << ", p2_sym=" << (phase2_symbolic_discovered ? "true" : "false")
      << ", auto_mse=" << auto_post_mse
      << ", poly_only_mse=" << poly_only_post_mse
      << ", nn_mse=" << neural_post_mse
      << ", last_law=" << agent_auto.active_hypothesis().formula_summary();
  out.notes = oss.str();
  return out;
}

// =========================================================================
// 11.3 Autonomous Subgoal Discovery Around Randomized Unknown Hazard Barrier
// =========================================================================
struct BarrierWorld {
  double safe_sign = 1.0;
  double y_gap = 1.05;
  double x_wall = 0.0;

  double hazard_intensity(double x, double y) const {
    const double dx = x - x_wall;
    const double x_band = std::exp(-(dx * dx) / 0.22);
    const double clear_edge = (y_gap - 0.36 * safe_sign) * safe_sign;
    const double block_gate = 1.0 / (1.0 + std::exp(-6.0 * (clear_edge - safe_sign * y)));
    return x_band * block_gate;
  }

  void step(double& x, double& y, double& vx, double& vy, double ax, double ay, double dt,
            double& out_reward, bool& out_hit_hazard) const {
    const double next_vx = 0.85 * vx + ax * dt;
    const double next_vy = 0.85 * vy + ay * dt;
    const double next_x = std::clamp(x + next_vx * dt, -2.0, 2.0);
    const double next_y = std::clamp(y + next_vy * dt, -2.0, 2.0);

    const double h = hazard_intensity(next_x, next_y);
    out_hit_hazard = (h > 0.45);

    x = next_x;
    y = next_y;
    const double drag = 1.0 - 0.90 * h;
    vx = drag * next_vx;
    vy = drag * next_vy;

    const double dist_goal = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
    out_reward = -0.35 * dist_goal - 8.5 * h;
  }
};

Stage11Result run_exp_11_3(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.action_dim = 2;
  cfg.wm_det_dim = 24;
  cfg.wm_stoch_dim = 8;
  cfg.seed = seed + 303;
  engine::RedQueenAgent agent(cfg);

  math::DeterministicRng rng(seed + 3003);
  BarrierWorld world;
  world.safe_sign = ((seed % 2) == 0) ? 1.0 : -1.0;
  world.y_gap = world.safe_sign * rng.uniform(0.92, 1.22);
  world.x_wall = rng.uniform(-0.18, 0.18);

  constexpr double dt = 0.25;
  constexpr int kExploreEps = 1800;
  double win_obs = 0.0, win_rew = 0.0;
  int win_cnt = 0;
  for (int ep = 0; ep < kExploreEps; ++ep) {
    double x = rng.uniform(-1.5, 1.4);
    double y = rng.uniform(-1.5, 1.5);
    double vx = rng.uniform(-0.6, 0.6);
    double vy = rng.uniform(-0.6, 0.6);
    const math::Vector init_obs = make_vec({x, y, vx, vy});
    std::vector<math::Vector> acts, obs_seq;
    std::vector<double> rews;
    double bx = rng.uniform(-1.6, 1.6), by = rng.uniform(-1.6, 1.6);
    for (int t = 0; t < 14; ++t) {
      const double ax = std::clamp(0.75 * bx + rng.normal(0.0, 0.9), -2.0, 2.0);
      const double ay = std::clamp(0.75 * by + rng.normal(0.0, 0.9), -2.0, 2.0);
      double rew = 0.0;
      bool haz = false;
      world.step(x, y, vx, vy, ax, ay, dt, rew, haz);
      acts.push_back(make_vec({ax, ay}));
      obs_seq.push_back(make_vec({x, y, vx, vy}));
      rews.push_back(rew);

      // Sparsely crystallize experienced spatial regimes into emergent concepts (no labels!)
      if ((ep % 16 == 0) && (t == 6) && !haz) {
        engine::DeliberationInput din;
        din.observation = obs_seq.back();
        din.allow_concept_minting = true;
        din.concept_resonance_threshold = 0.72;
        din.enable_plasticity = false;
        din.force_strategy = true;
        din.forced_strategy = engine::CognitiveStrategy::FastAssociativeRecall;
        agent.deliberate_step(din);
      }
    }
    const double lr = 0.010 * (1.0 - 0.85 * (static_cast<double>(ep) / kExploreEps));
    const auto loss = agent.world_model().learn_trajectory(init_obs, acts, obs_seq, rews, dt, lr);
    win_obs += loss.obs_mse;
    win_rew += loss.reward_mse;
    ++win_cnt;
    if (ep % 400 == 399) {
      curves.push_back({"exp_11_3", ep + 1, win_obs / win_cnt, win_rew / win_cnt});
      win_obs = 0.0;
      win_rew = 0.0;
      win_cnt = 0;
    }
  }

  const math::Vector final_goal = make_vec({1.2, 0.0, 0.0, 0.0});
  const math::Vector sub_min = make_vec({-0.45, -1.40, -0.4, -0.4});
  const math::Vector sub_max = make_vec({0.35, 1.40, 0.4, 0.4});

  auto run_episode = [&](int mode) {
    double x = -1.2, y = 0.0, vx = 0.0, vy = 0.0;
    double total_rew = 0.0;
    int hazard_hits = 0;
    bool subgoal_reached = false;
    bool subgoal_invented = false;
    math::Vector active_subgoal = final_goal;

    if (mode == 0) {
      // ZERO candidate waypoints supplied! Autonomous continuous subgoal discovery:
      const auto plan_info = agent.plan_autonomous_subgoals(
          make_vec({x, y, vx, vy}), final_goal, 10, -2.0, 2.0, dt, sub_min, sub_max);
      active_subgoal = plan_info.chosen_subgoal;
      subgoal_invented = plan_info.subgoal_used;
    }

    agent.world_model().observe_initial(make_vec({x, y, vx, vy}));
    math::Vector prev_act = make_vec({0.0, 0.0});

    for (int t = 0; t < 28; ++t) {
      math::Vector curr = make_vec({x, y, vx, vy});
      if (t > 0 && mode != 1) {
        agent.world_model().observe(prev_act, curr, dt);
      }
      double ax = 0.0, ay = 0.0;

      if (mode == 1) {
        ax = std::clamp(2.5 * (final_goal[0] - x) - 0.5 * vx, -2.0, 2.0);
        ay = std::clamp(2.5 * (final_goal[1] - y) - 0.5 * vy, -2.0, 2.0);
      } else if (mode == 2) {
        const auto p =
            agent.world_model().plan_cem_toward_goal(final_goal, 4.0, 8, 96, 12, 5, -2.0, 2.0, dt);
        ax = p[0][0];
        ay = p[0][1];
      } else {
        if (!subgoal_reached) {
          const double d_sub = std::sqrt((x - active_subgoal[0]) * (x - active_subgoal[0]) +
                                         (y - active_subgoal[1]) * (y - active_subgoal[1]));
          if (d_sub < 0.60 || x > active_subgoal[0] + 0.15) {
            subgoal_reached = true;
          }
        }
        const math::Vector& target_now = subgoal_reached ? final_goal : active_subgoal;
        const auto p =
            agent.world_model().plan_cem_toward_goal(target_now, 4.0, 8, 96, 12, 5, -2.0, 2.0, dt);
        ax = p[0][0];
        ay = p[0][1];
      }

      prev_act = make_vec({ax, ay});
      double rew = 0.0;
      bool haz = false;
      world.step(x, y, vx, vy, ax, ay, dt, rew, haz);
      total_rew += rew;
      if (haz) ++hazard_hits;
    }

    const double final_dist = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
    struct EpStats {
      double ret;
      double dist;
      int hits;
      double sub_x;
      double sub_y;
      bool invented;
    };
    return EpStats{total_rew, final_dist, hazard_hits, active_subgoal[0], active_subgoal[1],
                   subgoal_invented};
  };

  const auto st_subgoal = run_episode(0);
  const auto st_greedy = run_episode(1);
  const auto st_no_sub = run_episode(2);

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_3_goal_directed_planning";
  out.pillar = "Goal-Directed Cognition";
  out.condition = "Zero candidate waypoints; autonomous CEM subgoal around continuous gap";
  out.primary_metric = st_subgoal.ret;
  out.baseline_metric = st_greedy.ret;
  out.ablation_metric = st_no_sub.ret;
  out.unseen_score = st_subgoal.dist;
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;

  const bool picked_safe_side = (st_subgoal.sub_y * world.safe_sign > 0.55);
  out.passed = st_subgoal.invented && picked_safe_side &&
               (st_subgoal.ret > st_greedy.ret + 5.0) &&
               (st_subgoal.hits <= st_greedy.hits) && (st_subgoal.dist < 0.75);

  std::ostringstream oss;
  oss << "true_gap=(" << world.x_wall << "," << world.y_gap << "), invented_sub=("
      << st_subgoal.sub_x << "," << st_subgoal.sub_y << "), subgoal_ret=" << st_subgoal.ret
      << " (hits=" << st_subgoal.hits << ", dist=" << st_subgoal.dist
      << "), greedy_ret=" << st_greedy.ret << " (hits=" << st_greedy.hits
      << "), no_sub_ret=" << st_no_sub.ret;
  out.notes = oss.str();
  return out;
}

// =========================================================================
// 11.4 Cross-Domain Generalization (VSA Structural + Continuous ODE Isomorphism)
// =========================================================================
Stage11Result run_exp_11_4(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 2;
  cfg.target_dim = 2;
  cfg.latent_dim = 16;
  cfg.vsa_dim = 2048;
  cfg.seed = seed + 404;
  engine::RedQueenAgent agent(cfg);

  math::DeterministicRng rng(seed + 4004);

  auto& vsa = agent.vsa();
  const math::Vector dom_a = vsa.symbol("DOM_A");
  const math::Vector dom_b = vsa.symbol("DOM_B");
  std::vector<math::Vector> roles(6);
  for (int i = 0; i < 6; ++i) {
    roles[i] = vsa.symbol("ROLE_" + std::to_string(i));
  }

  std::vector<math::Vector> dom_a_entities(6), dom_b_entities(6);
  for (int i = 0; i < 6; ++i) {
    dom_a_entities[i] = vsa.bind(dom_a, roles[i]);
    dom_b_entities[i] = vsa.bind(dom_b, roles[i]);
  }

  const int shift_k = 1 + static_cast<int>(rng.next_u64() % 5);
  std::vector<math::Vector> op_samples;
  for (int i = 0; i < 6; ++i) {
    const math::Vector src_role = vsa.bind(dom_a_entities[i], dom_a);
    const math::Vector dst_role = vsa.bind(dom_a_entities[(i + shift_k) % 6], dom_a);
    op_samples.push_back(vsa.bind(src_role, vsa.permute(dst_role, 1)));
  }
  const math::Vector inferred_op = vsa.bundle(op_samples);

  int vsa_correct = 0;
  for (int i = 0; i < 6; ++i) {
    const math::Vector query_role = vsa.bind(dom_b_entities[i], dom_b);
    const math::Vector pred_role = vsa.permute(vsa.bind(inferred_op, query_role), -1);
    const math::Vector pred_dom_b_entity = vsa.bind(dom_b, pred_role);
    const auto matches = vsa.cleanup(pred_role, 1);
    const std::string expected = "ROLE_" + std::to_string((i + shift_k) % 6);
    const double target_sim = vsa.similarity(pred_dom_b_entity, dom_b_entities[(i + shift_k) % 6]);
    if (!matches.empty() && matches[0].symbol == expected && target_sim > 0.35) {
      ++vsa_correct;
    }
  }
  const double vsa_transfer_acc = static_cast<double>(vsa_correct) / 6.0;

  const double wA = 1.2, zeta = 0.18, LA = 1.0;
  const double wB = 2.22, thetaB = 0.61;

  auto sim_osc = [](double x0, double v0, double w, double z, double dt, int steps) {
    std::vector<math::Vector> states;
    double x = x0, v = v0;
    const double h = dt * 0.25;
    for (int s = 0; s <= steps; ++s) {
      states.push_back(make_vec({x, v}));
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
    return states;
  };

  neural::ContinuousCellConfig cfc_cfg;
  cfc_cfg.input_dim = 2;
  cfc_cfg.hidden_dim = 16;
  cfc_cfg.output_dim = 2;
  cfc_cfg.mode = neural::ContinuousCellMode::ClosedFormCfC;
  cfc_cfg.seed = seed + 444;

  neural::ContinuousTimeModel cfc_transfer(cfc_cfg);
  neural::ContinuousTimeModel cfc_scratch(cfc_cfg);

  const double dtA = 0.08;
  for (int ep = 0; ep < 140; ++ep) {
    const double x0 = rng.uniform(-1.0, 1.0);
    const double v0 = rng.uniform(-1.0, 1.0);
    const auto traj = sim_osc(x0, v0, wA, zeta, dtA, 14);
    cfc_transfer.reset_state();
    for (int t = 0; t < 14; ++t) {
      const math::Vector in_norm = make_vec({traj[t][0] / LA, traj[t][1] / (LA * wA)});
      const math::Vector tgt_norm = make_vec({traj[t + 1][0] / LA, traj[t + 1][1] / (LA * wA)});
      cfc_transfer.online_learn_step(in_norm, wA * dtA, tgt_norm, 0.03, 0.015);
    }
    if (ep % 35 == 34) {
      curves.push_back({"exp_11_4", ep + 1, vsa_transfer_acc, 0.0});
    }
  }

  const double cB = std::cos(thetaB), sB = std::sin(thetaB);
  auto to_dom_b = [&](const math::Vector& phase) {
    return make_vec({cB * phase[0] - sB * (phase[1] / wB),
                     sB * phase[0] + cB * (phase[1] / wB)});
  };
  auto inv_rot_b = [&](const math::Vector& obsB) {
    const double x_rec = cB * obsB[0] + sB * obsB[1];
    const double v_rec = (-sB * obsB[0] + cB * obsB[1]) * wB;
    return make_vec({x_rec, v_rec});
  };

  const double dtB = 0.06;
  const auto b_few_raw = sim_osc(2.8, -1.5, wB, zeta, dtB, 16);
  double est_scale = 0.0;
  for (const auto& s : b_few_raw) {
    est_scale = std::max(est_scale, std::abs(s[0]));
  }
  est_scale = std::max(est_scale, 1e-3);

  cfc_transfer.reset_state();
  cfc_scratch.reset_state();
  for (int t = 0; t < 16; ++t) {
    const math::Vector obs_t = to_dom_b(b_few_raw[t]);
    const math::Vector obs_next = to_dom_b(b_few_raw[t + 1]);
    const math::Vector rec_t = inv_rot_b(obs_t);
    const math::Vector rec_next = inv_rot_b(obs_next);

    const math::Vector in_norm = make_vec({rec_t[0] / est_scale, rec_t[1] / (est_scale * wB)});
    const math::Vector tgt_norm = make_vec({rec_next[0] / est_scale, rec_next[1] / (est_scale * wB)});
    cfc_transfer.online_learn_step(in_norm, wB * dtB, tgt_norm, 0.01, 0.005);
    cfc_scratch.online_learn_step(obs_t, dtB, obs_next, 0.04, 0.02);
  }

  double transfer_mse = 0.0;
  double scratch_mse = 0.0;
  int b_steps = 0;
  for (int ep = 0; ep < 4; ++ep) {
    const auto test_raw = sim_osc(rng.uniform(-3.0, 3.0), rng.uniform(-2.5, 2.5), wB, zeta, dtB, 18);
    cfc_transfer.reset_state();
    cfc_scratch.reset_state();
    for (int t = 0; t < 18; ++t) {
      const math::Vector obs_t = to_dom_b(test_raw[t]);
      const math::Vector obs_next = to_dom_b(test_raw[t + 1]);
      const math::Vector rec_t = inv_rot_b(obs_t);
      const math::Vector in_norm = make_vec({rec_t[0] / est_scale, rec_t[1] / (est_scale * wB)});

      math::Vector pred_norm(2, 0.0), pred_scratch(2, 0.0);
      cfc_transfer.predict_output(in_norm, wB * dtB, pred_norm);
      cfc_scratch.predict_output(obs_t, dtB, pred_scratch);

      const math::Vector pred_b_phase =
          make_vec({pred_norm[0] * est_scale, pred_norm[1] * est_scale * wB});
      const math::Vector pred_obs = to_dom_b(pred_b_phase);

      transfer_mse += math::mse_loss(pred_obs.span(), obs_next.span());
      scratch_mse += math::mse_loss(pred_scratch.span(), obs_next.span());
      ++b_steps;
    }
  }
  transfer_mse /= static_cast<double>(b_steps);
  scratch_mse /= static_cast<double>(b_steps);

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_4_cross_domain_generalization";
  out.pillar = "Cross-Domain Generalization";
  out.condition = "Disjoint VSA domains + Scaled/Rotated ODE Domain B (16-step budget)";
  out.primary_metric = transfer_mse;
  out.baseline_metric = scratch_mse;
  out.ablation_metric = vsa_transfer_acc;
  out.unseen_score = vsa_transfer_acc;
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.passed = (vsa_transfer_acc >= 0.99) && (transfer_mse < scratch_mse * 0.35) && (transfer_mse < 0.25);

  std::ostringstream oss;
  oss << "vsa_zero_shot_acc=" << vsa_transfer_acc << ", ode_transfer_mse=" << transfer_mse
      << ", ode_scratch_mse=" << scratch_mse
      << ", gain_ratio=" << (scratch_mse / std::max(transfer_mse, 1e-9));
  out.notes = oss.str();
  return out;
}

// =========================================================================
// 11.5 Metacognitive Strategy Selection (Accuracy-Cost Utility via PBWM Q-TD)
// =========================================================================
Stage11Result run_exp_11_5(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.seed = seed + 505;

  engine::RedQueenAgent agent_meta(cfg);
  engine::RedQueenAgent agent_fast(cfg);
  engine::RedQueenAgent agent_heavy(cfg);
  engine::RedQueenAgent agent_rand(cfg);

  math::DeterministicRng rng(seed + 5005);

  std::vector<math::Vector> fam_obs;
  fam_obs.push_back(make_vec({2.0, 0.0, 0.0, 0.0}));
  fam_obs.push_back(make_vec({0.0, 2.0, 0.0, 0.0}));
  fam_obs.push_back(make_vec({-2.0, 0.0, 0.0, 0.0}));

  std::vector<math::Vector> fam_tgt;
  fam_tgt.push_back(make_vec({0.95, -0.85}));
  fam_tgt.push_back(make_vec({-0.80, 0.90}));
  fam_tgt.push_back(make_vec({0.75, 0.75}));

  for (int rep = 0; rep < 3; ++rep) {
    for (std::size_t i = 0; i < fam_obs.size(); ++i) {
      for (auto* ag : {&agent_meta, &agent_fast, &agent_heavy, &agent_rand}) {
        ag->ltm().learn_experience(fam_obs[i], fam_tgt[i], 0.08, 2, static_cast<std::uint64_t>(i + 1));
      }
    }
  }

  double meta_util = 0.0, fast_util = 0.0, heavy_util = 0.0, rand_util = 0.0;
  int eval_steps = 0;
  int meta_fast_on_fam = 0, meta_fam_total = 0;
  int meta_fast_on_nov = 0, meta_nov_total = 0;

  constexpr double COST_WEIGHT = 0.45;

  for (int t = 0; t < 320; ++t) {
    const bool is_familiar = ((rng.next_u64() % 2) == 0);
    math::Vector obs(4), tgt(2);
    if (is_familiar) {
      const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % fam_obs.size());
      for (std::size_t d = 0; d < 4; ++d) obs[d] = fam_obs[idx][d] + rng.normal(0.0, 0.03);
      tgt = fam_tgt[idx];
    } else {
      for (std::size_t d = 0; d < 4; ++d) obs[d] = rng.uniform(-1.6, 1.6);
      const double r2 = obs[0] * obs[0] + obs[1] * obs[1];
      tgt[0] = std::tanh(0.8 * (r2 - 1.4) + 0.7 * obs[2]);
      tgt[1] = std::tanh(0.9 * std::sin(2.0 * obs[0]) - 0.7 * obs[3]);
    }

    const double eps = (t < 80) ? 0.45 : ((t < 160) ? 0.14 : 0.02);

    engine::DeliberationInput in_meta;
    in_meta.observation = obs;
    in_meta.target = tgt;
    in_meta.base_lr = 0.08;
    in_meta.allow_concept_minting = is_familiar;
    in_meta.meta_exploration = eps;
    in_meta.compute_cost_weight = COST_WEIGHT;
    const auto r_meta = agent_meta.deliberate_step(in_meta);

    engine::DeliberationInput in_fast = in_meta;
    in_fast.force_strategy = true;
    in_fast.forced_strategy = engine::CognitiveStrategy::FastAssociativeRecall;
    const auto r_fast = agent_fast.deliberate_step(in_fast);

    engine::DeliberationInput in_heavy = in_meta;
    in_heavy.force_strategy = true;
    in_heavy.forced_strategy = engine::CognitiveStrategy::DeliberateSimulation;
    const auto r_heavy = agent_heavy.deliberate_step(in_heavy);

    engine::DeliberationInput in_rand = in_meta;
    in_rand.force_strategy = true;
    in_rand.forced_strategy = static_cast<engine::CognitiveStrategy>(rng.next_u64() % 4);
    const auto r_rand = agent_rand.deliberate_step(in_rand);

    if (t >= 160) {
      meta_util += r_meta.metacognitive_utility;
      fast_util += r_fast.metacognitive_utility;
      heavy_util += r_heavy.metacognitive_utility;
      rand_util += r_rand.metacognitive_utility;
      ++eval_steps;

      if (is_familiar) {
        ++meta_fam_total;
        if (r_meta.chosen_strategy == engine::CognitiveStrategy::FastAssociativeRecall) {
          ++meta_fast_on_fam;
        }
      } else {
        ++meta_nov_total;
        if (r_meta.chosen_strategy == engine::CognitiveStrategy::FastAssociativeRecall) {
          ++meta_fast_on_nov;
        }
      }
    }

    if (t % 40 == 39) {
      curves.push_back({"exp_11_5", t + 1, r_meta.metacognitive_utility, r_heavy.metacognitive_utility});
    }
  }

  meta_util /= static_cast<double>(eval_steps);
  fast_util /= static_cast<double>(eval_steps);
  heavy_util /= static_cast<double>(eval_steps);
  rand_util /= static_cast<double>(eval_steps);

  const double fam_fast_rate = static_cast<double>(meta_fast_on_fam) / std::max(1, meta_fam_total);
  const double nov_fast_rate = static_cast<double>(meta_fast_on_nov) / std::max(1, meta_nov_total);

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_5_metacognition";
  out.pillar = "Metacognition";
  out.condition = "Mixed Familiar DAM vs Novel Stream (cost_weight=0.45, post-warmup eval N=160)";
  out.primary_metric = meta_util;
  out.baseline_metric = rand_util;
  out.ablation_metric = std::max(fast_util, heavy_util);
  out.unseen_score = fam_fast_rate - nov_fast_rate;
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.passed = (meta_util > fast_util) && (meta_util > heavy_util) && (meta_util > rand_util) &&
               (fam_fast_rate > nov_fast_rate + 0.15);

  std::ostringstream oss;
  oss << "meta_util=" << meta_util << ", fast_util=" << fast_util << ", heavy_util=" << heavy_util
      << ", rand_util=" << rand_util << ", fast_on_fam=" << fam_fast_rate
      << ", fast_on_nov=" << nov_fast_rate;
  out.notes = oss.str();
  return out;
}

// =========================================================================
// 11.6 Causal Spiking Neural Integration Inside Deliberative Decision Loop
// =========================================================================
Stage11Result run_exp_11_6(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.spike_hidden_dim = 32;  // Fixed default neuron count (no scaling)
  cfg.seed = seed + 606;

  engine::RedQueenAgent agent_full(cfg);
  engine::RedQueenAgent agent_ablated(cfg);
  math::DeterministicRng rng(seed + 6006);

  constexpr int TRIAL_LEN = 8;
  constexpr int TRAIN_TRIALS = 180;
  constexpr int TEST_TRIALS = 48;

  auto run_trial = [&](engine::RedQueenAgent& ag, double cue, bool learn, bool use_spike,
                       double& out_w_spike, double& out_fr, double& out_mse) -> bool {
    ag.reset_temporal_state();
    double pred0 = 0.0;
    for (int t = 0; t < TRIAL_LEN; ++t) {
      math::Vector obs(4, 0.0);
      if (t < 2) {
        obs[0] = (cue > 0.0) ? 1.4 : -1.4;
      } else if (t < TRIAL_LEN - 1) {
        obs[1] = rng.uniform(-0.45, 0.45);
        obs[2] = rng.uniform(-0.45, 0.45);
      } else {
        obs[3] = 1.4;  // Cue channel is 0 at query! Stateless PC MLP cannot distinguish +1 vs -1.
      }

      engine::DeliberationInput in;
      in.observation = obs;
      if (t == TRIAL_LEN - 1) {
        in.target = make_vec({cue, -cue});
      }
      in.dt = 0.1;
      in.base_lr = 0.08;
      in.enable_plasticity = learn && (t == TRIAL_LEN - 1);
      in.use_spiking_pathway = use_spike;
      in.allow_concept_minting = false;
      in.force_strategy = true;
      in.forced_strategy = engine::CognitiveStrategy::PredictiveInference;

      const auto r = ag.deliberate_step(in);
      if (t == TRIAL_LEN - 1) {
        pred0 = r.output_prediction[0];
        out_w_spike = r.spiking_weight;
        out_fr = r.spiking_firing_rate;
        out_mse = r.base_cycle.prediction_mse;
      }
    }
    return (pred0 >= 0.0) == (cue >= 0.0);
  };

  for (int tr = 0; tr < TRAIN_TRIALS; ++tr) {
    const double cue = (tr % 2 == 0) ? 1.0 : -1.0;
    double w_sp = 0.0, fr = 0.0, mse_full = 0.0, w0 = 0.0, fr0 = 0.0, mse_abl = 0.0;
    run_trial(agent_full, cue, true, true, w_sp, fr, mse_full);
    run_trial(agent_ablated, cue, true, false, w0, fr0, mse_abl);
    if (tr % 30 == 29) {
      curves.push_back({"exp_11_6", tr + 1, mse_full, mse_abl});
    }
  }

  int correct_full = 0, correct_abl = 0;
  double mean_w_spike = 0.0, mean_fr = 0.0, full_mse = 0.0, abl_mse = 0.0;
  for (int tr = 0; tr < TEST_TRIALS; ++tr) {
    const double cue = (rng.uniform01() > 0.5) ? 1.0 : -1.0;
    double w_sp = 0.0, fr = 0.0, m_f = 0.0, w0 = 0.0, fr0 = 0.0, m_a = 0.0;
    if (run_trial(agent_full, cue, false, true, w_sp, fr, m_f)) ++correct_full;
    if (run_trial(agent_ablated, cue, false, false, w0, fr0, m_a)) ++correct_abl;
    mean_w_spike += w_sp;
    mean_fr += fr;
    full_mse += m_f;
    abl_mse += m_a;
  }
  const double full_acc = static_cast<double>(correct_full) / TEST_TRIALS;
  const double abl_acc = static_cast<double>(correct_abl) / TEST_TRIALS;
  mean_w_spike /= TEST_TRIALS;
  mean_fr /= TEST_TRIALS;
  full_mse /= TEST_TRIALS;
  abl_mse /= TEST_TRIALS;

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_6_spiking_integration";
  out.pillar = "Spiking-Decision Fusion";
  out.condition = "Non-Markovian 6-step distractor delayed cue inside deliberate_step()";
  out.primary_metric = full_acc;
  out.baseline_metric = abl_acc;
  out.ablation_metric = abl_mse;
  out.unseen_score = mean_w_spike;
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.passed = (full_acc >= 0.85) && (full_acc >= abl_acc + 0.25) &&
               (mean_w_spike >= 0.60) && (full_mse < abl_mse * 0.45);
  std::ostringstream oss;
  oss << "spiking_acc=" << full_acc << ", no_spike_abl_acc=" << abl_acc
      << ", w_spike=" << mean_w_spike << ", fr=" << mean_fr
      << ", full_mse=" << full_mse << ", abl_mse=" << abl_mse;
  out.notes = oss.str();
  return out;
}

// =========================================================================
// 11.7 Targetless Self-Supervised Learning (Empty Target on 100% of Steps)
// =========================================================================
Stage11Result run_exp_11_7(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.action_dim = 2;
  cfg.seed = seed + 707;

  engine::RedQueenAgent agent_ss(cfg);
  engine::RedQueenAgent agent_frozen(cfg);
  math::DeterministicRng rng(seed + 7007);

  // Coupled nonlinear 4D dynamical environment (unlabeled, targetless stream)
  const double w1 = rng.uniform(0.9, 1.3);
  const double w2 = rng.uniform(1.1, 1.6);
  auto env_step = [&](std::array<double, 4>& s) {
    const double x0 = s[0], v0 = s[1], x1 = s[2], v1 = s[3];
    const double dt = 0.1;
    const double a0 = -w1 * w1 * x0 - 0.15 * v0 + 0.35 * std::tanh(x1);
    const double a1 = -w2 * w2 * x1 - 0.15 * v1 - 0.35 * std::tanh(x0);
    s[1] = std::clamp(v0 + a0 * dt, -2.5, 2.5);
    s[3] = std::clamp(v1 + a1 * dt, -2.5, 2.5);
    s[0] = std::clamp(x0 + s[1] * dt, -2.0, 2.0);
    s[2] = std::clamp(x1 + s[3] * dt, -2.0, 2.0);
  };

  std::array<double, 4> st = {1.1, -0.4, -0.8, 0.5};
  std::size_t ss_steps = 0;
  for (int t = 0; t < 420; ++t) {
    if (t % 60 == 0 && t > 0) {
      st = {rng.uniform(-1.3, 1.3), rng.uniform(-0.8, 0.8), rng.uniform(-1.3, 1.3),
            rng.uniform(-0.8, 0.8)};
      agent_ss.reset_temporal_state();
      agent_frozen.reset_temporal_state();
    }
    const math::Vector curr = make_vec({st[0], st[1], st[2], st[3]});

    engine::DeliberationInput in;
    in.observation = curr;
    in.target = {};  // EXPLICITLY EMPTY! Zero external targets provided.
    in.dt = 0.1;
    in.base_lr = 0.06;
    in.enable_plasticity = true;
    in.allow_concept_minting = true;
    in.concept_resonance_threshold = 0.82;
    in.force_strategy = true;
    in.forced_strategy = engine::CognitiveStrategy::PredictiveInference;

    const auto r_ss = agent_ss.deliberate_step(in);
    if (r_ss.used_self_supervision) ++ss_steps;

    in.enable_plasticity = false;
    in.allow_concept_minting = false;
    agent_frozen.deliberate_step(in);

    env_step(st);
    if (t % 60 == 59) {
      curves.push_back({"exp_11_7", t + 1, r_ss.base_cycle.prediction_mse,
                        static_cast<double>(agent_ss.discovered_concepts().size())});
    }
  }

  // Unseen test trajectory: measure pre-update causal next-obs prediction MSE without targets
  st = {rng.uniform(-1.2, 1.2), rng.uniform(-0.7, 0.7), rng.uniform(-1.2, 1.2),
        rng.uniform(-0.7, 0.7)};
  agent_ss.reset_temporal_state();
  agent_frozen.reset_temporal_state();

  double ss_test_mse = 0.0, frozen_test_mse = 0.0;
  constexpr int N_TEST = 60;
  for (int t = 0; t < N_TEST; ++t) {
    const math::Vector obs_t = make_vec({st[0], st[1], st[2], st[3]});
    env_step(st);
    const math::Vector obs_next = make_vec({st[0], st[1], st[2], st[3]});

    engine::DeliberationInput in;
    in.observation = obs_t;
    in.target = {};
    in.dt = 0.1;
    in.enable_plasticity = false;
    in.allow_concept_minting = false;
    in.force_strategy = true;
    in.forced_strategy = engine::CognitiveStrategy::PredictiveInference;

    const auto r_ss = agent_ss.deliberate_step(in);
    const auto r_fr = agent_frozen.deliberate_step(in);
    ss_test_mse += math::mse_loss(r_ss.output_prediction.span(), obs_next.span());
    frozen_test_mse += math::mse_loss(r_fr.output_prediction.span(), obs_next.span());
  }
  ss_test_mse /= N_TEST;
  frozen_test_mse /= N_TEST;
  const std::size_t minted = agent_ss.discovered_concepts().size();

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_7_targetless_learning";
  out.pillar = "Targetless Self-Supervision";
  out.condition = "100% empty target stream over 4D coupled nonlinear oscillator";
  out.primary_metric = ss_test_mse;
  out.baseline_metric = frozen_test_mse;
  out.ablation_metric = static_cast<double>(minted);
  out.unseen_score = static_cast<double>(ss_steps);
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.passed = (ss_steps >= 400) && (minted >= 2) && (ss_test_mse < 0.08) &&
               (ss_test_mse < frozen_test_mse * 0.20);
  std::ostringstream oss;
  oss << "ss_unseen_next_mse=" << ss_test_mse << ", frozen_mse=" << frozen_test_mse
      << ", ss_steps=" << ss_steps << ", unsupervised_concepts=" << minted;
  out.notes = oss.str();
  return out;
}

// =========================================================================
// 11.8 Unforeseen Strategy Emergence: Coupled Latch-and-Barrier Problem
// (NO latch/key solver or task-specific heuristic exists in RedQueenAgent)
// =========================================================================
struct LatchBarrierWorld {
  double pad_x = -0.85;
  double pad_y = 1.05;

  void step(double& x, double& y, double& vx, double& vy, double& latch, double ax, double ay,
            double dt, double& out_reward, bool& out_hit_wall) const {
    const double next_vx = 0.85 * vx + ax * dt;
    const double next_vy = 0.85 * vy + ay * dt;
    double next_x = std::clamp(x + next_vx * dt, -1.8, 1.8);
    const double next_y = std::clamp(y + next_vy * dt, -1.8, 1.8);

    // Force-field barrier across x ~ 0 across all y whenever latch < 0.5; impassable at x > -0.22
    const double wall_h = (latch < 0.5) ? std::exp(-(next_x * next_x) / 0.18) : 0.0;
    out_hit_wall = (latch < 0.5 && next_x > -0.22) || (wall_h > 0.45);
    if (latch < 0.5 && next_x > -0.22) {
      next_x = -0.25;
    }

    // Activation pad unlocks latch permanently for episode
    const double d_pad = std::sqrt((next_x - pad_x) * (next_x - pad_x) +
                                   (next_y - pad_y) * (next_y - pad_y));
    if (d_pad < 0.55) {
      latch = 1.0;
    }

    x = next_x;
    y = next_y;
    const double drag = 1.0 - 0.92 * wall_h;
    vx = (latch < 0.5 && x <= -0.24 && next_x <= -0.24 && out_hit_wall) ? 0.0 : (drag * next_vx);
    vy = drag * next_vy;

    // Crucial: ZERO reward shaping toward the pad! Only goal distance + barrier collision.
    const double dist_goal = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
    out_reward = -0.45 * dist_goal - 9.0 * wall_h;
  }
};

Stage11Result run_exp_11_8(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 5;  // [x, y, vx, vy, latch_signal]
  cfg.target_dim = 5;
  cfg.action_dim = 2;
  cfg.wm_det_dim = 24;
  cfg.wm_stoch_dim = 8;
  cfg.seed = seed + 808;

  engine::RedQueenAgent agent_rq(cfg);
  math::DeterministicRng rng(seed + 8008);

  LatchBarrierWorld world;
  const double side = ((seed % 2) == 0) ? 1.0 : -1.0;
  world.pad_x = rng.uniform(-0.95, -0.55);
  world.pad_y = side * rng.uniform(0.90, 1.22);

  constexpr double dt = 0.25;
  constexpr int kExploreEps = 2000;
  double win_obs = 0.0, win_rew = 0.0;
  int win_cnt = 0;

  // Phase 1: Curiosity & Surprise-Prioritized Replay without latch labels -> World Model + Concept Minting
  for (int ep = 0; ep < kExploreEps; ++ep) {
    double x = rng.uniform(-1.45, -0.35);
    double y = rng.uniform(-1.45, 1.45);
    double vx = rng.uniform(-0.5, 0.5);
    double vy = rng.uniform(-0.5, 0.5);
    double latch = 0.0;

    const math::Vector init_obs = make_vec({x, y, vx, vy, latch});
    agent_rq.world_model().observe_initial(init_obs);

    std::vector<math::Vector> acts, obs_seq;
    std::vector<double> rews;
    double bx = rng.uniform(-1.7, 1.7), by = rng.uniform(-1.7, 1.7);
    bool surprising_event = false;

    for (int t = 0; t < 24; ++t) {
      // Shift exploration drift sequentially so agent explores across space within an episode
      if (t == 8 || t == 16) {
        bx = rng.uniform(-1.7, 1.7);
        by = rng.uniform(-1.7, 1.7);
      }
      double ax = std::clamp(0.80 * bx + rng.normal(0.0, 0.85), -2.0, 2.0);
      double ay = std::clamp(0.80 * by + rng.normal(0.0, 0.85), -2.0, 2.0);
      const double prev_latch = latch;
      double rew = 0.0;
      bool wall = false;
      world.step(x, y, vx, vy, latch, ax, ay, dt, rew, wall);
      acts.push_back(make_vec({ax, ay}));
      obs_seq.push_back(make_vec({x, y, vx, vy, latch}));
      rews.push_back(rew);

      // General epistemic novelty / sudden sensory change triggers concept minting & replay
      const double delta_sig = std::abs(latch - prev_latch);
      const double ep_nov = agent_rq.world_model().epistemic_novelty(obs_seq.back());
      if (delta_sig > 0.5 || (ep > 250 && ep_nov > 3.2 && (ep % 20 == 0))) {
        if (delta_sig > 0.5) surprising_event = true;
        engine::DeliberationInput din;
        din.observation = obs_seq.back();
        din.allow_concept_minting = true;
        din.concept_resonance_threshold = 0.86;
        din.enable_plasticity = false;
        din.force_strategy = true;
        din.forced_strategy = engine::CognitiveStrategy::FastAssociativeRecall;
        agent_rq.deliberate_step(din);
      }
    }
    const double lr = 0.011 * (1.0 - 0.82 * (static_cast<double>(ep) / kExploreEps));
    const int replay_k = surprising_event ? 4 : 1;  // General surprise-prioritized replay!
    simulation::WorldModelLoss loss;
    for (int r = 0; r < replay_k; ++r) {
      loss = agent_rq.world_model().learn_trajectory(init_obs, acts, obs_seq, rews, dt, lr);
    }
    win_obs += loss.obs_mse;
    win_rew += loss.reward_mse;
    ++win_cnt;
    if (ep % 500 == 499) {
      curves.push_back({"exp_11_8", ep + 1, win_obs / win_cnt, win_rew / win_cnt});
      win_obs = 0.0;
      win_rew = 0.0;
      win_cnt = 0;
    }
  }

  // IMPORTANT: final_goal[4] = 0.5 is symmetric between latch=0 and latch=1 (zero hint, zero penalty!)
  const math::Vector final_goal = make_vec({1.2, 0.0, 0.0, 0.0, 0.5});
  const math::Vector sub_min = make_vec({-1.25, -1.35, -0.35, -0.35, 0.0});
  const math::Vector sub_max = make_vec({0.35, 1.35, 0.35, 0.35, 1.0});

  auto run_eval = [&](int mode) {
    double x = -1.2, y = 0.0, vx = 0.0, vy = 0.0, latch = 0.0;
    double total_rew = 0.0;
    int wall_hits = 0;
    bool subgoal_reached = false;
    bool used_sub = false;
    math::Vector active_subgoal = final_goal;

    if (mode == 0) {
      const auto plan = agent_rq.plan_autonomous_subgoals(
          make_vec({x, y, vx, vy, latch}), final_goal, 9, -2.0, 2.0, dt, sub_min, sub_max);
      active_subgoal = plan.chosen_subgoal;
      used_sub = plan.subgoal_used;
    }

    agent_rq.world_model().observe_initial(make_vec({x, y, vx, vy, latch}));
    math::Vector prev_act = make_vec({0.0, 0.0});

    for (int t = 0; t < 42; ++t) {
      math::Vector curr = make_vec({x, y, vx, vy, latch});
      if (t > 0 && mode != 1) {
        agent_rq.world_model().observe(prev_act, curr, dt);
      }
      double ax = 0.0, ay = 0.0;
      if (mode == 1) {
        // Greedy proportional direct controller
        ax = std::clamp(2.5 * (1.2 - x) - 0.5 * vx, -2.0, 2.0);
        ay = std::clamp(2.5 * (0.0 - y) - 0.5 * vy, -2.0, 2.0);
      } else if (mode == 2) {
        // Direct World-Model CEM without subgoal decomposition
        const auto p =
            agent_rq.world_model().plan_cem_toward_goal(final_goal, 6.0, 9, 96, 12, 5, -2.0, 2.0, dt);
        ax = p[0][0];
        ay = p[0][1];
      } else {
        if (!subgoal_reached && latch > 0.5) {
          subgoal_reached = true;
        } else if (!subgoal_reached) {
          const double ds = std::sqrt((x - active_subgoal[0]) * (x - active_subgoal[0]) +
                                      (y - active_subgoal[1]) * (y - active_subgoal[1]));
          if (ds < 0.55) subgoal_reached = true;
        }
        const math::Vector& tgt_now = subgoal_reached ? final_goal : active_subgoal;
        const auto p =
            agent_rq.world_model().plan_cem_toward_goal(tgt_now, 6.0, 9, 96, 12, 5, -2.0, 2.0, dt);
        ax = p[0][0];
        ay = p[0][1];
      }

      prev_act = make_vec({ax, ay});
      double rew = 0.0;
      bool wall = false;
      world.step(x, y, vx, vy, latch, ax, ay, dt, rew, wall);
      total_rew += rew;
      if (wall) ++wall_hits;
    }

    const double final_dist = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
    struct EpStats {
      double ret;
      double dist;
      double latch_end;
      int wall_hits;
      double sub_x;
      double sub_y;
      bool used_sub;
    };
    return EpStats{total_rew, final_dist, latch, wall_hits, active_subgoal[0], active_subgoal[1],
                   used_sub};
  };

  const auto st_rq = run_eval(0);
  const auto st_greedy = run_eval(1);
  const auto st_nosub = run_eval(2);

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_8_unforeseen_strategy";
  out.pillar = "Unforeseen Problem Solving";
  out.condition = "Uncoded coupled Latch+Wall world (0 reward hint on pad, neutral goal[4]=0.5)";
  out.primary_metric = st_rq.ret;
  out.baseline_metric = st_greedy.ret;
  out.ablation_metric = st_nosub.ret;
  out.unseen_score = st_rq.dist;
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.passed = (st_rq.latch_end > 0.5) && (st_rq.dist < 0.75) &&
               (st_rq.ret > st_greedy.ret + 100.0) && (st_rq.ret >= st_nosub.ret - 4.0);

  std::ostringstream oss;
  oss << "pad=(" << world.pad_x << "," << world.pad_y << "), invented_sub=("
      << st_rq.sub_x << "," << st_rq.sub_y << "), rq_ret=" << st_rq.ret
      << " (latch=" << st_rq.latch_end << ", dist=" << st_rq.dist
      << "), greedy_ret=" << st_greedy.ret << " (latch=" << st_greedy.latch_end
      << "), no_sub_ret=" << st_nosub.ret << " (latch=" << st_nosub.latch_end << ")";
  out.notes = oss.str();
  return out;
}

std::string serialize_results(const std::vector<Stage11Result>& results,
                              const std::vector<Stage11Result>& multi_seed_results,
                              bool exact_repro,
                              bool multi_seed_ok, std::size_t live_bytes, std::size_t peak_bytes,
                              std::size_t rss_kb,
                              const core::ExperimentFingerprint& fp) {
  auto write_arr = [](std::ostringstream& js, const std::vector<Stage11Result>& vec) {
    for (std::size_t i = 0; i < vec.size(); ++i) {
      const auto& r = vec[i];
      js << "    {\n";
      js << "      \"id\": \"" << core::ExperimentFingerprint::escape_json(r.id) << "\",\n";
      js << "      \"pillar\": \"" << core::ExperimentFingerprint::escape_json(r.pillar) << "\",\n";
      js << "      \"condition\": \"" << core::ExperimentFingerprint::escape_json(r.condition) << "\",\n";
      js << "      \"primary_metric\": " << r.primary_metric << ",\n";
      js << "      \"baseline_metric\": " << r.baseline_metric << ",\n";
      js << "      \"ablation_metric\": " << r.ablation_metric << ",\n";
      js << "      \"unseen_score\": " << r.unseen_score << ",\n";
      js << "      \"compute_ms\": " << r.compute_ms << ",\n";
      js << "      \"peak_tracked_bytes\": " << r.peak_tracked_bytes << ",\n";
      js << "      \"os_vm_rss_kb\": " << r.os_vm_rss_kb << ",\n";
      js << "      \"passed\": " << (r.passed ? "true" : "false") << ",\n";
      js << "      \"notes\": \"" << core::ExperimentFingerprint::escape_json(r.notes) << "\"\n";
      js << "    }" << ((i + 1 < vec.size()) ? "," : "") << "\n";
    }
  };

  std::ostringstream js;
  js << std::fixed << std::setprecision(6);
  js << "{\n";
  js << "  \"stage\": \"11_cognitive_validation\",\n";
  js << "  \"honest_scope\": \"Non-Transformer C++20 cognitive integration; excludes open-ended natural language understanding\",\n";
  js << fp.to_json("  ") << ",\n";
  js << "  \"reproducibility\": {\n";
  js << "    \"exact_bit_identical_rerun\": " << (exact_repro ? "true" : "false") << ",\n";
  js << "    \"multi_seed_pass\": " << (multi_seed_ok ? "true" : "false") << "\n";
  js << "  },\n";
  js << "  \"memory_summary\": {\n";
  js << "    \"tracking_scope\": \"" << core::MemoryTracker::tracking_scope() << "\",\n";
  js << "    \"excludes_stl_heap\": true,\n";
  js << "    \"tracked_live_bytes\": " << live_bytes << ",\n";
  js << "    \"tracked_peak_bytes\": " << peak_bytes << ",\n";
  js << "    \"os_vm_rss_kb\": " << rss_kb << "\n";
  js << "  },\n";
  js << "  \"experiments\": [\n";
  write_arr(js, results);
  js << "  ],\n";
  js << "  \"multi_seed_experiments\": [\n";
  write_arr(js, multi_seed_results);
  js << "  ]\n";
  js << "}\n";
  return js.str();
}

std::vector<Stage11Result> run_all(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  curves.clear();
  std::vector<Stage11Result> res;
  res.push_back(run_exp_11_1(seed, curves));
  res.push_back(run_exp_11_2(seed, curves));
  res.push_back(run_exp_11_3(seed, curves));
  res.push_back(run_exp_11_4(seed, curves));
  res.push_back(run_exp_11_5(seed, curves));
  res.push_back(run_exp_11_6(seed, curves));
  res.push_back(run_exp_11_7(seed, curves));
  res.push_back(run_exp_11_8(seed, curves));
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 3 && std::string(argv[1]) == "--seed") {
    const std::uint64_t single_seed = std::stoull(argv[2]);
    std::vector<CurvePoint> curves_s;
    const auto res_s = run_all(single_seed, curves_s);
    bool ok = true;
    for (const auto& r : res_s) {
      if (!r.passed) ok = false;
      std::cout << (r.passed ? "[PASS] " : "[FAIL] ") << r.id << " (seed=" << single_seed
                << ") | " << r.notes << " | " << r.compute_ms << " ms\n";
    }
    return ok ? 0 : 1;
  }

  std::vector<CurvePoint> curves_a, curves_b, curves_alt;
  const auto res_a = run_all(202611ULL, curves_a);
  const auto res_b = run_all(202611ULL, curves_b);

  bool exact_repro = (res_a.size() == res_b.size());
  for (std::size_t i = 0; i < res_a.size() && exact_repro; ++i) {
    if (res_a[i].primary_metric != res_b[i].primary_metric ||
        res_a[i].unseen_score != res_b[i].unseen_score ||
        res_a[i].passed != res_b[i].passed) {
      exact_repro = false;
    }
  }

  const auto res_alt = run_all(202612ULL, curves_alt);
  bool multi_seed_ok = true;
  for (const auto& r : res_alt) {
    if (!r.passed) {
      multi_seed_ok = false;
      std::cerr << "[MULTI-SEED FAIL] " << r.id << ": " << r.notes << "\n";
    }
  }

  const auto mem = core::MemoryTracker::instance().snapshot();
  const auto fp = core::ExperimentFingerprint::capture(
      "stage11_cognitive_audit",
      "RedQueenConfig per-experiment defaults",
      "primary=202611, rerun=202611, alt=202612, experiments=8",
      {202611ULL, 202612ULL});
  const std::string json_str = serialize_results(res_a, res_alt, exact_repro, multi_seed_ok,
                                                 mem.tracked_live_bytes, mem.tracked_peak_bytes,
                                                 mem.os_vm_rss_kb, fp);

  {
    std::ofstream jf("logs/stage11_cognitive_report.json");
    jf << json_str;
  }
  {
    std::ofstream cf("logs/stage11_cognitive_curves.csv");
    cf << "experiment_id,step,metric_a,metric_b\n";
    for (const auto& p : curves_a) {
      cf << p.id << "," << p.step << "," << p.metric_a << "," << p.metric_b << "\n";
    }
  }

  bool all_passed = exact_repro && multi_seed_ok && (mem.tracked_live_bytes == 0);
  double total_ms = 0.0;
  for (const auto& r : res_a) {
    total_ms += r.compute_ms;
    std::cout << (r.passed ? "[PASS] " : "[FAIL] ") << r.id << " (" << r.pillar << ") | "
              << r.notes << " | " << r.compute_ms << " ms\n";
    if (!r.passed) all_passed = false;
  }

  std::cout << "[STAGE 11 SUMMARY] TotalCompute=" << total_ms << " ms, ExactBitIdentical="
            << (exact_repro ? "true" : "false") << ", MultiSeed=" << (multi_seed_ok ? "true" : "false")
            << ", PeakTrackedKB=" << (mem.tracked_peak_bytes / 1024.0)
            << ", VmRSS_KB=" << mem.os_vm_rss_kb << ", live_bytes=" << mem.tracked_live_bytes << "\n";

  return all_passed ? 0 : 1;
}
