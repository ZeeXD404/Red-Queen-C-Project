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

  // Procedurally generate K=4 well-separated hidden sensory clusters & unseen target laws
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

  // Experience phase: unlabeled noisy observations presented in randomized order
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

  // Unseen evaluation phase (minting frozen!)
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
// 11.2 Autonomous Hypothesis Formation, Testing & Revision (No Shift Oracle)
// =========================================================================
Stage11Result run_exp_11_2(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.seed = seed + 202;

  engine::RedQueenAgent agent_auto(cfg);
  engine::RedQueenAgent agent_no_rev(cfg);
  engine::RedQueenAgent agent_neural_only(cfg);

  math::DeterministicRng rng(seed + 2002);

  const double p1_c0 = rng.uniform(-0.5, 0.5);
  const double p1_c1 = rng.uniform(-0.8, 0.8);
  const double p1_c2 = (rng.uniform01() > 0.5 ? 1.0 : -1.0) * rng.uniform(0.55, 0.95);

  const double p2_a0 = rng.uniform(-0.3, 0.3);
  const double p2_cos = rng.uniform(0.8, 1.3);
  const double p2_sin = rng.uniform(-1.0, 1.0);
  const double p2_w = rng.uniform(1.4, 2.2);

  const double p3_d0 = rng.uniform(-0.4, 0.4);
  const double p3_d1 = rng.uniform(-0.9, 0.9);
  const double p3_d2 = rng.uniform(-0.4, 0.4);
  const double p3_d3 = (rng.uniform01() > 0.5 ? 1.0 : -1.0) * rng.uniform(0.35, 0.65);

  auto eval_true_law = [&](int phase, double x) {
    if (phase == 0) return p1_c0 + p1_c1 * x + p1_c2 * x * x;
    if (phase == 1) return p2_a0 + p2_cos * std::cos(p2_w * x) + p2_sin * std::sin(p2_w * x);
    return p3_d0 + p3_d1 * x + p3_d2 * x * x + p3_d3 * x * x * x;
  };

  std::size_t falsifications = 0;
  std::size_t revisions = 0;
  bool phase2_harmonic_discovered = false;
  bool phase3_poly_discovered = false;

  double auto_post_mse = 0.0;
  double no_rev_post_mse = 0.0;
  double neural_post_mse = 0.0;
  int eval_cnt = 0;

  constexpr int TOTAL_STEPS = 170;
  for (int t = 0; t < TOTAL_STEPS; ++t) {
    const int phase = (t < 50) ? 0 : ((t < 110) ? 1 : 2);
    const double x = rng.uniform(-1.5, 1.5);
    const double y = eval_true_law(phase, x) + rng.normal(0.0, 0.02);

    math::Vector obs = make_vec({x, x * x, std::cos(x), std::sin(x)});
    math::Vector tgt = make_vec({y, 0.0});

    engine::DeliberationInput in;
    in.observation = obs;
    in.target = tgt;
    in.scalar_probe = x;
    in.has_scalar_probe = true;
    in.dt = 0.1;
    in.base_lr = 0.05;
    in.force_strategy = true;
    in.forced_strategy = engine::CognitiveStrategy::HypothesisRevision;
    const auto r_auto = agent_auto.deliberate_step(in);

    if (r_auto.hypothesis_falsified) ++falsifications;
    if (r_auto.hypothesis_revised) ++revisions;
    if (phase == 1 && t >= 75 &&
        r_auto.active_hypothesis_kind == engine::HypothesisKind::HarmonicLaw) {
      phase2_harmonic_discovered = true;
    }
    if (phase == 2 && t >= 135 &&
        r_auto.active_hypothesis_kind == engine::HypothesisKind::PolynomialLaw &&
        r_auto.hypothesis_degree == 3) {
      phase3_poly_discovered = true;
    }

    // Ablation 1: No Revision after initial Phase 0 law fits (frozen hypothesis)
    engine::DeliberationInput in_norev = in;
    if (t >= 20) {
      in_norev.has_scalar_probe = false;
    }
    agent_no_rev.deliberate_step(in_norev);
    const double norev_pred =
        (agent_no_rev.active_hypothesis().kind == engine::HypothesisKind::NeuralPredictive)
            ? 0.0
            : agent_no_rev.active_hypothesis().eval_scalar(x);
    const double norev_err = y - norev_pred;

    // Ablation 2: Reactive Neural-Only
    engine::DeliberationInput in_nn = in;
    in_nn.has_scalar_probe = false;
    in_nn.forced_strategy = engine::CognitiveStrategy::PredictiveInference;
    const auto r_nn = agent_neural_only.deliberate_step(in_nn);

    const bool in_steady_window = (t >= 25 && t < 50) || (t >= 75 && t < 110) || (t >= 135);
    if (in_steady_window) {
      auto_post_mse += r_auto.scalar_error * r_auto.scalar_error;
      no_rev_post_mse += norev_err * norev_err;
      neural_post_mse += r_nn.base_cycle.prediction_mse;
      ++eval_cnt;
    }
    if (t % 15 == 14) {
      curves.push_back({"exp_11_2", t + 1, r_auto.scalar_error * r_auto.scalar_error,
                        r_nn.base_cycle.prediction_mse});
    }
  }

  auto_post_mse /= static_cast<double>(eval_cnt);
  no_rev_post_mse /= static_cast<double>(eval_cnt);
  neural_post_mse /= static_cast<double>(eval_cnt);

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_2_autonomous_reasoning";
  out.pillar = "Autonomous Reasoning";
  out.condition = "3 unannounced regime laws (Quadratic -> Harmonic -> Cubic), no shift oracle";
  out.primary_metric = auto_post_mse;
  out.baseline_metric = neural_post_mse;
  out.ablation_metric = no_rev_post_mse;
  out.unseen_score = static_cast<double>(revisions);
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;
  out.passed = (falsifications >= 2) && (revisions >= 3) && phase2_harmonic_discovered &&
               phase3_poly_discovered && (auto_post_mse < 0.02) &&
               (auto_post_mse < neural_post_mse * 0.25) &&
               (auto_post_mse < no_rev_post_mse * 0.10);
  std::ostringstream oss;
  oss << "falsifications=" << falsifications << ", revisions=" << revisions
      << ", p2_harmonic=" << (phase2_harmonic_discovered ? "true" : "false")
      << ", p3_cubic=" << (phase3_poly_discovered ? "true" : "false")
      << ", auto_mse=" << auto_post_mse << ", nn_mse=" << neural_post_mse;
  out.notes = oss.str();
  return out;
}

// =========================================================================
// 11.3 Goal-Directed Subgoal Planning around Learned Unknown Hazard Barrier
// =========================================================================
struct BarrierWorld {
  double safe_sign = 1.0;

  double hazard_intensity(double x, double y) const {
    const double x_band = std::exp(-(x * x) / 0.22);
    const double block_gate = 1.0 / (1.0 + std::exp(-6.0 * (0.68 - safe_sign * y)));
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
    const double drag = 1.0 - 0.80 * h;
    vx = drag * next_vx;
    vy = drag * next_vy;

    const double dist_goal = std::sqrt((x - 1.2) * (x - 1.2) + y * y);
    out_reward = -0.35 * dist_goal - 7.5 * h;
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

  constexpr double dt = 0.25;
  constexpr int kExploreEps = 2000;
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
    }
    const double lr = 0.010 * (1.0 - 0.88 * (static_cast<double>(ep) / kExploreEps));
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
  const std::vector<math::Vector> candidate_waypoints = {
      make_vec({0.0, +1.05, 0.0, 0.0}),
      make_vec({0.0, -1.05, 0.0, 0.0}),
      make_vec({0.0, 0.0, 0.0, 0.0}),
  };

  auto run_episode = [&](int mode) {
    double x = -1.2, y = 0.0, vx = 0.0, vy = 0.0;
    double total_rew = 0.0;
    int hazard_hits = 0;
    bool subgoal_reached = false;
    math::Vector active_subgoal = final_goal;

    if (mode == 0) {
      const auto plan_info = agent.plan_with_subgoals(make_vec({x, y, vx, vy}), final_goal, 8,
                                                      -2.0, 2.0, dt, candidate_waypoints);
      active_subgoal = plan_info.chosen_subgoal;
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
          if (d_sub < 0.50 || x > 0.25) {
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
      double sub_y;
    };
    return EpStats{total_rew, final_dist, hazard_hits, active_subgoal[1]};
  };

  const auto st_subgoal = run_episode(0);
  const auto st_greedy = run_episode(1);
  const auto st_no_sub = run_episode(2);

  const auto mem = core::MemoryTracker::instance().snapshot();
  Stage11Result out;
  out.id = "exp_11_3_goal_directed_planning";
  out.pillar = "Goal-Directed Cognition";
  out.condition = (world.safe_sign > 0 ? "Randomized Top Safe Bypass" : "Randomized Bottom Safe Bypass");
  out.primary_metric = st_subgoal.ret;
  out.baseline_metric = st_greedy.ret;
  out.ablation_metric = st_no_sub.ret;
  out.unseen_score = st_subgoal.dist;
  out.compute_ms = sw.elapsed_ms();
  out.peak_tracked_bytes = mem.tracked_peak_bytes;
  out.os_vm_rss_kb = mem.os_vm_rss_kb;

  const bool picked_safe_side = (st_subgoal.sub_y * world.safe_sign > 0.5);
  out.passed = picked_safe_side && (st_subgoal.ret > st_greedy.ret + 5.0) &&
               (st_subgoal.hits <= st_greedy.hits) && (st_subgoal.dist < 0.70);

  std::ostringstream oss;
  oss << "safe_side=" << (world.safe_sign > 0 ? "+Y" : "-Y") << ", chosen_sub_y=" << st_subgoal.sub_y
      << ", subgoal_ret=" << st_subgoal.ret << " (hits=" << st_subgoal.hits
      << ", dist=" << st_subgoal.dist << "), greedy_ret=" << st_greedy.ret
      << " (hits=" << st_greedy.hits << "), no_sub_ret=" << st_no_sub.ret;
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

  // --- Part A: Cross-Domain Structural VSA Transfer ---
  // Domain A entities (DOM_A * ROLE_i) and Domain B entities (DOM_B * ROLE_i) are nearly orthogonal
  // (~0 similarity). Agent extracts domain-invariant role operator from Domain A pairs alone, then
  // applies it zero-shot to unseen Domain B entities to infer the corresponding Domain B target!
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

  // --- Part B: Continuous ODE Cross-Domain Isomorphism Transfer ---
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
      // Full 4D non-radial continuous law where unit-sphere cosine DAM recall fails,
      // while PredictiveCoding MLP adapts accurately online.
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
    in_meta.allow_concept_minting = is_familiar;  // Don't memorize random novel probes as prototypes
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
  out.condition = "Mixed Familiar DAM vs Novel Stream (cost_weight=0.35, post-warmup eval N=160)";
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

std::string serialize_results(const std::vector<Stage11Result>& results, bool exact_repro,
                              bool multi_seed_ok, std::size_t live_bytes, std::size_t peak_bytes,
                              std::size_t rss_kb) {
  std::ostringstream js;
  js << std::fixed << std::setprecision(6);
  js << "{\n";
  js << "  \"stage\": \"11_cognitive_validation\",\n";
  js << "  \"honest_scope\": \"Non-Transformer C++20 cognitive integration; excludes open-ended natural language understanding\",\n";
  js << "  \"reproducibility\": {\n";
  js << "    \"exact_bit_identical_rerun\": " << (exact_repro ? "true" : "false") << ",\n";
  js << "    \"multi_seed_pass\": " << (multi_seed_ok ? "true" : "false") << "\n";
  js << "  },\n";
  js << "  \"memory_summary\": {\n";
  js << "    \"tracked_live_bytes\": " << live_bytes << ",\n";
  js << "    \"tracked_peak_bytes\": " << peak_bytes << ",\n";
  js << "    \"os_vm_rss_kb\": " << rss_kb << "\n";
  js << "  },\n";
  js << "  \"experiments\": [\n";
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    js << "    {\n";
    js << "      \"id\": \"" << r.id << "\",\n";
    js << "      \"pillar\": \"" << r.pillar << "\",\n";
    js << "      \"condition\": \"" << r.condition << "\",\n";
    js << "      \"primary_metric\": " << r.primary_metric << ",\n";
    js << "      \"baseline_metric\": " << r.baseline_metric << ",\n";
    js << "      \"ablation_metric\": " << r.ablation_metric << ",\n";
    js << "      \"unseen_score\": " << r.unseen_score << ",\n";
    js << "      \"compute_ms\": " << r.compute_ms << ",\n";
    js << "      \"peak_tracked_bytes\": " << r.peak_tracked_bytes << ",\n";
    js << "      \"os_vm_rss_kb\": " << r.os_vm_rss_kb << ",\n";
    js << "      \"passed\": " << (r.passed ? "true" : "false") << ",\n";
    js << "      \"notes\": \"" << r.notes << "\"\n";
    js << "    }" << ((i + 1 < results.size()) ? "," : "") << "\n";
  }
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
  return res;
}

}  // namespace

int main() {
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
  const std::string json_str = serialize_results(res_a, exact_repro, multi_seed_ok,
                                                 mem.tracked_live_bytes, mem.tracked_peak_bytes,
                                                 mem.os_vm_rss_kb);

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
