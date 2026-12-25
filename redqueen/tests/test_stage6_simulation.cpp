#include "redqueen/core/memory_arena.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace redqueen;

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

// 1D/2D Continuous Control Point-Mass Reaching Task:
// State: (pos_x, pos_y, vel_x, vel_y); Target: (0.0, 0.0); Action: acceleration (ax, ay) in [-1, 1]
// Reward: -distance_to_target (higher = closer to goal)
struct PointMassEnv {
  double x = 0.0, y = 0.0, vx = 0.0, vy = 0.0;
  double dt = 0.2;

  void reset(math::DeterministicRng& rng) {
    x = rng.uniform(-1.5, 1.5);
    y = rng.uniform(-1.5, 1.5);
    vx = 0.0;
    vy = 0.0;
  }

  math::Vector obs() const {
    math::Vector o(4);
    o[0] = x; o[1] = y; o[2] = vx; o[3] = vy;
    return o;
  }

  double step(const math::Vector& act) {
    const double ax = std::clamp(act[0], -1.0, 1.0);
    const double ay = std::clamp(act[1], -1.0, 1.0);
    vx = 0.85 * vx + dt * ax;
    vy = 0.85 * vy + dt * ay;
    x += dt * vx;
    y += dt * vy;
    const double dist = std::sqrt(x * x + y * y);
    return -dist;
  }
};

void test_rssm_imagination_and_cem_planning() {
  simulation::WorldModelConfig cfg;
  cfg.obs_dim = 4;
  cfg.action_dim = 2;
  cfg.det_dim = 24;
  cfg.stoch_dim = 8;
  cfg.kl_beta = 0.02;
  cfg.seed = 202608;

  simulation::LatentWorldModel wm(cfg);
  PointMassEnv env;
  math::DeterministicRng rng(9999);

  // Phase 1: Train World Model on exploratory experience via BPTT + Open-Loop Latent Overshooting
  double early_obs_mse = 0.0, late_obs_mse = 0.0;
  double early_rew_mse = 0.0, late_rew_mse = 0.0;
  constexpr int kTrainEpisodes = 1600;
  for (int ep = 0; ep < kTrainEpisodes; ++ep) {
    env.reset(rng);
    const math::Vector init_obs = env.obs();
    std::vector<math::Vector> actions(15);
    std::vector<math::Vector> observations(15);
    std::vector<double> rewards(15);

    for (int t = 0; t < 15; ++t) {
      math::Vector act(2);
      act[0] = rng.uniform(-1.0, 1.0);
      act[1] = rng.uniform(-1.0, 1.0);
      rewards[t] = env.step(act);
      actions[t] = std::move(act);
      observations[t] = env.obs();
    }
    const double progress = static_cast<double>(ep) / static_cast<double>(kTrainEpisodes);
    const double lr = 0.012 * (1.0 - 0.8 * progress);
    const auto loss = wm.learn_trajectory(init_obs, actions, observations, rewards, env.dt, lr);
    require(std::isfinite(loss.total), "WorldModel produced non-finite loss");
    if (ep < 20) {
      early_obs_mse += loss.obs_mse;
      early_rew_mse += loss.reward_mse;
    }
    if (ep >= kTrainEpisodes - 20) {
      late_obs_mse += loss.obs_mse;
      late_rew_mse += loss.reward_mse;
    }
  }
  early_obs_mse /= 20.0;
  late_obs_mse /= 20.0;
  early_rew_mse /= 20.0;
  late_rew_mse /= 20.0;
  std::cout << "[EXP 6.1] WorldModel ObsMSE: " << early_obs_mse << " -> " << late_obs_mse
            << " | RewMSE: " << early_rew_mse << " -> " << late_rew_mse << "\n";
  require(late_obs_mse < early_obs_mse * 0.2, "WorldModel failed to reduce open-loop transition MSE");

  // Phase 2: Evaluate CEM mental simulation vs random policy on unseen initial conditions
  auto eval_policy = [&](bool use_cem) {
    double total_final_dist = 0.0;
    double total_return = 0.0;
    math::DeterministicRng eval_rng(424242);
    for (int ep = 0; ep < 12; ++ep) {
      env.reset(eval_rng);
      wm.observe_initial(env.obs());

      for (int t = 0; t < 15; ++t) {
        math::Vector act(2);
        if (use_cem) {
          const auto plan = wm.plan_cem(8, 60, 10, 4, -1.0, 1.0, env.dt);
          act = plan[0];
        } else {
          act[0] = eval_rng.uniform(-1.0, 1.0);
          act[1] = eval_rng.uniform(-1.0, 1.0);
        }
        const double r = env.step(act);
        total_return += r;
        wm.observe(act, env.obs(), env.dt);
      }
      total_final_dist += std::sqrt(env.x * env.x + env.y * env.y);
    }
    return std::pair<double, double>{total_return / 12.0, total_final_dist / 12.0};
  };

  const auto [rand_ret, rand_dist] = eval_policy(false);
  const auto [cem_ret, cem_dist] = eval_policy(true);

  std::cout << "[EXP 6.2] Point-Mass Control: Random Return=" << rand_ret << " (final_dist="
            << rand_dist << ") vs CEM Imagination Return=" << cem_ret
            << " (final_dist=" << cem_dist << ")\n";
  require(cem_ret > rand_ret + 3.0 && cem_dist < rand_dist * 0.5,
          "CEM mental simulation did not outperform random baseline");

  // Phase 3: Verify ISimulationEngine rollout contract
  const auto init_lat = wm.current_latent();
  std::vector<math::Vector> actions(4, math::Vector(2, 0.5));
  const auto hyp = wm.rollout(init_lat, actions);
  require(hyp.trajectory_states.size() == 4, "Rollout trajectory length mismatch");
}

}  // namespace

int main() {
  test_rssm_imagination_and_cem_planning();
  const auto snap = core::MemoryTracker::instance().snapshot();
  require(snap.tracked_live_bytes == 0, "Tracked AlignedBuffer leak in Stage 6");
  std::cout << "[PASS] Stage 6 RSSM imagination & CEM planning verified; tracked_aligned_live_bytes=0 ("
            << core::MemoryTracker::tracking_scope() << ")\n";
  return 0;
}
