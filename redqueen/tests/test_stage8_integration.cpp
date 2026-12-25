#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"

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

math::Vector make_regime_target(const math::Vector& x, int regime) {
  math::Vector y(2, 0.0);
  if (regime == 0) {
    y[0] = std::tanh(0.8 * x[0] - 0.5 * x[1] + 0.3 * x[2]);
    y[1] = std::tanh(-0.4 * x[1] + 0.7 * x[3] + 0.2 * x[0]);
  } else {
    // Abrupt regime shift: sign-inverted & cross-coupled nonlinear mapping
    y[0] = std::tanh(-0.9 * x[0] + 0.6 * x[2] + 0.4 * x[3]);
    y[1] = std::tanh(0.7 * x[1] - 0.5 * x[0] - 0.3 * x[2]);
  }
  return y;
}

void test_end_to_end_regime_shift_and_self_correction() {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.latent_dim = 16;
  cfg.pc_hidden_dim = 24;
  cfg.seed = 202688;

  engine::RedQueenAgent agent_adaptive(cfg);
  engine::RedQueenAgent agent_frozen(cfg);

  math::DeterministicRng rng(7777);

  auto eval_regime = [&](engine::RedQueenAgent& ag, int regime) {
    double mse = 0.0;
    math::DeterministicRng erng(5555);
    for (int i = 0; i < 40; ++i) {
      math::Vector x(4);
      for (std::size_t d = 0; d < 4; ++d) x[d] = erng.uniform(-1.0, 1.0);
      const math::Vector y = make_regime_target(x, regime);
      const auto res = ag.cognitive_step(x, y, 0.1, 0.0, false);
      mse += res.prediction_mse;
    }
    return mse / 40.0;
  };

  // Phase 1: Train both agents on Regime 0
  for (int step = 0; step < 300; ++step) {
    math::Vector x(4);
    for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.0, 1.0);
    const math::Vector y = make_regime_target(x, 0);
    agent_adaptive.cognitive_step(x, y, 0.1, 0.05, true);
    agent_frozen.cognitive_step(x, y, 0.1, 0.05, true);
  }
  const double r0_mse = eval_regime(agent_adaptive, 0);
  require(r0_mse < 0.06, "Integrated agent failed to learn Regime 0");

  // Phase 2: Sudden Regime 1 Shift -> Verify SelfEvaluator anomaly detection + self-correction
  bool saw_anomaly = false;
  double total_latency_ms = 0.0;
  std::size_t peak_live = 0;
  for (int step = 0; step < 260; ++step) {
    math::Vector x(4);
    for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.0, 1.0);
    const math::Vector y = make_regime_target(x, 1);

    const auto res_ad = agent_adaptive.cognitive_step(x, y, 0.1, 0.06, true);
    agent_frozen.cognitive_step(x, y, 0.1, 0.0, false);  // Frozen ablation

    if (step < 15 && res_ad.eval.anomaly_detected) {
      saw_anomaly = true;
    }
    require(res_ad.within_budget, "Cognitive budget exceeded");
    total_latency_ms += res_ad.step_latency_ms;
    peak_live = std::max(peak_live, res_ad.tracked_live_bytes);
  }

  const double r1_adaptive_mse = eval_regime(agent_adaptive, 1);
  const double r1_frozen_mse = eval_regime(agent_frozen, 1);
  const double avg_latency_ms = total_latency_ms / 260.0;

  std::cout << "[EXP 8.1] Integrated Regime0 MSE=" << r0_mse
            << " -> Regime1 FrozenMSE=" << r1_frozen_mse
            << " vs Self-Corrected AdaptiveMSE=" << r1_adaptive_mse
            << " (anomaly_detected=" << (saw_anomaly ? "true" : "false")
            << ", avg_step_ms=" << avg_latency_ms << ")\n";

  require(saw_anomaly, "SelfEvaluator failed to trigger anomaly on abrupt regime shift");
  require(r1_adaptive_mse < r1_frozen_mse * 0.25 && r1_adaptive_mse < 0.06,
          "Adaptive agent failed to self-correct after regime shift");
  require(avg_latency_ms < 2.0, "Integrated cognitive step latency exceeded 2.0 ms");
}

void test_cross_module_reasoning_math_and_budget() {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.seed = 202699;

  engine::RedQueenAgent agent(cfg);

  // 1) VSA symbolic knowledge graph + query
  agent.register_relation("Hippocampus", "supports", "EpisodicRecall");
  agent.register_relation("PrefrontalCortex", "supports", "WorkingMemory");
  agent.register_relation("Cerebellum", "supports", "MotorTiming");

  const auto ans = agent.query_relation("Hippocampus", "supports", 2);
  require(!ans.empty() && ans[0].symbol == "EpisodicRecall",
          "Integrated VSA query failed");

  // 2) MathProcessor evaluation + BIC law discovery
  double expr_val = 0.0;
  require(agent.solve_math("2.5 * (4.0 + 6.0) - sqrt(16)", expr_val),
          "Integrated MathProcessor expression failed");
  require(std::abs(expr_val - 21.0) < 1e-9, "Integrated math value wrong");

  std::vector<double> xs, ys;
  for (int i = -4; i <= 4; ++i) {
    const double x = static_cast<double>(i);
    xs.push_back(x);
    ys.push_back(1.5 - 2.0 * x + 0.75 * x * x);
  }
  const auto law = agent.discover_law(xs, ys, 4);
  require(law.degree == 2 && law.mse < 1e-8, "Integrated BIC law discovery failed");

  // 3) Consolidation check
  const double replay_err = agent.consolidate(5, 0.02);
  require(std::isfinite(replay_err), "Consolidate returned non-finite error");

  const auto snap = core::MemoryTracker::instance().snapshot();
  std::cout << "[EXP 8.2] VSA query='" << ans[0].symbol << "' (sim=" << ans[0].similarity
            << "), Math='2.5*(4+6)-sqrt(16)'=" << expr_val
            << ", LawDeg=" << law.degree << ", PeakTrackedKB="
            << (snap.tracked_peak_bytes / 1024.0) << ", VmRSS_KB=" << snap.os_vm_rss_kb << "\n";
}

}  // namespace

int main() {
  test_end_to_end_regime_shift_and_self_correction();
  test_cross_module_reasoning_math_and_budget();
  const auto snap = core::MemoryTracker::instance().snapshot();
  require(snap.tracked_live_bytes == 0, "Tracked AlignedBuffer leak detected in Stage 8 integration");
  std::cout << "[PASS] Stage 8 full 10-subsystem integration & optimization verified; tracked_aligned_live_bytes=0 ("
            << core::MemoryTracker::tracking_scope() << ")\n";
  return 0;
}
