#include "redqueen/core/memory_arena.hpp"
#include "redqueen/math/activations.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/memory/working_memory.hpp"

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

void test_working_memory_gating() {
  memory::WorkingMemory wm(4, 8, 0.9);
  math::Vector a(8, 1.0), b(8, -1.0);

  // Go gate opens slot 0
  wm.write_slot(0, a, 1.0, 2.0, 1);
  require(wm.read_slot(0).occupied, "WM slot 0 should be occupied");
  require(math::cosine_similarity(wm.read_slot(0).content.span(), a.span()) > 0.99,
          "WM Go gate encode failed");

  // NoGo gate (gate=0.0) protects slot 0 from distractor b
  wm.write_slot(0, b, 0.0, 0.5, 2);
  require(math::cosine_similarity(wm.read_slot(0).content.span(), a.span()) > 0.99,
          "WM NoGo gate failed to protect existing memory");

  std::size_t best_slot = 99;
  double best_sim = 0.0;
  require(wm.find_most_similar(a, best_slot, best_sim) && best_slot == 0,
          "WM similarity lookup failed");
  std::cout << "[PASS] WorkingMemory Go/NoGo gating & similarity lookup\n";
}

void test_dam_capacity_and_noise_recall() {
  constexpr std::size_t D = 64;
  constexpr std::size_t K = 80;  // Exceeds classical Hopfield 0.14*64 ~= 9 patterns!
  math::DeterministicRng rng(2026);

  std::vector<math::Vector> keys(K), vals(K);
  for (std::size_t i = 0; i < K; ++i) {
    keys[i] = math::Vector(D);
    vals[i] = math::Vector(D);
    for (std::size_t d = 0; d < D; ++d) {
      keys[i][d] = rng.rademacher();
      vals[i][d] = rng.normal(0.0, 1.0);
    }
  }

  auto eval_dam = [&](std::size_t power) {
    memory::DamConfig cfg;
    cfg.key_dim = D;
    cfg.value_dim = D;
    cfg.max_patterns = 256;
    cfg.poly_power = power;
    cfg.recall_steps = 10;
    cfg.recall_step_size = 0.9;
    memory::DenseAssociativeMemory dam(cfg);
    for (std::size_t i = 0; i < K; ++i) {
      dam.store_episodic(keys[i], vals[i], 1.0, i + 1);
    }
    int correct = 0;
    math::Vector rec_key, rec_val;
    double e_fin = 0.0, best_cos = 0.0;
    for (std::size_t i = 0; i < K; ++i) {
      math::Vector noisy(D);
      for (std::size_t d = 0; d < D; ++d) {
        noisy[d] = keys[i][d] + rng.normal(0.0, 0.55);
      }
      if (dam.recall_full(noisy, rec_key, rec_val, e_fin, best_cos)) {
        if (math::cosine_similarity(rec_val.span(), vals[i].span()) > 0.90) {
          ++correct;
        }
      }
    }
    return static_cast<double>(correct) / static_cast<double>(K);
  };

  const double acc_p2 = eval_dam(2);   // Classical Hopfield
  const double acc_p8 = eval_dam(8);   // Dense Associative Memory
  std::cout << "[EXP 4.1] DAM Noisy Recall (K=" << K << ", D=" << D << "): Classical Hopfield p=2 acc="
            << (acc_p2 * 100.0) << "% vs Polynomial DAM p=8 acc=" << (acc_p8 * 100.0) << "%\n";
  require(acc_p8 > 0.90 && acc_p8 > acc_p2 + 0.30,
          "Polynomial DAM p=8 did not significantly outperform classical Hopfield p=2");
}

void test_cls_continual_learning_vs_forgetting() {
  // Task A: 4 orthogonal-plane inputs -> target +0.8/-0.8
  // Task B: 4 disjoint inputs -> target -0.7/+0.7
  constexpr std::size_t D_IN = 8;
  struct Sample { math::Vector x; math::Vector y; };
  std::vector<Sample> task_a, task_b;
  for (int i = 0; i < 4; ++i) {
    math::Vector xa(D_IN, 0.0), ya(1);
    xa[i] = 1.0;
    ya[0] = (i % 2 == 0) ? 0.8 : -0.8;
    task_a.push_back({xa, ya});

    math::Vector xb(D_IN, 0.0), yb(1);
    xb[4 + i] = 1.0;
    yb[0] = (i % 2 == 0) ? -0.7 : 0.7;
    task_b.push_back({xb, yb});
  }

  auto run_continual = [&](std::size_t replay_k, const char* label) {
    memory::DamConfig dcfg;
    dcfg.key_dim = D_IN;
    dcfg.value_dim = 1;
    dcfg.max_patterns = 64;
    dcfg.poly_power = 6;

    neural::PredictiveCodingConfig pcfg;
    pcfg.layer_dims = {1, 16, D_IN};
    pcfg.inference_steps = 25;
    pcfg.inference_lr = 0.2;
    pcfg.weight_decay = 1e-4;
    pcfg.seed = 4040;

    memory::ComplementaryLearningSystem cls(dcfg, pcfg, 5050);

    auto eval_task = [&](const std::vector<Sample>& ts) {
      double mse = 0.0;
      math::Vector pred(1);
      for (const auto& s : ts) {
        cls.predict(s.x, pred);
        mse += math::mse_loss(pred.span(), s.y.span());
      }
      return mse / static_cast<double>(ts.size());
    };

    // Phase 1: Learn Task A
    std::uint64_t step = 1;
    for (int ep = 0; ep < 120; ++ep) {
      for (const auto& s : task_a) {
        cls.learn_experience(s.x, s.y, 0.05, replay_k, step++);
      }
    }
    const double mse_a_after_a = eval_task(task_a);

    // Phase 2: Learn Task B sequentially
    for (int ep = 0; ep < 120; ++ep) {
      for (const auto& s : task_b) {
        cls.learn_experience(s.x, s.y, 0.05, replay_k, step++);
      }
    }
    const double mse_a_after_b = eval_task(task_a);
    const double mse_b_after_b = eval_task(task_b);
    std::cout << "[" << label << "] TaskA MSE after A=" << mse_a_after_a
              << " -> after B=" << mse_a_after_b << " | TaskB MSE=" << mse_b_after_b << "\n";
    return mse_a_after_b;
  };

  const double mse_a_replay = run_continual(6, "CLS_WithReplay_k6");
  const double mse_a_noreplay = run_continual(0, "Ablation_NoReplay_k0");
  require(mse_a_replay < 0.02 && mse_a_replay < mse_a_noreplay * 0.25,
          "CLS interleaved replay failed to prevent catastrophic forgetting compared to no-replay ablation");
  std::cout << "[PASS] CLS interleaved replay mitigated catastrophic forgetting\n";
}

}  // namespace

int main() {
  test_working_memory_gating();
  test_dam_capacity_and_noise_recall();
  test_cls_continual_learning_vs_forgetting();
  const auto snap = core::MemoryTracker::instance().snapshot();
  require(snap.tracked_live_bytes == 0, "Tracked AlignedBuffer leak in Stage 4");
  std::cout << "[PASS] Stage 4 memory systems verified; tracked_aligned_live_bytes=0 ("
            << core::MemoryTracker::tracking_scope() << ")\n";
  return 0;
}
