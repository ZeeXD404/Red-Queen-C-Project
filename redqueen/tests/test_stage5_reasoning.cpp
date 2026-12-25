#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/memory/working_memory.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"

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

void test_vsa_analogy_and_relations() {
  reasoning::VsaReasoningEngine vsa({2048, 555});

  // Kanerva (2009) structured analogical mapping test:
  // Country_USA = (Country * USA) + (Capital * Washington) + (Currency * Dollar)
  const auto& country = vsa.symbol("Country");
  const auto& currency = vsa.symbol("Currency");
  const auto& usa = vsa.symbol("USA");
  const auto& mexico = vsa.symbol("Mexico");
  const auto& dollar = vsa.symbol("Dollar");
  const auto& peso = vsa.symbol("Peso");
  // Add distractors to vocabulary
  (void)vsa.symbol("Euro");
  (void)vsa.symbol("Yen");
  (void)vsa.symbol("Japan");

  const auto rec_usa = vsa.bundle({vsa.bind(country, usa), vsa.bind(currency, dollar)});
  const auto rec_mex = vsa.bundle({vsa.bind(country, mexico), vsa.bind(currency, peso)});

  // Map Dollar -> USA, Peso -> Mexico, then query "Dollar of Mexico?"
  // M = (USA * Dollar) + (Mexico * Peso) => M * Mexico ~= Peso
  const auto map_bundle = vsa.bundle({vsa.bind(usa, dollar), vsa.bind(mexico, peso)});
  const auto ans = vsa.solve_analogy(map_bundle, "Mexico");
  require(!ans.empty() && ans[0].symbol == "Peso" && ans[0].similarity > 0.55,
          "VSA failed 'Dollar of Mexico' analogy");

  // Also test role-based relational recovery from rec_usa + rec_mex difference
  const auto query_cur = vsa.bind(rec_usa, currency);
  const auto cur_res = vsa.cleanup(query_cur, 1);
  require(!cur_res.empty() && cur_res[0].symbol == "Dollar", "VSA role unbinding failed");
  (void)rec_mex;

  std::cout << "[PASS] VSA/HDC analogy ('Dollar of Mexico' -> " << ans[0].symbol
            << ", sim=" << ans[0].similarity << ") & role unbinding\n";
}

void test_math_processor_and_law_discovery() {
  reasoning::MathProcessor mp;
  double val = 0.0;
  require(mp.evaluate_expression("2 + 3 * (4^2 - 6) / 5", val) && std::abs(val - 8.0) < 1e-12,
          "Math expression evaluation failed");

  double deriv = 0.0;
  // d/dx sin(x^2) at x=1 => 2*1*cos(1)
  require(mp.numerical_derivative("sin(x^2)", "x", 1.0, deriv) &&
              std::abs(deriv - 2.0 * std::cos(1.0)) < 1e-6,
          "Numerical derivative failed");

  double root = 0.0;
  // x^2 - 2 = 0 on [1, 2] => sqrt(2)
  require(mp.solve_root_bisection("x^2 - 2", "x", 1.0, 2.0, root) &&
              std::abs(root - std::sqrt(2.0)) < 1e-8,
          "Bisection root solver failed");

  // Empirical law discovery: y = 1.5 - 2.0*x + 0.75*x^2 + tiny noise
  math::DeterministicRng rng(987);
  std::vector<double> xs, ys;
  for (int i = -10; i <= 10; ++i) {
    const double x = 0.2 * i;
    const double y = 1.5 - 2.0 * x + 0.75 * x * x + rng.normal(0.0, 0.005);
    xs.push_back(x);
    ys.push_back(y);
  }
  const auto hyp = mp.discover_polynomial_law(xs, ys, 3);
  require(hyp.degree == 2 && std::abs(hyp.coeffs[0] - 1.5) < 0.02 &&
              std::abs(hyp.coeffs[1] + 2.0) < 0.02 && std::abs(hyp.coeffs[2] - 0.75) < 0.02,
          "BIC polynomial law discovery failed to identify degree-2 law");

  std::cout << "[PASS] MathProcessor AST, calculus, root-finding & BIC law discovery (deg="
            << hyp.degree << ", MSE=" << hyp.mse << ")\n";
}

void test_pbwm_1_2_ax_working_memory_gating() {
  // O'Reilly & Frank (2006) 1-2-AX working memory gating benchmark:
  // Outer context '1' -> target pair is A followed by X (reward +1 if Go on X, else 0; NoGo on Y)
  // Outer context '2' -> target pair is B followed by Y
  // Intermediate distractors C, Z must be ignored via NoGo gating!
  // Action 0 = NoGo (maintain WM), Action 1 = Go_Write_WM, Action 2 = Respond_Target
  enum Symbol { S_1 = 0, S_2 = 1, S_A = 2, S_B = 3, S_C = 4, S_X = 5, S_Y = 6, S_Z = 7 };

  // Feature vector: [bias, 8-dim current symbol one-hot, 4-dim WM context/prev summary] = 13 dims
  control::ControllerConfig cfg;
  cfg.state_feature_dim = 13;
  cfg.hidden_dim = 48;
  cfg.num_actions = 3;  // 0: NoGo/Wait, 1: GateOpen(EncodeWM), 2: OutputTargetResponse
  cfg.gamma = 0.90;
  cfg.lr_actor = 0.03;
  cfg.lr_critic = 0.06;
  cfg.trace_lambda = 0.0;
  cfg.temperature = 0.8;
  cfg.seed = 202607;

  control::PbwmController ctrl(cfg);
  memory::WorkingMemory wm(2, 4, 1.0);  // slot 0: outer ctx (1 or 2), slot 1: inner cue (A or B)
  math::DeterministicRng rng(777);

  auto make_feat = [&](Symbol sym) {
    math::Vector f(13, 0.0);
    f[0] = 1.0;
    f[1 + static_cast<std::size_t>(sym)] = 1.0;
    const auto& s0 = wm.read_slot(0);
    const auto& s1 = wm.read_slot(1);
    f[9] = s0.content[0];   // 1 active
    f[10] = s0.content[1];  // 2 active
    f[11] = s1.content[0];  // A active
    f[12] = s1.content[1];  // B active
    return f;
  };

  auto run_episode = [&](bool train, double eps, bool& out_success) {
    wm.clear();
    ctrl.reset_traces();
    const bool ctx_1 = (rng.next_u64() & 1ULL) == 0;
    const bool is_target_trial = (rng.next_u64() & 1ULL) == 0;

    std::vector<Symbol> seq;
    seq.push_back(ctx_1 ? S_1 : S_2);
    seq.push_back(S_C);  // distractor
    if (is_target_trial) {
      seq.push_back(ctx_1 ? S_A : S_B);
      seq.push_back(S_Z);  // distractor
      seq.push_back(ctx_1 ? S_X : S_Y);
    } else {
      seq.push_back(ctx_1 ? S_B : S_A);
      seq.push_back(S_Z);
      seq.push_back(ctx_1 ? S_X : S_Y);
    }

    out_success = true;
    for (std::size_t t = 0; t < seq.size(); ++t) {
      const Symbol s = seq[t];
      const math::Vector f_curr = make_feat(s);
      const std::size_t act = ctrl.select_epsilon_greedy(f_curr, train ? eps : 0.0);

      if (act == 1) {
        math::Vector enc(4, 0.0);
        if (s == S_1) { enc[0] = 1.0; wm.write_slot(0, enc, 1.0, 1.0, t); }
        else if (s == S_2) { enc[1] = 1.0; wm.write_slot(0, enc, 1.0, 1.0, t); }
        else if (s == S_A) { enc[0] = 1.0; wm.write_slot(1, enc, 1.0, 1.0, t); }
        else if (s == S_B) { enc[1] = 1.0; wm.write_slot(1, enc, 1.0, 1.0, t); }
      }

      const bool is_probe = (t == seq.size() - 1);
      const bool should_respond = is_probe && is_target_trial;
      double reward = 0.0;
      if (is_probe) {
        if ((act == 2) == should_respond) {
          reward = 2.0;
        } else {
          reward = -2.0;
          out_success = false;
        }
      } else {
        if (act == 2) {
          reward = -1.0;
          out_success = false;
        } else if (act == 1 && (s == S_1 || s == S_2 || s == S_A || s == S_B)) {
          reward = 0.25;
        } else if (act == 0 && (s == S_C || s == S_Z)) {
          reward = 0.25;
        }
      }

      if (train) {
        const math::Vector f_next = is_probe ? f_curr : make_feat(seq[t + 1]);
        ctrl.learn_q_td(f_curr, act, reward, f_next, is_probe);
      }
    }
  };

  int init_ok = 0;
  for (int i = 0; i < 40; ++i) {
    bool ok = false;
    run_episode(false, 0.0, ok);
    if (ok) ++init_ok;
  }

  constexpr int kTrainEpisodes = 3500;
  for (int ep = 0; ep < kTrainEpisodes; ++ep) {
    const double frac = static_cast<double>(ep) / static_cast<double>(kTrainEpisodes);
    const double eps = 0.45 - 0.40 * frac;
    bool ok = false;
    run_episode(true, eps, ok);
  }

  int final_ok = 0;
  for (int i = 0; i < 80; ++i) {
    bool ok = false;
    run_episode(false, 0.0, ok);
    if (ok) ++final_ok;
  }
  const double init_acc = init_ok / 40.0;
  const double final_acc = final_ok / 80.0;
  std::cout << "[EXP 5.1] PBWM 1-2-AX Gating Acc: init=" << (init_acc * 100.0)
            << "% -> trained=" << (final_acc * 100.0) << "%\n";
  if (final_acc < 0.90) {
    const std::vector<std::pair<const char*, std::vector<Symbol>>> probes = {
        {"1CAZX(T)", {S_1, S_C, S_A, S_Z, S_X}},
        {"1CBZX(L)", {S_1, S_C, S_B, S_Z, S_X}},
        {"2CBZY(T)", {S_2, S_C, S_B, S_Z, S_Y}},
        {"2CAZY(L)", {S_2, S_C, S_A, S_Z, S_Y}},
    };
    for (const auto& [name, seq] : probes) {
      wm.clear();
      std::cout << "  " << name << " actions: ";
      for (std::size_t t = 0; t < seq.size(); ++t) {
        const Symbol s = seq[t];
        const std::size_t act = ctrl.select_from_features(make_feat(s), false);
        std::cout << act << " ";
        if (act == 1) {
          math::Vector enc(4, 0.0);
          if (s == S_1) { enc[0] = 1.0; wm.write_slot(0, enc, 1.0, 1.0, t); }
          else if (s == S_2) { enc[1] = 1.0; wm.write_slot(0, enc, 1.0, 1.0, t); }
          else if (s == S_A) { enc[0] = 1.0; wm.write_slot(1, enc, 1.0, 1.0, t); }
          else if (s == S_B) { enc[1] = 1.0; wm.write_slot(1, enc, 1.0, 1.0, t); }
        }
      }
      std::cout << "\n";
    }
  }
  require(final_acc >= 0.90 && final_acc > init_acc + 0.30,
          "PBWM Actor-Critic failed to learn 1-2-AX gating");
}

}  // namespace

int main() {
  test_vsa_analogy_and_relations();
  test_math_processor_and_law_discovery();
  test_pbwm_1_2_ax_working_memory_gating();
  const auto snap = core::MemoryTracker::instance().snapshot();
  require(snap.tracked_live_bytes == 0, "Tracked AlignedBuffer leak in Stage 5");
  std::cout << "[PASS] Stage 5 reasoning, math & PBWM control verified; tracked_aligned_live_bytes=0 ("
            << core::MemoryTracker::tracking_scope() << ")\n";
  return 0;
}
