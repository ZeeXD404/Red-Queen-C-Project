#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/memory/working_memory.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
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

struct CurvePoint {
  std::string category_id;
  std::string category_name;
  int step = 0;
  double train_loss = 0.0;
  double eval_metric = 0.0;
  double elapsed_ms = 0.0;
};

struct CategorySummary {
  std::string id;
  std::string name;
  std::string subsystem;
  std::string config;
  std::string condition;
  double baseline_metric = 0.0;
  double final_metric = 0.0;
  double prediction_error = 0.0;
  double unseen_generalization = 0.0;
  double ablation_metric = 0.0;
  double compute_ms = 0.0;
  std::size_t peak_tracked_bytes = 0;
  std::size_t os_vm_rss_kb = 0;
  bool passed = false;
  std::string notes;
};

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else out += c;
  }
  return out;
}

// 1. Mathematical Reasoning & Law Discovery
CategorySummary run_cat01_math(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_01_mathematical_reasoning";
  s.name = "Penalaran Matematis & Penemuan Hukum";
  s.subsystem = "MathProcessor";
  s.config = "AST parser + central finite-diff + bisection + ridge BIC degree[0..4]";
  s.condition = "Noisy training [-3,3], unseen extrapolation [3.5,6.0], true y=1.2 - 0.8x + 0.5x^2";

  core::Stopwatch sw;
  reasoning::MathProcessor mp;
  math::DeterministicRng rng(seed);

  std::vector<double> xs, ys;
  double mean_y = 0.0;
  for (int i = -30; i <= 30; ++i) {
    const double x = 0.1 * static_cast<double>(i);
    const double y = 1.2 - 0.8 * x + 0.5 * x * x + rng.normal(0.0, 0.015);
    xs.push_back(x);
    ys.push_back(y);
    mean_y += y;
  }
  mean_y /= static_cast<double>(ys.size());

  double baseline_mse = 0.0;
  for (int i = 0; i < 6; ++i) {
    const double x = 3.5 + 0.5 * static_cast<double>(i);
    const double y_true = 1.2 - 0.8 * x + 0.5 * x * x;
    const double e = mean_y - y_true;
    baseline_mse += e * e;
  }
  baseline_mse /= 6.0;

  // Curve across candidate hypothesis complexity deg = 0..4
  reasoning::PolynomialHypothesis best;
  double best_bic = 1e30;
  for (std::size_t deg = 0; deg <= 4; ++deg) {
    const auto hyp = mp.discover_polynomial_law(xs, ys, deg);
    double test_mse = 0.0;
    for (int i = 0; i < 6; ++i) {
      const double x = 3.5 + 0.5 * static_cast<double>(i);
      const double y_true = 1.2 - 0.8 * x + 0.5 * x * x;
      const double e = hyp.eval(x) - y_true;
      test_mse += e * e;
    }
    test_mse /= 6.0;
    curves.push_back({s.id, s.name, static_cast<int>(deg), hyp.mse, test_mse, sw.elapsed_ms()});
    if (hyp.bic < best_bic) {
      best_bic = hyp.bic;
      best = hyp;
    }
  }

  double root = 0.0, deriv = 0.0;
  const bool root_ok = mp.solve_root_bisection("x^2 - 5", "x", 2.0, 3.0, root);
  const bool deriv_ok = mp.numerical_derivative("sin(x) + 0.5*x^2", "x", 1.0, deriv);

  double unseen_mse = 0.0;
  for (int i = 0; i < 6; ++i) {
    const double x = 3.5 + 0.5 * static_cast<double>(i);
    const double y_true = 1.2 - 0.8 * x + 0.5 * x * x;
    const double e = best.eval(x) - y_true;
    unseen_mse += e * e;
  }
  unseen_mse /= 6.0;

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = baseline_mse;
  s.final_metric = best.mse;
  s.prediction_error = std::sqrt(unseen_mse);
  s.unseen_generalization = unseen_mse;
  s.ablation_metric = baseline_mse;
  s.passed = (best.degree == 2) && (unseen_mse < 0.01) && root_ok && deriv_ok &&
             (std::abs(root - std::sqrt(5.0)) < 1e-7) &&
             (std::abs(deriv - (std::cos(1.0) + 1.0)) < 1e-5);
  s.notes = "BIC selected deg=" + std::to_string(best.degree) + ", sqrt(5) err=" +
            std::to_string(std::abs(root - std::sqrt(5.0)));
  return s;
}

// 2. Pattern Learning (Predictive Coding)
CategorySummary run_cat02_pattern(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_02_pattern_learning";
  s.name = "Pembelajaran Pola Non-Linear (Predictive Coding)";
  s.subsystem = "PredictiveCodingNetwork";
  s.config = "Layers [2, 16, 16, 4], Tanh, T_inf=35, lr=0.04";
  s.condition = "Non-linear vector target vs T_inf=0 no-relaxation ablation";

  core::Stopwatch sw;
  neural::PredictiveCodingConfig cfg;
  cfg.layer_dims = {2, 16, 16, 4};
  cfg.inference_steps = 35;
  cfg.inference_lr = 0.2;
  cfg.seed = seed;

  neural::PredictiveCodingConfig abl_cfg = cfg;
  abl_cfg.inference_steps = 0;

  neural::PredictiveCodingNetwork pc(cfg);
  neural::PredictiveCodingNetwork pc_abl(abl_cfg);
  math::DeterministicRng rng(seed + 10);

  auto make_target = [](const math::Vector& x) {
    math::Vector y(2);
    y[0] = std::sin(1.4 * x[0] + 0.7 * x[1]) + 0.3 * x[2];
    y[1] = std::cos(1.1 * x[2] - 0.8 * x[3]) - 0.25 * x[1];
    return y;
  };

  auto eval_unseen = [&](neural::PredictiveCodingNetwork& net) {
    math::DeterministicRng erng(991122);
    double mse = 0.0;
    for (int i = 0; i < 64; ++i) {
      math::Vector x(4), pred(2);
      for (std::size_t d = 0; d < 4; ++d) x[d] = erng.uniform(-1.0, 1.0);
      const math::Vector y = make_target(x);
      net.predict(x, pred);
      mse += math::mse_loss(pred.span(), y.span());
    }
    return mse / 64.0;
  };

  const double baseline = eval_unseen(pc);
  for (int epoch = 0; epoch < 120; ++epoch) {
    double train_fe = 0.0;
    for (int i = 0; i < 24; ++i) {
      math::Vector x(4);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.0, 1.0);
      const math::Vector y = make_target(x);
      train_fe += pc.learn_step(x, y, 0.04);
      pc_abl.learn_step(x, y, 0.04);
    }
    if (epoch % 15 == 0 || epoch == 119) {
      curves.push_back({s.id, s.name, epoch, train_fe / 24.0, eval_unseen(pc), sw.elapsed_ms()});
    }
  }

  const double final_unseen = eval_unseen(pc);
  const double abl_unseen = eval_unseen(pc_abl);
  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = baseline;
  s.final_metric = final_unseen;
  s.prediction_error = std::sqrt(final_unseen);
  s.unseen_generalization = final_unseen;
  s.ablation_metric = abl_unseen;
  s.passed = (final_unseen < baseline * 0.1) && (final_unseen < abl_unseen * 0.5);
  s.notes = "Unseen MSE PC=" + std::to_string(final_unseen) + " vs T_inf=0 Abl=" + std::to_string(abl_unseen);
  return s;
}

// 3. Associative Memory (DAM p=8 vs Hopfield p=2)
CategorySummary run_cat03_associative(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_03_associative_memory";
  s.name = "Memori Asosiatif Berkapasitas Tinggi (DAM Polynomial)";
  s.subsystem = "DenseAssociativeMemory";
  s.config = "D=64, K=80 patterns, poly_power=8 vs classical Hopfield p=2, noise_std=0.35";
  s.condition = "Dense recall under overlapping noisy queries across K=20..80";

  core::Stopwatch sw;
  auto eval_load = [&](std::size_t K, std::size_t p_pow) {
    memory::DamConfig cfg;
    cfg.key_dim = 64;
    cfg.value_dim = 64;
    cfg.max_patterns = 256;
    cfg.poly_power = p_pow;
    cfg.recall_steps = 8;
    cfg.recall_step_size = 0.8;
    memory::DenseAssociativeMemory dam(cfg);
    math::DeterministicRng rng(seed + p_pow);

    std::vector<math::Vector> keys(K, math::Vector(64)), vals(K, math::Vector(64));
    for (std::size_t k = 0; k < K; ++k) {
      for (std::size_t i = 0; i < 64; ++i) {
        keys[k][i] = rng.rademacher();
        vals[k][i] = rng.rademacher();
      }
      dam.store_episodic(keys[k], vals[k], 1.0, k);
    }

    int hits = 0;
    for (std::size_t k = 0; k < K; ++k) {
      math::Vector q = keys[k];
      for (std::size_t i = 0; i < 64; ++i) q[i] += rng.normal(0.0, 0.35);
      math::Vector rec(64);
      if (dam.retrieve_associative(q, rec) && math::cosine_similarity(rec.span(), vals[k].span()) > 0.9) {
        ++hits;
      }
    }
    return static_cast<double>(hits) / static_cast<double>(K);
  };

  double dam_acc = 0.0, hop_acc = 0.0;
  for (std::size_t K : {std::size_t{20}, std::size_t{40}, std::size_t{60}, std::size_t{80}}) {
    dam_acc = eval_load(K, 8);
    hop_acc = eval_load(K, 2);
    curves.push_back({s.id, s.name, static_cast<int>(K), 1.0 - dam_acc, dam_acc, sw.elapsed_ms()});
  }

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = hop_acc;
  s.final_metric = dam_acc;
  s.prediction_error = 1.0 - dam_acc;
  s.unseen_generalization = dam_acc;
  s.ablation_metric = hop_acc;
  s.passed = (dam_acc >= 0.95) && (hop_acc <= 0.35);
  s.notes = "K=80 recall: DAM(p=8)=" + std::to_string(dam_acc) + " vs Hopfield(p=2)=" + std::to_string(hop_acc);
  return s;
}

// 4. Temporal Prediction on Irregular dt (CfC vs RK4-LTC on Autonomous Duffing Oscillator)
CategorySummary run_cat04_prediction(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_04_temporal_prediction";
  s.name = "Prediksi Waktu-Kontinu Irregular-dt (CfC & LTC)";
  s.subsystem = "ContinuousTimeModel";
  s.config = "CfC hidden=24, dt in [0.05, 0.35], Duffing damped nonlinear ODE";
  s.condition = "Autonomous Duffing oscillator under irregular dt; unseen trajectories + speed vs RK4-LTC";

  core::Stopwatch sw;
  struct StepData { double u, dt, u_next; };
  auto gen_duffing = [](std::uint64_t s_seed, int steps) {
    math::DeterministicRng r(s_seed);
    double u = r.uniform(-1.2, 1.2), v = r.uniform(-0.8, 0.8);
    std::vector<StepData> tr;
    for (int k = 0; k < steps; ++k) {
      const double dt = r.uniform(0.05, 0.35);
      const double u0 = u;
      const double h = dt / 10.0;
      for (int sub = 0; sub < 10; ++sub) {
        auto rhs = [](double uu, double vv, double& du, double& dv) {
          du = vv;
          dv = -2.0 * uu - 0.35 * vv - 0.4 * uu * uu * uu;
        };
        double k1u, k1v, k2u, k2v, k3u, k3v, k4u, k4v;
        rhs(u, v, k1u, k1v);
        rhs(u + 0.5 * h * k1u, v + 0.5 * h * k1v, k2u, k2v);
        rhs(u + 0.5 * h * k2u, v + 0.5 * h * k2v, k3u, k3v);
        rhs(u + h * k3u, v + h * k3v, k4u, k4v);
        u += (h / 6.0) * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
        v += (h / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
      }
      tr.push_back({u0, dt, u});
    }
    return tr;
  };

  std::vector<std::vector<StepData>> train_tr, test_tr;
  for (int i = 0; i < 20; ++i) train_tr.push_back(gen_duffing(seed + 100 + static_cast<std::uint64_t>(i), 40));
  for (int i = 0; i < 10; ++i) test_tr.push_back(gen_duffing(seed + 500 + static_cast<std::uint64_t>(i), 40));

  neural::ContinuousCellConfig cfg;
  cfg.input_dim = 2; cfg.hidden_dim = 24; cfg.output_dim = 1;
  cfg.mode = neural::ContinuousCellMode::ClosedFormCfC; cfg.seed = seed;
  neural::ContinuousTimeModel cfc(cfg);

  neural::ContinuousCellConfig rk4_cfg = cfg;
  rk4_cfg.mode = neural::ContinuousCellMode::ExactRK4LTC;
  neural::ContinuousTimeModel rk4(rk4_cfg);

  auto eval_trajs = [&](neural::ContinuousTimeModel& m, const std::vector<std::vector<StepData>>& ts) {
    double mse = 0.0;
    std::size_t count = 0;
    math::Vector in(2), pred(1), tgt(1);
    for (const auto& tr : ts) {
      m.reset_state();
      for (const auto& st : tr) {
        in[0] = st.u; in[1] = st.dt; tgt[0] = st.u_next;
        m.predict_output(in, st.dt, pred);
        mse += math::mse_loss(pred.span(), tgt.span());
        ++count;
      }
    }
    return mse / static_cast<double>(count);
  };

  const double baseline_mse = eval_trajs(cfc, test_tr);
  math::Vector in(2), tgt(1);
  for (int ep = 1; ep <= 80; ++ep) {
    double loss_sum = 0.0;
    std::size_t cnt = 0;
    for (const auto& tr : train_tr) {
      cfc.reset_state();
      for (const auto& st : tr) {
        in[0] = st.u; in[1] = st.dt; tgt[0] = st.u_next;
        loss_sum += cfc.online_learn_step(in, st.dt, tgt, 0.03, 0.006);
        ++cnt;
      }
    }
    if (ep == 1 || ep % 20 == 0 || ep == 80) {
      curves.push_back({s.id, s.name, ep, loss_sum / static_cast<double>(cnt),
                        eval_trajs(cfc, test_tr), sw.elapsed_ms()});
    }
  }

  const double final_unseen = eval_trajs(cfc, test_tr);
  core::Stopwatch rk_sw;
  for (int i = 0; i < 4; ++i) eval_trajs(rk4, test_tr);
  const double rk4_ms = rk_sw.elapsed_ms();
  core::Stopwatch cf_sw;
  for (int i = 0; i < 4; ++i) eval_trajs(cfc, test_tr);
  const double cfc_ms = cf_sw.elapsed_ms();

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = baseline_mse;
  s.final_metric = final_unseen;
  s.prediction_error = std::sqrt(final_unseen);
  s.unseen_generalization = final_unseen;
  s.ablation_metric = rk4_ms / std::max(cfc_ms, 1e-6);
  s.passed = (final_unseen < baseline_mse * 0.25) && (final_unseen < 0.006) && (cfc_ms < rk4_ms);
  s.notes = "CfC unseen Duffing MSE=" + std::to_string(final_unseen) + ", speedup=" +
            std::to_string(s.ablation_metric) + "x";
  return s;
}

// 5. Abstract Problem Solving (VSA Analogy + PBWM 1-2-AX Cognitive Control)
CategorySummary run_cat05_abstract(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_05_abstract_problem_solving";
  s.name = "Pemecahan Masalah Abstrak (VSA + PBWM 1-2-AX)";
  s.subsystem = "VsaReasoningEngine + PbwmController";
  s.config = "VSA dim=2048 + PBWM hidden=24 Q-TD(0) gating, 1-2-AX rule task";
  s.condition = "Context-dependent sequence target recognition + relational analogy transfer";

  core::Stopwatch sw;
  reasoning::VsaReasoningEngine vsa({2048, seed});
  // Kanerva (2009) relational mapping: USA*Dollar + Mexico*Peso
  const auto currency_map = vsa.bundle({
      vsa.bind(vsa.symbol("USA"), vsa.symbol("Dollar")),
      vsa.bind(vsa.symbol("Mexico"), vsa.symbol("Peso")),
  });
  const auto analogy_ans = vsa.solve_analogy(currency_map, "Mexico");
  const bool vsa_ok = !analogy_ans.empty() && analogy_ans[0].symbol == "Peso";

  // PBWM 1-2-AX task
  enum Sym { S1 = 0, S2 = 1, SA = 2, SX = 3, SB = 4, SY = 5, SC = 6 };
  auto feat = [](int outer, int prev, int cur) {
    math::Vector f(10, 0.0);
    f[outer == 1 ? 0 : 1] = 1.0;
    f[2 + (prev % 3)] = 1.0;
    f[5 + (cur % 5)] = 1.0;
    return f;
  };
  control::ControllerConfig cc;
  cc.state_feature_dim = 10;
  cc.hidden_dim = 24;
  cc.num_actions = 2;
  cc.gamma = 0.0;
  cc.lr_critic = 0.12;
  cc.seed = seed + 33;
  control::PbwmController ctrl(cc);
  math::DeterministicRng rng(seed + 44);

  auto eval_12ax = [&](bool explore) {
    int ok = 0;
    const int n = 80;
    for (int i = 0; i < n; ++i) {
      const int outer = (i % 2 == 0) ? 1 : 2;
      const int prev = (i / 2) % 2 == 0 ? SA : SB;
      const int cur = (i / 4) % 2 == 0 ? SX : SY;
      const bool is_target = (outer == 1 && prev == SA && cur == SX) || (outer == 2 && prev == SB && cur == SY);
      const std::size_t a = ctrl.select_epsilon_greedy(feat(outer, prev, cur), explore ? 0.9 : 0.0);
      if ((a == 1) == is_target) ++ok;
    }
    return static_cast<double>(ok) / static_cast<double>(n);
  };

  const double init_acc = eval_12ax(true);
  for (int ep = 0; ep < 600; ++ep) {
    const int outer = (rng.uniform(0.0, 1.0) < 0.5) ? 1 : 2;
    const int prev = (rng.uniform(0.0, 1.0) < 0.5) ? SA : SB;
    const int cur = (rng.uniform(0.0, 1.0) < 0.5) ? SX : SY;
    const bool is_target = (outer == 1 && prev == SA && cur == SX) || (outer == 2 && prev == SB && cur == SY);
    const auto f = feat(outer, prev, cur);
    const double eps = std::max(0.05, 0.5 * (1.0 - static_cast<double>(ep) / 500.0));
    const std::size_t a = ctrl.select_epsilon_greedy(f, eps);
    const double r = ((a == 1) == is_target) ? 1.0 : -1.0;
    const double td = ctrl.learn_q_td(f, a, r, f, true);
    if (ep % 100 == 0 || ep == 599) {
      curves.push_back({s.id, s.name, ep, td * td, eval_12ax(false), sw.elapsed_ms()});
    }
  }
  const double trained_acc = eval_12ax(false);

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = init_acc;
  s.final_metric = trained_acc;
  s.prediction_error = 1.0 - trained_acc;
  s.unseen_generalization = trained_acc;
  s.ablation_metric = init_acc;
  s.passed = vsa_ok && (trained_acc >= 0.98);
  s.notes = std::string("VSA='") + (vsa_ok ? analogy_ans[0].symbol : "none") + "', 1-2-AX acc=" +
            std::to_string(trained_acc);
  return s;
}

// 6. Internal Simulation & Planning (CfC-RSSM + CEM)
CategorySummary run_cat06_simulation(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_06_internal_simulation";
  s.name = "Imajinasi & Simulasi Mental (RSSM + CEM)";
  s.subsystem = "LatentWorldModel";
  s.config = "obs=4, act=2, det=24, stoch=8, CEM(H=8, N=60, E=10, I=4)";
  s.condition = "2D point-mass reaching via open-loop latent imagination vs random baseline";

  core::Stopwatch sw;
  simulation::WorldModelConfig cfg;
  cfg.obs_dim = 4; cfg.action_dim = 2; cfg.det_dim = 24; cfg.stoch_dim = 8;
  cfg.kl_beta = 0.02; cfg.seed = seed;
  simulation::LatentWorldModel wm(cfg);
  math::DeterministicRng rng(seed + 55);

  struct Env {
    double x = 0, y = 0, vx = 0, vy = 0, dt = 0.2;
    void reset(math::DeterministicRng& r) { x = r.uniform(-1.5, 1.5); y = r.uniform(-1.5, 1.5); vx = vy = 0; }
    math::Vector obs() const { math::Vector o(4); o[0]=x; o[1]=y; o[2]=vx; o[3]=vy; return o; }
    double step(const math::Vector& a) {
      vx = 0.85 * vx + dt * std::clamp(a[0], -1.0, 1.0);
      vy = 0.85 * vy + dt * std::clamp(a[1], -1.0, 1.0);
      x += dt * vx; y += dt * vy;
      return -std::sqrt(x * x + y * y);
    }
  } env;

  double early_obs = 0.0, late_obs = 0.0;
  constexpr int kEps = 1400;
  for (int ep = 0; ep < kEps; ++ep) {
    env.reset(rng);
    const auto init_obs = env.obs();
    std::vector<math::Vector> acts(15), obs_seq(15);
    std::vector<double> rews(15);
    for (int t = 0; t < 15; ++t) {
      math::Vector a(2); a[0] = rng.uniform(-1.0, 1.0); a[1] = rng.uniform(-1.0, 1.0);
      rews[t] = env.step(a); acts[t] = std::move(a); obs_seq[t] = env.obs();
    }
    const double lr = 0.012 * (1.0 - 0.8 * (static_cast<double>(ep) / kEps));
    const auto loss = wm.learn_trajectory(init_obs, acts, obs_seq, rews, env.dt, lr);
    if (ep < 20) early_obs += loss.obs_mse;
    if (ep >= kEps - 20) late_obs += loss.obs_mse;
    if (ep % 200 == 0 || ep == kEps - 1) {
      curves.push_back({s.id, s.name, ep, loss.obs_mse, loss.reward_mse, sw.elapsed_ms()});
    }
  }
  early_obs /= 20.0; late_obs /= 20.0;

  auto eval_ctrl = [&](bool use_cem) {
    double ret = 0.0, dist = 0.0;
    math::DeterministicRng erng(424242);
    for (int ep = 0; ep < 10; ++ep) {
      env.reset(erng);
      wm.observe_initial(env.obs());
      for (int t = 0; t < 15; ++t) {
        math::Vector a(2);
        if (use_cem) a = wm.plan_cem(8, 60, 10, 4, -1.0, 1.0, env.dt)[0];
        else { a[0] = erng.uniform(-1.0, 1.0); a[1] = erng.uniform(-1.0, 1.0); }
        ret += env.step(a);
        wm.observe(a, env.obs(), env.dt);
      }
      dist += std::sqrt(env.x * env.x + env.y * env.y);
    }
    return std::pair<double, double>{ret / 10.0, dist / 10.0};
  };
  const auto [rand_ret, rand_dist] = eval_ctrl(false);
  const auto [cem_ret, cem_dist] = eval_ctrl(true);

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = rand_ret;
  s.final_metric = cem_ret;
  s.prediction_error = std::sqrt(late_obs);
  s.unseen_generalization = cem_dist;
  s.ablation_metric = rand_dist;
  s.passed = (late_obs < early_obs * 0.25) && (cem_ret > rand_ret + 4.0) && (cem_dist < rand_dist * 0.5);
  s.notes = "CEM ret=" + std::to_string(cem_ret) + " (dist=" + std::to_string(cem_dist) +
            ") vs Random ret=" + std::to_string(rand_ret);
  return s;
}

// 7. Unseen Data Learning (e-prop ALIF 22-step delay)
CategorySummary run_cat07_unseen_learning(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_07_unseen_data_learning";
  s.name = "Pembelajaran Data Belum Dikenal (e-prop Spiking ALIF)";
  s.subsystem = "EpropRecurrentNetwork";
  s.config = "ALIF hidden=48, alpha=0.80, rho=0.96, beta=0.35, v_th=0.45, 22-step delay";
  s.condition = "Delayed cue recall evaluated on unseen noise-perturbed cues vs LIF beta=0 ablation";

  core::Stopwatch sw;
  constexpr int DELAY_END = 24;
  constexpr int TOTAL_T = 26;

  neural::EpropConfig alif_cfg;
  alif_cfg.input_dim = 5; alif_cfg.hidden_dim = 48; alif_cfg.output_dim = 1;
  alif_cfg.alpha = 0.80; alif_cfg.rho = 0.96; alif_cfg.beta = 0.35; alif_cfg.v_th = 0.45;
  alif_cfg.seed = seed;
  neural::EpropConfig lif_cfg = alif_cfg;
  lif_cfg.beta = 0.0;
  lif_cfg.rho = 0.0;

  neural::EpropRecurrentNetwork alif(alif_cfg), lif(lif_cfg);
  math::DeterministicRng rng(seed + 70);

  auto eval_net = [&](neural::EpropRecurrentNetwork& net) {
    math::DeterministicRng erng(98765);
    int ok = 0;
    math::Vector in(5), pred(1);
    for (int tr = 0; tr < 60; ++tr) {
      net.reset_state();
      const double label_val = (tr % 2 == 0) ? 1.0 : -1.0;
      double query_pred = 0.0;
      for (int t = 0; t < TOTAL_T; ++t) {
        in.zero();
        if (t < 2) {
          const double amp = 1.2 + erng.normal(0.0, 0.12);  // Unseen perturbed cue amplitude
          if (label_val > 0.0) in[0] = amp;
          else in[1] = amp;
        } else if (t < DELAY_END) {
          in[2] = erng.uniform(0.0, 0.7);
          in[3] = erng.uniform(0.0, 0.7);
        } else {
          in[4] = 1.2;
        }
        net.step(in, pred);
        if (t == TOTAL_T - 1) query_pred = pred[0];
      }
      if ((query_pred >= 0.0) == (label_val >= 0.0)) ++ok;
    }
    return static_cast<double>(ok) / 60.0;
  };

  const double base_acc = eval_net(alif);
  math::Vector in(5), tgt(1);
  for (int ep = 1; ep <= 140; ++ep) {
    double ep_loss = 0.0;
    for (int tr = 0; tr < 16; ++tr) {
      alif.reset_state();
      lif.reset_state();
      const double label_val = ((ep + tr) % 2 == 0) ? 1.0 : -1.0;
      for (int t = 0; t < TOTAL_T; ++t) {
        in.zero();
        if (t < 2) {
          if (label_val > 0.0) in[0] = 1.2;
          else in[1] = 1.2;
        } else if (t < DELAY_END) {
          in[2] = rng.uniform(0.0, 0.7);
          in[3] = rng.uniform(0.0, 0.7);
        } else {
          in[4] = 1.2;
        }
        tgt[0] = label_val;
        const bool is_query = (t >= DELAY_END);
        ep_loss += alif.step_and_learn(in, tgt, is_query, 0.012, 0.015);
        lif.step_and_learn(in, tgt, is_query, 0.012, 0.015);
      }
    }
    if (ep == 1 || ep % 35 == 0 || ep == 140) {
      curves.push_back({s.id, s.name, ep, ep_loss / 16.0, eval_net(alif), sw.elapsed_ms()});
    }
  }
  const double alif_acc = eval_net(alif);
  const double lif_acc = eval_net(lif);

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = base_acc;
  s.final_metric = alif_acc;
  s.prediction_error = 1.0 - alif_acc;
  s.unseen_generalization = alif_acc;
  s.ablation_metric = lif_acc;
  s.passed = (alif_acc >= 0.90) && (alif_acc > lif_acc + 0.15);
  s.notes = "ALIF unseen cue acc=" + std::to_string(alif_acc) + " vs LIF(beta=0)=" + std::to_string(lif_acc);
  return s;
}

// 8. Error Detection & Self-Correction
CategorySummary run_cat08_self_correction(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_08_error_detection_self_correction";
  s.name = "Deteksi Kesalahan & Koreksi Mandiri";
  s.subsystem = "RedQueenAgent (SelfEvaluator + PC + CLS)";
  s.config = "Integrated RedQueenAgent, anomaly_z=2.2, regime shift at step 250";
  s.condition = "Abrupt mapping inversion; verifies surprise spike detection & recovery vs frozen ablation";

  core::Stopwatch sw;
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4; cfg.target_dim = 2; cfg.seed = seed;
  engine::RedQueenAgent adaptive(cfg), frozen(cfg);
  math::DeterministicRng rng(seed + 80);

  auto target_fn = [](const math::Vector& x, int reg) {
    math::Vector y(2);
    if (reg == 0) {
      y[0] = std::tanh(0.8 * x[0] - 0.5 * x[1] + 0.3 * x[2]);
      y[1] = std::tanh(-0.4 * x[1] + 0.7 * x[3] + 0.2 * x[0]);
    } else {
      y[0] = std::tanh(-0.9 * x[0] + 0.6 * x[2] + 0.4 * x[3]);
      y[1] = std::tanh(0.7 * x[1] - 0.5 * x[0] - 0.3 * x[2]);
    }
    return y;
  };

  for (int st = 0; st < 250; ++st) {
    math::Vector x(4); for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.0, 1.0);
    const auto y = target_fn(x, 0);
    adaptive.cognitive_step(x, y, 0.1, 0.05, true);
    frozen.cognitive_step(x, y, 0.1, 0.05, true);
  }

  bool triggered = false;
  double spike_mse = 0.0;
  for (int st = 0; st < 240; ++st) {
    math::Vector x(4); for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.0, 1.0);
    const auto y = target_fn(x, 1);
    const auto r_ad = adaptive.cognitive_step(x, y, 0.1, 0.06, true);
    frozen.cognitive_step(x, y, 0.1, 0.0, false);
    if (st == 0) spike_mse = r_ad.prediction_mse;
    if (st < 15 && r_ad.eval.anomaly_detected) triggered = true;
    if (st % 40 == 0 || st == 239) {
      curves.push_back({s.id, s.name, st, r_ad.prediction_mse, r_ad.eval.surprise_spike, sw.elapsed_ms()});
    }
  }

  auto eval_reg1 = [&](engine::RedQueenAgent& ag) {
    math::DeterministicRng erng(5151);
    double mse = 0.0;
    for (int i = 0; i < 40; ++i) {
      math::Vector x(4); for (std::size_t d = 0; d < 4; ++d) x[d] = erng.uniform(-1.0, 1.0);
      mse += ag.cognitive_step(x, target_fn(x, 1), 0.1, 0.0, false).prediction_mse;
    }
    return mse / 40.0;
  };
  const double ad_mse = eval_reg1(adaptive);
  const double fr_mse = eval_reg1(frozen);

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = spike_mse;
  s.final_metric = ad_mse;
  s.prediction_error = std::sqrt(ad_mse);
  s.unseen_generalization = ad_mse;
  s.ablation_metric = fr_mse;
  s.passed = triggered && (ad_mse < fr_mse * 0.2) && (ad_mse < 0.05);
  s.notes = "Shift MSE Frozen=" + std::to_string(fr_mse) + " -> Adaptive=" + std::to_string(ad_mse);
  return s;
}

// 9. Continual Learning (CLS Hippocampus + Replay)
CategorySummary run_cat09_continual(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_09_continual_learning";
  s.name = "Pembelajaran Berkelanjutan Tanpa Catastrophic Forgetting";
  s.subsystem = "ComplementaryLearningSystem";
  s.config = "DAM(p=6) + PC[2, 16, 4], Task A -> Task B with replay=6 vs replay=0";
  s.condition = "Disjoint sequential tasks evaluating Task A retention after learning Task B";

  core::Stopwatch sw;
  memory::DamConfig dc;
  dc.key_dim = 4; dc.value_dim = 2; dc.max_patterns = 512; dc.poly_power = 6;
  neural::PredictiveCodingConfig pc;
  pc.layer_dims = {2, 16, 4}; pc.inference_steps = 25; pc.seed = seed;

  memory::ComplementaryLearningSystem cls_replay(dc, pc, seed);
  memory::ComplementaryLearningSystem cls_noreplay(dc, pc, seed);
  math::DeterministicRng rng(seed + 90);

  auto eval_task = [&](memory::ComplementaryLearningSystem& sys, int task) {
    math::DeterministicRng erng(task == 0 ? 1111 : 2222);
    double mse = 0.0;
    for (int i = 0; i < 30; ++i) {
      math::Vector x(4), y(2), pred(2);
      if (task == 0) {
        x[0] = erng.uniform(0.5, 1.0); x[1] = erng.uniform(0.5, 1.0); x[2] = 0.0; x[3] = 0.0;
        y[0] = 0.8 * x[0]; y[1] = -0.6 * x[1];
      } else {
        x[0] = 0.0; x[1] = 0.0; x[2] = erng.uniform(-1.0, -0.5); x[3] = erng.uniform(0.5, 1.0);
        y[0] = -0.7 * x[2]; y[1] = 0.9 * x[3];
      }
      sys.predict(x, pred);
      mse += math::mse_loss(pred.span(), y.span());
    }
    return mse / 30.0;
  };

  for (int ep = 0; ep < 350; ++ep) {
    math::Vector x(4), y(2);
    x[0] = rng.uniform(0.5, 1.0); x[1] = rng.uniform(0.5, 1.0); x[2] = 0.0; x[3] = 0.0;
    y[0] = 0.8 * x[0]; y[1] = -0.6 * x[1];
    cls_replay.learn_experience(x, y, 0.045, 0, static_cast<std::uint64_t>(ep));
    cls_noreplay.learn_experience(x, y, 0.045, 0, static_cast<std::uint64_t>(ep));
  }
  const double a_before = eval_task(cls_replay, 0);

  for (int ep = 0; ep < 350; ++ep) {
    math::Vector x(4), y(2);
    x[0] = 0.0; x[1] = 0.0; x[2] = rng.uniform(-1.0, -0.5); x[3] = rng.uniform(0.5, 1.0);
    y[0] = -0.7 * x[2]; y[1] = 0.9 * x[3];
    cls_replay.learn_experience(x, y, 0.045, 8, static_cast<std::uint64_t>(350 + ep));
    cls_noreplay.learn_experience(x, y, 0.045, 0, static_cast<std::uint64_t>(350 + ep));
    if (ep % 70 == 0 || ep == 349) {
      curves.push_back({s.id, s.name, ep, eval_task(cls_replay, 1), eval_task(cls_replay, 0), sw.elapsed_ms()});
    }
  }
  const double a_replay = eval_task(cls_replay, 0);
  const double b_replay = eval_task(cls_replay, 1);
  const double a_noreplay = eval_task(cls_noreplay, 0);

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = a_before;
  s.final_metric = a_replay;
  s.prediction_error = std::sqrt(0.5 * (a_replay + b_replay));
  s.unseen_generalization = b_replay;
  s.ablation_metric = a_noreplay;
  s.passed = (a_replay < a_noreplay * 0.2) && (a_replay < 0.005) && (b_replay < 0.005);
  s.notes = "TaskA after TaskB: ReplayMSE=" + std::to_string(a_replay) + " vs NoReplay=" + std::to_string(a_noreplay);
  return s;
}

// 10. Novel Problem Generalization (Out-of-Distribution Continuous-Time dt, Friction & Nonzero Velocity Transfer)
CategorySummary run_cat10_novel_generalization(std::uint64_t seed, std::vector<CurvePoint>& curves) {
  CategorySummary s;
  s.id = "cat_10_novel_generalization";
  s.name = "Generalisasi Masalah Baru (OOD Dinamika & Timestep)";
  s.subsystem = "LatentWorldModel + RedQueenAgent";
  s.config = "Train v0=0, dt in {0.15,0.20,0.25}, damp=0.85; Eval OOD v0!=0, r in [1.4,1.8], dt=0.30, damp=0.80";
  s.condition = "Unseen initial momentum + unseen outer ring + shifted timestep & damping physics";

  core::Stopwatch sw;
  simulation::WorldModelConfig cfg;
  cfg.obs_dim = 4; cfg.action_dim = 2; cfg.det_dim = 24; cfg.stoch_dim = 8;
  cfg.kl_beta = 0.02; cfg.seed = seed;
  simulation::LatentWorldModel wm(cfg);
  math::DeterministicRng rng(seed + 100);

  struct Env {
    double x = 0, y = 0, vx = 0, vy = 0;
    math::Vector obs() const { math::Vector o(4); o[0]=x; o[1]=y; o[2]=vx; o[3]=vy; return o; }
    double step(const math::Vector& a, double dt, double damp) {
      vx = damp * vx + dt * std::clamp(a[0], -1.0, 1.0);
      vy = damp * vy + dt * std::clamp(a[1], -1.0, 1.0);
      x += dt * vx; y += dt * vy;
      return -std::sqrt(x * x + y * y);
    }
  } env;

  constexpr int kEps = 1500;
  const double train_dts[3] = {0.15, 0.20, 0.25};
  for (int ep = 0; ep < kEps; ++ep) {
    env.x = rng.uniform(-1.6, 1.6);
    env.y = rng.uniform(-1.6, 1.6);
    env.vx = 0.0; env.vy = 0.0;
    const double dt = train_dts[ep % 3];
    const auto init_obs = env.obs();
    std::vector<math::Vector> acts(15), obs_seq(15);
    std::vector<double> rews(15);
    for (int t = 0; t < 15; ++t) {
      math::Vector a(2); a[0] = rng.uniform(-1.0, 1.0); a[1] = rng.uniform(-1.0, 1.0);
      rews[t] = env.step(a, dt, 0.85); acts[t] = std::move(a); obs_seq[t] = env.obs();
    }
    const double lr = 0.012 * (1.0 - 0.8 * (static_cast<double>(ep) / kEps));
    const auto loss = wm.learn_trajectory(init_obs, acts, obs_seq, rews, dt, lr);
    if (ep % 375 == 0 || ep == kEps - 1) {
      curves.push_back({s.id, s.name, ep, loss.obs_mse, loss.reward_mse, sw.elapsed_ms()});
    }
  }

  auto eval_ood = [&](bool use_cem) {
    double ret = 0.0, dist = 0.0;
    math::DeterministicRng erng(778899);
    for (int ep = 0; ep < 10; ++ep) {
      const double angle = 0.628 * static_cast<double>(ep);
      const double rad = erng.uniform(1.4, 1.8);
      env.x = rad * std::cos(angle);
      env.y = rad * std::sin(angle);
      // Unseen nonzero initial momentum + unseen dt=0.30 + unseen damping=0.80
      env.vx = erng.uniform(-0.5, 0.5);
      env.vy = erng.uniform(-0.5, 0.5);
      wm.observe_initial(env.obs());
      for (int t = 0; t < 16; ++t) {
        math::Vector a(2);
        if (use_cem) a = wm.plan_cem(8, 60, 10, 4, -1.0, 1.0, 0.30)[0];
        else { a[0] = erng.uniform(-1.0, 1.0); a[1] = erng.uniform(-1.0, 1.0); }
        ret += env.step(a, 0.30, 0.80);
        wm.observe(a, env.obs(), 0.30);
      }
      dist += std::sqrt(env.x * env.x + env.y * env.y);
    }
    return std::pair<double, double>{ret / 10.0, dist / 10.0};
  };
  const auto [rand_ret, rand_dist] = eval_ood(false);
  const auto [cem_ret, cem_dist] = eval_ood(true);

  s.compute_ms = sw.elapsed_ms();
  const auto mem = core::MemoryTracker::instance().snapshot();
  s.peak_tracked_bytes = mem.tracked_peak_bytes;
  s.os_vm_rss_kb = mem.os_vm_rss_kb;
  s.baseline_metric = rand_ret;
  s.final_metric = cem_ret;
  s.prediction_error = cem_dist;
  s.unseen_generalization = cem_dist;
  s.ablation_metric = rand_dist;
  s.passed = (cem_ret > rand_ret + 5.0) && (cem_dist < rand_dist * 0.5);
  s.notes = "OOD v0!=0, dt=0.30, damp=0.80: CEM dist=" + std::to_string(cem_dist) +
            " vs Random=" + std::to_string(rand_dist);
  return s;
}

}  // namespace

int main() {
  std::filesystem::create_directories("logs");

  std::vector<CurvePoint> curves;
  std::vector<CategorySummary> results;
  constexpr std::uint64_t kSeed = 202611ULL;

  results.push_back(run_cat01_math(kSeed, curves));
  results.push_back(run_cat02_pattern(kSeed, curves));
  results.push_back(run_cat03_associative(kSeed, curves));
  results.push_back(run_cat04_prediction(kSeed, curves));
  results.push_back(run_cat05_abstract(kSeed, curves));
  results.push_back(run_cat06_simulation(kSeed, curves));
  results.push_back(run_cat07_unseen_learning(kSeed, curves));
  results.push_back(run_cat08_self_correction(kSeed, curves));
  results.push_back(run_cat09_continual(kSeed, curves));
  results.push_back(run_cat10_novel_generalization(kSeed, curves));

  // Reproducibility check: rerun Cat 02 & Cat 08 with exact same seed and verify bit-identical metric
  std::vector<CurvePoint> dummy_curves;
  const auto rep_c2 = run_cat02_pattern(kSeed, dummy_curves);
  const auto rep_c8 = run_cat08_self_correction(kSeed, dummy_curves);
  const bool exact_repro = (rep_c2.final_metric == results[1].final_metric) &&
                           (rep_c8.final_metric == results[7].final_metric);

  // Multi-seed stability check (3 seeds on integrated Cat 08)
  const auto ms1 = run_cat08_self_correction(202612ULL, dummy_curves);
  const auto ms2 = run_cat08_self_correction(202613ULL, dummy_curves);
  const bool multi_seed_ok = ms1.passed && ms2.passed;

  // Export learning curves CSV
  {
    std::ofstream csv("logs/red_queen_lab_curves.csv");
    csv << "category_id,category_name,step,train_loss,eval_metric,elapsed_ms\n";
    csv << std::setprecision(8);
    for (const auto& c : curves) {
      csv << c.category_id << ",\"" << c.category_name << "\"," << c.step << ","
          << c.train_loss << "," << c.eval_metric << "," << c.elapsed_ms << "\n";
    }
  }

  // Export structured JSON report
  const auto final_mem = core::MemoryTracker::instance().snapshot();
  const auto fp = core::ExperimentFingerprint::capture(
      "red_queen_lab",
      "10-category cognitive laboratory (RedQueenConfig defaults per category)",
      "seed=202611, repro_cat02_cat08, multi_seed_cat08=202612,202613",
      {kSeed, 202612ULL, 202613ULL});
  bool all_passed = exact_repro && multi_seed_ok;
  {
    std::ofstream js("logs/red_queen_lab_report.json");
    js << std::setprecision(8);
    js << "{\n";
    js << fp.to_json("  ") << ",\n";
    js << "  \"project\": \"PROYEK RED QUEEN\",\n";
    js << "  \"architecture\": \"Non-Transformer Brain-Inspired C++20 Cognitive System\",\n";
    js << "  \"seed\": " << kSeed << ",\n";
    js << "  \"reproducibility\": {\n";
    js << "    \"exact_bit_identical_rerun\": " << (exact_repro ? "true" : "false") << ",\n";
    js << "    \"multi_seed_pass\": " << (multi_seed_ok ? "true" : "false") << ",\n";
    js << "    \"cat08_seed_202611\": " << results[7].final_metric << ",\n";
    js << "    \"cat08_seed_202612\": " << ms1.final_metric << ",\n";
    js << "    \"cat08_seed_202613\": " << ms2.final_metric << "\n";
    js << "  },\n";
    js << "  \"memory_summary\": {\n";
    js << "    \"tracking_scope\": \"" << core::MemoryTracker::tracking_scope() << "\",\n";
    js << "    \"excludes_stl_heap\": true,\n";
    js << "    \"tracked_live_bytes\": " << final_mem.tracked_live_bytes << ",\n";
    js << "    \"tracked_peak_bytes\": " << final_mem.tracked_peak_bytes << ",\n";
    js << "    \"os_vm_rss_kb\": " << final_mem.os_vm_rss_kb << ",\n";
    js << "    \"os_vm_hwm_kb\": " << final_mem.os_vm_peak_kb << "\n";
    js << "  },\n";
    js << "  \"categories\": [\n";
    for (std::size_t i = 0; i < results.size(); ++i) {
      const auto& r = results[i];
      if (!r.passed) all_passed = false;
      js << "    {\n";
      js << "      \"id\": \"" << json_escape(r.id) << "\",\n";
      js << "      \"name\": \"" << json_escape(r.name) << "\",\n";
      js << "      \"subsystem\": \"" << json_escape(r.subsystem) << "\",\n";
      js << "      \"config\": \"" << json_escape(r.config) << "\",\n";
      js << "      \"condition\": \"" << json_escape(r.condition) << "\",\n";
      js << "      \"baseline_metric\": " << r.baseline_metric << ",\n";
      js << "      \"final_metric\": " << r.final_metric << ",\n";
      js << "      \"prediction_error\": " << r.prediction_error << ",\n";
      js << "      \"unseen_generalization\": " << r.unseen_generalization << ",\n";
      js << "      \"ablation_metric\": " << r.ablation_metric << ",\n";
      js << "      \"compute_ms\": " << r.compute_ms << ",\n";
      js << "      \"peak_tracked_bytes\": " << r.peak_tracked_bytes << ",\n";
      js << "      \"os_vm_rss_kb\": " << r.os_vm_rss_kb << ",\n";
      js << "      \"passed\": " << (r.passed ? "true" : "false") << ",\n";
      js << "      \"notes\": \"" << json_escape(r.notes) << "\"\n";
      js << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
    }
    js << "  ],\n";
    js << "  \"all_passed\": " << (all_passed ? "true" : "false") << "\n";
    js << "}\n";
  }

  std::cout << "=== PROYEK RED QUEEN: 10-CATEGORY LABORATORY SUMMARY ===\n";
  for (const auto& r : results) {
    std::cout << "[" << (r.passed ? "PASS" : "FAIL") << "] " << r.id
              << " | base=" << r.baseline_metric << " -> final=" << r.final_metric
              << " | unseen=" << r.unseen_generalization << " | abl=" << r.ablation_metric
              << " | ms=" << r.compute_ms << " | " << r.notes << "\n";
  }
  std::cout << "[FINGERPRINT] source=" << fp.source_hash << ", bin=" << fp.binary_hash
            << ", fp_contract=" << fp.fp_contract << ", flags=" << fp.compiler_flags << "\n";
  std::cout << "[REPRO] ExactBitIdentical=" << (exact_repro ? "true" : "false")
            << " MultiSeedOK=" << (multi_seed_ok ? "true" : "false")
            << " TrackedAlignedLiveBytes=" << final_mem.tracked_live_bytes
            << " Scope=" << core::MemoryTracker::tracking_scope()
            << " VmRSS_KB=" << final_mem.os_vm_rss_kb << "\n";

  return (all_passed && final_mem.tracked_live_bytes == 0) ? 0 : 1;
}
