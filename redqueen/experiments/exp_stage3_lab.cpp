#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/math/activations.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace redqueen;

namespace {

struct XorSample {
  double x0;
  double x1;
  double y;
};

double target_fn(double x1, double x2) {
  return 0.6 * std::sin(3.14159265358979323846 * x1) * std::cos(1.57079632679489661923 * x2) +
         0.2 * x1 * x2;
}

void run_exp_3_1a_pc_xor(std::ofstream& csv) {
  std::cout << "\n=== EKSPERIMEN 3.1A: Predictive Coding Non-Linear XOR & Ablasi T_inf=0 ===\n";
  const std::vector<XorSample> data = {
      {-1.0, -1.0, -1.0},
      {-1.0,  1.0,  1.0},
      { 1.0, -1.0,  1.0},
      { 1.0,  1.0, -1.0},
  };

  auto run_pc = [&](std::size_t t_inf, const char* label) {
    neural::PredictiveCodingConfig cfg;
    cfg.layer_dims = {1, 24, 2};
    cfg.hidden_activation = math::ActivationKind::Tanh;
    cfg.inference_steps = t_inf;
    cfg.inference_lr = 0.2;
    cfg.weight_decay = 1e-5;
    cfg.seed = 4242;
    neural::PredictiveCodingNetwork pc(cfg);

    auto eval_xor = [&](double& out_mse, int& out_correct) {
      out_mse = 0.0;
      out_correct = 0;
      math::Vector in(2), tgt(1), pred(1);
      for (const auto& s : data) {
        in[0] = s.x0; in[1] = s.x1; tgt[0] = s.y;
        pc.predict(in, pred);
        out_mse += math::mse_loss(pred.span(), tgt.span());
        if ((pred[0] >= 0.0) == (s.y >= 0.0)) ++out_correct;
      }
      out_mse /= static_cast<double>(data.size());
    };

    double init_mse = 0.0;
    int init_acc = 0;
    eval_xor(init_mse, init_acc);

    core::Stopwatch sw;
    double final_mse = init_mse;
    int final_acc = init_acc;
    math::Vector in(2), tgt(1);
    for (int epoch = 1; epoch <= 700; ++epoch) {
      double fe_sum = 0.0;
      for (const auto& s : data) {
        in[0] = s.x0; in[1] = s.x1; tgt[0] = s.y;
        fe_sum += pc.learn_step(in, tgt, 0.045);
      }
      if (epoch == 1 || epoch % 100 == 0 || epoch == 700) {
        eval_xor(final_mse, final_acc);
        csv << "3.1A_PC_XOR," << label << "," << epoch << "," << final_mse << ","
            << (final_acc / 4.0) << "," << (fe_sum / 4.0) << "," << sw.elapsed_ms() << "\n";
      }
    }
    const double elapsed_ms = sw.elapsed_ms();
    eval_xor(final_mse, final_acc);
    std::cout << "[" << label << "] init_mse=" << init_mse << " (acc=" << init_acc << "/4) -> "
              << "final_mse=" << final_mse << " (acc=" << final_acc << "/4), time=" << elapsed_ms
              << " ms\n";
  };

  run_pc(35, "PC_LocalHebbian_T35");
  run_pc(0, "Ablation_NoRelaxation_T0");
}

void run_exp_3_1b_pc_generalization(std::ofstream& csv) {
  std::cout << "\n=== EKSPERIMEN 3.1B: Predictive Coding Generalisasi Fungsi Non-Linear Unseen ===\n";
  math::DeterministicRng rng(777);
  struct Point { double x1, x2, y; };
  std::vector<Point> train_pts, test_pts;
  for (int i = 0; i < 160; ++i) {
    const double x1 = rng.uniform(-1.0, 1.0);
    const double x2 = rng.uniform(-1.0, 1.0);
    train_pts.push_back({x1, x2, target_fn(x1, x2)});
  }
  for (int i = 0; i < 80; ++i) {
    const double x1 = rng.uniform(-1.0, 1.0);
    const double x2 = rng.uniform(-1.0, 1.0);
    test_pts.push_back({x1, x2, target_fn(x1, x2)});
  }

  neural::PredictiveCodingConfig cfg;
  cfg.layer_dims = {1, 32, 32, 2};
  cfg.hidden_activation = math::ActivationKind::Tanh;
  cfg.inference_steps = 30;
  cfg.inference_lr = 0.15;
  cfg.weight_decay = 1e-4;
  cfg.seed = 888;
  neural::PredictiveCodingNetwork pc(cfg);

  auto eval_pts = [&](const std::vector<Point>& pts) {
    double mse = 0.0;
    math::Vector in(2), tgt(1), pred(1);
    for (const auto& p : pts) {
      in[0] = p.x1; in[1] = p.x2; tgt[0] = p.y;
      pc.predict(in, pred);
      mse += math::mse_loss(pred.span(), tgt.span());
    }
    return mse / static_cast<double>(pts.size());
  };

  const double init_train = eval_pts(train_pts);
  const double init_test = eval_pts(test_pts);
  core::Stopwatch sw;
  math::Vector in(2), tgt(1);
  for (int epoch = 1; epoch <= 240; ++epoch) {
    double fe_sum = 0.0;
    for (const auto& p : train_pts) {
      in[0] = p.x1; in[1] = p.x2; tgt[0] = p.y;
      fe_sum += pc.learn_step(in, tgt, 0.025);
    }
    if (epoch == 1 || epoch % 60 == 0 || epoch == 240) {
      const double tr = eval_pts(train_pts);
      const double te = eval_pts(test_pts);
      csv << "3.1B_PC_Gen,PC_3Layer," << epoch << "," << te << "," << tr << ","
          << (fe_sum / train_pts.size()) << "," << sw.elapsed_ms() << "\n";
    }
  }
  const double elapsed_ms = sw.elapsed_ms();
  const double final_train = eval_pts(train_pts);
  const double final_test = eval_pts(test_pts);
  std::cout << "[PC_3Layer] Train MSE: " << init_train << " -> " << final_train
            << " | Unseen Test MSE: " << init_test << " -> " << final_test
            << " | time=" << elapsed_ms << " ms\n";
}

void run_exp_3_2_cfc_irregular_dynamics(std::ofstream& csv) {
  std::cout << "\n=== EKSPERIMEN 3.2: CfC vs RK4-LTC Sistem Dinamik Berwaktu Acak (Irregular dt) ===\n";
  struct StepData { double u, dt, u_next; };
  auto gen_trajectory = [](std::uint64_t seed, int steps) {
    math::DeterministicRng rng(seed);
    double u = rng.uniform(-1.2, 1.2);
    double v = rng.uniform(-0.8, 0.8);
    std::vector<StepData> traj;
    for (int k = 0; k < steps; ++k) {
      const double dt = rng.uniform(0.05, 0.35);
      const double u0 = u;
      const int sub = 10;
      const double h = dt / sub;
      for (int s = 0; s < sub; ++s) {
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
      traj.push_back({u0, dt, u});
    }
    return traj;
  };

  std::vector<std::vector<StepData>> train_trajs, test_trajs;
  for (int i = 0; i < 20; ++i) train_trajs.push_back(gen_trajectory(1000 + i, 40));
  for (int i = 0; i < 10; ++i) test_trajs.push_back(gen_trajectory(2000 + i, 40));

  neural::ContinuousCellConfig cfg;
  cfg.input_dim = 2;
  cfg.hidden_dim = 24;
  cfg.output_dim = 1;
  cfg.mode = neural::ContinuousCellMode::ClosedFormCfC;
  cfg.seed = 5050;
  neural::ContinuousTimeModel cfc(cfg);

  auto eval_trajs = [&](neural::ContinuousTimeModel& m, const std::vector<std::vector<StepData>>& ts) {
    double mse = 0.0;
    std::size_t count = 0;
    math::Vector in(2), pred(1), tgt(1);
    for (const auto& tr : ts) {
      m.reset_state();
      for (const auto& step : tr) {
        in[0] = step.u; in[1] = step.dt;
        tgt[0] = step.u_next;
        m.predict_output(in, step.dt, pred);
        mse += math::mse_loss(pred.span(), tgt.span());
        ++count;
      }
    }
    return mse / static_cast<double>(count);
  };

  const double init_test_mse = eval_trajs(cfc, test_trajs);
  core::Stopwatch sw;
  math::Vector in(2), tgt(1);
  for (int epoch = 1; epoch <= 80; ++epoch) {
    for (const auto& tr : train_trajs) {
      cfc.reset_state();
      for (const auto& step : tr) {
        in[0] = step.u; in[1] = step.dt;
        tgt[0] = step.u_next;
        cfc.online_learn_step(in, step.dt, tgt, 0.03, 0.006);
      }
    }
    if (epoch == 1 || epoch % 20 == 0 || epoch == 80) {
      const double te = eval_trajs(cfc, test_trajs);
      csv << "3.2_CfC_Dynamics,CfC_IrregularDt," << epoch << "," << te << ",0," << te << ","
          << sw.elapsed_ms() << "\n";
    }
  }
  const double train_ms = sw.elapsed_ms();
  const double final_test_mse = eval_trajs(cfc, test_trajs);

  cfg.mode = neural::ContinuousCellMode::ExactRK4LTC;
  neural::ContinuousTimeModel ltc(cfg);
  double cfc_infer_ms = 0.0, ltc_infer_ms = 0.0;
  {
    core::ScopedTimer t1(cfc_infer_ms);
    eval_trajs(cfc, test_trajs);
  }
  {
    core::ScopedTimer t2(ltc_infer_ms);
    eval_trajs(ltc, test_trajs);
  }

  std::cout << "[CfC] Unseen Trajectory Test MSE: " << init_test_mse << " -> " << final_test_mse
            << " | Train time=" << train_ms << " ms\n";
  std::cout << "[Speed Parity] CfC inference=" << cfc_infer_ms << " ms vs RK4-LTC(adaptive)="
            << ltc_infer_ms << " ms (speedup=" << (ltc_infer_ms / std::max(cfc_infer_ms, 1e-6)) << "x)\n";
}

void run_exp_3_3_eprop_delayed_cue(std::ofstream& csv) {
  std::cout << "\n=== EKSPERIMEN 3.3: e-prop ALIF Delayed Cue-Association (22-step Distractor Delay) ===\n";
  // Protocol: t=0..1 cue (ch0 or ch1), t=2..23 (22 steps!) distractor noise on ch2/ch3, t=24..25 query ch4=1
  constexpr int DELAY_END = 24;
  constexpr int TOTAL_T = 26;

  auto run_eprop = [&](double beta, double rho, double lr_rec, const char* label) {
    neural::EpropConfig cfg;
    cfg.input_dim = 5;
    cfg.hidden_dim = 48;
    cfg.output_dim = 1;
    cfg.alpha = 0.80;
    cfg.rho = rho;
    cfg.beta = beta;
    cfg.v_th = 0.45;
    cfg.seed = 9090;
    neural::EpropRecurrentNetwork net(cfg);

    math::DeterministicRng rng(12345);
    auto eval_accuracy = [&](int n_trials, double& out_mse) {
      int correct = 0;
      out_mse = 0.0;
      math::Vector in(5), pred(1), tgt(1);
      for (int tr = 0; tr < n_trials; ++tr) {
        net.reset_state();
        const double label_val = (tr % 2 == 0) ? 1.0 : -1.0;
        double query_pred = 0.0;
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
          net.step(in, pred);
          if (t == TOTAL_T - 1) query_pred = pred[0];
        }
        tgt[0] = label_val;
        pred[0] = query_pred;
        out_mse += math::mse_loss(pred.span(), tgt.span());
        if ((query_pred >= 0.0) == (label_val >= 0.0)) ++correct;
      }
      out_mse /= static_cast<double>(n_trials);
      return static_cast<double>(correct) / static_cast<double>(n_trials);
    };

    double init_mse = 0.0;
    const double init_acc = eval_accuracy(40, init_mse);
    core::Stopwatch sw;
    math::Vector in(5), tgt(1);
    for (int ep = 1; ep <= 140; ++ep) {
      for (int tr = 0; tr < 16; ++tr) {
        net.reset_state();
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
          net.step_and_learn(in, tgt, is_query, lr_rec, 0.015);
        }
      }
      if (ep == 1 || ep % 35 == 0 || ep == 140) {
        double m = 0.0;
        const double acc = eval_accuracy(40, m);
        csv << "3.3_Eprop_22StepDelay," << label << "," << ep << "," << m << "," << acc << ","
            << net.last_firing_rate() << "," << sw.elapsed_ms() << "\n";
      }
    }
    const double elapsed_ms = sw.elapsed_ms();
    double final_mse = 0.0;
    const double final_acc = eval_accuracy(60, final_mse);
    std::cout << "[" << label << "] Acc: " << (init_acc * 100.0) << "% (MSE=" << init_mse
              << ") -> " << (final_acc * 100.0) << "% (MSE=" << final_mse
              << "), time=" << elapsed_ms << " ms\n";
  };

  run_eprop(0.35, 0.96, 0.012, "ALIF_eprop_beta0.35");
  run_eprop(0.0,  0.0,  0.012, "Ablation_LIF_NoAdaptation_beta0");
  run_eprop(0.35, 0.96, 0.0,   "Ablation_ReadoutOnly_NoRecLearn");
}

}  // namespace

int main() {
  std::filesystem::create_directories("logs");
  std::ofstream csv("logs/stage3_experiments.csv");
  if (!csv) {
    std::cerr << "[ERROR] Failed to open logs/stage3_experiments.csv\n";
    return 2;
  }
  csv << "experiment,variant,epoch,metric_primary,metric_secondary,aux_energy_or_rate,elapsed_ms\n";

  run_exp_3_1a_pc_xor(csv);
  run_exp_3_1b_pc_generalization(csv);
  run_exp_3_2_cfc_irregular_dynamics(csv);
  run_exp_3_3_eprop_delayed_cue(csv);

  const auto snap = core::MemoryTracker::instance().snapshot();
  std::cout << "\n[MEMORY] PeakTracked=" << (snap.tracked_peak_bytes / 1024.0)
            << " KB, OS_VmRSS=" << snap.os_vm_rss_kb
            << " KB, Scope=" << core::MemoryTracker::tracking_scope()
            << ", LiveBytes=" << snap.tracked_live_bytes << "\n";
  return (snap.tracked_live_bytes == 0) ? 0 : 1;
}
