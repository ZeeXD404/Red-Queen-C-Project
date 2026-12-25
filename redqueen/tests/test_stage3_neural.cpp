#include "redqueen/core/memory_arena.hpp"
#include "redqueen/math/activations.hpp"
#include "redqueen/math/calculus.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"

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

void test_pc_energy_monotonicity_and_local_learning() {
  neural::PredictiveCodingConfig cfg;
  cfg.layer_dims = {1, 12, 2};
  cfg.inference_steps = 30;
  cfg.inference_lr = 0.15;
  cfg.weight_decay = 0.0;
  cfg.seed = 101;
  neural::PredictiveCodingNetwork pc(cfg);

  math::Vector x(2), y(1);
  x[0] = 0.8; x[1] = -0.6;
  y[0] = 0.7;

  std::vector<double> trace;
  const double end_fe = pc.relax_supervised(x, y, &trace);
  require(trace.size() == cfg.inference_steps + 1, "Unexpected relaxation trace length");
  require(end_fe < trace.front(), "Free energy did not decrease during relaxation");
  for (std::size_t i = 1; i < trace.size(); ++i) {
    require(trace[i] <= trace[i - 1] + 1e-12, "Free energy increased during relaxation!");
  }

  // Verify local Hebbian update decreases MSE on repeated single-pair presentation
  math::Vector pred_before(1), pred_after(1);
  pc.predict(x, pred_before);
  const double mse_before = math::mse_loss(pred_before.span(), y.span());

  for (int it = 0; it < 40; ++it) {
    pc.learn_step(x, y, 0.05);
  }
  pc.predict(x, pred_after);
  const double mse_after = math::mse_loss(pred_after.span(), y.span());
  require(mse_after < mse_before * 0.05, "PC local Hebbian learning failed to reduce error");

  std::cout << "[PASS] PC energy monotonic decrease (" << trace.front() << " -> " << end_fe
            << ") & local learning MSE (" << mse_before << " -> " << mse_after << ")\n";
}

void test_cfc_and_ltc_boundedness_and_learning() {
  neural::ContinuousCellConfig cfc_cfg;
  cfc_cfg.input_dim = 2;
  cfc_cfg.hidden_dim = 16;
  cfc_cfg.output_dim = 1;
  cfc_cfg.mode = neural::ContinuousCellMode::ClosedFormCfC;
  cfc_cfg.seed = 202;

  neural::ContinuousTimeModel cfc(cfc_cfg);
  math::Vector in(2), st(16), target(1);
  in[0] = 10.0; in[1] = -10.0;
  for (double dt : {1e-4, 0.05, 1.0, 100.0}) {
    cfc.step(in, dt, st);
    require(st.is_finite(), "CfC produced non-finite state");
    for (std::size_t i = 0; i < st.size(); ++i) {
      require(std::abs(st[i]) <= 1.000001, "CfC state violated [-1, 1] bound");
    }
  }

  // Test RK4-LTC boundedness
  cfc_cfg.mode = neural::ContinuousCellMode::ExactRK4LTC;
  neural::ContinuousTimeModel ltc(cfc_cfg);
  for (double dt : {0.01, 0.2, 2.0}) {
    ltc.step(in, dt, st);
    require(st.is_finite(), "RK4-LTC produced non-finite state");
    for (std::size_t i = 0; i < st.size(); ++i) {
      require(std::abs(st[i]) <= 2.5, "RK4-LTC state blew up");
    }
  }

  // Test single-step online learning reduction
  cfc.reset_state();
  in[0] = 0.5; in[1] = -0.3;
  target[0] = 0.75;
  double first_loss = 0.0;
  double last_loss = 0.0;
  for (int it = 0; it < 30; ++it) {
    cfc.reset_state();
    const double l = cfc.online_learn_step(in, 0.1, target, 0.1, 0.02);
    if (it == 0) first_loss = l;
    last_loss = l;
  }
  require(last_loss < first_loss * 0.05, "CfC online learning failed to reduce loss");
  std::cout << "[PASS] CfC/RK4-LTC boundedness & online learning loss (" << first_loss
            << " -> " << last_loss << ")\n";
}

void test_eprop_spiking_and_reproducibility() {
  neural::EpropConfig cfg;
  cfg.input_dim = 4;
  cfg.hidden_dim = 32;
  cfg.output_dim = 1;
  cfg.seed = 303;

  neural::EpropRecurrentNetwork net1(cfg), net2(cfg);
  math::Vector in(4, 0.0), target(1, 0.5), out1(1), out2(1);
  in[0] = 1.5;

  for (int t = 0; t < 10; ++t) {
    net1.step_and_learn(in, target, true, 0.01, 0.02);
    net2.step_and_learn(in, target, true, 0.01, 0.02);
  }
  net1.step(in, out1);
  net2.step(in, out2);
  require(std::abs(out1[0] - out2[0]) < 1e-12, "e-prop reproducibility failed");
  require(out1.is_finite(), "e-prop produced non-finite output");
  std::cout << "[PASS] e-prop ALIF spiking dynamics & exact reproducibility verified\n";
}

}  // namespace

int main() {
  test_pc_energy_monotonicity_and_local_learning();
  test_cfc_and_ltc_boundedness_and_learning();
  test_eprop_spiking_and_reproducibility();
  const auto snap = core::MemoryTracker::instance().snapshot();
  require(snap.tracked_live_bytes == 0, "Tracked AlignedBuffer leak detected in Stage 3 neural tests");
  std::cout << "[PASS] Stage 3 unit tests complete; PeakTracked="
            << (snap.tracked_peak_bytes / 1024.0) << " KB, tracked_aligned_live_bytes=0 ("
            << core::MemoryTracker::tracking_scope() << ")\n";
  return 0;
}
