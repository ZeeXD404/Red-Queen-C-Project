#include "redqueen/arch/cognitive_contracts.hpp"

#include <cstdlib>
#include <iostream>
#include <limits>

using namespace redqueen;

namespace {

void require(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    std::exit(1);
  }
}

void test_stage2_contracts() {
  arch::CognitiveBudget budget;
  require(budget.max_ram_bytes <= 128ULL * 1024ULL * 1024ULL, "Budget exceeds 128 MiB target");
  require(budget.max_wm_slots > 0 && budget.default_vsa_dim >= 512, "Invalid cognitive capacity bounds");

  arch::CognitiveState state;
  state.latent = math::Vector(16, 0.0);
  state.prediction = math::Vector(8, 0.0);
  state.error = math::Vector(8, 0.0);
  state.free_energy = 0.0;
  require(state.is_valid(), "Valid CognitiveState rejected");

  state.free_energy = -1.0;
  require(!state.is_valid(), "Negative Free Energy invariant should fail validation");
  state.free_energy = std::numeric_limits<double>::quiet_NaN();
  require(!state.is_valid(), "NaN Free Energy invariant should fail validation");

  arch::PlasticitySignal sig;
  sig.learning_rate = 0.01;
  sig.neuromodulator_delta = -0.25;
  sig.weight_decay = 1e-4;
  require(sig.is_valid(), "Valid PlasticitySignal rejected");

  sig.learning_rate = -0.1;
  require(!sig.is_valid(), "Negative learning rate should fail validation");

  std::cout << "[PASS] Stage 2 cognitive interface contracts & invariants verified\n";
}

}  // namespace

int main() {
  test_stage2_contracts();
  return 0;
}
