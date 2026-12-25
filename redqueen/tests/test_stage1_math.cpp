#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/math/activations.hpp"
#include "redqueen/math/calculus.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/math/tensor.hpp"

#include <cassert>
#include <cmath>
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

void test_rng_determinism_and_moments() {
  math::DeterministicRng r1(42), r2(42);
  for (int i = 0; i < 1000; ++i) {
    require(r1.next_u64() == r2.next_u64(), "RNG reproducibility failed");
  }

  constexpr int N = 20000;
  double sum = 0.0;
  double sq_sum = 0.0;
  for (int i = 0; i < N; ++i) {
    const double x = r1.normal(0.0, 1.0);
    sum += x;
    sq_sum += x * x;
  }
  const double mean = sum / N;
  const double var = sq_sum / N - mean * mean;
  require(std::abs(mean) < 0.03, "Normal RNG mean out of bounds");
  require(std::abs(var - 1.0) < 0.04, "Normal RNG variance out of bounds");
  std::cout << "[PASS] RNG determinism & moments (mean=" << mean << ", var=" << var << ")\n";
}

void test_linalg_simd_parity_and_ops() {
  math::DeterministicRng rng(1337);
  constexpr std::size_t M = 97;
  constexpr std::size_t K = 131;  // deliberately non-multiple of 4 to test tail loop
  math::Matrix A(M, K);
  math::Vector x(K), y_simd(M), y_scalar(M);

  for (std::size_t i = 0; i < A.size(); ++i) {
    A.data()[i] = rng.normal(0.0, 1.0);
  }
  for (std::size_t i = 0; i < K; ++i) {
    x[i] = rng.normal(0.0, 1.0);
  }

  const double d_simd = math::dot(A.row_span(0), x.span());
  const double d_scalar = math::dot_scalar(A.row_span(0), x.span());
  require(std::abs(d_simd - d_scalar) < 1e-11, "SIMD dot vs scalar mismatch");

  math::gemv(1.25, A, x.span(), 0.0, y_simd.span());
  math::gemv_scalar(1.25, A, x.span(), 0.0, y_scalar.span());
  double max_diff = 0.0;
  for (std::size_t r = 0; r < M; ++r) {
    max_diff = std::max(max_diff, std::abs(y_simd[r] - y_scalar[r]));
  }
  require(max_diff < 1e-11, "SIMD GEMV vs scalar GEMV mismatch");

  // Verify rank-1 update ger & transpose gemv_t
  math::Matrix B(3, 4, 0.0);
  math::Vector u(3), v(4);
  u[0] = 1.0; u[1] = -2.0; u[2] = 0.5;
  v[0] = 2.0; v[1] = 3.0; v[2] = -1.0; v[3] = 4.0;
  math::ger(0.5, u.span(), v.span(), B);
  require(std::abs(B(1, 2) - (0.5 * (-2.0) * (-1.0))) < 1e-12, "GER rank-1 update mismatch");

  math::Vector z(4, 0.0);
  math::gemv_t(1.0, B, u.span(), 0.0, z.span());
  // (u^T B)_j = sum_i u_i (0.5 u_i v_j) = 0.5 * ||u||^2 * v_j = 0.5 * 5.25 * v_j
  const double expected_z3 = 0.5 * 5.25 * 4.0;
  require(std::abs(z[3] - expected_z3) < 1e-12, "GEMV_T mismatch");

  std::cout << "[PASS] Linear algebra SIMD/scalar parity (max_diff=" << max_diff << ")\n";
}

void test_activations_stability_and_derivatives() {
  // Extreme values resilience
  for (double x : {-1000.0, -50.0, 0.0, 50.0, 1000.0}) {
    const double s = math::sigmoid(x);
    const double sp = math::softplus(x);
    require(std::isfinite(s) && s >= 0.0 && s <= 1.0, "Sigmoid overflow/NaN");
    require(std::isfinite(sp) && sp >= 0.0, "Softplus overflow/NaN");
  }

  const math::ActivationKind kinds[] = {
      math::ActivationKind::Tanh,
      math::ActivationKind::Sigmoid,
      math::ActivationKind::Softplus,
      math::ActivationKind::SiLU,
  };
  const double xs[] = {-2.5, -0.7, 0.0, 0.8, 3.1};
  const double h = 1e-6;
  double worst_err = 0.0;
  for (auto kind : kinds) {
    for (double x : xs) {
      const double analytical = math::activate_deriv_scalar(x, kind);
      const double num =
          (math::activate_scalar(x + h, kind) - math::activate_scalar(x - h, kind)) / (2.0 * h);
      const double err = std::abs(analytical - num);
      worst_err = std::max(worst_err, err);
      require(err < 1e-8, "Activation derivative finite-diff mismatch");
    }
  }

  // Information theory checks
  math::Vector logits(3);
  logits[0] = 1000.0; logits[1] = 1001.0; logits[2] = 999.0;
  math::Vector probs(3);
  math::stable_softmax(logits.span(), probs.span());
  require(probs.is_finite(), "Softmax unstable on large logits");
  const double sum_p = probs[0] + probs[1] + probs[2];
  require(std::abs(sum_p - 1.0) < 1e-12, "Softmax probabilities do not sum to 1");

  math::Vector q(3);
  q[0] = 0.2; q[1] = 0.5; q[2] = 0.3;
  const double kl_zero = math::kl_divergence(probs.span(), probs.span());
  const double kl_pos = math::kl_divergence(probs.span(), q.span());
  require(std::abs(kl_zero) < 1e-12 && kl_pos > 0.0, "KL divergence properties violated");
  require(math::shannon_entropy(probs.span()) > 0.0, "Shannon entropy must be positive");

  std::cout << "[PASS] Activations numerical stability & derivatives (worst_err=" << worst_err << ")\n";
}

void test_calculus_rk4_and_memory_tracker() {
  // Test RK4 on dy/dt = -y, y(0) = 1 => y(1) = exp(-1)
  math::Vector y(1, 1.0);
  double t = 0.0;
  const double dt = 0.01;
  for (int i = 0; i < 100; ++i) {
    math::rk4_step(t, dt, y.span(), [](double, std::span<const double> state, std::span<double> dy) {
      dy[0] = -state[0];
    });
    t += dt;
  }
  const double err = std::abs(y[0] - std::exp(-1.0));
  require(err < 1e-10, "RK4 accuracy insufficient");

  // Test finite-difference gradient on f(x) = 0.5 * ||Ax - b||^2
  math::Matrix A(2, 2);
  A(0, 0) = 2.0; A(0, 1) = 1.0; A(1, 0) = -1.0; A(1, 1) = 3.0;
  math::Vector x(2), b(2);
  x[0] = 1.5; x[1] = -0.5;
  b[0] = 0.5; b[1] = 1.0;
  auto fd = math::finite_difference_grad([&](std::span<const double> xs) {
    math::Vector r(2, 0.0);
    math::gemv(1.0, A, xs, 0.0, r.span());
    math::sub(r.span(), b.span(), r.span());
    return 0.5 * math::dot(r.span(), r.span());
  }, x.span());
  math::Vector r(2, 0.0);
  math::gemv(1.0, A, x.span(), 0.0, r.span());
  math::sub(r.span(), b.span(), r.span());
  math::Vector exact(2, 0.0);
  math::gemv_t(1.0, A, r.span(), 0.0, exact.span());
  require(std::abs(fd[0] - exact[0]) < 1e-8 && std::abs(fd[1] - exact[1]) < 1e-8,
          "Finite difference gradient check failed");

  core::BumpArena arena(4096);
  void* p = arena.allocate(256, 64);
  require(reinterpret_cast<std::uintptr_t>(p) % 64 == 0, "BumpArena alignment failed");
  require(arena.used_bytes() == 256, "BumpArena accounting failed");

  std::cout << "[PASS] RK4 ODE (err=" << err << "), FD gradient check, & BumpArena\n";
}

void benchmark_gemv() {
  math::DeterministicRng rng(99);
  math::Matrix A(512, 512);
  math::Vector x(512), y(512);
  for (std::size_t i = 0; i < A.size(); ++i) A.data()[i] = rng.normal(0.0, 0.1);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = rng.normal(0.0, 1.0);

  double simd_ms = 0.0;
  {
    core::ScopedTimer timer(simd_ms);
    for (int it = 0; it < 200; ++it) {
      math::gemv(1.0, A, x.span(), 0.0, y.span());
    }
  }
  double scalar_ms = 0.0;
  {
    core::ScopedTimer timer(scalar_ms);
    for (int it = 0; it < 200; ++it) {
      math::gemv_scalar(1.0, A, x.span(), 0.0, y.span());
    }
  }
  const auto snap = core::MemoryTracker::instance().snapshot();
  std::cout << "[BENCH] 200x GEMV(512x512): SIMD=" << simd_ms << " ms, Scalar=" << scalar_ms
            << " ms, PeakTracked=" << (snap.tracked_peak_bytes / 1024.0)
            << " KB, OS_VmRSS=" << snap.os_vm_rss_kb << " KB\n";
}

}  // namespace

int main() {
  test_rng_determinism_and_moments();
  test_linalg_simd_parity_and_ops();
  test_activations_stability_and_derivatives();
  test_calculus_rk4_and_memory_tracker();
  benchmark_gemv();
  const auto end_snap = core::MemoryTracker::instance().snapshot();
  require(end_snap.tracked_live_bytes == 0, "AlignedBuffer leak detected in tracker!");
  std::cout << "[PASS] Stage 1 all tests passed; tracked_aligned_live_bytes="
            << end_snap.tracked_live_bytes << " (" << core::MemoryTracker::tracking_scope() << ")\n";
  return 0;
}
