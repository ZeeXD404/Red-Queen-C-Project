#pragma once

#include <chrono>
#include <cstdint>
#include <string>

namespace redqueen::core {

class ScopedTimer {
 public:
  explicit ScopedTimer(double& out_ms) noexcept
      : out_ms_(out_ms), start_(std::chrono::steady_clock::now()) {}

  ~ScopedTimer() {
    const auto end = std::chrono::steady_clock::now();
    out_ms_ = std::chrono::duration<double, std::milli>(end - start_).count();
  }

 private:
  double& out_ms_;
  std::chrono::steady_clock::time_point start_;
};

class Stopwatch {
 public:
  Stopwatch() noexcept : start_(std::chrono::steady_clock::now()) {}

  void reset() noexcept { start_ = std::chrono::steady_clock::now(); }

  double elapsed_ms() const noexcept {
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(now - start_).count();
  }

  double elapsed_us() const noexcept {
    const auto now = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(now - start_).count();
  }

 private:
  std::chrono::steady_clock::time_point start_;
};

}  // namespace redqueen::core
