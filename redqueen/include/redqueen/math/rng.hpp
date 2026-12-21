#pragma once

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

namespace redqueen::math {

class DeterministicRng {
 public:
  explicit DeterministicRng(std::uint64_t seed = 0x524544515545454EULL) noexcept {
    reseed(seed);
  }

  void reseed(std::uint64_t seed) noexcept {
    seed_ = seed;
    std::uint64_t z = seed;
    for (auto& s : state_) {
      s = splitmix64(z);
    }
    has_spare_normal_ = false;
    spare_normal_ = 0.0;
  }

  std::uint64_t seed() const noexcept { return seed_; }

  std::uint64_t next_u64() noexcept {
    const std::uint64_t result = std::rotl(state_[0] + state_[3], 23) + state_[0];
    const std::uint64_t t = state_[1] << 17;
    state_[2] ^= state_[0];
    state_[3] ^= state_[1];
    state_[1] ^= state_[2];
    state_[0] ^= state_[3];
    state_[2] ^= t;
    state_[3] = std::rotl(state_[3], 45);
    return result;
  }

  double uniform01() noexcept {
    // 53-bit precision IEEE-754 uniform in [0, 1)
    return static_cast<double>(next_u64() >> 11) * 0x1.0p-53;
  }

  double uniform(double low, double high) noexcept {
    return low + (high - low) * uniform01();
  }

  double normal(double mean = 0.0, double stddev = 1.0) noexcept {
    if (has_spare_normal_) {
      has_spare_normal_ = false;
      return mean + stddev * spare_normal_;
    }
    double u = 0.0;
    double v = 0.0;
    double s = 0.0;
    do {
      u = 2.0 * uniform01() - 1.0;
      v = 2.0 * uniform01() - 1.0;
      s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);

    const double mul = std::sqrt(-2.0 * std::log(s) / s);
    spare_normal_ = v * mul;
    has_spare_normal_ = true;
    return mean + stddev * (u * mul);
  }

  double rademacher() noexcept {
    return (next_u64() & 1ULL) ? 1.0 : -1.0;
  }

 private:
  static std::uint64_t splitmix64(std::uint64_t& x) noexcept {
    std::uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  std::uint64_t seed_ = 0;
  std::array<std::uint64_t, 4> state_{};
  bool has_spare_normal_ = false;
  double spare_normal_ = 0.0;
};

}  // namespace redqueen::math
