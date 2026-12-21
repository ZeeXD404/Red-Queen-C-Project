#pragma once

#include "redqueen/core/memory_arena.hpp"
#include "redqueen/math/rng.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace redqueen::math {

class Vector {
 public:
  Vector() = default;
  explicit Vector(std::size_t size, double init_val = 0.0) : buf_(size) {
    if (init_val != 0.0) {
      fill(init_val);
    }
  }

  std::size_t size() const noexcept { return buf_.size(); }
  bool empty() const noexcept { return buf_.size() == 0; }

  double* data() noexcept { return buf_.data(); }
  const double* data() const noexcept { return buf_.data(); }

  std::span<double> span() noexcept { return {buf_.data(), buf_.size()}; }
  std::span<const double> span() const noexcept { return {buf_.data(), buf_.size()}; }

  double& operator[](std::size_t i) noexcept { return buf_.data()[i]; }
  const double& operator[](std::size_t i) const noexcept { return buf_.data()[i]; }

  double& at(std::size_t i) {
    if (i >= buf_.size()) {
      throw std::out_of_range("Vector index out of range");
    }
    return buf_.data()[i];
  }

  const double& at(std::size_t i) const {
    if (i >= buf_.size()) {
      throw std::out_of_range("Vector index out of range");
    }
    return buf_.data()[i];
  }

  void fill(double val) noexcept {
    std::fill_n(buf_.data(), buf_.size(), val);
  }

  void zero() noexcept { fill(0.0); }

  bool is_finite() const noexcept {
    for (std::size_t i = 0; i < buf_.size(); ++i) {
      if (!std::isfinite(buf_.data()[i])) {
        return false;
      }
    }
    return true;
  }

  double mean() const noexcept {
    if (buf_.size() == 0) {
      return 0.0;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < buf_.size(); ++i) {
      sum += buf_.data()[i];
    }
    return sum / static_cast<double>(buf_.size());
  }

 private:
  core::AlignedBuffer<double, 64> buf_;
};

class Matrix {
 public:
  Matrix() = default;
  Matrix(std::size_t rows, std::size_t cols, double init_val = 0.0)
      : rows_(rows), cols_(cols), buf_(rows * cols) {
    if (init_val != 0.0) {
      fill(init_val);
    }
  }

  std::size_t rows() const noexcept { return rows_; }
  std::size_t cols() const noexcept { return cols_; }
  std::size_t size() const noexcept { return buf_.size(); }

  double* data() noexcept { return buf_.data(); }
  const double* data() const noexcept { return buf_.data(); }

  std::span<double> span() noexcept { return {buf_.data(), buf_.size()}; }
  std::span<const double> span() const noexcept { return {buf_.data(), buf_.size()}; }

  double* row_ptr(std::size_t r) noexcept { return buf_.data() + r * cols_; }
  const double* row_ptr(std::size_t r) const noexcept { return buf_.data() + r * cols_; }

  std::span<double> row_span(std::size_t r) noexcept { return {row_ptr(r), cols_}; }
  std::span<const double> row_span(std::size_t r) const noexcept { return {row_ptr(r), cols_}; }

  double& operator()(std::size_t r, std::size_t c) noexcept {
    return buf_.data()[r * cols_ + c];
  }

  const double& operator()(std::size_t r, std::size_t c) const noexcept {
    return buf_.data()[r * cols_ + c];
  }

  double& at(std::size_t r, std::size_t c) {
    if (r >= rows_ || c >= cols_) {
      throw std::out_of_range("Matrix index out of range");
    }
    return buf_.data()[r * cols_ + c];
  }

  const double& at(std::size_t r, std::size_t c) const {
    if (r >= rows_ || c >= cols_) {
      throw std::out_of_range("Matrix index out of range");
    }
    return buf_.data()[r * cols_ + c];
  }

  void fill(double val) noexcept {
    std::fill_n(buf_.data(), buf_.size(), val);
  }

  void zero() noexcept { fill(0.0); }

  bool is_finite() const noexcept {
    for (std::size_t i = 0; i < buf_.size(); ++i) {
      if (!std::isfinite(buf_.data()[i])) {
        return false;
      }
    }
    return true;
  }

  static Matrix xavier_normal(std::size_t rows, std::size_t cols, DeterministicRng& rng) {
    Matrix m(rows, cols);
    const double stddev = std::sqrt(2.0 / static_cast<double>(rows + cols));
    for (std::size_t i = 0; i < m.size(); ++i) {
      m.data()[i] = rng.normal(0.0, stddev);
    }
    return m;
  }

  static Matrix he_normal(std::size_t rows, std::size_t cols, DeterministicRng& rng) {
    Matrix m(rows, cols);
    const double stddev = std::sqrt(2.0 / static_cast<double>(cols));
    for (std::size_t i = 0; i < m.size(); ++i) {
      m.data()[i] = rng.normal(0.0, stddev);
    }
    return m;
  }

 private:
  std::size_t rows_ = 0;
  std::size_t cols_ = 0;
  core::AlignedBuffer<double, 64> buf_;
};

}  // namespace redqueen::math
