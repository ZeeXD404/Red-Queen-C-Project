#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace redqueen::math {

double dot_scalar(std::span<const double> a, std::span<const double> b) {
  if (a.size() != b.size()) {
    throw std::invalid_argument("dot_scalar: dimension mismatch");
  }
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

double dot(std::span<const double> a, std::span<const double> b) {
  if (a.size() != b.size()) {
    throw std::invalid_argument("dot: dimension mismatch");
  }
  const std::size_t n = a.size();
  const double* pa = a.data();
  const double* pb = b.data();

#if defined(__AVX2__)
  __m256d acc = _mm256_setzero_pd();
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d va = _mm256_loadu_pd(pa + i);
    __m256d vb = _mm256_loadu_pd(pb + i);
#if defined(__FMA__)
    acc = _mm256_fmadd_pd(va, vb, acc);
#else
    acc = _mm256_add_pd(acc, _mm256_mul_pd(va, vb));
#endif
  }
  alignas(32) double tmp[4];
  _mm256_store_pd(tmp, acc);
  double sum = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
  for (; i < n; ++i) {
    sum += pa[i] * pb[i];
  }
  return sum;
#else
  return dot_scalar(a, b);
#endif
}

double l1_norm(std::span<const double> v) {
  double sum = 0.0;
  for (double x : v) {
    sum += std::abs(x);
  }
  return sum;
}

double l2_norm(std::span<const double> v) {
  return std::sqrt(dot(v, v));
}

double cosine_similarity(std::span<const double> a, std::span<const double> b, double eps) {
  const double na = l2_norm(a);
  const double nb = l2_norm(b);
  const double denom = std::max(na * nb, eps);
  return dot(a, b) / denom;
}

void axpy(double alpha, std::span<const double> x, std::span<double> y) {
  if (x.size() != y.size()) {
    throw std::invalid_argument("axpy: dimension mismatch");
  }
  const std::size_t n = x.size();
  const double* px = x.data();
  double* py = y.data();

#if defined(__AVX2__)
  __m256d va = _mm256_set1_pd(alpha);
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d vx = _mm256_loadu_pd(px + i);
    __m256d vy = _mm256_loadu_pd(py + i);
#if defined(__FMA__)
    vy = _mm256_fmadd_pd(va, vx, vy);
#else
    vy = _mm256_add_pd(vy, _mm256_mul_pd(va, vx));
#endif
    _mm256_storeu_pd(py + i, vy);
  }
  for (; i < n; ++i) {
    py[i] += alpha * px[i];
  }
#else
  for (std::size_t i = 0; i < n; ++i) {
    py[i] += alpha * px[i];
  }
#endif
}

void add(std::span<const double> a, std::span<const double> b, std::span<double> out) {
  if (a.size() != b.size() || a.size() != out.size()) {
    throw std::invalid_argument("add: dimension mismatch");
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    out[i] = a[i] + b[i];
  }
}

void sub(std::span<const double> a, std::span<const double> b, std::span<double> out) {
  if (a.size() != b.size() || a.size() != out.size()) {
    throw std::invalid_argument("sub: dimension mismatch");
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    out[i] = a[i] - b[i];
  }
}

void hadamard(std::span<const double> a, std::span<const double> b, std::span<double> out) {
  if (a.size() != b.size() || a.size() != out.size()) {
    throw std::invalid_argument("hadamard: dimension mismatch");
  }
  for (std::size_t i = 0; i < a.size(); ++i) {
    out[i] = a[i] * b[i];
  }
}

void gemv_scalar(double alpha, const Matrix& A, std::span<const double> x, double beta, std::span<double> y) {
  if (A.cols() != x.size() || A.rows() != y.size()) {
    throw std::invalid_argument("gemv_scalar: dimension mismatch");
  }
  for (std::size_t r = 0; r < A.rows(); ++r) {
    const double d = dot_scalar(A.row_span(r), x);
    y[r] = (beta == 0.0 ? 0.0 : beta * y[r]) + alpha * d;
  }
}

void gemv(double alpha, const Matrix& A, std::span<const double> x, double beta, std::span<double> y) {
  if (A.cols() != x.size() || A.rows() != y.size()) {
    throw std::invalid_argument("gemv: dimension mismatch");
  }
  for (std::size_t r = 0; r < A.rows(); ++r) {
    const double d = dot(A.row_span(r), x);
    y[r] = (beta == 0.0 ? 0.0 : beta * y[r]) + alpha * d;
  }
}

void gemv_t(double alpha, const Matrix& A, std::span<const double> x, double beta, std::span<double> y) {
  if (A.rows() != x.size() || A.cols() != y.size()) {
    throw std::invalid_argument("gemv_t: dimension mismatch");
  }
  if (beta == 0.0) {
    std::fill(y.begin(), y.end(), 0.0);
  } else if (beta != 1.0) {
    for (double& val : y) {
      val *= beta;
    }
  }
  for (std::size_t r = 0; r < A.rows(); ++r) {
    const double ax = alpha * x[r];
    if (ax != 0.0) {
      axpy(ax, A.row_span(r), y);
    }
  }
}

void ger(double alpha, std::span<const double> x, std::span<const double> y, Matrix& A) {
  if (A.rows() != x.size() || A.cols() != y.size()) {
    throw std::invalid_argument("ger: dimension mismatch");
  }
  for (std::size_t r = 0; r < A.rows(); ++r) {
    const double ax = alpha * x[r];
    if (ax != 0.0) {
      axpy(ax, y, A.row_span(r));
    }
  }
}

void gemm(double alpha, const Matrix& A, const Matrix& B, double beta, Matrix& C) {
  if (A.cols() != B.rows() || C.rows() != A.rows() || C.cols() != B.cols()) {
    throw std::invalid_argument("gemm: dimension mismatch");
  }
  if (beta == 0.0) {
    C.zero();
  } else if (beta != 1.0) {
    for (std::size_t i = 0; i < C.size(); ++i) {
      C.data()[i] *= beta;
    }
  }
  for (std::size_t r = 0; r < A.rows(); ++r) {
    auto c_row = C.row_span(r);
    for (std::size_t k = 0; k < A.cols(); ++k) {
      const double aik = alpha * A(r, k);
      if (aik != 0.0) {
        axpy(aik, B.row_span(k), c_row);
      }
    }
  }
}

double clip_norm(std::span<double> v, double max_norm) {
  const double norm = l2_norm(v);
  if (norm > max_norm && norm > 0.0) {
    const double scale = max_norm / norm;
    for (double& val : v) {
      val *= scale;
    }
  }
  return norm;
}

void clip_values(std::span<double> v, double low, double high) {
  for (double& val : v) {
    val = std::clamp(val, low, high);
  }
}

}  // namespace redqueen::math
