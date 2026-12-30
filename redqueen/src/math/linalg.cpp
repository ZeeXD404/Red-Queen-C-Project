#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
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
#if defined(__AVX2__)
  const std::size_t n = a.size();
  const double* pa = a.data();
  const double* pb = b.data();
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
  const std::size_t n = a.size();
  const double* pa = a.data();
  const double* pb = b.data();
  double acc[4] = {0.0, 0.0, 0.0, 0.0};
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    acc[0] += pa[i] * pb[i];
    acc[1] += pa[i + 1] * pb[i + 1];
    acc[2] += pa[i + 2] * pb[i + 2];
    acc[3] += pa[i + 3] * pb[i + 3];
  }
  double sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  for (; i < n; ++i) {
    sum += pa[i] * pb[i];
  }
  return sum;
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
  if (v.empty()) {
    return 0.0;
  }
  const std::size_t n = v.size();
  const double* pv = v.data();
  double sum_sq_fast = 0.0;
#if defined(__AVX2__)
  __m256d acc = _mm256_setzero_pd();
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d vx = _mm256_loadu_pd(pv + i);
#if defined(__FMA__)
    acc = _mm256_fmadd_pd(vx, vx, acc);
#else
    acc = _mm256_add_pd(acc, _mm256_mul_pd(vx, vx));
#endif
  }
  alignas(32) double tmp[4];
  _mm256_store_pd(tmp, acc);
  sum_sq_fast = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
  for (; i < n; ++i) {
    sum_sq_fast += pv[i] * pv[i];
  }
#else
  double acc[4] = {0.0, 0.0, 0.0, 0.0};
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    acc[0] += pv[i] * pv[i];
    acc[1] += pv[i + 1] * pv[i + 1];
    acc[2] += pv[i + 2] * pv[i + 2];
    acc[3] += pv[i + 3] * pv[i + 3];
  }
  sum_sq_fast = (acc[0] + acc[1]) + (acc[2] + acc[3]);
  for (; i < n; ++i) {
    sum_sq_fast += pv[i] * pv[i];
  }
#endif
  if (std::isfinite(sum_sq_fast) && sum_sq_fast >= 1e-200 && sum_sq_fast <= 1e200) {
    return std::sqrt(sum_sq_fast);
  }

  double max_abs = 0.0;
  bool has_nan = false;
  bool has_inf = false;
  for (double x : v) {
    if (std::isnan(x)) {
      has_nan = true;
    } else if (std::isinf(x)) {
      has_inf = true;
    } else {
      const double ax = std::abs(x);
      if (ax > max_abs) {
        max_abs = ax;
      }
    }
  }
  if (has_nan) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  if (has_inf) {
    return std::numeric_limits<double>::infinity();
  }
  if (max_abs == 0.0) {
    return 0.0;
  }
  double sum_sq = 0.0;
  for (double x : v) {
    const double s = x / max_abs;
    sum_sq += s * s;
  }
  return max_abs * std::sqrt(sum_sq);
}

double cosine_similarity(std::span<const double> a, std::span<const double> b, double eps) {
  (void)eps; // Scaling by max_abs handles the full IEEE-754 range without artificial underflow cutoff
  if (a.size() != b.size()) {
    throw std::invalid_argument("cosine_similarity: dimension mismatch");
  }
  const std::size_t n = a.size();
  const double* pa = a.data();
  const double* pb = b.data();
  double sum_ab_fast = 0.0;
  double sum_aa_fast = 0.0;
  double sum_bb_fast = 0.0;
#if defined(__AVX2__)
  __m256d acc_ab = _mm256_setzero_pd();
  __m256d acc_aa = _mm256_setzero_pd();
  __m256d acc_bb = _mm256_setzero_pd();
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    __m256d va = _mm256_loadu_pd(pa + i);
    __m256d vb = _mm256_loadu_pd(pb + i);
#if defined(__FMA__)
    acc_ab = _mm256_fmadd_pd(va, vb, acc_ab);
    acc_aa = _mm256_fmadd_pd(va, va, acc_aa);
    acc_bb = _mm256_fmadd_pd(vb, vb, acc_bb);
#else
    acc_ab = _mm256_add_pd(acc_ab, _mm256_mul_pd(va, vb));
    acc_aa = _mm256_add_pd(acc_aa, _mm256_mul_pd(va, va));
    acc_bb = _mm256_add_pd(acc_bb, _mm256_mul_pd(vb, vb));
#endif
  }
  alignas(32) double tab[4], taa[4], tbb[4];
  _mm256_store_pd(tab, acc_ab);
  _mm256_store_pd(taa, acc_aa);
  _mm256_store_pd(tbb, acc_bb);
  sum_ab_fast = (tab[0] + tab[1]) + (tab[2] + tab[3]);
  sum_aa_fast = (taa[0] + taa[1]) + (taa[2] + taa[3]);
  sum_bb_fast = (tbb[0] + tbb[1]) + (tbb[2] + tbb[3]);
  for (; i < n; ++i) {
    const double va = pa[i];
    const double vb = pb[i];
    sum_ab_fast += va * vb;
    sum_aa_fast += va * va;
    sum_bb_fast += vb * vb;
  }
#else
  double tab[4] = {0.0, 0.0, 0.0, 0.0};
  double taa[4] = {0.0, 0.0, 0.0, 0.0};
  double tbb[4] = {0.0, 0.0, 0.0, 0.0};
  std::size_t i = 0;
  for (; i + 4 <= n; i += 4) {
    const double va0 = pa[i], vb0 = pb[i];
    const double va1 = pa[i + 1], vb1 = pb[i + 1];
    const double va2 = pa[i + 2], vb2 = pb[i + 2];
    const double va3 = pa[i + 3], vb3 = pb[i + 3];
    tab[0] += va0 * vb0; tab[1] += va1 * vb1; tab[2] += va2 * vb2; tab[3] += va3 * vb3;
    taa[0] += va0 * va0; taa[1] += va1 * va1; taa[2] += va2 * va2; taa[3] += va3 * va3;
    tbb[0] += vb0 * vb0; tbb[1] += vb1 * vb1; tbb[2] += vb2 * vb2; tbb[3] += vb3 * vb3;
  }
  sum_ab_fast = (tab[0] + tab[1]) + (tab[2] + tab[3]);
  sum_aa_fast = (taa[0] + taa[1]) + (taa[2] + taa[3]);
  sum_bb_fast = (tbb[0] + tbb[1]) + (tbb[2] + tbb[3]);
  for (; i < n; ++i) {
    const double va = pa[i];
    const double vb = pb[i];
    sum_ab_fast += va * vb;
    sum_aa_fast += va * va;
    sum_bb_fast += vb * vb;
  }
#endif
  if (std::isfinite(sum_ab_fast) && std::isfinite(sum_aa_fast) && std::isfinite(sum_bb_fast) &&
      sum_aa_fast >= 1e-200 && sum_aa_fast <= 1e200 &&
      sum_bb_fast >= 1e-200 && sum_bb_fast <= 1e200) {
    const double denom = std::sqrt(sum_aa_fast) * std::sqrt(sum_bb_fast);
    if (denom > 0.0 && std::isfinite(denom)) {
      return sum_ab_fast / denom;
    }
  }

  double max_a = 0.0;
  double max_b = 0.0;
  for (std::size_t idx = 0; idx < n; ++idx) {
    if (!std::isfinite(pa[idx]) || !std::isfinite(pb[idx])) {
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double aa = std::abs(pa[idx]);
    const double bb = std::abs(pb[idx]);
    if (aa > max_a) max_a = aa;
    if (bb > max_b) max_b = bb;
  }
  if (max_a == 0.0 || max_b == 0.0) {
    return 0.0;
  }
  double sum_ab = 0.0;
  double sum_aa = 0.0;
  double sum_bb = 0.0;
  for (std::size_t idx = 0; idx < n; ++idx) {
    const double sa = pa[idx] / max_a;
    const double sb = pb[idx] / max_b;
    sum_ab += sa * sb;
    sum_aa += sa * sa;
    sum_bb += sb * sb;
  }
  const double na_scaled = std::sqrt(sum_aa);
  const double nb_scaled = std::sqrt(sum_bb);
  const double scaled_denom = na_scaled * nb_scaled;
  if (scaled_denom <= 0.0 || !std::isfinite(scaled_denom)) {
    return 0.0;
  }
  return sum_ab / scaled_denom;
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
  if (!std::isfinite(max_norm) || max_norm < 0.0) {
    throw std::invalid_argument("clip_norm: max_norm must be finite and non-negative");
  }
  for (double val : v) {
    if (!std::isfinite(val)) {
      throw std::invalid_argument("clip_norm: non-finite element in input vector");
    }
  }
  const double norm = l2_norm(v);
  if (!std::isfinite(norm)) {
    throw std::invalid_argument("clip_norm: computed norm is non-finite");
  }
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
