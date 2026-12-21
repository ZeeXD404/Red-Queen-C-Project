#pragma once

#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <span>

namespace redqueen::math {

// Scalar reference dot product (for differential verification against SIMD)
double dot_scalar(std::span<const double> a, std::span<const double> b);

// SIMD-accelerated (AVX2+FMA when enabled) dot product
double dot(std::span<const double> a, std::span<const double> b);

double l1_norm(std::span<const double> v);
double l2_norm(std::span<const double> v);
double cosine_similarity(std::span<const double> a, std::span<const double> b, double eps = 1e-12);

// y = alpha * x + y
void axpy(double alpha, std::span<const double> x, std::span<double> y);

// out = a + b, out = a - b, out = a * b (Hadamard)
void add(std::span<const double> a, std::span<const double> b, std::span<double> out);
void sub(std::span<const double> a, std::span<const double> b, std::span<double> out);
void hadamard(std::span<const double> a, std::span<const double> b, std::span<double> out);

// y = alpha * A * x + beta * y
void gemv(double alpha, const Matrix& A, std::span<const double> x, double beta, std::span<double> y);

// Scalar reference GEMV (for differential testing)
void gemv_scalar(double alpha, const Matrix& A, std::span<const double> x, double beta, std::span<double> y);

// y = alpha * A^T * x + beta * y
void gemv_t(double alpha, const Matrix& A, std::span<const double> x, double beta, std::span<double> y);

// A += alpha * x * y^T (rank-1 outer product update, e.g., local Hebbian / eligibility update)
void ger(double alpha, std::span<const double> x, std::span<const double> y, Matrix& A);

// C = alpha * A * B + beta * C
void gemm(double alpha, const Matrix& A, const Matrix& B, double beta, Matrix& C);

// Clips vector L2 norm in place if norm > max_norm; returns original norm
double clip_norm(std::span<double> v, double max_norm);

void clip_values(std::span<double> v, double low, double high);

}  // namespace redqueen::math
