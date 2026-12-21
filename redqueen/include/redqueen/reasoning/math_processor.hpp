#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace redqueen::reasoning {

struct PolynomialHypothesis {
  std::size_t degree = 0;
  std::vector<double> coeffs;  // c_0 + c_1*x + c_2*x^2 + ...
  double mse = 0.0;
  double bic = 0.0;

  double eval(double x) const noexcept;
};

// Formal Mathematical Expression Parser, Numerical Calculus, Root-Finder,
// and BIC-Scored Polynomial Hypothesis Discovery Engine.
class MathProcessor final : public arch::IMathProcessor {
 public:
  bool evaluate_expression(const std::string& expr, double& out_result) const override;

  bool evaluate_with_vars(const std::string& expr,
                          const std::unordered_map<std::string, double>& vars,
                          double& out_result) const;

  bool numerical_derivative(const std::string& expr, const std::string& var, double x,
                            double& out_deriv, double h = 1e-6) const;

  bool solve_root_bisection(const std::string& expr, const std::string& var, double a, double b,
                            double& out_root, double tol = 1e-9, int max_iter = 100) const;

  // Fits candidate polynomial hypotheses degrees [0..max_degree] using ridge normal equations
  // and ranks/selects optimal degree via Bayesian Information Criterion (BIC).
  PolynomialHypothesis discover_polynomial_law(const std::vector<double>& xs,
                                               const std::vector<double>& ys,
                                               std::size_t max_degree = 3,
                                               double ridge_lambda = 1e-8) const;
};

}  // namespace redqueen::reasoning
