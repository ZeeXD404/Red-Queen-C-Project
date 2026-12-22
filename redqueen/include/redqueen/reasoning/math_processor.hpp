#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/tensor.hpp"

#include <cstddef>
#include <cstdint>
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
// BIC Polynomial Discovery, and Open-Ended Multivariate Symbolic AST + Macro Synthesis Engine.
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

  PolynomialHypothesis discover_polynomial_law(const std::vector<double>& xs,
                                               const std::vector<double>& ys,
                                               std::size_t max_degree = 3,
                                               double ridge_lambda = 1e-8) const;

  struct SymNode {
    enum class Op : std::uint8_t {
      VarX = 0,     // Evaluates xs[var_idx] (default 0 for 1D)
      Const,
      Add,
      Sub,
      Mul,
      Div,
      Sin,
      Cos,
      Exp,
      Tanh,
      Square,
      SqrtAbs,
      Log1pSq,
      MacroCall     // Invokes learned composite macro_library[var_idx] on child subtree value
    };
    Op op = Op::VarX;
    int var_idx = 0;   // input dim index for VarX, or macro index for MacroCall
    double value = 1.0;
    int left = -1;
    int right = -1;
  };

  struct SymbolicTerm {
    std::vector<SymNode> nodes;
    int root = -1;
    double weight = 1.0;

    double eval(double x) const noexcept;
    double eval_mv(const math::Vector& xs,
                   const std::vector<SymbolicTerm>* macro_lib = nullptr) const noexcept;
    std::size_t complexity() const noexcept { return nodes.size(); }
    std::size_t const_count() const noexcept;
    std::size_t macro_count() const noexcept;
    std::string to_string() const;
  };

  struct SymbolicHypothesis {
    double bias = 0.0;
    std::vector<SymbolicTerm> terms;
    double mse = 0.0;
    double bic = 0.0;
    bool inadequacy_detected = false;
    bool expanded_search_used = false;
    std::size_t macro_library_size = 0;

    double eval(double x) const noexcept;
    double eval_mv(const math::Vector& xs,
                   const std::vector<SymbolicTerm>* macro_lib = nullptr) const noexcept;
    std::size_t total_complexity() const noexcept;
    std::string to_string() const;
  };

  // Backward-compatible 1D discovery
  SymbolicHypothesis discover_symbolic_law(const std::vector<double>& xs,
                                           const std::vector<double>& ys,
                                           std::uint64_t seed = 202612ULL,
                                           std::size_t max_terms = 3) const;

  // Priority 3: Open-ended Multivariate Hypothesis Formation + Inadequacy Detection +
  // Dynamic Macro Abstraction (library learning across episodes)
  SymbolicHypothesis discover_multivariate_law(const std::vector<math::Vector>& xs,
                                               const std::vector<double>& ys,
                                               std::uint64_t seed = 202612ULL,
                                               std::size_t base_max_terms = 3,
                                               double inadequacy_var_ratio = 0.08);

  // Extracts recurring/informative composite subtrees into learned macro library
  std::size_t extract_macros_from_hypothesis(const SymbolicHypothesis& hyp,
                                             std::size_t max_macros = 12);

  const std::vector<SymbolicTerm>& macro_library() const noexcept { return macro_library_; }
  void clear_macros() { macro_library_.clear(); }

 private:
  std::vector<SymbolicTerm> macro_library_;
};

}  // namespace redqueen::reasoning
