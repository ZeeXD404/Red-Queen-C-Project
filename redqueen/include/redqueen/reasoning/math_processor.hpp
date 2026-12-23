#pragma once

#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/math/tensor.hpp"
#include "redqueen/reasoning/mechanism_synthesizer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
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

  struct LearnedOperatorPrimitive {
    enum class OpFamily : std::uint8_t {
      TanhBasis = 0,
      RadialGaussian = 1,
      RationalCauchy = 2
    };
    OpFamily family = OpFamily::TanhBasis;
    std::vector<int> input_dims;  // indices into input vector x (empty => scalar arg u)
    std::vector<double> w_in;     // input scales (TanhBasis: hidden_units)
    std::vector<double> b_in;     // input biases (TanhBasis: hidden_units)
    std::vector<double> centers;  // flattened [hidden_units * input_dims.size()] for radial kernels
    std::vector<double> gammas;   // positive inverse-width scales (hidden_units)
    std::vector<double> w_out;    // output weights (hidden_units)
    double bias = 0.0;
    double residual_gain = 0.0;
    std::string label;
    std::string construction_history;

    double eval(double u) const noexcept;
    double eval_mv(const double* xs, std::size_t n_dims, double fallback_u) const noexcept;
    std::size_t param_count() const noexcept;
    std::string describe() const;
  };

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
      MacroCall,    // Invokes learned composite macro_library[var_idx] on child subtree value
      LearnedOp     // Invokes data-learned continuous operator learned_operators[var_idx]
    };
    Op op = Op::VarX;
    int var_idx = 0;   // input dim index for VarX, macro index for MacroCall, or op index for LearnedOp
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
                   const std::vector<SymbolicTerm>* macro_lib = nullptr,
                   const std::vector<LearnedOperatorPrimitive>* learned_ops = nullptr) const noexcept;
    std::size_t complexity() const noexcept { return nodes.size(); }
    std::size_t const_count() const noexcept;
    std::size_t macro_count() const noexcept;
    std::size_t learned_op_count() const noexcept;
    std::string to_string() const;
  };

  struct SymbolicHypothesis {
    double bias = 0.0;
    std::vector<SymbolicTerm> terms;
    double mse = 0.0;
    double cv_mse = 0.0;
    double residual_structure_score = 0.0;
    double bic = 0.0;
    bool inadequacy_detected = false;
    bool expanded_search_used = false;
    bool learned_operator_synthesized = false;
    bool mechanism_graph_synthesized = false;
    bool comp_graph_is_residual = false;
    std::size_t macro_library_size = 0;
    std::size_t learned_op_library_size = 0;
    std::shared_ptr<const ComputationGraph> comp_graph;
    std::shared_ptr<const std::vector<SubMechanism>> sub_mech_snapshot;

    double eval(double x) const noexcept;
    double eval_mv(const math::Vector& xs,
                   const std::vector<SymbolicTerm>* macro_lib = nullptr,
                   const std::vector<LearnedOperatorPrimitive>* learned_ops = nullptr) const noexcept;
    std::size_t total_complexity() const noexcept;
    std::string to_string() const;
  };

  // Backward-compatible 1D discovery
  SymbolicHypothesis discover_symbolic_law(const std::vector<double>& xs,
                                           const std::vector<double>& ys,
                                           std::uint64_t seed = 202612ULL,
                                           std::size_t max_terms = 3) const;

  // Priority 3: Open-ended Multivariate Hypothesis Formation + Inadequacy Detection +
  // Dynamic Macro Abstraction + Data-Learned Continuous Operator Synthesis
  SymbolicHypothesis discover_multivariate_law(const std::vector<math::Vector>& xs,
                                               const std::vector<double>& ys,
                                               std::uint64_t seed = 202612ULL,
                                               std::size_t base_max_terms = 3,
                                               double inadequacy_var_ratio = 0.08);

  // Structured lifecycle record for open-ended discovered mechanisms (macros & learned operators)
  struct MechanismRecord {
    std::size_t id = 0;
    std::string kind;              // "MacroAbstraction" | "LearnedOperator"
    std::string structural_desc;
    std::string construction_history;
    std::string rationale;
    std::string trigger_condition;
    std::size_t complexity_cost = 0;
    double baseline_score = 0.0;
    double validated_score = 0.0;
    double generalization_score = 0.0;
    bool accepted = false;
    bool retained = false;
    std::size_t usage_count = 0;
    std::size_t reuse_count = 0;
    std::size_t prune_count = 0;
  };

  // Extracts recurring/informative composite subtrees into learned macro library
  std::size_t extract_macros_from_hypothesis(const SymbolicHypothesis& hyp,
                                             std::size_t max_macros = 12);

  // Synthesizes a new continuous smooth operator directly from unexplained residual data
  int synthesize_learned_operator(const std::vector<double>& us,
                                  const std::vector<double>& residuals,
                                  std::uint64_t seed,
                                  std::size_t hidden_units = 5,
                                  std::size_t max_ops = 8);

  // Synthesizes a multi-family (TanhBasis / RadialGaussian / RationalCauchy) 1D or multi-D operator
  // selected by 4-fold cross-validation + complexity cost on unexplained residual data.
  int synthesize_best_residual_operator(const std::vector<math::Vector>& xs,
                                        const std::vector<int>& input_dims,
                                        const std::vector<double>& residuals,
                                        std::uint64_t seed,
                                        std::size_t max_ops = 12,
                                        double* out_cv_mse = nullptr);

  const std::vector<SymbolicTerm>& macro_library() const noexcept { return macro_library_; }
  const std::vector<LearnedOperatorPrimitive>& learned_operators() const noexcept {
    return learned_operators_;
  }
  const std::vector<MechanismRecord>& discovery_records() const noexcept {
    return discovery_records_;
  }
  const MechanismSynthesizer& synthesizer() const noexcept { return synth_; }
  void clear_macros() { macro_library_.clear(); }
  void clear_learned_operators() { learned_operators_.clear(); }
  void clear_synthesized_mechanisms() { synth_.clear_library(); }

 private:
  std::vector<SymbolicTerm> macro_library_;
  std::vector<LearnedOperatorPrimitive> learned_operators_;
  std::vector<MechanismRecord> discovery_records_;
  MechanismSynthesizer synth_;
};

}  // namespace redqueen::reasoning
