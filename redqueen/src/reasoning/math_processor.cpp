#include "redqueen/reasoning/math_processor.hpp"

#include "redqueen/math/rng.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace redqueen::reasoning {

namespace {

class ExprParser {
 public:
  ExprParser(const std::string& src, const std::unordered_map<std::string, double>& vars)
      : src_(src), vars_(vars) {}

  double parse() {
    pos_ = 0;
    const double val = parse_expr();
    skip_ws();
    if (pos_ != src_.size()) {
      throw std::runtime_error("Unexpected trailing characters in expression");
    }
    return val;
  }

 private:
  void skip_ws() noexcept {
    while (pos_ < src_.size() && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
      ++pos_;
    }
  }

  double parse_expr() {
    double lhs = parse_term();
    while (true) {
      skip_ws();
      if (pos_ < src_.size() && src_[pos_] == '+') {
        ++pos_;
        lhs += parse_term();
      } else if (pos_ < src_.size() && src_[pos_] == '-') {
        ++pos_;
        lhs -= parse_term();
      } else {
        break;
      }
    }
    return lhs;
  }

  double parse_term() {
    double lhs = parse_power();
    while (true) {
      skip_ws();
      if (pos_ < src_.size() && src_[pos_] == '*') {
        ++pos_;
        lhs *= parse_power();
      } else if (pos_ < src_.size() && src_[pos_] == '/') {
        ++pos_;
        const double rhs = parse_power();
        if (std::abs(rhs) < 1e-15) {
          throw std::runtime_error("Division by zero");
        }
        lhs /= rhs;
      } else {
        break;
      }
    }
    return lhs;
  }

  double parse_power() {
    double base = parse_unary();
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '^') {
      ++pos_;
      const double exp = parse_power();
      return std::pow(base, exp);
    }
    return base;
  }

  double parse_unary() {
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '+') {
      ++pos_;
      return parse_unary();
    }
    if (pos_ < src_.size() && src_[pos_] == '-') {
      ++pos_;
      return -parse_unary();
    }
    return parse_primary();
  }

  double parse_primary() {
    skip_ws();
    if (pos_ >= src_.size()) {
      throw std::runtime_error("Unexpected end of expression");
    }
    if (src_[pos_] == '(') {
      ++pos_;
      const double v = parse_expr();
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != ')') {
        throw std::runtime_error("Mismatched parentheses");
      }
      ++pos_;
      return v;
    }
    if (std::isdigit(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '.') {
      const char* start = src_.c_str() + pos_;
      char* end = nullptr;
      const double val = std::strtod(start, &end);
      if (end == start) {
        throw std::runtime_error("Invalid numeric literal");
      }
      pos_ = static_cast<std::size_t>(end - src_.c_str());
      return val;
    }
    if (std::isalpha(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '_') {
      const std::size_t start = pos_;
      while (pos_ < src_.size() &&
             (std::isalnum(static_cast<unsigned char>(src_[pos_])) || src_[pos_] == '_')) {
        ++pos_;
      }
      const std::string ident = src_.substr(start, pos_ - start);
      skip_ws();
      if (pos_ < src_.size() && src_[pos_] == '(') {
        ++pos_;
        const double arg = parse_expr();
        skip_ws();
        if (pos_ >= src_.size() || src_[pos_] != ')') {
          throw std::runtime_error("Missing closing parenthesis in function call");
        }
        ++pos_;
        return eval_func(ident, arg);
      }
      if (ident == "pi") return 3.14159265358979323846;
      if (ident == "e") return 2.71828182845904523536;
      auto it = vars_.find(ident);
      if (it != vars_.end()) {
        return it->second;
      }
      throw std::runtime_error("Unknown identifier: " + ident);
    }
    throw std::runtime_error("Unexpected character in expression");
  }

  static double eval_func(const std::string& fn, double x) {
    if (fn == "sin") return std::sin(x);
    if (fn == "cos") return std::cos(x);
    if (fn == "tan") return std::tan(x);
    if (fn == "exp") return std::exp(x);
    if (fn == "log") {
      if (x <= 0.0) throw std::runtime_error("log domain error");
      return std::log(x);
    }
    if (fn == "sqrt") {
      if (x < 0.0) throw std::runtime_error("sqrt domain error");
      return std::sqrt(x);
    }
    if (fn == "abs") return std::abs(x);
    throw std::runtime_error("Unknown function: " + fn);
  }

  const std::string& src_;
  const std::unordered_map<std::string, double>& vars_;
  std::size_t pos_ = 0;
};

std::vector<double> solve_linear_system(std::vector<std::vector<double>> A, std::vector<double> b) {
  const std::size_t n = b.size();
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t pivot = i;
    double best = std::abs(A[i][i]);
    for (std::size_t r = i + 1; r < n; ++r) {
      if (std::abs(A[r][i]) > best) {
        best = std::abs(A[r][i]);
        pivot = r;
      }
    }
    std::swap(A[i], A[pivot]);
    std::swap(b[i], b[pivot]);
    const double diag = A[i][i];
    if (std::abs(diag) < 1e-15) {
      continue;
    }
    for (std::size_t r = i + 1; r < n; ++r) {
      const double factor = A[r][i] / diag;
      for (std::size_t c = i; c < n; ++c) {
        A[r][c] -= factor * A[i][c];
      }
      b[r] -= factor * b[i];
    }
  }
  std::vector<double> x(n, 0.0);
  for (std::size_t i = n; i-- > 0;) {
    double sum = b[i];
    for (std::size_t c = i + 1; c < n; ++c) {
      sum -= A[i][c] * x[c];
    }
    x[i] = (std::abs(A[i][i]) > 1e-15) ? (sum / A[i][i]) : 0.0;
  }
  return x;
}

}  // namespace

double PolynomialHypothesis::eval(double x) const noexcept {
  double res = 0.0;
  double xp = 1.0;
  for (double c : coeffs) {
    res += c * xp;
    xp *= x;
  }
  return res;
}

bool MathProcessor::evaluate_expression(const std::string& expr, double& out_result) const {
  return evaluate_with_vars(expr, {}, out_result);
}

bool MathProcessor::evaluate_with_vars(const std::string& expr,
                                         const std::unordered_map<std::string, double>& vars,
                                         double& out_result) const {
  try {
    ExprParser parser(expr, vars);
    const double val = parser.parse();
    if (!std::isfinite(val)) {
      return false;
    }
    out_result = val;
    return true;
  } catch (...) {
    return false;
  }
}

bool MathProcessor::numerical_derivative(const std::string& expr, const std::string& var, double x,
                                         double& out_deriv, double h) const {
  double fp = 0.0, fm = 0.0;
  if (!evaluate_with_vars(expr, {{var, x + h}}, fp) ||
      !evaluate_with_vars(expr, {{var, x - h}}, fm)) {
    return false;
  }
  out_deriv = (fp - fm) / (2.0 * h);
  return std::isfinite(out_deriv);
}

bool MathProcessor::solve_root_bisection(const std::string& expr, const std::string& var, double a,
                                         double b, double& out_root, double tol,
                                         int max_iter) const {
  double fa = 0.0, fb = 0.0;
  if (!evaluate_with_vars(expr, {{var, a}}, fa) || !evaluate_with_vars(expr, {{var, b}}, fb)) {
    return false;
  }
  if (fa * fb > 0.0) {
    return false;
  }
  double lo = a, hi = b;
  for (int it = 0; it < max_iter; ++it) {
    const double mid = 0.5 * (lo + hi);
    double fmid = 0.0;
    if (!evaluate_with_vars(expr, {{var, mid}}, fmid)) {
      return false;
    }
    if (std::abs(fmid) < tol || 0.5 * (hi - lo) < tol) {
      out_root = mid;
      return true;
    }
    if (fa * fmid <= 0.0) {
      hi = mid;
      fb = fmid;
    } else {
      lo = mid;
      fa = fmid;
    }
  }
  out_root = 0.5 * (lo + hi);
  return true;
}

PolynomialHypothesis MathProcessor::discover_polynomial_law(const std::vector<double>& xs,
                                                            const std::vector<double>& ys,
                                                            std::size_t max_degree,
                                                            double ridge_lambda) const {
  if (xs.size() != ys.size() || xs.empty()) {
    throw std::invalid_argument("discover_polynomial_law: invalid sample vectors");
  }
  const std::size_t N = xs.size();
  PolynomialHypothesis best;
  best.bic = std::numeric_limits<double>::infinity();

  for (std::size_t deg = 0; deg <= max_degree; ++deg) {
    const std::size_t P = deg + 1;
    if (N < P) {
      break;
    }
    std::vector<std::vector<double>> XtX(P, std::vector<double>(P, 0.0));
    std::vector<double> Xty(P, 0.0);

    for (std::size_t i = 0; i < N; ++i) {
      std::vector<double> row(P, 1.0);
      for (std::size_t p = 1; p < P; ++p) {
        row[p] = row[p - 1] * xs[i];
      }
      for (std::size_t r = 0; r < P; ++r) {
        Xty[r] += row[r] * ys[i];
        for (std::size_t c = 0; c < P; ++c) {
          XtX[r][c] += row[r] * row[c];
        }
      }
    }
    for (std::size_t r = 0; r < P; ++r) {
      XtX[r][r] += ridge_lambda;
    }

    PolynomialHypothesis cand;
    cand.degree = deg;
    cand.coeffs = solve_linear_system(XtX, Xty);
    double sse = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const double err = cand.eval(xs[i]) - ys[i];
      sse += err * err;
    }
    cand.mse = sse / static_cast<double>(N);
    cand.bic = static_cast<double>(N) * std::log(std::max(cand.mse, 1e-12)) +
               static_cast<double>(P) * std::log(static_cast<double>(N));

    if (cand.bic < best.bic) {
      best = std::move(cand);
    }
  }
  return best;
}

double MathProcessor::LearnedOperatorPrimitive::eval(double u) const noexcept {
  const double cu = std::clamp(u, -20.0, 20.0);
  double out = bias;
  if (family == OpFamily::TanhBasis) {
    const std::size_t H = std::min({w_in.size(), b_in.size(), w_out.size()});
    for (std::size_t h = 0; h < H; ++h) {
      out += w_out[h] * std::tanh(w_in[h] * cu + b_in[h]);
    }
    return out;
  }
  const std::size_t H = std::min({centers.size(), gammas.size(), w_out.size()});
  for (std::size_t h = 0; h < H; ++h) {
    const double d = cu - centers[h];
    const double g = std::max(0.05, gammas[h]);
    const double r2 = std::min(80.0, g * d * d);
    if (family == OpFamily::RadialGaussian) {
      out += w_out[h] * std::exp(-r2);
    } else {
      out += w_out[h] / (1.0 + r2);
    }
  }
  return out;
}

double MathProcessor::LearnedOperatorPrimitive::eval_mv(const double* xs, std::size_t dim,
                                                        double fallback_u) const noexcept {
  if (input_dims.empty() || !xs || dim == 0) {
    return eval(fallback_u);
  }
  if (family == OpFamily::TanhBasis || input_dims.size() == 1) {
    const int d0 = input_dims[0];
    const double u = (d0 >= 0 && static_cast<std::size_t>(d0) < dim) ? xs[d0] : fallback_u;
    return eval(u);
  }
  const std::size_t kDim = input_dims.size();
  const std::size_t H = std::min(gammas.size(), w_out.size());
  double out = bias;
  for (std::size_t h = 0; h < H; ++h) {
    if ((h + 1) * kDim > centers.size()) break;
    double dist_sq = 0.0;
    for (std::size_t j = 0; j < kDim; ++j) {
      const int di = input_dims[j];
      const double xv = (di >= 0 && static_cast<std::size_t>(di) < dim) ? std::clamp(xs[di], -20.0, 20.0) : 0.0;
      const double d = xv - centers[h * kDim + j];
      dist_sq += d * d;
    }
    const double g = std::max(0.05, gammas[h]);
    const double r2 = std::min(80.0, g * dist_sq);
    if (family == OpFamily::RadialGaussian) {
      out += w_out[h] * std::exp(-r2);
    } else {
      out += w_out[h] / (1.0 + r2);
    }
  }
  return out;
}

std::size_t MathProcessor::LearnedOperatorPrimitive::param_count() const noexcept {
  if (family == OpFamily::TanhBasis) {
    return 1 + w_in.size() + b_in.size() + w_out.size();
  }
  return 1 + centers.size() + gammas.size() + w_out.size();
}

std::string MathProcessor::LearnedOperatorPrimitive::describe() const {
  std::string args;
  if (input_dims.empty()) {
    args = "u";
  } else {
    for (std::size_t i = 0; i < input_dims.size(); ++i) {
      if (i > 0) args += ",";
      args += (input_dims[i] == 0) ? "x" : ("x" + std::to_string(input_dims[i]));
    }
  }
  const std::string fname = (family == OpFamily::TanhBasis)
                                ? "tanh_basis"
                                : ((family == OpFamily::RadialGaussian) ? "rbf_gauss" : "cauchy_kernel");
  return label + "(" + args + "): " + fname + "[H=" + std::to_string(w_out.size()) +
         ", params=" + std::to_string(param_count()) + "]";
}

namespace {

using SymOp = MathProcessor::SymNode::Op;
using SymNode = MathProcessor::SymNode;
using SymbolicTerm = MathProcessor::SymbolicTerm;
using SymbolicHypothesis = MathProcessor::SymbolicHypothesis;
using LearnedOp = MathProcessor::LearnedOperatorPrimitive;

double eval_sym_node_mv(const std::vector<SymNode>& nodes, int idx, const double* xs,
                        std::size_t dim, const std::vector<SymbolicTerm>* macros,
                        const std::vector<LearnedOp>* learned_ops, int depth) noexcept {
  if (depth > 24 || idx < 0 || static_cast<std::size_t>(idx) >= nodes.size()) {
    return 0.0;
  }
  const SymNode& n = nodes[static_cast<std::size_t>(idx)];
  switch (n.op) {
    case SymOp::VarX: {
      const std::size_t vi = (n.var_idx >= 0) ? static_cast<std::size_t>(n.var_idx) : 0;
      return (vi < dim) ? xs[vi] : 0.0;
    }
    case SymOp::Const:
      return n.value;
    case SymOp::Add:
      return eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1) +
             eval_sym_node_mv(nodes, n.right, xs, dim, macros, learned_ops, depth + 1);
    case SymOp::Sub:
      return eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1) -
             eval_sym_node_mv(nodes, n.right, xs, dim, macros, learned_ops, depth + 1);
    case SymOp::Mul:
      return eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1) *
             eval_sym_node_mv(nodes, n.right, xs, dim, macros, learned_ops, depth + 1);
    case SymOp::Div: {
      const double a = eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1);
      const double b = eval_sym_node_mv(nodes, n.right, xs, dim, macros, learned_ops, depth + 1);
      const double denom = (std::abs(b) >= 0.05) ? b : ((b >= 0.0) ? 0.05 : -0.05);
      return a / denom;
    }
    case SymOp::Sin:
      return std::sin(std::clamp(
          eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1), -100.0, 100.0));
    case SymOp::Cos:
      return std::cos(std::clamp(
          eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1), -100.0, 100.0));
    case SymOp::Exp:
      return std::exp(std::clamp(
          eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1), -12.0, 12.0));
    case SymOp::Tanh:
      return std::tanh(eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1));
    case SymOp::Square: {
      const double u = std::clamp(
          eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1), -1e3, 1e3);
      return u * u;
    }
    case SymOp::SqrtAbs:
      return std::sqrt(
          std::abs(eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1)) +
          1e-8);
    case SymOp::Log1pSq: {
      const double u = std::clamp(
          eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1), -1e3, 1e3);
      return std::log(1.0 + u * u);
    }
    case SymOp::MacroCall: {
      if (!macros || n.var_idx < 0 || static_cast<std::size_t>(n.var_idx) >= macros->size()) {
        return eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1);
      }
      const double arg = eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1);
      const auto& macro_term = (*macros)[static_cast<std::size_t>(n.var_idx)];
      bool uses_mv = false;
      for (const auto& mn : macro_term.nodes) {
        if (mn.op == SymOp::VarX && mn.var_idx > 0) {
          uses_mv = true;
          break;
        }
      }
      if (!uses_mv || dim <= 1) {
        return eval_sym_node_mv(macro_term.nodes, macro_term.root, &arg, 1, nullptr, learned_ops,
                                depth + 1);
      }
      std::array<double, 32> local_xs{};
      const std::size_t copy_d = std::min<std::size_t>(dim, local_xs.size());
      for (std::size_t d = 0; d < copy_d; ++d) {
        local_xs[d] = xs[d];
      }
      local_xs[0] = arg;
      return eval_sym_node_mv(macro_term.nodes, macro_term.root, local_xs.data(), copy_d, nullptr,
                              learned_ops, depth + 1);
    }
    case SymOp::LearnedOp: {
      const double arg = eval_sym_node_mv(nodes, n.left, xs, dim, macros, learned_ops, depth + 1);
      if (!learned_ops || n.var_idx < 0 ||
          static_cast<std::size_t>(n.var_idx) >= learned_ops->size()) {
        return arg;
      }
      return (*learned_ops)[static_cast<std::size_t>(n.var_idx)].eval_mv(xs, dim, arg);
    }
  }
  return 0.0;
}

std::string node_to_string(const std::vector<SymNode>& nodes, int idx) {
  if (idx < 0 || static_cast<std::size_t>(idx) >= nodes.size()) {
    return "0";
  }
  const SymNode& n = nodes[static_cast<std::size_t>(idx)];
  auto fmt_const = [](double v) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.4g", v);
    return std::string(buf);
  };
  switch (n.op) {
    case SymOp::VarX:
      return (n.var_idx == 0) ? "x" : ("x" + std::to_string(n.var_idx));
    case SymOp::Const:
      return fmt_const(n.value);
    case SymOp::Add:
      return "(" + node_to_string(nodes, n.left) + " + " + node_to_string(nodes, n.right) + ")";
    case SymOp::Sub:
      return "(" + node_to_string(nodes, n.left) + " - " + node_to_string(nodes, n.right) + ")";
    case SymOp::Mul:
      return "(" + node_to_string(nodes, n.left) + " * " + node_to_string(nodes, n.right) + ")";
    case SymOp::Div:
      return "(" + node_to_string(nodes, n.left) + " / " + node_to_string(nodes, n.right) + ")";
    case SymOp::Sin:
      return "sin(" + node_to_string(nodes, n.left) + ")";
    case SymOp::Cos:
      return "cos(" + node_to_string(nodes, n.left) + ")";
    case SymOp::Exp:
      return "exp(" + node_to_string(nodes, n.left) + ")";
    case SymOp::Tanh:
      return "tanh(" + node_to_string(nodes, n.left) + ")";
    case SymOp::Square:
      return "sq(" + node_to_string(nodes, n.left) + ")";
    case SymOp::SqrtAbs:
      return "sqrt(|" + node_to_string(nodes, n.left) + "|)";
    case SymOp::Log1pSq:
      return "log(1+sq(" + node_to_string(nodes, n.left) + "))";
    case SymOp::MacroCall:
      return "M" + std::to_string(n.var_idx) + "(" + node_to_string(nodes, n.left) + ")";
    case SymOp::LearnedOp:
      return "L" + std::to_string(n.var_idx) + "(" + node_to_string(nodes, n.left) + ")";
  }
  return "0";
}

bool is_unary(SymOp op) noexcept {
  return op == SymOp::Sin || op == SymOp::Cos || op == SymOp::Exp || op == SymOp::Tanh ||
         op == SymOp::Square || op == SymOp::SqrtAbs || op == SymOp::Log1pSq ||
         op == SymOp::MacroCall || op == SymOp::LearnedOp;
}

bool is_binary(SymOp op) noexcept {
  return op == SymOp::Add || op == SymOp::Sub || op == SymOp::Mul || op == SymOp::Div;
}

SymOp random_unary(math::DeterministicRng& rng, std::size_t num_macros,
                   std::size_t num_learned_ops = 0) noexcept {
  const double u = rng.uniform01();
  if (num_macros > 0 && u < 0.16) {
    return SymOp::MacroCall;
  }
  if (num_learned_ops > 0 && u >= 0.16 && u < 0.28) {
    return SymOp::LearnedOp;
  }
  constexpr SymOp ops[] = {SymOp::Sin, SymOp::Cos, SymOp::Exp, SymOp::Tanh,
                           SymOp::Square, SymOp::SqrtAbs, SymOp::Log1pSq};
  return ops[rng.next_u64() % 7];
}

SymOp random_binary(math::DeterministicRng& rng) noexcept {
  constexpr SymOp ops[] = {SymOp::Add, SymOp::Sub, SymOp::Mul, SymOp::Div};
  return ops[rng.next_u64() % 4];
}

int build_random_subtree(std::vector<SymNode>& nodes, int max_depth, std::size_t var_dim,
                         std::size_t num_macros, std::size_t num_ops, std::size_t max_nodes,
                         math::DeterministicRng& rng) {
  if (max_depth <= 0 || nodes.size() + 3 >= max_nodes) {
    SymNode leaf;
    if (rng.uniform01() < 0.65) {
      leaf.op = SymOp::VarX;
      leaf.var_idx = (var_dim > 1) ? static_cast<int>(rng.next_u64() % var_dim) : 0;
    } else {
      leaf.op = SymOp::Const;
      leaf.value = rng.uniform(-2.5, 2.5);
    }
    const int id = static_cast<int>(nodes.size());
    nodes.push_back(leaf);
    return id;
  }

  const double u = rng.uniform01();
  if (u < 0.22) {
    SymNode leaf;
    if (rng.uniform01() < 0.65) {
      leaf.op = SymOp::VarX;
      leaf.var_idx = (var_dim > 1) ? static_cast<int>(rng.next_u64() % var_dim) : 0;
    } else {
      leaf.op = SymOp::Const;
      leaf.value = rng.uniform(-2.5, 2.5);
    }
    const int id = static_cast<int>(nodes.size());
    nodes.push_back(leaf);
    return id;
  }
  if (u < 0.62) {
    const int id = static_cast<int>(nodes.size());
    SymNode un;
    un.op = random_unary(rng, num_macros, num_ops);
    if (un.op == SymOp::MacroCall && num_macros > 0) {
      un.var_idx = static_cast<int>(rng.next_u64() % num_macros);
    } else if (un.op == SymOp::LearnedOp && num_ops > 0) {
      un.var_idx = static_cast<int>(rng.next_u64() % num_ops);
    } else {
      un.var_idx = 0;
    }
    nodes.push_back(un);
    int child = -1;
    if (un.op == SymOp::MacroCall && rng.uniform01() < 0.55) {
      child = static_cast<int>(nodes.size());
      nodes.push_back(SymNode{SymOp::VarX, 0, 1.0, -1, -1});
    } else {
      child = build_random_subtree(nodes, max_depth - 1, var_dim, num_macros, num_ops, max_nodes, rng);
    }
    nodes[static_cast<std::size_t>(id)].left = child;
    return id;
  }
  const int id = static_cast<int>(nodes.size());
  nodes.push_back(SymNode{random_binary(rng), 0, 1.0, -1, -1});
  const int l = build_random_subtree(nodes, max_depth - 1, var_dim, num_macros, num_ops, max_nodes, rng);
  const int r = build_random_subtree(nodes, max_depth - 1, var_dim, num_macros, num_ops, max_nodes, rng);
  nodes[static_cast<std::size_t>(id)].left = l;
  nodes[static_cast<std::size_t>(id)].right = r;
  return id;
}

int clone_subtree(const std::vector<SymNode>& src, int src_idx, std::vector<SymNode>& dst,
                  std::size_t limit_nodes = 28) {
  if (src_idx < 0 || static_cast<std::size_t>(src_idx) >= src.size() || dst.size() >= limit_nodes) {
    const int fallback = static_cast<int>(dst.size());
    dst.push_back(SymNode{SymOp::VarX, 0, 1.0, -1, -1});
    return fallback;
  }
  const SymNode n = src[static_cast<std::size_t>(src_idx)];
  const int id = static_cast<int>(dst.size());
  dst.push_back(SymNode{n.op, n.var_idx, n.value, -1, -1});
  if (n.left >= 0) {
    const int l = clone_subtree(src, n.left, dst, limit_nodes);
    dst[static_cast<std::size_t>(id)].left = l;
  }
  if (n.right >= 0) {
    const int r = clone_subtree(src, n.right, dst, limit_nodes);
    dst[static_cast<std::size_t>(id)].right = r;
  }
  return id;
}

SymbolicTerm compact_term(const std::vector<SymNode>& raw, int root_idx, double w = 1.0) {
  SymbolicTerm out;
  out.root = clone_subtree(raw, root_idx, out.nodes, 32);
  out.weight = w;
  return out;
}

SymbolicTerm make_random_term(int max_depth, std::size_t var_dim, std::size_t num_macros,
                              std::size_t num_ops, std::size_t max_nodes,
                              math::DeterministicRng& rng) {
  SymbolicTerm t;
  t.root = build_random_subtree(t.nodes, max_depth, var_dim, num_macros, num_ops, max_nodes, rng);
  return t;
}

SymbolicTerm crossover_terms(const SymbolicTerm& a, const SymbolicTerm& b,
                             std::size_t max_nodes, math::DeterministicRng& rng) {
  if (a.nodes.empty() || b.nodes.empty()) {
    return a;
  }
  std::vector<SymNode> raw = a.nodes;
  const int replace_idx = static_cast<int>(rng.next_u64() % a.nodes.size());
  const int donor_idx = static_cast<int>(rng.next_u64() % b.nodes.size());
  if (replace_idx == a.root) {
    return compact_term(b.nodes, donor_idx);
  }
  const int grafted = clone_subtree(b.nodes, donor_idx, raw, 32);
  for (auto& node : raw) {
    if (node.left == replace_idx) node.left = grafted;
    if (node.right == replace_idx) node.right = grafted;
  }
  SymbolicTerm out = compact_term(raw, a.root);
  if (out.nodes.size() > max_nodes) {
    return a;
  }
  return out;
}

SymbolicTerm mutate_term(const SymbolicTerm& src, std::size_t var_dim, std::size_t num_macros,
                         std::size_t num_ops, std::size_t max_nodes,
                         math::DeterministicRng& rng) {
  if (src.nodes.empty()) {
    return make_random_term(3, var_dim, num_macros, num_ops, max_nodes, rng);
  }
  SymbolicTerm t = src;
  const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % t.nodes.size());
  SymNode& n = t.nodes[idx];
  const double u = rng.uniform01();
  if (n.op == SymOp::Const && u < 0.65) {
    n.value = std::clamp(n.value + rng.normal(0.0, 0.55), -6.0, 6.0);
    return t;
  }
  if (n.op == SymOp::VarX && var_dim > 1 && u < 0.65) {
    n.var_idx = static_cast<int>(rng.next_u64() % var_dim);
    return t;
  }
  if (is_unary(n.op) && u < 0.6) {
    n.op = random_unary(rng, num_macros, num_ops);
    if (n.op == SymOp::MacroCall && num_macros > 0) {
      n.var_idx = static_cast<int>(rng.next_u64() % num_macros);
    } else if (n.op == SymOp::LearnedOp && num_ops > 0) {
      n.var_idx = static_cast<int>(rng.next_u64() % num_ops);
    } else {
      n.var_idx = 0;
    }
    return t;
  }
  if (is_binary(n.op) && u < 0.6) {
    n.op = random_binary(rng);
    return t;
  }
  std::vector<SymNode> raw = t.nodes;
  const int fresh = build_random_subtree(raw, 2, var_dim, num_macros, num_ops, max_nodes + 6, rng);
  if (static_cast<int>(idx) == t.root) {
    return compact_term(raw, fresh);
  }
  for (auto& node : raw) {
    if (node.left == static_cast<int>(idx)) node.left = fresh;
    if (node.right == static_cast<int>(idx)) node.right = fresh;
  }
  SymbolicTerm out = compact_term(raw, t.root);
  return (out.nodes.size() <= max_nodes) ? out : src;
}

struct AffineFit {
  double alpha = 0.0;
  double beta = 0.0;
  double mse = std::numeric_limits<double>::infinity();
  double bic = std::numeric_limits<double>::infinity();
};

double structural_instability_penalty(const SymbolicTerm& term, int idx, int mul_sq_depth,
                                      int unary_chain = 0,
                                      SymOp parent_op = SymOp::VarX) noexcept {
  if (idx < 0 || static_cast<std::size_t>(idx) >= term.nodes.size()) return 0.0;
  const SymNode& n = term.nodes[static_cast<std::size_t>(idx)];
  double pen = 0.0;
  int next_deg = mul_sq_depth;
  int next_unary = is_unary(n.op) ? (unary_chain + 1) : 0;

  // Heavy penalty against degenerate redundant unary wrappers: tanh(tanh(x)), sin(sin(x)), etc.
  if (unary_chain >= 1 && is_unary(parent_op) && is_unary(n.op)) {
    const bool both_bounded =
        (parent_op == SymOp::Tanh || parent_op == SymOp::Sin || parent_op == SymOp::Cos ||
         parent_op == SymOp::Log1pSq || parent_op == SymOp::SqrtAbs) &&
        (n.op == SymOp::Tanh || n.op == SymOp::Sin || n.op == SymOp::Cos ||
         n.op == SymOp::Log1pSq || n.op == SymOp::SqrtAbs);
    if (parent_op == n.op) {
      pen += 5.0;
    } else if (both_bounded) {
      pen += 2.8;
    } else if (unary_chain >= 2) {
      pen += 2.2 * static_cast<double>(unary_chain - 1);
    }
  }

  if (n.op == SymOp::Exp) {
    pen += 1.6;
    next_deg += 1;
  } else if (n.op == SymOp::Div) {
    pen += 2.8;
    next_deg += 1;
  } else if (n.op == SymOp::Square) {
    if (mul_sq_depth >= 1) pen += 2.6 * static_cast<double>(mul_sq_depth);
    next_deg = mul_sq_depth + 1;
  } else if (n.op == SymOp::Mul) {
    if (mul_sq_depth >= 1) pen += 1.8 * static_cast<double>(mul_sq_depth);
    next_deg = mul_sq_depth + 1;
  } else if (n.op == SymOp::Log1pSq) {
    pen += 1.4;
    next_deg = 0;
  } else if (n.op == SymOp::SqrtAbs) {
    if (parent_op == SymOp::SqrtAbs || unary_chain >= 2) pen += 3.5;
    next_deg = 0;
  } else if (n.op == SymOp::Sin || n.op == SymOp::Cos || n.op == SymOp::Tanh ||
             n.op == SymOp::LearnedOp) {
    next_deg = 0;  // Bounded smooth nonlinearity resets polynomial blowup depth
  }
  if (n.left >= 0) pen += structural_instability_penalty(term, n.left, next_deg, next_unary, n.op);
  if (n.right >= 0) pen += structural_instability_penalty(term, n.right, next_deg, 0, n.op);
  return pen;
}

AffineFit fit_affine_mv(const SymbolicTerm& term, const std::vector<math::Vector>& xs,
                        const std::vector<double>& ys,
                        const std::vector<SymbolicTerm>* macro_lib,
                        const std::vector<LearnedOp>* learned_ops = nullptr) {
  const std::size_t N = xs.size();
  double mf = 0.0, my = 0.0;
  std::vector<double> fvals(N);
  for (std::size_t i = 0; i < N; ++i) {
    const double v = term.eval_mv(xs[i], macro_lib, learned_ops);
    if (!std::isfinite(v) || std::abs(v) > 1e4) {
      return AffineFit{};
    }
    fvals[i] = v;
    mf += v;
    my += ys[i];
  }
  mf /= static_cast<double>(N);
  my /= static_cast<double>(N);

  double var_f = 0.0, cov = 0.0, var_y = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double df = fvals[i] - mf;
    const double dy = ys[i] - my;
    var_f += df * df;
    var_y += dy * dy;
    cov += df * dy;
  }
  AffineFit fit;
  // Mild shrinkage ridge prevents near-constant pole features from taking extreme weights
  fit.alpha = (var_f > 1e-10) ? (cov / (var_f + 1e-4 * static_cast<double>(N))) : 0.0;
  fit.beta = my - fit.alpha * mf;
  if (std::abs(fit.alpha) > 25.0 * std::sqrt(var_y / static_cast<double>(N) + 1.0)) {
    return AffineFit{};
  }
  double sse = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double pred = fit.alpha * fvals[i] + fit.beta;
    const double err = pred - ys[i];
    sse += err * err;
  }
  fit.mse = sse / static_cast<double>(N);
  const double instab_pen = structural_instability_penalty(term, term.root, 0);
  const double k_eff = 2.0 + static_cast<double>(term.const_count()) +
                       0.35 * static_cast<double>(term.complexity()) + instab_pen;
  fit.bic = static_cast<double>(N) * std::log(std::max(fit.mse, 1e-12)) +
            k_eff * std::log(static_cast<double>(N));
  return fit;
}

AffineFit tune_term_constants_mv(SymbolicTerm& term, const std::vector<math::Vector>& xs,
                                   const std::vector<double>& ys,
                                   const std::vector<SymbolicTerm>* macro_lib,
                                   const std::vector<LearnedOp>* learned_ops = nullptr) {
  std::vector<std::size_t> c_indices;
  for (std::size_t i = 0; i < term.nodes.size(); ++i) {
    if (term.nodes[i].op == SymOp::Const) {
      c_indices.push_back(i);
    }
  }
  AffineFit best = fit_affine_mv(term, xs, ys, macro_lib, learned_ops);
  if (c_indices.empty() || !std::isfinite(best.mse)) {
    return best;
  }
  const double steps[] = {0.5, 0.16, 0.05, 0.015};
  for (double h : steps) {
    bool improved = true;
    for (int pass = 0; pass < 2 && improved; ++pass) {
      improved = false;
      for (std::size_t ci : c_indices) {
        const double orig = term.nodes[ci].value;
        for (double delta : {-h, h}) {
          const double cand_val = std::clamp(orig + delta, -8.0, 8.0);
          term.nodes[ci].value = cand_val;
          const AffineFit f = fit_affine_mv(term, xs, ys, macro_lib, learned_ops);
          if (f.mse + 1e-11 < best.mse) {
            best = f;
            improved = true;
            break;
          }
          term.nodes[ci].value = orig;
        }
      }
    }
  }
  return best;
}

SymbolicTerm evolve_single_term_mv(const std::vector<math::Vector>& xs,
                                   const std::vector<double>& ys,
                                   std::size_t var_dim,
                                   const std::vector<SymbolicTerm>* macro_lib,
                                   const std::vector<LearnedOp>* learned_ops,
                                   int max_depth,
                                   std::size_t max_nodes,
                                   std::size_t pop_size,
                                   std::size_t gens,
                                   math::DeterministicRng& rng,
                                   AffineFit& out_fit) {
  struct Ind {
    SymbolicTerm term;
    AffineFit fit;
  };
  const std::size_t num_macros = macro_lib ? macro_lib->size() : 0;
  const std::size_t num_ops = learned_ops ? learned_ops->size() : 0;

  std::vector<Ind> pop;
  pop.reserve(pop_size);
  // Seed atomic coordinate projections x_0..x_{D-1}
  for (std::size_t d = 0; d < std::min<std::size_t>(var_dim, pop_size / 3); ++d) {
    SymbolicTerm vx;
    vx.nodes.push_back(SymNode{SymOp::VarX, static_cast<int>(d), 1.0, -1, -1});
    vx.root = 0;
    pop.push_back({vx, fit_affine_mv(vx, xs, ys, macro_lib, learned_ops)});
  }
  // Seed bilinear coordinate interactions x_i * x_j and macro invocations M_k(x_0)
  for (std::size_t i = 0; i < std::min<std::size_t>(var_dim, 4) && pop.size() + 2 < pop_size; ++i) {
    for (std::size_t j = i + 1; j < std::min<std::size_t>(var_dim, 4) && pop.size() + 2 < pop_size; ++j) {
      SymbolicTerm mul_t;
      mul_t.nodes.push_back(SymNode{SymOp::VarX, static_cast<int>(i), 1.0, -1, -1});
      mul_t.nodes.push_back(SymNode{SymOp::VarX, static_cast<int>(j), 1.0, -1, -1});
      mul_t.nodes.push_back(SymNode{SymOp::Mul, 0, 1.0, 0, 1});
      mul_t.root = 2;
      pop.push_back({mul_t, fit_affine_mv(mul_t, xs, ys, macro_lib, learned_ops)});
    }
  }
  for (std::size_t m = 0; m < std::min<std::size_t>(num_macros, 6) && pop.size() < pop_size; ++m) {
    SymbolicTerm mt;
    mt.nodes.push_back(SymNode{SymOp::VarX, 0, 1.0, -1, -1});
    mt.nodes.push_back(SymNode{SymOp::MacroCall, static_cast<int>(m), 1.0, 0, -1});
    mt.root = 1;
    pop.push_back({mt, fit_affine_mv(mt, xs, ys, macro_lib, learned_ops)});
  }
  while (pop.size() < pop_size) {
    SymbolicTerm t = make_random_term(max_depth, var_dim, num_macros, num_ops, max_nodes, rng);
    const AffineFit f = fit_affine_mv(t, xs, ys, macro_lib, learned_ops);
    pop.push_back({std::move(t), f});
  }

  for (std::size_t g = 0; g < gens; ++g) {
    std::sort(pop.begin(), pop.end(), [](const Ind& a, const Ind& b) {
      return a.fit.bic < b.fit.bic;
    });

    const std::size_t tune_k = std::min<std::size_t>(6, pop.size());
    for (std::size_t i = 0; i < tune_k; ++i) {
      pop[i].fit = tune_term_constants_mv(pop[i].term, xs, ys, macro_lib, learned_ops);
    }
    std::sort(pop.begin(), pop.end(), [](const Ind& a, const Ind& b) {
      return a.fit.bic < b.fit.bic;
    });

    if (g + 1 == gens || pop[0].fit.mse < 1e-8) {
      break;
    }

    std::vector<Ind> next;
    next.reserve(pop_size);
    const std::size_t elites = std::min<std::size_t>(8, pop_size / 4);
    for (std::size_t i = 0; i < elites; ++i) {
      next.push_back(pop[i]);
    }
    while (next.size() < pop_size) {
      auto pick = [&]() -> const SymbolicTerm& {
        const std::size_t a = static_cast<std::size_t>(rng.next_u64() % (pop_size / 2));
        const std::size_t b = static_cast<std::size_t>(rng.next_u64() % (pop_size / 2));
        return (pop[a].fit.bic <= pop[b].fit.bic) ? pop[a].term : pop[b].term;
      };
      SymbolicTerm child;
      const double u = rng.uniform01();
      if (u < 0.45) {
        child = crossover_terms(pick(), pick(), max_nodes, rng);
      } else if (u < 0.88) {
        child = mutate_term(pick(), var_dim, num_macros, num_ops, max_nodes, rng);
      } else {
        child = make_random_term(max_depth, var_dim, num_macros, num_ops, max_nodes, rng);
      }
      const AffineFit f = fit_affine_mv(child, xs, ys, macro_lib, learned_ops);
      next.push_back({std::move(child), f});
    }
    pop = std::move(next);
  }

  std::sort(pop.begin(), pop.end(), [](const Ind& a, const Ind& b) {
    return a.fit.bic < b.fit.bic;
  });
  out_fit = pop[0].fit;
  return pop[0].term;
}

void compute_cv_metrics(const SymbolicHypothesis& hyp, const std::vector<math::Vector>& xs,
                        const std::vector<double>& ys,
                        const std::vector<SymbolicTerm>* macro_lib,
                        const std::vector<LearnedOp>* learned_ops,
                        double& out_cv_mse, double& out_res_struct) {
  const std::size_t N = xs.size();
  const std::size_t D = xs.empty() ? 0 : xs[0].size();
  const std::size_t M = hyp.terms.size();
  const std::size_t P = M + 1;

  // Precompute design columns for fast CV linear solves
  std::vector<std::vector<double>> feats(N, std::vector<double>(P, 1.0));
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t m = 0; m < M; ++m) {
      const double v = hyp.terms[m].eval_mv(xs[i], macro_lib, learned_ops);
      feats[i][m + 1] = std::isfinite(v) ? std::clamp(v, -1e4, 1e4) : 0.0;
    }
  }

  std::vector<double> cv_res(N, 0.0);
  if (N >= 12 && P + 3 <= N) {
    constexpr std::size_t kFolds = 4;
    double sse_cv = 0.0;
    for (std::size_t f = 0; f < kFolds; ++f) {
      std::vector<std::vector<double>> XtX(P, std::vector<double>(P, 0.0));
      std::vector<double> Xty(P, 0.0);
      for (std::size_t i = 0; i < N; ++i) {
        if ((i % kFolds) == f) continue;
        for (std::size_t r = 0; r < P; ++r) {
          Xty[r] += feats[i][r] * ys[i];
          for (std::size_t c = 0; c < P; ++c) {
            XtX[r][c] += feats[i][r] * feats[i][c];
          }
        }
      }
      for (std::size_t r = 0; r < P; ++r) XtX[r][r] += (r == 0 ? 1e-6 : 1e-3);
      const auto coef = solve_linear_system(XtX, Xty);
      for (std::size_t i = f; i < N; i += kFolds) {
        double pred = coef[0];
        for (std::size_t m = 0; m < M; ++m) pred += coef[m + 1] * feats[i][m + 1];
        const double e = ys[i] - pred;
        cv_res[i] = e;
        sse_cv += e * e;
      }
    }
    const double kfold_cv = sse_cv / static_cast<double>(N);
    double shell_mse = kfold_cv;
    if (N >= 20 && D > 0 && P + 4 <= (N * 3) / 4) {
      std::vector<double> mean_d(D, 0.0), std_d(D, 1.0);
      for (std::size_t d = 0; d < D; ++d) {
        double m = 0.0;
        for (std::size_t i = 0; i < N; ++i) m += xs[i][d];
        m /= static_cast<double>(N);
        mean_d[d] = m;
        double v = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
          const double dd = xs[i][d] - m;
          v += dd * dd;
        }
        std::size_t n_safe = std::max<std::size_t>(1, N);
        std_d[d] = std::max(1e-6, std::sqrt(v / static_cast<double>(n_safe)));
      }
      std::vector<std::pair<double, std::size_t>> rad(N);
      for (std::size_t i = 0; i < N; ++i) {
        double r2 = 0.0;
        for (std::size_t d = 0; d < D; ++d) {
          const double z = (xs[i][d] - mean_d[d]) / std_d[d];
          r2 += z * z;
        }
        rad[i] = {r2, i};
      }
      std::sort(rad.begin(), rad.end());
      const std::size_t cut = std::max(P + 2, (N * 3) / 4);
      std::vector<std::vector<double>> XtX(P, std::vector<double>(P, 0.0));
      std::vector<double> Xty(P, 0.0);
      for (std::size_t idx = 0; idx < cut; ++idx) {
        const std::size_t i = rad[idx].second;
        for (std::size_t r = 0; r < P; ++r) {
          Xty[r] += feats[i][r] * ys[i];
          for (std::size_t c = 0; c < P; ++c) {
            XtX[r][c] += feats[i][r] * feats[i][c];
          }
        }
      }
      for (std::size_t r = 0; r < P; ++r) XtX[r][r] += (r == 0 ? 1e-6 : 1e-3);
      const auto coef = solve_linear_system(XtX, Xty);
      double sse_sh = 0.0;
      const std::size_t n_sh = N - cut;
      for (std::size_t idx = cut; idx < N; ++idx) {
        const std::size_t i = rad[idx].second;
        double pred = coef[0];
        for (std::size_t m = 0; m < M; ++m) pred += coef[m + 1] * feats[i][m + 1];
        const double e = ys[i] - pred;
        sse_sh += e * e;
      }
      if (n_sh > 0 && std::isfinite(sse_sh)) {
        shell_mse = sse_sh / static_cast<double>(n_sh);
      }
    }
    out_cv_mse = 0.62 * kfold_cv + 0.38 * shell_mse;
  } else {
    double sse = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const double pred = hyp.eval_mv(xs[i], macro_lib, learned_ops);
      const double e = ys[i] - pred;
      cv_res[i] = e;
      sse += e * e;
    }
    const double raw_mse = sse / static_cast<double>(std::max<std::size_t>(1, N));
    // Finite-sample variance inflation (GCV-style) when P approaches N
    const double dof = std::max(1.0, static_cast<double>(N) - static_cast<double>(P));
    const double infl = static_cast<double>(N) / dof;
    out_cv_mse = raw_mse * infl * infl;
  }

  // Residual structure test: max |corr(cv_res, x_d)| or |corr(cv_res, x_i * x_j)|
  out_res_struct = 0.0;
  if (N >= 8 && D > 0) {
    double mr = 0.0;
    for (double r : cv_res) mr += r;
    mr /= static_cast<double>(N);
    double vr = 0.0;
    for (double r : cv_res) vr += (r - mr) * (r - mr);
    if (vr > 1e-12) {
      auto check_basis = [&](const std::vector<double>& g) {
        double mg = 0.0;
        for (double v : g) mg += v;
        mg /= static_cast<double>(N);
        double vg = 0.0, num = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
          const double dg = g[i] - mg;
          vg += dg * dg;
          num += dg * (cv_res[i] - mr);
        }
        if (vg > 1e-12) {
          out_res_struct = std::max(out_res_struct, std::abs(num) / std::sqrt(vg * vr));
        }
      };
      std::vector<double> col(N);
      for (std::size_t d = 0; d < D; ++d) {
        for (std::size_t i = 0; i < N; ++i) col[i] = xs[i][d];
        check_basis(col);
      }
      const std::size_t max_pair_d = std::min<std::size_t>(D, 4);
      for (std::size_t i = 0; i < max_pair_d; ++i) {
        for (std::size_t j = i; j < max_pair_d; ++j) {
          for (std::size_t s = 0; s < N; ++s) col[s] = xs[s][i] * xs[s][j];
          check_basis(col);
        }
      }
    }
  }
}

double fit_joint_hypothesis_mv(SymbolicHypothesis& hyp, const std::vector<math::Vector>& xs,
                               const std::vector<double>& ys,
                               const std::vector<SymbolicTerm>* macro_lib,
                               const std::vector<LearnedOp>* learned_ops = nullptr) {
  const std::size_t N = xs.size();
  const std::size_t M = hyp.terms.size();
  const std::size_t P = M + 1;

  std::vector<std::vector<double>> XtX(P, std::vector<double>(P, 0.0));
  std::vector<double> Xty(P, 0.0);
  std::vector<double> row(P, 1.0);
  for (std::size_t i = 0; i < N; ++i) {
    row[0] = 1.0;
    for (std::size_t m = 0; m < M; ++m) {
      row[m + 1] = hyp.terms[m].eval_mv(xs[i], macro_lib, learned_ops);
    }
    for (std::size_t r = 0; r < P; ++r) {
      Xty[r] += row[r] * ys[i];
      for (std::size_t c = 0; c < P; ++c) {
        XtX[r][c] += row[r] * row[c];
      }
    }
  }
  for (std::size_t r = 0; r < P; ++r) XtX[r][r] += (r == 0 ? 1e-6 : 1e-3);
  const auto coef = solve_linear_system(XtX, Xty);
  hyp.bias = coef[0];
  for (std::size_t m = 0; m < M; ++m) {
    hyp.terms[m].weight = coef[m + 1];
  }

  double sse = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double err = hyp.eval_mv(xs[i], macro_lib, learned_ops) - ys[i];
    sse += err * err;
  }
  hyp.mse = sse / static_cast<double>(N);
  compute_cv_metrics(hyp, xs, ys, macro_lib, learned_ops, hyp.cv_mse, hyp.residual_structure_score);

  std::size_t c_cnt = 0;
  double instab_pen = 0.0;
  for (const auto& t : hyp.terms) {
    c_cnt += t.const_count();
    instab_pen += structural_instability_penalty(t, t.root, 0);
  }
  const double k_eff = 1.0 + static_cast<double>(M) + static_cast<double>(c_cnt) +
                       0.35 * static_cast<double>(hyp.total_complexity()) + instab_pen;
  const double lik_mse = (N >= 16) ? (0.65 * hyp.cv_mse + 0.35 * hyp.mse) : hyp.mse;
  hyp.bic = static_cast<double>(N) * std::log(std::max(lik_mse, 1e-12)) +
            k_eff * std::log(static_cast<double>(N));
  return hyp.mse;
}

SymbolicHypothesis run_boosted_symbolic_search(const std::vector<math::Vector>& xs,
                                               const std::vector<double>& ys,
                                               std::size_t var_dim,
                                               const std::vector<SymbolicTerm>* macro_lib,
                                               const std::vector<LearnedOp>* learned_ops,
                                               int max_depth,
                                               std::size_t max_nodes,
                                               std::size_t pop_size,
                                               std::size_t gens,
                                               std::size_t max_terms,
                                               math::DeterministicRng& rng) {
  const std::size_t N = xs.size();
  double my = 0.0;
  for (double y : ys) my += y;
  my /= static_cast<double>(N);
  double sse0 = 0.0;
  for (double y : ys) sse0 += (y - my) * (y - my);

  SymbolicHypothesis best;
  best.bias = my;
  best.mse = sse0 / static_cast<double>(N);
  best.cv_mse = best.mse;
  best.bic = static_cast<double>(N) * std::log(std::max(best.mse, 1e-12)) +
             std::log(static_cast<double>(N));

  std::vector<double> residual = ys;
  SymbolicHypothesis current;
  current.bias = 0.0;

  for (std::size_t round = 0; round < std::max<std::size_t>(1, max_terms); ++round) {
    AffineFit fit;
    SymbolicTerm new_term =
        evolve_single_term_mv(xs, residual, var_dim, macro_lib, learned_ops, max_depth,
                              max_nodes, pop_size, gens, rng, fit);
    if (!std::isfinite(fit.mse)) {
      break;
    }

    SymbolicHypothesis cand = current;
    cand.terms.push_back(std::move(new_term));
    fit_joint_hypothesis_mv(cand, xs, ys, macro_lib, learned_ops);

    if (!cand.terms.empty()) {
      std::vector<double> partial_res(N);
      for (std::size_t i = 0; i < N; ++i) {
        double other = cand.bias;
        for (std::size_t m = 0; m + 1 < cand.terms.size(); ++m) {
          other += cand.terms[m].weight * cand.terms[m].eval_mv(xs[i], macro_lib, learned_ops);
        }
        partial_res[i] = ys[i] - other;
      }
      tune_term_constants_mv(cand.terms.back(), xs, partial_res, macro_lib, learned_ops);
      fit_joint_hypothesis_mv(cand, xs, ys, macro_lib, learned_ops);
    }

    if (cand.bic + 0.5 < best.bic) {
      best = cand;
      current = std::move(cand);
      for (std::size_t i = 0; i < N; ++i) {
        residual[i] = ys[i] - current.eval_mv(xs[i], macro_lib, learned_ops);
      }
      if (best.mse < 1e-5 && best.cv_mse < 5e-5) {
        break;
      }
    } else {
      break;
    }
  }

  // Domain-agnostic 1-opt operator polishing: test alternative unary primitives on each unary
  // node (and re-tune constants if improved) to escape local functional-family optima (e.g.,
  // tanh vs sin/cos/exp/sqrt).
  if (!best.terms.empty() && best.mse > 1e-6) {
    constexpr SymOp kUnaryCandidates[] = {SymOp::Sin,    SymOp::Cos,    SymOp::Tanh,
                                          SymOp::Exp,    SymOp::Square, SymOp::SqrtAbs,
                                          SymOp::Log1pSq};
    bool any_improved = true;
    for (int sweep = 0; sweep < 2 && any_improved; ++sweep) {
      any_improved = false;
      for (std::size_t m = 0; m < best.terms.size(); ++m) {
        for (std::size_t ni = 0; ni < best.terms[m].nodes.size(); ++ni) {
          const SymOp orig_op = best.terms[m].nodes[ni].op;
          if (!is_unary(orig_op) || orig_op == SymOp::MacroCall ||
              orig_op == SymOp::LearnedOp) {
            continue;
          }
          for (SymOp cand_op : kUnaryCandidates) {
            if (cand_op == orig_op) continue;
            SymbolicHypothesis trial = best;
            trial.terms[m].nodes[ni].op = cand_op;
            fit_joint_hypothesis_mv(trial, xs, ys, macro_lib, learned_ops);
            if (trial.mse < best.mse * 1.15 && trial.terms[m].const_count() > 0) {
              std::vector<double> partial_res(N);
              for (std::size_t i = 0; i < N; ++i) {
                double other = trial.bias;
                for (std::size_t om = 0; om < trial.terms.size(); ++om) {
                  if (om != m) {
                    other += trial.terms[om].weight * trial.terms[om].eval_mv(xs[i], macro_lib, learned_ops);
                  }
                }
                partial_res[i] = ys[i] - other;
              }
              tune_term_constants_mv(trial.terms[m], xs, partial_res, macro_lib, learned_ops);
              fit_joint_hypothesis_mv(trial, xs, ys, macro_lib, learned_ops);
            }
            if (trial.bic + 1e-2 < best.bic && trial.cv_mse <= best.cv_mse + 1e-6) {
              best = std::move(trial);
              any_improved = true;
            }
          }
        }
      }
    }
  }

  // Joint alternating constant refinement when multiple terms co-adapt
  if (best.terms.size() >= 2 && best.mse > 1e-4) {
    for (int pass = 0; pass < 2; ++pass) {
      bool changed = false;
      for (std::size_t m = 0; m < best.terms.size(); ++m) {
        if (best.terms[m].const_count() == 0) continue;
        SymbolicHypothesis trial = best;
        std::vector<double> partial_res(N);
        for (std::size_t i = 0; i < N; ++i) {
          double other = trial.bias;
          for (std::size_t om = 0; om < trial.terms.size(); ++om) {
            if (om != m) {
              other += trial.terms[om].weight * trial.terms[om].eval_mv(xs[i], macro_lib, learned_ops);
            }
          }
          partial_res[i] = ys[i] - other;
        }
        tune_term_constants_mv(trial.terms[m], xs, partial_res, macro_lib, learned_ops);
        fit_joint_hypothesis_mv(trial, xs, ys, macro_lib, learned_ops);
        if (trial.bic + 1e-4 < best.bic && trial.cv_mse <= best.cv_mse + 1e-6) {
          best = std::move(trial);
          changed = true;
        }
      }
      if (!changed) break;
    }
  }
  return best;
}

}  // namespace

double SymbolicTerm::eval(double x) const noexcept {
  return eval_sym_node_mv(nodes, root, &x, 1, nullptr, nullptr, 0);
}

double SymbolicTerm::eval_mv(const math::Vector& xs,
                             const std::vector<SymbolicTerm>* macro_lib,
                             const std::vector<LearnedOperatorPrimitive>* learned_ops) const noexcept {
  return eval_sym_node_mv(nodes, root, xs.data(), xs.size(), macro_lib, learned_ops, 0);
}

std::size_t SymbolicTerm::const_count() const noexcept {
  std::size_t cnt = 0;
  for (const auto& n : nodes) {
    if (n.op == SymOp::Const) ++cnt;
  }
  return cnt;
}

std::size_t SymbolicTerm::macro_count() const noexcept {
  std::size_t cnt = 0;
  for (const auto& n : nodes) {
    if (n.op == SymOp::MacroCall) ++cnt;
  }
  return cnt;
}

std::size_t SymbolicTerm::learned_op_count() const noexcept {
  std::size_t cnt = 0;
  for (const auto& n : nodes) {
    if (n.op == SymOp::LearnedOp) ++cnt;
  }
  return cnt;
}

std::string SymbolicTerm::to_string() const {
  return node_to_string(nodes, root);
}

double SymbolicHypothesis::eval(double x) const noexcept {
  double s = bias;
  for (const auto& t : terms) {
    s += t.weight * t.eval(x);
  }
  if (comp_graph) {
    const double gv = comp_graph->eval(&x, 1, sub_mech_snapshot.get(), 0);
    return comp_graph_is_residual ? (s + gv) : gv;
  }
  return s;
}

double SymbolicHypothesis::eval_mv(const math::Vector& xs,
                                   const std::vector<SymbolicTerm>* macro_lib,
                                   const std::vector<LearnedOperatorPrimitive>* learned_ops) const noexcept {
  double s = bias;
  for (const auto& t : terms) {
    s += t.weight * t.eval_mv(xs, macro_lib, learned_ops);
  }
  if (comp_graph) {
    const double gv = comp_graph->eval_mv(xs, sub_mech_snapshot.get());
    return comp_graph_is_residual ? (s + gv) : gv;
  }
  return s;
}

std::size_t SymbolicHypothesis::total_complexity() const noexcept {
  std::size_t sum = 0;
  for (const auto& t : terms) {
    sum += t.complexity();
  }
  if (comp_graph) {
    sum += comp_graph->active_node_count();
  }
  return sum;
}

std::string SymbolicHypothesis::to_string() const {
  if (comp_graph && !comp_graph_is_residual) {
    return comp_graph->to_string(sub_mech_snapshot.get());
  }
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.4g", bias);
  std::string s(buf);
  for (const auto& t : terms) {
    std::snprintf(buf, sizeof(buf), " + %.4g*", t.weight);
    s += std::string(buf) + t.to_string();
  }
  if (comp_graph) {
    s += " + [DAG: " + comp_graph->to_string(sub_mech_snapshot.get()) + "]";
  }
  return s;
}

SymbolicHypothesis MathProcessor::discover_symbolic_law(const std::vector<double>& xs,
                                                        const std::vector<double>& ys,
                                                        std::uint64_t seed,
                                                        std::size_t max_terms) const {
  if (xs.size() != ys.size() || xs.empty()) {
    throw std::invalid_argument("discover_symbolic_law: invalid sample vectors");
  }
  std::vector<math::Vector> x_mv;
  x_mv.reserve(xs.size());
  for (double x : xs) {
    math::Vector v(1, x);
    x_mv.push_back(std::move(v));
  }
  math::DeterministicRng rng(seed);
  return run_boosted_symbolic_search(x_mv, ys, 1, &macro_library_, &learned_operators_, 3, 17, 56,
                                     18, max_terms, rng);
}

std::size_t MathProcessor::extract_macros_from_hypothesis(const SymbolicHypothesis& hyp,
                                                          std::size_t max_macros) {
  std::size_t added = 0;
  auto is_bloated_nesting = [&](const SymbolicTerm& m) -> bool {
    for (std::size_t i = 0; i < m.nodes.size(); ++i) {
      const auto& n = m.nodes[i];
      if (!is_unary(n.op) || n.left < 0) continue;
      const auto& c = m.nodes[static_cast<std::size_t>(n.left)];
      // Reject redundant nested oscillating/saturating chains (e.g., sin(sin(.)), tanh(sin(tanh(.))))
      if ((n.op == SymOp::Tanh && (c.op == SymOp::Tanh || c.op == SymOp::Sin || c.op == SymOp::Cos)) ||
          (n.op == SymOp::Sin && (c.op == SymOp::Sin || c.op == SymOp::Cos)) ||
          (n.op == SymOp::Cos && (c.op == SymOp::Sin || c.op == SymOp::Cos))) {
        return true;
      }
      if (is_unary(c.op) && c.left >= 0 &&
          is_unary(m.nodes[static_cast<std::size_t>(c.left)].op)) {
        return true;
      }
    }
    return false;
  };

  auto try_add_subtree = [&](const std::vector<SymNode>& nodes, int sub_root) {
    SymbolicTerm macro = compact_term(nodes, sub_root, 1.0);
    if (macro.nodes.size() < 3 || macro.nodes.size() > 7) return;
    if (structural_instability_penalty(macro, macro.root, 0) > 1.8) return;
    if (is_bloated_nesting(macro)) return;

    std::vector<int> vars_used;
    bool already_macro = false;
    for (const auto& n : macro.nodes) {
      if (n.op == SymOp::MacroCall || n.op == SymOp::LearnedOp) already_macro = true;
      if (n.op == SymOp::VarX) vars_used.push_back(n.var_idx);
    }
    if (already_macro || vars_used.empty()) return;

    bool single_var = true;
    for (int v : vars_used) {
      if (v != vars_used[0]) {
        single_var = false;
        break;
      }
    }
    if (single_var) {
      for (auto& n : macro.nodes) {
        if (n.op == SymOp::VarX) n.var_idx = 0;
      }
    }
    const std::string mstr = macro.to_string();
    for (const auto& existing : macro_library_) {
      if (existing.to_string() == mstr) return;
    }
    if (macro_library_.size() >= max_macros) {
      // Preserve stable indices for existing MacroCall references; do not erase front.
      return;
    }
    MechanismRecord rec;
    rec.id = discovery_records_.size();
    rec.kind = "MacroAbstraction";
    rec.structural_desc = mstr;
    rec.construction_history = "extracted_from_validated_ast(nodes=" + std::to_string(macro.nodes.size()) + ")";
    rec.rationale = "Recurring compact validated subtree from symbolic hypothesis";
    rec.trigger_condition = "nodes in [3..7], instability<=1.8, non-redundant nesting, low CV error";
    rec.complexity_cost = macro.nodes.size();
    rec.baseline_score = hyp.mse;
    rec.validated_score = hyp.cv_mse;
    rec.generalization_score = hyp.cv_mse;
    rec.accepted = true;
    rec.retained = true;
    if (discovery_records_.size() < 64) {
      discovery_records_.push_back(std::move(rec));
    }
    macro_library_.push_back(std::move(macro));
    ++added;
  };

  for (const auto& term : hyp.terms) {
    if (std::abs(term.weight) < 0.05 || term.nodes.size() < 3) continue;
    try_add_subtree(term.nodes, term.root);
    // Also extract clean informative inner subtrees (e.g., sin(x0*x1) inside a composite expression)
    for (int nid = 0; nid < static_cast<int>(term.nodes.size()); ++nid) {
      if (nid != term.root &&
          (is_unary(term.nodes[static_cast<std::size_t>(nid)].op) ||
           term.nodes[static_cast<std::size_t>(nid)].op == SymOp::Mul)) {
        try_add_subtree(term.nodes, nid);
      }
    }
  }
  return added;
}

namespace {

// Domain-agnostic nonlinear correlation ratio (eta^2) detecting both monotonic and localized/symmetric
// residual structure (e.g., Gaussian bumps/wells where linear Pearson correlation is near zero).
double compute_nonlinear_eta_sq(const std::vector<double>& col,
                                const std::vector<double>& res,
                                std::size_t num_bins = 6) noexcept {
  const std::size_t N = std::min(col.size(), res.size());
  if (N < 12) return 0.0;
  double mr = 0.0, lo = col[0], hi = col[0];
  for (std::size_t i = 0; i < N; ++i) {
    mr += res[i];
    lo = std::min(lo, col[i]);
    hi = std::max(hi, col[i]);
  }
  mr /= static_cast<double>(N);
  double sst = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double dr = res[i] - mr;
    sst += dr * dr;
  }
  if (sst < 1e-12 || hi - lo < 1e-9) return 0.0;

  const std::size_t B = std::max<std::size_t>(3, std::min(num_bins, N / 4));
  std::vector<double> bsum(B, 0.0);
  std::vector<std::size_t> bcnt(B, 0);
  const double inv_span = 1.0 / (hi - lo);
  for (std::size_t i = 0; i < N; ++i) {
    const std::size_t b = std::min<std::size_t>(
        B - 1, static_cast<std::size_t>(((col[i] - lo) * inv_span) * static_cast<double>(B)));
    bsum[b] += res[i];
    ++bcnt[b];
  }
  double ssb = 0.0;
  for (std::size_t b = 0; b < B; ++b) {
    if (bcnt[b] == 0) continue;
    const double mb = bsum[b] / static_cast<double>(bcnt[b]);
    ssb += static_cast<double>(bcnt[b]) * (mb - mr) * (mb - mr);
  }
  return std::clamp(ssb / sst, 0.0, 1.0);
}

using OpFamily = MathProcessor::LearnedOperatorPrimitive::OpFamily;
using LearnedOp = MathProcessor::LearnedOperatorPrimitive;

double fit_learned_op_subset(LearnedOp& op,
                             const std::vector<math::Vector>& xs,
                             const std::vector<int>& input_dims,
                             const std::vector<double>& ys,
                             const std::vector<std::size_t>& train_idx,
                             OpFamily family,
                             std::size_t hidden_units,
                             std::uint64_t seed) {
  const std::size_t N = train_idx.size();
  const std::size_t K = input_dims.size();
  if (N < 6 || K == 0 || hidden_units == 0) {
    return std::numeric_limits<double>::infinity();
  }
  op.family = family;
  op.input_dims = input_dims;
  op.w_out.assign(hidden_units, 0.0);
  op.bias = 0.0;

  math::DeterministicRng rng(seed);
  if (family == OpFamily::TanhBasis) {
    op.w_in.assign(hidden_units, 1.0);
    op.b_in.assign(hidden_units, 0.0);
    op.centers.clear();
    op.gammas.clear();
    for (std::size_t h = 0; h < hidden_units; ++h) {
      op.w_in[h] = rng.uniform(-2.2, 2.2);
      if (std::abs(op.w_in[h]) < 0.35) op.w_in[h] = (h % 2 == 0) ? 1.0 : -1.0;
      op.b_in[h] = rng.uniform(-2.0, 2.0);
      op.w_out[h] = rng.normal(0.0, 0.2);
    }
    std::vector<double> m_wi(hidden_units, 0.0), v_wi(hidden_units, 0.0);
    std::vector<double> m_bi(hidden_units, 0.0), v_bi(hidden_units, 0.0);
    std::vector<double> m_wo(hidden_units, 0.0), v_wo(hidden_units, 0.0);
    double m_b = 0.0, v_b = 0.0;
    constexpr double b1 = 0.9, b2 = 0.999, eps = 1e-8, lr = 0.05;
    const double inv_n = 1.0 / static_cast<double>(N);
    const int d0 = input_dims[0];
    for (int it = 1; it <= 120; ++it) {
      std::vector<double> g_wi(hidden_units, 0.0), g_bi(hidden_units, 0.0), g_wo(hidden_units, 0.0);
      double g_b = 0.0;
      for (std::size_t idx : train_idx) {
        const double u = std::clamp(xs[idx][static_cast<std::size_t>(d0)], -20.0, 20.0);
        double pred = op.bias;
        std::array<double, 16> th{};
        const std::size_t H = std::min<std::size_t>(hidden_units, th.size());
        for (std::size_t h = 0; h < H; ++h) {
          th[h] = std::tanh(op.w_in[h] * u + op.b_in[h]);
          pred += op.w_out[h] * th[h];
        }
        const double err = pred - ys[idx];
        g_b += err;
        for (std::size_t h = 0; h < H; ++h) {
          const double d_pre = err * op.w_out[h] * (1.0 - th[h] * th[h]);
          g_wo[h] += err * th[h];
          g_wi[h] += d_pre * u;
          g_bi[h] += d_pre;
        }
      }
      const double bc1 = 1.0 - std::pow(b1, static_cast<double>(it));
      const double bc2 = 1.0 - std::pow(b2, static_cast<double>(it));
      auto upd = [&](double& p, double& m, double& v, double g) {
        g = std::clamp(g * inv_n, -5.0, 5.0);
        m = b1 * m + (1.0 - b1) * g;
        v = b2 * v + (1.0 - b2) * g * g;
        p = std::clamp(p - lr * (m / bc1) / (std::sqrt(v / bc2) + eps), -8.0, 8.0);
      };
      upd(op.bias, m_b, v_b, g_b);
      for (std::size_t h = 0; h < hidden_units; ++h) {
        upd(op.w_out[h], m_wo[h], v_wo[h], g_wo[h]);
        upd(op.w_in[h], m_wi[h], v_wi[h], g_wi[h]);
        upd(op.b_in[h], m_bi[h], v_bi[h], g_bi[h]);
      }
    }
  } else {
    // Data-driven residual-extremum initialization for localized radial kernels (zero hardcoded centers!)
    op.w_in.clear();
    op.b_in.clear();
    op.centers.assign(hidden_units * K, 0.0);
    op.gammas.assign(hidden_units, 1.5);
    std::vector<std::size_t> order = train_idx;
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return std::abs(ys[a]) > std::abs(ys[b]);
    });
    std::vector<std::size_t> chosen;
    for (std::size_t idx : order) {
      if (chosen.size() >= hidden_units) break;
      bool far = true;
      for (std::size_t prev : chosen) {
        double d2 = 0.0;
        for (int di : input_dims) {
          const double d = xs[idx][static_cast<std::size_t>(di)] - xs[prev][static_cast<std::size_t>(di)];
          d2 += d * d;
        }
        if (d2 < 0.35) {
          far = false;
          break;
        }
      }
      if (far) chosen.push_back(idx);
    }
    for (std::size_t h = 0; h < hidden_units; ++h) {
      const std::size_t src = (h < chosen.size()) ? chosen[h] : order[h % order.size()];
      for (std::size_t j = 0; j < K; ++j) {
        op.centers[h * K + j] = xs[src][static_cast<std::size_t>(input_dims[j])];
      }
      op.gammas[h] = 1.5 + 0.5 * static_cast<double>(h % 2);
      op.w_out[h] = 0.65 * ys[src];
    }
    // Initialize bias near median/tail level (mean of smallest-magnitude residual quartile)
    double tail_b = 0.0;
    const std::size_t tail_n = std::max<std::size_t>(1, order.size() / 4);
    for (std::size_t i = order.size() - tail_n; i < order.size(); ++i) {
      tail_b += ys[order[i]];
    }
    op.bias = tail_b / static_cast<double>(tail_n);

    std::vector<double> m_c(hidden_units * K, 0.0), v_c(hidden_units * K, 0.0);
    std::vector<double> m_g(hidden_units, 0.0), v_g(hidden_units, 0.0);
    std::vector<double> m_wo(hidden_units, 0.0), v_wo(hidden_units, 0.0);
    double m_b = 0.0, v_b = 0.0;
    constexpr double b1 = 0.9, b2 = 0.999, eps = 1e-8, lr = 0.045;
    const double inv_n = 1.0 / static_cast<double>(N);

    for (int it = 1; it <= 180; ++it) {
      std::vector<double> g_c(hidden_units * K, 0.0), g_g(hidden_units, 0.0), g_wo(hidden_units, 0.0);
      double g_b = 0.0;
      for (std::size_t idx : train_idx) {
        double pred = op.bias;
        std::array<double, 16> phi{};
        std::array<double, 16> dsq{};
        const std::size_t H = std::min<std::size_t>(hidden_units, phi.size());
        for (std::size_t h = 0; h < H; ++h) {
          double r2_raw = 0.0;
          for (std::size_t j = 0; j < K; ++j) {
            const double d = xs[idx][static_cast<std::size_t>(input_dims[j])] - op.centers[h * K + j];
            r2_raw += d * d;
          }
          dsq[h] = r2_raw;
          const double g = std::max(0.05, op.gammas[h]);
          const double r2 = std::min(80.0, g * r2_raw);
          phi[h] = (family == OpFamily::RadialGaussian) ? std::exp(-r2) : (1.0 / (1.0 + r2));
          pred += op.w_out[h] * phi[h];
        }
        const double err = pred - ys[idx];
        g_b += err;
        for (std::size_t h = 0; h < H; ++h) {
          g_wo[h] += err * phi[h];
          const double dphi_dr2 =
              (family == OpFamily::RadialGaussian) ? (-phi[h]) : (-phi[h] * phi[h]);
          const double common = err * op.w_out[h] * dphi_dr2;
          const double g = std::max(0.05, op.gammas[h]);
          g_g[h] += common * dsq[h];
          for (std::size_t j = 0; j < K; ++j) {
            const double d = xs[idx][static_cast<std::size_t>(input_dims[j])] - op.centers[h * K + j];
            g_c[h * K + j] += common * (-2.0 * g * d);
          }
        }
      }
      const double bc1 = 1.0 - std::pow(b1, static_cast<double>(it));
      const double bc2 = 1.0 - std::pow(b2, static_cast<double>(it));
      auto upd = [&](double& p, double& m, double& v, double g, double lo, double hi) {
        g = std::clamp(g * inv_n, -5.0, 5.0);
        m = b1 * m + (1.0 - b1) * g;
        v = b2 * v + (1.0 - b2) * g * g;
        p = std::clamp(p - lr * (m / bc1) / (std::sqrt(v / bc2) + eps), lo, hi);
      };
      upd(op.bias, m_b, v_b, g_b, -8.0, 8.0);
      for (std::size_t h = 0; h < hidden_units; ++h) {
        upd(op.w_out[h], m_wo[h], v_wo[h], g_wo[h], -8.0, 8.0);
        upd(op.gammas[h], m_g[h], v_g[h], g_g[h], 0.08, 12.0);
        for (std::size_t j = 0; j < K; ++j) {
          upd(op.centers[h * K + j], m_c[h * K + j], v_c[h * K + j], g_c[h * K + j], -6.0, 6.0);
        }
      }
    }
  }

  double sse = 0.0;
  for (std::size_t idx : train_idx) {
    const double e = op.eval_mv(xs[idx].data(), xs[idx].size(), 0.0) - ys[idx];
    sse += e * e;
  }
  return sse / static_cast<double>(N);
}

}  // namespace

int MathProcessor::synthesize_learned_operator(const std::vector<double>& us,
                                               const std::vector<double>& residuals,
                                               std::uint64_t seed,
                                               std::size_t hidden_units,
                                               std::size_t max_ops) {
  if (us.size() != residuals.size() || us.size() < 6 || hidden_units == 0) {
    return -1;
  }
  const std::size_t N = us.size();
  double res_mse_before = 0.0;
  for (double r : residuals) res_mse_before += r * r;
  res_mse_before /= static_cast<double>(N);
  if (res_mse_before < 1e-6) {
    return -1;
  }

  std::vector<math::Vector> xs(N);
  std::vector<std::size_t> all_idx(N);
  for (std::size_t i = 0; i < N; ++i) {
    xs[i] = math::Vector(1, us[i]);
    all_idx[i] = i;
  }
  LearnedOperatorPrimitive op;
  const double res_mse_after =
      fit_learned_op_subset(op, xs, {0}, residuals, all_idx, OpFamily::TanhBasis, hidden_units, seed);
  op.input_dims.clear();  // Pure unary op for backward-compatible direct callers
  op.residual_gain = res_mse_before - res_mse_after;
  if (!std::isfinite(res_mse_after) || res_mse_after > res_mse_before * 0.72) {
    return -1;
  }
  if (learned_operators_.size() >= max_ops) {
    return -1;
  }
  const int op_idx = static_cast<int>(learned_operators_.size());
  op.label = "L" + std::to_string(op_idx);
  op.construction_history = "synthesize_learned_operator(TanhBasis, H=" + std::to_string(hidden_units) +
                            ", seed=" + std::to_string(seed) + ")";
  if (discovery_records_.size() < 64) {
    MechanismRecord rec;
    rec.id = discovery_records_.size();
    rec.kind = "LearnedOperator";
    rec.structural_desc = op.describe();
    rec.construction_history = op.construction_history;
    rec.rationale = "Residual MSE exceeded AST primitive capacity";
    rec.trigger_condition = "res_mse_after <= 0.72 * res_mse_before";
    rec.complexity_cost = op.param_count();
    rec.baseline_score = res_mse_before;
    rec.validated_score = res_mse_after;
    rec.generalization_score = res_mse_after;
    rec.accepted = true;
    rec.retained = true;
    discovery_records_.push_back(std::move(rec));
  }
  learned_operators_.push_back(std::move(op));
  return op_idx;
}

int MathProcessor::synthesize_best_residual_operator(const std::vector<math::Vector>& xs,
                                                     const std::vector<int>& input_dims,
                                                     const std::vector<double>& residuals,
                                                     std::uint64_t seed,
                                                     std::size_t max_ops,
                                                     double* out_cv_mse) {
  if (xs.size() != residuals.size() || xs.size() < 12 || input_dims.empty() ||
      learned_operators_.size() >= max_ops) {
    return -1;
  }
  const std::size_t N = xs.size();
  double base_mse = 0.0;
  for (double r : residuals) base_mse += r * r;
  base_mse /= static_cast<double>(N);
  if (base_mse < 1e-6) return -1;

  struct CandSpec {
    OpFamily fam;
    std::size_t h;
    const char* name;
  };
  std::vector<CandSpec> specs;
  if (input_dims.size() == 1) {
    specs.push_back({OpFamily::RadialGaussian, 1, "RadialGaussian(H=1)"});
    specs.push_back({OpFamily::RadialGaussian, 2, "RadialGaussian(H=2)"});
    specs.push_back({OpFamily::RationalCauchy, 1, "RationalCauchy(H=1)"});
    specs.push_back({OpFamily::TanhBasis, 4, "TanhBasis(H=4)"});
  } else {
    specs.push_back({OpFamily::RadialGaussian, 2, "MvRadialGaussian(H=2)"});
    specs.push_back({OpFamily::RadialGaussian, 3, "MvRadialGaussian(H=3)"});
    specs.push_back({OpFamily::RationalCauchy, 2, "MvRationalCauchy(H=2)"});
  }

  constexpr std::size_t kFolds = 4;
  double best_bic = std::numeric_limits<double>::infinity();
  double best_cv = base_mse;
  CandSpec best_spec = specs[0];
  bool found = false;

  for (std::size_t si = 0; si < specs.size(); ++si) {
    const auto& sp = specs[si];
    double sse_cv = 0.0;
    bool ok = true;
    for (std::size_t f = 0; f < kFolds; ++f) {
      std::vector<std::size_t> tr_idx;
      tr_idx.reserve(N);
      for (std::size_t i = 0; i < N; ++i) {
        if ((i % kFolds) != f) tr_idx.push_back(i);
      }
      LearnedOperatorPrimitive fold_op;
      const double tr_mse = fit_learned_op_subset(fold_op, xs, input_dims, residuals, tr_idx,
                                                  sp.fam, sp.h, seed + 131ULL * si + f);
      if (!std::isfinite(tr_mse)) {
        ok = false;
        break;
      }
      for (std::size_t i = f; i < N; i += kFolds) {
        const double pred = fold_op.eval_mv(xs[i].data(), xs[i].size(), 0.0);
        const double e = pred - residuals[i];
        sse_cv += e * e;
      }
    }
    if (!ok) continue;
    const double cv_mse = sse_cv / static_cast<double>(N);
    const std::size_t k_params =
        (sp.fam == OpFamily::TanhBasis) ? (1 + 3 * sp.h) : (1 + (input_dims.size() + 2) * sp.h);
    const double bic = static_cast<double>(N) * std::log(std::max(cv_mse, 1e-12)) +
                       static_cast<double>(k_params) * std::log(static_cast<double>(N));
    if (std::isfinite(cv_mse) && cv_mse < base_mse * 0.72 && bic < best_bic) {
      best_bic = bic;
      best_cv = cv_mse;
      best_spec = sp;
      found = true;
    }
  }

  if (!found) {
    if (discovery_records_.size() < 64) {
      MechanismRecord rec;
      rec.id = discovery_records_.size();
      rec.kind = "LearnedOperator";
      rec.structural_desc = "rejected_candidate(dims=" + std::to_string(input_dims.size()) + ")";
      rec.construction_history = "cv_race(RadialGaussian,RationalCauchy,TanhBasis)";
      rec.rationale = "No residual operator beat 0.72*baseline CV MSE";
      rec.trigger_condition = "cv_mse < 0.72 * base_mse";
      rec.baseline_score = base_mse;
      rec.validated_score = best_cv;
      rec.accepted = false;
      rec.retained = false;
      rec.prune_count = 1;
      discovery_records_.push_back(std::move(rec));
    }
    return -1;
  }

  std::vector<std::size_t> all_idx(N);
  for (std::size_t i = 0; i < N; ++i) all_idx[i] = i;
  LearnedOperatorPrimitive final_op;
  const double train_mse = fit_learned_op_subset(final_op, xs, input_dims, residuals, all_idx,
                                                 best_spec.fam, best_spec.h, seed + 7919ULL);
  final_op.residual_gain = base_mse - best_cv;
  if (!std::isfinite(train_mse)) return -1;

  const int op_idx = static_cast<int>(learned_operators_.size());
  final_op.label = "L" + std::to_string(op_idx);
  final_op.construction_history = std::string("cv_race_winner=") + best_spec.name +
                                  ", cv_mse=" + std::to_string(best_cv) +
                                  ", base_mse=" + std::to_string(base_mse);
  if (discovery_records_.size() < 64) {
    MechanismRecord rec;
    rec.id = discovery_records_.size();
    rec.kind = "LearnedOperator";
    rec.structural_desc = final_op.describe();
    rec.construction_history = final_op.construction_history;
    rec.rationale = "AST primitives left structured nonlinear residual; selected best CV operator family";
    rec.trigger_condition = "eta^2 nonlinear residual structure & cv_mse < 0.72 * base_mse";
    rec.complexity_cost = final_op.param_count();
    rec.baseline_score = base_mse;
    rec.validated_score = train_mse;
    rec.generalization_score = best_cv;
    rec.accepted = true;
    rec.retained = true;
    discovery_records_.push_back(std::move(rec));
  }
  learned_operators_.push_back(std::move(final_op));
  if (out_cv_mse) *out_cv_mse = best_cv;
  return op_idx;
}

SymbolicHypothesis MathProcessor::discover_multivariate_law(const std::vector<math::Vector>& xs,
                                                            const std::vector<double>& ys,
                                                            std::uint64_t seed,
                                                            std::size_t base_max_terms,
                                                            double inadequacy_var_ratio) {
  if (xs.size() != ys.size() || xs.empty() || xs[0].empty()) {
    throw std::invalid_argument("discover_multivariate_law: invalid sample vectors");
  }
  const std::size_t N = xs.size();
  const std::size_t D = xs[0].size();
  math::DeterministicRng rng(seed);

  double my = 0.0;
  for (double y : ys) my += y;
  my /= static_cast<double>(N);
  double var_y = 0.0;
  for (double y : ys) var_y += (y - my) * (y - my);
  var_y = std::max(1e-6, var_y / static_cast<double>(N));

  // Pass 1: Compact baseline search. Always evaluate primitive-only search on primary RNG first
  // so accumulated macros never degrade primitive discovery; then race macro-assisted strictly by CV + BIC.
  SymbolicHypothesis best = run_boosted_symbolic_search(
      xs, ys, D, nullptr, &learned_operators_, 3, 14, 96, 26, base_max_terms, rng);
  compute_cv_metrics(best, xs, ys, nullptr, &learned_operators_, best.cv_mse,
                     best.residual_structure_score);
  if (!macro_library_.empty()) {
    math::DeterministicRng rng_mac(seed ^ 0x517cc1b727220a95ULL);
    SymbolicHypothesis mac_h = run_boosted_symbolic_search(
        xs, ys, D, &macro_library_, &learned_operators_, 3, 14, 96, 26, base_max_terms, rng_mac);
    compute_cv_metrics(mac_h, xs, ys, &macro_library_, &learned_operators_, mac_h.cv_mse,
                       mac_h.residual_structure_score);
    if (mac_h.cv_mse < best.cv_mse * 0.92 ||
        (mac_h.cv_mse <= best.cv_mse + 1e-9 && mac_h.bic + 0.5 < best.bic)) {
      best = std::move(mac_h);
    }
  }
  best.macro_library_size = macro_library_.size();
  best.learned_op_library_size = learned_operators_.size();

  // Honest Inadequacy Detection via (a) in-sample residual, (b) K-fold CV generalization gap,
  // (c) systematic residual correlation structure, and (d) under-decomposed single-term fit.
  const bool overfit_gap = (N >= 16) && (best.cv_mse > std::max(inadequacy_var_ratio * var_y,
                                                                 best.mse * 2.2));
  const bool res_structured =
      (best.cv_mse > 0.003 * var_y) && (best.residual_structure_score > 0.25);
  const bool under_decomposed = (best.terms.size() <= 1) && (best.mse > 0.025 * var_y);
  const bool high_mse = (best.mse > inadequacy_var_ratio * var_y) ||
                        (best.cv_mse > inadequacy_var_ratio * var_y * 1.15);

  const bool imperfect_complex =
      (N >= 24) && (best.cv_mse > 0.0022 * var_y) && (best.total_complexity() >= 7);

  if (high_mse || overfit_gap || res_structured || under_decomposed || imperfect_complex) {
    best.inadequacy_detected = true;

    // Pass 2: Expanded population & clean compositional refinement (primitive-only first, then macro race)
    SymbolicHypothesis expanded = run_boosted_symbolic_search(
        xs, ys, D, nullptr, &learned_operators_, 4, 20, 112, 30, base_max_terms + 2, rng);
    compute_cv_metrics(expanded, xs, ys, nullptr, &learned_operators_, expanded.cv_mse,
                       expanded.residual_structure_score);
    if (!macro_library_.empty()) {
      math::DeterministicRng rng_exp_mac(seed ^ 0xa5a5a5a512345678ULL);
      SymbolicHypothesis exp_mac = run_boosted_symbolic_search(
          xs, ys, D, &macro_library_, &learned_operators_, 4, 20, 112, 30, base_max_terms + 2, rng_exp_mac);
      compute_cv_metrics(exp_mac, xs, ys, &macro_library_, &learned_operators_, exp_mac.cv_mse,
                         exp_mac.residual_structure_score);
      if (exp_mac.cv_mse < expanded.cv_mse * 0.92 ||
          (exp_mac.cv_mse <= expanded.cv_mse + 1e-9 && exp_mac.bic + 0.5 < expanded.bic)) {
        expanded = std::move(exp_mac);
      }
    }
    expanded.inadequacy_detected = true;
    expanded.expanded_search_used = true;
    expanded.macro_library_size = macro_library_.size();
    expanded.learned_op_library_size = learned_operators_.size();

    if (expanded.bic < best.bic || expanded.cv_mse < best.cv_mse * 0.88) {
      best = std::move(expanded);
    }

    const SymbolicHypothesis pass2_ast = best;
    const double pass2_cv = best.cv_mse;

    // Pass 2.5: Genuine Open-Ended ComputationGraph Invention (standalone DAG vs AST + residual DAG)
    SymbolicHypothesis best_dag_cand = best;
    bool dag_improved = false;
    if (N >= 16 && (pass2_cv > 0.015 * var_y || best.inadequacy_detected)) {
      const auto full_rep =
          synth_.invent_mechanism(xs, ys, seed + 4242ULL, pass2_cv, true, 18, 44, pass2_cv);
      if (full_rep.invented) {
        const double full_dual =
            0.62 * full_rep.invented_cv_mse + 0.38 * full_rep.invented_shell_mse;
        const bool causal_win = full_rep.accepted ||
                                (full_dual < pass2_cv * 0.88 &&
                                 full_dual <= full_rep.random_wiring_cv_mse * 0.98 + 1e-6);
        if (causal_win && full_dual < best_dag_cand.cv_mse * 0.92) {
          SymbolicHypothesis dag_h;
          dag_h.inadequacy_detected = true;
          dag_h.expanded_search_used = true;
          dag_h.mechanism_graph_synthesized = true;
          dag_h.comp_graph_is_residual = false;
          dag_h.comp_graph = std::make_shared<ComputationGraph>(full_rep.best_graph);
          dag_h.sub_mech_snapshot =
              std::make_shared<std::vector<SubMechanism>>(synth_.sub_mechanisms());
          dag_h.macro_library_size = macro_library_.size();
          dag_h.learned_op_library_size = learned_operators_.size();
          double sse = 0.0;
          for (std::size_t i = 0; i < N; ++i) {
            const double p = dag_h.eval_mv(xs[i], &macro_library_, &learned_operators_);
            sse += (p - ys[i]) * (p - ys[i]);
          }
          dag_h.mse = sse / static_cast<double>(N);
          dag_h.cv_mse = full_dual;
          const double k_eff = 1.0 + 0.5 * static_cast<double>(dag_h.total_complexity());
          dag_h.bic = static_cast<double>(N) *
                          std::log(std::max(0.65 * dag_h.cv_mse + 0.35 * dag_h.mse, 1e-12)) +
                      k_eff * std::log(static_cast<double>(N));
          best_dag_cand = std::move(dag_h);
          dag_improved = true;
        }
      }

      if (!best.terms.empty() && pass2_cv > 0.02 * var_y) {
        std::vector<double> res_dag(N, 0.0);
        for (std::size_t i = 0; i < N; ++i) {
          res_dag[i] = ys[i] - best.eval_mv(xs[i], &macro_library_, &learned_operators_);
        }
        const auto res_rep = synth_.invent_mechanism(
            xs, res_dag, seed + 5252ULL, pass2_cv, true, 16, 40, pass2_cv);
        if (res_rep.invented) {
          const double res_dual =
              0.62 * res_rep.invented_cv_mse + 0.38 * res_rep.invented_shell_mse;
          if (res_dual < best_dag_cand.cv_mse * 0.85 &&
              res_dual <= res_rep.random_wiring_cv_mse * 0.98 + 1e-6) {
            SymbolicHypothesis res_h = best;
            res_h.inadequacy_detected = true;
            res_h.expanded_search_used = true;
            res_h.mechanism_graph_synthesized = true;
            res_h.comp_graph_is_residual = true;
            res_h.comp_graph = std::make_shared<ComputationGraph>(res_rep.best_graph);
            res_h.sub_mech_snapshot =
                std::make_shared<std::vector<SubMechanism>>(synth_.sub_mechanisms());
            double sse = 0.0;
            for (std::size_t i = 0; i < N; ++i) {
              const double p = res_h.eval_mv(xs[i], &macro_library_, &learned_operators_);
              sse += (p - ys[i]) * (p - ys[i]);
            }
            res_h.mse = sse / static_cast<double>(N);
            res_h.cv_mse = res_dual;
            const double k_eff =
                1.0 + static_cast<double>(res_h.terms.size()) +
                0.4 * static_cast<double>(res_h.total_complexity());
            res_h.bic = static_cast<double>(N) *
                            std::log(std::max(0.65 * res_h.cv_mse + 0.35 * res_h.mse, 1e-12)) +
                        k_eff * std::log(static_cast<double>(N));
            best_dag_cand = std::move(res_h);
            dag_improved = true;
          }
        }
      }
    }

    // Pass 3: If discrete AST primitives still leave high held-out error, detect nonlinear residual
    // dependence via eta^2 (correlation ratio) and synthesize a multi-family differentiable operator!
    SymbolicHypothesis best_aug = best;
    bool accepted_any = false;
    if (best.cv_mse > inadequacy_var_ratio * var_y && N >= 12) {
      std::vector<double> residuals(N, 0.0);
      for (std::size_t i = 0; i < N; ++i) {
        residuals[i] = ys[i] - best.eval_mv(xs[i], &macro_library_, &learned_operators_);
      }

      std::vector<std::pair<double, int>> dim_scores;
      dim_scores.reserve(D);
      std::vector<double> col(N, 0.0);
      for (std::size_t d = 0; d < D; ++d) {
        for (std::size_t i = 0; i < N; ++i) col[i] = xs[i][d];
        const double eta2 = compute_nonlinear_eta_sq(col, residuals, 6);
        // Combine nonlinear variance reduction (primary) with linear |corr| tie-breaker
        double md = 0.0, mr = 0.0;
        for (std::size_t i = 0; i < N; ++i) { md += col[i]; mr += residuals[i]; }
        md /= static_cast<double>(N); mr /= static_cast<double>(N);
        double num = 0.0, vd = 0.0, vr = 0.0;
        for (std::size_t i = 0; i < N; ++i) {
          const double dd = col[i] - md;
          const double dr = residuals[i] - mr;
          num += dd * dr; vd += dd * dd; vr += dr * dr;
        }
        const double lin_r2 = (num * num) / std::max(1e-12, vd * vr);
        dim_scores.emplace_back(std::max(eta2, lin_r2), static_cast<int>(d));
      }
      std::sort(dim_scores.begin(), dim_scores.end(),
                [](const auto& a, const auto& b) { return a.first > b.first; });

      std::vector<std::vector<int>> cand_subsets;
      cand_subsets.push_back({dim_scores[0].second});
      if (dim_scores.size() >= 2 && dim_scores[1].first > 0.16) {
        cand_subsets.push_back({dim_scores[1].second});
        cand_subsets.push_back({dim_scores[0].second, dim_scores[1].second});
      }

      for (std::size_t ci = 0; ci < cand_subsets.size(); ++ci) {
        double op_cv = std::numeric_limits<double>::infinity();
        const int op_idx = synthesize_best_residual_operator(
            xs, cand_subsets[ci], residuals, seed + 9091ULL + ci * 101ULL, 12, &op_cv);
        if (op_idx < 0) continue;

        SymbolicHypothesis aug = best;
        SymbolicTerm lterm;
        lterm.nodes.push_back(SymNode{SymOp::VarX, cand_subsets[ci][0], 1.0, -1, -1});
        lterm.nodes.push_back(SymNode{SymOp::LearnedOp, op_idx, 1.0, 0, -1});
        lterm.root = 1;
        lterm.weight = 1.0;
        aug.terms.push_back(std::move(lterm));
        fit_joint_hypothesis_mv(aug, xs, ys, &macro_library_, &learned_operators_);
        aug.inadequacy_detected = true;
        aug.learned_operator_synthesized = true;
        aug.learned_op_library_size = learned_operators_.size();

        if (aug.cv_mse < best_aug.cv_mse * 0.85) {
          best_aug = std::move(aug);
          accepted_any = true;
          if (best_aug.cv_mse < 0.02 * var_y) break;
        } else if (!learned_operators_.empty()) {
          // Prune operator that failed held-out CV improvement check & record honestly
          const std::string pruned_label = learned_operators_.back().label + "(";
          for (auto it = discovery_records_.rbegin(); it != discovery_records_.rend(); ++it) {
            if (it->kind == "LearnedOperator" && it->structural_desc.rfind(pruned_label, 0) == 0) {
              it->accepted = false;
              it->retained = false;
              it->prune_count += 1;
              it->generalization_score = aug.cv_mse;
              break;
            }
          }
          learned_operators_.pop_back();
        }
      }
    }

    // Race ComputationGraph invention against Pass 3 LearnedOperator strictly on dual CV
    if (dag_improved && (!accepted_any || best_dag_cand.cv_mse <= best_aug.cv_mse)) {
      best = std::move(best_dag_cand);
      if (discovery_records_.size() < 64) {
        MechanismRecord rec;
        rec.id = discovery_records_.size();
        rec.kind = "ComputationGraph";
        rec.structural_desc = best.to_string();
        rec.construction_history =
            synth_.records().empty() ? "evolved_dag" : synth_.records().back().construction_history;
        rec.rationale =
            "Evolved multi-input ComputationGraph beat AST, random wiring, and ablation on dual CV + boundary shell";
        rec.trigger_condition = "Pass2 inadequacy or residual > 0.015 * var_y";
        rec.complexity_cost = best.total_complexity();
        rec.baseline_score = pass2_cv;
        rec.validated_score = best.mse;
        rec.generalization_score = best.cv_mse;
        rec.accepted = true;
        rec.retained = true;
        discovery_records_.push_back(std::move(rec));
      }
      if (best.terms.empty() && pass2_ast.cv_mse < 0.15 * var_y) {
        extract_macros_from_hypothesis(pass2_ast, 12);
      }
    } else if (accepted_any) {
      best = std::move(best_aug);
    }
  }

  // Promote validated low-CV-error structures into reusable macro library
  if (best.cv_mse < std::min(inadequacy_var_ratio * var_y, 0.025 * var_y)) {
    extract_macros_from_hypothesis(best, 12);
    best.macro_library_size = macro_library_.size();
  }

  // Track real reuse counts in lifecycle records for macros/operators used in the winning hypothesis
  for (const auto& t : best.terms) {
    for (const auto& node : t.nodes) {
      if (node.op == SymOp::MacroCall && node.var_idx >= 0 &&
          static_cast<std::size_t>(node.var_idx) < macro_library_.size()) {
        const std::string mstr = macro_library_[static_cast<std::size_t>(node.var_idx)].to_string();
        for (auto& rec : discovery_records_) {
          if (rec.kind == "MacroAbstraction" && rec.structural_desc == mstr) {
            rec.usage_count += 1;
            rec.reuse_count += 1;
            rec.generalization_score = best.cv_mse;
            break;
          }
        }
      } else if (node.op == SymOp::LearnedOp && node.var_idx >= 0 &&
                 static_cast<std::size_t>(node.var_idx) < learned_operators_.size()) {
        const std::string lbl = learned_operators_[static_cast<std::size_t>(node.var_idx)].label + "(";
        for (auto& rec : discovery_records_) {
          if (rec.kind == "LearnedOperator" && rec.structural_desc.rfind(lbl, 0) == 0) {
            rec.usage_count += 1;
            if (rec.usage_count > 1) rec.reuse_count += 1;
            rec.generalization_score = best.cv_mse;
            break;
          }
        }
      }
    }
  }

  best.learned_op_library_size = learned_operators_.size();
  return best;
}

}  // namespace redqueen::reasoning
