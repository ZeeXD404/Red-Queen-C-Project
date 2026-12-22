#include "redqueen/reasoning/math_processor.hpp"

#include "redqueen/math/rng.hpp"

#include <algorithm>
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
      const double exp = parse_power();  // Right-associative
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

// Solves A * x = b for small dense n x n system via Gaussian elimination with partial pivoting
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
    // BIC = N * ln(MSE + eps) + k * ln(N)
    cand.bic = static_cast<double>(N) * std::log(std::max(cand.mse, 1e-12)) +
               static_cast<double>(P) * std::log(static_cast<double>(N));

    if (cand.bic < best.bic) {
      best = std::move(cand);
    }
  }
  return best;
}

namespace {

using SymOp = MathProcessor::SymNode::Op;
using SymNode = MathProcessor::SymNode;
using SymbolicTerm = MathProcessor::SymbolicTerm;
using SymbolicHypothesis = MathProcessor::SymbolicHypothesis;

double eval_sym_node(const std::vector<SymNode>& nodes, int idx, double x) noexcept {
  if (idx < 0 || static_cast<std::size_t>(idx) >= nodes.size()) {
    return 0.0;
  }
  const SymNode& n = nodes[static_cast<std::size_t>(idx)];
  switch (n.op) {
    case SymOp::VarX:
      return x;
    case SymOp::Const:
      return n.value;
    case SymOp::Add:
      return eval_sym_node(nodes, n.left, x) + eval_sym_node(nodes, n.right, x);
    case SymOp::Sub:
      return eval_sym_node(nodes, n.left, x) - eval_sym_node(nodes, n.right, x);
    case SymOp::Mul:
      return eval_sym_node(nodes, n.left, x) * eval_sym_node(nodes, n.right, x);
    case SymOp::Div: {
      const double a = eval_sym_node(nodes, n.left, x);
      const double b = eval_sym_node(nodes, n.right, x);
      const double denom = (std::abs(b) >= 0.05) ? b : ((b >= 0.0) ? 0.05 : -0.05);
      return a / denom;
    }
    case SymOp::Sin:
      return std::sin(std::clamp(eval_sym_node(nodes, n.left, x), -100.0, 100.0));
    case SymOp::Cos:
      return std::cos(std::clamp(eval_sym_node(nodes, n.left, x), -100.0, 100.0));
    case SymOp::Exp:
      return std::exp(std::clamp(eval_sym_node(nodes, n.left, x), -12.0, 12.0));
    case SymOp::Tanh:
      return std::tanh(eval_sym_node(nodes, n.left, x));
    case SymOp::Square: {
      const double u = std::clamp(eval_sym_node(nodes, n.left, x), -1e3, 1e3);
      return u * u;
    }
    case SymOp::SqrtAbs:
      return std::sqrt(std::abs(eval_sym_node(nodes, n.left, x)) + 1e-8);
    case SymOp::Log1pSq: {
      const double u = std::clamp(eval_sym_node(nodes, n.left, x), -1e3, 1e3);
      return std::log(1.0 + u * u);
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
      return "x";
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
  }
  return "0";
}

bool is_unary(SymOp op) noexcept {
  return op == SymOp::Sin || op == SymOp::Cos || op == SymOp::Exp || op == SymOp::Tanh ||
         op == SymOp::Square || op == SymOp::SqrtAbs || op == SymOp::Log1pSq;
}

bool is_binary(SymOp op) noexcept {
  return op == SymOp::Add || op == SymOp::Sub || op == SymOp::Mul || op == SymOp::Div;
}

SymOp random_unary(math::DeterministicRng& rng) noexcept {
  constexpr SymOp ops[] = {SymOp::Sin, SymOp::Cos, SymOp::Exp, SymOp::Tanh,
                           SymOp::Square, SymOp::SqrtAbs, SymOp::Log1pSq};
  return ops[rng.next_u64() % 7];
}

SymOp random_binary(math::DeterministicRng& rng) noexcept {
  constexpr SymOp ops[] = {SymOp::Add, SymOp::Sub, SymOp::Mul, SymOp::Div};
  return ops[rng.next_u64() % 4];
}

int build_random_subtree(std::vector<SymNode>& nodes, int max_depth, math::DeterministicRng& rng) {
  if (max_depth <= 0 || nodes.size() >= 15) {
    SymNode leaf;
    if (rng.uniform01() < 0.62) {
      leaf.op = SymOp::VarX;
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
    nodes.push_back(SymNode{random_unary(rng), 1.0, -1, -1});
    const int child = build_random_subtree(nodes, max_depth - 1, rng);
    nodes[static_cast<std::size_t>(id)].left = child;
    return id;
  }
  const int id = static_cast<int>(nodes.size());
  nodes.push_back(SymNode{random_binary(rng), 1.0, -1, -1});
  const int l = build_random_subtree(nodes, max_depth - 1, rng);
  const int r = build_random_subtree(nodes, max_depth - 1, rng);
  nodes[static_cast<std::size_t>(id)].left = l;
  nodes[static_cast<std::size_t>(id)].right = r;
  return id;
}

int clone_subtree(const std::vector<SymNode>& src, int src_idx, std::vector<SymNode>& dst) {
  if (src_idx < 0 || static_cast<std::size_t>(src_idx) >= src.size() || dst.size() >= 24) {
    const int fallback = static_cast<int>(dst.size());
    dst.push_back(SymNode{SymOp::VarX, 1.0, -1, -1});
    return fallback;
  }
  const SymNode n = src[static_cast<std::size_t>(src_idx)];
  const int id = static_cast<int>(dst.size());
  dst.push_back(SymNode{n.op, n.value, -1, -1});
  if (n.left >= 0) {
    const int l = clone_subtree(src, n.left, dst);
    dst[static_cast<std::size_t>(id)].left = l;
  }
  if (n.right >= 0) {
    const int r = clone_subtree(src, n.right, dst);
    dst[static_cast<std::size_t>(id)].right = r;
  }
  return id;
}

SymbolicTerm compact_term(const std::vector<SymNode>& raw, int root_idx, double w = 1.0) {
  SymbolicTerm out;
  out.root = clone_subtree(raw, root_idx, out.nodes);
  out.weight = w;
  return out;
}

SymbolicTerm make_random_term(int max_depth, math::DeterministicRng& rng) {
  SymbolicTerm t;
  t.root = build_random_subtree(t.nodes, max_depth, rng);
  return t;
}

SymbolicTerm crossover_terms(const SymbolicTerm& a, const SymbolicTerm& b, math::DeterministicRng& rng) {
  if (a.nodes.empty() || b.nodes.empty()) {
    return a;
  }
  std::vector<SymNode> raw = a.nodes;
  const int replace_idx = static_cast<int>(rng.next_u64() % a.nodes.size());
  const int donor_idx = static_cast<int>(rng.next_u64() % b.nodes.size());
  if (replace_idx == a.root) {
    return compact_term(b.nodes, donor_idx);
  }
  const int grafted = clone_subtree(b.nodes, donor_idx, raw);
  for (auto& node : raw) {
    if (node.left == replace_idx) node.left = grafted;
    if (node.right == replace_idx) node.right = grafted;
  }
  SymbolicTerm out = compact_term(raw, a.root);
  if (out.nodes.size() > 17) {
    return a;
  }
  return out;
}

SymbolicTerm mutate_term(const SymbolicTerm& src, math::DeterministicRng& rng) {
  if (src.nodes.empty()) {
    return make_random_term(3, rng);
  }
  SymbolicTerm t = src;
  const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % t.nodes.size());
  SymNode& n = t.nodes[idx];
  const double u = rng.uniform01();
  if (n.op == SymOp::Const && u < 0.65) {
    n.value = std::clamp(n.value + rng.normal(0.0, 0.55), -6.0, 6.0);
    return t;
  }
  if (is_unary(n.op) && u < 0.6) {
    n.op = random_unary(rng);
    return t;
  }
  if (is_binary(n.op) && u < 0.6) {
    n.op = random_binary(rng);
    return t;
  }
  std::vector<SymNode> raw = t.nodes;
  const int fresh = build_random_subtree(raw, 2, rng);
  if (static_cast<int>(idx) == t.root) {
    return compact_term(raw, fresh);
  }
  for (auto& node : raw) {
    if (node.left == static_cast<int>(idx)) node.left = fresh;
    if (node.right == static_cast<int>(idx)) node.right = fresh;
  }
  SymbolicTerm out = compact_term(raw, t.root);
  return (out.nodes.size() <= 17) ? out : src;
}

struct AffineFit {
  double alpha = 0.0;
  double beta = 0.0;
  double mse = std::numeric_limits<double>::infinity();
  double bic = std::numeric_limits<double>::infinity();
};

AffineFit fit_affine_1d(const SymbolicTerm& term, const std::vector<double>& xs,
                        const std::vector<double>& ys) {
  const std::size_t N = xs.size();
  double mf = 0.0, my = 0.0;
  std::vector<double> fvals(N);
  for (std::size_t i = 0; i < N; ++i) {
    const double v = term.eval(xs[i]);
    if (!std::isfinite(v)) {
      return AffineFit{};
    }
    fvals[i] = v;
    mf += v;
    my += ys[i];
  }
  mf /= static_cast<double>(N);
  my /= static_cast<double>(N);

  double var_f = 0.0, cov = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double df = fvals[i] - mf;
    const double dy = ys[i] - my;
    var_f += df * df;
    cov += df * dy;
  }
  AffineFit fit;
  fit.alpha = (var_f > 1e-12) ? (cov / (var_f + 1e-9)) : 0.0;
  fit.beta = my - fit.alpha * mf;
  double sse = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double pred = fit.alpha * fvals[i] + fit.beta;
    const double err = pred - ys[i];
    sse += err * err;
  }
  fit.mse = sse / static_cast<double>(N);
  const double k_eff = 2.0 + static_cast<double>(term.const_count()) +
                       0.30 * static_cast<double>(term.complexity());
  fit.bic = static_cast<double>(N) * std::log(std::max(fit.mse, 1e-12)) +
            k_eff * std::log(static_cast<double>(N));
  return fit;
}

AffineFit tune_term_constants(SymbolicTerm& term, const std::vector<double>& xs,
                                const std::vector<double>& ys) {
  std::vector<std::size_t> c_indices;
  for (std::size_t i = 0; i < term.nodes.size(); ++i) {
    if (term.nodes[i].op == SymOp::Const) {
      c_indices.push_back(i);
    }
  }
  AffineFit best = fit_affine_1d(term, xs, ys);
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
          const AffineFit f = fit_affine_1d(term, xs, ys);
          if (f.mse + 1e-11 < best.mse) {
            best = f;
            improved = true;
            break;
          }
          term.nodes[ci].value = orig;
        }
        if (!improved && term.nodes[ci].value != orig) {
          // keep updated value if accepted in first iteration
        }
      }
    }
  }
  return best;
}

SymbolicTerm evolve_single_term(const std::vector<double>& xs, const std::vector<double>& ys,
                                math::DeterministicRng& rng, AffineFit& out_fit) {
  struct Ind {
    SymbolicTerm term;
    AffineFit fit;
  };
  constexpr std::size_t POP = 56;
  constexpr std::size_t GENS = 18;

  std::vector<Ind> pop;
  pop.reserve(POP);
  // Seed minimal algebraic atoms first (0-bias evolutionary exploration over primitives)
  {
    SymbolicTerm vx;
    vx.nodes.push_back(SymNode{SymOp::VarX, 1.0, -1, -1});
    vx.root = 0;
    pop.push_back({vx, fit_affine_1d(vx, xs, ys)});
  }
  while (pop.size() < POP) {
    SymbolicTerm t = make_random_term(3, rng);
    const AffineFit f = fit_affine_1d(t, xs, ys);
    pop.push_back({std::move(t), f});
  }

  for (std::size_t g = 0; g < GENS; ++g) {
    std::sort(pop.begin(), pop.end(), [](const Ind& a, const Ind& b) {
      return a.fit.bic < b.fit.bic;
    });

    // Constant-tune top 6 elite candidate structures
    const std::size_t tune_k = std::min<std::size_t>(6, pop.size());
    for (std::size_t i = 0; i < tune_k; ++i) {
      pop[i].fit = tune_term_constants(pop[i].term, xs, ys);
    }
    std::sort(pop.begin(), pop.end(), [](const Ind& a, const Ind& b) {
      return a.fit.bic < b.fit.bic;
    });

    if (g + 1 == GENS || pop[0].fit.mse < 1e-8) {
      break;
    }

    std::vector<Ind> next;
    next.reserve(POP);
    const std::size_t elites = 8;
    for (std::size_t i = 0; i < elites; ++i) {
      next.push_back(pop[i]);
    }
    while (next.size() < POP) {
      auto pick = [&]() -> const SymbolicTerm& {
        const std::size_t a = static_cast<std::size_t>(rng.next_u64() % (POP / 2));
        const std::size_t b = static_cast<std::size_t>(rng.next_u64() % (POP / 2));
        return (pop[a].fit.bic <= pop[b].fit.bic) ? pop[a].term : pop[b].term;
      };
      SymbolicTerm child;
      const double u = rng.uniform01();
      if (u < 0.45) {
        child = crossover_terms(pick(), pick(), rng);
      } else if (u < 0.88) {
        child = mutate_term(pick(), rng);
      } else {
        child = make_random_term(3, rng);
      }
      const AffineFit f = fit_affine_1d(child, xs, ys);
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

double fit_joint_hypothesis(SymbolicHypothesis& hyp, const std::vector<double>& xs,
                            const std::vector<double>& ys) {
  const std::size_t N = xs.size();
  const std::size_t M = hyp.terms.size();
  const std::size_t P = M + 1;

  std::vector<std::vector<double>> XtX(P, std::vector<double>(P, 0.0));
  std::vector<double> Xty(P, 0.0);
  std::vector<double> row(P, 1.0);
  for (std::size_t i = 0; i < N; ++i) {
    row[0] = 1.0;
    for (std::size_t m = 0; m < M; ++m) {
      row[m + 1] = hyp.terms[m].eval(xs[i]);
    }
    for (std::size_t r = 0; r < P; ++r) {
      Xty[r] += row[r] * ys[i];
      for (std::size_t c = 0; c < P; ++c) {
        XtX[r][c] += row[r] * row[c];
      }
    }
  }
  for (std::size_t r = 0; r < P; ++r) XtX[r][r] += 1e-8;
  const auto coef = solve_linear_system(XtX, Xty);
  hyp.bias = coef[0];
  for (std::size_t m = 0; m < M; ++m) {
    hyp.terms[m].weight = coef[m + 1];
  }

  double sse = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double err = hyp.eval(xs[i]) - ys[i];
    sse += err * err;
  }
  hyp.mse = sse / static_cast<double>(N);
  std::size_t c_cnt = 0;
  for (const auto& t : hyp.terms) c_cnt += t.const_count();
  const double k_eff = 1.0 + static_cast<double>(M) + static_cast<double>(c_cnt) +
                       0.30 * static_cast<double>(hyp.total_complexity());
  hyp.bic = static_cast<double>(N) * std::log(std::max(hyp.mse, 1e-12)) +
            k_eff * std::log(static_cast<double>(N));
  return hyp.mse;
}

}  // namespace

double SymbolicTerm::eval(double x) const noexcept {
  return eval_sym_node(nodes, root, x);
}

std::size_t SymbolicTerm::const_count() const noexcept {
  std::size_t cnt = 0;
  for (const auto& n : nodes) {
    if (n.op == SymOp::Const) ++cnt;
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
  return s;
}

std::size_t SymbolicHypothesis::total_complexity() const noexcept {
  std::size_t sum = 0;
  for (const auto& t : terms) {
    sum += t.complexity();
  }
  return sum;
}

std::string SymbolicHypothesis::to_string() const {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.4g", bias);
  std::string s(buf);
  for (const auto& t : terms) {
    std::snprintf(buf, sizeof(buf), " + %.4g*", t.weight);
    s += std::string(buf) + t.to_string();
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
  const std::size_t N = xs.size();
  math::DeterministicRng rng(seed);

  // Constant baseline BIC
  double my = 0.0;
  for (double y : ys) my += y;
  my /= static_cast<double>(N);
  double sse0 = 0.0;
  for (double y : ys) sse0 += (y - my) * (y - my);
  SymbolicHypothesis best;
  best.bias = my;
  best.mse = sse0 / static_cast<double>(N);
  best.bic = static_cast<double>(N) * std::log(std::max(best.mse, 1e-12)) +
             std::log(static_cast<double>(N));

  std::vector<double> residual = ys;
  SymbolicHypothesis current;
  current.bias = 0.0;

  for (std::size_t round = 0; round < std::max<std::size_t>(1, max_terms); ++round) {
    AffineFit fit;
    SymbolicTerm new_term = evolve_single_term(xs, residual, rng, fit);
    if (!std::isfinite(fit.mse)) {
      break;
    }

    SymbolicHypothesis cand = current;
    cand.terms.push_back(std::move(new_term));
    fit_joint_hypothesis(cand, xs, ys);

    // Joint constant polish across the newest term after linear combination
    if (!cand.terms.empty()) {
      std::vector<double> partial_res(N);
      for (std::size_t i = 0; i < N; ++i) {
        double other = cand.bias;
        for (std::size_t m = 0; m + 1 < cand.terms.size(); ++m) {
          other += cand.terms[m].weight * cand.terms[m].eval(xs[i]);
        }
        partial_res[i] = ys[i] - other;
      }
      tune_term_constants(cand.terms.back(), xs, partial_res);
      fit_joint_hypothesis(cand, xs, ys);
    }

    if (cand.bic + 0.5 < best.bic) {
      best = cand;
      current = std::move(cand);
      for (std::size_t i = 0; i < N; ++i) {
        residual[i] = ys[i] - current.eval(xs[i]);
      }
      if (best.mse < 1e-5) {
        break;
      }
    } else {
      break;
    }
  }
  return best;
}

}  // namespace redqueen::reasoning
