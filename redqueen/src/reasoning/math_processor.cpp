#include "redqueen/reasoning/math_processor.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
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

}  // namespace redqueen::reasoning
