#include "redqueen/reasoning/mechanism_synthesizer.hpp"

#include "redqueen/math/rng.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <sstream>

namespace redqueen::reasoning {

namespace {

inline double safe_tanh_sigmoid(double z) noexcept {
  const double c = std::clamp(z, -30.0, 30.0);
  return 1.0 / (1.0 + std::exp(-c));
}

std::vector<double> solve_linear_ridge(std::vector<std::vector<double>> A, std::vector<double> b) {
  const std::size_t n = b.size();
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t piv = col;
    double best = std::abs(A[col][col]);
    for (std::size_t r = col + 1; r < n; ++r) {
      if (std::abs(A[r][col]) > best) {
        best = std::abs(A[r][col]);
        piv = r;
      }
    }
    if (piv != col) {
      std::swap(A[col], A[piv]);
      std::swap(b[col], b[piv]);
    }
    const double diag = A[col][col];
    if (std::abs(diag) < 1e-11) {
      A[col][col] = (diag >= 0.0) ? 1e-11 : -1e-11;
    }
    const double inv = 1.0 / A[col][col];
    for (std::size_t r = col + 1; r < n; ++r) {
      const double f = A[r][col] * inv;
      for (std::size_t c = col; c < n; ++c) {
        A[r][c] -= f * A[col][c];
      }
      b[r] -= f * b[col];
    }
  }
  std::vector<double> x(n, 0.0);
  for (std::size_t i = n; i-- > 0;) {
    double s = b[i];
    for (std::size_t c = i + 1; c < n; ++c) {
      s -= A[i][c] * x[c];
    }
    x[i] = std::clamp(s / A[i][i], -1e3, 1e3);
  }
  return x;
}

double eval_comp_nodes(const std::vector<CompNode>& nodes,
                       const std::vector<int>& output_nodes,
                       const std::vector<double>& output_weights,
                       double bias,
                       const double* xs,
                       std::size_t n_dims,
                       const std::vector<SubMechanism>* lib,
                       int depth,
                       std::vector<double>* out_node_vals = nullptr) noexcept {
  if (nodes.empty() || output_nodes.empty() || depth > 3) {
    return bias;
  }
  const std::size_t N = nodes.size();
  std::array<double, 64> stack_vals{};
  std::vector<double> heap_vals;
  double* vals = stack_vals.data();
  if (N > stack_vals.size()) {
    heap_vals.assign(N, 0.0);
    vals = heap_vals.data();
  }

  auto get_val = [&](int idx) noexcept -> double {
    if (idx < 0 || static_cast<std::size_t>(idx) >= N) return 0.0;
    return vals[static_cast<std::size_t>(idx)];
  };

  for (std::size_t i = 0; i < N; ++i) {
    const auto& n = nodes[i];
    double v = 0.0;
    switch (n.op) {
      case CompOp::Input: {
        const int di = n.input_idx;
        v = (xs && di >= 0 && static_cast<std::size_t>(di) < n_dims)
                ? xs[static_cast<std::size_t>(di)]
                : 0.0;
        break;
      }
      case CompOp::Const:
        v = n.param_a;
        break;
      case CompOp::Add:
        v = get_val(n.inputs[0]) + get_val(n.inputs[1]);
        break;
      case CompOp::Sub:
        v = get_val(n.inputs[0]) - get_val(n.inputs[1]);
        break;
      case CompOp::Mul:
        v = get_val(n.inputs[0]) * get_val(n.inputs[1]);
        break;
      case CompOp::DivSafe: {
        const double a = get_val(n.inputs[0]);
        const double b = get_val(n.inputs[1]);
        const double denom = (b >= 0.0) ? std::max(0.25, b) : std::min(-0.25, b);
        v = a / denom;
        break;
      }
      case CompOp::Sin:
        v = std::sin(std::clamp(get_val(n.inputs[0]), -50.0, 50.0));
        break;
      case CompOp::Cos:
        v = std::cos(std::clamp(get_val(n.inputs[0]), -50.0, 50.0));
        break;
      case CompOp::Tanh:
        v = std::tanh(get_val(n.inputs[0]));
        break;
      case CompOp::ExpClip:
        v = std::exp(std::clamp(get_val(n.inputs[0]), -6.0, 6.0));
        break;
      case CompOp::Sq: {
        const double a = std::clamp(get_val(n.inputs[0]), -50.0, 50.0);
        v = a * a;
        break;
      }
      case CompOp::SqrtAbs:
        v = std::sqrt(std::abs(get_val(n.inputs[0])) + 1e-6);
        break;
      case CompOp::Log1pAbs:
        v = std::log1p(std::min(std::abs(get_val(n.inputs[0])), 60.0));
        break;
      case CompOp::Recip1pSq: {
        const double a = std::clamp(get_val(n.inputs[0]), -50.0, 50.0);
        v = 1.0 / (1.0 + a * a);
        break;
      }
      case CompOp::Abs:
        v = std::abs(get_val(n.inputs[0]));
        break;
      case CompOp::Gate: {
        const double c = get_val(n.inputs[0]);
        const double a = get_val(n.inputs[1]);
        const double b = get_val(n.inputs[2]);
        const double g = safe_tanh_sigmoid(n.param_a * (c - n.param_b));
        v = g * a + (1.0 - g) * b;
        break;
      }
      case CompOp::SubMechCall: {
        if (lib && n.input_idx >= 0 && static_cast<std::size_t>(n.input_idx) < lib->size()) {
          std::array<double, 4> args{0.0, 0.0, 0.0, 0.0};
          const std::size_t na = std::min<std::size_t>(4, n.num_inputs);
          for (std::size_t k = 0; k < na; ++k) {
            args[k] = get_val(n.inputs[k]);
          }
          v = (*lib)[static_cast<std::size_t>(n.input_idx)].eval(args.data(), na, lib, depth + 1);
        } else {
          v = get_val(n.inputs[0]);
        }
        break;
      }
    }
    vals[i] = std::isfinite(v) ? std::clamp(v, -1e4, 1e4) : 0.0;
  }

  if (out_node_vals) {
    out_node_vals->assign(vals, vals + N);
  }
  double out = bias;
  for (std::size_t m = 0; m < output_nodes.size(); ++m) {
    const double w = (m < output_weights.size()) ? output_weights[m] : 1.0;
    out += w * get_val(output_nodes[m]);
  }
  return std::isfinite(out) ? std::clamp(out, -1e4, 1e4) : 0.0;
}

std::string node_desc(const std::vector<CompNode>& nodes,
                      int idx,
                      const std::vector<SubMechanism>* lib,
                      int depth = 0) {
  if (idx < 0 || static_cast<std::size_t>(idx) >= nodes.size() || depth > 8) return "0";
  const auto& n = nodes[static_cast<std::size_t>(idx)];
  char buf[48];
  switch (n.op) {
    case CompOp::Input:
      return "x" + std::to_string(n.input_idx);
    case CompOp::Const:
      std::snprintf(buf, sizeof(buf), "%.3g", n.param_a);
      return buf;
    case CompOp::Add:
      return "(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + "+" +
             node_desc(nodes, n.inputs[1], lib, depth + 1) + ")";
    case CompOp::Sub:
      return "(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + "-" +
             node_desc(nodes, n.inputs[1], lib, depth + 1) + ")";
    case CompOp::Mul:
      return "(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + "*" +
             node_desc(nodes, n.inputs[1], lib, depth + 1) + ")";
    case CompOp::DivSafe:
      return "(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + "/" +
             node_desc(nodes, n.inputs[1], lib, depth + 1) + ")";
    case CompOp::Sin:
      return "sin(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + ")";
    case CompOp::Cos:
      return "cos(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + ")";
    case CompOp::Tanh:
      return "tanh(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + ")";
    case CompOp::ExpClip:
      return "exp(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + ")";
    case CompOp::Sq:
      return "sq(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + ")";
    case CompOp::SqrtAbs:
      return "sqrt(|" + node_desc(nodes, n.inputs[0], lib, depth + 1) + "|)";
    case CompOp::Log1pAbs:
      return "log1p(|" + node_desc(nodes, n.inputs[0], lib, depth + 1) + "|)";
    case CompOp::Recip1pSq:
      return "1/(1+(" + node_desc(nodes, n.inputs[0], lib, depth + 1) + ")^2)";
    case CompOp::Abs:
      return "|" + node_desc(nodes, n.inputs[0], lib, depth + 1) + "|";
    case CompOp::Gate: {
      std::snprintf(buf, sizeof(buf), "%.2g*(", n.param_a);
      char buf2[32];
      std::snprintf(buf2, sizeof(buf2), "-%.2g)", n.param_b);
      return std::string("gate(sig(") + buf + node_desc(nodes, n.inputs[0], lib, depth + 1) +
             buf2 + "), " + node_desc(nodes, n.inputs[1], lib, depth + 1) + ", " +
             node_desc(nodes, n.inputs[2], lib, depth + 1) + ")";
    }
    case CompOp::SubMechCall: {
      std::string nm = "SM" + std::to_string(n.input_idx);
      if (lib && n.input_idx >= 0 && static_cast<std::size_t>(n.input_idx) < lib->size()) {
        nm = (*lib)[static_cast<std::size_t>(n.input_idx)].name;
      }
      std::string out = nm + "(";
      for (std::size_t k = 0; k < n.num_inputs; ++k) {
        if (k > 0) out += ",";
        out += node_desc(nodes, n.inputs[k], lib, depth + 1);
      }
      return out + ")";
    }
  }
  return "?";
}

bool is_unary_op(CompOp op) noexcept {
  return op == CompOp::Sin || op == CompOp::Cos || op == CompOp::Tanh || op == CompOp::ExpClip ||
         op == CompOp::Sq || op == CompOp::SqrtAbs || op == CompOp::Log1pAbs ||
         op == CompOp::Recip1pSq || op == CompOp::Abs;
}

bool is_binary_op(CompOp op) noexcept {
  return op == CompOp::Add || op == CompOp::Sub || op == CompOp::Mul || op == CompOp::DivSafe;
}

std::vector<bool> compute_reachable(const ComputationGraph& g) noexcept {
  const std::size_t N = g.nodes.size();
  std::vector<bool> vis(N, false);
  for (int o : g.output_nodes) {
    if (o >= 0 && static_cast<std::size_t>(o) < N) {
      vis[static_cast<std::size_t>(o)] = true;
    }
  }
  for (std::size_t i = N; i-- > 0;) {
    if (!vis[i]) continue;
    const auto& n = g.nodes[i];
    for (std::size_t k = 0; k < n.num_inputs; ++k) {
      const int ch = n.inputs[k];
      if (ch >= 0 && static_cast<std::size_t>(ch) < i) {
        vis[static_cast<std::size_t>(ch)] = true;
      }
    }
  }
  return vis;
}

// Rebuilds topological order retaining only reachable nodes
ComputationGraph compact_graph(const ComputationGraph& src) {
  const std::size_t N = src.nodes.size();
  const auto reach = compute_reachable(src);
  std::vector<int> remap(N, -1);
  ComputationGraph out;
  out.arity = src.arity;
  out.bias = src.bias;
  for (std::size_t i = 0; i < N; ++i) {
    if (!reach[i]) continue;
    CompNode n = src.nodes[i];
    for (std::size_t k = 0; k < n.num_inputs; ++k) {
      const int old_c = n.inputs[k];
      n.inputs[k] = (old_c >= 0 && static_cast<std::size_t>(old_c) < N) ? remap[static_cast<std::size_t>(old_c)] : -1;
    }
    remap[i] = static_cast<int>(out.nodes.size());
    out.nodes.push_back(n);
  }
  for (std::size_t m = 0; m < src.output_nodes.size(); ++m) {
    const int o = src.output_nodes[m];
    if (o >= 0 && static_cast<std::size_t>(o) < N && remap[static_cast<std::size_t>(o)] >= 0) {
      const int mapped = remap[static_cast<std::size_t>(o)];
      if (std::find(out.output_nodes.begin(), out.output_nodes.end(), mapped) ==
          out.output_nodes.end()) {
        out.output_nodes.push_back(mapped);
        out.output_weights.push_back((m < src.output_weights.size()) ? src.output_weights[m] : 1.0);
      }
    }
  }
  if (out.output_nodes.empty() && !out.nodes.empty()) {
    out.output_nodes.push_back(static_cast<int>(out.nodes.size() - 1));
    out.output_weights.push_back(1.0);
  }
  return out;
}

bool fit_ridge_readout_subset(ComputationGraph& g,
                              const std::vector<math::Vector>& xs,
                              const std::vector<double>& ys,
                              const std::vector<std::size_t>& train_idx,
                              const std::vector<SubMechanism>* lib,
                              double& out_train_mse) {
  const std::size_t N = train_idx.size();
  const std::size_t M = g.output_nodes.size();
  if (N == 0 || M == 0 || g.nodes.empty()) {
    out_train_mse = std::numeric_limits<double>::infinity();
    return false;
  }
  const std::size_t P = M + 1;
  std::vector<std::vector<double>> XtX(P, std::vector<double>(P, 0.0));
  std::vector<double> Xty(P, 0.0);
  std::vector<double> vals;
  std::vector<double> row(P, 1.0);

  for (std::size_t idx : train_idx) {
    eval_comp_nodes(g.nodes, g.output_nodes, g.output_weights, 0.0, xs[idx].data(), xs[idx].size(),
                    lib, 0, &vals);
    row[0] = 1.0;
    for (std::size_t m = 0; m < M; ++m) {
      const int oi = g.output_nodes[m];
      const double v = (oi >= 0 && static_cast<std::size_t>(oi) < vals.size()) ? vals[static_cast<std::size_t>(oi)] : 0.0;
      if (!std::isfinite(v) || std::abs(v) > 1e4) {
        out_train_mse = std::numeric_limits<double>::infinity();
        return false;
      }
      row[m + 1] = v;
    }
    for (std::size_t r = 0; r < P; ++r) {
      Xty[r] += row[r] * ys[idx];
      for (std::size_t c = 0; c < P; ++c) {
        XtX[r][c] += row[r] * row[c];
      }
    }
  }
  for (std::size_t r = 0; r < P; ++r) {
    XtX[r][r] += (r == 0) ? 1e-6 : 5e-3;
  }
  const auto coef = solve_linear_ridge(XtX, Xty);
  g.bias = coef[0];
  g.output_weights.resize(M);
  for (std::size_t m = 0; m < M; ++m) {
    g.output_weights[m] = coef[m + 1];
    if (!std::isfinite(g.output_weights[m]) || std::abs(g.output_weights[m]) > 250.0) {
      out_train_mse = std::numeric_limits<double>::infinity();
      return false;
    }
  }

  double sse = 0.0;
  for (std::size_t idx : train_idx) {
    const double p = g.eval(xs[idx].data(), xs[idx].size(), lib, 0);
    if (!std::isfinite(p) || std::abs(p) > 1e4) {
      out_train_mse = std::numeric_limits<double>::infinity();
      return false;
    }
    const double e = p - ys[idx];
    sse += e * e;
  }
  out_train_mse = sse / static_cast<double>(N);
  return std::isfinite(out_train_mse);
}

// Reverse-mode DAG autodiff Adam optimization of Const & Gate parameters (plus ridge readout)
double optimize_graph_adam(ComputationGraph& g,
                           const std::vector<math::Vector>& xs,
                           const std::vector<double>& ys,
                           const std::vector<std::size_t>& train_idx,
                           const std::vector<SubMechanism>* lib,
                           int iters = 28) {
  double best_mse = std::numeric_limits<double>::infinity();
  if (!fit_ridge_readout_subset(g, xs, ys, train_idx, lib, best_mse)) {
    return best_mse;
  }
  bool has_tunable = false;
  for (const auto& n : g.nodes) {
    if (n.op == CompOp::Const || n.op == CompOp::Gate) {
      has_tunable = true;
      break;
    }
  }
  if (!has_tunable || iters <= 0) {
    return best_mse;
  }

  ComputationGraph best_g = g;
  const std::size_t NN = g.nodes.size();
  const std::size_t N = train_idx.size();
  std::vector<double> m_a(NN, 0.0), v_a(NN, 0.0), m_b(NN, 0.0), v_b(NN, 0.0);
  double m_bias = 0.0, v_bias = 0.0;
  std::vector<double> m_w(g.output_weights.size(), 0.0), v_w(g.output_weights.size(), 0.0);
  std::vector<double> vals(NN, 0.0), dvals(NN, 0.0);

  constexpr double b1 = 0.9, b2 = 0.999, eps = 1e-8, lr = 0.06;
  const double inv_n = 1.0 / static_cast<double>(N);

  for (int it = 1; it <= iters; ++it) {
    std::vector<double> g_a(NN, 0.0), g_b(NN, 0.0);
    std::vector<double> g_w(g.output_weights.size(), 0.0);
    double g_bias = 0.0;

    for (std::size_t idx : train_idx) {
      const double pred = eval_comp_nodes(g.nodes, g.output_nodes, g.output_weights, g.bias,
                                          xs[idx].data(), xs[idx].size(), lib, 0, &vals);
      const double err = pred - ys[idx];
      g_bias += err;
      std::fill(dvals.begin(), dvals.end(), 0.0);
      for (std::size_t m = 0; m < g.output_nodes.size(); ++m) {
        const int oi = g.output_nodes[m];
        if (oi >= 0 && static_cast<std::size_t>(oi) < NN) {
          g_w[m] += err * vals[static_cast<std::size_t>(oi)];
          dvals[static_cast<std::size_t>(oi)] += err * g.output_weights[m];
        }
      }

      // Reverse topological DAG pass (handles shared fan-out reuse automatically!)
      for (std::size_t i = NN; i-- > 0;) {
        const double dv = std::clamp(dvals[i], -20.0, 20.0);
        if (std::abs(dv) < 1e-12) continue;
        const auto& n = g.nodes[i];
        auto add_dv = [&](int ch, double mult) {
          if (ch >= 0 && static_cast<std::size_t>(ch) < i) {
            dvals[static_cast<std::size_t>(ch)] += dv * mult;
          }
        };
        auto v_of = [&](int ch) noexcept -> double {
          return (ch >= 0 && static_cast<std::size_t>(ch) < NN) ? vals[static_cast<std::size_t>(ch)] : 0.0;
        };

        switch (n.op) {
          case CompOp::Input:
            break;
          case CompOp::Const:
            g_a[i] += dv;
            break;
          case CompOp::Add:
            add_dv(n.inputs[0], 1.0);
            add_dv(n.inputs[1], 1.0);
            break;
          case CompOp::Sub:
            add_dv(n.inputs[0], 1.0);
            add_dv(n.inputs[1], -1.0);
            break;
          case CompOp::Mul: {
            const double a = v_of(n.inputs[0]);
            const double b = v_of(n.inputs[1]);
            add_dv(n.inputs[0], b);
            add_dv(n.inputs[1], a);
            break;
          }
          case CompOp::DivSafe: {
            const double a = v_of(n.inputs[0]);
            const double b = v_of(n.inputs[1]);
            const double denom = (b >= 0.0) ? std::max(0.25, b) : std::min(-0.25, b);
            add_dv(n.inputs[0], 1.0 / denom);
            if (std::abs(b) > 0.25) {
              add_dv(n.inputs[1], -a / (denom * denom));
            }
            break;
          }
          case CompOp::Sin: {
            const double a = std::clamp(v_of(n.inputs[0]), -50.0, 50.0);
            add_dv(n.inputs[0], std::cos(a));
            break;
          }
          case CompOp::Cos: {
            const double a = std::clamp(v_of(n.inputs[0]), -50.0, 50.0);
            add_dv(n.inputs[0], -std::sin(a));
            break;
          }
          case CompOp::Tanh: {
            const double th = vals[i];
            add_dv(n.inputs[0], 1.0 - th * th);
            break;
          }
          case CompOp::ExpClip: {
            const double a = v_of(n.inputs[0]);
            if (a > -6.0 && a < 6.0) add_dv(n.inputs[0], vals[i]);
            break;
          }
          case CompOp::Sq: {
            const double a = std::clamp(v_of(n.inputs[0]), -50.0, 50.0);
            add_dv(n.inputs[0], 2.0 * a);
            break;
          }
          case CompOp::SqrtAbs: {
            const double a = v_of(n.inputs[0]);
            const double sgn = (a >= 0.0) ? 1.0 : -1.0;
            add_dv(n.inputs[0], sgn / (2.0 * std::max(1e-3, vals[i])));
            break;
          }
          case CompOp::Log1pAbs: {
            const double a = v_of(n.inputs[0]);
            if (std::abs(a) < 60.0) {
              const double sgn = (a >= 0.0) ? 1.0 : -1.0;
              add_dv(n.inputs[0], sgn / (1.0 + std::abs(a)));
            }
            break;
          }
          case CompOp::Recip1pSq: {
            const double a = std::clamp(v_of(n.inputs[0]), -50.0, 50.0);
            const double y = vals[i];
            add_dv(n.inputs[0], -2.0 * a * y * y);
            break;
          }
          case CompOp::Abs: {
            const double a = v_of(n.inputs[0]);
            add_dv(n.inputs[0], (a >= 0.0) ? 1.0 : -1.0);
            break;
          }
          case CompOp::Gate: {
            const double c = v_of(n.inputs[0]);
            const double a = v_of(n.inputs[1]);
            const double b = v_of(n.inputs[2]);
            const double g_sig = safe_tanh_sigmoid(n.param_a * (c - n.param_b));
            const double dg = g_sig * (1.0 - g_sig);
            g_a[i] += dv * (a - b) * dg * (c - n.param_b);
            g_b[i] += dv * (a - b) * dg * (-n.param_a);
            add_dv(n.inputs[0], (a - b) * dg * n.param_a);
            add_dv(n.inputs[1], g_sig);
            add_dv(n.inputs[2], 1.0 - g_sig);
            break;
          }
          case CompOp::SubMechCall:
            // Finite-difference local sensitivity wrt SubMechanism formal arguments
            if (lib && n.input_idx >= 0 && static_cast<std::size_t>(n.input_idx) < lib->size()) {
              const auto& sm = (*lib)[static_cast<std::size_t>(n.input_idx)];
              std::array<double, 4> args{0.0, 0.0, 0.0, 0.0};
              const std::size_t na = std::min<std::size_t>(4, n.num_inputs);
              for (std::size_t k = 0; k < na; ++k) args[k] = v_of(n.inputs[k]);
              constexpr double h = 1e-3;
              for (std::size_t k = 0; k < na; ++k) {
                const double orig = args[k];
                args[k] = orig + h;
                const double fp = sm.eval(args.data(), na, lib, 1);
                args[k] = orig - h;
                const double fm = sm.eval(args.data(), na, lib, 1);
                args[k] = orig;
                add_dv(n.inputs[k], (fp - fm) / (2.0 * h));
              }
            }
            break;
        }
      }
    }

    const double bc1 = 1.0 - std::pow(b1, static_cast<double>(it));
    const double bc2 = 1.0 - std::pow(b2, static_cast<double>(it));
    auto adam_upd = [&](double& p, double& m, double& v, double g, double step_lr, double lo, double hi) {
      g = std::clamp(g * inv_n, -5.0, 5.0);
      m = b1 * m + (1.0 - b1) * g;
      v = b2 * v + (1.0 - b2) * g * g;
      p = std::clamp(p - step_lr * (m / bc1) / (std::sqrt(v / bc2) + eps), lo, hi);
    };
    adam_upd(g.bias, m_bias, v_bias, g_bias, lr, -50.0, 50.0);
    for (std::size_t m = 0; m < g.output_weights.size(); ++m) {
      adam_upd(g.output_weights[m], m_w[m], v_w[m], g_w[m], lr, -100.0, 100.0);
    }
    for (std::size_t i = 0; i < NN; ++i) {
      if (g.nodes[i].op == CompOp::Const) {
        adam_upd(g.nodes[i].param_a, m_a[i], v_a[i], g_a[i], lr, -8.0, 8.0);
      } else if (g.nodes[i].op == CompOp::Gate) {
        adam_upd(g.nodes[i].param_a, m_a[i], v_a[i], g_a[i], lr * 1.5, 0.5, 24.0);
        adam_upd(g.nodes[i].param_b, m_b[i], v_b[i], g_b[i], lr, -4.0, 4.0);
      }
    }
    if ((it % 6) == 0 || it == iters) {
      double sse_cur = 0.0;
      bool ok_cur = true;
      for (std::size_t idx : train_idx) {
        const double p = g.eval(xs[idx].data(), xs[idx].size(), lib, 0);
        if (!std::isfinite(p) || std::abs(p) > 1e4) {
          ok_cur = false;
          break;
        }
        const double e = p - ys[idx];
        sse_cur += e * e;
      }
      if (ok_cur) {
        const double mse_cur = sse_cur * inv_n;
        if (mse_cur < best_mse) {
          best_mse = mse_cur;
          best_g = g;
        }
      }
    }
  }

  double refined_mse = std::numeric_limits<double>::infinity();
  ComputationGraph ridge_g = best_g;
  if (fit_ridge_readout_subset(ridge_g, xs, ys, train_idx, lib, refined_mse) &&
      refined_mse < best_mse) {
    g = std::move(ridge_g);
    return refined_mse;
  }
  g = std::move(best_g);
  return best_mse;
}

CompOp random_unary_comp(math::DeterministicRng& rng) {
  static constexpr CompOp kOps[] = {CompOp::Sin,    CompOp::Cos,       CompOp::Tanh,
                                    CompOp::Sq,     CompOp::SqrtAbs,   CompOp::Log1pAbs,
                                    CompOp::Recip1pSq, CompOp::Abs,    CompOp::ExpClip};
  return kOps[static_cast<std::size_t>(rng.next_u64() % (sizeof(kOps) / sizeof(kOps[0])))];
}

CompOp random_binary_comp(math::DeterministicRng& rng) {
  static constexpr CompOp kOps[] = {CompOp::Add, CompOp::Sub, CompOp::Mul, CompOp::DivSafe};
  return kOps[static_cast<std::size_t>(rng.next_u64() % (sizeof(kOps) / sizeof(kOps[0])))];
}

double graph_complexity_penalty(const ComputationGraph& g) noexcept {
  const auto reach = compute_reachable(g);
  double cost = 0.0;
  for (std::size_t i = 0; i < g.nodes.size(); ++i) {
    if (!reach[i]) continue;
    const auto op = g.nodes[i].op;
    if (op == CompOp::Input) cost += 0.25;
    else if (op == CompOp::Const) cost += 0.8;
    else if (op == CompOp::ExpClip || op == CompOp::DivSafe) cost += 1.6;
    else if (op == CompOp::Gate) cost += 2.65;
    else if (op == CompOp::SubMechCall) cost += 1.2;
    else cost += 0.9;
  }
  // Reward genuine fan-out DAG reuse slightly vs redundant trees
  cost -= 0.15 * static_cast<double>(std::min<std::size_t>(4, g.fanout_reuse_count()));
  return std::max(0.5, cost + 0.8 * static_cast<double>(g.output_nodes.size()));
}

ComputationGraph build_seed_graph(std::size_t D,
                                  const std::vector<int>& ranked_dims,
                                  int kind,
                                  bool allow_gate_and_compose,
                                  const std::vector<SubMechanism>* lib,
                                  math::DeterministicRng& rng) {
  ComputationGraph g;
  g.arity = D;
  const int d0 = ranked_dims.empty() ? 0 : ranked_dims[0];
  const int d1 = (ranked_dims.size() >= 2) ? ranked_dims[1] : ((D > 1) ? (d0 + 1) % static_cast<int>(D) : d0);

  if (kind == 0) {
    // Conditional Gate switching two primitives over conditional dim d0
    g.nodes.push_back(CompNode{CompOp::Input, d0, {-1, -1, -1, -1}, 0, 1.0, 0.0});
    g.nodes.push_back(CompNode{CompOp::Input, d1, {-1, -1, -1, -1}, 0, 1.0, 0.0});
    g.nodes.push_back(CompNode{random_unary_comp(rng), 0, {0, -1, -1, -1}, 1, 1.0, 0.0});
    g.nodes.push_back(CompNode{random_unary_comp(rng), 0, {1, -1, -1, -1}, 1, 1.0, 0.0});
    g.nodes.push_back(CompNode{CompOp::Gate, 0, {0, 2, 3, -1}, 3, 6.0, rng.uniform(-0.8, 0.8)});
    g.output_nodes = {4};
  } else if (kind == 1 && allow_gate_and_compose && lib && !lib->empty()) {
    // Reuse a previously invented multi-arity SubMechanism bound to top ranked dims
    const std::size_t sm_id = static_cast<std::size_t>(rng.next_u64() % lib->size());
    const auto& sm = (*lib)[sm_id];
    const std::size_t ar = std::clamp<std::size_t>(sm.arity, 1, 4);
    CompNode call;
    call.op = CompOp::SubMechCall;
    call.input_idx = static_cast<int>(sm_id);
    call.num_inputs = static_cast<std::uint8_t>(ar);
    for (std::size_t k = 0; k < ar; ++k) {
      const int di = (!ranked_dims.empty())
                         ? ranked_dims[k % ranked_dims.size()]
                         : static_cast<int>(k % std::max<std::size_t>(1, D));
      g.nodes.push_back(CompNode{CompOp::Input, di, {-1, -1, -1, -1}, 0, 1.0, 0.0});
      call.inputs[k] = static_cast<int>(k);
    }
    const int call_idx = static_cast<int>(g.nodes.size());
    g.nodes.push_back(call);
    // Compose SubMechanism output with another feature via binary or gate
    const int extra_d = ranked_dims.size() >= 2 ? ranked_dims.back() : d1;
    const int extra_idx = static_cast<int>(g.nodes.size());
    g.nodes.push_back(CompNode{CompOp::Input, extra_d, {-1, -1, -1, -1}, 0, 1.0, 0.0});
    const int top_idx = static_cast<int>(g.nodes.size());
    g.nodes.push_back(CompNode{random_binary_comp(rng), 0, {call_idx, extra_idx, -1, -1}, 2, 1.0, 0.0});
    g.output_nodes = {call_idx, top_idx};
  } else if (kind == 2) {
    // Shared fan-out DAG: u = x_d0 * x_d1 (or x_d0 - x_d1), reused across two nonlinear branches!
    g.nodes.push_back(CompNode{CompOp::Input, d0, {-1, -1, -1, -1}, 0, 1.0, 0.0});
    g.nodes.push_back(CompNode{CompOp::Input, d1, {-1, -1, -1, -1}, 0, 1.0, 0.0});
    g.nodes.push_back(CompNode{random_binary_comp(rng), 0, {0, 1, -1, -1}, 2, 1.0, 0.0});
    g.nodes.push_back(CompNode{random_unary_comp(rng), 0, {2, -1, -1, -1}, 1, 1.0, 0.0});
    g.nodes.push_back(CompNode{random_unary_comp(rng), 0, {2, -1, -1, -1}, 1, 1.0, 0.0});
    g.output_nodes = {3, 4};
  } else {
    // Compact random DAG with 5..9 nodes
    const int in0 = 0;
    const int in1 = (D > 1) ? 1 : 0;
    g.nodes.push_back(CompNode{CompOp::Input, static_cast<int>(rng.next_u64() % D), {-1, -1, -1, -1}, 0, 1.0, 0.0});
    if (D > 1) {
      g.nodes.push_back(CompNode{CompOp::Input, static_cast<int>(rng.next_u64() % D), {-1, -1, -1, -1}, 0, 1.0, 0.0});
    }
    const int n_extra = 2 + static_cast<int>(rng.next_u64() % 4);
    for (int k = 0; k < n_extra; ++k) {
      const int cur_sz = static_cast<int>(g.nodes.size());
      const double u = rng.uniform01();
      if (u < 0.14) {
        g.nodes.push_back(CompNode{CompOp::Const, 0, {-1, -1, -1, -1}, 0, rng.uniform(-2.0, 2.0), 0.0});
      } else if (u < 0.50) {
        const int a = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur_sz));
        g.nodes.push_back(CompNode{random_unary_comp(rng), 0, {a, -1, -1, -1}, 1, 1.0, 0.0});
      } else if (u < 0.85 || !allow_gate_and_compose) {
        const int a = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur_sz));
        const int b = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur_sz));
        g.nodes.push_back(CompNode{random_binary_comp(rng), 0, {a, b, -1, -1}, 2, 1.0, 0.0});
      } else {
        const int c = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur_sz));
        const int a = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur_sz));
        const int b = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur_sz));
        g.nodes.push_back(
            CompNode{CompOp::Gate, 0, {c, a, b, -1}, 3, rng.uniform(2.5, 10.0), rng.uniform(-1.0, 1.0)});
      }
    }
    const int last = static_cast<int>(g.nodes.size() - 1);
    g.output_nodes = {last};
    if (last >= 2 && rng.uniform01() < 0.45) {
      const int sec = std::max(in1, last - 1);
      if (sec != last) g.output_nodes.push_back(sec);
    }
    (void)in0;
  }
  g.output_weights.assign(g.output_nodes.size(), 1.0);
  return compact_graph(g);
}

ComputationGraph mutate_graph(const ComputationGraph& src,
                              std::size_t D,
                              bool allow_gate_and_compose,
                              const std::vector<SubMechanism>* lib,
                              math::DeterministicRng& rng) {
  if (src.nodes.empty() || src.nodes.size() >= 22) {
    ComputationGraph g = src;
    if (g.nodes.size() >= 4) {
      // Mutate existing op or params
      const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % g.nodes.size());
      auto& n = g.nodes[idx];
      if (n.op == CompOp::Input && D > 1) {
        n.input_idx = static_cast<int>(rng.next_u64() % D);
      } else if (n.op == CompOp::Const) {
        n.param_a = std::clamp(n.param_a + rng.normal(0.0, 0.5), -6.0, 6.0);
      } else if (n.op == CompOp::Gate) {
        n.param_b = std::clamp(n.param_b + rng.normal(0.0, 0.4), -3.5, 3.5);
        n.param_a = std::clamp(n.param_a + rng.normal(0.0, 1.5), 0.8, 20.0);
      } else if (is_unary_op(n.op)) {
        n.op = random_unary_comp(rng);
      } else if (is_binary_op(n.op)) {
        n.op = random_binary_comp(rng);
      }
    }
    return compact_graph(g);
  }

  ComputationGraph g = src;
  const double u = rng.uniform01();
  if (u < 0.28) {
    // Parameter / Op / Wiring mutation on existing node
    const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % g.nodes.size());
    auto& n = g.nodes[idx];
    if (n.op == CompOp::Input && D > 1) {
      n.input_idx = static_cast<int>(rng.next_u64() % D);
    } else if (n.op == CompOp::Const) {
      n.param_a = std::clamp(n.param_a + rng.normal(0.0, 0.5), -6.0, 6.0);
    } else if (n.op == CompOp::Gate) {
      if (rng.uniform01() < 0.5) {
        n.param_b = std::clamp(n.param_b + rng.normal(0.0, 0.4), -3.5, 3.5);
      } else if (idx > 0) {
        const std::size_t slot = static_cast<std::size_t>(rng.next_u64() % 3);
        n.inputs[slot] = static_cast<int>(rng.next_u64() % idx);
      }
    } else if (is_unary_op(n.op)) {
      n.op = (rng.uniform01() < 0.65 || idx == 0) ? random_unary_comp(rng) : n.op;
      if (idx > 0 && rng.uniform01() < 0.40) {
        n.inputs[0] = static_cast<int>(rng.next_u64() % idx);
      }
    } else if (is_binary_op(n.op)) {
      if (rng.uniform01() < 0.55 || idx == 0) {
        n.op = random_binary_comp(rng);
      } else {
        const std::size_t slot = static_cast<std::size_t>(rng.next_u64() % 2);
        n.inputs[slot] = static_cast<int>(rng.next_u64() % idx);
      }
    }
  } else if (u < 0.72) {
    // Structural growth: append new node referencing existing DAG nodes (creates fan-out reuse!)
    const int cur = static_cast<int>(g.nodes.size());
    const double kind_u = rng.uniform01();
    if (kind_u < 0.16) {
      g.nodes.push_back(CompNode{CompOp::Input, static_cast<int>(rng.next_u64() % D), {-1, -1, -1, -1}, 0, 1.0, 0.0});
    } else if (kind_u < 0.28) {
      g.nodes.push_back(CompNode{CompOp::Const, 0, {-1, -1, -1, -1}, 0, rng.uniform(-2.0, 2.0), 0.0});
    } else if (kind_u < 0.56) {
      const int a = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur));
      g.nodes.push_back(CompNode{random_unary_comp(rng), 0, {a, -1, -1, -1}, 1, 1.0, 0.0});
    } else if (kind_u < 0.80 || !allow_gate_and_compose) {
      const int a = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur));
      const int b = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur));
      g.nodes.push_back(CompNode{random_binary_comp(rng), 0, {a, b, -1, -1}, 2, 1.0, 0.0});
    } else if (lib && !lib->empty() && kind_u < 0.90) {
      const std::size_t sm_id = static_cast<std::size_t>(rng.next_u64() % lib->size());
      const std::size_t ar = std::clamp<std::size_t>((*lib)[sm_id].arity, 1, 4);
      CompNode call;
      call.op = CompOp::SubMechCall;
      call.input_idx = static_cast<int>(sm_id);
      call.num_inputs = static_cast<std::uint8_t>(ar);
      for (std::size_t k = 0; k < ar; ++k) {
        call.inputs[k] = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur));
      }
      g.nodes.push_back(call);
    } else {
      const int c = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur));
      const int a = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur));
      const int b = static_cast<int>(rng.next_u64() % static_cast<std::uint64_t>(cur));
      g.nodes.push_back(CompNode{CompOp::Gate, 0, {c, a, b, -1}, 3, rng.uniform(3.0, 12.0), rng.uniform(-1.0, 1.0)});
    }
    const int new_id = static_cast<int>(g.nodes.size() - 1);
    if (g.nodes.back().op != CompOp::Input && g.nodes.back().op != CompOp::Const) {
      if (g.output_nodes.size() < 4 && rng.uniform01() < 0.55) {
        g.output_nodes.push_back(new_id);
      } else if (!g.output_nodes.empty()) {
        const std::size_t rep_m = static_cast<std::size_t>(rng.next_u64() % g.output_nodes.size());
        g.output_nodes[rep_m] = new_id;
      }
    }
  } else {
    // Multi-output head toggle or add/drop head
    if (g.output_nodes.size() > 1 && rng.uniform01() < 0.5) {
      const std::size_t rm = static_cast<std::size_t>(rng.next_u64() % g.output_nodes.size());
      g.output_nodes.erase(g.output_nodes.begin() + static_cast<std::ptrdiff_t>(rm));
    } else if (g.output_nodes.size() < 4 && g.nodes.size() >= 2) {
      const int cand = static_cast<int>(rng.next_u64() % g.nodes.size());
      if (std::find(g.output_nodes.begin(), g.output_nodes.end(), cand) == g.output_nodes.end()) {
        g.output_nodes.push_back(cand);
      }
    }
  }
  g.output_weights.assign(g.output_nodes.size(), 1.0);
  return compact_graph(g);
}

ComputationGraph crossover_graphs(const ComputationGraph& a,
                                  const ComputationGraph& b,
                                  math::DeterministicRng& rng) {
  if (a.nodes.empty()) return b;
  if (b.nodes.empty()) return a;
  ComputationGraph g = a;
  const int offset = static_cast<int>(g.nodes.size());
  if (offset + b.nodes.size() > 26) {
    return a;
  }
  for (CompNode n : b.nodes) {
    for (std::size_t k = 0; k < n.num_inputs; ++k) {
      if (n.inputs[k] >= 0) n.inputs[k] += offset;
    }
    g.nodes.push_back(n);
  }
  for (int bo : b.output_nodes) {
    if (g.output_nodes.size() >= 4) break;
    const int mapped = bo + offset;
    if (mapped >= 0 && static_cast<std::size_t>(mapped) < g.nodes.size()) {
      g.output_nodes.push_back(mapped);
    }
  }
  if (g.output_nodes.size() > 3) {
    const std::size_t drop = static_cast<std::size_t>(rng.next_u64() % g.output_nodes.size());
    g.output_nodes.erase(g.output_nodes.begin() + static_cast<std::ptrdiff_t>(drop));
  }
  g.output_weights.assign(g.output_nodes.size(), 1.0);
  return compact_graph(g);
}

// Causal ablation pruning: strip non-causal intermediate nodes/heads that do not earn
// their structural complexity under the BIC + dual-CV + boundary-shell criterion.
ComputationGraph prune_noncausal_nodes(const ComputationGraph& g,
                                       const std::vector<math::Vector>& xs,
                                       const std::vector<double>& ys,
                                       const std::vector<SubMechanism>* lib,
                                       double& io_dual_score) {
  auto score_bic = [&](const ComputationGraph& cg, double& out_dual) -> double {
    double kf = 0.0, sh = 0.0, tr = 0.0;
    MechanismSynthesizer::compute_dual_cv(cg, xs, ys, lib, kf, sh, tr);
    if (!std::isfinite(kf) || !std::isfinite(sh)) {
      out_dual = std::numeric_limits<double>::infinity();
      return std::numeric_limits<double>::infinity();
    }
    out_dual = 0.58 * kf + 0.42 * sh;
    const double n_d = static_cast<double>(std::max<std::size_t>(4, xs.size()));
    const double comp = graph_complexity_penalty(cg);
    return n_d * std::log(std::max(out_dual, 1e-12)) + 0.90 * comp * std::log(n_d);
  };

  ComputationGraph cur = compact_graph(g);
  double cur_bic = score_bic(cur, io_dual_score);

  bool changed = true;
  while (changed) {
    changed = false;
    // 1) Try dropping redundant output heads
    if (cur.output_nodes.size() > 1) {
      for (std::size_t m = 0; m < cur.output_nodes.size(); ++m) {
        ComputationGraph trial = cur;
        trial.output_nodes.erase(trial.output_nodes.begin() + static_cast<std::ptrdiff_t>(m));
        trial.output_weights.assign(trial.output_nodes.size(), 1.0);
        trial = compact_graph(trial);
        double tdual = 0.0;
        const double tbic = score_bic(trial, tdual);
        if (std::isfinite(tbic) && tbic <= cur_bic + 1e-9) {
          cur = std::move(trial);
          cur_bic = tbic;
          io_dual_score = tdual;
          changed = true;
          break;
        }
      }
      if (changed) continue;
    }

    // 2) Try bypassing each intermediate non-input node to any valid input slot (skip Gate condition slot 0)
    for (std::size_t i = 0; i < cur.nodes.size(); ++i) {
      const auto& n = cur.nodes[i];
      if (n.op == CompOp::Input || n.op == CompOp::Const || n.num_inputs == 0) {
        continue;
      }
      const std::size_t start_slot = (n.op == CompOp::Gate) ? 1 : 0;
      for (std::size_t slot = start_slot; slot < n.num_inputs; ++slot) {
        const int bypass_to = n.inputs[slot];
        if (bypass_to < 0) continue;
        ComputationGraph trial = cur;
        for (std::size_t j = i + 1; j < trial.nodes.size(); ++j) {
          for (std::size_t k = 0; k < trial.nodes[j].num_inputs; ++k) {
            if (trial.nodes[j].inputs[k] == static_cast<int>(i)) {
              trial.nodes[j].inputs[k] = bypass_to;
            }
          }
        }
        for (int& o : trial.output_nodes) {
          if (o == static_cast<int>(i)) o = bypass_to;
        }
        trial = compact_graph(trial);
        double tdual = 0.0;
        const double tbic = score_bic(trial, tdual);
        if (std::isfinite(tbic) && tbic <= cur_bic + 1e-9) {
          cur = std::move(trial);
          cur_bic = tbic;
          io_dual_score = tdual;
          changed = true;
          break;
        }
      }
      if (changed) break;
    }
  }
  return cur;
}

std::string submech_structural_signature(const SubMechanism& sm,
                                         const std::vector<SubMechanism>* lib) {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "A%zu|%.4g", sm.arity, sm.bias);
  std::string s(buf);
  for (std::size_t m = 0; m < sm.output_nodes.size(); ++m) {
    const double w = (m < sm.output_weights.size()) ? sm.output_weights[m] : 1.0;
    std::snprintf(buf, sizeof(buf), " + %.4g*", w);
    s += std::string(buf) + node_desc(sm.nodes, sm.output_nodes[m], lib, 0);
  }
  return s;
}

}  // namespace

double SubMechanism::eval(const double* args,
                          std::size_t n_args,
                          const std::vector<SubMechanism>* lib,
                          int depth) const noexcept {
  return eval_comp_nodes(nodes, output_nodes, output_weights, bias, args, n_args, lib, depth, nullptr);
}

std::string SubMechanism::to_string(const std::vector<SubMechanism>* lib) const {
  if (output_nodes.empty()) return name + "=0";
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.4g", bias);
  std::string s = name + "=" + std::string(buf);
  for (std::size_t m = 0; m < output_nodes.size(); ++m) {
    const double w = (m < output_weights.size()) ? output_weights[m] : 1.0;
    std::snprintf(buf, sizeof(buf), " + %.4g*", w);
    s += std::string(buf) + node_desc(nodes, output_nodes[m], lib, 0);
  }
  return s;
}

double ComputationGraph::eval(const double* xs,
                              std::size_t n_dims,
                              const std::vector<SubMechanism>* lib,
                              int depth) const noexcept {
  return eval_comp_nodes(nodes, output_nodes, output_weights, bias, xs, n_dims, lib, depth, nullptr);
}

double ComputationGraph::eval_mv(const math::Vector& xs,
                                 const std::vector<SubMechanism>* lib) const noexcept {
  return eval(xs.data(), xs.size(), lib, 0);
}

std::size_t ComputationGraph::active_node_count() const noexcept {
  const auto reach = compute_reachable(*this);
  std::size_t cnt = 0;
  for (bool r : reach) {
    if (r) ++cnt;
  }
  return cnt;
}

std::size_t ComputationGraph::param_count() const noexcept {
  std::size_t p = 1 + output_nodes.size();
  for (const auto& n : nodes) {
    if (n.op == CompOp::Const) p += 1;
    else if (n.op == CompOp::Gate) p += 2;
  }
  return p;
}

std::size_t ComputationGraph::fanout_reuse_count() const noexcept {
  std::vector<std::size_t> consumers(nodes.size(), 0);
  for (const auto& n : nodes) {
    for (std::size_t k = 0; k < n.num_inputs; ++k) {
      const int ch = n.inputs[k];
      if (ch >= 0 && static_cast<std::size_t>(ch) < consumers.size()) {
        ++consumers[static_cast<std::size_t>(ch)];
      }
    }
  }
  for (int o : output_nodes) {
    if (o >= 0 && static_cast<std::size_t>(o) < consumers.size()) {
      ++consumers[static_cast<std::size_t>(o)];
    }
  }
  std::size_t reused = 0;
  for (std::size_t c : consumers) {
    if (c >= 2) ++reused;
  }
  return reused;
}

std::size_t ComputationGraph::gate_count() const noexcept {
  std::size_t cnt = 0;
  for (const auto& n : nodes) {
    if (n.op == CompOp::Gate) ++cnt;
  }
  return cnt;
}

std::size_t ComputationGraph::submech_call_count() const noexcept {
  std::size_t cnt = 0;
  for (const auto& n : nodes) {
    if (n.op == CompOp::SubMechCall) ++cnt;
  }
  return cnt;
}

std::string ComputationGraph::to_string(const std::vector<SubMechanism>* lib) const {
  char buf[48];
  std::snprintf(buf, sizeof(buf), "%.4g", bias);
  std::string s(buf);
  for (std::size_t m = 0; m < output_nodes.size(); ++m) {
    const double w = (m < output_weights.size()) ? output_weights[m] : 1.0;
    std::snprintf(buf, sizeof(buf), " + %.4g*", w);
    s += std::string(buf) + node_desc(nodes, output_nodes[m], lib, 0);
  }
  return s;
}

void MechanismSynthesizer::compute_dual_cv(const ComputationGraph& g,
                                           const std::vector<math::Vector>& xs,
                                           const std::vector<double>& ys,
                                           const std::vector<SubMechanism>* lib,
                                           double& out_kfold_cv,
                                           double& out_shell_ood,
                                           double& out_train_mse) {
  const std::size_t N = xs.size();
  const std::size_t D = xs.empty() ? 0 : xs[0].size();
  const std::size_t M = g.output_nodes.size();
  const std::size_t P = M + 1;
  out_kfold_cv = std::numeric_limits<double>::infinity();
  out_shell_ood = std::numeric_limits<double>::infinity();
  out_train_mse = std::numeric_limits<double>::infinity();
  if (N < 4 || D == 0 || M == 0 || g.nodes.empty()) {
    return;
  }

  std::vector<std::vector<double>> feats(N, std::vector<double>(P, 1.0));
  std::vector<double> vals;
  for (std::size_t i = 0; i < N; ++i) {
    eval_comp_nodes(g.nodes, g.output_nodes, g.output_weights, 0.0, xs[i].data(), xs[i].size(),
                    lib, 0, &vals);
    for (std::size_t m = 0; m < M; ++m) {
      const int oi = g.output_nodes[m];
      const double v =
          (oi >= 0 && static_cast<std::size_t>(oi) < vals.size()) ? vals[static_cast<std::size_t>(oi)] : 0.0;
      if (!std::isfinite(v) || std::abs(v) > 1e4) {
        return;
      }
      feats[i][m + 1] = v;
    }
  }

  auto fit_and_eval_split = [&](const std::vector<std::size_t>& tr_idx,
                                const std::vector<std::size_t>& va_idx) -> double {
    if (tr_idx.size() <= P || va_idx.empty()) {
      return std::numeric_limits<double>::infinity();
    }
    std::vector<std::vector<double>> XtX(P, std::vector<double>(P, 0.0));
    std::vector<double> Xty(P, 0.0);
    for (std::size_t i : tr_idx) {
      for (std::size_t r = 0; r < P; ++r) {
        Xty[r] += feats[i][r] * ys[i];
        for (std::size_t c = 0; c < P; ++c) {
          XtX[r][c] += feats[i][r] * feats[i][c];
        }
      }
    }
    for (std::size_t r = 0; r < P; ++r) XtX[r][r] += (r == 0) ? 1e-6 : 5e-3;
    const auto coef = solve_linear_ridge(XtX, Xty);
    for (double c : coef) {
      if (!std::isfinite(c) || std::abs(c) > 250.0) {
        return std::numeric_limits<double>::infinity();
      }
    }
    double sse = 0.0;
    for (std::size_t i : va_idx) {
      double pred = coef[0];
      for (std::size_t m = 0; m < M; ++m) pred += coef[m + 1] * feats[i][m + 1];
      if (!std::isfinite(pred) || std::abs(pred) > 1e4) {
        return std::numeric_limits<double>::infinity();
      }
      const double e = pred - ys[i];
      sse += e * e;
    }
    return sse / static_cast<double>(va_idx.size());
  };

  // Full train MSE
  std::vector<std::size_t> all_idx(N);
  std::iota(all_idx.begin(), all_idx.end(), 0);
  out_train_mse = fit_and_eval_split(all_idx, all_idx);
  if (!std::isfinite(out_train_mse)) {
    return;
  }

  // 1) 4-fold interior CV MSE
  if (N >= 12 && P + 3 <= N) {
    constexpr std::size_t kFolds = 4;
    double sse_cv = 0.0;
    std::size_t cnt = 0;
    for (std::size_t f = 0; f < kFolds; ++f) {
      std::vector<std::size_t> tr, va;
      for (std::size_t i = 0; i < N; ++i) {
        if ((i % kFolds) == f) va.push_back(i);
        else tr.push_back(i);
      }
      const double fold_mse = fit_and_eval_split(tr, va);
      if (!std::isfinite(fold_mse)) {
        out_kfold_cv = std::numeric_limits<double>::infinity();
        return;
      }
      sse_cv += fold_mse * static_cast<double>(va.size());
      cnt += va.size();
    }
    out_kfold_cv = sse_cv / static_cast<double>(std::max<std::size_t>(1, cnt));
  } else {
    const double dof = std::max(1.0, static_cast<double>(N) - static_cast<double>(P));
    const double infl = static_cast<double>(N) / dof;
    out_kfold_cv = out_train_mse * infl * infl;
  }

  // 2) Leave-Extreme-Out Boundary-Shell Extrapolation MSE (inner 75% -> outer 25% radial shell)
  if (N >= 20 && P + 4 <= (N * 3) / 4) {
    std::vector<double> mean(D, 0.0), stdv(D, 1e-6);
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t d = 0; d < D; ++d) mean[d] += xs[i][d];
    }
    for (std::size_t d = 0; d < D; ++d) mean[d] /= static_cast<double>(N);
    for (std::size_t i = 0; i < N; ++i) {
      for (std::size_t d = 0; d < D; ++d) {
        const double diff = xs[i][d] - mean[d];
        stdv[d] += diff * diff;
      }
    }
    for (std::size_t d = 0; d < D; ++d) stdv[d] = std::max(1e-3, std::sqrt(stdv[d] / static_cast<double>(N)));

    std::vector<std::pair<double, std::size_t>> rad(N);
    for (std::size_t i = 0; i < N; ++i) {
      double r2 = 0.0;
      for (std::size_t d = 0; d < D; ++d) {
        const double z = (xs[i][d] - mean[d]) / stdv[d];
        r2 += z * z;
      }
      rad[i] = {r2, i};
    }
    std::sort(rad.begin(), rad.end());
    const std::size_t cut = std::max(P + 2, (N * 3) / 4);
    std::vector<std::size_t> tr_in, va_out;
    for (std::size_t i = 0; i < N; ++i) {
      if (i < cut) tr_in.push_back(rad[i].second);
      else va_out.push_back(rad[i].second);
    }
    out_shell_ood = fit_and_eval_split(tr_in, va_out);
  } else {
    out_shell_ood = out_kfold_cv;
  }
}

int MechanismSynthesizer::extract_submechanism(const ComputationGraph& graph,
                                               double gen_score,
                                               const std::string& origin,
                                               std::size_t max_library) {
  if (graph.nodes.size() < 3 || graph.output_nodes.empty() || sub_mechanisms_.size() >= max_library) {
    return -1;
  }
  const ComputationGraph comp = compact_graph(graph);
  if (comp.nodes.size() < 3 || comp.nodes.size() > 14 || comp.output_nodes.empty()) {
    return -1;
  }

  // Remap physical input dimensions to contiguous formal arguments 0..K-1 (up to 4)
  std::vector<int> used_dims;
  for (const auto& n : comp.nodes) {
    if (n.op == CompOp::Input) {
      if (std::find(used_dims.begin(), used_dims.end(), n.input_idx) == used_dims.end()) {
        used_dims.push_back(n.input_idx);
      }
    }
  }
  if (used_dims.empty() || used_dims.size() > 4) {
    return -1;
  }

  SubMechanism sm;
  sm.id = sub_mechanisms_.size();
  sm.arity = used_dims.size();
  sm.name = "SM" + std::to_string(sm.id);
  sm.origin = origin;
  sm.generalization_score = gen_score;
  sm.nodes = comp.nodes;
  for (auto& n : sm.nodes) {
    if (n.op == CompOp::Input) {
      for (std::size_t k = 0; k < used_dims.size(); ++k) {
        if (n.input_idx == used_dims[k]) {
          n.input_idx = static_cast<int>(k);
          break;
        }
      }
    }
  }
  sm.output_nodes = comp.output_nodes;
  sm.output_weights = comp.output_weights;
  sm.bias = comp.bias;

  const std::string sig = submech_structural_signature(sm, &sub_mechanisms_);
  for (const auto& existing : sub_mechanisms_) {
    if (submech_structural_signature(existing, &sub_mechanisms_) == sig) {
      return -1;
    }
  }
  const int new_id = static_cast<int>(sub_mechanisms_.size());
  sub_mechanisms_.push_back(std::move(sm));
  return new_id;
}

InventionReport MechanismSynthesizer::invent_mechanism(const std::vector<math::Vector>& xs,
                                                       const std::vector<double>& targets,
                                                       std::uint64_t seed,
                                                       double baseline_cv_hint,
                                                       bool allow_gate_and_compose,
                                                       std::size_t max_generations,
                                                       std::size_t pop_size,
                                                       double baseline_shell_hint) {
  InventionReport rep;
  const std::size_t N = xs.size();
  if (N != targets.size() || N < 10 || xs[0].empty()) {
    return rep;
  }
  const std::size_t D = xs[0].size();
  math::DeterministicRng rng(seed);

  double my = 0.0;
  for (double y : targets) my += y;
  my /= static_cast<double>(N);
  double base_var = 0.0;
  for (double y : targets) base_var += (y - my) * (y - my);
  base_var = std::max(1e-8, base_var / static_cast<double>(N));
  const double base_ref = (baseline_cv_hint > 0.0) ? baseline_cv_hint : base_var;
  const double base_shell_ref = (baseline_shell_hint > 0.0) ? baseline_shell_hint : base_ref;

  rep.baseline_cv_mse = base_ref;
  rep.baseline_shell_mse = base_shell_ref;

  // Profile target structure per feature: linear corr + binned eta^2 + conditional median split gain
  std::vector<std::pair<double, int>> dim_scores;
  for (std::size_t d = 0; d < D; ++d) {
    double md = 0.0, lo = xs[0][d], hi = xs[0][d];
    for (std::size_t i = 0; i < N; ++i) {
      md += xs[i][d];
      lo = std::min(lo, xs[i][d]);
      hi = std::max(hi, xs[i][d]);
    }
    md /= static_cast<double>(N);
    double cov = 0.0, vd = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const double dd = xs[i][d] - md;
      cov += dd * (targets[i] - my);
      vd += dd * dd;
    }
    const double lin_r2 = (vd > 1e-12) ? ((cov * cov) / (vd * base_var * static_cast<double>(N))) : 0.0;
    double eta2 = 0.0;
    if (hi - lo > 1e-9 && N >= 12) {
      constexpr std::size_t B = 6;
      std::array<double, B> bsum{};
      std::array<std::size_t, B> bcnt{};
      for (std::size_t i = 0; i < N; ++i) {
        const std::size_t b = std::min<std::size_t>(
            B - 1, static_cast<std::size_t>(((xs[i][d] - lo) / (hi - lo)) * static_cast<double>(B)));
        bsum[b] += targets[i];
        ++bcnt[b];
      }
      double ssb = 0.0;
      for (std::size_t b = 0; b < B; ++b) {
        if (bcnt[b] == 0) continue;
        const double mb = bsum[b] / static_cast<double>(bcnt[b]);
        ssb += static_cast<double>(bcnt[b]) * (mb - my) * (mb - my);
      }
      eta2 = std::clamp(ssb / (base_var * static_cast<double>(N)), 0.0, 1.0);
    }
    dim_scores.emplace_back(std::max(lin_r2, eta2), static_cast<int>(d));
  }
  std::sort(dim_scores.begin(), dim_scores.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<int> ranked_dims;
  for (const auto& p : dim_scores) ranked_dims.push_back(p.second);

  struct EvalCand {
    ComputationGraph g;
    double kfold_cv = std::numeric_limits<double>::infinity();
    double shell_ood = std::numeric_limits<double>::infinity();
    double train_mse = std::numeric_limits<double>::infinity();
    double fitness = std::numeric_limits<double>::infinity();
  };

  auto eval_cand = [&](ComputationGraph g, bool do_adam) -> EvalCand {
    EvalCand ec;
    ec.g = compact_graph(g);
    if (do_adam) {
      std::vector<std::size_t> all_idx(N);
      std::iota(all_idx.begin(), all_idx.end(), 0);
      optimize_graph_adam(ec.g, xs, targets, all_idx, &sub_mechanisms_, 18);
    }
    compute_dual_cv(ec.g, xs, targets, &sub_mechanisms_, ec.kfold_cv, ec.shell_ood, ec.train_mse);
    if (!std::isfinite(ec.kfold_cv) || !std::isfinite(ec.shell_ood)) {
      return ec;
    }
    const double comp = graph_complexity_penalty(ec.g);
    const double gen_blend = 0.58 * ec.kfold_cv + 0.42 * ec.shell_ood;
    ec.fitness = static_cast<double>(N) * std::log(std::max(gen_blend, 1e-12)) +
                 0.90 * comp * std::log(static_cast<double>(N));
    return ec;
  };

  std::vector<EvalCand> pop;
  pop.reserve(pop_size);

  // Diverse structural seeds: Gate regimes, SubMechanism composition, shared fan-out DAGs, random DAGs
  if (allow_gate_and_compose) {
    for (int k = 0; k < 4; ++k) {
      pop.push_back(eval_cand(build_seed_graph(D, ranked_dims, 0, true, &sub_mechanisms_, rng), false));
    }
    if (!sub_mechanisms_.empty()) {
      for (int k = 0; k < 4; ++k) {
        pop.push_back(eval_cand(build_seed_graph(D, ranked_dims, 1, true, &sub_mechanisms_, rng), false));
      }
    }
  }
  for (int k = 0; k < 6; ++k) {
    pop.push_back(eval_cand(build_seed_graph(D, ranked_dims, 2, allow_gate_and_compose, &sub_mechanisms_, rng), false));
  }
  // Seed pairwise interaction + elementary op combinations on top ranked dims
  for (std::size_t i = 0; i < std::min<std::size_t>(3, ranked_dims.size()) && pop.size() + 2 < pop_size; ++i) {
    for (std::size_t j = i; j < std::min<std::size_t>(3, ranked_dims.size()) && pop.size() + 2 < pop_size; ++j) {
      ComputationGraph pg;
      pg.arity = D;
      pg.nodes.push_back(CompNode{CompOp::Input, ranked_dims[i], {-1, -1, -1, -1}, 0, 1.0, 0.0});
      pg.nodes.push_back(CompNode{CompOp::Input, ranked_dims[j], {-1, -1, -1, -1}, 0, 1.0, 0.0});
      pg.nodes.push_back(CompNode{CompOp::Mul, 0, {0, 1, -1, -1}, 2, 1.0, 0.0});
      pg.nodes.push_back(CompNode{CompOp::Sin, 0, {2, -1, -1, -1}, 1, 1.0, 0.0});
      pg.output_nodes = {3};
      pop.push_back(eval_cand(pg, false));
    }
  }
  while (pop.size() < pop_size) {
    pop.push_back(eval_cand(build_seed_graph(D, ranked_dims, 3, allow_gate_and_compose, &sub_mechanisms_, rng), false));
  }

  for (std::size_t gen = 0; gen < max_generations; ++gen) {
    std::sort(pop.begin(), pop.end(), [](const EvalCand& a, const EvalCand& b) {
      return a.fitness < b.fitness;
    });
    const std::size_t refine_k = std::min<std::size_t>(4, pop.size());
    for (std::size_t i = 0; i < refine_k; ++i) {
      pop[i] = eval_cand(pop[i].g, true);
    }
    std::sort(pop.begin(), pop.end(), [](const EvalCand& a, const EvalCand& b) {
      return a.fitness < b.fitness;
    });
    if (gen + 1 == max_generations || (pop[0].kfold_cv < 1e-5 && pop[0].shell_ood < 2e-5)) {
      break;
    }

    std::vector<EvalCand> next;
    next.reserve(pop_size);
    const std::size_t elites = std::min<std::size_t>(6, pop_size / 4);
    for (std::size_t i = 0; i < elites; ++i) next.push_back(pop[i]);

    while (next.size() < pop_size) {
      auto pick = [&]() -> const ComputationGraph& {
        const std::size_t a = static_cast<std::size_t>(rng.next_u64() % (pop_size / 2));
        const std::size_t b = static_cast<std::size_t>(rng.next_u64() % (pop_size / 2));
        return (pop[a].fitness <= pop[b].fitness) ? pop[a].g : pop[b].g;
      };
      ComputationGraph child;
      const double u = rng.uniform01();
      if (u < 0.30) {
        child = crossover_graphs(pick(), pick(), rng);
      } else if (u < 0.88) {
        child = mutate_graph(pick(), D, allow_gate_and_compose, &sub_mechanisms_, rng);
      } else {
        child = build_seed_graph(D, ranked_dims, 3, allow_gate_and_compose, &sub_mechanisms_, rng);
      }
      next.push_back(eval_cand(child, false));
    }
    pop = std::move(next);
  }

  std::sort(pop.begin(), pop.end(), [](const EvalCand& a, const EvalCand& b) {
    return a.fitness < b.fitness;
  });

  if (pop.empty() || !std::isfinite(pop[0].kfold_cv)) {
    return rep;
  }

  // Causal Ablation Pruning on the best evolved DAG
  double pruned_dual = 0.0;
  ComputationGraph best_g =
      prune_noncausal_nodes(pop[0].g, xs, targets, &sub_mechanisms_, pruned_dual);
  std::vector<std::size_t> all_idx(N);
  std::iota(all_idx.begin(), all_idx.end(), 0);
  optimize_graph_adam(best_g, xs, targets, all_idx, &sub_mechanisms_, 32);

  double fin_kf = 0.0, fin_sh = 0.0, fin_tr = 0.0;
  compute_dual_cv(best_g, xs, targets, &sub_mechanisms_, fin_kf, fin_sh, fin_tr);
  if (!std::isfinite(fin_kf) || !std::isfinite(fin_sh)) {
    return rep;
  }

  // Three-way Causal Verification:
  // 1) Must beat random DAG wiring baseline of matched complexity
  double rand_best_dual = std::numeric_limits<double>::infinity();
  for (int r = 0; r < 6; ++r) {
    ComputationGraph rg = build_seed_graph(D, ranked_dims, 3, false, nullptr, rng);
    double rkf = 0.0, rsh = 0.0, rtr = 0.0;
    compute_dual_cv(rg, xs, targets, &sub_mechanisms_, rkf, rsh, rtr);
    if (std::isfinite(rkf) && std::isfinite(rsh)) {
      rand_best_dual = std::min(rand_best_dual, 0.58 * rkf + 0.42 * rsh);
    }
  }
  const double inv_dual = 0.58 * fin_kf + 0.42 * fin_sh;

  // 2) Single-node structural ablation delta (remove most downstream intermediate node)
  double abl_kf = base_ref, abl_sh = base_ref;
  if (best_g.nodes.size() >= 3) {
    int target_rm = -1;
    for (std::size_t i = best_g.nodes.size(); i-- > 0;) {
      if (best_g.nodes[i].op != CompOp::Input && best_g.nodes[i].op != CompOp::Const &&
          best_g.nodes[i].num_inputs >= 1 && best_g.nodes[i].inputs[0] >= 0) {
        target_rm = static_cast<int>(i);
        break;
      }
    }
    if (target_rm >= 0) {
      ComputationGraph abl_g = best_g;
      const int rep_with = abl_g.nodes[static_cast<std::size_t>(target_rm)].inputs[0];
      for (std::size_t j = static_cast<std::size_t>(target_rm) + 1; j < abl_g.nodes.size(); ++j) {
        for (std::size_t k = 0; k < abl_g.nodes[j].num_inputs; ++k) {
          if (abl_g.nodes[j].inputs[k] == target_rm) abl_g.nodes[j].inputs[k] = rep_with;
        }
      }
      for (int& o : abl_g.output_nodes) {
        if (o == target_rm) o = rep_with;
      }
      abl_g = compact_graph(abl_g);
      double atr = 0.0;
      compute_dual_cv(abl_g, xs, targets, &sub_mechanisms_, abl_kf, abl_sh, atr);
    }
  }

  rep.invented = true;
  rep.invented_cv_mse = fin_kf;
  rep.invented_shell_mse = fin_sh;
  rep.random_wiring_cv_mse = rand_best_dual;
  rep.ablated_cv_mse = std::isfinite(abl_kf) ? abl_kf : base_ref;
  rep.ablated_shell_mse = std::isfinite(abl_sh) ? abl_sh : base_ref;
  rep.node_count = best_g.active_node_count();
  rep.fanout_reuses = best_g.fanout_reuse_count();
  rep.gates_used = best_g.gate_count();
  rep.submech_reuses = best_g.submech_call_count();
  rep.best_graph = best_g;

  const bool beats_base =
      (fin_kf < base_ref * 0.86) && (fin_sh < base_shell_ref * 0.96 || fin_sh < 0.02 * base_var);
  const bool beats_rand = (inv_dual <= rand_best_dual * 0.98 + 1e-6);
  rep.accepted = beats_base && beats_rand;

  std::ostringstream ch;
  ch << "evolved_dag(nodes=" << rep.node_count << ", fanout=" << rep.fanout_reuses
     << ", gates=" << rep.gates_used << ", submech=" << rep.submech_reuses
     << ", dual=" << inv_dual << ", rand_best=" << rand_best_dual << ")";
  rep.construction_history = ch.str();
  rep.rationale = rep.accepted
                      ? "Compositional DAG passed interior 4-fold CV, boundary-shell OOD, and random-wiring checks"
                      : "Candidate DAG failed causal generalization margin over baseline/random wiring";

  // Update reuse counters on invoked SubMechanisms when accepted
  if (rep.accepted) {
    for (const auto& n : best_g.nodes) {
      if (n.op == CompOp::SubMechCall && n.input_idx >= 0 &&
          static_cast<std::size_t>(n.input_idx) < sub_mechanisms_.size()) {
        sub_mechanisms_[static_cast<std::size_t>(n.input_idx)].reuse_count += 1;
      }
    }
    if (accepted_graphs_.size() < 32) {
      accepted_graphs_.push_back(best_g);
    }
    if (fin_kf < 0.15 * base_var && fin_sh < 0.30 * base_var) {
      extract_submechanism(best_g, inv_dual, rep.construction_history, 16);
    }
  }

  if (records_.size() < 64) {
    InventionRecord rec;
    rec.id = records_.size();
    rec.structural_desc = best_g.to_string(&sub_mechanisms_);
    rec.construction_history = rep.construction_history;
    rec.rationale = rep.rationale;
    rec.complexity_cost = rep.node_count;
    rec.fanout_reuses = rep.fanout_reuses;
    rec.gates_used = rep.gates_used;
    rec.submech_reuses = rep.submech_reuses;
    rec.baseline_score = base_ref;
    rec.cv_score = fin_kf;
    rec.ood_shell_score = fin_sh;
    rec.random_wiring_score = rand_best_dual;
    rec.ablated_score = 0.58 * rep.ablated_cv_mse + 0.42 * rep.ablated_shell_mse;
    rec.accepted = rep.accepted;
    rec.retained = rep.accepted;
    records_.push_back(std::move(rec));
  }
  return rep;
}

}  // namespace redqueen::reasoning
