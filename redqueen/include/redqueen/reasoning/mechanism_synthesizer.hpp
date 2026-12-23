#pragma once

#include "redqueen/math/tensor.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::reasoning {

enum class CompOp : std::uint8_t {
  Input = 0,
  Const,
  Add,
  Sub,
  Mul,
  DivSafe,
  Sin,
  Cos,
  Tanh,
  ExpClip,
  Sq,
  SqrtAbs,
  Log1pAbs,
  Recip1pSq,
  Abs,
  Gate,        // sigma(param_a * (c - param_b)) * a + (1 - sigma(...)) * b; inputs = {c, a, b}
  SubMechCall  // Calls sub_mechanisms_[input_idx] with inputs[0..num_inputs-1]
};

struct CompNode {
  CompOp op = CompOp::Input;
  int input_idx = 0;  // Input feature dim for Input; sub-mechanism index for SubMechCall
  std::array<int, 4> inputs{{-1, -1, -1, -1}};
  std::uint8_t num_inputs = 0;
  double param_a = 1.0;  // Scalar value for Const; sharpness for Gate
  double param_b = 0.0;  // Threshold shift for Gate
};

struct SubMechanism {
  std::size_t id = 0;
  std::size_t arity = 1;
  std::vector<CompNode> nodes;
  std::vector<int> output_nodes;
  std::vector<double> output_weights;
  double bias = 0.0;
  std::string name;
  std::string origin;
  double generalization_score = 0.0;
  std::size_t reuse_count = 0;

  double eval(const double* args, std::size_t n_args,
              const std::vector<SubMechanism>* lib = nullptr, int depth = 0) const noexcept;
  std::string to_string(const std::vector<SubMechanism>* lib = nullptr) const;
};

struct ComputationGraph {
  std::vector<CompNode> nodes;
  std::vector<int> output_nodes;
  std::vector<double> output_weights;
  double bias = 0.0;
  std::size_t arity = 0;

  double eval(const double* xs, std::size_t n_dims,
              const std::vector<SubMechanism>* lib = nullptr, int depth = 0) const noexcept;
  double eval_mv(const math::Vector& xs,
                 const std::vector<SubMechanism>* lib = nullptr) const noexcept;

  std::size_t active_node_count() const noexcept;
  std::size_t param_count() const noexcept;
  std::size_t fanout_reuse_count() const noexcept;
  std::size_t gate_count() const noexcept;
  std::size_t submech_call_count() const noexcept;
  std::string to_string(const std::vector<SubMechanism>* lib = nullptr) const;
};

struct InventionRecord {
  std::size_t id = 0;
  std::string structural_desc;
  std::string construction_history;
  std::string rationale;
  std::size_t complexity_cost = 0;
  std::size_t fanout_reuses = 0;
  std::size_t gates_used = 0;
  std::size_t submech_reuses = 0;
  double baseline_score = 0.0;
  double cv_score = 0.0;
  double ood_shell_score = 0.0;
  double random_wiring_score = 0.0;
  double ablated_score = 0.0;
  bool accepted = false;
  bool retained = false;
};

struct InventionReport {
  bool invented = false;
  bool accepted = false;
  double baseline_cv_mse = 0.0;
  double baseline_shell_mse = 0.0;
  double invented_cv_mse = 0.0;
  double invented_shell_mse = 0.0;
  double random_wiring_cv_mse = 0.0;
  double ablated_cv_mse = 0.0;
  double ablated_shell_mse = 0.0;
  std::size_t node_count = 0;
  std::size_t fanout_reuses = 0;
  std::size_t gates_used = 0;
  std::size_t submech_reuses = 0;
  std::string rationale;
  std::string construction_history;
  ComputationGraph best_graph;
};

// Open-Ended Compositional Computation-DAG Mechanism Synthesizer:
// - Arbitrary DAG topology with shared fan-out intermediate nodes
// - Conditional regime switching (Gate) + arithmetic/elementary primitives
// - Multi-arity SubMechanism library extraction & compositional invocation
// - Exact DAG reverse-mode Adam parameter tuning + closed-form ridge readout
// - Dual Generalization Gate (4-fold CV + Leave-Extreme-Out Boundary-Shell Extrapolation)
// - Causal Verification against baseline, random DAG wiring, and structural ablation
class MechanismSynthesizer {
 public:
  MechanismSynthesizer() = default;

  // Evaluates 4-fold interior CV, Leave-Extreme-Out boundary-shell extrapolation MSE,
  // and full training MSE using linear ridge refit on the graph's output heads.
  static void compute_dual_cv(const ComputationGraph& g,
                              const std::vector<math::Vector>& xs,
                              const std::vector<double>& ys,
                              const std::vector<SubMechanism>* lib,
                              double& out_kfold_cv,
                              double& out_shell_ood,
                              double& out_train_mse);

  // Invents and verifies a compositional ComputationGraph mechanism over (xs, targets).
  // When allow_gate_and_compose=true, permits conditional Gate nodes and SubMechanism reuse.
  InventionReport invent_mechanism(const std::vector<math::Vector>& xs,
                                   const std::vector<double>& targets,
                                   std::uint64_t seed,
                                   double baseline_cv_hint = -1.0,
                                   bool allow_gate_and_compose = true,
                                   std::size_t max_generations = 22,
                                   std::size_t pop_size = 56,
                                   double baseline_shell_hint = -1.0);

  // Abstracts useful multi-arity subgraph from a validated ComputationGraph into sub_mechanisms_.
  int extract_submechanism(const ComputationGraph& graph,
                           double gen_score,
                           const std::string& origin,
                           std::size_t max_library = 16);

  const std::vector<SubMechanism>& sub_mechanisms() const noexcept { return sub_mechanisms_; }
  const std::vector<ComputationGraph>& accepted_graphs() const noexcept { return accepted_graphs_; }
  const std::vector<InventionRecord>& records() const noexcept { return records_; }
  void clear_library() {
    sub_mechanisms_.clear();
    accepted_graphs_.clear();
    records_.clear();
  }

 private:
  std::vector<SubMechanism> sub_mechanisms_;
  std::vector<ComputationGraph> accepted_graphs_;
  std::vector<InventionRecord> records_;
};

}  // namespace redqueen::reasoning
