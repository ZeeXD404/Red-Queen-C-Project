#include "redqueen/core/fingerprint.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace redqueen;
using redqueen::engine::DeliberationInput;
using redqueen::engine::DeliberationResult;
using redqueen::engine::DecisionStage;
using redqueen::engine::DecisionTrace;
using redqueen::engine::RedQueenAgent;
using redqueen::engine::RedQueenConfig;
using redqueen::math::Vector;
using redqueen::reasoning::AbstentionDecision;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& id, const std::string& desc,
           const std::string& detail = "") {
  if (cond) {
    ++g_passed;
    std::cout << "[PASS] " << id << " " << desc;
  } else {
    ++g_failed;
    std::cout << "[FAIL] " << id << " " << desc;
  }
  if (!detail.empty()) {
    std::cout << " (" << detail << ")";
  }
  std::cout << "\n";
}

Vector make_vec(std::initializer_list<double> vals) {
  Vector v(vals.size(), 0.0);
  std::size_t i = 0;
  for (double x : vals) v[i++] = x;
  return v;
}

double vec_mse(const Vector& a, const Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(n);
}

double vec_l2_diff(const Vector& a, const Vector& b) {
  const std::size_t n = std::max(a.size(), b.size());
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double va = (i < a.size()) ? a[i] : 0.0;
    const double vb = (i < b.size()) ? b[i] : 0.0;
    const double d = va - vb;
    s += d * d;
  }
  return std::sqrt(s);
}

double vec_l2(const Vector& a) {
  double s = 0.0;
  for (double v : a.span()) s += v * v;
  return std::sqrt(s);
}

bool vec_bit_exact(const Vector& a, const Vector& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    std::uint64_t ua = 0;
    std::uint64_t ub = 0;
    std::memcpy(&ua, &a[i], sizeof(double));
    std::memcpy(&ub, &b[i], sizeof(double));
    if (ua != ub) return false;
  }
  return true;
}

bool double_bit_exact(double a, double b) {
  std::uint64_t ua = 0;
  std::uint64_t ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

RedQueenConfig make_base_cfg(std::uint64_t seed = 2026632ULL) {
  RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.latent_dim = 12;
  cfg.action_dim = 2;
  cfg.vsa_dim = 1024;
  cfg.wm_slots = 8;
  cfg.wm_dim = 8;
  cfg.spike_hidden_dim = 24;
  cfg.pc_hidden_dim = 16;
  cfg.wm_det_dim = 16;
  cfg.wm_stoch_dim = 6;
  cfg.meta_init_rep_dim = 4;
  cfg.meta_max_rep_dim = 16;
  cfg.seed = seed;
  return cfg;
}

Vector linear_rule_A(const Vector& x) {
  return make_vec({
      0.85 * x[0] - 0.35 * x[1] + 0.20,
      0.50 * x[1] + 0.45 * x[2] - 0.15,
      -0.40 * x[2] + 0.70 * x[3] + 0.10,
      0.65 * x[0] + 0.30 * x[3] - 0.05,
  });
}

Vector linear_rule_B(const Vector& x) {
  return make_vec({
      -0.90 * x[0] + 0.40 * x[1] - 0.50,
      -0.60 * x[1] - 0.45 * x[2] + 0.40,
      0.55 * x[2] - 0.75 * x[3] - 0.30,
      -0.70 * x[0] - 0.35 * x[3] + 0.45,
  });
}

std::string resolve_logs_path(const std::string& filename) {
  std::ifstream probe("Makefile");
  if (probe.good()) return "logs/" + filename;
  return "redqueen/logs/" + filename;
}

void warm_agent_on_rule_A(RedQueenAgent& agent, int steps) {
  for (int i = 0; i < steps; ++i) {
    const double t = 0.25 * static_cast<double>(i);
    Vector obs = make_vec({
        std::sin(t),
        std::cos(0.7 * t),
        0.6 * std::sin(1.3 * t + 0.4),
        0.5 * std::cos(0.5 * t - 0.3),
    });
    Vector tgt = linear_rule_A(obs);
    DeliberationInput in;
    in.observation = obs;
    in.target = tgt;
    in.dt = 0.1;
    in.base_lr = 0.03;
    in.enable_plasticity = true;
    in.allow_hypothesis_reasoning = true;
    in.apply_reasoning_to_decision = true;
    agent.deliberate_step(in);
  }
}

}  // namespace

int main() {
  std::cout << "=== Stage 6.3.2 Closed-Loop Cognitive Integration & Verification Suite ===\n";

  // --------------------------------------------------------------------------
  // CL-01: Closed-loop influence on prediction, strategy allocation, and MSE
  // --------------------------------------------------------------------------
  double cl01_reason_mse_sum = 0.0;
  double cl01_baseline_mse_sum = 0.0;
  int cl01_reason_applied_count = 0;
  int cl01_decision_changed_count = 0;
  double max_pred_delta_l2 = 0.0;
  double max_gain_delta_l2 = 0.0;

  {
    RedQueenAgent agent(make_base_cfg(63201ULL));
    warm_agent_on_rule_A(agent, 22);

    // Evaluate generalization on unseen rule_A points while reasoning feeds closed-loop decisions.
    for (int k = 0; k < 10; ++k) {
      const double u = 0.17 * static_cast<double>(k + 1);
      Vector obs = make_vec({
          0.9 * std::cos(u),
          -0.8 * std::sin(u * 1.1),
          0.7 * std::cos(u * 0.6 + 0.5),
          -0.6 * std::sin(u * 0.8 - 0.2),
      });
      Vector tgt = linear_rule_A(obs);
      DeliberationInput in;
      in.observation = obs;
      in.target = tgt;
      in.dt = 0.1;
      in.base_lr = 0.025;
      in.enable_plasticity = true;
      in.allow_hypothesis_reasoning = true;
      in.apply_reasoning_to_decision = true;
      in.reasoning_prediction_max_weight = 0.85;

      DeliberationResult r = agent.deliberate_step(in);
      const double base_mse = vec_mse(r.baseline_prediction, tgt);
      const double res_mse = r.pre_outcome_prediction_mse;
      cl01_baseline_mse_sum += base_mse;
      cl01_reason_mse_sum += res_mse;
      if (r.reasoning_applied_to_decision) ++cl01_reason_applied_count;
      if (r.decision_changed) ++cl01_decision_changed_count;
      max_pred_delta_l2 = std::max(max_pred_delta_l2, vec_l2_diff(r.output_prediction, r.baseline_prediction));
      max_gain_delta_l2 = std::max(max_gain_delta_l2, vec_l2_diff(r.strategy_gains, r.baseline_strategy_gains));

      std::string err;
      const bool valid = RedQueenAgent::validate_decision_trace(
          agent.last_decision_trace(), &agent.hypothesis_engine(), &err);
      if (!valid) {
        check(false, "CL-01T", "Trace valid during closed-loop run", err);
      }
    }
  }

  check(cl01_reason_applied_count == 10, "CL-01a",
        "Reasoning applied to every novel closed-loop step",
        "applied=" + std::to_string(cl01_reason_applied_count) + "/10");
  check(cl01_decision_changed_count >= 8 && max_pred_delta_l2 > 1e-3 && max_gain_delta_l2 > 1e-3,
        "CL-01b",
        "HypothesisEngine measurably changes both output_prediction and strategy_gains",
        "changed=" + std::to_string(cl01_decision_changed_count) +
            " max_dpred=" + std::to_string(max_pred_delta_l2) +
            " max_dgain=" + std::to_string(max_gain_delta_l2));
  check(cl01_reason_mse_sum < cl01_baseline_mse_sum, "CL-01c",
        "Closed-loop reasoning reduces pre-outcome prediction MSE below baseline counterfactual",
        "reason_mse_sum=" + std::to_string(cl01_reason_mse_sum) +
            " baseline_mse_sum=" + std::to_string(cl01_baseline_mse_sum));

  // --------------------------------------------------------------------------
  // CL-02: Zero target leakage invariance (Y1 vs Y2 vs empty target)
  // --------------------------------------------------------------------------
  bool cl02_pre_outcome_identical = true;
  bool cl02_post_outcome_differs = false;
  bool cl02_traces_valid = true;
  std::string cl02_trace_err;

  {
    RedQueenAgent ag_y1(make_base_cfg(63202ULL));
    RedQueenAgent ag_y2(make_base_cfg(63202ULL));
    RedQueenAgent ag_empty(make_base_cfg(63202ULL));

    warm_agent_on_rule_A(ag_y1, 16);
    warm_agent_on_rule_A(ag_y2, 16);
    warm_agent_on_rule_A(ag_empty, 16);

    Vector probe_obs = make_vec({0.42, -0.33, 0.71, -0.19});
    Vector goal_obs = make_vec({0.95, 0.25, 0.40, -0.10});
    Vector prev_act = make_vec({0.1, -0.1});

    DeliberationInput in1;
    in1.observation = probe_obs;
    in1.target = make_vec({6.5, -7.2, 5.1, -4.8});
    in1.prev_action = prev_act;
    in1.goal_obs = goal_obs;
    in1.dt = 0.1;
    in1.base_lr = 0.03;
    in1.enable_plasticity = true;
    in1.allow_hypothesis_reasoning = true;
    in1.apply_reasoning_to_decision = true;

    DeliberationInput in2 = in1;
    in2.target = make_vec({-9.5, 8.4, -7.7, 9.1});

    DeliberationInput in3 = in1;
    in3.target = Vector{};

    DeliberationResult r1 = ag_y1.deliberate_step(in1);
    DeliberationResult r2 = ag_y2.deliberate_step(in2);
    DeliberationResult r3 = ag_empty.deliberate_step(in3);

    cl02_pre_outcome_identical =
        vec_bit_exact(r1.output_prediction, r2.output_prediction) &&
        vec_bit_exact(r1.output_prediction, r3.output_prediction) &&
        vec_bit_exact(r1.baseline_prediction, r2.baseline_prediction) &&
        vec_bit_exact(r1.baseline_prediction, r3.baseline_prediction) &&
        vec_bit_exact(r1.strategy_gains, r2.strategy_gains) &&
        vec_bit_exact(r1.strategy_gains, r3.strategy_gains) &&
        vec_bit_exact(r1.baseline_strategy_gains, r2.baseline_strategy_gains) &&
        vec_bit_exact(r1.planned_action, r2.planned_action) &&
        vec_bit_exact(r1.planned_action, r3.planned_action) &&
        vec_bit_exact(r1.baseline_action, r2.baseline_action) &&
        (r1.chosen_strategy == r2.chosen_strategy) &&
        (r1.chosen_strategy == r3.chosen_strategy) &&
        (r1.reasoning_invoked == r2.reasoning_invoked) &&
        (r1.reasoning_applied_to_decision == r2.reasoning_applied_to_decision) &&
        (r1.reasoning_decision == r2.reasoning_decision) &&
        (r1.reasoning_decision == r3.reasoning_decision) &&
        double_bit_exact(r1.reasoning_confidence, r2.reasoning_confidence) &&
        double_bit_exact(r1.reasoning_epistemic_uncertainty, r2.reasoning_epistemic_uncertainty) &&
        (r1.reasoning_winning_hyp_id == r2.reasoning_winning_hyp_id) &&
        (r1.reasoning_pending_pred_id == r2.reasoning_pending_pred_id) &&
        (r1.reasoning_pending_pred_id == r3.reasoning_pending_pred_id) &&
        (r1.decision_changed == r2.decision_changed) &&
        (r1.decision_abstention_applied == r2.decision_abstention_applied) &&
        (r1.action_deferred == r2.action_deferred) &&
        (r1.decision_change_reason == r2.decision_change_reason) &&
        vec_bit_exact(r1.decision_trace.final_prediction, r2.decision_trace.final_prediction) &&
        vec_bit_exact(r1.decision_trace.selected_action, r2.decision_trace.selected_action) &&
        (r1.decision_trace.evidence_refs == r2.decision_trace.evidence_refs) &&
        (r1.decision_trace.winning_hypothesis_id == r2.decision_trace.winning_hypothesis_id);

    cl02_post_outcome_differs =
        (std::abs(r1.pre_outcome_prediction_mse - r2.pre_outcome_prediction_mse) > 1.0) &&
        (r1.resolved_prediction_mse > 0.0) && (r2.resolved_prediction_mse > 0.0) &&
        (r3.resolved_prediction_mse < 0.0) &&
        !r1.decision_trace.outcome_evidence_refs.empty() &&
        !r2.decision_trace.outcome_evidence_refs.empty() &&
        r3.decision_trace.outcome_evidence_refs.empty();

    std::string e1, e2, e3;
    cl02_traces_valid =
        RedQueenAgent::validate_decision_trace(r1.decision_trace, &ag_y1.hypothesis_engine(), &e1) &&
        RedQueenAgent::validate_decision_trace(r2.decision_trace, &ag_y2.hypothesis_engine(), &e2) &&
        RedQueenAgent::validate_decision_trace(r3.decision_trace, &ag_empty.hypothesis_engine(), &e3);
    cl02_trace_err = e1 + " | " + e2 + " | " + e3;
  }

  check(cl02_pre_outcome_identical, "CL-02a",
        "Pre-outcome decisions/predictions/actions/traces are bit-exact invariant to future target (Y1 vs Y2 vs empty)");
  check(cl02_post_outcome_differs, "CL-02b",
        "Post-outcome resolution MSE and outcome_evidence_refs reflect supplied targets cleanly");
  check(cl02_traces_valid, "CL-02c",
        "All three invariant-test traces pass validate_decision_trace()", cl02_trace_err);

  // --------------------------------------------------------------------------
  // CL-03: Safe Epistemic Abstention & Action Deferral Policy
  // --------------------------------------------------------------------------
  bool ood_abstained_and_deferred = false;
  bool ood_action_scaled = false;
  bool conflict_abstained_and_deferred = false;
  bool ambiguous_abstained_and_deferred = false;
  bool noise_abstained_and_deferred = false;
  bool cold_start_nonblocking_default = false;
  bool cold_start_defer_opt_works = false;

  // CL-03a: OOD deferral & action scaling + g_mem damping
  {
    RedQueenAgent ag_ood(make_base_cfg(63203ULL));
    warm_agent_on_rule_A(ag_ood, 20);

    DeliberationInput ood_in;
    ood_in.observation = make_vec({25.0, -25.0, 22.0, -21.0});
    ood_in.goal_obs = make_vec({1.0, 1.0, 1.0, 1.0});
    ood_in.prev_action = make_vec({0.2, -0.2});
    ood_in.dt = 0.1;
    ood_in.base_lr = 0.02;
    ood_in.allow_hypothesis_reasoning = true;
    ood_in.apply_reasoning_to_decision = true;
    ood_in.allow_decision_deferral = true;
    ood_in.safe_abstention_action_scale = 0.25;

    DeliberationResult r = ag_ood.deliberate_step(ood_in);
    const double base_act_norm = vec_l2(r.baseline_action);
    const double final_act_norm = vec_l2(r.planned_action);
    ood_abstained_and_deferred =
        (r.reasoning_decision == AbstentionDecision::OutOfDistribution) &&
        r.decision_abstention_applied && r.action_deferred && r.info_requested &&
        (r.strategy_gains[0] <= r.baseline_strategy_gains[0] + 1e-9);
    ood_action_scaled =
        (base_act_norm > 1e-4) &&
        (std::abs(final_act_norm - 0.25 * base_act_norm) < 1e-6);
  }

  // CL-03b: ContradictoryEvidence deferral & memory attenuation
  {
    RedQueenAgent ag_conf(make_base_cfg(63204ULL));
    warm_agent_on_rule_A(ag_conf, 14);
    Vector conf_obs = make_vec({0.5, 0.5, -0.5, -0.5});
    Vector y_pos = make_vec({3.0, 3.0, 3.0, 3.0});
    Vector y_neg = make_vec({-3.0, -3.0, -3.0, -3.0});
    ag_conf.store_working_memory_context(conf_obs, y_pos, 1.0, 1.5, 0.9);
    ag_conf.store_working_memory_context(conf_obs, y_neg, 1.0, 1.5, 0.9);
    ag_conf.ltm().hippocampus_mut().store_episodic_with_meta(
        conf_obs, y_pos, 1.0, 1001ULL, 0.95, "test_conflict_a");
    ag_conf.ltm().hippocampus_mut().store_episodic_with_meta(
        conf_obs, y_neg, 1.0, 1002ULL, 0.95, "test_conflict_b");

    // Feed conflicting outcome evidence into HypothesisEngine directly via real steps
    for (int i = 0; i < 4; ++i) {
      DeliberationInput step_in;
      step_in.observation = conf_obs;
      step_in.target = (i % 2 == 0) ? y_pos : y_neg;
      step_in.enable_plasticity = true;
      ag_conf.deliberate_step(step_in);
    }
    DeliberationInput q_in;
    q_in.observation = make_vec({0.501, 0.499, -0.501, -0.499});
    q_in.goal_obs = make_vec({1.0, 1.0, 0.0, 0.0});
    q_in.enable_plasticity = true;
    q_in.allow_hypothesis_reasoning = true;
    q_in.apply_reasoning_to_decision = true;
    q_in.allow_decision_deferral = true;
    DeliberationResult r = ag_conf.deliberate_step(q_in);
    conflict_abstained_and_deferred =
        r.decision_abstention_applied && r.action_deferred && r.info_requested &&
        r.decision_changed && (r.strategy_gains[0] <= r.baseline_strategy_gains[0] + 1e-9);
    if (!conflict_abstained_and_deferred) {
      std::cout << "  [diag CL-03b] dec=" << reasoning::abstention_decision_name(r.reasoning_decision)
                << " dam_conf=" << r.dam_conflict_detected
                << " wm_conf=" << r.wm_retrieval_conflict
                << " abst=" << r.decision_abstention_applied
                << " defer=" << r.action_deferred
                << " chg=" << r.decision_changed << "\n";
    }
  }

  // CL-03c: Ambiguous & NoiseSuspected safe abstention (via HypothesisEngine state)
  std::string cl03c_detail;
  {
    RedQueenAgent ag_amb(make_base_cfg(63205ULL));
    auto& he = ag_amb.hypothesis_engine();
    Vector xA = make_vec({1.5, 0.0, 0.0, 0.0});
    Vector xB = make_vec({-1.5, 0.0, 0.0, 0.0});
    Vector yA = make_vec({2.5, 0.0, 0.0, 0.0});
    Vector yB = make_vec({-2.5, 0.0, 0.0, 0.0});
    he.create_hypothesis_from_observation(xA, yA, 1, "obs", "derived", 0, 0.5, 11ULL);
    he.create_hypothesis_from_observation(xB, yB, 2, "obs", "derived", 0, 0.5, 12ULL);
    for (int i = 0; i < 4; ++i) {
      Vector xiA = make_vec({1.5 + 0.02 * i, 0.02 * i, 0.0, 0.0});
      Vector xiB = make_vec({-1.5 - 0.02 * i, -0.02 * i, 0.0, 0.0});
      he.observe_outcome(3 + static_cast<std::uint64_t>(2 * i), xiA, yA,
                         "srcA_" + std::to_string(i), "grpA_" + std::to_string(i),
                         0.95, false, 100ULL + static_cast<std::uint64_t>(i));
      he.observe_outcome(4 + static_cast<std::uint64_t>(2 * i), xiB, yB,
                         "srcB_" + std::to_string(i), "grpB_" + std::to_string(i),
                         0.95, false, 200ULL + static_cast<std::uint64_t>(i));
    }
    DeliberationInput amb_in;
    amb_in.observation = make_vec({0.0, 0.0, 0.0, 0.0});
    amb_in.goal_obs = make_vec({1.0, 1.0, 1.0, 1.0});
    amb_in.allow_hypothesis_reasoning = true;
    amb_in.apply_reasoning_to_decision = true;
    amb_in.allow_decision_deferral = true;
    DeliberationResult r_amb = ag_amb.deliberate_step(amb_in);
    ambiguous_abstained_and_deferred =
        (r_amb.reasoning_decision == AbstentionDecision::Ambiguous) &&
        r_amb.decision_abstention_applied && r_amb.action_deferred && r_amb.info_requested;
    cl03c_detail += std::string("amb=") + reasoning::abstention_decision_name(r_amb.reasoning_decision);
  }

  {
    RedQueenAgent ag_noise(make_base_cfg(63206ULL));
    auto hcfg = ag_noise.hypothesis_engine().config();
    hcfg.noise_dominance_threshold = 0.25;
    ag_noise.hypothesis_engine().set_config(hcfg);
    for (int i = 0; i < 12; ++i) {
      Vector xi = make_vec({0.3 + 0.05 * ((i % 3) - 1), -0.1, 0.2, 0.4});
      const double sign = (i % 2 == 0) ? 1.0 : -1.0;
      ag_noise.hypothesis_engine().observe_outcome(
          static_cast<std::uint64_t>(i + 1), xi,
          make_vec({3.0 * sign, -2.5 * sign, 2.0 * sign, -3.0 * sign}),
          "noisy_" + std::to_string(i), "noise_grp_" + std::to_string(i),
          0.90, false, 500ULL + static_cast<std::uint64_t>(i));
    }
    DeliberationInput n_in;
    n_in.observation = make_vec({0.31, -0.09, 0.21, 0.39});
    n_in.goal_obs = make_vec({1.0, 0.0, 0.0, 0.0});
    n_in.allow_hypothesis_reasoning = true;
    n_in.apply_reasoning_to_decision = true;
    n_in.allow_decision_deferral = true;
    DeliberationResult r_noise = ag_noise.deliberate_step(n_in);
    noise_abstained_and_deferred =
        r_noise.reasoning_abstained && r_noise.decision_abstention_applied &&
        r_noise.action_deferred && r_noise.info_requested;
    cl03c_detail += std::string(" noise=") + reasoning::abstention_decision_name(r_noise.reasoning_decision);
  }


  // CL-03d: Cold-start InsufficientEvidence compatibility (non-blocking by default, opt-in defer)
  {
    RedQueenAgent ag_cs1(make_base_cfg(63207ULL));
    DeliberationInput cs_in;
    cs_in.observation = make_vec({0.2, 0.1, -0.1, 0.3});
    cs_in.goal_obs = make_vec({0.8, 0.5, 0.2, 0.4});
    cs_in.defer_action_on_insufficient_evidence = false;
    DeliberationResult r1 = ag_cs1.deliberate_step(cs_in);
    cold_start_nonblocking_default =
        (r1.reasoning_decision == AbstentionDecision::InsufficientEvidence) &&
        r1.info_requested && !r1.action_deferred && !r1.decision_abstention_applied &&
        vec_bit_exact(r1.planned_action, r1.baseline_action);

    RedQueenAgent ag_cs2(make_base_cfg(63207ULL));
    cs_in.defer_action_on_insufficient_evidence = true;
    DeliberationResult r2 = ag_cs2.deliberate_step(cs_in);
    cold_start_defer_opt_works =
        (r2.reasoning_decision == AbstentionDecision::InsufficientEvidence) &&
        r2.info_requested && r2.action_deferred && r2.decision_abstention_applied &&
        (vec_l2(r2.planned_action) < vec_l2(r2.baseline_action));
  }

  check(ood_abstained_and_deferred && ood_action_scaled, "CL-03a",
        "OOD triggers Safe Epistemic Abstention, g_mem damping, and exact action deferral scaling");
  check(conflict_abstained_and_deferred, "CL-03b",
        "Contradictory memory/evidence triggers abstention, action deferral, and decision change");
  check(ambiguous_abstained_and_deferred && noise_abstained_and_deferred, "CL-03c",
        "Ambiguity and noise triggers abstention and action deferral in closed loop",
        cl03c_detail);
  check(cold_start_nonblocking_default && cold_start_defer_opt_works, "CL-03d",
        "Cold-start InsufficientEvidence requests info cleanly without blocking default actions (opt-in deferral works)");

  // --------------------------------------------------------------------------
  // CL-04: Pre-outcome PendingPrediction -> Outcome Resolution & Next-Cycle Revision
  // --------------------------------------------------------------------------
  bool cl04_pending_resolved = false;
  bool cl04_shift_revised = false;
  bool cl04_adapted_lower_mse = false;
  double cl04_shift_mse = 0.0;
  double cl04_adapted_mse = 0.0;

  {
    RedQueenAgent ag_rev(make_base_cfg(63208ULL));
    warm_agent_on_rule_A(ag_rev, 24);

    // Abruptly switch ground-truth regime from Rule A to Rule B!
    std::size_t total_rev_events = 0;
    double max_shift_mse = 0.0;
    for (int k = 0; k < 24; ++k) {
      const double t = 0.23 * static_cast<double>(k + 1);
      Vector obs = make_vec({
          0.9 * std::sin(t),
          0.8 * std::cos(0.9 * t),
          0.7 * std::sin(1.1 * t + 0.3),
          0.6 * std::cos(0.6 * t),
      });
      Vector tgt = linear_rule_B(obs);
      DeliberationInput in;
      in.observation = obs;
      in.target = tgt;
      in.dt = 0.1;
      in.base_lr = 0.04;
      in.enable_plasticity = true;
      in.allow_hypothesis_reasoning = true;
      in.apply_reasoning_to_decision = true;

      DeliberationResult r = ag_rev.deliberate_step(in);
      max_shift_mse = std::max(max_shift_mse, r.pre_outcome_prediction_mse);
      if (k == 0) {
        cl04_shift_mse = r.pre_outcome_prediction_mse;
        const auto* pp = ag_rev.hypothesis_engine().find_pending_prediction(r.reasoning_pending_pred_id);
        cl04_pending_resolved = (r.reasoning_pending_pred_id != 0) && (pp != nullptr) && pp->resolved &&
                                (r.resolved_prediction_mse >= 0.0);
      }
      total_rev_events += r.reasoning_outcome_revisions;
      if (k >= 18) {
        cl04_adapted_mse += r.pre_outcome_prediction_mse / 6.0;
      }
    }
    cl04_shift_mse = std::max(cl04_shift_mse, max_shift_mse);
    cl04_shift_revised = (total_rev_events >= 1);
    cl04_adapted_lower_mse = (cl04_adapted_mse < cl04_shift_mse * 0.45);
  }

  check(cl04_pending_resolved && cl04_shift_revised, "CL-04a",
        "PendingPrediction resolves post-outcome and triggers hypothesis revision on regime shift",
        "shift_mse=" + std::to_string(cl04_shift_mse));
  check(cl04_adapted_lower_mse, "CL-04b",
        "Next-cycle closed-loop prediction adapts to shifted regime with lower pre-outcome MSE",
        "shift=" + std::to_string(cl04_shift_mse) + " -> adapted=" + std::to_string(cl04_adapted_mse));

  // --------------------------------------------------------------------------
  // CL-05: Causal Ablation Arm J (apply_reasoning_to_decision = false)
  // --------------------------------------------------------------------------
  bool arm_j_exact_baseline = false;
  bool arm_j_differs_from_active = false;
  bool arm_j_trace_valid = false;

  {
    RedQueenAgent ag_on(make_base_cfg(63209ULL));
    RedQueenAgent ag_off(make_base_cfg(63209ULL));
    warm_agent_on_rule_A(ag_on, 20);
    warm_agent_on_rule_A(ag_off, 20);

    Vector obs = make_vec({0.65, -0.45, 0.55, -0.35});
    Vector tgt = linear_rule_A(obs);

    DeliberationInput in_on;
    in_on.observation = obs;
    in_on.target = tgt;
    in_on.goal_obs = make_vec({1.0, 0.5, 0.5, 0.2});
    in_on.apply_reasoning_to_decision = true;

    DeliberationInput in_off = in_on;
    in_off.apply_reasoning_to_decision = false;

    DeliberationResult r_on = ag_on.deliberate_step(in_on);
    DeliberationResult r_off = ag_off.deliberate_step(in_off);

    arm_j_exact_baseline =
        r_off.reasoning_invoked && !r_off.reasoning_applied_to_decision &&
        !r_off.decision_changed && !r_off.decision_abstention_applied && !r_off.action_deferred &&
        (r_off.decision_change_reason == "ablation_arm_j_reasoning_disabled") &&
        vec_bit_exact(r_off.output_prediction, r_off.baseline_prediction) &&
        vec_bit_exact(r_off.strategy_gains, r_off.baseline_strategy_gains) &&
        vec_bit_exact(r_off.planned_action, r_off.baseline_action) &&
        (r_off.chosen_strategy == r_off.baseline_chosen_strategy);

    arm_j_differs_from_active =
        r_on.reasoning_applied_to_decision &&
        (vec_l2_diff(r_on.output_prediction, r_off.output_prediction) > 1e-4);

    std::string err;
    arm_j_trace_valid = RedQueenAgent::validate_decision_trace(
        r_off.decision_trace, &ag_off.hypothesis_engine(), &err);
  }

  check(arm_j_exact_baseline && arm_j_differs_from_active && arm_j_trace_valid, "CL-05",
        "Ablation Arm J isolates decision from HypothesisEngine while keeping valid trace");

  // --------------------------------------------------------------------------
  // CL-06: DecisionTrace structural audit & all 7 fault-class rejections
  // --------------------------------------------------------------------------
  DecisionTrace golden_trace;
  {
    RedQueenAgent ag_tr(make_base_cfg(63210ULL));
    warm_agent_on_rule_A(ag_tr, 18);
    DeliberationInput in;
    in.observation = make_vec({0.55, -0.25, 0.35, -0.45});
    in.target = linear_rule_A(in.observation);
    DeliberationResult r = ag_tr.deliberate_step(in);
    golden_trace = r.decision_trace;

    std::string ok_err;
    bool base_valid = RedQueenAgent::validate_decision_trace(
        golden_trace, &ag_tr.hypothesis_engine(), &ok_err);
    check(base_valid, "CL-06.0", "Baseline closed-loop DecisionTrace passes strict validator", ok_err);

    // Fault 1: missing_reference
    {
      DecisionTrace f = golden_trace;
      f.reasoning_steps.clear();
      std::string err;
      bool rejected = !RedQueenAgent::validate_decision_trace(f, &ag_tr.hypothesis_engine(), &err);
      check(rejected && err.rfind("missing_reference:", 0) == 0, "CL-06.1",
            "Fault 1 missing_reference rejected cleanly", err);
    }

    // Fault 2: invalid_id
    {
      DecisionTrace f = golden_trace;
      f.winning_hypothesis_id = 987654321ULL;
      std::string err;
      bool rejected = !RedQueenAgent::validate_decision_trace(f, &ag_tr.hypothesis_engine(), &err);
      check(rejected && err.rfind("invalid_id:", 0) == 0, "CL-06.2",
            "Fault 2 invalid_id rejected cleanly", err);
    }

    // Fault 3: circular_dependency
    {
      DecisionTrace f = golden_trace;
      bool has_steps = f.reasoning_steps.size() >= 2;
      if (has_steps) {
        f.reasoning_steps[0].has_parent_step = true;
        f.reasoning_steps[0].parent_step_id = 1;
      }
      std::string err;
      bool rejected = has_steps &&
                      !RedQueenAgent::validate_decision_trace(f, &ag_tr.hypothesis_engine(), &err);
      check(rejected && err.rfind("circular_dependency:", 0) == 0, "CL-06.3",
            "Fault 3 circular_dependency rejected cleanly", err);
    }

    // Fault 4: evidence_target_leakage
    {
      DecisionTrace f = golden_trace;
      if (!f.outcome_evidence_refs.empty()) {
        f.evidence_refs.push_back(f.outcome_evidence_refs.front());
      } else {
        f.target_leakage_detected = true;
      }
      std::string err;
      bool rejected = !RedQueenAgent::validate_decision_trace(f, &ag_tr.hypothesis_engine(), &err);
      check(rejected && err.rfind("evidence_target_leakage:", 0) == 0, "CL-06.4",
            "Fault 4 evidence_target_leakage rejected cleanly", err);
    }

    // Fault 5: duplicate_evidence
    {
      DecisionTrace f = golden_trace;
      const std::uint64_t dup_id =
          !f.evidence_refs.empty() ? f.evidence_refs.front()
                                   : (!f.outcome_evidence_refs.empty() ? f.outcome_evidence_refs.front() : 1ULL);
      f.evidence_refs = {dup_id, dup_id};
      std::string err;
      bool rejected = !RedQueenAgent::validate_decision_trace(f, nullptr, &err);
      check(rejected && err.rfind("duplicate_evidence:", 0) == 0, "CL-06.5",
            "Fault 5 duplicate_evidence rejected cleanly", err);
    }

    // Fault 6: temporal_inconsistency (outcome observed before final decision)
    {
      DecisionTrace f = golden_trace;
      f.stage_sequence = {
          static_cast<std::uint8_t>(DecisionStage::ObserveInput),
          static_cast<std::uint8_t>(DecisionStage::ObserveOutcome),
          static_cast<std::uint8_t>(DecisionStage::SelectFinalDecision),
      };
      std::string err;
      bool rejected = !RedQueenAgent::validate_decision_trace(f, nullptr, &err);
      check(rejected && err.rfind("temporal_inconsistency:", 0) == 0, "CL-06.6",
            "Fault 6 temporal_inconsistency rejected cleanly", err);
    }

    // Fault 7: invalid_decision_dependency
    {
      DecisionTrace f = golden_trace;
      f.reasoning_invoked = false;
      f.reasoning_applied = true;
      std::string err;
      bool rejected = !RedQueenAgent::validate_decision_trace(f, nullptr, &err);
      check(rejected && err.rfind("invalid_decision_dependency:", 0) == 0, "CL-06.7",
            "Fault 7 invalid_decision_dependency rejected cleanly", err);
    }
  }

  // --------------------------------------------------------------------------
  // CL-07: Diagnostics OFF == TRACE bit-exact parity under closed-loop steps
  // --------------------------------------------------------------------------
  bool cl07_parity = true;
  {
    RedQueenAgent ag_off(make_base_cfg(63211ULL));
    RedQueenAgent ag_tr(make_base_cfg(63211ULL));

    diag::DiagConfig dcfg;
    dcfg.global_level = diag::DiagLevel::TRACE;
    dcfg.sink = diag::OutputSink::MemoryRing;
    dcfg.record_state_deltas = true;
    diag::DiagnosticSession sess(dcfg);
    ag_tr.attach_diagnostics(&sess);

    for (int i = 0; i < 14; ++i) {
      const double t = 0.21 * static_cast<double>(i);
      Vector obs = make_vec({std::sin(t), std::cos(t), 0.5 * std::sin(2.0 * t), -0.4 * std::cos(t)});
      DeliberationInput in;
      in.observation = obs;
      in.target = (i % 4 == 3) ? Vector{} : linear_rule_A(obs);
      in.goal_obs = make_vec({0.8, 0.2, -0.3, 0.4});
      in.dt = 0.1;
      in.base_lr = 0.03;

      DeliberationResult r_off = ag_off.deliberate_step(in);
      DeliberationResult r_tr = ag_tr.deliberate_step(in);
      if (!vec_bit_exact(r_off.output_prediction, r_tr.output_prediction) ||
          !vec_bit_exact(r_off.baseline_prediction, r_tr.baseline_prediction) ||
          !vec_bit_exact(r_off.strategy_gains, r_tr.strategy_gains) ||
          !vec_bit_exact(r_off.planned_action, r_tr.planned_action) ||
          r_off.chosen_strategy != r_tr.chosen_strategy ||
          !double_bit_exact(r_off.reasoning_confidence, r_tr.reasoning_confidence) ||
          r_off.reasoning_pending_pred_id != r_tr.reasoning_pending_pred_id ||
          r_off.decision_trace.winning_hypothesis_id != r_tr.decision_trace.winning_hypothesis_id) {
        cl07_parity = false;
        break;
      }
    }
    ag_tr.detach_diagnostics();
  }
  check(cl07_parity, "CL-07", "Diagnostics OFF == TRACE maintains bit-exact closed-loop parity");

  // --------------------------------------------------------------------------
  // CL-08: Stage 6.3.2.5 ReasoningOp::DetectConflict trace closure (all 6 cases)
  // --------------------------------------------------------------------------
  auto find_detect_conflict = [](const std::vector<reasoning::ReasoningStep>& trace)
      -> const reasoning::ReasoningStep* {
    for (const auto& s : trace) {
      if (s.op == reasoning::ReasoningOp::DetectConflict) return &s;
    }
    return nullptr;
  };

  // Case 1: No conflict -> DetectConflict MUST NOT be emitted (no dummy events)
  {
    reasoning::HypothesisEngine he;
    Vector x0 = make_vec({0.5, -0.3, 0.2, 0.1});
    he.create_hypothesis_from_observation(x0, linear_rule_A(x0), 1, "obs", "clean_src", 0, 0.6, 1ULL);
    for (int i = 0; i < 4; ++i) {
      Vector xi = make_vec({0.4 + 0.08 * i, -0.25, 0.18, 0.12});
      he.observe_outcome(static_cast<std::uint64_t>(i + 2), xi, linear_rule_A(xi),
                         "ind_clean_" + std::to_string(i), "grp_clean_" + std::to_string(i),
                         0.95, false, 10ULL + static_cast<std::uint64_t>(i));
    }
    reasoning::ReasoningQuery q;
    q.step = 10;
    q.observation = make_vec({0.52, -0.28, 0.21, 0.11});
    const auto r = he.reason(q);
    std::string verr;
    check(find_detect_conflict(r.trace) == nullptr && he.validate_reasoning_trace(r, &verr),
          "CL-08.1", "No-conflict cycle omits DetectConflict (zero dummy steps)", verr);
  }

  // Case 2: Direct contradiction -> DetectConflict with direct_contradiction & WARN
  {
    reasoning::HypothesisEngine he;
    Vector x0 = make_vec({0.6, -0.4, 0.3, 0.2});
    const auto hid = he.create_hypothesis_from_observation(
        x0, linear_rule_A(x0), 1, "obs", "clean_src", 0, 0.6, 1ULL);
    Vector x1 = make_vec({0.58, -0.38, 0.28, 0.18});
    he.observe_outcome(2, x1, linear_rule_B(x1), "direct_con", "grp_con", 0.95, true, 20ULL);
    reasoning::ReasoningQuery q;
    q.step = 3;
    q.observation = x1;
    const auto r = he.reason(q);
    const auto* dc = find_detect_conflict(r.trace);
    std::string verr;
    const bool has_h = dc && std::find(dc->hypothesis_ids.begin(), dc->hypothesis_ids.end(), hid) !=
                                 dc->hypothesis_ids.end();
    const bool ok = dc && dc->conflict_classification == "direct_contradiction" &&
                    dc->execution_status == "WARN" && has_h && !dc->evidence_ids.empty() &&
                    he.validate_reasoning_trace(r, &verr);
    check(ok, "CL-08.2", "Direct contradiction emits DetectConflict with valid hyp/ev IDs",
          dc ? (dc->conflict_classification + " / " + dc->conflict_resolution_outcome) : "missing");
  }

  // Case 3: Conflicting evidence -> DetectConflict with conflicting_evidence
  {
    reasoning::HypothesisEngine he;
    Vector x0 = make_vec({0.5, 0.2, -0.3, 0.4});
    he.create_hypothesis_from_observation(x0, linear_rule_A(x0), 1, "obs", "clean_src", 0, 0.6, 1ULL);
    for (int i = 0; i < 3; ++i) {
      Vector xs = make_vec({0.5 + 0.02 * i, 0.2, -0.3, 0.4});
      he.observe_outcome(static_cast<std::uint64_t>(2 + i), xs, linear_rule_A(xs),
                         "sup_" + std::to_string(i), "grp_sup_" + std::to_string(i),
                         0.92, false, 30ULL + static_cast<std::uint64_t>(i));
    }
    for (int i = 0; i < 2; ++i) {
      Vector xc = make_vec({0.51 + 0.01 * i, 0.21, -0.29, 0.39});
      he.observe_outcome(static_cast<std::uint64_t>(6 + i), xc, linear_rule_B(xc),
                         "con_" + std::to_string(i), "grp_con_" + std::to_string(i),
                         0.92, true, 40ULL + static_cast<std::uint64_t>(i));
    }
    reasoning::ReasoningQuery q;
    q.step = 9;
    q.observation = make_vec({0.51, 0.20, -0.30, 0.40});
    const auto r = he.reason(q);
    const auto* dc = find_detect_conflict(r.trace);
    std::string verr;
    const bool ok = dc && dc->conflict_classification == "conflicting_evidence" &&
                    dc->evidence_ids.size() >= 2 && he.validate_reasoning_trace(r, &verr);
    check(ok, "CL-08.3", "Conflicting evidence emits DetectConflict with supporting+contradicting IDs",
          dc ? (dc->conflict_classification + " / " + dc->conflict_resolution_outcome) : "missing");
  }

  // Case 4: Same evidence with different interpretations across competing hypotheses
  {
    reasoning::HypothesisEngine he;
    Vector xA = make_vec({0.7, 0.1, -0.2, 0.3});
    Vector xB = make_vec({0.7, 0.1, -0.2, 0.3});
    he.create_hypothesis_from_observation(xA, linear_rule_A(xA), 1, "obs", "hA", 0, 0.5, 1ULL);
    he.create_hypothesis_from_observation(xB, linear_rule_B(xB), 2, "obs", "hB", 0, 0.5, 2ULL);
    Vector x_shared = make_vec({0.72, 0.11, -0.19, 0.29});
    he.observe_outcome(3, x_shared, linear_rule_A(x_shared), "shared_exp_src", "grp_shared",
                       0.95, false, 777ULL);
    reasoning::ReasoningQuery q;
    q.step = 4;
    q.observation = x_shared;
    const auto r = he.reason(q);
    const auto* dc = find_detect_conflict(r.trace);
    std::string verr;
    const bool ok = dc && dc->conflict_classification == "same_evidence_different_interpretation" &&
                    dc->hypothesis_ids.size() >= 2 && dc->evidence_ids.size() >= 2 &&
                    he.validate_reasoning_trace(r, &verr);
    check(ok, "CL-08.4", "Same evidence with different interpretations emits DetectConflict",
          dc ? (dc->conflict_classification + " / " + dc->conflict_resolution_outcome) : "missing");
  }

  // Case 5: Resolved conflict -> conflicted hypothesis rejected/superseded by strongly supported clean hypothesis
  {
    reasoning::HypothesisEngine he;
    Vector x0 = make_vec({0.5, -0.2, 0.4, -0.1});
    he.create_hypothesis_from_observation(x0, linear_rule_A(x0), 1, "obs", "old_rule", 0, 0.55, 1ULL);
    // Two strong contradicting outcomes reject old hypothesis and spawn rule_B hypothesis
    for (int i = 0; i < 2; ++i) {
      Vector xb = make_vec({0.52 + 0.02 * i, -0.18, 0.38, -0.12});
      he.observe_outcome(static_cast<std::uint64_t>(2 + i), xb, linear_rule_B(xb),
                         "con_b_" + std::to_string(i), "grp_b_" + std::to_string(i),
                         0.95, false, 100ULL + static_cast<std::uint64_t>(i));
    }
    // Now strongly validate rule_B independently (6 independent observations)
    for (int i = 0; i < 6; ++i) {
      Vector xv = make_vec({0.48 + 0.03 * i, -0.21, 0.41, -0.09});
      he.observe_outcome(static_cast<std::uint64_t>(4 + i), xv, linear_rule_B(xv),
                         "val_b_" + std::to_string(i), "grp_vb_" + std::to_string(i),
                         0.95, false, 200ULL + static_cast<std::uint64_t>(i));
    }
    reasoning::ReasoningQuery q;
    q.step = 11;
    q.observation = make_vec({0.54, -0.19, 0.39, -0.10});
    const auto r = he.reason(q);
    const auto* dc = find_detect_conflict(r.trace);
    std::string verr;
    const bool ok = dc &&
                    dc->conflict_resolution_outcome.rfind("resolved", 0) == 0 &&
                    dc->execution_status == "OK" &&
                    (r.decision == AbstentionDecision::Prediction ||
                     r.decision == AbstentionDecision::TentativePrediction) &&
                    he.validate_reasoning_trace(r, &verr);
    check(ok, "CL-08.5", "Resolved conflict emits DetectConflict with resolved outcome & OK status",
          dc ? (dc->conflict_classification + " / " + dc->conflict_resolution_outcome) : "missing");
  }

  // Case 6: Unresolved conflict -> unresolved outcome & WARN status
  {
    reasoning::HypothesisEngine he;
    Vector x0 = make_vec({0.3, -0.3, 0.3, -0.3});
    he.create_hypothesis_from_observation(x0, make_vec({2.0, 2.0, 2.0, 2.0}),
                                          1, "obs", "src0", 0, 0.5, 1ULL);
    for (int i = 0; i < 3; ++i) {
      he.observe_outcome(static_cast<std::uint64_t>(2 + i), x0, make_vec({2.0, 2.0, 2.0, 2.0}),
                         "sup_u_" + std::to_string(i), "gu_s_" + std::to_string(i),
                         0.95, false, 300ULL + static_cast<std::uint64_t>(i));
    }
    for (int i = 0; i < 3; ++i) {
      he.observe_outcome(static_cast<std::uint64_t>(5 + i), x0, make_vec({-2.0, -2.0, -2.0, -2.0}),
                         "con_u_" + std::to_string(i), "gu_c_" + std::to_string(i),
                         0.95, true, 400ULL + static_cast<std::uint64_t>(i));
    }
    reasoning::ReasoningQuery q;
    q.step = 10;
    q.observation = x0;
    const auto r = he.reason(q);
    const auto* dc = find_detect_conflict(r.trace);
    std::string verr;
    const bool ok = dc &&
                    dc->conflict_resolution_outcome.rfind("unresolved", 0) == 0 &&
                    dc->execution_status == "WARN" &&
                    he.validate_reasoning_trace(r, &verr);
    check(ok, "CL-08.6", "Unresolved conflict emits DetectConflict with unresolved outcome & WARN status",
          dc ? (dc->conflict_classification + " / " + dc->conflict_resolution_outcome) : "missing");
  }

  // Emit measured JSON summary for independent verification artifact
  {
    const std::string out_path = resolve_logs_path("stage6_3_2_metrics.json");
    std::ofstream mf(out_path);
    if (mf.good()) {
      mf << std::fixed << std::setprecision(6)
         << "{\n"
         << "  \"suite\": \"test_stage6_3_2_closed_loop\",\n"
         << "  \"passed\": " << g_passed << ",\n"
         << "  \"failed\": " << g_failed << ",\n"
         << "  \"cl01_reason_mse_sum\": " << cl01_reason_mse_sum << ",\n"
         << "  \"cl01_baseline_mse_sum\": " << cl01_baseline_mse_sum << ",\n"
         << "  \"cl01_max_pred_delta_l2\": " << max_pred_delta_l2 << ",\n"
         << "  \"cl01_max_gain_delta_l2\": " << max_gain_delta_l2 << ",\n"
         << "  \"cl04_shift_mse\": " << cl04_shift_mse << ",\n"
         << "  \"cl04_adapted_mse\": " << cl04_adapted_mse << "\n"
         << "}\n";
    }
  }

  std::cout << "\nStage 6.3.2 Closed-Loop Summary: " << g_passed << " passed, "
            << g_failed << " failed.\n";
  return (g_failed == 0) ? 0 : 1;
}
