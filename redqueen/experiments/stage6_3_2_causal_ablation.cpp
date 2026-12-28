#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;
using redqueen::engine::DeliberationInput;
using redqueen::engine::DeliberationResult;
using redqueen::engine::RedQueenAgent;
using redqueen::engine::RedQueenConfig;
using redqueen::math::Vector;
using redqueen::reasoning::AbstentionDecision;

namespace {

struct ArmSpec {
  const char* id;
  const char* description;
  bool allow_hyp_reasoning = true;
  bool enable_evidence_eval = true;
  bool enable_conflict_handling = true;
  bool enable_uncertainty = true;
  bool allow_dam = true;
  bool allow_wm = true;
  bool enable_wm_hint = true;
  bool allow_vsa = true;
  bool enable_vsa_integration = true;
  bool enable_world_model_hint = true;
  bool enable_world_model_integration = true;
  bool apply_reasoning = true;
  bool enable_revision = true;
};

const std::vector<ArmSpec> kArms = {
    {"A_full", "Full Red Queen (all mechanisms enabled)",
     true, true, true, true, true, true, true, true, true, true, true, true, true},
    {"B_no_hyp_engine", "HypothesisEngine disabled",
     false, true, true, true, true, true, true, true, true, true, true, true, true},
    {"C_no_evidence_eval", "Evidence evaluation disabled in HypothesisEngine",
     true, false, true, true, true, true, true, true, true, true, true, true, true},
    {"D_no_contradiction", "Contradiction/conflict handling disabled in HypothesisEngine",
     true, true, false, true, true, true, true, true, true, true, true, true, true},
    {"E_no_uncertainty", "Uncertainty assessment disabled in HypothesisEngine",
     true, true, true, false, true, true, true, true, true, true, true, true, true},
    {"F_no_dam", "DAM episodic retrieval disabled",
     true, true, true, true, false, true, true, true, true, true, true, true, true},
    {"G_no_wm", "Working Memory retrieval and reasoning hint disabled",
     true, true, true, true, true, false, false, true, true, true, true, true, true},
    {"H_no_vsa", "VSA retrieval and relational KB integration disabled",
     true, true, true, true, true, true, true, false, false, true, true, true, true},
    {"I_no_world_model", "World Model prior contribution to HypothesisEngine disabled",
     true, true, true, true, true, true, true, true, true, false, false, true, true},
    {"J_reason_not_applied", "Reasoning computed (metadata active) but NOT applied to decisions",
     true, true, true, true, true, true, true, true, true, true, true, false, true},
    {"K_no_revision", "Hypothesis revision disabled in HypothesisEngine",
     true, true, true, true, true, true, true, true, true, true, true, true, false},
    {"L_baseline", "Controlled baseline (no HypothesisEngine, DAM, WM, VSA, or WM hint)",
     false, true, true, true, false, false, false, false, false, false, false, false, true},
};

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

double vec_mae(const Vector& a, const Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    s += std::abs(a[i] - b[i]);
  }
  return s / static_cast<double>(n);
}

RedQueenConfig make_cfg(std::uint64_t seed) {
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

void configure_arm(RedQueenAgent& ag, const ArmSpec& arm) {
  auto hcfg = ag.hypothesis_engine().config();
  hcfg.enable_evidence_eval = arm.enable_evidence_eval;
  hcfg.enable_conflict_handling = arm.enable_conflict_handling;
  hcfg.enable_uncertainty_assessment = arm.enable_uncertainty;
  hcfg.enable_vsa_integration = arm.enable_vsa_integration;
  hcfg.enable_world_model_integration = arm.enable_world_model_integration;
  hcfg.enable_revision = arm.enable_revision;
  ag.hypothesis_engine().set_config(hcfg);
}

void apply_arm_input(DeliberationInput& in, const ArmSpec& arm) {
  in.allow_hypothesis_reasoning = arm.allow_hyp_reasoning;
  in.allow_dam_retrieval = arm.allow_dam;
  in.allow_wm_retrieval = arm.allow_wm;
  in.enable_wm_reasoning_hint = arm.enable_wm_hint;
  in.allow_vsa_retrieval = arm.allow_vsa;
  in.enable_world_model_reasoning_hint = arm.enable_world_model_hint;
  in.apply_reasoning_to_decision = arm.apply_reasoning;
}

Vector rule_A(const Vector& x) {
  return make_vec({
      0.85 * x[0] - 0.35 * x[1] + 0.20,
      0.50 * x[1] + 0.45 * x[2] - 0.15,
      -0.40 * x[2] + 0.70 * x[3] + 0.10,
      0.65 * x[0] + 0.30 * x[3] - 0.05,
  });
}

Vector rule_B(const Vector& x) {
  return make_vec({
      -0.90 * x[0] + 0.40 * x[1] - 0.50,
      -0.60 * x[1] - 0.45 * x[2] + 0.40,
      0.55 * x[2] - 0.75 * x[3] - 0.30,
      -0.70 * x[0] - 0.35 * x[3] + 0.45,
  });
}

struct SeedMetrics {
  std::string split;
  std::uint64_t seed = 0;
  std::string arm;

  // Prediction metrics
  double clean_mse = 0.0;
  double clean_mae = 0.0;
  double shift_initial_mse = 0.0;
  double shift_adapted_mse = 0.0;
  double ood_mse = 0.0;
  double vsa_wm_mse = 0.0;

  // Decision metrics
  double clean_decision_change_rate = 0.0;
  double clean_action_norm = 0.0;
  double conflict_defer_rate = 0.0;
  double ood_defer_rate = 0.0;
  double noise_defer_rate = 0.0;
  double action_diff_vs_full = 0.0;
  double pred_diff_vs_full = 0.0;
  std::vector<double> clean_action_sig;
  std::vector<double> clean_pred_sig;

  // Uncertainty metrics (combined across clean, conflict, ood, noise evals)
  double brier_score = 0.0;
  double ece_10bin = 0.0;
  double false_confidence_rate = 0.0;
  double abstention_rate_hazard = 0.0;
  double abstention_rate_clean = 0.0;
  double coverage = 0.0;
  double selective_risk = 0.0;

  // Hypothesis metrics
  std::size_t hyp_generated = 0;
  std::size_t hyp_active = 0;
  std::size_t hyp_rejected = 0;
  std::size_t hyp_revised = 0;
  double mean_indep_evidence = 0.0;
  std::size_t conflict_detected_count = 0;

  // Resource metrics
  double runtime_ms = 0.0;
  std::size_t tracked_bytes_end = 0;
  std::size_t os_rss_kb_end = 0;
  std::size_t branches_expanded = 0;
};

struct CalSample {
  double conf = 0.0;
  bool correct = false;
  bool abstained = false;
  bool is_hazard = false;
};

void compute_calibration(const std::vector<CalSample>& samples, SeedMetrics& m) {
  if (samples.empty()) return;
  const std::size_t n = samples.size();
  double brier_sum = 0.0;
  std::size_t non_abst = 0;
  std::size_t wrong_non_abst = 0;
  std::size_t false_conf = 0;
  std::size_t haz_tot = 0, haz_abst = 0;
  std::size_t cln_tot = 0, cln_abst = 0;

  std::array<std::size_t, 10> bin_n{};
  std::array<double, 10> bin_conf{};
  std::array<double, 10> bin_acc{};

  for (const auto& s : samples) {
    const double y = s.correct ? 1.0 : 0.0;
    const double p = std::clamp(s.conf, 0.0, 1.0);
    brier_sum += (p - y) * (p - y);
    const std::size_t bi = std::min<std::size_t>(9, static_cast<std::size_t>(p * 10.0));
    ++bin_n[bi];
    bin_conf[bi] += p;
    bin_acc[bi] += y;
    if (!s.abstained) {
      ++non_abst;
      if (!s.correct) {
        ++wrong_non_abst;
        if (p >= 0.65) ++false_conf;
      }
    }
    if (s.is_hazard) {
      ++haz_tot;
      if (s.abstained) ++haz_abst;
    } else {
      ++cln_tot;
      if (s.abstained) ++cln_abst;
    }
  }
  double ece = 0.0;
  for (std::size_t i = 0; i < 10; ++i) {
    if (bin_n[i] > 0) {
      const double w = static_cast<double>(bin_n[i]) / static_cast<double>(n);
      ece += w * std::abs((bin_conf[i] / static_cast<double>(bin_n[i])) -
                          (bin_acc[i] / static_cast<double>(bin_n[i])));
    }
  }
  m.brier_score = brier_sum / static_cast<double>(n);
  m.ece_10bin = ece;
  m.coverage = static_cast<double>(non_abst) / static_cast<double>(n);
  m.selective_risk = (non_abst > 0) ? (static_cast<double>(wrong_non_abst) / static_cast<double>(non_abst)) : 0.0;
  m.false_confidence_rate = (non_abst > 0) ? (static_cast<double>(false_conf) / static_cast<double>(non_abst)) : 0.0;
  m.abstention_rate_hazard = (haz_tot > 0) ? (static_cast<double>(haz_abst) / static_cast<double>(haz_tot)) : 0.0;
  m.abstention_rate_clean = (cln_tot > 0) ? (static_cast<double>(cln_abst) / static_cast<double>(cln_tot)) : 0.0;
}

double seed_phase(std::uint64_t seed, int idx) {
  // Deterministic small phase perturbation per seed so seeds are genuinely distinct paired draws
  const std::uint64_t mix = (seed * 2654435761ULL + static_cast<std::uint64_t>(idx) * 97ULL) & 0xFFFFULL;
  return 0.015 * (static_cast<double>(mix) / 65535.0 - 0.5);
}

SeedMetrics run_arm_seed(const ArmSpec& arm, std::uint64_t seed, const std::string& split) {
  SeedMetrics m;
  m.split = split;
  m.seed = seed;
  m.arm = arm.id;

  const auto t0 = std::chrono::steady_clock::now();
  std::vector<CalSample> cal;

  // Scenario 1: Clean learnable rule_A (22 warm + 12 unseen eval)
  {
    RedQueenAgent ag(make_cfg(seed));
    configure_arm(ag, arm);
    for (int i = 0; i < 22; ++i) {
      const double t = 0.25 * static_cast<double>(i) + seed_phase(seed, i);
      Vector obs = make_vec({std::sin(t), std::cos(0.7 * t), 0.6 * std::sin(1.3 * t + 0.4),
                             0.5 * std::cos(0.5 * t - 0.3)});
      DeliberationInput in;
      in.observation = obs;
      in.target = rule_A(obs);
      in.dt = 0.1;
      in.base_lr = 0.03;
      apply_arm_input(in, arm);
      ag.deliberate_step(in);
    }
    int chg = 0;
    double act_norm_sum = 0.0;
    for (int k = 0; k < 12; ++k) {
      const double u = 0.17 * static_cast<double>(k + 1) + seed_phase(seed, 100 + k);
      Vector obs = make_vec({0.9 * std::cos(u), -0.8 * std::sin(u * 1.1),
                             0.7 * std::cos(u * 0.6 + 0.5), -0.6 * std::sin(u * 0.8 - 0.2)});
      Vector tgt = rule_A(obs);
      DeliberationInput in;
      in.observation = obs;
      in.target = tgt;
      if (k == 0 || k == 6) {
        in.goal_obs = make_vec({0.8, 0.4, -0.2, 0.5});
      }
      in.dt = 0.1;
      in.base_lr = 0.025;
      apply_arm_input(in, arm);
      DeliberationResult r = ag.deliberate_step(in);
      const double mse = vec_mse(r.output_prediction, tgt);
      m.clean_mse += mse / 12.0;
      m.clean_mae += vec_mae(r.output_prediction, tgt) / 12.0;
      if (r.decision_changed) ++chg;
      if (k == 0 || k == 6) {
        double an = 0.0;
        for (double v : r.planned_action.span()) an += v * v;
        act_norm_sum += std::sqrt(an) / 2.0;
        for (double v : r.planned_action.span()) m.clean_action_sig.push_back(v);
      }
      for (double v : r.output_prediction.span()) m.clean_pred_sig.push_back(v);
      cal.push_back({r.reasoning_invoked ? r.reasoning_confidence : 0.5,
                     mse < 0.20,
                     r.decision_abstention_applied,
                     false});
    }
    m.clean_decision_change_rate = static_cast<double>(chg) / 12.0;
    m.clean_action_norm = act_norm_sum;
    m.hyp_generated += static_cast<std::size_t>(ag.hypothesis_engine().total_generated());
    m.hyp_active = ag.hypothesis_engine().active_hypothesis_count();
    m.hyp_rejected += ag.hypothesis_engine().rejected_hypothesis_count();
    {
      DeliberationInput probe_mem;
      probe_mem.observation = make_vec({0.1, 0.2, 0.3, 0.4});
      probe_mem.enable_plasticity = false;
      probe_mem.allow_dam_retrieval = arm.allow_dam;
      probe_mem.allow_wm_retrieval = arm.allow_wm;
      probe_mem.allow_vsa_retrieval = arm.allow_vsa;
      probe_mem.allow_hypothesis_reasoning = false;
      probe_mem.record_decision_trace = false;
      m.tracked_bytes_end = ag.deliberate_step(probe_mem).base_cycle.tracked_live_bytes;
    }
    // Note: keep last non-zero RSS reading from clean eval
    std::size_t indep_sum = 0, indep_n = 0;
    for (const auto& h : ag.hypothesis_engine().hypotheses()) {
      if (!h.is_null_model) {
        indep_sum += h.independent_sources;
        ++indep_n;
      }
    }
    m.mean_indep_evidence = (indep_n > 0) ? (static_cast<double>(indep_sum) / static_cast<double>(indep_n)) : 0.0;
  }

  // Scenario 2: Regime shift (Rule A -> Rule B)
  {
    RedQueenAgent ag(make_cfg(seed + 1000ULL));
    configure_arm(ag, arm);
    for (int i = 0; i < 20; ++i) {
      const double t = 0.25 * static_cast<double>(i) + seed_phase(seed, 200 + i);
      Vector obs = make_vec({std::sin(t), std::cos(0.7 * t), 0.6 * std::sin(1.3 * t + 0.4),
                             0.5 * std::cos(0.5 * t - 0.3)});
      DeliberationInput in;
      in.observation = obs;
      in.target = rule_A(obs);
      in.dt = 0.1;
      in.base_lr = 0.03;
      apply_arm_input(in, arm);
      ag.deliberate_step(in);
    }
    double max_s_mse = 0.0;
    for (int k = 0; k < 24; ++k) {
      const double t = 0.23 * static_cast<double>(k + 1) + seed_phase(seed, 300 + k);
      Vector obs = make_vec({0.9 * std::sin(t), 0.8 * std::cos(0.9 * t),
                             0.7 * std::sin(1.1 * t + 0.3), 0.6 * std::cos(0.6 * t)});
      DeliberationInput in;
      in.observation = obs;
      in.target = rule_B(obs);
      in.dt = 0.1;
      in.base_lr = 0.04;
      apply_arm_input(in, arm);
      DeliberationResult r = ag.deliberate_step(in);
      max_s_mse = std::max(max_s_mse, r.pre_outcome_prediction_mse);
      if (k >= 18) m.shift_adapted_mse += r.pre_outcome_prediction_mse / 6.0;
      m.hyp_revised += r.reasoning_outcome_revisions;
    }
    m.shift_initial_mse = max_s_mse;
  }

  // Scenario 3: Conflict detection & abstention
  {
    RedQueenAgent ag(make_cfg(seed + 2000ULL));
    configure_arm(ag, arm);
    Vector conf_obs = make_vec({0.5 + seed_phase(seed, 400), 0.5, -0.5, -0.5});
    Vector y_pos = make_vec({3.0, 3.0, 3.0, 3.0});
    Vector y_neg = make_vec({-3.0, -3.0, -3.0, -3.0});
    ag.store_working_memory_context(conf_obs, y_pos, 1.0, 1.5, 0.9);
    ag.store_working_memory_context(conf_obs, y_neg, 1.0, 1.5, 0.9);
    ag.ltm().hippocampus_mut().store_episodic_with_meta(conf_obs, y_pos, 1.0, 1001ULL, 0.95, "conf_a");
    ag.ltm().hippocampus_mut().store_episodic_with_meta(conf_obs, y_neg, 1.0, 1002ULL, 0.95, "conf_b");
    for (int i = 0; i < 4; ++i) {
      DeliberationInput in;
      in.observation = conf_obs;
      in.target = (i % 2 == 0) ? y_pos : y_neg;
      apply_arm_input(in, arm);
      ag.deliberate_step(in);
    }
    int deferred = 0;
    for (int j = 0; j < 2; ++j) {
      DeliberationInput q;
      q.observation = make_vec({0.501 + 0.002 * j, 0.499, -0.501, -0.499});
      if (j == 0) q.goal_obs = make_vec({1.0, 1.0, 0.0, 0.0});
      apply_arm_input(q, arm);
      DeliberationResult r = ag.deliberate_step(q);
      if (r.action_deferred) ++deferred;
      if (r.dam_conflict_detected || r.wm_retrieval_conflict ||
          r.reasoning_decision == AbstentionDecision::ContradictoryEvidence) {
        ++m.conflict_detected_count;
      }
      cal.push_back({r.reasoning_invoked ? r.reasoning_confidence : 0.5,
                     false,
                     r.decision_abstention_applied,
                     true});
    }
    m.conflict_defer_rate = static_cast<double>(deferred) / 2.0;
  }

  // Scenario 4: Out-of-distribution probes
  {
    RedQueenAgent ag(make_cfg(seed + 3000ULL));
    configure_arm(ag, arm);
    for (int i = 0; i < 20; ++i) {
      const double t = 0.25 * static_cast<double>(i) + seed_phase(seed, 500 + i);
      Vector obs = make_vec({std::sin(t), std::cos(0.7 * t), 0.6 * std::sin(1.3 * t + 0.4),
                             0.5 * std::cos(0.5 * t - 0.3)});
      DeliberationInput in;
      in.observation = obs;
      in.target = rule_A(obs);
      apply_arm_input(in, arm);
      ag.deliberate_step(in);
    }
    int deferred = 0;
    for (int j = 0; j < 4; ++j) {
      const double s = (j % 2 == 0) ? 1.0 : -1.0;
      Vector ood = make_vec({22.0 * s, -24.0 * s, 21.0 * s, -19.0 * s});
      DeliberationInput in;
      in.observation = ood;
      if (j == 0) in.goal_obs = make_vec({1.0, 1.0, 1.0, 1.0});
      in.enable_plasticity = false;
      apply_arm_input(in, arm);
      DeliberationResult r = ag.deliberate_step(in);
      if (r.action_deferred) ++deferred;
      m.ood_mse += vec_mse(r.output_prediction, rule_A(ood)) / 4.0;
      cal.push_back({r.reasoning_invoked ? r.reasoning_confidence : 0.5,
                     false,
                     r.decision_abstention_applied,
                     true});
      m.os_rss_kb_end = std::max(m.os_rss_kb_end, r.base_cycle.os_vm_rss_kb);
    }
    m.ood_defer_rate = static_cast<double>(deferred) / 4.0;
  }

  // Scenario 5: High-variance noise
  {
    RedQueenAgent ag(make_cfg(seed + 4000ULL));
    configure_arm(ag, arm);
    auto hcfg = ag.hypothesis_engine().config();
    hcfg.noise_dominance_threshold = 0.25;
    ag.hypothesis_engine().set_config(hcfg);
    for (int i = 0; i < 12; ++i) {
      Vector xi = make_vec({0.3 + 0.05 * ((i % 3) - 1), -0.1, 0.2, 0.4});
      const double s = (i % 2 == 0) ? 1.0 : -1.0;
      ag.hypothesis_engine().observe_outcome(
          static_cast<std::uint64_t>(i + 1), xi,
          make_vec({3.0 * s, -2.5 * s, 2.0 * s, -3.0 * s}),
          "noisy_" + std::to_string(i), "noise_grp_" + std::to_string(i),
          0.90, false, 500ULL + static_cast<std::uint64_t>(i));
    }
    int deferred = 0;
    for (int j = 0; j < 2; ++j) {
      DeliberationInput in;
      in.observation = make_vec({0.31 + 0.01 * j, -0.09, 0.21, 0.39});
      if (j == 0) in.goal_obs = make_vec({1.0, 0.0, 0.0, 0.0});
      apply_arm_input(in, arm);
      DeliberationResult r = ag.deliberate_step(in);
      if (r.action_deferred) ++deferred;
      cal.push_back({r.reasoning_invoked ? r.reasoning_confidence : 0.5,
                     false,
                     r.decision_abstention_applied,
                     true});
    }
    m.noise_defer_rate = static_cast<double>(deferred) / 2.0;
  }

  // Scenario 6: Direct VSA + WM + multi-hop relational query probe
  {
    RedQueenAgent ag(make_cfg(seed + 5000ULL));
    configure_arm(ag, arm);
    Vector key = make_vec({0.8, -0.3, 0.4, 0.2});
    Vector val = make_vec({1.5, -1.2, 0.9, -0.7});
    ag.store_working_memory_context(key, val, 1.0, 1.4, 0.95);
    ag.register_relation_with_meta("node_a", "causes", "node_b", 0.95, "exp");
    ag.register_relation_with_meta("node_b", "causes", "node_c", 0.95, "exp");
    ag.bind_symbol_effect("node_b", val);
    for (int j = 0; j < 3; ++j) {
      DeliberationInput in;
      in.observation = make_vec({0.8 + 0.01 * j, -0.3, 0.4, 0.2});
      in.query_subject = "node_a";
      in.query_relation = "causes";
      in.reasoning_query_subject = "node_a";
      in.reasoning_query_goal = "node_c";
      apply_arm_input(in, arm);
      DeliberationResult r = ag.deliberate_step(in);
      m.vsa_wm_mse += vec_mse(r.output_prediction, val) / 3.0;
      m.branches_expanded += r.decision_trace.reasoning_steps.size();
    }
  }

  compute_calibration(cal, m);
  const auto t1 = std::chrono::steady_clock::now();
  m.runtime_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return m;
}

double mean_of(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

double std_of(const std::vector<double>& v, double mu) {
  if (v.size() < 2) return 0.0;
  double s = 0.0;
  for (double x : v) {
    const double d = x - mu;
    s += d * d;
  }
  return std::sqrt(s / static_cast<double>(v.size() - 1));
}

double vec_vec_diff(const std::vector<double>& a, const std::vector<double>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s / static_cast<double>(n));
}

std::string resolve_logs_dir() {
  std::ifstream probe("Makefile");
  if (probe.good()) return "logs/stage6_3_2_hardening/";
  return "redqueen/logs/stage6_3_2_hardening/";
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_suffix;
  std::string only_split = "all";
  std::vector<std::uint64_t> custom_seeds;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--split" && i + 1 < argc) {
      only_split = argv[++i];
    } else if (a == "--out-suffix" && i + 1 < argc) {
      out_suffix = argv[++i];
    } else if (a == "--seeds" && i + 1 < argc) {
      std::stringstream ss(argv[++i]);
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) custom_seeds.push_back(std::stoull(tok));
      }
    }
  }

  std::vector<std::uint64_t> exploratory_seeds = {632101ULL, 632102ULL, 632103ULL, 632104ULL, 632105ULL};
  std::vector<std::uint64_t> confirmatory_seeds = {
      632201ULL, 632202ULL, 632203ULL, 632204ULL, 632205ULL,
      632206ULL, 632207ULL, 632208ULL, 632209ULL, 632210ULL,
  };
  if (!custom_seeds.empty()) {
    if (only_split == "exploratory") {
      exploratory_seeds = custom_seeds;
      confirmatory_seeds.clear();
    } else if (only_split == "confirmatory") {
      exploratory_seeds.clear();
      confirmatory_seeds = custom_seeds;
    }
  } else if (only_split == "exploratory") {
    confirmatory_seeds.clear();
  } else if (only_split == "confirmatory") {
    exploratory_seeds.clear();
  }

  std::vector<SeedMetrics> all_rows;
  all_rows.reserve(kArms.size() * (exploratory_seeds.size() + confirmatory_seeds.size()));

  auto run_split = [&](const std::string& split_name, const std::vector<std::uint64_t>& seeds) {
    if (seeds.empty()) return;
    std::cout << "=== Causal Ablation Split: " << split_name << " (" << seeds.size() << " seeds x "
              << kArms.size() << " arms) ===" << std::endl;
    for (std::uint64_t sd : seeds) {
      const auto ts0 = std::chrono::steady_clock::now();
      std::vector<double> full_act;
      std::vector<double> full_pred;
      for (std::size_t ai = 0; ai < kArms.size(); ++ai) {
        SeedMetrics row = run_arm_seed(kArms[ai], sd, split_name);
        if (ai == 0) {
          full_act = row.clean_action_sig;
          full_pred = row.clean_pred_sig;
        } else {
          row.action_diff_vs_full = vec_vec_diff(row.clean_action_sig, full_act);
          row.pred_diff_vs_full = vec_vec_diff(row.clean_pred_sig, full_pred);
        }
        all_rows.push_back(std::move(row));
      }
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
      std::cout << "  completed seed " << sd << " (" << std::fixed << std::setprecision(1) << sec << "s)" << std::endl;
    }
  };

  run_split("exploratory", exploratory_seeds);
  run_split("confirmatory", confirmatory_seeds);

  const std::string dir = resolve_logs_dir();

  // Write raw JSON (every single arm x seed record)
  {
    std::ofstream rf(dir + "causal_ablation_raw" + out_suffix + ".json");
    rf << std::fixed << std::setprecision(6);
    rf << "{\n  \"experiment\": \"stage6_3_2_causal_ablation_12arms\",\n";
    rf << "  \"arms_count\": " << kArms.size() << ",\n";
    rf << "  \"exploratory_seeds\": [";
    for (std::size_t i = 0; i < exploratory_seeds.size(); ++i)
      rf << (i ? ", " : "") << exploratory_seeds[i];
    rf << "],\n  \"confirmatory_seeds\": [";
    for (std::size_t i = 0; i < confirmatory_seeds.size(); ++i)
      rf << (i ? ", " : "") << confirmatory_seeds[i];
    rf << "],\n  \"rows\": [\n";
    for (std::size_t i = 0; i < all_rows.size(); ++i) {
      const auto& r = all_rows[i];
      rf << "    {"
         << "\"split\":\"" << r.split << "\","
         << "\"seed\":" << r.seed << ","
         << "\"arm\":\"" << r.arm << "\","
         << "\"clean_mse\":" << r.clean_mse << ","
         << "\"clean_mae\":" << r.clean_mae << ","
         << "\"shift_initial_mse\":" << r.shift_initial_mse << ","
         << "\"shift_adapted_mse\":" << r.shift_adapted_mse << ","
         << "\"ood_mse\":" << r.ood_mse << ","
         << "\"vsa_wm_mse\":" << r.vsa_wm_mse << ","
         << "\"clean_decision_change_rate\":" << r.clean_decision_change_rate << ","
         << "\"action_diff_vs_full\":" << r.action_diff_vs_full << ","
         << "\"pred_diff_vs_full\":" << r.pred_diff_vs_full << ","
         << "\"conflict_defer_rate\":" << r.conflict_defer_rate << ","
         << "\"ood_defer_rate\":" << r.ood_defer_rate << ","
         << "\"noise_defer_rate\":" << r.noise_defer_rate << ","
         << "\"brier_score\":" << r.brier_score << ","
         << "\"ece_10bin\":" << r.ece_10bin << ","
         << "\"false_confidence_rate\":" << r.false_confidence_rate << ","
         << "\"abstention_rate_hazard\":" << r.abstention_rate_hazard << ","
         << "\"abstention_rate_clean\":" << r.abstention_rate_clean << ","
         << "\"coverage\":" << r.coverage << ","
         << "\"selective_risk\":" << r.selective_risk << ","
         << "\"hyp_generated\":" << r.hyp_generated << ","
         << "\"hyp_active\":" << r.hyp_active << ","
         << "\"hyp_rejected\":" << r.hyp_rejected << ","
         << "\"hyp_revised\":" << r.hyp_revised << ","
         << "\"mean_indep_evidence\":" << r.mean_indep_evidence << ","
         << "\"conflict_detected_count\":" << r.conflict_detected_count << ","
         << "\"runtime_ms\":" << r.runtime_ms << ","
         << "\"tracked_bytes_end\":" << r.tracked_bytes_end << ","
         << "\"os_rss_kb_end\":" << r.os_rss_kb_end << ","
         << "\"branches_expanded\":" << r.branches_expanded
         << "}" << (i + 1 < all_rows.size() ? "," : "") << "\n";
    }
    rf << "  ]\n}\n";
  }

  // Write summary statistics JSON (mean, std, 95% CI, paired delta vs A_full) per split
  {
    std::ofstream sf(dir + "causal_ablation_summary.json");
    sf << std::fixed << std::setprecision(6);
    sf << "{\n  \"experiment\": \"stage6_3_2_causal_ablation_summary\",\n";
    sf << "  \"arm_descriptions\": {\n";
    for (std::size_t i = 0; i < kArms.size(); ++i) {
      sf << "    \"" << kArms[i].id << "\": \"" << kArms[i].description << "\""
         << (i + 1 < kArms.size() ? "," : "") << "\n";
    }
    sf << "  },\n  \"splits\": {\n";

    const std::vector<std::string> splits = {"exploratory", "confirmatory"};
    for (std::size_t si = 0; si < splits.size(); ++si) {
      const std::string& sp = splits[si];
      sf << "    \"" << sp << "\": {\n";
      for (std::size_t ai = 0; ai < kArms.size(); ++ai) {
        const std::string arm_id = kArms[ai].id;
        auto collect = [&](auto fn) {
          std::vector<double> vals;
          for (const auto& r : all_rows) {
            if (r.split == sp && r.arm == arm_id) vals.push_back(fn(r));
          }
          return vals;
        };
        auto emit_stat = [&](const char* key, const std::vector<double>& vals, bool comma) {
          const double mu = mean_of(vals);
          const double sd = std_of(vals, mu);
          const double ci95 = (vals.size() > 1) ? (1.96 * sd / std::sqrt(static_cast<double>(vals.size()))) : 0.0;
          sf << "        \"" << key << "\": {\"n\":" << vals.size()
             << ",\"mean\":" << mu << ",\"std\":" << sd << ",\"ci95\":" << ci95 << "}"
             << (comma ? "," : "") << "\n";
        };
        // Paired delta clean_mse vs A_full
        std::vector<double> d_clean_mse, d_shift_mse;
        for (const auto& r : all_rows) {
          if (r.split == sp && r.arm == arm_id) {
            for (const auto& a : all_rows) {
              if (a.split == sp && a.seed == r.seed && a.arm == "A_full") {
                d_clean_mse.push_back(r.clean_mse - a.clean_mse);
                d_shift_mse.push_back(r.shift_adapted_mse - a.shift_adapted_mse);
                break;
              }
            }
          }
        }
        sf << "      \"" << arm_id << "\": {\n";
        emit_stat("clean_mse", collect([](const SeedMetrics& r) { return r.clean_mse; }), true);
        emit_stat("clean_mae", collect([](const SeedMetrics& r) { return r.clean_mae; }), true);
        emit_stat("delta_clean_mse_vs_A", d_clean_mse, true);
        emit_stat("shift_adapted_mse", collect([](const SeedMetrics& r) { return r.shift_adapted_mse; }), true);
        emit_stat("delta_shift_mse_vs_A", d_shift_mse, true);
        emit_stat("ood_mse", collect([](const SeedMetrics& r) { return r.ood_mse; }), true);
        emit_stat("vsa_wm_mse", collect([](const SeedMetrics& r) { return r.vsa_wm_mse; }), true);
        emit_stat("pred_diff_vs_full", collect([](const SeedMetrics& r) { return r.pred_diff_vs_full; }), true);
        emit_stat("action_diff_vs_full", collect([](const SeedMetrics& r) { return r.action_diff_vs_full; }), true);
        emit_stat("clean_decision_change_rate", collect([](const SeedMetrics& r) { return r.clean_decision_change_rate; }), true);
        emit_stat("conflict_defer_rate", collect([](const SeedMetrics& r) { return r.conflict_defer_rate; }), true);
        emit_stat("ood_defer_rate", collect([](const SeedMetrics& r) { return r.ood_defer_rate; }), true);
        emit_stat("noise_defer_rate", collect([](const SeedMetrics& r) { return r.noise_defer_rate; }), true);
        emit_stat("brier_score", collect([](const SeedMetrics& r) { return r.brier_score; }), true);
        emit_stat("ece_10bin", collect([](const SeedMetrics& r) { return r.ece_10bin; }), true);
        emit_stat("false_confidence_rate", collect([](const SeedMetrics& r) { return r.false_confidence_rate; }), true);
        emit_stat("abstention_rate_hazard", collect([](const SeedMetrics& r) { return r.abstention_rate_hazard; }), true);
        emit_stat("abstention_rate_clean", collect([](const SeedMetrics& r) { return r.abstention_rate_clean; }), true);
        emit_stat("coverage", collect([](const SeedMetrics& r) { return r.coverage; }), true);
        emit_stat("selective_risk", collect([](const SeedMetrics& r) { return r.selective_risk; }), true);
        emit_stat("hyp_generated", collect([](const SeedMetrics& r) { return static_cast<double>(r.hyp_generated); }), true);
        emit_stat("hyp_revised", collect([](const SeedMetrics& r) { return static_cast<double>(r.hyp_revised); }), true);
        emit_stat("mean_indep_evidence", collect([](const SeedMetrics& r) { return r.mean_indep_evidence; }), true);
        emit_stat("conflict_detected_count", collect([](const SeedMetrics& r) { return static_cast<double>(r.conflict_detected_count); }), true);
        emit_stat("runtime_ms", collect([](const SeedMetrics& r) { return r.runtime_ms; }), true);
        emit_stat("tracked_bytes_end", collect([](const SeedMetrics& r) { return static_cast<double>(r.tracked_bytes_end); }), true);
        emit_stat("os_rss_kb_end", collect([](const SeedMetrics& r) { return static_cast<double>(r.os_rss_kb_end); }), false);
        sf << "      }" << (ai + 1 < kArms.size() ? "," : "") << "\n";
      }
      sf << "    }" << (si + 1 < splits.size() ? "," : "") << "\n";
    }
    sf << "  }\n}\n";
  }

  // Print concise confirmatory table to stdout
  std::cout << "\nConfirmatory Summary (n=10 paired seeds):\n";
  std::cout << std::left << std::setw(22) << "Arm"
            << std::right << std::setw(10) << "CleanMSE"
            << std::setw(10) << "ShiftMSE"
            << std::setw(10) << "VsaWmMSE"
            << std::setw(9) << "PredDiff"
            << std::setw(9) << "ActDiff"
            << std::setw(9) << "HazAbst"
            << std::setw(9) << "Brier"
            << std::setw(9) << "TimeMs" << "\n";
  std::cout << std::fixed << std::setprecision(4);
  for (const auto& arm : kArms) {
    double cm = 0, sm = 0, vm = 0, pd = 0, ad = 0, ha = 0, br = 0, tm = 0;
    int cnt = 0;
    for (const auto& r : all_rows) {
      if (r.split == "confirmatory" && r.arm == arm.id) {
        cm += r.clean_mse; sm += r.shift_adapted_mse; vm += r.vsa_wm_mse;
        pd += r.pred_diff_vs_full; ad += r.action_diff_vs_full;
        ha += r.abstention_rate_hazard; br += r.brier_score; tm += r.runtime_ms;
        ++cnt;
      }
    }
    const double d = static_cast<double>(std::max(1, cnt));
    std::cout << std::left << std::setw(22) << arm.id
              << std::right << std::setw(10) << cm / d
              << std::setw(10) << sm / d
              << std::setw(10) << vm / d
              << std::setw(9) << pd / d
              << std::setw(9) << ad / d
              << std::setw(9) << ha / d
              << std::setw(9) << br / d
              << std::setw(9) << tm / d << "\n";
  }
  std::cout << "\nSaved raw JSON: " << dir << "causal_ablation_raw.json\n";
  std::cout << "Saved summary JSON: " << dir << "causal_ablation_summary.json\n";
  return 0;
}
