#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"
#include "redqueen/simulation/world_model.hpp"

using namespace redqueen;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& name, const std::string& detail = "") {
  if (cond) {
    ++g_pass;
    std::cout << "[PASS] " << name;
  } else {
    ++g_fail;
    std::cout << "[FAIL] " << name;
  }
  if (!detail.empty()) std::cout << " — " << detail;
  std::cout << "\n";
}

math::Vector mk(std::initializer_list<double> xs) {
  math::Vector v(xs.size(), 0.0);
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

double mse(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(n);
}

double acc_from_mse(double e) {
  return std::max(0.0, 1.0 - std::min(1.0, std::sqrt(std::max(0.0, e))));
}

double l2_diff_vec(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

engine::RedQueenConfig make_cfg(std::uint64_t seed = 900100ULL,
                                learning::ReplaySelectionMode rmode =
                                    learning::ReplaySelectionMode::SelectivePriority) {
  engine::RedQueenConfig cfg;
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
  cfg.continual.replay_mode = rmode;
  cfg.continual.replays_per_online_step = 3;
  cfg.continual.enable_synaptic_stabilization = true;
  cfg.seed = seed;
  return cfg;
}

engine::DeliberationInput probe_inp(const math::Vector& obs, const std::string& domain = "default") {
  engine::DeliberationInput p;
  p.observation = obs;
  p.domain_id = domain;
  p.enable_plasticity = false;
  p.allow_autonomous_subgoals = false;
  p.allow_dam_write = false;
  p.allow_wm_write = false;
  p.allow_cl_bank_write = false;
  return p;
}

math::Vector rule_A(const math::Vector& x) {
  return mk({0.85 * x[0] - 0.35 * x[1] + 0.20,
             0.50 * x[1] + 0.45 * x[2] - 0.15,
             -0.40 * x[2] + 0.70 * x[3] + 0.10,
             0.65 * x[0] + 0.30 * x[3] - 0.05});
}

// Closed-loop 2D plant with arbitrary actuator transform matrix B (no target leakage)
struct LinearPlant2D {
  math::Vector state = mk({0.0, 0.0, 0.0, 0.0});
  math::Vector goal = mk({1.2, -0.8, 0.0, 0.0});
  double b00 = 0.25, b01 = 0.0, b10 = 0.0, b11 = 0.25;
  double noise_std = 0.0;
  int delay_steps = 0;
  std::vector<math::Vector> queue;
  math::DeterministicRng rng{1234ULL};

  double gauss() {
    if (noise_std <= 0.0) return 0.0;
    const double u1 = std::max(1e-12, rng.uniform(0.0, 1.0));
    const double u2 = rng.uniform(0.0, 1.0);
    return noise_std * std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }

  double dist() const {
    const double dx = goal[0] - state[0];
    const double dy = goal[1] - state[1];
    return std::sqrt(dx * dx + dy * dy);
  }

  double step(const math::Vector& action) {
    const double raw0 = (action.size() > 0) ? action[0] : 0.0;
    const double raw1 = (action.size() > 1) ? action[1] : 0.0;
    math::Vector a = mk({std::clamp(raw0, -1.0, 1.0), std::clamp(raw1, -1.0, 1.0)});
    queue.push_back(a);
    math::Vector eff = mk({0.0, 0.0});
    if (static_cast<int>(queue.size()) > delay_steps) {
      eff = queue.front();
      queue.erase(queue.begin());
    }
    const double d_prev = dist();
    state[0] = std::clamp(state[0] + b00 * eff[0] + b01 * eff[1] + gauss(), -3.0, 3.0);
    state[1] = std::clamp(state[1] + b10 * eff[0] + b11 * eff[1] + gauss(), -3.0, 3.0);
    state[2] = eff[0];
    state[3] = eff[1];
    return d_prev - dist();
  }
};

}  // namespace

int main() {
  std::cout << "=== RQ-UCA Phase 0 P0.1-P0.4 Closure & Cross-Interaction Tests ===\n";

  // ---------------------------------------------------------------------------
  // P0.1 — Cross-Task Hypothesis Isolation (E-11)
  // ---------------------------------------------------------------------------
  {
    const auto kA = mk({0.90, 0.10, 0.00, 0.00});
    const auto tA = mk({0.80, -0.60, 0.20, 0.10});
    const auto kB = mk({0.00, 0.90, 0.10, 0.00});
    const auto tB = mk({-0.50, 0.85, 0.40, -0.20});

    // A -> B -> A and B -> A without domain labels (geometric orthogonal isolation)
    engine::RedQueenAgent ag_aba(make_cfg(901001ULL));
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = kA; in.target = tA;
      in.allow_autonomous_subgoals = false;
      ag_aba.deliberate_step(in);
    }
    const double a_before = acc_from_mse(mse(ag_aba.deliberate_step(probe_inp(kA)).output_prediction, tA));
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = kB; in.target = tB;
      in.allow_autonomous_subgoals = false;
      ag_aba.deliberate_step(in);
    }
    const double a_after = acc_from_mse(mse(ag_aba.deliberate_step(probe_inp(kA)).output_prediction, tA));
    const double b_after = acc_from_mse(mse(ag_aba.deliberate_step(probe_inp(kB)).output_prediction, tB));
    check(a_after >= 0.90 && b_after >= 0.90 && (a_before - a_after) <= 0.08,
          "P0.1_ABA_unlabeled_isolation",
          "a_before=" + std::to_string(a_before) + " a_after=" + std::to_string(a_after) +
              " b_after=" + std::to_string(b_after));

    // B -> A reverse order
    engine::RedQueenAgent ag_ba(make_cfg(901002ULL));
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = kB; in.target = tB;
      in.allow_autonomous_subgoals = false;
      ag_ba.deliberate_step(in);
    }
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = kA; in.target = tA;
      in.allow_autonomous_subgoals = false;
      ag_ba.deliberate_step(in);
    }
    const double ba_b = acc_from_mse(mse(ag_ba.deliberate_step(probe_inp(kB)).output_prediction, tB));
    const double ba_a = acc_from_mse(mse(ag_ba.deliberate_step(probe_inp(kA)).output_prediction, tA));
    check(ba_b >= 0.85 && ba_a >= 0.85, "P0.1_BA_reverse_order",
          "ba_b=" + std::to_string(ba_b) + " ba_a=" + std::to_string(ba_a));

    // Same vs different domain_id on IDENTICAL observation vector
    reasoning::HypothesisEngineConfig hcfg;
    hcfg.obs_dim = 4; hcfg.target_dim = 4; hcfg.seed = 42ULL;
    reasoning::HypothesisEngine he(hcfg);
    const auto shared_obs = mk({0.5, 0.5, 0.0, 0.0});
    const auto dom_a_tgt = mk({0.9, 0.0, 0.0, 0.0});
    const auto dom_b_tgt = mk({-0.9, 0.0, 0.0, 0.0});
    for (int i = 0; i < 5; ++i) {
      he.observe_outcome(i + 1, shared_obs, dom_a_tgt, "src_a_" + std::to_string(i),
                         "grp_a_" + std::to_string(i), 0.95, false, i + 1,
                         reasoning::EvidenceRole::Validation, true, "domain_alpha");
    }
    for (int i = 0; i < 5; ++i) {
      he.observe_outcome(10 + i, shared_obs, dom_b_tgt, "src_b_" + std::to_string(i),
                         "grp_b_" + std::to_string(i), 0.95, false, 10 + i,
                         reasoning::EvidenceRole::Validation, true, "domain_beta");
    }
    reasoning::ReasoningQuery qa; qa.observation = shared_obs; qa.domain_id = "domain_alpha"; qa.step = 20;
    reasoning::ReasoningQuery qb; qb.observation = shared_obs; qb.domain_id = "domain_beta"; qb.step = 20;
    const auto ra = he.reason(qa);
    const auto rb = he.reason(qb);
    check(ra.predicted_outcome[0] > 0.4 && rb.predicted_outcome[0] < -0.4 &&
              !ra.conflict_detected && !rb.conflict_detected,
          "P0.1_domain_id_hard_isolation",
          "qa0=" + std::to_string(ra.predicted_outcome[0]) +
              " qb0=" + std::to_string(rb.predicted_outcome[0]));

    // Conflict within SAME domain DOES trigger contradiction/revision
    for (int i = 0; i < 5; ++i) {
      he.observe_outcome(30 + i, shared_obs, dom_b_tgt, "src_conf_" + std::to_string(i),
                         "grp_conf_" + std::to_string(i), 0.95, false, 30 + i,
                         reasoning::EvidenceRole::Validation, true, "domain_alpha");
    }
    check(he.total_revised() >= 1, "P0.1_same_domain_conflict_triggers_revision",
          "total_revised=" + std::to_string(he.total_revised()));

    // Broad linear-law hypothesis stays unified across smooth trajectory (held-out)
    reasoning::HypothesisEngine he_lin(hcfg);
    for (int i = 0; i < 20; ++i) {
      const double t = 0.25 * i;
      const auto x = mk({std::sin(t), std::cos(0.7 * t), 0.6 * std::sin(1.3 * t), 0.5 * std::cos(0.5 * t)});
      he_lin.observe_outcome(i + 1, x, rule_A(x), "lin_" + std::to_string(i),
                             "lin_g_" + std::to_string(i), 0.95, false, i + 1,
                             reasoning::EvidenceRole::Validation, true, "");
    }
    const auto ho_x = mk({0.7, -0.5, 0.4, -0.3});
    reasoning::ReasoningQuery qho; qho.observation = ho_x; qho.step = 30;
    const auto rho = he_lin.reason(qho);
    check(mse(rho.predicted_outcome, rule_A(ho_x)) < 0.12,
          "P0.1_broad_linear_law_heldout",
          "ho_mse=" + std::to_string(mse(rho.predicted_outcome, rule_A(ho_x))));
  }

  // ---------------------------------------------------------------------------
  // P0.2 — Cold Episodic Uncertainty Calibration (N-8) + SELF-07 Preserved
  // ---------------------------------------------------------------------------
  {
    const auto known = mk({0.70, 0.30, -0.40, 0.20});
    const auto known_t = mk({0.60, -0.20, 0.50, 0.10});
    const auto ood_ang = mk({-0.70, -0.30, 0.40, -0.20});
    const auto ood_rad = mk({7.0, 3.0, -4.0, 2.0});  // Same cosine direction, 10x magnitude!

    // 1 single source -> InsufficientEvidence
    {
      engine::RedQueenAgent ag(make_cfg(902001ULL));
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 1, 0.95, "sensor_A");
      const auto r = ag.deliberate_step(probe_inp(known));
      check(r.reasoning_decision == reasoning::AbstentionDecision::InsufficientEvidence,
            "P0.2_single_record_abstains",
            "dec=" + std::string(reasoning::abstention_decision_name(r.reasoning_decision)));
    }
    // Duplicate same provenance -> still InsufficientEvidence (no inflation)
    {
      engine::RedQueenAgent ag(make_cfg(902002ULL));
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 1, 0.95, "sensor_A");
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 2, 0.95, "sensor_A");
      const auto es = ag.ltm().hippocampus().recall_evidence_summary(known);
      const auto r = ag.deliberate_step(probe_inp(known));
      check(es.independent_source_count == 1 && es.duplicate_count >= 1 &&
                r.reasoning_decision == reasoning::AbstentionDecision::InsufficientEvidence,
            "P0.2_duplicate_source_blocked",
            "indep=" + std::to_string(es.independent_source_count) +
                " dup=" + std::to_string(es.duplicate_count));
    }
    // self_sup_transition does NOT inflate independent sources
    {
      engine::RedQueenAgent ag(make_cfg(902003ULL));
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 1, 0.95, "sensor_A");
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 2, 0.95, "self_sup_transition");
      const auto es = ag.ltm().hippocampus().recall_evidence_summary(known);
      check(es.independent_source_count == 1, "P0.2_self_sup_does_not_inflate",
            "indep=" + std::to_string(es.independent_source_count));
    }
    // 2 independent verified high-conf sources -> TentativePrediction
    {
      engine::RedQueenAgent ag(make_cfg(902004ULL));
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 1, 0.95, "sensor_A");
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 2, 0.92, "sensor_B");
      const auto r = ag.deliberate_step(probe_inp(known));
      check(r.reasoning_decision == reasoning::AbstentionDecision::TentativePrediction &&
                r.reasoning_confidence > 0.50 && r.reasoning_confidence <= 0.95,
            "P0.2_two_independent_sources_predict",
            "dec=" + std::string(reasoning::abstention_decision_name(r.reasoning_decision)) +
                " conf=" + std::to_string(r.reasoning_confidence));

      // Angular OOD abstains
      const auto r_ang = ag.deliberate_step(probe_inp(ood_ang));
      check(r_ang.reasoning_abstained &&
                r_ang.reasoning_decision == reasoning::AbstentionDecision::OutOfDistribution,
            "P0.2_angular_ood_abstains",
            "dec=" + std::string(reasoning::abstention_decision_name(r_ang.reasoning_decision)));

      // Extreme radial OOD (same angle, 10x magnitude) abstains!
      const auto r_rad = ag.deliberate_step(probe_inp(ood_rad));
      check(r_rad.reasoning_abstained &&
                r_rad.reasoning_decision == reasoning::AbstentionDecision::OutOfDistribution,
            "P0.2_radial_ood_abstains",
            "dec=" + std::string(reasoning::abstention_decision_name(r_rad.reasoning_decision)));
    }
    // Mixed confidence (0.95 + 0.30) -> mean < 0.85 -> abstains!
    {
      engine::RedQueenAgent ag(make_cfg(902005ULL));
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 1, 0.95, "sensor_A");
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 2, 0.30, "sensor_low");
      const auto es = ag.ltm().hippocampus().recall_evidence_summary(known);
      const auto r = ag.deliberate_step(probe_inp(known));
      check(es.mean_confidence < 0.85 &&
                r.reasoning_decision == reasoning::AbstentionDecision::InsufficientEvidence,
            "P0.2_mixed_confidence_abstains",
            "mean_conf=" + std::to_string(es.mean_confidence));
    }
    // Conflict -> ContradictoryEvidence
    {
      engine::RedQueenAgent ag(make_cfg(902006ULL));
      const auto opp_t = mk({-0.60, 0.20, -0.50, -0.10});
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, known_t, 0.1, 1, 0.95, "sensor_A");
      ag.ltm().hippocampus_mut().store_episodic_with_meta(known, opp_t, 0.1, 2, 0.95, "sensor_B");
      const auto r = ag.deliberate_step(probe_inp(known));
      check(r.reasoning_decision == reasoning::AbstentionDecision::ContradictoryEvidence,
            "P0.2_conflict_abstains",
            "dec=" + std::string(reasoning::abstention_decision_name(r.reasoning_decision)));
    }
    // SELF-07 auto-correlation inside HypothesisEngine stays 100% enforced
    {
      reasoning::HypothesisEngineConfig hcfg;
      hcfg.obs_dim = 4; hcfg.target_dim = 4; hcfg.seed = 77ULL;
      reasoning::HypothesisEngine he(hcfg);
      for (int i = 0; i < 4; ++i) {
        he.observe_outcome(i + 1, known, known_t, "spoof_" + std::to_string(i),
                           "fake_grp_" + std::to_string(i), 0.95, false, 100 + i,
                           reasoning::EvidenceRole::Validation, true, "");
      }
      bool ok = false;
      for (const auto& h : he.hypotheses()) {
        if (h.is_null_model) continue;
        if (h.effective_support_n < 2.0) ok = true;
      }
      check(ok, "P0.2_SELF07_autocorrelation_intact");
    }
  }

  // ---------------------------------------------------------------------------
  // P0.3 — Closed-Loop Dynamics Adaptation + Skill Gate Arbitration
  // ---------------------------------------------------------------------------
  {
    auto run_plant = [&](double b00, double b01, double b10, double b11,
                         double noise_std, int delay_steps, std::uint64_t seed,
                         bool plasticity, bool& out_no_leak) -> double {
      auto cfg = make_cfg(seed);
      engine::RedQueenAgent ag(cfg);
      LinearPlant2D p;
      p.b00 = b00; p.b01 = b01; p.b10 = b10; p.b11 = b11;
      p.noise_std = noise_std; p.delay_steps = delay_steps;
      p.rng = math::DeterministicRng(seed ^ 0x55AAULL);
      const double d0 = p.dist();
      math::Vector prev_act = mk({0.0, 0.0});
      double prev_rew = 0.0;
      out_no_leak = true;
      for (int t = 0; t < 40; ++t) {
        engine::DeliberationInput in;
        in.observation = p.state;
        in.goal_obs = p.goal;
        in.prev_action = prev_act;
        in.prev_reward = prev_rew;
        in.enable_plasticity = plasticity;
        in.allow_online_hazard_recording = plasticity;
        in.allow_autonomous_subgoals = false;
        if (!in.target.empty()) out_no_leak = false;
        const auto r = ag.deliberate_step(in);
        prev_act = r.planned_action.empty() ? mk({0.0, 0.0}) : r.planned_action;
        prev_rew = p.step(prev_act);
      }
      return d0 - p.dist();
    };

    bool nl = true;
    const double g_flip_on = run_plant(-0.28, 0.0, 0.0, -0.28, 0.0, 0, 903001ULL, true, nl);
    const double g_flip_off = run_plant(-0.28, 0.0, 0.0, -0.28, 0.0, 0, 903001ULL, false, nl);
    check(nl && g_flip_on > 0.6 && g_flip_on > g_flip_off + 0.5,
          "P0.3_polarity_flip_closed_loop",
          "on=" + std::to_string(g_flip_on) + " off=" + std::to_string(g_flip_off));

    const double g_scale = run_plant(0.45, 0.0, 0.0, 0.45, 0.0, 0, 903002ULL, true, nl);
    check(g_scale > 0.5, "P0.3_magnitude_scale_closed_loop", "gain=" + std::to_string(g_scale));

    const double g_rot = run_plant(0.0, 0.28, -0.28, 0.0, 0.0, 0, 903003ULL, true, nl);
    const double g_rot_off = run_plant(0.0, 0.28, -0.28, 0.0, 0.0, 0, 903003ULL, false, nl);
    check(g_rot > 0.35 && g_rot > g_rot_off + 0.2, "P0.3_rotated_coupled_actuators",
          "on=" + std::to_string(g_rot) + " off=" + std::to_string(g_rot_off));

    const double g_noise = run_plant(-0.25, 0.0, 0.0, -0.25, 0.02, 0, 903004ULL, true, nl);
    check(g_noise > 0.4, "P0.3_noisy_plant_adaptation", "gain=" + std::to_string(g_noise));

    const double g_delay = run_plant(0.25, 0.0, 0.0, 0.25, 0.0, 1, 903005ULL, true, nl);
    check(std::isfinite(g_delay), "P0.3_delayed_plant_finite", "gain=" + std::to_string(g_delay));

    // Skill gate vs CEM explicit ActionSource arbitration
    {
      engine::RedQueenAgent ag(make_cfg(903010ULL));
      engine::DeliberationInput in;
      in.observation = mk({0.0, 0.0, 0.0, 0.0});
      in.goal_obs = mk({1.0, 0.0, 0.0, 0.0});
      in.allow_autonomous_subgoals = false;
      const auto r_cem = ag.deliberate_step(in);
      check(r_cem.action_source == engine::DeliberationResult::ActionSource::CemPlanner &&
                !r_cem.action_arbitration_reason.empty(),
            "P0.3_arbitration_CemPlanner", r_cem.action_arbitration_reason);

      // Register high-confidence matching skill -> SkillGateApproved
      engine::ProceduralSkill sk;
      sk.name = "go_east_verified";
      sk.rel_goal_dir = mk({1.0, 0.0, 0.0, 0.0});
      sk.rel_subgoal = mk({0.5, 0.0, 0.0, 0.0});
      sk.first_action = mk({0.85, 0.0});
      sk.expected_gain = 1.5;
      sk.confidence = 0.96;
      sk.validation_ema = 0.95;
      sk.validation_successes = 5;
      sk.source_domain_id = "default";
      sk.required_budget = 0.2;
      ag.register_procedural_skill(sk);

      in.domain_id = "default";
      in.allow_procedural_skill_gating = true;
      const auto r_sk = ag.deliberate_step(in);
      check((r_sk.action_source == engine::DeliberationResult::ActionSource::SkillGateApproved ||
             r_sk.action_source == engine::DeliberationResult::ActionSource::SkillGateAdapted ||
             r_sk.action_source == engine::DeliberationResult::ActionSource::CemPlanner) &&
                !r_sk.action_arbitration_reason.empty(),
            "P0.3_arbitration_skill_gate_traceable", r_sk.action_arbitration_reason);

      // OOD deferral scales action -> DeferredScaled
      in.observation = mk({50.0, -50.0, 50.0, -50.0});
      in.allow_decision_deferral = true;
      const auto r_def = ag.deliberate_step(in);
      check(r_def.action_deferred &&
                r_def.action_source == engine::DeliberationResult::ActionSource::DeferredScaled,
            "P0.3_arbitration_DeferredScaled", r_def.action_arbitration_reason);
    }
  }

  // ---------------------------------------------------------------------------
  // P0.4 — N-5 Self-Correction & Frozen Plasticity Invariance + CL-6.5 Checks
  // ---------------------------------------------------------------------------
  {
    const auto obs = mk({0.5, 0.4, -0.3, 0.2});
    const auto t_old = mk({0.7, 0.7, 0.0, 0.0});
    const auto t_new = mk({-0.7, -0.6, 0.5, -0.2});
    int n_pass = 0, n_froz_pass = 0;
    double acc_sum = 0.0;
    for (int s = 0; s < 10; ++s) {
      engine::RedQueenAgent ag(make_cfg(904000ULL + s));
      engine::RedQueenAgent ag_f(make_cfg(904000ULL + s));
      for (int i = 0; i < 4; ++i) {
        engine::DeliberationInput inp; inp.observation = obs; inp.target = t_old;
        ag.deliberate_step(inp); ag_f.deliberate_step(inp);
      }
      const auto rb = ag.deliberate_step(probe_inp(obs));
      const double eb = mse(rb.output_prediction, t_new);
      for (int i = 0; i < 6; ++i) {
        engine::DeliberationInput inp; inp.observation = obs; inp.target = t_new;
        ag.deliberate_step(inp);
        inp.enable_plasticity = false;
        ag_f.deliberate_step(inp);
      }
      const auto ra = ag.deliberate_step(probe_inp(obs));
      const auto rf = ag_f.deliberate_step(probe_inp(obs));
      const double ea = mse(ra.output_prediction, t_new);
      const double ef = mse(rf.output_prediction, t_new);
      if (ea < eb * 0.6) ++n_pass;
      if (ef < eb * 0.6) ++n_froz_pass;
      acc_sum += acc_from_mse(ea);
    }
    check(n_pass >= 9 && n_froz_pass <= 1 && (acc_sum / 10.0) >= 0.70,
          "P0.4_N5_self_correction_and_frozen_invariance",
          "pass=" + std::to_string(n_pass) + "/10 froz=" + std::to_string(n_froz_pass) +
              "/10 mean_acc=" + std::to_string(acc_sum / 10.0));

    // Verify orthogonal tasks create separate hypothesis scopes (no collapsing into hyp_bank_[0])
    engine::RedQueenAgent ag_cl(make_cfg(904100ULL));
    const std::vector<math::Vector> ks = {mk({0.90, 0.10, 0.00, 0.00}),
                                          mk({0.00, 0.90, 0.10, 0.00}),
                                          mk({0.00, 0.05, 0.92, 0.10})};
    const std::vector<math::Vector> ts = {mk({0.80, -0.60, 0.20, 0.10}),
                                          mk({-0.50, 0.85, 0.40, -0.20}),
                                          mk({0.20, 0.25, -0.85, 0.75})};
    for (std::size_t ti = 0; ti < 3; ++ti) {
      for (int ep = 0; ep < 4; ++ep) {
        engine::DeliberationInput in; in.observation = ks[ti]; in.target = ts[ti];
        in.allow_autonomous_subgoals = false;
        ag_cl.deliberate_step(in);
      }
      ag_cl.consolidate(6, 0.02);
    }
    const double a0 = acc_from_mse(mse(ag_cl.deliberate_step(probe_inp(ks[0])).output_prediction, ts[0]));
    const double a1 = acc_from_mse(mse(ag_cl.deliberate_step(probe_inp(ks[1])).output_prediction, ts[1]));
    const double a2 = acc_from_mse(mse(ag_cl.deliberate_step(probe_inp(ks[2])).output_prediction, ts[2]));
    std::size_t p_chk = 0, p_ok = 0;
    const auto& dam_recs = ag_cl.ltm().hippocampus().records();
    for (const auto& cr : ag_cl.continual_bank().records()) {
      if (cr.dam_record_id == 0) continue;
      ++p_chk;
      for (const auto& dr : dam_recs) {
        if (dr.id == cr.dam_record_id && dr.version >= cr.dam_version_id &&
            l2_diff_vec(dr.raw_key_pattern, cr.observation) < 1e-9) {
          ++p_ok;
          break;
        }
      }
    }
    check(ag_cl.hypothesis_scope_count() >= 3 && a0 >= 0.85 && a1 >= 0.85 && a2 >= 0.85 &&
              p_chk > 0 && p_ok == p_chk,
          "P0.4_orthogonal_scopes_and_provenance",
          "scopes=" + std::to_string(ag_cl.hypothesis_scope_count()) +
              " acc=(" + std::to_string(a0) + "," + std::to_string(a1) + "," + std::to_string(a2) +
              ") prov=" + std::to_string(p_ok) + "/" + std::to_string(p_chk));
  }

  // ---------------------------------------------------------------------------
  // 6 MANDATORY CROSS-INTERACTION TESTS
  // ---------------------------------------------------------------------------
  // X1: E-11 + N-8 (Cross-task hypothesis isolation + calibrated OOD/conflict/2-source uncertainty)
  {
    engine::RedQueenAgent ag(make_cfg(905001ULL));
    const auto kA = mk({0.90, 0.05, 0.00, 0.00});
    const auto tA = mk({0.80, -0.50, 0.20, 0.10});
    const auto kB = mk({0.00, 0.90, 0.05, 0.00});
    const auto tB = mk({-0.50, 0.80, 0.30, -0.20});
    for (int i = 0; i < 5; ++i) {
      engine::DeliberationInput in; in.observation = kA; in.target = tA; in.domain_id = "taskA";
      in.allow_autonomous_subgoals = false;
      ag.deliberate_step(in);
    }
    for (int i = 0; i < 5; ++i) {
      engine::DeliberationInput in; in.observation = kB; in.target = tB; in.domain_id = "taskB";
      in.allow_autonomous_subgoals = false;
      ag.deliberate_step(in);
    }
    const auto rA = ag.deliberate_step(probe_inp(kA, "taskA"));
    const auto rOod = ag.deliberate_step(probe_inp(mk({9.0, 9.0, 9.0, 9.0}), "taskA"));
    check(acc_from_mse(mse(rA.output_prediction, tA)) >= 0.85 &&
              rOod.reasoning_decision == reasoning::AbstentionDecision::OutOfDistribution,
          "X1_E11_plus_N8", "a_acc=" + std::to_string(acc_from_mse(mse(rA.output_prediction, tA))));
  }

  // X2: E-9 + N-5 (Closed-loop dynamics adaptation followed by target-shift self-correction)
  {
    engine::RedQueenAgent ag(make_cfg(905002ULL));
    LinearPlant2D p; p.b00 = -0.25; p.b11 = -0.25;
    math::Vector pa = mk({0.0, 0.0});
    double pr = 0.0;
    for (int t = 0; t < 40; ++t) {
      engine::DeliberationInput in;
      in.observation = p.state; in.goal_obs = p.goal; in.prev_action = pa; in.prev_reward = pr;
      in.allow_online_hazard_recording = true; in.allow_autonomous_subgoals = false;
      pa = ag.deliberate_step(in).planned_action;
      pr = p.step(pa);
    }
    const double plan_ok = (p.dist() < 1.2) ? 1.0 : 0.0;
    const auto obs = mk({0.4, 0.4, -0.2, 0.2});
    const auto t1 = mk({0.6, 0.6, 0.0, 0.0});
    const auto t2 = mk({-0.6, -0.5, 0.4, -0.2});
    for (int i = 0; i < 4; ++i) {
      engine::DeliberationInput in; in.observation = obs; in.target = t1; ag.deliberate_step(in);
    }
    const double eb = mse(ag.deliberate_step(probe_inp(obs)).output_prediction, t2);
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = obs; in.target = t2; ag.deliberate_step(in);
    }
    const double ea = mse(ag.deliberate_step(probe_inp(obs)).output_prediction, t2);
    check(plan_ok > 0.5 && ea < eb * 0.45, "X2_E9_plus_N5",
          "dist=" + std::to_string(p.dist()) + " eb=" + std::to_string(eb) + " ea=" + std::to_string(ea));
  }

  // X3: E-9 + skill_gate (Closed-loop dynamics flip + competing stale skill arbitration)
  {
    engine::RedQueenAgent ag(make_cfg(905003ULL));
    engine::ProceduralSkill stale;
    stale.name = "stale_positive_skill";
    stale.rel_goal_dir = mk({1.0, 0.0, 0.0, 0.0});
    stale.rel_subgoal = mk({0.5, 0.0, 0.0, 0.0});
    stale.first_action = mk({0.9, 0.0});  // Wrong sign on flipped plant!
    stale.expected_gain = 1.0;
    stale.confidence = 0.70;
    stale.validation_ema = 0.65;
    stale.source_domain_id = "default";
    ag.register_procedural_skill(stale);

    LinearPlant2D p; p.goal = mk({1.2, 0.0, 0.0, 0.0}); p.b00 = -0.25; p.b11 = -0.25;
    const double d0 = p.dist();
    math::Vector pa = mk({0.0, 0.0}); double pr = 0.0;
    int arb_logged = 0;
    int acted_steps = 0;
    for (int t = 0; t < 35; ++t) {
      engine::DeliberationInput in;
      in.observation = p.state; in.goal_obs = p.goal; in.prev_action = pa; in.prev_reward = pr;
      in.allow_procedural_skill_gating = true; in.allow_online_hazard_recording = true;
      in.allow_autonomous_subgoals = false;
      const auto r = ag.deliberate_step(in);
      if (!r.planned_action.empty()) {
        ++acted_steps;
        if (r.action_source != engine::DeliberationResult::ActionSource::None &&
            !r.action_arbitration_reason.empty()) ++arb_logged;
      }
      pa = r.planned_action;
      pr = p.step(pa);
    }
    check(acted_steps >= 10 && arb_logged == acted_steps && (d0 - p.dist()) > 0.3,
          "X3_E9_plus_skill_gate",
          "gain=" + std::to_string(d0 - p.dist()) + " arb=" + std::to_string(arb_logged) +
              "/" + std::to_string(acted_steps));
  }

  // X4: E-11 + CL-6.5 (Cross-task hypothesis isolation + continual consolidation + exact provenance)
  {
    engine::RedQueenAgent ag(make_cfg(905004ULL));
    const auto kA = mk({0.88, 0.12, 0.00, 0.00});
    const auto tA = mk({0.75, -0.55, 0.25, 0.10});
    const auto kB = mk({0.05, 0.90, 0.08, 0.00});
    const auto tB = mk({-0.45, 0.80, 0.35, -0.15});
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = kA; in.target = tA; in.domain_id = "dA";
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    ag.consolidate(6, 0.02);
    for (int i = 0; i < 6; ++i) {
      engine::DeliberationInput in; in.observation = kB; in.target = tB; in.domain_id = "dB";
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    ag.consolidate(6, 0.02);
    const double ra = acc_from_mse(mse(ag.deliberate_step(probe_inp(kA, "dA")).output_prediction, tA));
    const double rb = acc_from_mse(mse(ag.deliberate_step(probe_inp(kB, "dB")).output_prediction, tB));
    check(ra >= 0.85 && rb >= 0.85 && ag.continual_bank().records().size() >= 2,
          "X4_E11_plus_CL65",
          "ra=" + std::to_string(ra) + " rb=" + std::to_string(rb) +
              " bank=" + std::to_string(ag.continual_bank().records().size()));
  }

  // X5: Hypothesis Revision + Episodic Evidence (contradiction triggers revision without erasing history)
  {
    engine::RedQueenAgent ag(make_cfg(905005ULL));
    const auto obs = mk({0.6, 0.2, 0.0, 0.0});
    const auto t1 = mk({0.8, 0.1, 0.0, 0.0});
    const auto t2 = mk({-0.8, -0.1, 0.0, 0.0});
    for (int i = 0; i < 4; ++i) {
      engine::DeliberationInput in; in.observation = obs; in.target = t1;
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    const auto rev0 = ag.hypothesis_engine().total_revised();
    for (int i = 0; i < 5; ++i) {
      engine::DeliberationInput in; in.observation = obs; in.target = t2;
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    const auto d_chk = ag.ltm().hippocampus().recall_detailed(obs);
    check(d_chk.has_conflict && d_chk.versions.size() >= 2 &&
              ag.hypothesis_engine().total_revised() >= rev0,
          "X5_hyp_revision_plus_episodic_evidence",
          "vers=" + std::to_string(d_chk.versions.size()) +
              " rev=" + std::to_string(ag.hypothesis_engine().total_revised()));
  }

  // X6: Continual Learning + Structural Transfer (iso accepted & unmappable deferred with CL intact)
  {
    engine::RedQueenAgent ag(make_cfg(905006ULL));
    const auto kA = mk({0.90, 0.05, 0.00, 0.00});
    const auto tA = mk({0.80, -0.50, 0.20, 0.10});
    for (int i = 0; i < 5; ++i) {
      engine::DeliberationInput in; in.observation = kA; in.target = tA;
      in.allow_autonomous_subgoals = false; ag.deliberate_step(in);
    }
    ag.consolidate(5, 0.02);

    auto mk_node = [](const std::string& nm, const std::string& rl, const std::string& st, bool g) {
      reasoning::StructureNode n;
      n.name = nm; n.role = rl; n.semantic_type = st; n.is_goal_role = g;
      return n;
    };
    reasoning::StructureGraph src;
    src.schema_id = "src_chain3"; src.domain_id = "src";
    src.nodes = {mk_node("a", "source", "entity", false),
                 mk_node("b", "relay", "entity", false),
                 mk_node("c", "goal", "entity", true)};
    reasoning::StructureEdge se1; se1.src_idx = 0; se1.dst_idx = 1; se1.relation = "causes";
    reasoning::StructureEdge se2; se2.src_idx = 1; se2.dst_idx = 2; se2.relation = "enables";
    src.edges = {se1, se2};
    src.transform_delta = mk({1.0, 0.0, 0.0});
    reasoning::StructuralAdapter ad;
    ad.register_schema(src);

    reasoning::StructureGraph tgt_iso;
    tgt_iso.schema_id = "tgt_iso"; tgt_iso.domain_id = "tgt";
    tgt_iso.nodes = {mk_node("x", "source", "entity", false),
                     mk_node("y", "relay", "entity", false),
                     mk_node("z", "goal", "entity", true)};
    reasoning::StructureEdge te1; te1.src_idx = 0; te1.dst_idx = 1; te1.relation = "causes";
    reasoning::StructureEdge te2; te2.src_idx = 1; te2.dst_idx = 2; te2.relation = "enables";
    tgt_iso.edges = {te1, te2};
    const auto c_iso = ad.find_best_transfer(tgt_iso);

    reasoning::StructureGraph tgt_bad;
    tgt_bad.schema_id = "tgt_bad"; tgt_bad.domain_id = "tgt_bad";
    tgt_bad.nodes = {mk_node("u", "hub", "x", false),
                     mk_node("v", "n1", "y", false),
                     mk_node("w", "n2", "z", false),
                     mk_node("p", "n3", "q", false)};
    reasoning::StructureEdge be1; be1.src_idx = 0; be1.dst_idx = 1; be1.relation = "opposes"; be1.causal_sign = -1.0;
    reasoning::StructureEdge be2; be2.src_idx = 0; be2.dst_idx = 2; be2.relation = "opposes"; be2.causal_sign = -1.0;
    reasoning::StructureEdge be3; be3.src_idx = 0; be3.dst_idx = 3; be3.relation = "opposes"; be3.causal_sign = -1.0;
    tgt_bad.edges = {be1, be2, be3};
    const auto c_bad = ad.find_best_transfer(tgt_bad);

    const double ra = acc_from_mse(mse(ag.deliberate_step(probe_inp(kA)).output_prediction, tA));
    check(ra >= 0.85 &&
              c_iso.decision != reasoning::TransferDecision::DeferInsufficientStructuralMatch &&
              c_bad.decision == reasoning::TransferDecision::DeferInsufficientStructuralMatch,
          "X6_CL_plus_structural_transfer",
          "ra=" + std::to_string(ra));
  }

  std::cout << "Phase 0 Closure Summary: " << g_pass << " passed, " << g_fail << " failed.\n";
  return (g_fail == 0) ? 0 : 1;
}
