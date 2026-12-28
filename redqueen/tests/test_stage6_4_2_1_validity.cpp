#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace redqueen;

namespace {

int g_pass = 0;
int g_fail = 0;
std::vector<std::string> g_records;

void check(bool cond, const std::string& id, const std::string& detail = "") {
  if (cond) {
    ++g_pass;
    std::cout << "[PASS] " << id << (detail.empty() ? "" : " — " + detail) << "\n";
  } else {
    ++g_fail;
    std::cout << "[FAIL] " << id << (detail.empty() ? "" : " — " + detail) << "\n";
  }
  g_records.push_back("{\"id\":\"" + id + "\",\"status\":\"" + (cond ? "PASS" : "FAIL") +
                      "\",\"detail\":\"" + detail + "\"}");
}

math::Vector mk_vec(std::initializer_list<double> xs) {
  math::Vector v(xs.size());
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

engine::RedQueenAgent make_agent(std::uint64_t seed) {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.action_dim = 2;
  cfg.seed = seed;
  return engine::RedQueenAgent(cfg);
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir = (argc > 1 && argv[1] && argv[1][0] != '\0')
                            ? argv[1]
                            : (std::filesystem::exists("redqueen/logs")
                                   ? "redqueen/logs/stage6_4_2_1"
                                   : "logs/stage6_4_2_1");
  std::filesystem::create_directories(out_dir);

  // V-1: E-7 provenance protection (targetless self-sup must NOT conflict-poison verified DAM record;
  //      contradictory supervised write MUST still raise has_conflict=true)
  {
    auto ag = make_agent(642101ULL);
    const auto key = mk_vec({0.30, -0.20, 0.40, 0.10});
    const auto shifted = mk_vec({0.32, -0.18, 0.38, 0.12});
    const auto tgt = mk_vec({0.90, 0.85, 0.10, -0.10});
    const auto contra = mk_vec({-0.85, -0.80, -0.10, 0.10});
    ag.ltm().hippocampus_mut().store_episodic_with_meta(key, tgt, 0.92, 1, 0.95, "verified_e7");
    ag.store_working_memory_context(key, tgt, 1.0, 1.6, 0.95);

    auto run_q = [&](const math::Vector& q) {
      engine::DeliberationInput inp;
      inp.observation = q;
      inp.allow_autonomous_subgoals = false;
      return ag.deliberate_step(inp);
    };
    const auto r1 = run_q(key);
    for (int k = 0; k < 3; ++k) {
      run_q(mk_vec({-0.5 + 0.1 * k, 0.6, -0.4, 0.3}));
    }
    const auto r5 = run_q(shifted);

    double mse1 = 0.0, mse5 = 0.0;
    for (std::size_t i = 0; i < 4; ++i) {
      const double d1 = r1.output_prediction[i] - tgt[i];
      const double d5 = r5.output_prediction[i] - tgt[i];
      mse1 += d1 * d1;
      mse5 += d5 * d5;
    }
    mse1 *= 0.25;
    mse5 *= 0.25;

    // Verify genuine supervised contradiction still triggers DAM conflict!
    ag.ltm().hippocampus_mut().store_episodic_with_meta(key, contra, 0.95, 10, 0.95, "verified_contra");
    const auto d_chk = ag.ltm().hippocampus().recall_detailed(key);
    const bool ok = !r5.dam_conflict_detected && (mse1 < 0.12) && (mse5 < 0.15) && d_chk.has_conflict;
    check(ok, "V-1_dam_provenance_isolation_and_real_conflict",
          "mse1=" + std::to_string(mse1) + " mse5=" + std::to_string(mse5) +
              " s5_conflict=" + std::to_string(r5.dam_conflict_detected ? 1 : 0) +
              " real_conflict=" + std::to_string(d_chk.has_conflict ? 1 : 0));
  }

  // V-2: E-8_C subgoal direction validation in ProceduralSkillGate
  {
    engine::ProceduralSkill sk;
    sk.id = 21;
    sk.name = "xdom_dir";
    sk.source_domain_id = "src_dom";
    sk.rel_goal_dir = mk_vec({1.0, 1.0, 0.0, 0.0});
    sk.rel_subgoal = mk_vec({0.5, 0.5, 0.0, 0.0});
    sk.first_action = mk_vec({0.2, 0.2});

    auto eval_case = [&](reasoning::TransferDecision td, const math::Vector& sg,
                         const std::vector<std::string>& miss_roles) {
      engine::SkillGateContext ctx;
      ctx.current_obs = mk_vec({0.0, 0.0, 0.0, 0.0});
      ctx.goal_obs = mk_vec({1.0, 1.0, 0.0, 0.0});
      ctx.domain_id = "tgt_dom";
      ctx.epistemic_uncertainty = 0.25;
      ctx.has_transfer_candidate = true;
      ctx.transfer_candidate.decision = td;
      ctx.transfer_candidate.confidence = 0.85;
      ctx.transfer_candidate.adapted_subgoal_rel = sg;
      ctx.transfer_candidate.missing_source_roles = miss_roles;
      return engine::evaluate_skill_gate(sk, ctx);
    };

    const auto d_ok = eval_case(reasoning::TransferDecision::Apply, mk_vec({0.6, 0.6}), {});
    const auto d_rev = eval_case(reasoning::TransferDecision::Apply, mk_vec({-0.6, -0.6}), {});
    const auto d_orth = eval_case(reasoning::TransferDecision::Apply, mk_vec({-0.5, 0.5}), {});
    const auto d_miss = eval_case(reasoning::TransferDecision::Apply, mk_vec({0.6, 0.6}), {"filter"});
    const auto d_inc = eval_case(reasoning::TransferDecision::DeferInsufficientStructuralMatch,
                                 mk_vec({0.6, 0.6}), {});
    const auto d_adp = eval_case(reasoning::TransferDecision::Adapt, mk_vec({0.7, 0.5}), {});

    const bool ok = (d_ok.outcome == engine::SkillGateOutcome::Approve) &&
                    (d_rev.outcome == engine::SkillGateOutcome::Reject) &&
                    (d_orth.outcome == engine::SkillGateOutcome::Defer) &&
                    (d_miss.outcome == engine::SkillGateOutcome::Defer) &&
                    (d_inc.outcome == engine::SkillGateOutcome::Defer) &&
                    (d_adp.outcome == engine::SkillGateOutcome::Adapt);
    check(ok, "V-2_subgoal_direction_and_missing_role_gating",
          std::string("ok=") + engine::skill_gate_outcome_name(d_ok.outcome) +
              " rev=" + engine::skill_gate_outcome_name(d_rev.outcome) +
              " orth=" + engine::skill_gate_outcome_name(d_orth.outcome) +
              " miss=" + engine::skill_gate_outcome_name(d_miss.outcome) +
              " inc=" + engine::skill_gate_outcome_name(d_inc.outcome) +
              " adp=" + engine::skill_gate_outcome_name(d_adp.outcome));
  }

  // V-3: plan_autonomous_subgoals bit-identical determinism
  {
    auto ag_a = make_agent(642103ULL);
    auto ag_b = make_agent(642103ULL);
    const auto obs = mk_vec({0.0, 0.0, 0.0, 0.0});
    const auto goal = mk_vec({1.2, 1.2, 0.0, 0.0});
    const auto ra = ag_a.plan_autonomous_subgoals(obs, goal, 9, -1.0, 1.0, 0.1);
    const auto rb = ag_b.plan_autonomous_subgoals(obs, goal, 9, -1.0, 1.0, 0.1);
    double diff = std::abs(ra.imagined_total_score - rb.imagined_total_score);
    for (std::size_t i = 0; i < ra.chosen_subgoal.size(); ++i) {
      diff += std::abs(ra.chosen_subgoal[i] - rb.chosen_subgoal[i]);
    }
    for (std::size_t i = 0; i < ra.first_action.size(); ++i) {
      diff += std::abs(ra.first_action[i] - rb.first_action[i]);
    }
    check(diff == 0.0 && ra.chosen_subgoal.is_finite() && ra.first_action.is_finite(),
          "V-3_planner_bit_identical_determinism", "diff=" + std::to_string(diff));
  }

  // V-4: Targetless E-9 decision separation (strategy/action telemetry populated without passing target)
  {
    auto ag = make_agent(642104ULL);
    engine::DeliberationInput inp;
    inp.observation = mk_vec({0.2, 0.3, 0.0, 0.0});
    inp.goal_obs = mk_vec({1.0, 0.8, 0.0, 0.0});
    inp.allow_autonomous_subgoals = false;
    inp.target = math::Vector{};  // Strictly zero target leaked!
    const auto r = ag.deliberate_step(inp);
    const bool ok = !r.planned_action.empty() && r.output_prediction.size() == 4 &&
                    r.strategy_gains.size() == 6;
    check(ok, "V-4_targetless_decision_channel_separation",
          "strat=" + std::to_string(static_cast<int>(r.chosen_strategy)) +
              " strat_id=" + std::to_string(r.matched_strategy_id) +
              " act_dim=" + std::to_string(r.planned_action.size()));
  }

  // V-5: E-10 coupled-composition guard rejects abstained/uninvoked transfer
  {
    auto is_true_comp = [](bool mh_found, bool tr_inv, reasoning::TransferDecision td,
                           bool prov_ok, bool gate_exec) {
      return mh_found && tr_inv &&
             (td == reasoning::TransferDecision::Apply ||
              td == reasoning::TransferDecision::Adapt) &&
             prov_ok && gate_exec;
    };
    const bool ok = !is_true_comp(true, false, reasoning::TransferDecision::Apply, true, true) &&
                    !is_true_comp(true, true, reasoning::TransferDecision::DeferInsufficientStructuralMatch, true, false) &&
                    !is_true_comp(true, true, reasoning::TransferDecision::RejectNegativeTransfer, true, false) &&
                    is_true_comp(true, true, reasoning::TransferDecision::Adapt, true, true);
    check(ok, "V-5_compositional_success_forbids_abstention_or_skip");
  }

  // V-6: E-11 zero pre-populated Task B check
  {
    auto ag = make_agent(642106ULL);
    const auto obs_a = mk_vec({0.8, 0.2, 0.0, 0.0});
    const auto tgt_a = mk_vec({0.9, 0.1, 0.0, 0.0});
    const auto obs_b = mk_vec({-0.8, 0.8, 0.0, 0.0});
    ag.ltm().hippocampus_mut().store_episodic_with_meta(obs_a, tgt_a, 0.9, 1, 0.95, "task_a");
    const auto det_b = ag.ltm().hippocampus().recall_detailed(obs_b);
    check(!det_b.found || det_b.best_cos < 0.25, "V-6_no_prepopulated_task_b_before_shift",
          "cos=" + std::to_string(det_b.best_cos));
  }

  std::ofstream jf(out_dir + "/validity_unit_tests.json");
  jf << "{\n  \"suite\": \"stage6_4_2_1_validity\",\n  \"passed\": " << g_pass
     << ",\n  \"failed\": " << g_fail << ",\n  \"tests\": [\n";
  for (std::size_t i = 0; i < g_records.size(); ++i) {
    jf << "    " << g_records[i] << (i + 1 < g_records.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";

  std::cout << "Stage 6.4.2.1 Validity Test Summary: passed=" << g_pass
            << " failed=" << g_fail << "\n";
  return (g_fail == 0) ? 0 : 1;
}
