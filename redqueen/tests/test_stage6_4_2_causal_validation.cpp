#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/simulation/novel_env_generator.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <set>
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

double vec_diff(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

engine::RedQueenAgent make_seeded_agent(std::uint64_t seed) {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.action_dim = 2;
  cfg.seed = seed;
  return engine::RedQueenAgent(cfg);
}

reasoning::TypedKnowledgeEdge mk_edge(std::uint64_t id,
                                      const std::string& s,
                                      const std::string& st,
                                      const std::string& rel,
                                      const std::string& o,
                                      const std::string& ot,
                                      double conf = 0.9,
                                      std::vector<std::string> pre = {},
                                      std::vector<std::string> eff = {}) {
  reasoning::TypedKnowledgeEdge e;
  e.edge_id = id;
  e.subject = s;
  e.subject_type = st;
  e.relation = rel;
  e.object = o;
  e.object_type = ot;
  e.confidence = conf;
  e.evidence_weight = 1.0;
  e.source_id = "cv_kb";
  e.provenance = "direct";
  e.preconditions = std::move(pre);
  e.effects = std::move(eff);
  return e;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir = (argc > 1 && argv[1] && argv[1][0] != '\0')
                            ? argv[1]
                            : (std::filesystem::exists("redqueen/logs")
                                   ? "redqueen/logs/stage6_4_2"
                                   : "logs/stage6_4_2");
  std::filesystem::create_directories(out_dir);

  const math::Vector obs = mk_vec({0.3, -0.2, 0.4, 0.1});
  const math::Vector target_pos = mk_vec({0.9, 0.8, 0.0, 0.0});
  const math::Vector target_neg = mk_vec({-0.9, -0.8, 0.0, 0.0});
  const math::Vector target_alt = mk_vec({0.2, -0.7, 0.6, -0.5});

  // CV-1: IsolatedComponents has ZERO active internal cross-component flows
  {
    auto ag = make_seeded_agent(64201ULL);
    ag.ltm().hippocampus_mut().store_episodic_with_meta(obs, target_pos, 0.9, 1, 0.95, "cv1");
    ag.store_working_memory_context(obs, target_pos, 1.0, 1.5, 0.95);

    reasoning::StructureGraph sch;
    sch.schema_id = "cv1_src";
    sch.nodes = {{"s0", "input", "state", {}, false, false, false, {}},
                 {"s1", "output", "goal", {}, true, false, false, {}}};
    sch.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""}};
    ag.register_structure_schema(sch);

    engine::ProceduralSkill sk;
    sk.id = 1;
    sk.name = "sk_cv1";
    sk.rel_goal_dir = mk_vec({1.0, 0.0, 0.0, 0.0});
    sk.rel_subgoal = mk_vec({0.5, 0.5, 0.0, 0.0});
    sk.first_action = mk_vec({0.3, 0.3});
    sk.preconditions = {"mid_ok"};
    sk.expected_intermediate_states = {"mid_ok"};
    ag.register_procedural_skill(sk);

    engine::DeliberationInput inp;
    inp.observation = obs;
    inp.goal_obs = mk_vec({1.3, -0.2, 0.4, 0.1});
    inp.target = target_pos;
    inp.typed_relations = {mk_edge(1, "a", "state", "enables", "b", "goal", 0.9, {}, {"mid_ok"})};
    inp.reasoning_query_subject = "a";
    inp.reasoning_query_goal = "b";
    inp.has_target_structure = true;
    inp.target_structure = sch;
    inp.edge_controls.isolate_all_internal_edges = true;

    const auto r = ag.deliberate_step(inp);
    std::size_t active_flows = 0;
    std::size_t blocked_flows = 0;
    for (const auto& f : r.info_flows) {
      if (f.edge_enabled) ++active_flows;
      else ++blocked_flows;
    }
    const bool ok = (active_flows == 0) && (blocked_flows > 0) &&
                    !r.wm_used_in_prediction && !r.reasoning_applied_to_decision &&
                    !r.post_outcome_transfer_updated && !r.post_outcome_skill_updated &&
                    (r.skills_approved == 0);
    check(ok, "CV-1_isolated_zero_internal_flows",
          "active=" + std::to_string(active_flows) + " blocked=" + std::to_string(blocked_flows));
  }

  // CV-2: Shared-state leakage check (two isolated agents with opposite DAM/WM memories must match bit-identically)
  {
    auto ag_a = make_seeded_agent(64202ULL);
    auto ag_b = make_seeded_agent(64202ULL);
    ag_a.ltm().hippocampus_mut().store_episodic_with_meta(obs, target_pos, 0.95, 1, 0.95, "a");
    ag_a.store_working_memory_context(obs, target_pos, 1.0, 1.8, 0.95);
    ag_b.ltm().hippocampus_mut().store_episodic_with_meta(obs, target_neg, 0.95, 1, 0.95, "b");
    ag_b.store_working_memory_context(obs, target_neg, 1.0, 1.8, 0.95);

    engine::DeliberationInput inp;
    inp.observation = obs;
    inp.goal_obs = mk_vec({1.0, 1.0, 0.0, 0.0});
    inp.edge_controls.isolate_all_internal_edges = true;

    const auto ra = ag_a.deliberate_step(inp);
    const auto rb = ag_b.deliberate_step(inp);
    const double pred_diff = vec_diff(ra.output_prediction, rb.output_prediction);
    const double act_diff = vec_diff(ra.planned_action, rb.planned_action);
    const bool ok = (pred_diff < 1e-12) && (act_diff < 1e-12);
    check(ok, "CV-2_no_shared_state_leakage_when_isolated",
          "pred_diff=" + std::to_string(pred_diff) + " act_diff=" + std::to_string(act_diff));
  }

  // CV-3: InformationFlowRecord provenance completeness on Full Architecture
  {
    auto ag = make_seeded_agent(64203ULL);
    ag.ltm().hippocampus_mut().store_episodic_with_meta(obs, target_pos, 0.9, 1, 0.95, "cv3");
    ag.store_working_memory_context(obs, target_pos, 1.0, 1.5, 0.95);

    engine::DeliberationInput inp;
    inp.observation = obs;
    inp.target = target_pos;
    inp.typed_relations = {mk_edge(1, "s", "state", "causes", "g", "goal", 0.92)};
    inp.reasoning_query_subject = "s";
    inp.reasoning_query_goal = "g";

    const auto r = ag.deliberate_step(inp);
    bool all_valid = !r.info_flows.empty();
    for (const auto& f : r.info_flows) {
      if (f.source_component.empty() || f.destination_component.empty() ||
          f.input_fingerprint.empty() || f.output_fingerprint.empty() ||
          f.causal_dep_id.empty() || f.provenance.empty()) {
        all_valid = false;
      }
    }
    check(all_valid && r.decision_trace.info_flows.size() == r.info_flows.size(),
          "CV-3_info_flow_provenance_complete",
          "flows=" + std::to_string(r.info_flows.size()));
  }

  // CV-4: Paired-seed counterfactual output substitution (DAM, WM, Hyp) measurably alters downstream prediction
  {
    auto run_sub = [&](bool ov_dam, const math::Vector& dv, bool ov_wm, const math::Vector& wv,
                       bool ov_hyp, const math::Vector& hv) {
      auto ag = make_seeded_agent(64204ULL);
      engine::DeliberationInput inp;
      inp.observation = obs;
      inp.override_dam_output = ov_dam;
      inp.substituted_dam_value = dv;
      inp.substituted_dam_tag = "cf_dam";
      inp.override_wm_output = ov_wm;
      inp.substituted_wm_value = wv;
      inp.substituted_wm_tag = "cf_wm";
      inp.override_hyp_output = ov_hyp;
      inp.substituted_hyp_value = hv;
      inp.substituted_hyp_tag = "cf_hyp";
      return ag.deliberate_step(inp);
    };

    const auto r_dp = run_sub(true, target_pos, false, {}, false, {});
    const auto r_dn = run_sub(true, target_neg, false, {}, false, {});
    const double dam_sub_diff = vec_diff(r_dp.output_prediction, r_dn.output_prediction);

    const auto r_wp = run_sub(false, {}, true, target_pos, false, {});
    const auto r_wn = run_sub(false, {}, true, target_neg, false, {});
    const double wm_sub_diff = vec_diff(r_wp.output_prediction, r_wn.output_prediction);

    const auto r_hp = run_sub(false, {}, false, {}, true, target_pos);
    const auto r_hn = run_sub(false, {}, false, {}, true, target_neg);
    const double hyp_sub_diff = vec_diff(r_hp.output_prediction, r_hn.output_prediction);

    const bool ok = (dam_sub_diff > 0.10) && (wm_sub_diff > 0.10) && (hyp_sub_diff > 0.10);
    check(ok, "CV-4_paired_output_substitution_causal_impact",
          "dam_diff=" + std::to_string(dam_sub_diff) + " wm_diff=" + std::to_string(wm_sub_diff) +
              " hyp_diff=" + std::to_string(hyp_sub_diff));
  }

  // CV-5: Counterfactual MultiHop intermediate state substitution & edge cut changes Skill Gate decision!
  {
    auto run_mh_gate = [&](bool cut_edge, bool override_states,
                           const std::vector<std::string>& states) {
      auto ag = make_seeded_agent(64205ULL);
      engine::ProceduralSkill sk;
      sk.id = 42;
      sk.name = "unlock_skill";
      sk.rel_goal_dir = mk_vec({1.0, 0.0, 0.0, 0.0});
      sk.rel_subgoal = mk_vec({0.4, 0.0, 0.0, 0.0});
      sk.first_action = mk_vec({0.4, 0.0});
      sk.preconditions = {"key_acquired"};
      sk.expected_intermediate_states = {"key_acquired"};
      ag.register_procedural_skill(sk);

      engine::DeliberationInput inp;
      inp.observation = mk_vec({0.0, 0.0, 0.0, 0.0});
      inp.goal_obs = mk_vec({1.0, 0.0, 0.0, 0.0});
      inp.typed_relations = {
          mk_edge(1, "s0", "state", "enables", "k0", "switch", 0.9, {}, {"key_acquired"}),
          mk_edge(2, "k0", "switch", "leads_to", "g0", "goal", 0.9, {"key_acquired"}, {})};
      inp.reasoning_query_subject = "s0";
      inp.reasoning_query_goal = "g0";
      inp.edge_controls.multihop_to_planner = !cut_edge;
      inp.override_multihop_states = override_states;
      inp.substituted_multihop_states = states;
      return ag.deliberate_step(inp);
    };

    const auto r_on = run_mh_gate(false, false, {});
    const auto r_cut = run_mh_gate(true, false, {});
    const auto r_sub_empty = run_mh_gate(false, true, {});
    const bool ok = (r_on.skills_approved == r_cut.skills_approved + 1) &&
                    (r_on.skills_approved == r_sub_empty.skills_approved + 1) &&
                    (r_cut.skills_deferred == r_on.skills_deferred + 1) &&
                    (r_sub_empty.skills_deferred == r_on.skills_deferred + 1);
    check(ok, "CV-5_multihop_to_planner_edge_cut_and_substitution",
          "on_app=" + std::to_string(r_on.skills_approved) +
              " cut_app=" + std::to_string(r_cut.skills_approved) +
              " sub_app=" + std::to_string(r_sub_empty.skills_approved) +
              " on_def=" + std::to_string(r_on.skills_deferred) +
              " cut_def=" + std::to_string(r_cut.skills_deferred) +
              " sub_def=" + std::to_string(r_sub_empty.skills_deferred));
  }

  // CV-6: Post-outcome feedback edge gate blocks transfer ledger & skill updates
  {
    auto run_fb = [&](bool fb_on) {
      auto ag = make_seeded_agent(64206ULL);
      reasoning::StructureGraph sch;
      sch.schema_id = "fb_src";
      sch.nodes = {{"s0", "input", "state", {}, false, false, false, {}},
                   {"s1", "output", "goal", {}, true, false, false, {}}};
      sch.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""}};
      ag.register_structure_schema(sch);

      engine::DeliberationInput inp;
      inp.observation = obs;
      inp.target = target_pos;
      inp.domain_id = "fb_dom";
      inp.has_target_structure = true;
      inp.target_structure = sch;
      inp.edge_controls.feedback_to_models = fb_on;
      const auto r = ag.deliberate_step(inp);
      return std::pair<bool, std::size_t>{
          r.post_outcome_transfer_updated,
          ag.structural_adapter().get_pair_record("fb_src", "fb_dom").attempts};
    };

    const auto on = run_fb(true);
    const auto off = run_fb(false);
    check(on.first && on.second == 1 && !off.first && off.second == 0,
          "CV-6_feedback_to_models_edge_gate",
          "on_attempts=" + std::to_string(on.second) + " off_attempts=" + std::to_string(off.second));
  }

  // CV-7: Counterfactual replay (original vs empty vs random vs alt vs contradictory DAM)
  {
    auto eval_dam = [&](bool use_sub, const math::Vector& val, bool conflict) {
      auto ag = make_seeded_agent(64207ULL);
      engine::DeliberationInput inp;
      inp.observation = obs;
      inp.override_dam_output = use_sub;
      inp.substituted_dam_value = val;
      inp.override_dam_conflict = conflict;
      inp.substituted_dam_conflict = conflict;
      return ag.deliberate_step(inp);
    };
    const auto r_orig = eval_dam(true, target_pos, false);
    const auto r_empty = eval_dam(false, {}, false);
    const auto r_alt = eval_dam(true, target_alt, false);
    const auto r_conf = eval_dam(true, target_pos, true);
    const double d_orig_empty = vec_diff(r_orig.output_prediction, r_empty.output_prediction);
    const double d_orig_alt = vec_diff(r_orig.output_prediction, r_alt.output_prediction);
    const double d_orig_conf = vec_diff(r_orig.output_prediction, r_conf.output_prediction);
    const bool ok = (d_orig_empty > 0.05) && (d_orig_alt > 0.05) && (d_orig_conf > 0.05);
    check(ok, "CV-7_counterfactual_dam_replay_separation",
          "d_empty=" + std::to_string(d_orig_empty) + " d_alt=" + std::to_string(d_orig_alt) +
              " d_conf=" + std::to_string(d_orig_conf));
  }

  std::ofstream out(out_dir + "/causal_validation_tests.json");
  out << "{\n  \"suite\": \"test_stage6_4_2_causal_validation\",\n"
      << "  \"passed\": " << g_pass << ",\n  \"failed\": " << g_fail << ",\n  \"checks\": [\n";
  for (std::size_t i = 0; i < g_records.size(); ++i) {
    out << "    " << g_records[i] << (i + 1 < g_records.size() ? "," : "") << "\n";
  }
  out << "  ]\n}\n";

  std::cout << "\nStage 6.4.2 Causal Validation Summary: passed=" << g_pass
            << " failed=" << g_fail << "\n";
  return (g_fail == 0) ? 0 : 1;
}
