#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/reasoning/multi_hop_reasoner.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <string>
#include <vector>

using namespace redqueen;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& label) {
  if (cond) {
    ++g_pass;
    std::cout << "[PASS] " << label << "\n";
  } else {
    ++g_fail;
    std::cout << "[FAIL] " << label << "\n";
  }
}

reasoning::TypedKnowledgeEdge make_edge(std::string subj,
                                        std::string stype,
                                        std::string rel,
                                        std::string obj,
                                        std::string otype,
                                        double conf = 0.9,
                                        bool conflict = false,
                                        std::vector<std::string> pre = {},
                                        std::vector<std::string> eff = {}) {
  reasoning::TypedKnowledgeEdge e;
  e.subject = std::move(subj);
  e.subject_type = std::move(stype);
  e.relation = std::move(rel);
  e.object = std::move(obj);
  e.object_type = std::move(otype);
  e.confidence = conf;
  e.has_conflict = conflict;
  e.resolved = !conflict;
  e.preconditions = std::move(pre);
  e.effects = std::move(eff);
  return e;
}

math::Vector mk_vec(std::initializer_list<double> vals) {
  math::Vector v(vals.size());
  std::size_t i = 0;
  for (double val : vals) {
    v[i++] = val;
  }
  return v;
}

}  // namespace

int main() {
  // MH-01: Typed 2-hop, 3-hop, and 4-hop causal relational reasoning with provenance
  {
    reasoning::VsaReasoningEngine vsa;
    reasoning::MultiHopReasoner mh;
    mh.add_edge(make_edge("valve_open", "actuator", "enables", "coolant_flow", "process", 0.95), &vsa);
    mh.add_edge(make_edge("coolant_flow", "process", "causes", "temp_drop", "state", 0.92), &vsa);
    mh.add_edge(make_edge("temp_drop", "state", "enables", "core_safe", "goal", 0.94), &vsa);
    mh.add_edge(make_edge("core_safe", "goal", "leads_to", "mission_ready", "goal", 0.96), &vsa);

    reasoning::MultiHopQuery q2;
    q2.start_node = "valve_open";
    q2.start_type = "actuator";
    q2.target_goal = "temp_drop";
    q2.max_depth = 3;
    const auto r2 = mh.query(q2, {}, &vsa);
    check(r2.found && !r2.abstained && r2.hops_used == 2 && r2.conclusion_node == "temp_drop",
          "MH-01a 2-hop causal inference finds temp_drop");

    reasoning::MultiHopQuery q4 = q2;
    q4.target_goal = "mission_ready";
    q4.max_depth = 5;
    const auto r4 = mh.query(q4, {}, &vsa);
    check(r4.found && !r4.abstained && r4.hops_used == 4 &&
              r4.supporting_edge_ids.size() == 4 && r4.provenance_chain.size() == 4 &&
              r4.calibrated_confidence > 0.35 && r4.calibrated_confidence < 0.90,
          "MH-01b 4-hop inference preserves provenance and attenuated confidence");
  }

  // MH-02: Non-transitive relation rejection (near+near, friend_of+friend_of)
  {
    reasoning::MultiHopReasoner mh;
    mh.add_edge(make_edge("sensor_a", "node", "near", "sensor_b", "node", 0.92));
    mh.add_edge(make_edge("sensor_b", "node", "near", "sensor_c", "node", 0.92));

    reasoning::MultiHopQuery q;
    q.start_node = "sensor_a";
    q.target_goal = "sensor_c";
    q.max_depth = 4;
    q.ablation.enable_transitivity_checks = true;
    const auto r_checked = mh.query(q);
    check(!r_checked.found && r_checked.abstained && r_checked.invalid_transitivity_rejected > 0,
          "MH-02a non-transitive relation chain rejected when transitivity check enabled");

    q.ablation.enable_transitivity_checks = false;
    const auto r_ablated = mh.query(q);
    check(r_ablated.found && r_ablated.invalid_transitivity_rejected == 0,
          "MH-02b disabling transitivity check reveals false chaining contrast");
  }

  // MH-03: Entity type incompatibility rejection
  {
    reasoning::MultiHopReasoner mh;
    mh.add_edge(make_edge("a", "sensor", "causes", "b", "signal", 0.95));
    mh.add_edge(make_edge("b", "software_patch", "causes", "c", "goal", 0.95));  // type mismatch!

    reasoning::MultiHopQuery q;
    q.start_node = "a";
    q.start_type = "sensor";
    q.target_goal = "c";
    q.ablation.enable_type_checks = true;
    const auto r = mh.query(q);
    check(!r.found && r.type_mismatch_rejected > 0,
          "MH-03 incompatible intermediate entity type rejected");
  }

  // MH-04: Intermediate state tracking & precondition gating
  {
    reasoning::MultiHopReasoner mh;
    mh.add_edge(make_edge("start", "loc", "enables", "switch_room", "loc", 0.90, false,
                          {}, {"key_acquired"}));
    mh.add_edge(make_edge("switch_room", "loc", "enables", "vault", "loc", 0.92, false,
                          {"key_acquired"}, {"vault_open"}));
    // Direct shortcut requires key_acquired without acquiring it first!
    mh.add_edge(make_edge("start", "loc", "enables", "vault", "loc", 0.98, false,
                          {"key_acquired"}, {"vault_open"}));

    reasoning::MultiHopQuery q;
    q.start_node = "start";
    q.start_type = "loc";
    q.target_goal = "vault";
    q.max_depth = 4;
    const auto r = mh.query(q);
    check(r.found && !r.abstained && r.hops_used == 2 && r.precondition_rejected > 0 &&
              r.best_path.nodes.size() == 3 && r.best_path.nodes[1] == "switch_room",
          "MH-04 precondition gate blocks invalid shortcut and discovers 2-hop key path");
  }

  // MH-05: Cycle & duplicate path rejection + bounded beam search
  {
    reasoning::MultiHopReasoner mh;
    mh.add_edge(make_edge("n0", "s", "causes", "n1", "s", 0.92));
    mh.add_edge(make_edge("n1", "s", "causes", "n0", "s", 0.95));  // cycle
    mh.add_edge(make_edge("n1", "s", "causes", "n2", "s", 0.89));
    mh.add_edge(make_edge("n0", "s", "enables", "n1_alt", "s", 0.70));
    mh.add_edge(make_edge("n1_alt", "s", "causes", "n2", "s", 0.70));

    reasoning::MultiHopQuery q;
    q.start_node = "n0";
    q.start_type = "s";
    q.target_goal = "n2";
    q.beam_width = 4;
    q.max_depth = 5;
    q.max_expansions = 20;
    const auto r = mh.query(q);
    check(r.found && r.cycles_rejected > 0 && r.nodes_expanded <= 20 &&
              r.conclusion_node == "n2",
          "MH-05 cycle rejected and bounded beam finds n2 cleanly");
  }

  // MH-06: Contradiction & Ambiguity abstention
  {
    reasoning::MultiHopReasoner mh;
    mh.add_edge(make_edge("drug_x", "agent", "causes", "recovery", "outcome", 0.90));
    mh.add_edge(make_edge("drug_x", "agent", "prevents", "recovery", "outcome", 0.88));
    reasoning::MultiHopQuery q;
    q.start_node = "drug_x";
    q.start_type = "agent";
    q.target_goal = "recovery";
    const auto rc = mh.query(q);
    check(rc.abstained && rc.contradiction_detected &&
              rc.decision == reasoning::AbstentionDecision::ContradictoryEvidence,
          "MH-06a incompatible causal relations trigger ContradictoryEvidence abstention");

    reasoning::MultiHopReasoner mh_amb;
    mh_amb.add_edge(make_edge("root", "s", "causes", "opt_a", "g", 0.82));
    mh_amb.add_edge(make_edge("root", "s", "causes", "opt_b", "g", 0.80));
    reasoning::MultiHopQuery qa;
    qa.start_node = "root";
    qa.start_type = "s";
    qa.ambiguity_margin = 0.08;
    const auto ra = mh_amb.query(qa);
    check(ra.abstained && ra.ambiguity_detected &&
              ra.decision == reasoning::AbstentionDecision::Ambiguous,
          "MH-06b competing distinct targets within ambiguity margin abstain cleanly");
  }

  // ST-01 & ST-02: Structural Transfer 4-metric separation, OOD renamed transfer, & negative transfer guard
  {
    reasoning::StructuralAdapter adapter;

    reasoning::StructureGraph src;
    src.schema_id = "detour_switch_schema";
    src.domain_id = "grid_alpha";
    src.nodes = {
        {"alpha_start", "origin", "state", mk_vec({0.0, 0.0}), false, false, false, {}},
        {"alpha_lever", "trigger", "switch", mk_vec({1.0, 0.0}), false, false, true, {}},
        {"alpha_goal", "target", "goal", mk_vec({2.0, 2.0}), true, false, false, {}},
    };
    src.edges = {
        {0, 1, "enables", 0.92, 1.0, true, "", "lever_on"},
        {1, 2, "leads_to", 0.94, 1.0, true, "lever_on", ""},
    };
    src.preconditions = {"power_up"};
    src.transform_delta = mk_vec({2.0, 2.0});
    src.subgoal_rel_delta = mk_vec({1.0, 0.0});
    adapter.register_schema(src);

    // OOD target: 100% renamed entities & shifted coordinates, identical causal graph!
    reasoning::StructureGraph tgt_iso;
    tgt_iso.schema_id = "target_beta";
    tgt_iso.domain_id = "orbit_beta";
    tgt_iso.nodes = {
        {"dock_entry", "origin", "state", mk_vec({5.0, -3.0}), false, false, false, {}},
        {"relay_valve", "trigger", "switch", mk_vec({6.5, -3.0}), false, false, true, {}},
        {"safe_port", "target", "goal", mk_vec({8.0, 0.0}), true, false, false, {}},
    };
    tgt_iso.edges = {
        {0, 1, "enables", 0.90, 1.0, true, "", "lever_on"},
        {1, 2, "leads_to", 0.93, 1.0, true, "lever_on", ""},
    };
    tgt_iso.preconditions = {"power_up"};
    tgt_iso.transform_delta = mk_vec({3.0, 3.0});
    tgt_iso.subgoal_rel_delta = mk_vec({1.5, 0.0});

    const auto c_iso = adapter.align_and_evaluate(src, tgt_iso, {}, true);
    check(c_iso.decision == reasoning::TransferDecision::Adapt &&
              c_iso.validation_passed &&
              c_iso.metrics.structural_similarity >= 0.80 &&
              c_iso.metrics.causal_equivalence >= 0.80 &&
              c_iso.metrics.surface_similarity < c_iso.metrics.structural_similarity,
          "ST-01 OOD renamed isomorphic target achieves high structural/causal equiv despite lower surface similarity");

    // Misleading high-surface-similarity trap with inverted causal sign!
    reasoning::StructureGraph tgt_trap;
    tgt_trap.schema_id = "trap_alpha_clone";
    tgt_trap.domain_id = "hazard_alpha";
    tgt_trap.nodes = src.nodes;  // Identical surface names & features!
    tgt_trap.edges = {
        {0, 1, "enables", 0.92, 1.0, true, "", "lever_on"},
        {1, 2, "blocks", 0.94, -1.0, true, "lever_on", ""},  // Inverted causal polarity!
    };
    tgt_trap.preconditions = {"power_up"};
    tgt_trap.transform_delta = src.transform_delta;
    const auto c_trap = adapter.align_and_evaluate(src, tgt_trap, {}, true);
    check(c_trap.metrics.surface_similarity > 0.90 &&
              c_trap.decision == reasoning::TransferDecision::RejectNegativeTransfer &&
              !c_trap.validation_passed,
          "ST-02 high surface similarity + causal inversion rejected as negative transfer");
  }

  // PG-01: Procedural skill gating all 6 checks and 5 outcomes
  {
    engine::ProceduralSkill sk;
    sk.id = 1;
    sk.name = "detour_bypass";
    sk.rel_goal_dir = mk_vec({1.0, 0.0});
    sk.rel_subgoal = mk_vec({0.5, 0.5});
    sk.first_action = mk_vec({0.2, 0.4});
    sk.preconditions = {"sensor_ready"};
    sk.required_context = {"corridor_mode"};
    sk.constraints = {"no_collision"};
    sk.known_failure_conditions = {"ice_surface"};
    sk.required_budget = 0.30;
    sk.confidence = 0.88;
    sk.validation_ema = 0.85;

    engine::SkillGateContext ctx;
    ctx.current_obs = mk_vec({0.0, 0.0});
    ctx.goal_obs = mk_vec({2.0, 0.0});
    ctx.context_tags = {"sensor_ready", "corridor_mode"};
    ctx.available_budget = 0.80;
    ctx.epistemic_uncertainty = 0.15;

    const auto d_app = engine::evaluate_skill_gate(sk, ctx);
    check(d_app.outcome == engine::SkillGateOutcome::Approve && d_app.executable,
          "PG-01a skill gate approves when all 6 checks pass");

    auto ctx_ice = ctx;
    ctx_ice.context_tags.push_back("ice_surface");
    check(engine::evaluate_skill_gate(sk, ctx_ice).outcome == engine::SkillGateOutcome::Reject,
          "PG-01b known failure condition triggers Reject");

    auto ctx_bud = ctx;
    ctx_bud.available_budget = 0.10;
    check(engine::evaluate_skill_gate(sk, ctx_bud).outcome == engine::SkillGateOutcome::Defer,
          "PG-01c tight resource budget triggers Defer");

    auto ctx_unc = ctx;
    ctx_unc.epistemic_uncertainty = 0.90;
    check(engine::evaluate_skill_gate(sk, ctx_unc).outcome ==
              engine::SkillGateOutcome::RequestMoreInformation,
          "PG-01d high epistemic uncertainty triggers RequestMoreInformation");

    // Cross-domain valid structural transfer adaptation -> Adapt
    auto ctx_adapt = ctx;
    ctx_adapt.domain_id = "new_domain";
    ctx_adapt.has_transfer_candidate = true;
    ctx_adapt.transfer_candidate.decision = reasoning::TransferDecision::Adapt;
    ctx_adapt.transfer_candidate.confidence = 0.82;
    ctx_adapt.transfer_candidate.adapted_subgoal_rel = mk_vec({0.8, 0.6});
    const auto d_adp = engine::evaluate_skill_gate(sk, ctx_adapt);
    check(d_adp.outcome == engine::SkillGateOutcome::Adapt && d_adp.executable &&
              std::abs(d_adp.adapted_rel_subgoal[0] - 0.8) < 1e-6,
          "PG-01e validated cross-domain transfer triggers Adapt with adapted subgoal");
  }

  // CL-64-01: Full Closed-Loop RedQueenAgent integration + zero future-target leakage + post-outcome revision
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.action_dim = 2;
    engine::RedQueenAgent agent_a(cfg);
    engine::RedQueenAgent agent_b(cfg);

    auto setup_agent = [&](engine::RedQueenAgent& ag) {
      ag.register_typed_relation(make_edge("step0", "state", "enables", "step1", "state", 0.94));
      ag.register_typed_relation(make_edge("step1", "state", "causes", "step2", "goal", 0.93));

      reasoning::StructureGraph sch;
      sch.schema_id = "chain_schema";
      sch.domain_id = "src_dom";
      sch.nodes = {{"s0", "o", "state", {}, false, false, false, {}},
                   {"s1", "m", "state", {}, false, false, false, {}},
                   {"s2", "g", "goal", {}, true, false, false, {}}};
      sch.edges = {{0, 1, "enables", 0.92, 1.0, true, "", ""},
                   {1, 2, "causes", 0.92, 1.0, true, "", ""}};
      ag.register_structure_schema(sch);

      engine::ProceduralSkill bad_sk;
      bad_sk.id = 10;
      bad_sk.name = "unsafe_shortcut";
      bad_sk.rel_goal_dir = mk_vec({1.0, 0.0, 0.0, 0.0});
      bad_sk.rel_subgoal = mk_vec({0.9, 0.9, 0.0, 0.0});
      bad_sk.first_action = mk_vec({-0.9, -0.9});
      bad_sk.known_failure_conditions = {"hazard_zone"};
      ag.register_procedural_skill(bad_sk);

      engine::ProceduralSkill good_sk;
      good_sk.id = 11;
      good_sk.name = "safe_bypass";
      good_sk.rel_goal_dir = mk_vec({1.0, 0.0, 0.0, 0.0});
      good_sk.rel_subgoal = mk_vec({0.5, 0.2, 0.0, 0.0});
      good_sk.first_action = mk_vec({0.4, 0.2});
      good_sk.preconditions = {"sensor_ok"};
      good_sk.source_domain_id = "tgt_dom";
      ag.register_procedural_skill(good_sk);
    };
    setup_agent(agent_a);
    setup_agent(agent_b);

    reasoning::StructureGraph tgt;
    tgt.schema_id = "tgt_chain";
    tgt.domain_id = "tgt_dom";
    tgt.nodes = {{"step0", "o", "state", {}, false, false, false, {}},
                 {"step1", "m", "state", {}, false, false, false, {}},
                 {"step2", "g", "goal", {}, true, false, false, {}}};
    tgt.edges = {{0, 1, "enables", 0.90, 1.0, true, "", ""},
                 {1, 2, "causes", 0.90, 1.0, true, "", ""}};

    engine::DeliberationInput inp_a;
    inp_a.observation = mk_vec({0.0, 0.0, 0.0, 0.0});
    inp_a.goal_obs = mk_vec({2.0, 0.0, 0.0, 0.0});
    inp_a.target = mk_vec({0.1, 0.1, 0.0, 0.0});  // Low-error outcome for A
    inp_a.domain_id = "tgt_dom";
    inp_a.context_tags = {"sensor_ok", "hazard_zone"};
    inp_a.reasoning_query_subject = "step0";
    inp_a.reasoning_query_goal = "step2";
    inp_a.has_target_structure = true;
    inp_a.target_structure = tgt;

    auto inp_b = inp_a;
    inp_b.target = mk_vec({8.0, -8.0, 5.0, 5.0});  // Completely different future target for B

    const auto ra = agent_a.deliberate_step(inp_a);
    const auto rb = agent_b.deliberate_step(inp_b);

    const bool pre_outcome_identical =
        (ra.multi_hop_invoked && rb.multi_hop_invoked) &&
        (ra.multi_hop_conclusion == "step2" && ra.multi_hop_hops_used == 2) &&
        (ra.structural_transfer_invoked && rb.structural_transfer_invoked) &&
        (ra.skill_gate_invoked && ra.selected_skill_id == 11 && ra.skills_rejected == 1) &&
        (std::abs(ra.output_prediction[0] - rb.output_prediction[0]) < 1e-12) &&
        (std::abs(ra.planned_action[0] - rb.planned_action[0]) < 1e-12);
    check(pre_outcome_identical,
          "CL-64-01a Stage 6.4 closed loop runs multi-hop + transfer + gating with zero future-target leakage");

    check(ra.post_outcome_transfer_updated && ra.post_outcome_skill_updated &&
              ra.decision_trace.multi_hop_invoked &&
              ra.decision_trace.structural_transfer_invoked &&
              ra.decision_trace.skill_gate_invoked,
          "CL-64-01b post-outcome revision updates transfer ledger and skill validation");
  }

  std::cout << "\nStage 6.4 Test Summary: passed=" << g_pass << " failed=" << g_fail << "\n";
  return (g_fail == 0) ? 0 : 1;
}
