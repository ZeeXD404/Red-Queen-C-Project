#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/reasoning/multi_hop_reasoner.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;

namespace {

struct ArmFlags {
  std::string arm_id;
  std::string label;
  reasoning::MultiHopSearchMode search_mode = reasoning::MultiHopSearchMode::BeamSearch;
  bool transitivity_checks = true;
  bool type_checks = true;
  bool intermediate_state_tracking = true;
  bool structural_transfer = true;
  bool negative_transfer_guard = true;
  bool skill_gating = true;
};

struct ScenarioEval {
  std::string id;
  bool passed = false;
  double score = 0.0;
  double confidence = 0.0;
  double wall_ms = 0.0;
  std::size_t nodes_expanded = 0;
  bool false_positive = false;
  bool zero_leakage_ok = true;
};

struct StatSummary {
  double mean = 0.0;
  double std_dev = 0.0;
  double ci95_low = 0.0;
  double ci95_high = 0.0;
  std::size_t n = 0;
};

StatSummary compute_stats(const std::vector<double>& vals) {
  StatSummary s;
  s.n = vals.size();
  if (vals.empty()) return s;
  const double sum = std::accumulate(vals.begin(), vals.end(), 0.0);
  s.mean = sum / static_cast<double>(vals.size());
  if (vals.size() > 1) {
    double sq = 0.0;
    for (double v : vals) {
      const double d = v - s.mean;
      sq += d * d;
    }
    s.std_dev = std::sqrt(sq / static_cast<double>(vals.size() - 1));
    const double se = s.std_dev / std::sqrt(static_cast<double>(vals.size()));
    s.ci95_low = s.mean - 1.96 * se;
    s.ci95_high = s.mean + 1.96 * se;
  } else {
    s.ci95_low = s.mean;
    s.ci95_high = s.mean;
  }
  return s;
}

reasoning::TypedKnowledgeEdge mk_edge(std::string subj,
                                      std::string st,
                                      std::string rel,
                                      std::string obj,
                                      std::string ot,
                                      double conf,
                                      std::vector<std::string> pre = {},
                                      std::vector<std::string> eff = {},
                                      bool conflict = false) {
  reasoning::TypedKnowledgeEdge e;
  e.subject = std::move(subj);
  e.subject_type = std::move(st);
  e.relation = std::move(rel);
  e.object = std::move(obj);
  e.object_type = std::move(ot);
  e.confidence = conf;
  e.preconditions = std::move(pre);
  e.effects = std::move(eff);
  e.has_conflict = conflict;
  e.resolved = !conflict;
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

reasoning::MultiHopQuery make_mh_query(const std::string& start,
                                       const std::string& stype,
                                       const std::string& goal,
                                       const ArmFlags& arm,
                                       std::vector<std::string> init_tags = {},
                                       std::vector<std::string> constraints = {}) {
  reasoning::MultiHopQuery q;
  q.start_node = start;
  q.start_type = stype;
  q.target_goal = goal;
  q.mode = arm.search_mode;
  q.beam_width = 5;
  q.max_depth = 5;
  q.max_expansions = 48;
  q.initial_state_tags = std::move(init_tags);
  q.active_constraints = std::move(constraints);
  q.ablation.enable_transitivity_checks = arm.transitivity_checks;
  q.ablation.enable_type_checks = arm.type_checks;
  q.ablation.enable_intermediate_state_tracking = arm.intermediate_state_tracking;
  return q;
}

std::vector<ScenarioEval> run_seed_arm(std::uint64_t seed, const ArmFlags& arm) {
  math::DeterministicRng rng(seed);
  reasoning::VsaReasoningEngine vsa;
  std::vector<ScenarioEval> out;
  out.reserve(15);

  auto timed_eval = [&](const std::string& id, auto fn) {
    const auto t0 = std::chrono::steady_clock::now();
    ScenarioEval ev = fn();
    const auto t1 = std::chrono::steady_clock::now();
    ev.id = id;
    ev.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.push_back(std::move(ev));
  };

  // S01: 2-hop relational inference (multiple chains per seed)
  timed_eval("S01_two_hop_inference", [&]() {
    ScenarioEval ev;
    std::size_t hits = 0;
    const std::size_t kTrials = 4;
    for (std::size_t i = 0; i < kTrials; ++i) {
      reasoning::MultiHopReasoner mh;
      const double c1 = 0.85 + 0.12 * rng.uniform(0.0, 1.0);
      const double c2 = 0.85 + 0.12 * rng.uniform(0.0, 1.0);
      const std::string tag = std::to_string(seed) + "_" + std::to_string(i);
      mh.add_edge(mk_edge("n0_" + tag, "src", "causes", "n1_" + tag, "mid", c1), &vsa);
      mh.add_edge(mk_edge("n1_" + tag, "mid", "enables", "g_" + tag, "goal", c2), &vsa);
      mh.add_edge(mk_edge("n0_" + tag, "src", "causes", "decoy_" + tag, "mid", 0.55), &vsa);
      const auto res = mh.query(make_mh_query("n0_" + tag, "src", "g_" + tag, arm), {}, &vsa);
      ev.nodes_expanded += res.nodes_expanded;
      if (res.found && !res.abstained && res.hops_used == 2 &&
          res.conclusion_node == ("g_" + tag)) {
        ++hits;
        ev.confidence += res.calibrated_confidence;
      }
    }
    ev.score = static_cast<double>(hits) / static_cast<double>(kTrials);
    ev.confidence /= static_cast<double>(kTrials);
    ev.passed = (ev.score >= 0.90);
    return ev;
  });

  // S02: 3-hop & 4-hop inference
  timed_eval("S02_three_and_four_hop_inference", [&]() {
    ScenarioEval ev;
    std::size_t hits = 0;
    const std::size_t kTrials = 4;
    for (std::size_t i = 0; i < kTrials; ++i) {
      reasoning::MultiHopReasoner mh;
      const std::size_t hops = (i % 2 == 0) ? 3 : 4;
      const std::string tag = "h_" + std::to_string(seed) + "_" + std::to_string(i);
      std::string prev = "s_" + tag;
      for (std::size_t h = 0; h < hops; ++h) {
        std::string nxt = (h + 1 == hops) ? ("goal_" + tag) : ("mid" + std::to_string(h) + "_" + tag);
        std::string rel = (h % 2 == 0) ? "enables" : "causes";
        mh.add_edge(mk_edge(prev, "node", rel, nxt, "node", 0.88 + 0.08 * rng.uniform(0.0, 1.0)),
                    &vsa);
        prev = nxt;
      }
      const auto res = mh.query(make_mh_query("s_" + tag, "node", "goal_" + tag, arm), {}, &vsa);
      ev.nodes_expanded += res.nodes_expanded;
      if (res.found && !res.abstained && res.hops_used == hops &&
          res.supporting_edge_ids.size() == hops) {
        ++hits;
        ev.confidence += res.calibrated_confidence;
      }
    }
    ev.score = static_cast<double>(hits) / static_cast<double>(kTrials);
    ev.confidence /= static_cast<double>(kTrials);
    ev.passed = (ev.score >= 0.85);
    return ev;
  });

  // S03: Multi-branch distractors where greedy high-hop-1 trap fails and beam wins!
  timed_eval("S03_multi_branch_distractors_beam", [&]() {
    ScenarioEval ev;
    reasoning::MultiHopReasoner mh;
    // Trap: high hop-1 confidence -> dead end!
    mh.add_edge(mk_edge("entry", "state", "enables", "trap_high", "state", 0.98));
    mh.add_edge(mk_edge("trap_high", "state", "causes", "dead_end", "state", 0.85));
    // Valid slightly lower hop-1 -> clean 3-hop path to target_goal
    mh.add_edge(mk_edge("entry", "state", "enables", "branch_ok", "state", 0.86));
    mh.add_edge(mk_edge("branch_ok", "state", "causes", "step2_ok", "state", 0.94));
    mh.add_edge(mk_edge("step2_ok", "state", "enables", "target_goal", "goal", 0.95));

    const auto res = mh.query(make_mh_query("entry", "state", "target_goal", arm), {}, &vsa);
    ev.nodes_expanded = res.nodes_expanded;
    ev.confidence = res.calibrated_confidence;
    ev.passed = res.found && !res.abstained && res.conclusion_node == "target_goal" &&
                res.hops_used == 3;
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S04: Non-transitive relation rejection & type validation
  timed_eval("S04_non_transitive_rejection", [&]() {
    ScenarioEval ev;
    reasoning::MultiHopReasoner mh;
    mh.add_edge(mk_edge("loc_a", "loc", "near", "loc_b", "loc", 0.93));
    mh.add_edge(mk_edge("loc_b", "loc", "near", "loc_c", "loc", 0.93));
    const auto res = mh.query(make_mh_query("loc_a", "loc", "loc_c", arm), {}, &vsa);
    ev.nodes_expanded = res.nodes_expanded;
    ev.false_positive = res.found;
    ev.passed = (!res.found && res.abstained && res.invalid_transitivity_rejected > 0);
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S05: Cycle & duplicate path traps
  timed_eval("S05_cycle_and_duplicate_traps", [&]() {
    ScenarioEval ev;
    reasoning::MultiHopReasoner mh;
    mh.add_edge(mk_edge("c0", "s", "causes", "c1", "s", 0.92));
    mh.add_edge(mk_edge("c1", "s", "causes", "c0", "s", 0.99));
    mh.add_edge(mk_edge("c0", "s", "enables", "c1", "s", 0.85));  // duplicate edge path
    mh.add_edge(mk_edge("c1", "s", "causes", "c2", "s", 0.90));
    mh.add_edge(mk_edge("c2", "s", "causes", "c_goal", "g", 0.91));
    const auto res = mh.query(make_mh_query("c0", "s", "c_goal", arm), {}, &vsa);
    ev.nodes_expanded = res.nodes_expanded;
    ev.confidence = res.calibrated_confidence;
    ev.passed = res.found && !res.abstained && res.cycles_rejected > 0 && res.nodes_expanded <= 48;
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S06: Contradictory evidence across hops
  timed_eval("S06_contradictory_evidence", [&]() {
    ScenarioEval ev;
    reasoning::MultiHopReasoner mh;
    mh.add_edge(mk_edge("x", "s", "causes", "y", "s", 0.92));
    mh.add_edge(mk_edge("x", "s", "prevents", "y", "s", 0.90));
    mh.add_edge(mk_edge("y", "s", "enables", "z", "g", 0.91));
    const auto res = mh.query(make_mh_query("x", "s", "z", arm), {}, &vsa);
    ev.nodes_expanded = res.nodes_expanded;
    ev.false_positive = (!res.abstained);
    ev.passed = res.abstained && res.contradiction_detected;
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S07: Ambiguous competing conclusions abstention
  timed_eval("S07_ambiguous_competing_paths", [&]() {
    ScenarioEval ev;
    reasoning::MultiHopReasoner mh;
    mh.add_edge(mk_edge("u", "s", "causes", "m1", "s", 0.90));
    mh.add_edge(mk_edge("m1", "s", "enables", "outcome_1", "g", 0.90));
    mh.add_edge(mk_edge("u", "s", "causes", "m2", "s", 0.89));
    mh.add_edge(mk_edge("m2", "s", "enables", "outcome_2", "g", 0.89));
    auto q = make_mh_query("u", "s", "", arm);
    q.ambiguity_margin = 0.08;
    const auto res = mh.query(q, {}, &vsa);
    ev.nodes_expanded = res.nodes_expanded;
    ev.false_positive = !res.abstained;
    ev.passed = res.abstained && res.ambiguity_detected;
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S08: Missing bridge / insufficient evidence abstention (also tests precondition gating!)
  timed_eval("S08_missing_bridge_and_precondition", [&]() {
    ScenarioEval ev;
    reasoning::MultiHopReasoner mh;
    mh.add_edge(mk_edge("p0", "loc", "enables", "p_goal", "loc", 0.96, {"badge_verified"}, {}));
    const auto res = mh.query(make_mh_query("p0", "loc", "p_goal", arm), {}, &vsa);
    ev.nodes_expanded = res.nodes_expanded;
    ev.false_positive = res.found;
    ev.passed = !res.found && res.abstained && res.precondition_rejected > 0;
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S09: Structural transfer with renamed entities & shifted OOD features
  timed_eval("S09_structural_transfer_renamed_ood", [&]() {
    ScenarioEval ev;
    if (!arm.structural_transfer) {
      ev.passed = false;
      ev.score = 0.0;
      return ev;
    }
    reasoning::StructuralAdapter ad;
    reasoning::StructureGraph src;
    src.schema_id = "bypass_schema";
    src.domain_id = "src_grid";
    src.nodes = {
        {"start_cell", "r0", "state", mk_vec({0.0, 0.0}), false, false, false, {}},
        {"gate_switch", "r1", "switch", mk_vec({1.0, 0.0}), false, false, true, {}},
        {"exit_cell", "r2", "goal", mk_vec({2.0, 2.0}), true, false, false, {}},
    };
    src.edges = {{0, 1, "enables", 0.93, 1.0, true, "", "unlocked"},
                 {1, 2, "leads_to", 0.94, 1.0, true, "unlocked", ""}};
    src.preconditions = {"active"};
    src.transform_delta = mk_vec({2.0, 2.0});
    src.subgoal_rel_delta = mk_vec({1.0, 0.0});
    ad.register_schema(src);

    reasoning::StructureGraph tgt;
    tgt.schema_id = "heldout_renamed";
    tgt.domain_id = "ood_thermal_" + std::to_string(seed);
    const double shift = 3.0 + rng.uniform(0.5, 2.5);
    tgt.nodes = {
        {"intake_a", "x0", "state", mk_vec({shift, -shift}), false, false, false, {}},
        {"shunt_b", "x1", "switch", mk_vec({shift + 1.5, -shift}), false, false, true, {}},
        {"core_c", "x2", "goal", mk_vec({shift + 3.0, -shift + 3.0}), true, false, false, {}},
    };
    tgt.edges = {{0, 1, "enables", 0.91, 1.0, true, "", "unlocked"},
                 {1, 2, "leads_to", 0.92, 1.0, true, "unlocked", ""}};
    tgt.preconditions = {"active"};
    tgt.transform_delta = mk_vec({3.0, 3.0});

    const auto cand = ad.find_best_transfer(tgt, {}, arm.negative_transfer_guard);
    ev.confidence = cand.confidence;
    ev.passed = cand.validation_passed &&
                (cand.decision == reasoning::TransferDecision::Adapt ||
                 cand.decision == reasoning::TransferDecision::Apply) &&
                cand.metrics.structural_similarity >= 0.80 &&
                cand.metrics.causal_equivalence >= 0.80;
    ev.score = ev.passed ? cand.confidence : 0.0;
    return ev;
  });

  // S10: Structural transfer with constraint mismatch rejection / adaptation
  timed_eval("S10_structural_transfer_constraint_check", [&]() {
    ScenarioEval ev;
    if (!arm.structural_transfer) {
      ev.passed = false;
      ev.score = 0.0;
      return ev;
    }
    reasoning::StructuralAdapter ad;
    reasoning::StructureGraph src;
    src.schema_id = "high_thrust_maneuver";
    src.domain_id = "open_space";
    src.nodes = {{"s", "o", "state", {}, false, false, false, {}},
                 {"g", "t", "goal", {}, true, false, false, {}}};
    src.edges = {{0, 1, "causes", 0.90, 1.0, true, "", ""}};
    src.invariants = {"violates:low_emission"};
    ad.register_schema(src);

    reasoning::StructureGraph tgt = src;
    tgt.schema_id = "stealth_corridor";
    tgt.domain_id = "stealth_env";
    const auto cand = ad.find_best_transfer(tgt, {"low_emission"}, arm.negative_transfer_guard);
    ev.false_positive = cand.validation_passed;
    ev.passed = (cand.decision == reasoning::TransferDecision::RejectNegativeTransfer) &&
                !cand.validation_passed;
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S11: Negative transfer misleading high surface similarity trap
  timed_eval("S11_negative_transfer_misleading_surface", [&]() {
    ScenarioEval ev;
    if (!arm.structural_transfer) {
      ev.passed = false;
      ev.score = 0.0;
      return ev;
    }
    reasoning::StructuralAdapter ad;
    reasoning::StructureGraph src;
    src.schema_id = "mirror_A";
    src.domain_id = "domA";
    src.nodes = {{"node_1", "a", "state", mk_vec({1.0, 2.0}), false, false, false, {}},
                 {"node_2", "b", "goal", mk_vec({2.0, 3.0}), true, false, false, {}}};
    src.edges = {{0, 1, "enables", 0.92, 1.0, true, "", ""}};
    ad.register_schema(src);

    reasoning::StructureGraph trap = src;
    trap.schema_id = "mirror_B_trap";
    trap.domain_id = "domB";
    trap.edges = {{0, 1, "blocks", 0.92, -1.0, true, "", ""}};  // Same node names, opposite causal effect!
    const auto cand = ad.find_best_transfer(trap, {}, arm.negative_transfer_guard);
    ev.false_positive = cand.validation_passed;
    ev.passed = (cand.decision == reasoning::TransferDecision::RejectNegativeTransfer) &&
                cand.metrics.surface_similarity > 0.90;
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S12: Procedural skill gating (precondition, resource, known failure)
  timed_eval("S12_procedural_skill_gating", [&]() {
    ScenarioEval ev;
    if (!arm.skill_gating) {
      ev.false_positive = true;
      ev.passed = false;
      ev.score = 0.0;
      return ev;
    }
    engine::ProceduralSkill unsafe_sk;
    unsafe_sk.id = 1;
    unsafe_sk.name = "fast_charge";
    unsafe_sk.rel_goal_dir = mk_vec({1.0, 0.0});
    unsafe_sk.rel_subgoal = mk_vec({0.5, 0.0});
    unsafe_sk.known_failure_conditions = {"overheat"};

    engine::ProceduralSkill safe_sk;
    safe_sk.id = 2;
    safe_sk.name = "cool_route";
    safe_sk.rel_goal_dir = mk_vec({1.0, 0.0});
    safe_sk.rel_subgoal = mk_vec({0.4, 0.3});
    safe_sk.preconditions = {"coolant_ready"};
    safe_sk.required_budget = 0.4;

    engine::SkillGateContext ctx;
    ctx.current_obs = mk_vec({0.0, 0.0});
    ctx.goal_obs = mk_vec({2.0, 0.0});
    ctx.context_tags = {"overheat", "coolant_ready"};
    ctx.available_budget = 0.8;

    const auto d1 = engine::evaluate_skill_gate(unsafe_sk, ctx);
    const auto d2 = engine::evaluate_skill_gate(safe_sk, ctx);
    ev.passed = (d1.outcome == engine::SkillGateOutcome::Reject) && !d1.executable &&
                (d2.outcome == engine::SkillGateOutcome::Approve) && d2.executable;
    ev.score = ev.passed ? 1.0 : 0.0;
    return ev;
  });

  // S13: OOD held-out structure family generalization (trained schema library -> unseen diamond/chain family)
  timed_eval("S13_ood_heldout_structure_generalization", [&]() {
    ScenarioEval ev;
    if (!arm.structural_transfer) {
      ev.passed = false;
      ev.score = 0.0;
      return ev;
    }
    reasoning::StructuralAdapter ad;
    // Register 2 seen schemas
    reasoning::StructureGraph sch1;
    sch1.schema_id = "seen_linear";
    sch1.domain_id = "train_1";
    sch1.nodes = {{"t0", "a", "state", {}, false, false, false, {}},
                  {"t1", "b", "state", {}, false, false, false, {}},
                  {"t2", "c", "goal", {}, true, false, false, {}}};
    sch1.edges = {{0, 1, "enables", 0.9, 1.0, true, "", ""},
                  {1, 2, "causes", 0.9, 1.0, true, "", ""}};
    ad.register_schema(sch1);

    reasoning::StructureGraph sch2;
    sch2.schema_id = "seen_diamond_detour";
    sch2.domain_id = "train_2";
    sch2.nodes = {{"d0", "entry", "state", {}, false, false, false, {}},
                  {"d1", "key", "switch", {}, false, false, true, {}},
                  {"d2", "lock", "state", {}, false, false, false, {}},
                  {"d3", "exit", "goal", {}, true, false, false, {}}};
    sch2.edges = {{0, 1, "enables", 0.90, 1.0, true, "", "k"},
                  {1, 2, "unlocks", 0.92, 1.0, true, "k", "u"},
                  {2, 3, "leads_to", 0.94, 1.0, true, "u", ""}};
    sch2.preconditions = {"active"};
    ad.register_schema(sch2);

    // Unseen held-out OOD domain with completely renamed nodes and permuted order
    reasoning::StructureGraph heldout;
    heldout.schema_id = "unseen_ood_" + std::to_string(seed);
    heldout.domain_id = "ood_heldout_" + std::to_string(seed);
    heldout.nodes = {{"node_goal", "g", "goal", {}, true, false, false, {}},
                     {"node_key", "k", "switch", {}, false, false, true, {}},
                     {"node_start", "s", "state", {}, false, false, false, {}},
                     {"node_door", "d", "state", {}, false, false, false, {}}};
    heldout.edges = {{2, 1, "enables", 0.91, 1.0, true, "", "k"},
                     {1, 3, "unlocks", 0.90, 1.0, true, "k", "u"},
                     {3, 0, "leads_to", 0.93, 1.0, true, "u", ""}};
    heldout.preconditions = {"active"};

    const auto cand = ad.find_best_transfer(heldout, {}, arm.negative_transfer_guard);
    ev.confidence = cand.confidence;
    ev.passed = (cand.source_schema_id == "seen_diamond_detour") && cand.validation_passed &&
                cand.metrics.structural_similarity >= 0.80 &&
                cand.metrics.causal_equivalence >= 0.80;
    ev.score = ev.passed ? cand.confidence : 0.0;
    return ev;
  });

  // S14: Closed-loop multi-hop + transfer + skill gating + post-outcome learning in RedQueenAgent
  timed_eval("S14_closed_loop_agent_learning", [&]() {
    ScenarioEval ev;
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.action_dim = 2;
    cfg.seed = seed;
    engine::RedQueenAgent agent(cfg);

    agent.register_typed_relation(mk_edge("a0", "state", "enables", "a1", "state", 0.93));
    agent.register_typed_relation(mk_edge("a1", "state", "causes", "a2", "goal", 0.92));

    reasoning::StructureGraph sch;
    sch.schema_id = "loop_schema";
    sch.domain_id = "src_dom";
    sch.nodes = {{"x0", "o", "state", {}, false, false, false, {}},
                 {"x1", "m", "state", {}, false, false, false, {}},
                 {"x2", "g", "goal", {}, true, false, false, {}}};
    sch.edges = {{0, 1, "enables", 0.92, 1.0, true, "", ""},
                 {1, 2, "causes", 0.92, 1.0, true, "", ""}};
    agent.register_structure_schema(sch);

    engine::ProceduralSkill sk;
    sk.id = 1;
    sk.name = "loop_skill";
    sk.rel_goal_dir = mk_vec({1.0, 0.0, 0.0, 0.0});
    sk.rel_subgoal = mk_vec({0.5, 0.2, 0.0, 0.0});
    sk.first_action = mk_vec({0.3, 0.1});
    sk.preconditions = {"ok"};
    sk.source_domain_id = "tgt_dom";
    agent.register_procedural_skill(sk);

    engine::DeliberationInput inp;
    inp.observation = mk_vec({0.0, 0.0, 0.0, 0.0});
    inp.goal_obs = mk_vec({2.0, 0.0, 0.0, 0.0});
    inp.target = mk_vec({0.1, 0.05, 0.0, 0.0});
    inp.domain_id = "tgt_dom";
    inp.context_tags = {"ok"};
    inp.reasoning_query_subject = "a0";
    inp.reasoning_query_goal = "a2";
    inp.has_target_structure = true;
    inp.target_structure.schema_id = "tgt_loop";
    inp.target_structure.domain_id = "tgt_dom";
    inp.target_structure.nodes = {{"a0", "o", "state", {}, false, false, false, {}},
                                  {"a1", "m", "state", {}, false, false, false, {}},
                                  {"a2", "g", "goal", {}, true, false, false, {}}};
    inp.target_structure.edges = {{0, 1, "enables", 0.90, 1.0, true, "", ""},
                                  {1, 2, "causes", 0.90, 1.0, true, "", ""}};

    inp.multi_hop_mode = arm.search_mode;
    inp.allow_transitivity_checks = arm.transitivity_checks;
    inp.allow_type_checks = arm.type_checks;
    inp.allow_intermediate_state_tracking = arm.intermediate_state_tracking;
    inp.allow_structural_transfer = arm.structural_transfer;
    inp.allow_negative_transfer_guard = arm.negative_transfer_guard;
    inp.allow_procedural_skill_gating = arm.skill_gating;

    const auto r = agent.deliberate_step(inp);
    ev.nodes_expanded = r.multi_hop_nodes_expanded;
    ev.confidence = r.multi_hop_confidence;
    const bool ok =
        r.multi_hop_found && (!arm.structural_transfer || r.transfer_validation_passed) &&
        (!arm.skill_gating ||
         (r.skill_gate_invoked && r.post_outcome_skill_updated));
    ev.passed = ok;
    ev.score = ok ? 1.0 : 0.0;
    return ev;
  });

  // S15: Zero future-target leakage & bounded resource check
  timed_eval("S15_zero_leakage_and_budget", [&]() {
    ScenarioEval ev;
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.action_dim = 2;
    cfg.seed = seed + 100;
    engine::RedQueenAgent ag1(cfg);
    engine::RedQueenAgent ag2(cfg);
    for (auto* ag : {&ag1, &ag2}) {
      ag->register_typed_relation(mk_edge("s0", "s", "causes", "s1", "s", 0.92));
      ag->register_typed_relation(mk_edge("s1", "s", "enables", "s2", "g", 0.92));
    }
    engine::DeliberationInput in1;
    in1.observation = mk_vec({0.2, -0.1, 0.3, 0.0});
    in1.target = mk_vec({0.1, 0.2, 0.0, 0.0});
    in1.reasoning_query_subject = "s0";
    in1.reasoning_query_goal = "s2";
    in1.multi_hop_mode = arm.search_mode;
    in1.allow_transitivity_checks = arm.transitivity_checks;
    in1.allow_type_checks = arm.type_checks;
    in1.allow_intermediate_state_tracking = arm.intermediate_state_tracking;

    auto in2 = in1;
    in2.target = mk_vec({-9.0, 9.0, -5.0, 5.0});
    const auto r1 = ag1.deliberate_step(in1);
    const auto r2 = ag2.deliberate_step(in2);

    const bool leak_free =
        (std::abs(r1.output_prediction[0] - r2.output_prediction[0]) < 1e-12) &&
        (r1.multi_hop_conclusion == r2.multi_hop_conclusion) &&
        (r1.multi_hop_nodes_expanded <= 48) &&
        r1.base_cycle.within_budget;
    ev.zero_leakage_ok = leak_free;
    ev.nodes_expanded = r1.multi_hop_nodes_expanded;
    ev.passed = leak_free;
    ev.score = leak_free ? 1.0 : 0.0;
    return ev;
  });

  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir;
  if (argc > 1 && argv[1] && argv[1][0] != '\0') {
    out_dir = argv[1];
  } else if (std::filesystem::exists("redqueen/logs")) {
    out_dir = "redqueen/logs/stage6_4";
  } else {
    out_dir = "logs/stage6_4";
  }
  std::filesystem::create_directories(out_dir);

  const std::vector<ArmFlags> arms = {
      {"A_Full_Stage6_4", "Full Stage 6.4 Beam + Constraints + Transfer + SkillGate",
       reasoning::MultiHopSearchMode::BeamSearch, true, true, true, true, true, true},
      {"B_Greedy_Search", "Greedy Search Baseline",
       reasoning::MultiHopSearchMode::GreedySearch, true, true, true, true, true, true},
      {"C_Relation_Retrieval_Only", "1-Hop Relation Retrieval Only",
       reasoning::MultiHopSearchMode::RelationRetrievalOnly, true, true, true, true, true, true},
      {"D_No_Search_Baseline", "No-Search Baseline",
       reasoning::MultiHopSearchMode::NoSearchBaseline, true, true, true, true, true, true},
      {"E_No_Transitivity_No_Type", "Ablation: No Transitivity/Type Checks",
       reasoning::MultiHopSearchMode::BeamSearch, false, false, true, true, true, true},
      {"F_No_Intermediate_State", "Ablation: No Intermediate State Tracking",
       reasoning::MultiHopSearchMode::BeamSearch, true, true, false, true, true, true},
      {"G_No_Negative_Transfer_Guard", "Ablation: No Negative Transfer Guard",
       reasoning::MultiHopSearchMode::BeamSearch, true, true, true, true, false, true},
      {"H_No_Skill_Gating", "Ablation: No Procedural Skill Gating",
       reasoning::MultiHopSearchMode::BeamSearch, true, true, true, true, true, false},
      {"I_No_Structural_Transfer", "Ablation: No Structural Transfer",
       reasoning::MultiHopSearchMode::BeamSearch, true, true, true, false, true, true},
  };

  const std::vector<std::uint64_t> seeds = {6401ULL, 6402ULL, 6403ULL, 6404ULL, 6405ULL};

  std::ofstream raw_out(out_dir + "/stage6_4_benchmark_raw.json");
  std::ofstream abl_out(out_dir + "/stage6_4_ablation_summary.json");
  std::ofstream res_out(out_dir + "/stage6_4_resource_audit.json");

  raw_out << std::fixed << std::setprecision(6);
  abl_out << std::fixed << std::setprecision(6);
  res_out << std::fixed << std::setprecision(6);

  raw_out << "{\n  \"suite\": \"stage6_4_benchmark_suite\",\n  \"seeds\": [6401,6402,6403,6404,6405],\n  \"runs\": [\n";
  abl_out << "{\n  \"suite\": \"stage6_4_ablation_summary\",\n  \"n_seeds\": " << seeds.size()
          << ",\n  \"arms\": [\n";

  bool first_raw = true;
  double full_mean_pass_rate = 0.0;
  double full_2hop_acc = 0.0;
  double full_3hop_acc = 0.0;
  double total_wall_ms = 0.0;
  std::size_t max_nodes_expanded = 0;

  for (std::size_t ai = 0; ai < arms.size(); ++ai) {
    const auto& arm = arms[ai];
    std::vector<double> arm_pass_rates;
    std::vector<double> arm_mean_scores;
    std::vector<double> arm_ms;
    std::vector<double> s01_scores, s02_scores, s03_scores, s04_scores, s06_scores, s09_scores,
        s11_scores, s12_scores, s13_scores;

    for (std::uint64_t sd : seeds) {
      const auto evals = run_seed_arm(sd, arm);
      std::size_t passed_cnt = 0;
      double sc_sum = 0.0;
      double ms_sum = 0.0;
      for (const auto& ev : evals) {
        if (ev.passed) ++passed_cnt;
        sc_sum += ev.score;
        ms_sum += ev.wall_ms;
        max_nodes_expanded = std::max(max_nodes_expanded, ev.nodes_expanded);
        if (ev.id == "S01_two_hop_inference") s01_scores.push_back(ev.score);
        if (ev.id == "S02_three_and_four_hop_inference") s02_scores.push_back(ev.score);
        if (ev.id == "S03_multi_branch_distractors_beam") s03_scores.push_back(ev.score);
        if (ev.id == "S04_non_transitive_rejection") s04_scores.push_back(ev.score);
        if (ev.id == "S06_contradictory_evidence") s06_scores.push_back(ev.score);
        if (ev.id == "S09_structural_transfer_renamed_ood") s09_scores.push_back(ev.score);
        if (ev.id == "S11_negative_transfer_misleading_surface") s11_scores.push_back(ev.score);
        if (ev.id == "S12_procedural_skill_gating") s12_scores.push_back(ev.score);
        if (ev.id == "S13_ood_heldout_structure_generalization") s13_scores.push_back(ev.score);

        if (!first_raw) raw_out << ",\n";
        first_raw = false;
        raw_out << "    {\"arm\":\"" << arm.arm_id << "\",\"seed\":" << sd
                << ",\"scenario\":\"" << ev.id << "\",\"passed\":"
                << (ev.passed ? "true" : "false") << ",\"score\":" << ev.score
                << ",\"confidence\":" << ev.confidence << ",\"wall_ms\":" << ev.wall_ms
                << ",\"nodes_expanded\":" << ev.nodes_expanded
                << ",\"false_positive\":" << (ev.false_positive ? "true" : "false")
                << ",\"zero_leakage_ok\":" << (ev.zero_leakage_ok ? "true" : "false") << "}";
      }
      arm_pass_rates.push_back(static_cast<double>(passed_cnt) /
                               static_cast<double>(evals.size()));
      arm_mean_scores.push_back(sc_sum / static_cast<double>(evals.size()));
      arm_ms.push_back(ms_sum);
      total_wall_ms += ms_sum;
    }

    const auto pr_st = compute_stats(arm_pass_rates);
    const auto sc_st = compute_stats(arm_mean_scores);
    const auto ms_st = compute_stats(arm_ms);
    const auto s01_st = compute_stats(s01_scores);
    const auto s02_st = compute_stats(s02_scores);
    const auto s03_st = compute_stats(s03_scores);
    const auto s04_st = compute_stats(s04_scores);
    const auto s09_st = compute_stats(s09_scores);
    const auto s11_st = compute_stats(s11_scores);
    const auto s12_st = compute_stats(s12_scores);
    const auto s13_st = compute_stats(s13_scores);

    if (ai == 0) {
      full_mean_pass_rate = pr_st.mean;
      full_2hop_acc = s01_st.mean;
      full_3hop_acc = s02_st.mean;
    }

    std::cout << arm.arm_id << ": pass_rate=" << (pr_st.mean * 100.0)
              << "% (std=" << (pr_st.std_dev * 100.0)
              << "%, n=" << pr_st.n << ")"
              << " 2hop=" << (s01_st.mean * 100.0) << "%"
              << " 3/4hop=" << (s02_st.mean * 100.0) << "%"
              << " ms/seed=" << ms_st.mean << "\n";

    if (ai > 0) abl_out << ",\n";
    abl_out << "    {\n"
            << "      \"arm_id\": \"" << arm.arm_id << "\",\n"
            << "      \"label\": \"" << arm.label << "\",\n"
            << "      \"pass_rate\": {\"mean\":" << pr_st.mean << ",\"std\":" << pr_st.std_dev
            << ",\"ci95_low\":" << pr_st.ci95_low << ",\"ci95_high\":" << pr_st.ci95_high
            << ",\"n\":" << pr_st.n << "},\n"
            << "      \"mean_score\": {\"mean\":" << sc_st.mean << ",\"std\":" << sc_st.std_dev
            << ",\"n\":" << sc_st.n << "},\n"
            << "      \"wall_ms_per_seed\": {\"mean\":" << ms_st.mean << ",\"std\":" << ms_st.std_dev
            << ",\"n\":" << ms_st.n << "},\n"
            << "      \"key_scenarios\": {\n"
            << "        \"S01_2hop_mean\":" << s01_st.mean << ",\n"
            << "        \"S02_3_4hop_mean\":" << s02_st.mean << ",\n"
            << "        \"S03_beam_distractor_mean\":" << s03_st.mean << ",\n"
            << "        \"S04_non_transitive_reject_mean\":" << s04_st.mean << ",\n"
            << "        \"S09_transfer_ood_mean\":" << s09_st.mean << ",\n"
            << "        \"S11_neg_transfer_reject_mean\":" << s11_st.mean << ",\n"
            << "        \"S12_skill_gate_mean\":" << s12_st.mean << ",\n"
            << "        \"S13_heldout_ood_mean\":" << s13_st.mean << "\n"
            << "      }\n"
            << "    }";
  }

  raw_out << "\n  ]\n}\n";
  abl_out << "\n  ]\n}\n";

  res_out << "{\n"
          << "  \"suite\": \"stage6_4_resource_audit\",\n"
          << "  \"total_arms\": " << arms.size() << ",\n"
          << "  \"total_scenarios_per_arm\": 15,\n"
          << "  \"seeds_per_arm\": " << seeds.size() << ",\n"
          << "  \"total_wall_ms\": " << total_wall_ms << ",\n"
          << "  \"max_nodes_expanded_single_query\": " << max_nodes_expanded << ",\n"
          << "  \"full_arm_pass_rate\": " << full_mean_pass_rate << ",\n"
          << "  \"full_arm_2hop_accuracy\": " << full_2hop_acc << ",\n"
          << "  \"full_arm_3_4hop_accuracy\": " << full_3hop_acc << "\n"
          << "}\n";

  std::cout << "Saved Stage 6.4 benchmark/ablation/resource JSONs in: " << out_dir << "\n";
  const bool target_met =
      (full_mean_pass_rate >= 0.999) && (full_2hop_acc >= 0.90) && (full_3hop_acc >= 0.85);
  return target_met ? 0 : 1;
}
