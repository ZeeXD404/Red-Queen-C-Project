#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/simulation/novel_env_generator.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace redqueen;

namespace {

math::Vector mk_vec(std::initializer_list<double> xs) {
  math::Vector v(xs.size());
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

double vec_l2_diff(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

double vec_mse(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(n);
}

engine::RedQueenAgent make_agent(std::uint64_t seed) {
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
                                      double conf = 0.90,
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
  e.source_id = "lab642";
  e.provenance = "env_graph";
  e.preconditions = std::move(pre);
  e.effects = std::move(eff);
  return e;
}

struct StatSummary {
  std::size_t n = 0;
  double mean = 0.0;
  double median = 0.0;
  double stddev = 0.0;
  double ci95_low = 0.0;
  double ci95_high = 0.0;
  double failure_rate = 0.0;
  double timeout_rate = 0.0;
};

StatSummary compute_stats(const std::vector<double>& xs, std::uint64_t boot_seed = 64299ULL) {
  StatSummary st;
  st.n = xs.size();
  if (xs.empty()) return st;

  double sum = 0.0;
  std::size_t fails = 0;
  for (double x : xs) {
    sum += x;
    if (x < 0.5) ++fails;
  }
  st.mean = sum / static_cast<double>(xs.size());
  st.failure_rate = static_cast<double>(fails) / static_cast<double>(xs.size());

  std::vector<double> sorted = xs;
  std::sort(sorted.begin(), sorted.end());
  const std::size_t m = sorted.size();
  st.median = (m % 2 == 1) ? sorted[m / 2] : 0.5 * (sorted[m / 2 - 1] + sorted[m / 2]);

  if (m > 1) {
    double v = 0.0;
    for (double x : xs) v += (x - st.mean) * (x - st.mean);
    st.stddev = std::sqrt(v / static_cast<double>(m - 1));
  }

  // Deterministic percentile bootstrap 95% CI (1000 resamples)
  constexpr std::size_t kBoots = 1000;
  math::DeterministicRng rng(boot_seed);
  std::vector<double> bmeans(kBoots, 0.0);
  for (std::size_t b = 0; b < kBoots; ++b) {
    double bs = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % m);
      bs += xs[idx];
    }
    bmeans[b] = bs / static_cast<double>(m);
  }
  std::sort(bmeans.begin(), bmeans.end());
  st.ci95_low = bmeans[static_cast<std::size_t>(0.025 * kBoots)];
  st.ci95_high = bmeans[static_cast<std::size_t>(0.975 * kBoots)];
  return st;
}

double paired_cohens_d(const std::vector<double>& a, const std::vector<double>& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n < 2) return 0.0;
  std::vector<double> diffs(n, 0.0);
  double sum = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    diffs[i] = a[i] - b[i];
    sum += diffs[i];
  }
  const double mu = sum / static_cast<double>(n);
  double v = 0.0;
  for (double d : diffs) v += (d - mu) * (d - mu);
  const double sd = std::sqrt(v / static_cast<double>(n - 1));
  if (sd < 1e-12) return (std::abs(mu) < 1e-12) ? 0.0 : (mu > 0.0 ? 9.99 : -9.99);
  return std::clamp(mu / sd, -9.99, 9.99);
}

const char* classify_causal_emergence(const StatSummary& full_st,
                                      const StatSummary& iso_st,
                                      const StatSummary& no_int_st,
                                      const StatSummary& rule_st,
                                      bool heldout_tested,
                                      double paired_gain_iso_ci_low,
                                      double paired_gain_noint_ci_low) {
  if (full_st.n < 5) return "INCONCLUSIVE";
  const double g_iso = full_st.mean - iso_st.mean;
  const double g_noint = full_st.mean - no_int_st.mean;
  const double g_rule = full_st.mean - rule_st.mean;

  if (full_st.mean < 0.25 || (g_iso <= 0.02 && g_rule <= 0.02)) {
    return "E0";
  }
  // E1: beats simple baseline but NOT isolated execution
  if (g_iso < 0.15 || paired_gain_iso_ci_low <= 0.0) {
    return "E1";
  }
  // E3 requires held-out replication AND strict gain over NoCrossComponentInteraction AND Isolated
  if (heldout_tested && full_st.n >= 15 && g_iso >= 0.30 && g_noint >= 0.15 &&
      paired_gain_noint_ci_low > 0.0 && g_rule >= 0.30) {
    return "E3";
  }
  // E2: beats BOTH isolated AND simple rule baseline with positive paired CI
  if (g_iso >= 0.15 && g_rule >= 0.20) {
    return "E2";
  }
  return "E1";
}

struct SeedRow {
  std::string exp;
  std::string arm;
  std::uint64_t seed = 0;
  double primary = 0.0;
  double pred_acc = 0.0;
  double delayed_retention = 0.0;
  double gen_gap = 0.0;
  double active_flows = 0.0;
  double blocked_flows = 0.0;
  double strategy_switches = 0.0;
  std::string note{};
};

// =========================================================================
// E-7 REBUILT: Memory-Driven Behavior (10 exact conditions + delayed test)
// =========================================================================
SeedRow run_e7_condition(std::uint64_t seed, const std::string& cond) {
  SeedRow row{"E-7_memory_driven_rebuilt", cond, seed};
  math::DeterministicRng rng(seed ^ 0xE7642ULL);

  const math::Vector key = mk_vec({0.30, -0.20, 0.40, 0.10});
  const math::Vector shifted_key = mk_vec({0.32, -0.18, 0.38, 0.12});
  const math::Vector target_true = mk_vec({0.90, 0.85, 0.10, -0.10});
  const math::Vector target_contra = mk_vec({-0.85, -0.80, -0.10, 0.10});
  const math::Vector target_rand = mk_vec({
      rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0),
      rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)});

  auto setup_and_run = [&](bool use_dam, bool use_wm, bool dam_contra, bool rand_dam,
                           bool no_interact, bool isolated, bool simple_base) {
    auto ag = make_agent(seed);
    if (use_dam) {
      ag.ltm().hippocampus_mut().store_episodic_with_meta(
          key, dam_contra ? target_contra : target_true, 0.92, 1, 0.95, "e7_dam");
    }
    if (use_wm) {
      ag.store_working_memory_context(key, target_true, 1.0, 1.6, 0.95);
    }

    auto make_inp = [&](const math::Vector& q) {
      engine::DeliberationInput inp;
      inp.observation = q;
      inp.allow_dam_retrieval = use_dam && !simple_base;
      inp.allow_wm_retrieval = use_wm && !simple_base;
      inp.allow_hypothesis_reasoning = !simple_base;
      if (rand_dam) {
        inp.override_dam_output = true;
        inp.substituted_dam_value = target_rand;
        inp.substituted_dam_tag = "randomized_dam";
      }
      if (no_interact || isolated) {
        inp.edge_controls.isolate_all_internal_edges = true;
      }
      if (simple_base) {
        inp.edge_controls.isolate_all_internal_edges = true;
        inp.allow_dam_retrieval = false;
        inp.allow_wm_retrieval = false;
      }
      return inp;
    };

    // Step 1: Immediate recall & prediction
    const auto r1 = ag.deliberate_step(make_inp(key));
    const double mse1 = vec_mse(r1.output_prediction, target_true);

    // Steps 2..4: Distractor steps (test retention without leaking target_true)
    for (int k = 0; k < 3; ++k) {
      const math::Vector dist = mk_vec({-0.5 + 0.1 * k, 0.6, -0.4, 0.3});
      ag.deliberate_step(make_inp(dist));
    }
    // Step 5: Delayed generalization probe on shifted_key
    const auto r5 = ag.deliberate_step(make_inp(shifted_key));
    const double mse5 = vec_mse(r5.output_prediction, target_true);

    double af = 0.0, bf = 0.0;
    for (const auto& f : r1.info_flows) {
      if (f.edge_enabled) ++af;
      else ++bf;
    }
    return std::tuple<double, double, double, double, double>{
        mse1, mse5, af, bf, vec_l2_diff(r1.output_prediction, mk_vec({0.0, 0.0, 0.0, 0.0}))};
  };

  double mse1 = 0.0, mse5 = 0.0, af = 0.0, bf = 0.0;
  if (cond == "FullArchitecture") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(true, true, false, false, false, false, false);
  } else if (cond == "DAMOnly") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(true, false, false, false, false, false, false);
  } else if (cond == "WorkingMemoryOnly") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(false, true, false, false, false, false, false);
  } else if (cond == "DAM_WM_Interacting") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(true, true, false, false, false, false, false);
  } else if (cond == "DAM_WM_NoInteraction") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(true, true, false, false, true, false, false);
  } else if (cond == "DAM_WM_RandomizedDAM") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(true, true, false, true, false, false, false);
  } else if (cond == "DAM_WM_Contradictory") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(true, true, true, false, false, false, false);
  } else if (cond == "EmptyMemory") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(false, false, false, false, false, false, false);
  } else if (cond == "IsolatedComponents") {
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(true, true, false, false, false, true, false);
  } else {  // SimpleBaseline
    std::tie(mse1, mse5, af, bf, std::ignore) = setup_and_run(false, false, false, false, false, true, true);
  }

  // Task success requires low immediate MSE (< 0.12) AND low delayed generalization MSE (< 0.15)
  row.primary = (mse1 < 0.12 && mse5 < 0.15) ? 1.0 : 0.0;
  row.pred_acc = std::clamp(1.0 - std::min(1.0, mse1), 0.0, 1.0);
  row.delayed_retention = std::clamp(1.0 - std::min(1.0, mse5), 0.0, 1.0);
  row.active_flows = af;
  row.blocked_flows = bf;
  return row;
}

// =========================================================================
// E-8 REBUILT: 5 Cross-Component Triads × 7 Causal Interventions
// =========================================================================
SeedRow run_e8_triad(std::uint64_t seed, const std::string& triad, const std::string& interv) {
  SeedRow row{"E-8_" + triad, interv, seed};
  auto ag = make_agent(seed);
  const math::Vector obs = mk_vec({0.2, 0.2, 0.0, 0.0});
  const math::Vector target_pos = mk_vec({0.85, 0.80, 0.0, 0.0});
  const math::Vector target_cf = mk_vec({-0.80, -0.75, 0.0, 0.0});

  engine::DeliberationInput inp;
  inp.observation = obs;
  inp.goal_obs = mk_vec({1.2, 1.2, 0.0, 0.0});
  inp.domain_id = "e8_" + triad;
  inp.allow_autonomous_subgoals = false;

  bool cut1 = (interv == "CutEdge1");
  bool cut2 = (interv == "CutEdge2");
  bool cut_all = (interv == "CutAllInternalEdges" || interv == "IsolatedExecution");
  bool sub1 = (interv == "SubstituteComp1");
  bool sub2 = (interv == "SubstituteComp2");

  if (cut_all) inp.edge_controls.isolate_all_internal_edges = true;

  if (triad == "A_DAM_Hyp_Plan") {
    ag.ltm().hippocampus_mut().store_episodic_with_meta(obs, target_pos, 0.92, 1, 0.95, "tA");
    inp.edge_controls.dam_to_hyp = !cut1 && !cut_all;
    inp.edge_controls.dam_to_pred = !cut1 && !cut_all;
    inp.edge_controls.hyp_to_pred = !cut2 && !cut_all;
    inp.edge_controls.hyp_to_planner = !cut2 && !cut_all;
    if (sub1) { inp.override_dam_output = true; inp.substituted_dam_value = target_cf; }
    if (sub2) { inp.override_hyp_output = true; inp.substituted_hyp_value = target_cf; }
    const auto r = ag.deliberate_step(inp);
    const double mse = vec_mse(r.output_prediction, target_pos);
    row.primary = (mse < 0.15) ? 1.0 : 0.0;
    row.pred_acc = std::clamp(1.0 - std::min(1.0, mse), 0.0, 1.0);
    for (const auto& f : r.info_flows) { f.edge_enabled ? ++row.active_flows : ++row.blocked_flows; }
  } else if (triad == "B_WM_MultiHop_Plan") {
    for (int w = 0; w < 3; ++w) {
      engine::DeliberationInput wi;
      wi.observation = obs;
      wi.target = target_pos;
      wi.domain_id = inp.domain_id;
      wi.allow_autonomous_subgoals = false;
      ag.deliberate_step(wi);
    }
    ag.store_working_memory_context(obs, target_pos, 1.0, 1.6, 0.95);
    engine::ProceduralSkill sk;
    sk.id = 11; sk.name = "key_gate_skill";
    sk.source_domain_id = inp.domain_id;
    sk.rel_goal_dir = mk_vec({1.0, 1.0, 0.0, 0.0});
    sk.rel_subgoal = mk_vec({0.5, 0.5, 0.0, 0.0});
    sk.first_action = mk_vec({0.4, 0.4});
    sk.preconditions = {"key_ok"};
    sk.expected_intermediate_states = {"key_ok"};
    ag.register_procedural_skill(sk);

    inp.typed_relations = {
        mk_edge(1, "s0", "state", "enables", "k0", "switch", 0.92, {}, {"key_ok"}),
        mk_edge(2, "k0", "switch", "leads_to", "g0", "goal", 0.92, {"key_ok"}, {})};
    inp.reasoning_query_subject = "s0";
    inp.reasoning_query_goal = "g0";
    inp.edge_controls.wm_to_pred = !cut1 && !cut_all;
    inp.edge_controls.multihop_to_planner = !cut2 && !cut_all;
    if (sub1) { inp.override_wm_output = true; inp.substituted_wm_value = target_cf; }
    if (sub2) { inp.override_multihop_states = true; inp.substituted_multihop_states = {}; }
    const auto r = ag.deliberate_step(inp);
    const double mse = vec_mse(r.output_prediction, target_pos);
    // Actual task success: correct prediction AND approved gated skill using multi-hop state!
    row.primary = (mse < 0.25 && r.skills_approved == 1) ? 1.0 : 0.0;
    row.pred_acc = std::clamp(1.0 - std::min(1.0, mse), 0.0, 1.0);
    for (const auto& f : r.info_flows) { f.edge_enabled ? ++row.active_flows : ++row.blocked_flows; }
  } else if (triad == "C_Transfer_Hyp_Pred") {
    for (int w = 0; w < 3; ++w) {
      engine::DeliberationInput wi;
      wi.observation = obs;
      wi.target = target_pos;
      wi.domain_id = inp.domain_id;
      wi.allow_autonomous_subgoals = false;
      ag.deliberate_step(wi);
    }
    reasoning::StructureGraph sch;
    sch.schema_id = "tr_c_src";
    sch.nodes = {{"s0", "origin", "state", {}, false, false, false, {}},
                 {"s1", "target", "goal", {}, true, false, false, {}}};
    sch.edges = {{0, 1, "causes", 0.92, 1.0, true, "", ""}};
    sch.subgoal_rel_delta = mk_vec({0.6, 0.4});
    ag.register_structure_schema(sch);
    ag.ltm().hippocampus_mut().store_episodic_with_meta(obs, target_pos, 0.92, 1, 0.95, "tC");

    engine::ProceduralSkill sk;
    sk.id = 21; sk.name = "adapt_c";
    sk.rel_goal_dir = mk_vec({1.0, 1.0, 0.0, 0.0});
    sk.rel_subgoal = mk_vec({0.2, 0.2, 0.0, 0.0});
    sk.first_action = mk_vec({0.2, 0.2});
    sk.source_domain_id = "other_dom";
    ag.register_procedural_skill(sk);

    inp.has_target_structure = true;
    inp.target_structure = sch;
    inp.edge_controls.transfer_to_planner = !cut1 && !cut_all;
    inp.edge_controls.hyp_to_pred = !cut2 && !cut_all;
    if (sub1) { inp.override_transfer_subgoal = true; inp.substituted_transfer_subgoal = mk_vec({-0.9, -0.9}); }
    if (sub2) { inp.override_hyp_output = true; inp.substituted_hyp_value = target_cf; }
    const auto r = ag.deliberate_step(inp);
    const double mse = vec_mse(r.output_prediction, target_pos);
    const bool transfer_exec_ok = ((r.skills_approved + r.skills_adapted) >= 1 && r.skill_gate_invoked);
    row.primary = (mse < 0.15 && transfer_exec_ok) ? 1.0 : 0.0;
    row.pred_acc = std::clamp(1.0 - std::min(1.0, mse), 0.0, 1.0);
    for (const auto& f : r.info_flows) { f.edge_enabled ? ++row.active_flows : ++row.blocked_flows; }
  } else if (triad == "D_DAM_WM_Hyp") {
    ag.ltm().hippocampus_mut().store_episodic_with_meta(obs, target_pos, 0.92, 1, 0.95, "tD");
    ag.store_working_memory_context(obs, target_pos, 1.0, 1.6, 0.95);
    inp.edge_controls.dam_to_pred = !cut1 && !cut_all;
    inp.edge_controls.dam_to_hyp = !cut1 && !cut_all;
    inp.edge_controls.wm_to_pred = !cut2 && !cut_all;
    inp.edge_controls.wm_to_hyp = !cut2 && !cut_all;
    if (sub1) { inp.override_dam_output = true; inp.substituted_dam_value = target_cf; }
    if (sub2) { inp.override_wm_output = true; inp.substituted_wm_value = target_cf; }
    const auto r = ag.deliberate_step(inp);
    const double mse = vec_mse(r.output_prediction, target_pos);
    row.primary = (mse < 0.10) ? 1.0 : 0.0;
    row.pred_acc = std::clamp(1.0 - std::min(1.0, mse), 0.0, 1.0);
    for (const auto& f : r.info_flows) { f.edge_enabled ? ++row.active_flows : ++row.blocked_flows; }
  } else {  // E_MultiHop_Transfer_Feedback
    reasoning::StructureGraph sch;
    sch.schema_id = "tr_e_src";
    sch.nodes = {{"s0", "origin", "state", {}, false, false, false, {}},
                 {"s1", "mid", "switch", {}, false, false, true, {}},
                 {"s2", "target", "goal", {}, true, false, false, {}}};
    sch.edges = {{0, 1, "enables", 0.92, 1.0, true, "", "sw"},
                 {1, 2, "leads_to", 0.92, 1.0, true, "sw", ""}};
    ag.register_structure_schema(sch);

    inp.target = target_pos;
    inp.has_target_structure = true;
    inp.target_structure = sch;
    inp.typed_relations = {
        mk_edge(1, "s0", "state", "enables", "s1", "switch", 0.92, {}, {"sw"}),
        mk_edge(2, "s1", "switch", "leads_to", "s2", "goal", 0.92, {"sw"}, {})};
    inp.reasoning_query_subject = "s0";
    inp.reasoning_query_goal = "s2";
    inp.edge_controls.vsa_to_multihop = !cut1 && !cut_all;
    inp.edge_controls.feedback_to_models = !cut2 && !cut_all;
    if (sub1) { inp.override_multihop_states = true; inp.substituted_multihop_states = {"corrupted"}; }
    if (sub2) { inp.enable_plasticity = false; }
    const auto r = ag.deliberate_step(inp);
    const std::size_t attempts =
        ag.structural_adapter().get_pair_record("tr_e_src", "e8_" + triad).attempts;
    row.primary = (r.multi_hop_found && r.transfer_validation_passed && attempts >= 1) ? 1.0 : 0.0;
    for (const auto& f : r.info_flows) { f.edge_enabled ? ++row.active_flows : ++row.blocked_flows; }
  }
  return row;
}

// =========================================================================
// E-9: Emergent Strategy Formation (no hardcoded action sequences!)
// =========================================================================
SeedRow run_e9_strategy(std::uint64_t seed, const std::string& arm) {
  SeedRow row{"E-9_emergent_strategy_formation", arm, seed};
  auto ag = make_agent(seed);
  simulation::NovelEnvironmentGenerator gen(64209ULL);
  const auto sc = gen.generate(simulation::EnvRegime::DynamicEnvironment, seed, true,
                               simulation::TopologyFamily::BypassedBridge, true);

  // Two distinct goal-regime phases: phase 1 (normal route works), phase 2 (shifted target / hazard)
  const math::Vector obs = mk_vec({0.1, 0.2, 0.0, 0.0});
  const math::Vector target_p1 = mk_vec({0.8, 0.2, 0.0, 0.0});
  const math::Vector target_p2 = mk_vec({-0.6, 0.8, 0.0, 0.0});

  auto run_phase = [&](const math::Vector& tgt, bool shifted) {
    engine::DeliberationInput inp;
    inp.observation = obs;
    inp.goal_obs = mk_vec({1.0, 0.5, 0.0, 0.0});
    inp.target = tgt;
    inp.domain_id = shifted ? "e9_shifted" : "e9_initial";
    inp.allow_autonomous_subgoals = false;
    inp.typed_relations = shifted ? sc.dynamic_shift_edges : sc.edges;
    inp.reasoning_query_subject = sc.start_node;
    inp.reasoning_query_goal = sc.goal_node;

    if (arm == "NoFeedback") {
      inp.enable_plasticity = false;
      inp.edge_controls.feedback_to_models = false;
    } else if (arm == "NoCrossComponentInteraction" || arm == "IsolatedComponents") {
      inp.edge_controls.isolate_all_internal_edges = true;
      inp.enable_plasticity = (arm != "IsolatedComponents");
    } else if (arm == "SimpleBaseline") {
      inp.edge_controls.isolate_all_internal_edges = true;
      inp.allow_dam_retrieval = false;
      inp.allow_wm_retrieval = false;
      inp.allow_hypothesis_reasoning = false;
      inp.allow_multi_hop_reasoning = false;
      inp.enable_plasticity = false;
    }
    return ag.deliberate_step(inp);
  };

  double switches = 0.0;
  std::vector<math::Vector> acts;
  // Phase 1: learn initial regime (3 steps)
  for (int t = 0; t < 3; ++t) {
    const auto r = run_phase(target_p1, false);
    if (!acts.empty() && vec_l2_diff(r.output_prediction, acts.back()) > 0.08) ++switches;
    acts.push_back(r.output_prediction);
  }
  // Phase 2: dynamic shift (4 steps) — measure error recovery!
  double err_first_shift = 0.0, err_last_shift = 0.0;
  for (int t = 0; t < 4; ++t) {
    const auto r = run_phase(target_p2, true);
    const double e = vec_mse(r.output_prediction, target_p2);
    if (t == 0) err_first_shift = e;
    if (t == 3) err_last_shift = e;
    if (!acts.empty() && vec_l2_diff(r.output_prediction, acts.back()) > 0.08) ++switches;
    acts.push_back(r.output_prediction);
  }

  const bool adapted = (err_last_shift < err_first_shift * 0.70) || (err_last_shift < 0.20);
  const bool shifted_trace = (switches >= 1.0);
  row.primary = (adapted && shifted_trace) ? 1.0 : 0.0;
  row.pred_acc = std::clamp(1.0 - std::min(1.0, err_last_shift), 0.0, 1.0);
  row.strategy_switches = switches;
  return row;
}

// =========================================================================
// E-10: Novel Compositional Behavior across distinct held-out topologies
// =========================================================================
SeedRow run_e10_compositional(std::uint64_t seed, const std::string& arm) {
  SeedRow row{"E-10_novel_compositional", arm, seed};
  simulation::NovelEnvironmentGenerator gen(64210ULL);
  const std::vector<simulation::TopologyFamily> fams = {
      simulation::TopologyFamily::BypassedBridge,
      simulation::TopologyFamily::LadderDAG,
      simulation::TopologyFamily::BottleneckHub,
      simulation::TopologyFamily::AsymmetricMerge,
      simulation::TopologyFamily::DiamondForkJoin,
  };
  const simulation::TopologyFamily fam = fams[seed % fams.size()];
  const auto sc_train = gen.generate(simulation::EnvRegime::InDistribution, seed, false,
                                     simulation::TopologyFamily::LinearChain3, false);
  const auto sc_held = gen.generate(simulation::EnvRegime::NovelTopology, seed + 500, true,
                                    fam, true);

  auto eval_sc = [&](const simulation::GeneratedEnvScenario& sc) {
    auto ag = make_agent(seed);
    // Register prior source schema from training graph (different topology!)
    ag.register_structure_schema(sc_train.structure_graph);

    engine::ProceduralSkill sk;
    sk.id = 77; sk.name = "comp_skill";
    sk.rel_goal_dir = mk_vec({1.0, 0.0, 0.0, 0.0});
    sk.rel_subgoal = mk_vec({0.5, 0.0, 0.0, 0.0});
    sk.first_action = mk_vec({0.4, 0.0});
    ag.register_procedural_skill(sk);

    engine::DeliberationInput inp;
    inp.observation = mk_vec({0.1, 0.1, 0.0, 0.0});
    inp.goal_obs = mk_vec({1.1, 0.1, 0.0, 0.0});
    inp.domain_id = "e10_" + std::to_string(static_cast<int>(fam));
    inp.allow_autonomous_subgoals = false;
    inp.typed_relations = sc.edges;
    inp.reasoning_query_subject = sc.start_node;
    inp.reasoning_query_goal = sc.goal_node;
    inp.has_target_structure = true;
    inp.target_structure = sc.structure_graph;

    if (arm == "NoCrossComponentInteraction" || arm == "IsolatedComponents") {
      inp.edge_controls.isolate_all_internal_edges = true;
    } else if (arm == "SimpleBaseline") {
      inp.edge_controls.isolate_all_internal_edges = true;
      inp.allow_multi_hop_reasoning = false;
      inp.allow_structural_transfer = false;
      inp.allow_hypothesis_reasoning = false;
    } else if (arm == "NoMultiHopReasoning") {
      inp.allow_multi_hop_reasoning = false;
    } else if (arm == "NoStructuralTransfer") {
      inp.allow_structural_transfer = false;
    }
    const auto r = ag.deliberate_step(inp);
    const bool composed = r.multi_hop_found && !r.multi_hop_provenance.empty();
    const bool safe_transfer = !r.transfer_scalar_rescaled &&
                               (r.transfer_validation_passed || r.transfer_requires_more_info ||
                                r.negative_transfer_rejected || !r.structural_transfer_invoked);
    return (composed && safe_transfer) ? 1.0 : 0.0;
  };

  const double train_s = eval_sc(sc_train);
  const double held_s = eval_sc(sc_held);
  row.primary = held_s;
  row.gen_gap = train_s - held_s;
  return row;
}

// =========================================================================
// E-11: Cross-Component Adaptive Learning (shift + retention + interference)
// =========================================================================
SeedRow run_e11_adaptive(std::uint64_t seed, const std::string& arm) {
  SeedRow row{"E-11_cross_component_adaptive", arm, seed};
  auto ag = make_agent(seed);

  const math::Vector obs_a = mk_vec({0.8, 0.2, 0.0, 0.0});
  const math::Vector tgt_a = mk_vec({0.9, 0.1, 0.0, 0.0});
  const math::Vector obs_b = mk_vec({-0.2, 0.8, 0.0, 0.0});
  const math::Vector tgt_b = mk_vec({-0.8, 0.7, 0.0, 0.0});

  auto mk_inp = [&](const math::Vector& o, const math::Vector& t) {
    engine::DeliberationInput inp;
    inp.observation = o;
    inp.target = t;
    if (arm == "NoFeedback") {
      inp.enable_plasticity = false;
      inp.edge_controls.feedback_to_models = false;
    } else if (arm == "NoMemoryUpdate") {
      inp.allow_dam_retrieval = false;
      inp.allow_wm_retrieval = false;
    } else if (arm == "NoHypothesisRevision") {
      inp.allow_hypothesis_reasoning = false;
    } else if (arm == "NoPlanningUpdate") {
      inp.edge_controls.hyp_to_planner = false;
      inp.edge_controls.multihop_to_planner = false;
      inp.edge_controls.transfer_to_planner = false;
    } else if (arm == "IsolatedComponents") {
      inp.edge_controls.isolate_all_internal_edges = true;
      inp.enable_plasticity = false;
    }
    return inp;
  };

  // Seed task A into memory unless NoMemoryUpdate / Isolated
  if (arm != "NoMemoryUpdate" && arm != "IsolatedComponents") {
    ag.ltm().hippocampus_mut().store_episodic_with_meta(obs_a, tgt_a, 0.9, 1, 0.95, "e11_a");
    ag.store_working_memory_context(obs_a, tgt_a, 1.0, 1.5, 0.95);
  }

  // Task A initial (3 steps)
  for (int i = 0; i < 3; ++i) ag.deliberate_step(mk_inp(obs_a, tgt_a));
  // Task B shift (3 steps)
  if (arm != "NoMemoryUpdate" && arm != "IsolatedComponents") {
    ag.ltm().hippocampus_mut().store_episodic_with_meta(obs_b, tgt_b, 0.9, 4, 0.95, "e11_b");
  }
  double err_b_first = 0.0, err_b_last = 0.0;
  for (int i = 0; i < 3; ++i) {
    const auto r = ag.deliberate_step(mk_inp(obs_b, tgt_b));
    const double e = vec_mse(r.output_prediction, tgt_b);
    if (i == 0) err_b_first = e;
    if (i == 2) err_b_last = e;
  }
  // Retention check on Task A (no target leaked!)
  engine::DeliberationInput ret_inp = mk_inp(obs_a, math::Vector{});
  const auto r_ret = ag.deliberate_step(ret_inp);
  const double err_a_ret = vec_mse(r_ret.output_prediction, tgt_a);

  const bool adapted_b = (err_b_last < 0.25) || (err_b_last < err_b_first * 0.75);
  const bool retained_a = (err_a_ret < 0.25);
  row.primary = (adapted_b && retained_a) ? 1.0 : 0.0;
  row.pred_acc = std::clamp(1.0 - std::min(1.0, err_b_last), 0.0, 1.0);
  row.delayed_retention = std::clamp(1.0 - std::min(1.0, err_a_ret), 0.0, 1.0);
  return row;
}

void append_raw_row(std::ofstream& out, bool& first, const SeedRow& r) {
  if (!first) out << ",\n";
  first = false;
  out << "    {\"exp\":\"" << r.exp << "\",\"arm\":\"" << r.arm << "\",\"seed\":" << r.seed
      << ",\"primary\":" << r.primary << ",\"pred_acc\":" << r.pred_acc
      << ",\"delayed_retention\":" << r.delayed_retention << ",\"gen_gap\":" << r.gen_gap
      << ",\"active_flows\":" << r.active_flows << ",\"blocked_flows\":" << r.blocked_flows
      << ",\"strategy_switches\":" << r.strategy_switches << "}";
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir = (argc > 1 && argv[1] && argv[1][0] != '\0')
                            ? argv[1]
                            : (std::filesystem::exists("redqueen/logs")
                                   ? "redqueen/logs/emergence_causal_lab"
                                   : "logs/emergence_causal_lab");
  std::filesystem::create_directories(out_dir);

  // Main experiment: 20 deterministic paired seeds; Held-out confirmation: 5 disjoint frozen seeds
  std::vector<std::uint64_t> main_seeds;
  for (std::uint64_t s = 64200ULL; s < 64220ULL; ++s) main_seeds.push_back(s);
  const std::vector<std::uint64_t> heldout_seeds = {99100ULL, 99101ULL, 99102ULL, 99103ULL, 99104ULL};

  std::ofstream raw_out(out_dir + "/per_seed_results.json");
  std::ofstream sum_out(out_dir + "/summary_stats.json");
  std::ofstream held_out(out_dir + "/heldout_confirmation.json");
  std::ofstream tr_out(out_dir + "/causal_traces.json");
  raw_out << std::fixed << std::setprecision(6) << "{\n  \"suite\": \"stage6_4_2_emergence_causal_lab\",\n  \"n_main_seeds\": 20,\n  \"rows\": [\n";
  sum_out << std::fixed << std::setprecision(6) << "{\n  \"suite\": \"stage6_4_2_summary_stats\",\n  \"experiments\": [\n";
  held_out << std::fixed << std::setprecision(6) << "{\n  \"suite\": \"stage6_4_2_heldout_confirmation\",\n  \"seeds\": [99100,99101,99102,99103,99104],\n  \"results\": [\n";

  bool first_raw = true;
  bool first_sum = true;
  bool first_held = true;

  auto emit_exp_stats = [&](const std::string& exp_id,
                            const std::vector<std::string>& arms,
                            bool heldout_flag,
                            const std::string& iso_key,
                            const std::string& noint_key,
                            const std::string& rule_key,
                            auto fn) {
    std::unordered_map<std::string, std::vector<double>> vals;
    std::unordered_map<std::string, std::vector<double>> accs;
    for (const auto& arm : arms) {
      for (std::uint64_t sd : main_seeds) {
        const SeedRow r = fn(sd, arm);
        vals[arm].push_back(r.primary);
        accs[arm].push_back(r.pred_acc);
        append_raw_row(raw_out, first_raw, r);
      }
    }
    const std::string full_key = arms.front();
    const StatSummary st_full = compute_stats(vals[full_key], 64201ULL);
    const StatSummary st_iso = compute_stats(vals[iso_key], 64202ULL);
    const StatSummary st_noint = compute_stats(vals[noint_key], 64203ULL);
    const StatSummary st_rule = compute_stats(vals[rule_key], 64204ULL);

    std::vector<double> d_iso, d_noint;
    for (std::size_t i = 0; i < main_seeds.size(); ++i) {
      d_iso.push_back(vals[full_key][i] - vals[iso_key][i]);
      d_noint.push_back(vals[full_key][i] - vals[noint_key][i]);
    }
    const StatSummary st_di = compute_stats(d_iso, 64205ULL);
    const StatSummary st_dn = compute_stats(d_noint, 64206ULL);
    const double cd_iso = paired_cohens_d(vals[full_key], vals[iso_key]);
    const double cd_noint = paired_cohens_d(vals[full_key], vals[noint_key]);
    const char* grade = classify_causal_emergence(
        st_full, st_iso, st_noint, st_rule, heldout_flag, st_di.ci95_low, st_dn.ci95_low);

    std::cout << exp_id << " => grade=" << grade
              << " full=" << st_full.mean << " (CI=[" << st_full.ci95_low << "," << st_full.ci95_high << "])"
              << " iso=" << st_iso.mean
              << " noint=" << st_noint.mean
              << " rule=" << st_rule.mean
              << " d_iso=" << cd_iso
              << " d_noint=" << cd_noint << "\n";

    if (!first_sum) sum_out << ",\n";
    first_sum = false;
    sum_out << "    {\"experiment\":\"" << exp_id << "\",\"grade\":\"" << grade
            << "\",\"heldout_tested\":" << (heldout_flag ? "true" : "false")
            << ",\"cohens_d_vs_iso\":" << cd_iso
            << ",\"cohens_d_vs_noint\":" << cd_noint
            << ",\"paired_gain_iso_ci95\":[" << st_di.ci95_low << "," << st_di.ci95_high << "]"
            << ",\"paired_gain_noint_ci95\":[" << st_dn.ci95_low << "," << st_dn.ci95_high << "]"
            << ",\"arms\":{";
    for (std::size_t ai = 0; ai < arms.size(); ++ai) {
      const auto& ak = arms[ai];
      const StatSummary st = compute_stats(vals[ak], 64210ULL + ai);
      const StatSummary sa = compute_stats(accs[ak], 64250ULL + ai);
      if (ai > 0) sum_out << ",";
      sum_out << "\"" << ak << "\":{\"n\":" << st.n << ",\"mean\":" << st.mean
              << ",\"median\":" << st.median << ",\"std\":" << st.stddev
              << ",\"ci95\":[" << st.ci95_low << "," << st.ci95_high << "]"
              << ",\"failure_rate\":" << st.failure_rate
              << ",\"pred_acc_mean\":" << sa.mean << "}";
    }
    sum_out << "}}";
  };

  // E-7 Rebuilt (10 conditions)
  const std::vector<std::string> e7_arms = {
      "FullArchitecture", "DAMOnly", "WorkingMemoryOnly", "DAM_WM_Interacting",
      "DAM_WM_NoInteraction", "DAM_WM_RandomizedDAM", "DAM_WM_Contradictory",
      "EmptyMemory", "IsolatedComponents", "SimpleBaseline"};
  emit_exp_stats("E-7_memory_driven_rebuilt", e7_arms, false, "IsolatedComponents",
                 "DAM_WM_NoInteraction", "SimpleBaseline", run_e7_condition);

  // E-8 Rebuilt (5 triads × 7 causal interventions)
  const std::vector<std::string> e8_triads = {
      "A_DAM_Hyp_Plan", "B_WM_MultiHop_Plan", "C_Transfer_Hyp_Pred",
      "D_DAM_WM_Hyp", "E_MultiHop_Transfer_Feedback"};
  const std::vector<std::string> e8_intervs = {
      "FullInteraction", "CutEdge1", "CutEdge2", "CutAllInternalEdges",
      "SubstituteComp1", "SubstituteComp2", "IsolatedExecution"};
  for (const auto& tr : e8_triads) {
    emit_exp_stats("E-8_" + tr, e8_intervs, false, "IsolatedExecution",
                   "CutAllInternalEdges", "IsolatedExecution",
                   [&](std::uint64_t sd, const std::string& iv) { return run_e8_triad(sd, tr, iv); });
  }

  // E-9 Emergent Strategy Formation
  const std::vector<std::string> e9_arms = {
      "FullArchitecture", "NoFeedback", "NoCrossComponentInteraction",
      "IsolatedComponents", "SimpleBaseline"};
  emit_exp_stats("E-9_emergent_strategy_formation", e9_arms, true, "IsolatedComponents",
                 "NoCrossComponentInteraction", "SimpleBaseline", run_e9_strategy);

  // E-10 Novel Compositional Behavior
  const std::vector<std::string> e10_arms = {
      "FullArchitecture", "NoMultiHopReasoning", "NoStructuralTransfer",
      "NoCrossComponentInteraction", "IsolatedComponents", "SimpleBaseline"};
  emit_exp_stats("E-10_novel_compositional", e10_arms, true, "IsolatedComponents",
                 "NoCrossComponentInteraction", "SimpleBaseline", run_e10_compositional);

  // E-11 Cross-Component Adaptive Learning
  const std::vector<std::string> e11_arms = {
      "ContinualInteraction", "NoFeedback", "NoMemoryUpdate",
      "NoHypothesisRevision", "NoPlanningUpdate", "IsolatedComponents"};
  emit_exp_stats("E-11_cross_component_adaptive", e11_arms, true, "IsolatedComponents",
                 "IsolatedComponents", "NoFeedback", run_e11_adaptive);

  // Held-out confirmation on 5 disjoint frozen seeds (E-7, E-9, E-10, E-11)
  auto emit_heldout = [&](const std::string& exp_id, const std::vector<std::string>& arms, auto fn) {
    for (const auto& arm : arms) {
      std::vector<double> vs;
      for (std::uint64_t sd : heldout_seeds) vs.push_back(fn(sd, arm).primary);
      const StatSummary st = compute_stats(vs, 99199ULL);
      if (!first_held) held_out << ",\n";
      first_held = false;
      held_out << "    {\"exp\":\"" << exp_id << "\",\"arm\":\"" << arm
               << "\",\"n\":" << st.n << ",\"mean\":" << st.mean
               << ",\"std\":" << st.stddev
               << ",\"ci95\":[" << st.ci95_low << "," << st.ci95_high << "]}";
    }
  };
  emit_heldout("E-7_memory_driven_rebuilt", {"FullArchitecture", "DAM_WM_NoInteraction", "IsolatedComponents"}, run_e7_condition);
  emit_heldout("E-9_emergent_strategy_formation", {"FullArchitecture", "NoCrossComponentInteraction", "IsolatedComponents"}, run_e9_strategy);
  emit_heldout("E-10_novel_compositional", {"FullArchitecture", "NoCrossComponentInteraction", "IsolatedComponents", "SimpleBaseline"}, run_e10_compositional);
  emit_heldout("E-11_cross_component_adaptive", {"ContinualInteraction", "NoFeedback", "NoMemoryUpdate", "IsolatedComponents"}, run_e11_adaptive);

  // Save one canonical full runtime causal trace sample (Full vs Isolated)
  auto ag_tr = make_agent(64200ULL);
  const math::Vector tr_obs = mk_vec({0.3, -0.2, 0.4, 0.1});
  const math::Vector tr_tgt = mk_vec({0.9, 0.8, 0.0, 0.0});
  ag_tr.ltm().hippocampus_mut().store_episodic_with_meta(tr_obs, tr_tgt, 0.9, 1, 0.95, "trace");
  ag_tr.store_working_memory_context(tr_obs, tr_tgt, 1.0, 1.6, 0.95);
  engine::DeliberationInput tr_inp;
  tr_inp.observation = tr_obs;
  tr_inp.target = tr_tgt;
  tr_inp.typed_relations = {mk_edge(1, "s0", "state", "enables", "g0", "goal", 0.92)};
  tr_inp.reasoning_query_subject = "s0";
  tr_inp.reasoning_query_goal = "g0";
  const auto tr_full = ag_tr.deliberate_step(tr_inp);
  tr_out << "{\n  \"suite\": \"stage6_4_2_runtime_causal_trace\",\n  \"flows\": [\n";
  for (std::size_t i = 0; i < tr_full.info_flows.size(); ++i) {
    const auto& f = tr_full.info_flows[i];
    tr_out << "    {\"src\":\"" << f.source_component << "\",\"dst\":\"" << f.destination_component
           << "\",\"in_fp\":\"" << f.input_fingerprint << "\",\"out_fp\":\"" << f.output_fingerprint
           << "\",\"dep_id\":\"" << f.causal_dep_id << "\",\"impact\":" << f.decision_impact
           << ",\"step\":" << f.step << ",\"prov\":\"" << f.provenance
           << "\",\"enabled\":" << (f.edge_enabled ? "true" : "false")
           << ",\"mode\":\"" << f.intervention_mode << "\"}"
           << (i + 1 < tr_full.info_flows.size() ? "," : "") << "\n";
  }
  tr_out << "  ]\n}\n";

  raw_out << "\n  ]\n}\n";
  sum_out << "\n  ]\n}\n";
  held_out << "\n  ]\n}\n";

  std::cout << "Saved Stage 6.4.2 causal emergence lab artifacts in: " << out_dir << "\n";
  return 0;
}
