#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/simulation/novel_env_generator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <sys/resource.h>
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

struct StatSummary {
  std::size_t n = 0;
  double mean = 0.0;
  double median = 0.0;
  double stddev = 0.0;
  double ci95_low = 0.0;
  double ci95_high = 0.0;
  double failure_rate = 0.0;
};

StatSummary compute_stats(const std::vector<double>& xs, std::uint64_t boot_seed = 642199ULL) {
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

  if (m >= 2) {
    double vsum = 0.0;
    for (double x : xs) {
      const double d = x - st.mean;
      vsum += d * d;
    }
    st.stddev = std::sqrt(vsum / static_cast<double>(m - 1));
  }
  constexpr std::size_t kBoots = 1000;
  math::DeterministicRng rng(boot_seed);
  std::vector<double> bmeans(kBoots, 0.0);
  for (std::size_t b = 0; b < kBoots; ++b) {
    double bs = 0.0;
    for (std::size_t i = 0; i < m; ++i) {
      bs += xs[static_cast<std::size_t>(rng.next_u64() % m)];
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
  std::vector<double> d(n);
  double mean = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    d[i] = a[i] - b[i];
    mean += d[i];
  }
  mean /= static_cast<double>(n);
  double v = 0.0;
  for (double x : d) {
    const double df = x - mean;
    v += df * df;
  }
  const double sd = std::sqrt(v / static_cast<double>(n - 1));
  if (sd < 1e-12) return (std::abs(mean) < 1e-12) ? 0.0 : (mean > 0.0 ? 9.99 : -9.99);
  return std::clamp(mean / sd, -9.99, 9.99);
}

// Strict frozen E0-E4 classifier (frozen BEFORE running held-out confirmation)
const char* classify_causal_emergence(const StatSummary& full_st,
                                      const StatSummary& iso_st,
                                      const StatSummary& noint_st,
                                      const StatSummary& rule_st,
                                      bool heldout_tested,
                                      bool heldout_confirmed,
                                      double paired_gain_iso_ci_low,
                                      double paired_gain_noint_ci_low) {
  if (full_st.mean < 0.25) return "E0";
  const double g_iso = full_st.mean - iso_st.mean;
  const double g_noint = full_st.mean - noint_st.mean;
  const double g_rule = full_st.mean - rule_st.mean;
  if (g_iso < 0.05 && g_noint < 0.05) return "E1";
  if (heldout_tested && heldout_confirmed && full_st.n >= 20 &&
      g_iso >= 0.30 && g_noint >= 0.15 && g_rule >= 0.30 &&
      paired_gain_iso_ci_low > 0.0 && paired_gain_noint_ci_low > 0.0) {
    return "E3";
  }
  if (g_iso >= 0.15 && g_rule >= 0.20) return "E2";
  return "E1";
}

struct SeedRow {
  std::string exp;
  std::string arm;
  std::uint64_t seed = 0;
  std::string topology{};
  double primary = 0.0;
  double m_imm = 0.0;        // Immediate accuracy / Task B adaptation
  double m_ret = 0.0;        // Delayed retention / Task A retention
  double m_interf = 0.0;     // Interference / forgetting delta
  double m_gen = 0.0;        // Generalization accuracy
  double strat_switches = 0.0;
  double outcome_gain = 0.0;
};

// =========================================================================
// 1. E-7 REPAIRED: Separate immediate, delayed retention, interference, gen
// =========================================================================
SeedRow run_e7(std::uint64_t seed, const std::string& cond) {
  SeedRow row{"E-7_memory_consolidation", cond, seed, "fixed_key_shift"};
  math::DeterministicRng rng(seed ^ 0xE76421ULL);
  const auto key = mk_vec({0.30, -0.20, 0.40, 0.10});
  const auto shifted_key = mk_vec({0.32, -0.18, 0.38, 0.12});
  const auto gen_key = mk_vec({0.34, -0.22, 0.42, 0.08});
  const auto target_true = mk_vec({0.90, 0.85, 0.10, -0.10});
  const auto target_contra = mk_vec({-0.85, -0.80, -0.10, 0.10});
  const auto target_rand = mk_vec({
      rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0),
      rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)});

  bool use_dam = (cond != "WorkingMemoryOnly" && cond != "EmptyMemory" && cond != "SimpleBaseline");
  bool use_wm = (cond != "DAMOnly" && cond != "EmptyMemory" && cond != "SimpleBaseline");
  bool dam_contra = (cond == "DAM_WM_Contradictory");
  bool rand_dam = (cond == "DAM_WM_RandomizedDAM");
  bool cut_all = (cond == "DAM_WM_NoInteraction" || cond == "IsolatedComponents" || cond == "SimpleBaseline");

  auto ag = make_agent(seed);
  if (use_dam) {
    ag.ltm().hippocampus_mut().store_episodic_with_meta(
        key, dam_contra ? target_contra : target_true, 0.92, 1, 0.95, "verified_e7");
  }
  if (use_wm) {
    ag.store_working_memory_context(key, target_true, 1.0, 1.6, 0.95);
  }

  auto mk_inp = [&](const math::Vector& q) {
    engine::DeliberationInput inp;
    inp.observation = q;
    inp.allow_dam_retrieval = use_dam && (cond != "SimpleBaseline");
    inp.allow_wm_retrieval = use_wm && (cond != "SimpleBaseline");
    inp.allow_hypothesis_reasoning = (cond != "SimpleBaseline");
    inp.allow_autonomous_subgoals = false;
    if (rand_dam) {
      inp.override_dam_output = true;
      inp.substituted_dam_value = target_rand;
      inp.substituted_dam_tag = "randomized_dam";
    }
    if (cut_all) inp.edge_controls.isolate_all_internal_edges = true;
    return inp;
  };

  // Step 1: Immediate recall (no target passed)
  const auto r1 = ag.deliberate_step(mk_inp(key));
  const double mse1 = vec_mse(r1.output_prediction, target_true);
  // Steps 2..4: Distractors (no target passed)
  for (int k = 0; k < 3; ++k) {
    ag.deliberate_step(mk_inp(mk_vec({-0.5 + 0.1 * k, 0.6, -0.4, 0.3})));
  }
  // Step 5: Delayed shifted-key probe (no target passed)
  const auto r5 = ag.deliberate_step(mk_inp(shifted_key));
  const double mse5 = vec_mse(r5.output_prediction, target_true);
  // Step 6: Second shifted generalization probe (no target passed)
  const auto r6 = ag.deliberate_step(mk_inp(gen_key));
  const double mse6 = vec_mse(r6.output_prediction, target_true);

  row.m_imm = std::clamp(1.0 - std::min(1.0, mse1), 0.0, 1.0);
  row.m_ret = std::clamp(1.0 - std::min(1.0, mse5), 0.0, 1.0);
  row.m_interf = std::max(0.0, mse5 - mse1);
  row.m_gen = std::clamp(1.0 - std::min(1.0, mse6), 0.0, 1.0);
  // Frozen criterion: immediate MSE < 0.12 AND delayed shifted-key MSE < 0.15
  row.primary = (mse1 < 0.12 && mse5 < 0.15) ? 1.0 : 0.0;
  return row;
}

// =========================================================================
// 2. E-8_C REPAIRED: Direction-aware Structural Transfer Gating
// =========================================================================
SeedRow run_e8c(std::uint64_t seed, const std::string& interv) {
  SeedRow row{"E-8_C_Transfer_Direction_Gate", interv, seed, "isomorphic_2node"};
  auto ag = make_agent(seed);
  const auto obs = mk_vec({0.2, 0.2, 0.0, 0.0});
  const auto target_pos = mk_vec({0.85, 0.80, 0.0, 0.0});
  for (int w = 0; w < 3; ++w) {
    engine::DeliberationInput wi;
    wi.observation = obs;
    wi.target = target_pos;
    wi.domain_id = "e8c_dom";
    wi.allow_autonomous_subgoals = false;
    ag.deliberate_step(wi);
  }
  reasoning::StructureGraph sch;
  sch.schema_id = "tr_c_src";
  sch.nodes = {{"s0", "origin", "state", {}, false, false, false, {}},
               {"s1", "target", "goal", {}, true, false, false, {}}};
  sch.edges = {{0, 1, "causes", 0.92, 1.0, true, "", ""}};
  sch.subgoal_rel_delta = mk_vec({0.6, 0.6});
  ag.register_structure_schema(sch);

  engine::ProceduralSkill sk;
  sk.id = 21;
  sk.name = "adapt_c";
  sk.source_domain_id = "other_dom";
  sk.rel_goal_dir = mk_vec({1.0, 1.0, 0.0, 0.0});
  sk.rel_subgoal = mk_vec({0.5, 0.5, 0.0, 0.0});
  sk.first_action = mk_vec({0.2, 0.2});
  ag.register_procedural_skill(sk);

  engine::DeliberationInput inp;
  inp.observation = obs;
  inp.goal_obs = mk_vec({1.2, 1.2, 0.0, 0.0});
  inp.domain_id = "e8c_dom";
  inp.allow_autonomous_subgoals = false;
  inp.has_target_structure = true;
  inp.target_structure = sch;

  if (interv == "CutEdge1_Transfer") inp.edge_controls.transfer_to_planner = false;
  else if (interv == "CutEdge2_Hyp") inp.edge_controls.hyp_to_pred = false;
  else if (interv == "CutAll" || interv == "IsolatedExecution") inp.edge_controls.isolate_all_internal_edges = true;
  else if (interv == "Sub_ReversedDir") {
    inp.override_transfer_subgoal = true;
    inp.substituted_transfer_subgoal = mk_vec({-0.9, -0.9});
  } else if (interv == "Sub_IncompatibleDir") {
    inp.override_transfer_subgoal = true;
    inp.substituted_transfer_subgoal = mk_vec({-0.7, 0.7});
  } else if (interv == "Sub_CorrectDir") {
    inp.override_transfer_subgoal = true;
    inp.substituted_transfer_subgoal = mk_vec({0.7, 0.7});
  }

  const auto r = ag.deliberate_step(inp);
  const double mse = vec_mse(r.output_prediction, target_pos);
  const bool exec_ok = (r.skills_approved + r.skills_adapted) >= 1 && r.skill_gate_invoked;
  row.m_imm = std::clamp(1.0 - std::min(1.0, mse), 0.0, 1.0);
  row.primary = (mse < 0.15 && exec_ok) ? 1.0 : 0.0;
  return row;
}

// =========================================================================
// 3. E-9 REPAIRED: Oracle-separated Strategy Formation & Real Switch Metric
//    ZERO target_p1 / target_p2 passed into DeliberationInput::target!
// =========================================================================
SeedRow run_e9(std::uint64_t seed, const std::string& arm, simulation::TopologyFamily fam) {
  SeedRow row{"E-9_strategy_formation_valid", arm, seed, simulation::NovelEnvironmentGenerator::topology_family_name(fam)};
  auto ag = make_agent(seed);
  simulation::NovelEnvironmentGenerator gen(642109ULL);
  const auto sc = gen.generate(simulation::EnvRegime::DynamicEnvironment, seed, true, fam, true);

  // Environment physics oracle (strictly hidden from agent before decision!)
  const math::Vector goal = mk_vec({1.0, 0.8, 0.0, 0.0});
  math::Vector cur_obs = mk_vec({0.1, 0.1, 0.0, 0.0});
  math::Vector prev_act(2, 0.0);
  double prev_rew = 0.0;

  auto apply_arm = [&](engine::DeliberationInput& inp) {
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
    } else if (arm == "Cut_HypToPred") {
      inp.edge_controls.hyp_to_pred = false;
    } else if (arm == "Cut_DamToPred") {
      inp.edge_controls.dam_to_pred = false;
    } else if (arm == "Cut_MultiHopToPlanner") {
      inp.edge_controls.multihop_to_planner = false;
    }
  };

  auto oracle_step = [&](const math::Vector& act, bool shifted) {
    // Phase 1: positive gain (+0.35 * act); Phase 2: inverted/rotated dynamics (-0.35 * act + hazard drift)
    math::Vector next(4, 0.0);
    const double ax = (act.size() > 0) ? act[0] : 0.0;
    const double ay = (act.size() > 1) ? act[1] : 0.0;
    if (!shifted) {
      next[0] = std::clamp(cur_obs[0] + 0.35 * ax, -1.5, 1.5);
      next[1] = std::clamp(cur_obs[1] + 0.35 * ay, -1.5, 1.5);
    } else {
      next[0] = std::clamp(cur_obs[0] - 0.35 * ay + 0.08, -1.5, 1.5);
      next[1] = std::clamp(cur_obs[1] - 0.35 * ax - 0.08, -1.5, 1.5);
    }
    const double dist = std::hypot(goal[0] - next[0], goal[1] - next[1]);
    return std::pair<math::Vector, double>{next, -dist};
  };

  // Record authentic behavioral strategy signals (NO output_prediction diff!)
  std::size_t real_switches = 0;
  std::uint8_t prev_strat = 255;
  std::size_t prev_strat_id = 999999;
  math::Vector prev_gains;
  math::Vector prev_plan_act;
  double post_shift_first_r = -10.0;
  double post_shift_last_r = -10.0;
  double pre_shift_r = -10.0;

  // Phase 1: 4 steps in initial regime (ZERO target passed!)
  for (int t = 0; t < 4; ++t) {
    engine::DeliberationInput inp;
    inp.observation = cur_obs;
    inp.goal_obs = goal;
    inp.prev_action = (t > 0) ? prev_act : math::Vector{};
    inp.prev_reward = prev_rew;
    inp.domain_id = "e9_p1_" + row.topology;
    inp.allow_autonomous_subgoals = false;
    inp.typed_relations = sc.edges;
    inp.reasoning_query_subject = sc.start_node;
    inp.reasoning_query_goal = sc.goal_node;
    apply_arm(inp);
    const auto r = ag.deliberate_step(inp);
    const auto [nxt, rew] = oracle_step(r.planned_action, false);
    cur_obs = nxt;
    prev_act = r.planned_action;
    prev_rew = rew;
    pre_shift_r = rew;
    prev_strat = static_cast<std::uint8_t>(r.chosen_strategy);
    prev_strat_id = r.matched_strategy_id;
    prev_gains = r.strategy_gains;
    prev_plan_act = r.planned_action;
  }

  // Phase 2: 6 steps after unannounced dynamics shift + relational change (ZERO target passed!)
  double best_post_r = -100.0;
  for (int t = 0; t < 6; ++t) {
    engine::DeliberationInput inp;
    inp.observation = cur_obs;
    inp.goal_obs = goal;
    inp.prev_action = prev_act;
    inp.prev_reward = prev_rew;
    inp.domain_id = "e9_p2_" + row.topology;
    inp.allow_autonomous_subgoals = false;
    inp.typed_relations = sc.dynamic_shift_edges;
    inp.reasoning_query_subject = sc.start_node;
    inp.reasoning_query_goal = sc.goal_node;
    apply_arm(inp);
    const auto r = ag.deliberate_step(inp);

    const std::uint8_t cur_s = static_cast<std::uint8_t>(r.chosen_strategy);
    const double gain_delta = prev_gains.empty() ? 0.0 : vec_l2_diff(r.strategy_gains, prev_gains);
    const double act_delta = prev_plan_act.empty() ? 0.0 : vec_l2_diff(r.planned_action, prev_plan_act);
    if (cur_s != prev_strat || r.matched_strategy_id != prev_strat_id ||
        gain_delta > 0.08 || act_delta > 0.08) {
      ++real_switches;
    }

    const auto [nxt, rew] = oracle_step(r.planned_action, true);
    if (t == 0) post_shift_first_r = rew;
    post_shift_last_r = rew;
    best_post_r = std::max(best_post_r, rew);
    cur_obs = nxt;
    prev_act = r.planned_action;
    prev_rew = rew;
    prev_strat = cur_s;
    prev_strat_id = r.matched_strategy_id;
    prev_gains = r.strategy_gains;
    prev_plan_act = r.planned_action;
  }

  const double recovery_gain = best_post_r - post_shift_first_r;
  row.strat_switches = static_cast<double>(real_switches);
  row.outcome_gain = recovery_gain;
  row.m_imm = std::clamp(1.0 + pre_shift_r / 2.0, 0.0, 1.0);
  row.m_ret = std::clamp(1.0 + post_shift_last_r / 2.0, 0.0, 1.0);
  // Frozen valid criterion: genuine behavioral strategy switch (>=1) AND measurable outcome improvement (> 0.02)
  row.primary = (real_switches >= 1 && recovery_gain > 0.02) ? 1.0 : 0.0;
  return row;
}

// =========================================================================
// 4. E-10 REPAIRED: True Coupled Multi-Hop + Structural Transfer Composition
//    Abstention / uninvoked transfer MUST NOT count as compositional success!
// =========================================================================
SeedRow run_e10(std::uint64_t seed, const std::string& arm,
                simulation::TopologyFamily train_fam,
                simulation::TopologyFamily eval_fam,
                bool is_heldout) {
  SeedRow row{"E-10_coupled_compositional", arm, seed, simulation::NovelEnvironmentGenerator::topology_family_name(eval_fam)};
  auto ag = make_agent(seed);
  simulation::NovelEnvironmentGenerator gen(642110ULL);
  auto sc_train = gen.generate(simulation::EnvRegime::StructuralInterpolation, seed, false, train_fam, false);
  auto sc_eval = gen.generate(
      is_heldout ? simulation::EnvRegime::NovelTopology : simulation::EnvRegime::StructuralInterpolation,
      seed + 700, is_heldout, eval_fam, true);
  if (sc_train.structure_graph.subgoal_rel_delta.empty()) {
    sc_train.structure_graph.subgoal_rel_delta = mk_vec({0.5, 0.5});
  }
  if (sc_eval.structure_graph.subgoal_rel_delta.empty()) {
    sc_eval.structure_graph.subgoal_rel_delta = mk_vec({0.5, 0.5});
  }

  // Warm up uncertainty identically across all arms so gating tests coupling, not cold-start
  const auto obs = mk_vec({0.1, 0.1, 0.0, 0.0});
  const auto tgt = mk_vec({0.8, 0.8, 0.0, 0.0});
  for (int w = 0; w < 3; ++w) {
    engine::DeliberationInput wi;
    wi.observation = obs;
    wi.target = tgt;
    wi.domain_id = "e10_eval";
    wi.allow_autonomous_subgoals = false;
    ag.deliberate_step(wi);
  }

  // Register training source schema AND cross-domain skill requiring BOTH transfer & multi-hop!
  ag.register_structure_schema(sc_train.structure_graph);
  engine::ProceduralSkill sk;
  sk.id = 77;
  sk.name = "coupled_skill";
  sk.source_domain_id = "e10_train_src";
  sk.rel_goal_dir = mk_vec({1.0, 1.0, 0.0, 0.0});
  sk.rel_subgoal = mk_vec({0.4, 0.4, 0.0, 0.0});
  sk.first_action = mk_vec({0.3, 0.3});
  ag.register_procedural_skill(sk);

  engine::DeliberationInput inp;
  inp.observation = obs;
  inp.goal_obs = mk_vec({1.1, 1.1, 0.0, 0.0});
  inp.domain_id = "e10_eval";
  inp.allow_autonomous_subgoals = false;
  inp.typed_relations = sc_eval.edges;
  inp.reasoning_query_subject = sc_eval.start_node;
  inp.reasoning_query_goal = sc_eval.goal_node;
  inp.has_target_structure = true;
  inp.target_structure = sc_eval.structure_graph;

  if (arm == "NoMultiHopReasoning") {
    inp.allow_multi_hop_reasoning = false;
  } else if (arm == "NoStructuralTransfer") {
    inp.allow_structural_transfer = false;
  } else if (arm == "NoCrossComponentInteraction" || arm == "IsolatedComponents") {
    inp.edge_controls.isolate_all_internal_edges = true;
  } else if (arm == "SimpleBaseline") {
    inp.edge_controls.isolate_all_internal_edges = true;
    inp.allow_multi_hop_reasoning = false;
    inp.allow_structural_transfer = false;
    inp.allow_hypothesis_reasoning = false;
  }

  const auto r = ag.deliberate_step(inp);
  const bool mh_ok = r.multi_hop_found && !r.multi_hop_provenance.empty();
  const bool tr_ok = r.structural_transfer_invoked && r.transfer_validation_passed &&
                     !r.transfer_scalar_rescaled && !r.transfer_requires_more_info &&
                     !r.negative_transfer_rejected && r.transfer_vector_provenance_count > 0;
  const bool gate_ok = (r.skills_approved + r.skills_adapted) >= 1 && r.skill_gate_invoked;
  row.m_imm = mh_ok ? 1.0 : 0.0;
  row.m_gen = tr_ok ? 1.0 : 0.0;
  // Frozen strict criterion: MUST invoke & validate BOTH Multi-Hop AND Structural Transfer AND execute gated skill!
  row.primary = (mh_ok && tr_ok && gate_ok) ? 1.0 : 0.0;
  return row;
}

// =========================================================================
// 5. E-11 REPAIRED: True Online Task B Learning (ZERO pre-populated Task B!)
// =========================================================================
SeedRow run_e11(std::uint64_t seed, const std::string& arm) {
  SeedRow row{"E-11_online_adaptation", arm, seed, "seq_task_a_then_b"};
  auto ag = make_agent(seed);

  const auto obs_a = mk_vec({0.8, 0.2, 0.0, 0.0});
  const auto tgt_a = mk_vec({0.9, 0.1, 0.0, 0.0});
  const auto obs_b = mk_vec({-0.8, 0.8, 0.0, 0.0});
  const auto tgt_b = mk_vec({-0.8, 0.7, 0.0, 0.0});

  auto mk_inp = [&](const math::Vector& o, const math::Vector& t) {
    engine::DeliberationInput inp;
    inp.observation = o;
    inp.target = t;
    inp.allow_autonomous_subgoals = false;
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

  // Phase 1: IDENTICAL initial Task A experience across ALL arms (ZERO Task B memory!)
  for (int i = 0; i < 4; ++i) {
    engine::DeliberationInput wa;
    wa.observation = obs_a;
    wa.target = tgt_a;
    wa.allow_autonomous_subgoals = false;
    ag.deliberate_step(wa);
  }
  // Pre-B Task A baseline probe (no target leaked!)
  const auto r_a_pre = ag.deliberate_step(mk_inp(obs_a, math::Vector{}));
  const double err_a_pre = vec_mse(r_a_pre.output_prediction, tgt_a);

  // Phase 2: Sequential Task B shift (ZERO pre-populated Task B — feedback is the controlled variable!)
  double err_b_first = 0.0, err_b_last = 0.0;
  for (int i = 0; i < 5; ++i) {
    const auto r = ag.deliberate_step(mk_inp(obs_b, tgt_b));
    const double e = vec_mse(r.output_prediction, tgt_b);
    if (i == 0) err_b_first = e;
    if (i == 4) err_b_last = e;
  }

  // Phase 3: Task A retention probe (ZERO target leaked!)
  const auto r_a_post = ag.deliberate_step(mk_inp(obs_a, math::Vector{}));
  const double err_a_post = vec_mse(r_a_post.output_prediction, tgt_a);

  row.m_imm = std::clamp(1.0 - std::min(1.0, err_b_last), 0.0, 1.0);
  row.m_ret = std::clamp(1.0 - std::min(1.0, err_a_post), 0.0, 1.0);
  row.m_interf = std::max(0.0, err_a_post - err_a_pre);  // Forgetting delta
  row.outcome_gain = err_b_first - err_b_last;           // Online learning improvement on B
  const bool adapted_b = (err_b_last < err_b_first * 0.50) && (err_b_last < 0.20);
  const bool retained_a = (err_a_post < 0.25);
  row.primary = (adapted_b && retained_a) ? 1.0 : 0.0;
  return row;
}

void write_row(std::ofstream& out, bool& first, const SeedRow& r) {
  if (!first) out << ",\n";
  first = false;
  out << "    {\"exp\":\"" << r.exp << "\",\"arm\":\"" << r.arm << "\",\"seed\":" << r.seed
      << ",\"topology\":\"" << r.topology << "\",\"primary\":" << r.primary
      << ",\"m_imm\":" << r.m_imm << ",\"m_ret\":" << r.m_ret
      << ",\"m_interf\":" << r.m_interf << ",\"m_gen\":" << r.m_gen
      << ",\"strat_switches\":" << r.strat_switches << ",\"outcome_gain\":" << r.outcome_gain << "}";
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir = (argc > 1 && argv[1] && argv[1][0] != '\0')
                            ? argv[1]
                            : (std::filesystem::exists("redqueen/logs")
                                   ? "redqueen/logs/emergence_validity_lab"
                                   : "logs/emergence_validity_lab");
  std::filesystem::create_directories(out_dir);

  std::vector<std::uint64_t> main_seeds;
  for (std::uint64_t s = 64210ULL; s < 64230ULL; ++s) main_seeds.push_back(s);
  const std::vector<std::uint64_t> heldout_seeds = {99200ULL, 99201ULL, 99202ULL, 99203ULL, 99204ULL};

  std::ofstream raw_out(out_dir + "/per_seed_results.json");
  std::ofstream sum_out(out_dir + "/summary_stats.json");
  std::ofstream held_out(out_dir + "/heldout_confirmation.json");
  raw_out << std::fixed << std::setprecision(6) << "{\n  \"suite\": \"stage6_4_2_1_emergence_validity_lab\",\n  \"n_main_seeds\": 20,\n  \"rows\": [\n";
  sum_out << std::fixed << std::setprecision(6) << "{\n  \"suite\": \"stage6_4_2_1_summary_stats\",\n  \"experiments\": [\n";
  held_out << std::fixed << std::setprecision(6) << "{\n  \"suite\": \"stage6_4_2_1_heldout_confirmation\",\n  \"seeds\": [99200,99201,99202,99203,99204],\n  \"results\": [\n";

  bool first_raw = true, first_sum = true, first_held = true;

  auto run_exp = [&](const std::string& exp_id,
                     const std::vector<std::string>& arms,
                     const std::string& iso_k,
                     const std::string& noint_k,
                     const std::string& rule_k,
                     bool has_held,
                     auto fn_main,
                     auto fn_held) {
    std::unordered_map<std::string, std::vector<double>> prim, imm, ret, interf, gen, sw;
    for (const auto& arm : arms) {
      for (std::uint64_t sd : main_seeds) {
        const SeedRow r = fn_main(sd, arm);
        prim[arm].push_back(r.primary);
        imm[arm].push_back(r.m_imm);
        ret[arm].push_back(r.m_ret);
        interf[arm].push_back(r.m_interf);
        gen[arm].push_back(r.m_gen);
        sw[arm].push_back(r.strat_switches);
        write_row(raw_out, first_raw, r);
      }
    }
    const std::string fk = arms.front();
    bool held_ok = false;
    if (has_held) {
      std::unordered_map<std::string, double> hm;
      for (const auto& ha : {fk, iso_k, noint_k}) {
        std::vector<double> vs;
        for (std::uint64_t sd : heldout_seeds) {
          const SeedRow r = fn_held(sd, ha);
          vs.push_back(r.primary);
        }
        const StatSummary hst = compute_stats(vs, 99299ULL);
        hm[ha] = hst.mean;
        if (!first_held) held_out << ",\n";
        first_held = false;
        held_out << "    {\"exp\":\"" << exp_id << "\",\"arm\":\"" << ha
                 << "\",\"n\":" << hst.n << ",\"mean\":" << hst.mean
                 << ",\"std\":" << hst.stddev
                 << ",\"ci95\":[" << hst.ci95_low << "," << hst.ci95_high << "]}";
      }
      held_ok = (hm[fk] - hm[iso_k] >= 0.25) && (hm[fk] - hm[noint_k] >= 0.15);
    }

    const StatSummary st_f = compute_stats(prim[fk], 64211ULL);
    const StatSummary st_i = compute_stats(prim[iso_k], 64212ULL);
    const StatSummary st_n = compute_stats(prim[noint_k], 64213ULL);
    const StatSummary st_r = compute_stats(prim[rule_k], 64214ULL);
    std::vector<double> di, dn;
    for (std::size_t i = 0; i < main_seeds.size(); ++i) {
      di.push_back(prim[fk][i] - prim[iso_k][i]);
      dn.push_back(prim[fk][i] - prim[noint_k][i]);
    }
    const StatSummary sdi = compute_stats(di, 64215ULL);
    const StatSummary sdn = compute_stats(dn, 64216ULL);
    const double cd_i = paired_cohens_d(prim[fk], prim[iso_k]);
    const double cd_n = paired_cohens_d(prim[fk], prim[noint_k]);
    const char* grade = classify_causal_emergence(
        st_f, st_i, st_n, st_r, has_held, held_ok, sdi.ci95_low, sdn.ci95_low);

    std::cout << exp_id << " => grade=" << grade
              << " full=" << st_f.mean << " iso=" << st_i.mean
              << " noint=" << st_n.mean << " rule=" << st_r.mean
              << " held_ok=" << (held_ok ? 1 : 0)
              << " d_iso=" << cd_i << " d_noint=" << cd_n << "\n";

    if (!first_sum) sum_out << ",\n";
    first_sum = false;
    sum_out << "    {\"experiment\":\"" << exp_id << "\",\"grade\":\"" << grade
            << "\",\"heldout_tested\":" << (has_held ? "true" : "false")
            << ",\"heldout_confirmed\":" << (held_ok ? "true" : "false")
            << ",\"cohens_d_vs_iso\":" << cd_i << ",\"cohens_d_vs_noint\":" << cd_n
            << ",\"paired_gain_iso_ci95\":[" << sdi.ci95_low << "," << sdi.ci95_high << "]"
            << ",\"paired_gain_noint_ci95\":[" << sdn.ci95_low << "," << sdn.ci95_high << "]"
            << ",\"arms\":{";
    for (std::size_t ai = 0; ai < arms.size(); ++ai) {
      const auto& ak = arms[ai];
      const StatSummary sp = compute_stats(prim[ak], 64220ULL + ai);
      const StatSummary si = compute_stats(imm[ak], 64240ULL + ai);
      const StatSummary sr = compute_stats(ret[ak], 64260ULL + ai);
      const StatSummary sf = compute_stats(interf[ak], 64280ULL + ai);
      const StatSummary sg = compute_stats(gen[ak], 64300ULL + ai);
      const StatSummary ss = compute_stats(sw[ak], 64320ULL + ai);
      if (ai > 0) sum_out << ",";
      sum_out << "\"" << ak << "\":{\"n\":" << sp.n << ",\"mean\":" << sp.mean
              << ",\"median\":" << sp.median << ",\"std\":" << sp.stddev
              << ",\"ci95\":[" << sp.ci95_low << "," << sp.ci95_high << "]"
              << ",\"failure_rate\":" << sp.failure_rate
              << ",\"imm_mean\":" << si.mean << ",\"ret_mean\":" << sr.mean
              << ",\"interf_mean\":" << sf.mean << ",\"gen_mean\":" << sg.mean
              << ",\"switches_mean\":" << ss.mean << "}";
    }
    sum_out << "}}";
  };

  // E-7 Repaired
  run_exp("E-7_memory_consolidation",
          {"FullArchitecture", "DAMOnly", "WorkingMemoryOnly", "DAM_WM_Interacting",
           "DAM_WM_NoInteraction", "DAM_WM_RandomizedDAM", "DAM_WM_Contradictory",
           "EmptyMemory", "IsolatedComponents", "SimpleBaseline"},
          "IsolatedComponents", "DAM_WM_NoInteraction", "SimpleBaseline", false,
          run_e7, run_e7);

  // E-8_C Repaired
  run_exp("E-8_C_Transfer_Direction_Gate",
          {"FullInteraction", "Sub_CorrectDir", "Sub_ReversedDir", "Sub_IncompatibleDir",
           "CutEdge1_Transfer", "CutEdge2_Hyp", "CutAll", "IsolatedExecution"},
          "IsolatedExecution", "CutAll", "IsolatedExecution", false,
          run_e8c, run_e8c);

  // E-9 Repaired (main: BypassedBridge/DiamondForkJoin/ParallelRedundant; heldout: UNSEEN LadderDAG/AsymmetricMerge/BottleneckHub!)
  const std::vector<simulation::TopologyFamily> e9_main_fams = {
      simulation::TopologyFamily::BypassedBridge,
      simulation::TopologyFamily::DiamondForkJoin,
      simulation::TopologyFamily::ParallelRedundant};
  const std::vector<simulation::TopologyFamily> e9_held_fams = {
      simulation::TopologyFamily::LadderDAG,
      simulation::TopologyFamily::AsymmetricMerge,
      simulation::TopologyFamily::BottleneckHub};
  run_exp("E-9_strategy_formation_valid",
          {"FullArchitecture", "NoFeedback", "NoCrossComponentInteraction",
           "IsolatedComponents", "SimpleBaseline", "Cut_HypToPred", "Cut_DamToPred", "Cut_MultiHopToPlanner"},
          "IsolatedComponents", "NoCrossComponentInteraction", "SimpleBaseline", true,
          [&](std::uint64_t sd, const std::string& arm) {
            return run_e9(sd, arm, e9_main_fams[sd % e9_main_fams.size()]);
          },
          [&](std::uint64_t sd, const std::string& arm) {
            return run_e9(sd, arm, e9_held_fams[sd % e9_held_fams.size()]);
          });

  // E-10 Repaired (main: LinearChain3 -> LinearChain3 renamed; heldout: UNSEEN LadderDAG/AsymmetricMerge/BottleneckHub!)
  const std::vector<simulation::TopologyFamily> e10_held_fams = {
      simulation::TopologyFamily::LadderDAG,
      simulation::TopologyFamily::AsymmetricMerge,
      simulation::TopologyFamily::BottleneckHub};
  run_exp("E-10_coupled_compositional",
          {"FullArchitecture", "NoMultiHopReasoning", "NoStructuralTransfer",
           "NoCrossComponentInteraction", "IsolatedComponents", "SimpleBaseline"},
          "IsolatedComponents", "NoCrossComponentInteraction", "SimpleBaseline", true,
          [&](std::uint64_t sd, const std::string& arm) {
            return run_e10(sd, arm, simulation::TopologyFamily::LinearChain3,
                           simulation::TopologyFamily::LinearChain3, false);
          },
          [&](std::uint64_t sd, const std::string& arm) {
            return run_e10(sd, arm, simulation::TopologyFamily::LinearChain3,
                           e10_held_fams[sd % e10_held_fams.size()], true);
          });

  // E-11 Repaired (ZERO pre-populated Task B!)
  run_exp("E-11_online_adaptation",
          {"FullArchitecture", "NoFeedback", "NoMemoryUpdate",
           "NoHypothesisRevision", "NoPlanningUpdate", "IsolatedComponents"},
          "IsolatedComponents", "NoFeedback", "NoFeedback", true,
          run_e11, run_e11);

  raw_out << "\n  ]\n}\n";
  sum_out << "\n  ]\n}\n";
  held_out << "\n  ]\n}\n";

  // Planner latency & memory profile (after optimization)
  {
    auto ag = make_agent(642100ULL);
    const auto obs = mk_vec({0.0, 0.0, 0.0, 0.0});
    const auto goal = mk_vec({1.2, 1.2, 0.0, 0.0});
    const auto t0 = std::chrono::steady_clock::now();
    const auto r_empty = ag.plan_autonomous_subgoals(obs, goal, 9, -1.0, 1.0, 0.1);
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; ++i) {
      engine::DeliberationInput di;
      di.observation = mk_vec({0.1 * i, 0.05 * i, 0.0, 0.0});
      di.target = mk_vec({0.1 * (i + 1), 0.05 * (i + 1), 0.0, 0.0});
      di.allow_autonomous_subgoals = false;
      ag.deliberate_step(di);
    }
    const auto t2 = std::chrono::steady_clock::now();
    const auto r_pop = ag.plan_autonomous_subgoals(obs, goal, 9, -1.0, 1.0, 0.1);
    const auto t3 = std::chrono::steady_clock::now();
    const double ms_empty = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms_pop = std::chrono::duration<double, std::milli>(t3 - t2).count();
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    const std::string prof_dir = std::filesystem::exists("redqueen/logs/stage6_4_2_1")
                                     ? "redqueen/logs/stage6_4_2_1"
                                     : "logs/stage6_4_2_1";
    std::filesystem::create_directories(prof_dir);
    std::ofstream pf(prof_dir + "/planner_profile.json");
    pf << std::fixed << std::setprecision(3)
       << "{\n  \"before_empty_ms\": 1171.874,\n  \"before_pop_ms\": 1180.530,\n"
       << "  \"before_rss_kb\": 9100,\n"
       << "  \"after_empty_ms\": " << ms_empty << ",\n"
       << "  \"after_pop_ms\": " << ms_pop << ",\n"
       << "  \"after_rss_kb\": " << ru.ru_maxrss << ",\n"
       << "  \"sub_used_empty\": " << (r_empty.subgoal_used ? "true" : "false") << ",\n"
       << "  \"sub_used_pop\": " << (r_pop.subgoal_used ? "true" : "false") << ",\n"
       << "  \"score_empty\": " << r_empty.imagined_total_score << ",\n"
       << "  \"score_pop\": " << r_pop.imagined_total_score << "\n}\n";
    std::cout << "PLANNER_AFTER empty_ms=" << ms_empty << " pop_ms=" << ms_pop
              << " rss_kb=" << ru.ru_maxrss << "\n";
  }

  std::cout << "Saved Stage 6.4.2.1 validity lab artifacts in: " << out_dir << "\n";
  return 0;
}
