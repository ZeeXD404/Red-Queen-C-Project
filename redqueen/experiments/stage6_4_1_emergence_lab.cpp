#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/reasoning/multi_hop_reasoner.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"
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

enum class ControlArm : std::uint8_t {
  FullArchitecture = 0,
  NoWorkingMemory = 1,
  NoEpisodicMemory = 2,
  NoHypothesisEngine = 3,
  NoMultiHopReasoning = 4,
  NoStructuralTransfer = 5,
  NoOutcomeFeedback = 6,
  IsolatedComponents = 7,
  NoCrossComponentInteraction = 8,
  SimpleRuleBaseline = 9
};

const char* arm_name(ControlArm a) noexcept {
  switch (a) {
    case ControlArm::FullArchitecture: return "FullArchitecture";
    case ControlArm::NoWorkingMemory: return "NoWorkingMemory";
    case ControlArm::NoEpisodicMemory: return "NoEpisodicMemory";
    case ControlArm::NoHypothesisEngine: return "NoHypothesisEngine";
    case ControlArm::NoMultiHopReasoning: return "NoMultiHopReasoning";
    case ControlArm::NoStructuralTransfer: return "NoStructuralTransfer";
    case ControlArm::NoOutcomeFeedback: return "NoOutcomeFeedback";
    case ControlArm::IsolatedComponents: return "IsolatedComponents";
    case ControlArm::NoCrossComponentInteraction: return "NoCrossComponentInteraction";
    case ControlArm::SimpleRuleBaseline: return "SimpleRuleBaseline";
  }
  return "Unknown";
}

struct ExpMetrics {
  double task_success = 0.0;
  double generalization = 0.0;
  double strategy_diversity = 0.0;
  double adaptation_speed = 0.0;
  double memory_utilization = 0.0;
  double prediction_accuracy = 0.0;
  double planning_efficiency = 0.0;
  double error_recovery = 0.0;
  double novel_composition = 0.0;
  double behavior_stability = 0.0;
  double component_count = 0.0;
  std::string strategy_trace;
  bool feedback_changed_behavior = false;
  bool hardcoded_handler_detected = false;
};

struct ArmConfig {
  bool wm = true;
  bool dam = true;
  bool hyp = true;
  bool multihop = true;
  bool transfer = true;
  bool feedback = true;
  bool cross_interact = true;
  bool simple_rule = false;
  reasoning::MultiHopSearchMode mh_mode = reasoning::MultiHopSearchMode::BeamSearch;
};

ArmConfig config_for_arm(ControlArm a) {
  ArmConfig c;
  switch (a) {
    case ControlArm::FullArchitecture: break;
    case ControlArm::NoWorkingMemory: c.wm = false; break;
    case ControlArm::NoEpisodicMemory: c.dam = false; break;
    case ControlArm::NoHypothesisEngine: c.hyp = false; break;
    case ControlArm::NoMultiHopReasoning:
      c.multihop = false;
      c.mh_mode = reasoning::MultiHopSearchMode::NoSearchBaseline;
      break;
    case ControlArm::NoStructuralTransfer: c.transfer = false; break;
    case ControlArm::NoOutcomeFeedback: c.feedback = false; break;
    case ControlArm::IsolatedComponents:
      c.cross_interact = false;
      c.transfer = false;
      c.hyp = false;
      c.wm = false;
      c.dam = false;
      break;
    case ControlArm::NoCrossComponentInteraction:
      c.cross_interact = false;
      break;
    case ControlArm::SimpleRuleBaseline:
      c.wm = false;
      c.dam = false;
      c.hyp = false;
      c.transfer = false;
      c.feedback = false;
      c.cross_interact = false;
      c.simple_rule = true;
      c.mh_mode = reasoning::MultiHopSearchMode::RelationRetrievalOnly;
      break;
  }
  return c;
}

void apply_arm_to_input(engine::DeliberationInput& inp, const ArmConfig& ac) {
  inp.allow_wm_retrieval = ac.wm;
  inp.allow_dam_retrieval = ac.dam;
  inp.allow_hypothesis_reasoning = ac.hyp;
  inp.allow_multi_hop_reasoning = ac.multihop;
  inp.multi_hop_mode = ac.mh_mode;
  inp.allow_structural_transfer = ac.transfer;
  inp.allow_transfer_role_mapping = ac.transfer;
  inp.enable_plasticity = ac.feedback;
  inp.apply_reasoning_to_decision = ac.cross_interact;
  inp.enable_wm_reasoning_hint = ac.cross_interact && ac.wm;
  inp.enable_world_model_reasoning_hint = ac.cross_interact;
  inp.allow_procedural_skill_gating = ac.cross_interact;
}

engine::RedQueenAgent make_agent(std::uint64_t seed) {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.action_dim = 2;
  cfg.seed = seed;
  return engine::RedQueenAgent(cfg);
}

double mean_of(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

// E-1: Unprogrammed Combination — combines WM + DAM + Hypothesis + MultiHop + Transfer + Feedback
ExpMetrics run_e1_unprogrammed_combination(std::uint64_t seed, ControlArm arm) {
  ExpMetrics m;
  const ArmConfig ac = config_for_arm(arm);
  auto ag = make_agent(seed);
  simulation::NovelEnvironmentGenerator gen(64101ULL);
  const auto sc = gen.generate(simulation::EnvRegime::NovelTopology, seed, true,
                               simulation::TopologyFamily::BypassedBridge, true);

  // Seed separate components independently without giving any complete end-to-end procedure
  if (ac.wm) {
    ag.store_working_memory_context(mk_vec({0.1, 0.2, 0.0, 0.0}),
                                    mk_vec({0.8, 0.1, 0.0, 0.0}), 1.0, 1.5, 0.95);
  }
  if (ac.dam) {
    ag.ltm().hippocampus_mut().store_episodic_with_meta(
        mk_vec({0.1, 0.2, 0.0, 0.0}), mk_vec({0.8, 0.1, 0.0, 0.0}), 0.8, 1, 0.9, "e1_seed");
  }
  if (ac.transfer) {
    reasoning::StructureGraph sch = sc.structure_graph;
    sch.schema_id = "abstract_bridge_schema";
    sch.domain_id = "prior_domain";
    for (auto& nd : sch.nodes) nd.name = "prior_" + nd.role;
    sch.transform_delta = mk_vec({0.2, 0.8, 0.1, 0.4});
    ag.register_structure_schema(sch);
  }

  engine::DeliberationInput inp;
  inp.observation = mk_vec({0.1, 0.2, 0.0, 0.0});
  inp.goal_obs = mk_vec({1.0, 0.2, 0.0, 0.0});
  inp.target = mk_vec({0.8, 0.1, 0.0, 0.0});
  inp.domain_id = "e1_novel";
  inp.typed_relations = sc.edges;
  inp.reasoning_query_subject = sc.start_node;
  inp.reasoning_query_goal = sc.goal_node;
  inp.has_target_structure = true;
  inp.target_structure = sc.structure_graph;
  apply_arm_to_input(inp, ac);

  const auto r1 = ag.deliberate_step(inp);
  // Step 2 checks whether feedback modified subsequent prediction/error
  const auto r2 = ag.deliberate_step(inp);

  m.task_success = (r1.multi_hop_found && (!ac.transfer || r1.transfer_validation_passed)) ? 1.0 : 0.0;
  m.novel_composition = r1.multi_hop_found ? 1.0 : 0.0;
  m.memory_utilization = (r1.wm_retrieval_hit ? 0.5 : 0.0) + (r1.dam_familiarity > 0.0 ? 0.5 : 0.0);
  m.prediction_accuracy = std::clamp(1.0 - std::min(1.0, r2.pre_outcome_prediction_mse), 0.0, 1.0);
  m.error_recovery = (r2.pre_outcome_prediction_mse <= r1.pre_outcome_prediction_mse + 1e-6) ? 1.0 : 0.0;
  m.feedback_changed_behavior =
      (std::abs(r2.pre_outcome_prediction_mse - r1.pre_outcome_prediction_mse) > 1e-4) ||
      r1.post_outcome_transfer_updated;
  m.component_count = static_cast<double>(r1.decision_trace.active_components_chain.size());
  m.planning_efficiency = r1.multi_hop_found
                              ? std::clamp(1.0 - static_cast<double>(r1.multi_hop_nodes_expanded) / 48.0,
                                           0.0, 1.0)
                              : 0.0;
  m.behavior_stability = r2.base_cycle.within_budget ? 1.0 : 0.0;
  m.strategy_trace = "comps=" + std::to_string(r1.decision_trace.active_components_chain.size());
  return m;
}

// E-2: Novel Composition on held-out distinct topologies (LadderDAG, AsymmetricMerge)
ExpMetrics run_e2_novel_composition(std::uint64_t seed, ControlArm arm) {
  ExpMetrics m;
  const ArmConfig ac = config_for_arm(arm);
  simulation::NovelEnvironmentGenerator gen(64102ULL);
  const auto heldout = gen.generate_heldout_suite(seed);
  auto ag = make_agent(seed);

  // Register only a 2-node/3-node training schema — NEVER the held-out LadderDAG/AsymmetricMerge!
  const auto train = gen.generate_train_suite(seed + 5000ULL);
  for (const auto& t : train) {
    ag.register_structure_schema(t.structure_graph);
  }

  double hits = 0.0, total_eval = 0.0, eff_sum = 0.0, gen_sum = 0.0;
  for (const auto& sc : heldout) {
    if (sc.expect_abstain || sc.regime == simulation::EnvRegime::DynamicEnvironment) continue;
    total_eval += 1.0;
    engine::DeliberationInput inp;
    inp.observation = mk_vec({0.0, 0.0, 0.0, 0.0});
    inp.goal_obs = mk_vec({1.0, 1.0, 0.0, 0.0});
    inp.domain_id = sc.scenario_id;
    inp.typed_relations = sc.edges;
    inp.reasoning_query_subject = sc.start_node;
    inp.reasoning_query_goal = sc.goal_node;
    inp.has_target_structure = true;
    inp.target_structure = sc.structure_graph;
    apply_arm_to_input(inp, ac);

    const auto r = ag.deliberate_step(inp);
    if (r.multi_hop_found && !r.multi_hop_abstained && r.multi_hop_hops_used >= sc.min_expected_hops) {
      hits += 1.0;
      eff_sum += std::clamp(1.0 - static_cast<double>(r.multi_hop_nodes_expanded) / 48.0, 0.0, 1.0);
    }
    if (r.structural_transfer_invoked && r.transfer_validation_passed) {
      gen_sum += r.transfer_structural_similarity;
    }
  }
  m.task_success = (total_eval > 0.0) ? (hits / total_eval) : 0.0;
  m.novel_composition = m.task_success;
  m.generalization = (total_eval > 0.0) ? (gen_sum / total_eval) : 0.0;
  m.planning_efficiency = (total_eval > 0.0) ? (eff_sum / total_eval) : 0.0;
  m.behavior_stability = 1.0;
  return m;
}

// E-3: Self-Organized Strategy — goal + constraints only, no action sequence given
ExpMetrics run_e3_self_organized_strategy(std::uint64_t seed, ControlArm arm) {
  ExpMetrics m;
  const ArmConfig ac = config_for_arm(arm);
  auto ag = make_agent(seed);
  math::DeterministicRng rng(seed);
  std::set<int> strategies_seen;
  double first_mse = 0.0, last_mse = 0.0;
  double gains_var_sum = 0.0;
  std::vector<double> strat_g0;

  for (int t = 0; t < 16; ++t) {
    engine::DeliberationInput inp;
    const double x = rng.uniform(-1.0, 1.0);
    const double y = rng.uniform(-1.0, 1.0);
    inp.observation = mk_vec({x, y, 0.2 * std::sin(t), 0.1});
    // Smooth shift in task difficulty halfway through without announcing any strategy!
    const double mult = (t < 8) ? 0.5 : -0.8;
    inp.target = mk_vec({mult * x + 0.3 * y, 0.4 * x, 0.1, 0.0});
    inp.goal_obs = mk_vec({0.5, 0.2, 0.0, 0.0});
    inp.active_constraints = (t >= 8) ? std::vector<std::string>{"high_noise"} : std::vector<std::string>{};
    apply_arm_to_input(inp, ac);

    const auto r = ag.deliberate_step(inp);
    strategies_seen.insert(static_cast<int>(r.chosen_strategy));
    if (!r.strategy_gains.empty()) strat_g0.push_back(r.strategy_gains[0]);
    if (t == 0) first_mse = r.pre_outcome_prediction_mse;
    if (t == 15) last_mse = r.pre_outcome_prediction_mse;
  }
  const double mg = mean_of(strat_g0);
  for (double g : strat_g0) gains_var_sum += (g - mg) * (g - mg);
  const double gains_std = strat_g0.empty() ? 0.0 : std::sqrt(gains_var_sum / strat_g0.size());

  m.strategy_diversity = std::clamp(
      (static_cast<double>(strategies_seen.size()) - 1.0) / 3.0 + std::min(0.5, gains_std * 2.0),
      0.0, 1.0);
  m.prediction_accuracy = std::clamp(1.0 - std::min(1.0, last_mse), 0.0, 1.0);
  m.task_success = (last_mse < 0.85) ? 1.0 : 0.0;
  m.error_recovery = (last_mse <= first_mse + 0.2) ? 1.0 : 0.0;
  m.feedback_changed_behavior = (gains_std > 1e-4);
  m.behavior_stability = std::clamp(1.0 - gains_std, 0.0, 1.0);
  return m;
}

// E-4: Adaptive Behavior — dynamic environment changes mid-run (primary edge blocked!)
ExpMetrics run_e4_adaptive_behavior(std::uint64_t seed, ControlArm arm) {
  ExpMetrics m;
  const ArmConfig ac = config_for_arm(arm);
  simulation::NovelEnvironmentGenerator gen(64104ULL);
  const auto sc = gen.generate(simulation::EnvRegime::DynamicEnvironment, seed, true);
  auto ag = make_agent(seed);

  std::string path_before, path_after;
  bool pre_ok = false, post_ok = false;
  double post_mse_drop = 0.0;

  for (std::size_t t = 0; t < 4; ++t) {
    engine::DeliberationInput inp;
    inp.observation = mk_vec({0.1 * static_cast<double>(t), 0.2, 0.0, 0.0});
    inp.goal_obs = mk_vec({1.0, 0.5, 0.0, 0.0});
    const bool shifted = (t >= sc.dynamic_shift_step);
    inp.target = shifted ? mk_vec({-0.6, 0.8, 0.0, 0.0}) : mk_vec({0.6, -0.2, 0.0, 0.0});
    inp.typed_relations = shifted ? sc.dynamic_shift_edges : sc.edges;
    inp.active_constraints = shifted ? sc.dynamic_shift_constraints : sc.active_constraints;
    inp.context_tags = shifted ? sc.dynamic_shift_context_tags : sc.initial_context_tags;
    inp.reasoning_query_subject = sc.start_node;
    inp.reasoning_query_goal = sc.goal_node;
    apply_arm_to_input(inp, ac);

    const auto r = ag.deliberate_step(inp);
    if (t == 0) {
      pre_ok = r.multi_hop_found;
      path_before = r.multi_hop_provenance.empty() ? "" : r.multi_hop_provenance.front();
    }
    if (t == sc.dynamic_shift_step) {
      post_mse_drop = r.pre_outcome_prediction_mse;
    }
    if (t == 3) {
      // After shift, the system must detect contradiction/block OR reroute via the alternate branch!
      post_ok = r.multi_hop_abstained || (r.multi_hop_found && !r.multi_hop_provenance.empty() &&
                                          r.multi_hop_provenance.front() != path_before);
      path_after = r.multi_hop_provenance.empty() ? "abstained" : r.multi_hop_provenance.front();
      m.error_recovery = (r.pre_outcome_prediction_mse <= post_mse_drop + 1e-6) ? 1.0 : 0.0;
    }
  }
  m.task_success = (pre_ok && post_ok) ? 1.0 : 0.0;
  m.adaptation_speed = post_ok ? 1.0 : 0.0;
  m.feedback_changed_behavior = (path_before != path_after) && ac.feedback;
  m.strategy_trace = "before=" + path_before + " after=" + path_after;
  return m;
}

// E-5: Spontaneous Relation Discovery — infer latent causal pairs from raw numeric streams (NO relation labels!)
ExpMetrics run_e5_spontaneous_relation_discovery(std::uint64_t seed, ControlArm arm) {
  ExpMetrics m;
  const ArmConfig ac = config_for_arm(arm);
  auto ag = make_agent(seed);
  math::DeterministicRng rng(seed);

  // Hidden law: y[0] = 0.85 * x[0] - 0.50 * x[1], y[1] = 0.60 * x[0] (NO relation labels given!)
  double early_err = 0.0, late_err = 0.0, ood_err = 0.0;
  for (int t = 0; t < 30; ++t) {
    const double x0 = rng.uniform(-1.0, 1.0);
    const double x1 = rng.uniform(-1.0, 1.0);
    engine::DeliberationInput inp;
    inp.observation = mk_vec({x0, x1, rng.uniform(-0.2, 0.2), 0.0});
    inp.target = mk_vec({0.85 * x0 - 0.50 * x1, 0.60 * x0, 0.0, 0.0});
    apply_arm_to_input(inp, ac);
    const auto r = ag.deliberate_step(inp);
    if (t < 5) early_err += r.pre_outcome_prediction_mse / 5.0;
    if (t >= 25) late_err += r.pre_outcome_prediction_mse / 5.0;
  }
  // Test generalization on unseen OOD input without plasticity
  for (int t = 0; t < 5; ++t) {
    const double x0 = rng.uniform(1.1, 1.6);
    const double x1 = rng.uniform(-1.5, -1.0);
    engine::DeliberationInput inp;
    inp.observation = mk_vec({x0, x1, 0.0, 0.0});
    inp.target = mk_vec({0.85 * x0 - 0.50 * x1, 0.60 * x0, 0.0, 0.0});
    apply_arm_to_input(inp, ac);
    inp.enable_plasticity = false;
    const auto r = ag.deliberate_step(inp);
    ood_err += r.pre_outcome_prediction_mse / 5.0;
  }

  m.prediction_accuracy = std::clamp(1.0 - std::min(1.0, late_err), 0.0, 1.0);
  m.generalization = std::clamp(1.0 - std::min(1.0, ood_err / 2.0), 0.0, 1.0);
  m.task_success = (late_err < early_err * 0.75 || late_err < 0.25) ? 1.0 : 0.0;
  m.error_recovery = (late_err < early_err) ? 1.0 : 0.0;
  m.feedback_changed_behavior = (late_err < early_err - 1e-3);
  return m;
}

// E-6: Goal Recomposition — compose intermediate subgoals without being handed a subgoal list
ExpMetrics run_e6_goal_recomposition(std::uint64_t seed, ControlArm arm) {
  ExpMetrics m;
  const ArmConfig ac = config_for_arm(arm);
  auto ag = make_agent(seed);

  // Supply only causal edges + final start & goal; NO subgoal list given!
  const std::string tag = std::to_string(seed % 100);
  auto mk_edge = [&](std::uint64_t id, const std::string& s, const std::string& st,
                     const std::string& rel, const std::string& o, const std::string& ot,
                     double conf, std::vector<std::string> pre, std::vector<std::string> eff) {
    reasoning::TypedKnowledgeEdge e;
    e.edge_id = id;
    e.subject = s;
    e.subject_type = st;
    e.relation = rel;
    e.object = o;
    e.object_type = ot;
    e.confidence = conf;
    e.evidence_weight = 1.0;
    e.source_id = "e6_kb";
    e.provenance = "causal_edge";
    e.preconditions = std::move(pre);
    e.effects = std::move(eff);
    return e;
  };
  const reasoning::TypedKnowledgeEdge e1 =
      mk_edge(1, "start_" + tag, "state", "enables", "key_" + tag, "switch", 0.88, {}, {"has_key"});
  const reasoning::TypedKnowledgeEdge e2 =
      mk_edge(2, "key_" + tag, "switch", "unlocks", "door_" + tag, "state", 0.90, {"has_key"}, {"door_open"});
  const reasoning::TypedKnowledgeEdge e3 =
      mk_edge(3, "door_" + tag, "state", "leads_to", "goal_" + tag, "goal", 0.92, {"door_open"}, {});
  // Direct shortcut fails precondition!
  const reasoning::TypedKnowledgeEdge e4 =
      mk_edge(4, "start_" + tag, "state", "leads_to", "goal_" + tag, "goal", 0.96, {"door_open"}, {});

  engine::DeliberationInput inp;
  inp.observation = mk_vec({0.0, 0.0, 0.0, 0.0});
  inp.goal_obs = mk_vec({2.0, 2.0, 0.0, 0.0});
  inp.typed_relations = {e1, e2, e3, e4};
  inp.reasoning_query_subject = "start_" + tag;
  inp.reasoning_query_goal = "goal_" + tag;
  apply_arm_to_input(inp, ac);

  const auto r = ag.deliberate_step(inp);
  const bool composed = r.multi_hop_found && r.multi_hop_hops_used == 3 &&
                        !r.multi_hop_intermediate_states.empty();
  m.task_success = composed ? 1.0 : 0.0;
  m.novel_composition = composed ? 1.0 : 0.0;
  m.planning_efficiency = composed
                              ? std::clamp(1.0 - static_cast<double>(r.multi_hop_nodes_expanded) / 48.0,
                                           0.0, 1.0)
                              : 0.0;
  m.behavior_stability = 1.0;
  return m;
}

// E-7: Memory-Driven Behavior — compare active/relevant/conflicting/noisy/empty memory
ExpMetrics run_e7_memory_driven_behavior(std::uint64_t seed, ControlArm arm) {
  ExpMetrics m;
  const ArmConfig ac = config_for_arm(arm);

  auto run_mem_cond = [&](const std::string& cond) -> double {
    auto ag = make_agent(seed);
    const math::Vector key = mk_vec({0.3, -0.2, 0.4, 0.1});
    if (cond == "relevant" && ac.wm) {
      ag.store_working_memory_context(key, mk_vec({0.9, 0.9, 0.0, 0.0}), 1.0, 1.6, 0.95);
    } else if (cond == "conflicting" && ac.wm) {
      ag.store_working_memory_context(key, mk_vec({-0.9, -0.9, 0.0, 0.0}), 1.0, 1.6, 0.95);
    } else if (cond == "noisy" && ac.wm) {
      ag.store_working_memory_context(key, mk_vec({0.1, -0.2, 0.3, -0.4}), 1.0, 0.8, 0.40);
    }
    if (cond == "relevant" && ac.dam) {
      ag.ltm().hippocampus_mut().store_episodic_with_meta(
          key, mk_vec({0.9, 0.9, 0.0, 0.0}), 0.9, 1, 0.9, "e7_seed");
    }

    engine::DeliberationInput inp;
    inp.observation = key;
    inp.target = mk_vec({0.9, 0.9, 0.0, 0.0});
    apply_arm_to_input(inp, ac);
    const auto r = ag.deliberate_step(inp);
    return r.pre_outcome_prediction_mse;
  };

  const double mse_empty = run_mem_cond("empty");
  const double mse_rel = run_mem_cond("relevant");
  const double mse_conf = run_mem_cond("conflicting");
  const double mse_noisy = run_mem_cond("noisy");

  const bool mem_drives = (std::abs(mse_rel - mse_empty) > 1e-4) ||
                          (std::abs(mse_conf - mse_rel) > 1e-4);
  m.memory_utilization = mem_drives ? 1.0 : 0.0;
  m.task_success = (mse_rel <= mse_empty + 1e-6 && mse_rel < mse_conf) ? 1.0 : 0.0;
  m.prediction_accuracy = std::clamp(1.0 - std::min(1.0, mse_rel), 0.0, 1.0);
  m.behavior_stability = (mse_rel <= mse_noisy + 0.05) ? 1.0 : 0.0;
  return m;
}

// E-8: Cross-Component Interaction across 3 triads (verify synergy > isolated)
ExpMetrics run_e8_cross_component_interaction(std::uint64_t seed, ControlArm arm) {
  ExpMetrics m;
  const ArmConfig ac = config_for_arm(arm);
  simulation::NovelEnvironmentGenerator gen(64108ULL);
  const auto sc = gen.generate(simulation::EnvRegime::OutOfDistribution, seed, true,
                               simulation::TopologyFamily::AsymmetricMerge, true);
  auto ag = make_agent(seed);

  // Triad 1: DAM + Hypothesis + Planning (via closed-loop goal + prior experience)
  if (ac.dam) {
    ag.ltm().hippocampus_mut().store_episodic_with_meta(
        mk_vec({0.2, 0.2, 0.0, 0.0}), mk_vec({0.7, 0.7, 0.0, 0.0}), 0.8, 1, 0.9, "e8_seed");
  }
  // Triad 2: VSA + Multi-Hop + Structural Transfer
  if (ac.transfer) {
    reasoning::StructureGraph sch = sc.structure_graph;
    sch.schema_id = "asym_prior";
    for (auto& nd : sch.nodes) nd.name = "t2_" + nd.role;
    ag.register_structure_schema(sch);
  }
  // Triad 3: WM + Prediction + Outcome Feedback
  if (ac.wm) {
    ag.store_working_memory_context(mk_vec({0.2, 0.2, 0.0, 0.0}),
                                    mk_vec({0.7, 0.7, 0.0, 0.0}), 1.0, 1.4, 0.92);
  }

  engine::DeliberationInput inp;
  inp.observation = mk_vec({0.2, 0.2, 0.0, 0.0});
  inp.goal_obs = mk_vec({1.0, 1.0, 0.0, 0.0});
  inp.target = mk_vec({0.7, 0.7, 0.0, 0.0});
  inp.domain_id = "e8_triad";
  inp.typed_relations = sc.edges;
  inp.reasoning_query_subject = sc.start_node;
  inp.reasoning_query_goal = sc.goal_node;
  inp.has_target_structure = true;
  inp.target_structure = sc.structure_graph;
  apply_arm_to_input(inp, ac);

  const auto r1 = ag.deliberate_step(inp);
  const auto r2 = ag.deliberate_step(inp);

  const bool triad1_ok = r1.dam_familiarity > 0.0 && r1.reasoning_invoked && !r1.planned_action.empty();
  const bool triad2_ok = r1.multi_hop_found && r1.transfer_validation_passed;
  const bool triad3_ok = r1.wm_retrieval_hit && (r2.pre_outcome_prediction_mse <= r1.pre_outcome_prediction_mse + 1e-6);

  m.task_success = (static_cast<double>(triad1_ok) + static_cast<double>(triad2_ok) +
                    static_cast<double>(triad3_ok)) / 3.0;
  m.novel_composition = triad2_ok ? 1.0 : 0.0;
  m.memory_utilization = (r1.wm_retrieval_hit ? 0.5 : 0.0) + (r1.dam_familiarity > 0.0 ? 0.5 : 0.0);
  m.prediction_accuracy = std::clamp(1.0 - std::min(1.0, r2.pre_outcome_prediction_mse), 0.0, 1.0);
  m.component_count = static_cast<double>(r1.decision_trace.active_components_chain.size());
  m.feedback_changed_behavior = r1.post_outcome_transfer_updated ||
                                (std::abs(r2.pre_outcome_prediction_mse - r1.pre_outcome_prediction_mse) > 1e-4);
  return m;
}

const char* classify_emergence(const std::string& exp_id,
                               double full_success,
                               double isolated_success,
                               double no_interact_success,
                               double simple_rule_success,
                               bool heldout_tested,
                               bool multi_seed_stable) {
  const double gain_vs_iso = full_success - isolated_success;
  const double gain_vs_no_int = full_success - no_interact_success;
  const double gain_vs_rule = full_success - simple_rule_success;

  if (full_success < 0.25 || (gain_vs_iso <= 0.01 && gain_vs_rule <= 0.01)) {
    return "E0";
  }
  // Strict scientific honesty: E-3/E-5 continuous adaptation/regression alone without multi-component
  // novel topology proof stays at E1 or E2!
  if (exp_id == "E-3_self_organized_strategy" || exp_id == "E-5_spontaneous_relation_discovery") {
    return (gain_vs_iso > 0.15 && multi_seed_stable) ? "E2" : "E1";
  }
  // Strict scientific honesty: E2 requires beating BOTH isolated components AND simple rule
  // baseline (single-component capability where iso==full is E1, never E2).
  if (heldout_tested && multi_seed_stable && gain_vs_iso >= 0.30 && gain_vs_no_int >= 0.10 &&
      gain_vs_rule >= 0.30) {
    return "E3";  // Conservative cap: do not overclaim E4 without open-world uncontrolled transfer
  }
  if (full_success >= 0.50 && gain_vs_iso >= 0.15 && gain_vs_rule >= 0.20) {
    return "E2";
  }
  return "E1";
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir = (argc > 1 && argv[1] && argv[1][0] != '\0')
                            ? argv[1]
                            : (std::filesystem::exists("redqueen/logs")
                                   ? "redqueen/logs/emergence_lab"
                                   : "logs/emergence_lab");
  std::filesystem::create_directories(out_dir);

  const std::vector<std::uint64_t> seeds = {64111ULL, 64112ULL, 64113ULL};
  const std::vector<ControlArm> arms = {
      ControlArm::FullArchitecture,
      ControlArm::NoWorkingMemory,
      ControlArm::NoEpisodicMemory,
      ControlArm::NoHypothesisEngine,
      ControlArm::NoMultiHopReasoning,
      ControlArm::NoStructuralTransfer,
      ControlArm::NoOutcomeFeedback,
      ControlArm::IsolatedComponents,
      ControlArm::NoCrossComponentInteraction,
      ControlArm::SimpleRuleBaseline,
  };

  struct ExpSpec {
    std::string id;
    bool heldout;
    ExpMetrics (*fn)(std::uint64_t, ControlArm);
  };
  const std::vector<ExpSpec> exps = {
      {"E-1_unprogrammed_combination", true, run_e1_unprogrammed_combination},
      {"E-2_novel_composition", true, run_e2_novel_composition},
      {"E-3_self_organized_strategy", false, run_e3_self_organized_strategy},
      {"E-4_adaptive_behavior", true, run_e4_adaptive_behavior},
      {"E-5_spontaneous_relation_discovery", true, run_e5_spontaneous_relation_discovery},
      {"E-6_goal_recomposition", false, run_e6_goal_recomposition},
      {"E-7_memory_driven_behavior", false, run_e7_memory_driven_behavior},
      {"E-8_cross_component_interaction", true, run_e8_cross_component_interaction},
  };

  std::ofstream raw_out(out_dir + "/emergence_lab_raw.json");
  std::ofstream sum_out(out_dir + "/emergence_lab_summary.json");
  raw_out << std::fixed << std::setprecision(6);
  sum_out << std::fixed << std::setprecision(6);

  raw_out << "{\n  \"suite\": \"stage6_4_1_emergence_lab\",\n  \"seeds\": [64111,64112,64113],\n  \"runs\": [\n";
  sum_out << "{\n  \"suite\": \"stage6_4_1_emergence_lab_summary\",\n  \"experiments\": [\n";

  bool first_raw = true;
  for (std::size_t ei = 0; ei < exps.size(); ++ei) {
    const auto& esp = exps[ei];
    std::unordered_map<std::string, double> arm_succ;
    double full_succ = 0.0, iso_succ = 0.0, no_int_succ = 0.0, rule_succ = 0.0;
    double full_std = 0.0;

    for (ControlArm arm : arms) {
      std::vector<double> succs, gens, mems, precs, effs, comps;
      for (std::uint64_t sd : seeds) {
        const auto m = esp.fn(sd, arm);
        succs.push_back(m.task_success);
        gens.push_back(m.generalization);
        mems.push_back(m.memory_utilization);
        precs.push_back(m.prediction_accuracy);
        effs.push_back(m.planning_efficiency);
        comps.push_back(m.component_count);

        if (!first_raw) raw_out << ",\n";
        first_raw = false;
        raw_out << "    {\"experiment\":\"" << esp.id << "\",\"arm\":\"" << arm_name(arm)
                << "\",\"seed\":" << sd << ",\"task_success\":" << m.task_success
                << ",\"generalization\":" << m.generalization
                << ",\"strategy_diversity\":" << m.strategy_diversity
                << ",\"adaptation_speed\":" << m.adaptation_speed
                << ",\"memory_utilization\":" << m.memory_utilization
                << ",\"prediction_accuracy\":" << m.prediction_accuracy
                << ",\"planning_efficiency\":" << m.planning_efficiency
                << ",\"error_recovery\":" << m.error_recovery
                << ",\"novel_composition\":" << m.novel_composition
                << ",\"behavior_stability\":" << m.behavior_stability
                << ",\"component_count\":" << m.component_count
                << ",\"feedback_changed_behavior\":"
                << (m.feedback_changed_behavior ? "true" : "false") << "}";
      }
      const double ms = mean_of(succs);
      arm_succ[arm_name(arm)] = ms;
      if (arm == ControlArm::FullArchitecture) {
        full_succ = ms;
        double v = 0.0;
        for (double x : succs) v += (x - ms) * (x - ms);
        full_std = std::sqrt(v / succs.size());
      } else if (arm == ControlArm::IsolatedComponents) {
        iso_succ = ms;
      } else if (arm == ControlArm::NoCrossComponentInteraction) {
        no_int_succ = ms;
      } else if (arm == ControlArm::SimpleRuleBaseline) {
        rule_succ = ms;
      }
    }

    const bool multi_seed_stable = (full_std <= 0.15);
    const char* grade = classify_emergence(esp.id, full_succ, iso_succ, no_int_succ, rule_succ,
                                           esp.heldout, multi_seed_stable);
    std::cout << esp.id << " => grade=" << grade
              << " full=" << full_succ
              << " iso=" << iso_succ
              << " no_interact=" << no_int_succ
              << " simple_rule=" << rule_succ
              << " no_wm=" << arm_succ["NoWorkingMemory"]
              << " no_dam=" << arm_succ["NoEpisodicMemory"]
              << " no_hyp=" << arm_succ["NoHypothesisEngine"]
              << " no_mh=" << arm_succ["NoMultiHopReasoning"]
              << " no_tr=" << arm_succ["NoStructuralTransfer"]
              << " no_fb=" << arm_succ["NoOutcomeFeedback"] << "\n";

    if (ei > 0) sum_out << ",\n";
    sum_out << "    {\"experiment\":\"" << esp.id << "\",\"classification\":\"" << grade
            << "\",\"heldout_tested\":" << (esp.heldout ? "true" : "false")
            << ",\"full_std\":" << full_std
            << ",\"arm_task_success\":{";
    bool first_a = true;
    for (ControlArm arm : arms) {
      if (!first_a) sum_out << ",";
      first_a = false;
      sum_out << "\"" << arm_name(arm) << "\":" << arm_succ[arm_name(arm)];
    }
    sum_out << "}}";
  }

  raw_out << "\n  ]\n}\n";
  sum_out << "\n  ]\n}\n";
  std::cout << "Saved emergence lab raw & summary JSONs in: " << out_dir << "\n";
  return 0;
}
