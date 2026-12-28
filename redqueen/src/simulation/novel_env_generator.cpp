#include "redqueen/simulation/novel_env_generator.hpp"

#include <algorithm>
#include <map>
#include <sstream>
#include <unordered_map>

namespace redqueen::simulation {

namespace {

reasoning::TypedKnowledgeEdge make_typed_edge(const std::string& s,
                                              const std::string& st,
                                              const std::string& rel,
                                              const std::string& o,
                                              const std::string& ot,
                                              double conf,
                                              std::vector<std::string> pre = {},
                                              std::vector<std::string> eff = {},
                                              bool conflict = false) {
  reasoning::TypedKnowledgeEdge e;
  e.subject = s;
  e.subject_type = st;
  e.relation = rel;
  e.object = o;
  e.object_type = ot;
  e.confidence = conf;
  e.preconditions = std::move(pre);
  e.effects = std::move(eff);
  e.has_conflict = conflict;
  e.resolved = !conflict;
  e.active = true;
  return e;
}

std::string random_prefix(math::DeterministicRng& rng, bool heldout) {
  static constexpr const char* kTrainPref[] = {"alpha", "beta", "gamma", "delta", "kappa"};
  static constexpr const char* kHoldPref[] = {"xenon", "orbit", "lumen", "quasar", "fjord", "prism"};
  if (heldout) {
    const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % 6);
    return kHoldPref[idx];
  }
  const std::size_t idx = static_cast<std::size_t>(rng.next_u64() % 5);
  return kTrainPref[idx];
}

void build_topology_edges(TopologyFamily family,
                          const std::string& pref,
                          std::uint64_t seed_tag,
                          math::DeterministicRng& rng,
                          GeneratedEnvScenario& sc) {
  const std::string sfx = "_" + std::to_string(seed_tag % 1000);
  auto N = [&](const std::string& role) { return pref + "_" + role + sfx; };
  auto C = [&](double base) { return std::clamp(base + rng.uniform(-0.04, 0.04), 0.72, 0.98); };

  sc.start_node = N("entry");
  sc.goal_node = N("goal");
  sc.edges.clear();

  switch (family) {
    case TopologyFamily::LinearChain2: {
      const std::string m = N("mid");
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", m, "state", C(0.92)));
      sc.edges.push_back(make_typed_edge(m, "state", "causes", sc.goal_node, "goal", C(0.91)));
      sc.min_expected_hops = 2;
      break;
    }
    case TopologyFamily::LinearChain3: {
      const std::string m1 = N("mid1"), m2 = N("mid2");
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", m1, "state", C(0.93)));
      sc.edges.push_back(make_typed_edge(m1, "state", "causes", m2, "state", C(0.90)));
      sc.edges.push_back(make_typed_edge(m2, "state", "leads_to", sc.goal_node, "goal", C(0.92)));
      sc.min_expected_hops = 3;
      break;
    }
    case TopologyFamily::LinearChain4: {
      const std::string m1 = N("m1"), m2 = N("m2"), m3 = N("m3");
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", m1, "state", C(0.93)));
      sc.edges.push_back(make_typed_edge(m1, "state", "causes", m2, "state", C(0.92)));
      sc.edges.push_back(make_typed_edge(m2, "state", "enables", m3, "state", C(0.91)));
      sc.edges.push_back(make_typed_edge(m3, "state", "leads_to", sc.goal_node, "goal", C(0.93)));
      sc.min_expected_hops = 4;
      break;
    }
    case TopologyFamily::DiamondForkJoin: {
      const std::string top = N("fork_a"), bot = N("fork_b"), join = N("join");
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", top, "state", C(0.91)));
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", bot, "state", C(0.84)));
      sc.edges.push_back(make_typed_edge(top, "state", "causes", join, "state", C(0.93)));
      sc.edges.push_back(make_typed_edge(bot, "state", "causes", join, "state", C(0.82)));
      sc.edges.push_back(make_typed_edge(join, "state", "leads_to", sc.goal_node, "goal", C(0.94)));
      sc.min_expected_hops = 3;
      break;
    }
    case TopologyFamily::BypassedBridge: {
      const std::string sw = N("switch"), lk = N("lock"), dec = N("decoy");
      sc.edges.push_back(
          make_typed_edge(sc.start_node, "state", "enables", dec, "state", C(0.95)));
      sc.edges.push_back(
          make_typed_edge(sc.start_node, "state", "enables", sw, "switch", C(0.86), {}, {"key_on"}));
      sc.edges.push_back(
          make_typed_edge(sw, "switch", "unlocks", lk, "state", C(0.92), {"key_on"}, {"gate_open"}));
      sc.edges.push_back(
          make_typed_edge(lk, "state", "leads_to", sc.goal_node, "goal", C(0.93), {"gate_open"}, {}));
      sc.min_expected_hops = 3;
      break;
    }
    case TopologyFamily::ParallelRedundant: {
      const std::string a1 = N("pa1"), a2 = N("pa2"), b1 = N("pb1"), b2 = N("pb2");
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", a1, "state", C(0.88)));
      sc.edges.push_back(make_typed_edge(a1, "state", "causes", a2, "state", C(0.89)));
      sc.edges.push_back(make_typed_edge(a2, "state", "leads_to", sc.goal_node, "goal", C(0.90)));
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", b1, "state", C(0.83)));
      sc.edges.push_back(make_typed_edge(b1, "state", "causes", b2, "state", C(0.85)));
      sc.edges.push_back(make_typed_edge(b2, "state", "leads_to", sc.goal_node, "goal", C(0.84)));
      sc.min_expected_hops = 3;
      break;
    }
    case TopologyFamily::LadderDAG: {
      const std::string l1 = N("l1"), r1 = N("r1"), l2 = N("l2"), r2 = N("r2");
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", l1, "state", C(0.91)));
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", r1, "state", C(0.83)));
      sc.edges.push_back(make_typed_edge(l1, "state", "causes", r1, "state", C(0.85)));
      sc.edges.push_back(make_typed_edge(l1, "state", "causes", l2, "state", C(0.92)));
      sc.edges.push_back(make_typed_edge(r1, "state", "causes", r2, "state", C(0.88)));
      sc.edges.push_back(make_typed_edge(l2, "state", "enables", r2, "state", C(0.86)));
      sc.edges.push_back(make_typed_edge(l2, "state", "leads_to", sc.goal_node, "goal", C(0.94)));
      sc.edges.push_back(make_typed_edge(r2, "state", "leads_to", sc.goal_node, "goal", C(0.87)));
      sc.min_expected_hops = 3;
      break;
    }
    case TopologyFamily::BottleneckHub: {
      const std::string i1 = N("in1"), i2 = N("in2"), hub = N("hub"), o1 = N("out1");
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", i1, "state", C(0.90)));
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", i2, "state", C(0.84)));
      sc.edges.push_back(make_typed_edge(i1, "state", "causes", hub, "state", C(0.92)));
      sc.edges.push_back(make_typed_edge(i2, "state", "causes", hub, "state", C(0.86)));
      sc.edges.push_back(make_typed_edge(hub, "state", "enables", o1, "state", C(0.93)));
      sc.edges.push_back(make_typed_edge(o1, "state", "leads_to", sc.goal_node, "goal", C(0.94)));
      sc.min_expected_hops = 4;
      break;
    }
    case TopologyFamily::AsymmetricMerge: {
      const std::string s1 = N("short1"), d1 = N("deep1"), d2 = N("deep2"), m = N("merge");
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", s1, "state", C(0.95)));
      sc.edges.push_back(make_typed_edge(sc.start_node, "state", "enables", d1, "state", C(0.86)));
      sc.edges.push_back(make_typed_edge(d1, "state", "causes", d2, "state", C(0.92)));
      sc.edges.push_back(make_typed_edge(d2, "state", "enables", m, "state", C(0.91)));
      sc.edges.push_back(make_typed_edge(m, "state", "leads_to", sc.goal_node, "goal", C(0.94)));
      // Distractor branch that terminates without reaching goal
      sc.edges.push_back(make_typed_edge(s1, "state", "causes", N("dead_sink"), "state", C(0.80)));
      sc.min_expected_hops = 4;
      break;
    }
  }
}

}  // namespace

NovelEnvironmentGenerator::NovelEnvironmentGenerator(std::uint64_t base_seed)
    : base_seed_(base_seed) {}

const char* NovelEnvironmentGenerator::env_regime_name(EnvRegime r) noexcept {
  switch (r) {
    case EnvRegime::InDistribution:
      return "InDistribution";
    case EnvRegime::StructuralInterpolation:
      return "StructuralInterpolation";
    case EnvRegime::StructuralExtrapolation:
      return "StructuralExtrapolation";
    case EnvRegime::NovelTopology:
      return "NovelTopology";
    case EnvRegime::ConstraintShift:
      return "ConstraintShift";
    case EnvRegime::ContradictoryEvidence:
      return "ContradictoryEvidence";
    case EnvRegime::PartialObservability:
      return "PartialObservability";
    case EnvRegime::DynamicEnvironment:
      return "DynamicEnvironment";
    case EnvRegime::OutOfDistribution:
      return "OutOfDistribution";
  }
  return "Unknown";
}

const char* NovelEnvironmentGenerator::topology_family_name(TopologyFamily f) noexcept {
  switch (f) {
    case TopologyFamily::LinearChain2:
      return "LinearChain2";
    case TopologyFamily::LinearChain3:
      return "LinearChain3";
    case TopologyFamily::LinearChain4:
      return "LinearChain4";
    case TopologyFamily::DiamondForkJoin:
      return "DiamondForkJoin";
    case TopologyFamily::BypassedBridge:
      return "BypassedBridge";
    case TopologyFamily::ParallelRedundant:
      return "ParallelRedundant";
    case TopologyFamily::LadderDAG:
      return "LadderDAG";
    case TopologyFamily::BottleneckHub:
      return "BottleneckHub";
    case TopologyFamily::AsymmetricMerge:
      return "AsymmetricMerge";
  }
  return "Unknown";
}

std::string NovelEnvironmentGenerator::compute_topology_signature(
    const std::vector<reasoning::TypedKnowledgeEdge>& edges) {
  // Isomorphism-invariant canonical signature: sorted (in_deg, out_deg, type_class) multiset +
  // sorted relation-sign multiset. Completely ignores node names/IDs!
  std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> deg;
  std::unordered_map<std::string, std::string> ntype;
  std::vector<std::string> rel_sigs;
  rel_sigs.reserve(edges.size());
  for (const auto& e : edges) {
    if (!e.active) continue;
    ++deg[e.subject].second;
    ++deg[e.object].first;
    ntype[e.subject] = e.subject_type;
    ntype[e.object] = e.object_type;
    const bool neg = (e.relation == "blocks" || e.relation == "prevents" ||
                      e.relation == "inhibits" || e.relation == "hazards");
    rel_sigs.push_back(e.relation + (neg ? "(-)" : "(+)") + (e.preconditions.empty() ? "" : "[P]"));
  }
  std::vector<std::string> node_sigs;
  node_sigs.reserve(deg.size());
  for (const auto& [name, d] : deg) {
    node_sigs.push_back(std::to_string(d.first) + ":" + std::to_string(d.second) + ":" + ntype[name]);
  }
  std::sort(node_sigs.begin(), node_sigs.end());
  std::sort(rel_sigs.begin(), rel_sigs.end());

  std::ostringstream oss;
  oss << "N" << node_sigs.size() << "E" << rel_sigs.size() << "|";
  for (const auto& s : node_sigs) oss << s << ",";
  oss << "|";
  for (const auto& r : rel_sigs) oss << r << ";";
  return oss.str();
}

GeneratedEnvScenario NovelEnvironmentGenerator::generate(EnvRegime regime,
                                                         std::uint64_t seed,
                                                         bool is_heldout,
                                                         TopologyFamily forced_family,
                                                         bool use_forced_family) const {
  math::DeterministicRng rng(seed ^ base_seed_);
  GeneratedEnvScenario sc;
  sc.seed = seed;
  sc.regime = regime;
  sc.is_heldout = is_heldout;

  if (use_forced_family) {
    sc.family = forced_family;
  } else {
    switch (regime) {
      case EnvRegime::InDistribution:
        sc.family = TopologyFamily::LinearChain2;
        break;
      case EnvRegime::StructuralInterpolation:
        sc.family = TopologyFamily::LinearChain3;
        break;
      case EnvRegime::StructuralExtrapolation:
        sc.family = TopologyFamily::LinearChain4;
        break;
      case EnvRegime::NovelTopology:
        sc.family = is_heldout ? TopologyFamily::LadderDAG : TopologyFamily::DiamondForkJoin;
        break;
      case EnvRegime::ConstraintShift:
        sc.family = TopologyFamily::BypassedBridge;
        break;
      case EnvRegime::ContradictoryEvidence:
        sc.family = TopologyFamily::ParallelRedundant;
        break;
      case EnvRegime::PartialObservability:
        sc.family = TopologyFamily::BottleneckHub;
        break;
      case EnvRegime::DynamicEnvironment:
        sc.family = TopologyFamily::ParallelRedundant;
        break;
      case EnvRegime::OutOfDistribution:
        sc.family = is_heldout ? TopologyFamily::AsymmetricMerge : TopologyFamily::BypassedBridge;
        break;
    }
  }

  const std::string pref = random_prefix(rng, is_heldout);
  build_topology_edges(sc.family, pref, seed, rng, sc);

  sc.scenario_id = std::string(env_regime_name(regime)) + "_" +
                   topology_family_name(sc.family) + (is_heldout ? "_holdout_" : "_train_") +
                   std::to_string(seed);

  // Regime-specific structural perturbations
  if (regime == EnvRegime::ConstraintShift) {
    sc.active_constraints = {"requires_verified_key", "low_emission"};
    sc.initial_context_tags = {"active"};
  } else if (regime == EnvRegime::ContradictoryEvidence && !sc.edges.empty()) {
    // Inject direct opposing causal edge on primary branch to force contradiction detection.
    const auto& e0 = sc.edges.front();
    sc.edges.push_back(make_typed_edge(e0.subject, e0.subject_type, "prevents", e0.object,
                                       e0.object_type, 0.90, {}, {}, true));
    sc.expect_abstain = true;
    sc.expect_reachable = false;
  } else if (regime == EnvRegime::PartialObservability && sc.edges.size() >= 3) {
    // Hide the middle bridge node so direct observation cannot confirm the hub transition.
    sc.hidden_node_names.push_back(sc.edges[2].subject);
    sc.expect_abstain = true;
  } else if (regime == EnvRegime::DynamicEnvironment && sc.edges.size() >= 6) {
    // Shift breaks the primary path and requires adapting onto the redundant alternate branch.
    sc.dynamic_shift_step = 2;
    sc.dynamic_shift_edges = sc.edges;
    sc.dynamic_shift_edges[0].active = false;
    sc.dynamic_shift_edges.push_back(make_typed_edge(sc.edges[0].subject, "state", "blocks",
                                                     sc.edges[0].object, "state", 0.96, {}, {},
                                                     true));
    sc.dynamic_shift_constraints = {"primary_blocked"};
    sc.dynamic_shift_context_tags = {"reroute_mode"};
  }

  sc.topology_signature = compute_topology_signature(sc.edges);
  sc.structure_graph = reasoning::StructuralAdapter::extract_from_typed_edges(
      sc.scenario_id, pref + "_domain", sc.edges);
  if (!sc.structure_graph.nodes.empty()) {
    for (auto& nd : sc.structure_graph.nodes) {
      if (nd.name == sc.start_node) nd.role = "origin";
      else if (nd.name == sc.goal_node) {
        nd.role = "target";
        nd.is_goal_role = true;
      }
    }
  }
  return sc;
}

std::vector<GeneratedEnvScenario> NovelEnvironmentGenerator::generate_train_suite(
    std::uint64_t seed) const {
  return {
      generate(EnvRegime::InDistribution, seed + 1, false, TopologyFamily::LinearChain2, true),
      generate(EnvRegime::StructuralInterpolation, seed + 2, false, TopologyFamily::LinearChain3, true),
      generate(EnvRegime::NovelTopology, seed + 3, false, TopologyFamily::DiamondForkJoin, true),
      generate(EnvRegime::ConstraintShift, seed + 4, false, TopologyFamily::BypassedBridge, true),
  };
}

std::vector<GeneratedEnvScenario> NovelEnvironmentGenerator::generate_heldout_suite(
    std::uint64_t seed) const {
  return {
      generate(EnvRegime::StructuralExtrapolation, seed + 101, true, TopologyFamily::LinearChain4, true),
      generate(EnvRegime::NovelTopology, seed + 102, true, TopologyFamily::LadderDAG, true),
      generate(EnvRegime::ConstraintShift, seed + 103, true, TopologyFamily::BypassedBridge, true),
      generate(EnvRegime::ContradictoryEvidence, seed + 104, true, TopologyFamily::ParallelRedundant, true),
      generate(EnvRegime::PartialObservability, seed + 105, true, TopologyFamily::BottleneckHub, true),
      generate(EnvRegime::DynamicEnvironment, seed + 106, true, TopologyFamily::ParallelRedundant, true),
      generate(EnvRegime::OutOfDistribution, seed + 107, true, TopologyFamily::AsymmetricMerge, true),
  };
}

}  // namespace redqueen::simulation
