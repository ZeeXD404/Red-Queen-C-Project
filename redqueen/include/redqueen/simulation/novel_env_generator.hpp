#pragma once

#include "redqueen/math/rng.hpp"
#include "redqueen/reasoning/multi_hop_reasoner.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::simulation {

enum class EnvRegime : std::uint8_t {
  InDistribution = 0,
  StructuralInterpolation = 1,
  StructuralExtrapolation = 2,
  NovelTopology = 3,
  ConstraintShift = 4,
  ContradictoryEvidence = 5,
  PartialObservability = 6,
  DynamicEnvironment = 7,
  OutOfDistribution = 8
};

enum class TopologyFamily : std::uint8_t {
  LinearChain2 = 0,
  LinearChain3 = 1,
  LinearChain4 = 2,
  DiamondForkJoin = 3,
  BypassedBridge = 4,
  ParallelRedundant = 5,
  LadderDAG = 6,
  BottleneckHub = 7,
  AsymmetricMerge = 8
};

struct GeneratedEnvScenario {
  std::string scenario_id;
  std::uint64_t seed = 0;
  EnvRegime regime = EnvRegime::InDistribution;
  TopologyFamily family = TopologyFamily::LinearChain2;
  bool is_heldout = false;
  std::string topology_signature;

  std::string start_node;
  std::string goal_node;
  std::vector<std::string> initial_context_tags;
  std::vector<std::string> active_constraints;
  std::vector<std::string> hidden_node_names;  // Non-empty in PartialObservability
  std::vector<reasoning::TypedKnowledgeEdge> edges;
  std::vector<reasoning::TypedKnowledgeEdge> dynamic_shift_edges;  // Applied after shift_step
  std::vector<std::string> dynamic_shift_constraints;
  std::vector<std::string> dynamic_shift_context_tags;
  std::size_t dynamic_shift_step = 0;

  reasoning::StructureGraph structure_graph;
  bool expect_reachable = true;
  bool expect_abstain = false;
  std::size_t min_expected_hops = 1;
};

class NovelEnvironmentGenerator {
 public:
  explicit NovelEnvironmentGenerator(std::uint64_t base_seed = 64100ULL);

  GeneratedEnvScenario generate(EnvRegime regime,
                                std::uint64_t seed,
                                bool is_heldout = false,
                                TopologyFamily forced_family = TopologyFamily::LinearChain2,
                                bool use_forced_family = false) const;

  std::vector<GeneratedEnvScenario> generate_train_suite(std::uint64_t seed) const;
  std::vector<GeneratedEnvScenario> generate_heldout_suite(std::uint64_t seed) const;

  static std::string compute_topology_signature(
      const std::vector<reasoning::TypedKnowledgeEdge>& edges);
  static const char* env_regime_name(EnvRegime r) noexcept;
  static const char* topology_family_name(TopologyFamily f) noexcept;

 private:
  std::uint64_t base_seed_;
};

}  // namespace redqueen::simulation
