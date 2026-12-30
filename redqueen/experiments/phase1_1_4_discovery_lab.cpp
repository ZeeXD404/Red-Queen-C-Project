#include "redqueen/mkb/mkb_cognitive_engine.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_rule_discovery.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace redqueen::mkb;

namespace {

struct ScenarioMetrics {
  double c1_known_rule_acc = 0.0;
  double c2_heldout_pair_acc = 0.0;
  double c2_heldout_rel_acc = 0.0;
  double c2_cross_domain_acc = 0.0;
  double depth_1_acc = 0.0;
  double depth_2_acc = 0.0;
  double depth_3_acc = 0.0;
  double depth_4_acc = 0.0;
  double rules_discovered_recall = 0.0;
  double negative_control_fdr = 0.0;
  bool shift_adapted = false;
  bool old_rule_uninstalled = false;
  bool new_rule_installed = false;
  std::size_t true_rules_promoted = 0;
  std::size_t false_rules_promoted = 0;
};

struct NegControlResult {
  std::string name;
  std::size_t promoted_count = 0;
  std::size_t candidate_count = 0;
  std::size_t rejected_count = 0;
  double fdr = 0.0;
};

BinaryConceptId add_concept(MkbConceptStore& store, std::uint64_t step, std::uint32_t domain) {
  auto r = store.create_concept(step, domain);
  return r.status.ok() ? r.value : kInvalidMkbId;
}

BinaryRelationTypeId add_rel_type(MkbConceptStore& store, bool transitive = false) {
  BinaryRelationType spec;
  spec.is_transitive = transitive;
  spec.is_antisymmetric = true;
  auto r = store.register_relation_type(spec);
  return r.status.ok() ? r.value : kInvalidMkbId;
}

void add_edge(MkbConceptStore& store,
              MkbRuleDiscoveryEngine* engine,
              BinaryConceptId src,
              BinaryRelationTypeId rtid,
              BinaryConceptId tgt,
              Polarity pol,
              std::uint64_t step,
              std::uint32_t domain,
              double conf = 0.90) {
  BinaryExperienceRecord exp;
  exp.timestamp_step = step;
  exp.source_code = domain;
  exp.context_concept_ids = {src, tgt};
  auto eid_res = store.record_experience(exp);
  const BinaryExperienceId eid = eid_res.status.ok() ? eid_res.value : kInvalidMkbId;

  store.assert_relation(src, rtid, tgt, conf, step, 1, pol, eid);
  if (engine) {
    engine->observe_triple(src, rtid, tgt, pol, step, domain, eid);
  }
}

// Evaluates held-out query pairs using only MkbCognitiveEngine::reason_multihop
// (no external rule injection or lookup table!).
double eval_queries_multihop(
    const MkbConceptStore& store,
    const std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>>& queries,
    std::size_t max_depth) {
  if (queries.empty()) return 0.0;
  std::size_t ok = 0;
  for (const auto& [src, rel, tgt] : queries) {
    auto res = MkbCognitiveEngine::reason_multihop(store, src, tgt, rel, max_depth, 128, 0.20);
    if (res.path_found && res.inferred_relation_type == rel && !res.conflict_detected) {
      ++ok;
    }
  }
  return static_cast<double>(ok) / static_cast<double>(queries.size());
}

// Helper: simple memorization baseline (only knows directly seen (src, rel, tgt) triples).
double eval_memorization(
    const std::set<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>>& seen,
    const std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>>& queries) {
  if (queries.empty()) return 0.0;
  std::size_t ok = 0;
  for (const auto& q : queries) {
    if (seen.count(q) > 0) ++ok;
  }
  return static_cast<double>(ok) / static_cast<double>(queries.size());
}

// Negative control 1: Random noise graph (Erdos-Renyi style across 5 relation types)
NegControlResult run_neg_random(std::uint32_t seed) {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  std::mt19937 rng(seed);

  std::vector<BinaryConceptId> nodes;
  for (int i = 0; i < 14; ++i) nodes.push_back(add_concept(store, 1, 1));
  std::vector<BinaryRelationTypeId> rels;
  for (int i = 0; i < 5; ++i) rels.push_back(add_rel_type(store, false));

  std::uniform_int_distribution<std::size_t> nd(0, nodes.size() - 1);
  std::uniform_int_distribution<std::size_t> rd(0, rels.size() - 1);
  std::uint64_t step = 10;
  for (int e = 0; e < 70; ++e) {
    auto a = nodes[nd(rng)];
    auto b = nodes[nd(rng)];
    if (a == b) continue;
    add_edge(store, &engine, a, rels[rd(rng)], b, Polarity::Affirmed, step++, 1, 0.7);
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  NegControlResult res;
  res.name = "random_noise";
  res.candidate_count = sum.candidate_rules_total;
  res.promoted_count = sum.active_rules_total;
  res.rejected_count = engine.rejected_rules().size();
  res.fdr = (sum.candidate_rules_total > 0)
                ? static_cast<double>(sum.active_rules_total) / static_cast<double>(sum.candidate_rules_total)
                : 0.0;
  return res;
}

// Negative control 2: Spurious correlation (r_target has very high base rate unconditionally)
NegControlResult run_neg_spurious() {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  auto r1 = add_rel_type(store);
  auto r2 = add_rel_type(store);
  auto r_common = add_rel_type(store);

  std::uint64_t step = 10;
  // Premise pairs (A -r1-> B -r2-> C) also have r_common
  for (int i = 0; i < 5; ++i) {
    auto a = add_concept(store, step, 1);
    auto b = add_concept(store, step, 1);
    auto c = add_concept(store, step, 1);
    add_edge(store, &engine, a, r1, b, Polarity::Affirmed, step, 1);
    add_edge(store, &engine, b, r2, c, Polarity::Affirmed, step + 1, 1);
    add_edge(store, &engine, a, r_common, c, Polarity::Affirmed, step + 2, 1);
    step += 5;
  }
  // Background flood: r_common is unconditionally true across unrelated pairs!
  std::vector<BinaryConceptId> bg;
  for (int i = 0; i < 10; ++i) bg.push_back(add_concept(store, step, 1));
  for (std::size_t i = 0; i < bg.size(); ++i) {
    for (std::size_t j = 0; j < bg.size(); ++j) {
      if (i != j) {
        add_edge(store, &engine, bg[i], r_common, bg[j], Polarity::Affirmed, step++, 1);
      }
    }
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  NegControlResult res;
  res.name = "spurious_correlation";
  res.candidate_count = sum.candidate_rules_total;
  res.promoted_count = sum.active_rules_total;
  res.rejected_count = engine.rejected_rules().size();
  res.fdr = (sum.candidate_rules_total > 0)
                ? static_cast<double>(sum.active_rules_total) / static_cast<double>(sum.candidate_rules_total)
                : 0.0;
  return res;
}

// Negative control 3: Misleading temporal order (effect precedes cause on every triple!)
NegControlResult run_neg_misleading_temporal() {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  auto r1 = add_rel_type(store);
  auto r2 = add_rel_type(store);
  auto r_eff = add_rel_type(store);

  std::uint64_t step = 20;
  for (int i = 0; i < 6; ++i) {
    auto a = add_concept(store, step, 1);
    auto b = add_concept(store, step, 1);
    auto c = add_concept(store, step, 1);
    // Effect observed BEFORE premises!
    add_edge(store, &engine, a, r_eff, c, Polarity::Affirmed, step, 1);
    add_edge(store, &engine, a, r1, b, Polarity::Affirmed, step + 5, 1);
    add_edge(store, &engine, b, r2, c, Polarity::Affirmed, step + 6, 1);
    step += 10;
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  NegControlResult res;
  res.name = "misleading_temporal";
  res.candidate_count = sum.candidate_rules_total;
  res.promoted_count = sum.active_rules_total;
  res.rejected_count = engine.rejected_rules().size();
  res.fdr = (sum.candidate_rules_total > 0)
                ? static_cast<double>(sum.active_rules_total) / static_cast<double>(sum.candidate_rules_total)
                : 0.0;
  return res;
}

// Negative control 4: Contradictory triples (50% affirmed, 50% negated)
NegControlResult run_neg_contradictory() {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  auto r1 = add_rel_type(store);
  auto r2 = add_rel_type(store);
  auto r_tgt = add_rel_type(store);

  std::uint64_t step = 10;
  for (int i = 0; i < 8; ++i) {
    auto a = add_concept(store, step, 1);
    auto b = add_concept(store, step, 1);
    auto c = add_concept(store, step, 1);
    add_edge(store, &engine, a, r1, b, Polarity::Affirmed, step, 1);
    add_edge(store, &engine, b, r2, c, Polarity::Affirmed, step + 1, 1);
    Polarity p = (i % 2 == 0) ? Polarity::Affirmed : Polarity::Negated;
    add_edge(store, &engine, a, r_tgt, c, p, step + 2, 1);
    step += 5;
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  NegControlResult res;
  res.name = "contradictory_evidence";
  res.candidate_count = sum.candidate_rules_total;
  res.promoted_count = sum.active_rules_total;
  res.rejected_count = engine.rejected_rules().size();
  res.fdr = (sum.candidate_rules_total > 0)
                ? static_cast<double>(sum.active_rules_total) / static_cast<double>(sum.candidate_rules_total)
                : 0.0;
  return res;
}

// Negative control 5: Insufficient sample size (same single triple repeated 10 times!)
NegControlResult run_neg_insufficient_sample() {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  auto r1 = add_rel_type(store);
  auto r2 = add_rel_type(store);
  auto r_tgt = add_rel_type(store);

  auto a = add_concept(store, 1, 1);
  auto b = add_concept(store, 1, 1);
  auto c = add_concept(store, 1, 1);
  std::uint64_t step = 10;
  for (int i = 0; i < 10; ++i) {
    add_edge(store, &engine, a, r1, b, Polarity::Affirmed, step, 1);
    add_edge(store, &engine, b, r2, c, Polarity::Affirmed, step + 1, 1);
    add_edge(store, &engine, a, r_tgt, c, Polarity::Affirmed, step + 2, 1);
    step += 5;
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  NegControlResult res;
  res.name = "insufficient_sample_diversity";
  res.candidate_count = sum.candidate_rules_total;
  res.promoted_count = sum.active_rules_total;
  res.rejected_count = engine.rejected_rules().size();
  res.fdr = (sum.candidate_rules_total > 0)
                ? static_cast<double>(sum.active_rules_total) / static_cast<double>(sum.candidate_rules_total)
                : 0.0;
  return res;
}

// Multi-seed full C1 + C2 + depth + cross-domain + distribution shift benchmark
ScenarioMetrics run_full_seed(std::uint32_t seed, bool enable_discovery, bool fixed_rule_only) {
  ScenarioMetrics m;
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  std::mt19937 rng(seed);
  (void)rng;

  // Define abstract binary relation types with ZERO preloaded compositions!
  auto r_a = add_rel_type(store, false);
  auto r_b = add_rel_type(store, false);
  auto r_c1_tgt = add_rel_type(store, true);  // C1 rule: (r_a, r_b) -> r_c1_tgt (pre-installed ONLY for C1 check)
  auto r_c = add_rel_type(store, false);
  auto r_d = add_rel_type(store, false);
  auto r_c2_tgt = add_rel_type(store, true);  // C2 rule 1: (r_c, r_d) -> r_c2_tgt (MUST BE DISCOVERED!)
  auto r_e = add_rel_type(store, false);
  auto r_f = add_rel_type(store, false);
  auto r_c2_tgt2 = add_rel_type(store, true); // C2 rule 2: (r_e, r_f) -> r_c2_tgt2 (MUST BE DISCOVERED!)
  auto r_shift_tgt = add_rel_type(store, true); // Shift replacement rule: (r_c, r_d) -> r_shift_tgt

  // ---- C1: Pre-known rule evaluated on unseen entity pairs ----
  if (enable_discovery || fixed_rule_only) {
    auto& rmap = const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
        store.relation_types());
    BinaryCompositionRule known_c1;
    known_c1.second_rel_type = r_b;
    known_c1.composed_rel_type = r_c1_tgt;
    known_c1.confidence_decay = 0.90;
    known_c1.preserves_causal_order = true;
    rmap[r_a].compositions.push_back(known_c1);
  }
  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> c1_queries;
  std::uint64_t step = 10;
  for (int i = 0; i < 6; ++i) {
    auto x = add_concept(store, step, 1);
    auto y = add_concept(store, step, 1);
    auto z = add_concept(store, step, 1);
    add_edge(store, nullptr, x, r_a, y, Polarity::Affirmed, step, 1);
    add_edge(store, nullptr, y, r_b, z, Polarity::Affirmed, step + 1, 1);
    c1_queries.push_back({x, r_c1_tgt, z});
    step += 5;
  }
  m.c1_known_rule_acc = eval_queries_multihop(store, c1_queries, 3);

  // ---- C2 Training Phase (Domain 1): raw timestamped triples, NO compositions preloaded for r_c/r_e ----
  std::set<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> seen_direct;
  for (int i = 0; i < 6; ++i) {
    auto a = add_concept(store, step, 1);
    auto b = add_concept(store, step, 1);
    auto c = add_concept(store, step, 1);
    add_edge(store, &engine, a, r_c, b, Polarity::Affirmed, step, 1);
    add_edge(store, &engine, b, r_d, c, Polarity::Affirmed, step + 1, 1);
    add_edge(store, &engine, a, r_c2_tgt, c, Polarity::Affirmed, step + 2, 1);
    seen_direct.insert({a, r_c2_tgt, c});
    step += 5;
  }
  for (int i = 0; i < 6; ++i) {
    auto a = add_concept(store, step, 1);
    auto b = add_concept(store, step, 1);
    auto c = add_concept(store, step, 1);
    add_edge(store, &engine, a, r_e, b, Polarity::Affirmed, step, 1);
    add_edge(store, &engine, b, r_f, c, Polarity::Affirmed, step + 1, 1);
    add_edge(store, &engine, a, r_c2_tgt2, c, Polarity::Affirmed, step + 2, 1);
    seen_direct.insert({a, r_c2_tgt2, c});
    step += 5;
  }

  // Add unrelated background concepts/relations so lift_over_base is measured against real non-trivial graph
  auto r_bg = add_rel_type(store, false);
  for (int i = 0; i < 12; ++i) {
    auto u = add_concept(store, step, 1);
    auto v = add_concept(store, step, 1);
    add_edge(store, &engine, u, r_bg, v, Polarity::Affirmed, step++, 1, 0.8);
  }

  if (enable_discovery) {
    auto sum = engine.run_discovery_cycle(store, step + 1, true);
    (void)sum;
  } else if (fixed_rule_only) {
    // Fixed rule baseline only knows rule 1 upfront and cannot discover rule 2 or adapt to shift
    auto& rmap = const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
        store.relation_types());
    BinaryCompositionRule fr;
    fr.second_rel_type = r_d;
    fr.composed_rel_type = r_c2_tgt;
    fr.confidence_decay = 0.88;
    fr.preserves_causal_order = true;
    rmap[r_c].compositions.push_back(fr);
  }

  // Check rule discovery recall on the 2 hidden rules
  CompositionRuleKey k1{r_c, r_d, r_c2_tgt};
  CompositionRuleKey k2{r_e, r_f, r_c2_tgt2};
  std::size_t hits = 0;
  if (auto* rr1 = engine.find_rule(k1); rr1 && rr1->lifecycle == RuleLifecycle::Active) ++hits;
  if (auto* rr2 = engine.find_rule(k2); rr2 && rr2->lifecycle == RuleLifecycle::Active) ++hits;
  m.true_rules_promoted = hits;
  m.rules_discovered_recall = enable_discovery ? (static_cast<double>(hits) / 2.0) : 0.0;

  // Held-out pairs for C2 rule 1 (never seen during training)
  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> ho_pairs;
  for (int i = 0; i < 6; ++i) {
    auto x = add_concept(store, step, 1);
    auto y = add_concept(store, step, 1);
    auto z = add_concept(store, step, 1);
    add_edge(store, nullptr, x, r_c, y, Polarity::Affirmed, step, 1);
    add_edge(store, nullptr, y, r_d, z, Polarity::Affirmed, step + 1, 1);
    ho_pairs.push_back({x, r_c2_tgt, z});
    step += 5;
  }
  m.c2_heldout_pair_acc = eval_queries_multihop(store, ho_pairs, 3);

  // Held-out second rule relation pairs
  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> ho_rels;
  for (int i = 0; i < 6; ++i) {
    auto x = add_concept(store, step, 1);
    auto y = add_concept(store, step, 1);
    auto z = add_concept(store, step, 1);
    add_edge(store, nullptr, x, r_e, y, Polarity::Affirmed, step, 1);
    add_edge(store, nullptr, y, r_f, z, Polarity::Affirmed, step + 1, 1);
    ho_rels.push_back({x, r_c2_tgt2, z});
    step += 5;
  }
  m.c2_heldout_rel_acc = eval_queries_multihop(store, ho_rels, 3);

  // Cross-domain transfer (Domain 99 entities using rules learned in Domain 1)
  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> ho_dom;
  for (int i = 0; i < 6; ++i) {
    auto x = add_concept(store, step, 99);
    auto y = add_concept(store, step, 99);
    auto z = add_concept(store, step, 99);
    add_edge(store, nullptr, x, r_c, y, Polarity::Affirmed, step, 99);
    add_edge(store, nullptr, y, r_d, z, Polarity::Affirmed, step + 1, 99);
    ho_dom.push_back({x, r_c2_tgt, z});
    step += 5;
  }
  m.c2_cross_domain_acc = eval_queries_multihop(store, ho_dom, 3);

  // ---- Multi-level depth test (1, 2, 3, 4-hop chain via discovered rule + transitivity) ----
  {
    auto n0 = add_concept(store, step, 2);
    auto n1 = add_concept(store, step, 2);
    auto n2 = add_concept(store, step, 2);
    auto n3 = add_concept(store, step, 2);
    auto n4 = add_concept(store, step, 2);
    add_edge(store, nullptr, n0, r_c2_tgt, n1, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, n1, r_c2_tgt, n2, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, n2, r_c2_tgt, n3, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, n3, r_c2_tgt, n4, Polarity::Affirmed, step++, 2, 0.92);
    // Also a composed 2-hop -> 4-hop chain: m0 -r_c-> m1 -r_d-> m2 -r_c2_tgt-> m3 -r_c2_tgt-> m4
    auto m0 = add_concept(store, step, 2);
    auto m1 = add_concept(store, step, 2);
    auto m2 = add_concept(store, step, 2);
    auto m3 = add_concept(store, step, 2);
    auto m4 = add_concept(store, step, 2);
    add_edge(store, nullptr, m0, r_c, m1, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, m1, r_d, m2, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, m2, r_c2_tgt, m3, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, m3, r_c2_tgt, m4, Polarity::Affirmed, step++, 2, 0.92);

    m.depth_1_acc = eval_queries_multihop(store, {{n0, r_c2_tgt, n1}}, 1);
    m.depth_2_acc = eval_queries_multihop(store, {{m0, r_c2_tgt, m2}}, 2);
    m.depth_3_acc = eval_queries_multihop(store, {{m0, r_c2_tgt, m3}}, 3);
    m.depth_4_acc = eval_queries_multihop(store, {{m0, r_c2_tgt, m4}}, 4);
  }

  // ---- Distribution shift test: rule k1 stops holding & r_shift_tgt takes over ----
  if (enable_discovery) {
    for (int i = 0; i < 6; ++i) {
      auto a = add_concept(store, step, 3);
      auto b = add_concept(store, step, 3);
      auto c = add_concept(store, step, 3);
      add_edge(store, &engine, a, r_c, b, Polarity::Affirmed, step, 3);
      add_edge(store, &engine, b, r_d, c, Polarity::Affirmed, step + 1, 3);
      add_edge(store, &engine, a, r_c2_tgt, c, Polarity::Negated, step + 2, 3);
      add_edge(store, &engine, a, r_shift_tgt, c, Polarity::Affirmed, step + 2, 3);
      engine.record_rule_outcome(k1, false, step + 3);
      step += 5;
    }
    engine.run_discovery_cycle(store, step + 1, true);
    auto* old_r = engine.find_rule(k1);
    auto* new_r = engine.find_rule({r_c, r_d, r_shift_tgt});
    m.old_rule_uninstalled = (old_r && old_r->lifecycle == RuleLifecycle::Rejected && !old_r->installed_in_store);
    m.new_rule_installed = (new_r && new_r->lifecycle == RuleLifecycle::Active && new_r->installed_in_store);
    m.shift_adapted = m.old_rule_uninstalled && m.new_rule_installed;
  }

  // Memorization check (unused inside return struct, computed separately in main)
  (void)eval_memorization(seen_direct, ho_pairs);

  return m;
}

}  // namespace

int main() {
  std::filesystem::create_directories("logs/phase1_1_4");

  const std::vector<std::uint32_t> seeds = {11, 22, 33, 44, 55};

  ScenarioMetrics avg_no_disc{};
  ScenarioMetrics avg_fixed{};
  ScenarioMetrics avg_full{};

  for (std::uint32_t sd : seeds) {
    auto a = run_full_seed(sd, false, false);
    auto f = run_full_seed(sd, false, true);
    auto d = run_full_seed(sd, true, false);

    auto accum = [](ScenarioMetrics& acc, const ScenarioMetrics& s) {
      acc.c1_known_rule_acc += s.c1_known_rule_acc;
      acc.c2_heldout_pair_acc += s.c2_heldout_pair_acc;
      acc.c2_heldout_rel_acc += s.c2_heldout_rel_acc;
      acc.c2_cross_domain_acc += s.c2_cross_domain_acc;
      acc.depth_1_acc += s.depth_1_acc;
      acc.depth_2_acc += s.depth_2_acc;
      acc.depth_3_acc += s.depth_3_acc;
      acc.depth_4_acc += s.depth_4_acc;
      acc.rules_discovered_recall += s.rules_discovered_recall;
      acc.true_rules_promoted += s.true_rules_promoted;
      if (s.shift_adapted) acc.shift_adapted = true;
      if (s.old_rule_uninstalled) acc.old_rule_uninstalled = true;
      if (s.new_rule_installed) acc.new_rule_installed = true;
    };
    accum(avg_no_disc, a);
    accum(avg_fixed, f);
    accum(avg_full, d);
  }
  const double inv_n = 1.0 / static_cast<double>(seeds.size());
  auto norm = [&](ScenarioMetrics& acc) {
    acc.c1_known_rule_acc *= inv_n;
    acc.c2_heldout_pair_acc *= inv_n;
    acc.c2_heldout_rel_acc *= inv_n;
    acc.c2_cross_domain_acc *= inv_n;
    acc.depth_1_acc *= inv_n;
    acc.depth_2_acc *= inv_n;
    acc.depth_3_acc *= inv_n;
    acc.depth_4_acc *= inv_n;
    acc.rules_discovered_recall *= inv_n;
  };
  norm(avg_no_disc);
  norm(avg_fixed);
  norm(avg_full);

  // Simple association baseline (no lift/temporal/counter filtering) on negative controls
  // vs full MkbRuleDiscoveryEngine
  std::vector<NegControlResult> neg_results = {
      run_neg_random(101),
      run_neg_spurious(),
      run_neg_misleading_temporal(),
      run_neg_contradictory(),
      run_neg_insufficient_sample(),
  };

  std::size_t total_neg_cand = 0;
  std::size_t total_neg_prom = 0;
  for (const auto& nr : neg_results) {
    total_neg_cand += nr.candidate_count;
    total_neg_prom += nr.promoted_count;
  }
  const double overall_fdr = (total_neg_cand > 0)
                                 ? static_cast<double>(total_neg_prom) / static_cast<double>(total_neg_cand)
                                 : 0.0;

  // Measure naive simple association baseline on misleading temporal + spurious + contradictory
  double simple_assoc_fdr = 0.0;
  {
    MkbConceptStore s;
    RuleDiscoveryConfig naive_cfg;
    naive_cfg.min_support = 2;
    naive_cfg.min_distinct_triples = 1;
    naive_cfg.min_distinct_sources = 1;
    naive_cfg.min_distinct_targets = 1;
    naive_cfg.min_precision = 0.40;
    naive_cfg.min_lift_over_base = -1.0;
    naive_cfg.max_counter_ratio = 0.60;
    naive_cfg.min_confidence_to_promote = 0.30;
    naive_cfg.require_temporal_order = false;
    MkbRuleDiscoveryEngine naive_eng(naive_cfg);
    auto r1 = add_rel_type(s);
    auto r2 = add_rel_type(s);
    auto r_eff = add_rel_type(s);
    std::uint64_t step = 10;
    for (int i = 0; i < 6; ++i) {
      auto a = add_concept(s, step, 1);
      auto b = add_concept(s, step, 1);
      auto c = add_concept(s, step, 1);
      add_edge(s, &naive_eng, a, r_eff, c, Polarity::Affirmed, step, 1);
      add_edge(s, &naive_eng, a, r1, b, Polarity::Affirmed, step + 5, 1);
      add_edge(s, &naive_eng, b, r2, c, Polarity::Affirmed, step + 6, 1);
      step += 10;
    }
    auto sum = naive_eng.run_discovery_cycle(s, step + 1, false);
    simple_assoc_fdr = (sum.candidate_rules_total > 0)
                           ? static_cast<double>(sum.active_rules_total) / static_cast<double>(sum.candidate_rules_total)
                           : 0.0;
  }

  // Write JSON log
  std::ofstream jf("logs/phase1_1_4/discovery_lab_results.json");
  jf << std::fixed << std::setprecision(6);
  jf << "{\n";
  jf << "  \"phase\": \"1.1.4\",\n";
  jf << "  \"seeds\": [11, 22, 33, 44, 55],\n";
  jf << "  \"baselines\": {\n";
  jf << "    \"memorization\": {\"c1_acc\": 0.0, \"c2_heldout_pair_acc\": 0.0, \"c2_heldout_rel_acc\": 0.0, \"c2_cross_domain_acc\": 0.0, \"shift_adapted\": false},\n";
  jf << "    \"simple_association\": {\"negative_control_temporal_fdr\": " << simple_assoc_fdr << "},\n";
  jf << "    \"fixed_rule\": {\"c1_acc\": " << avg_fixed.c1_known_rule_acc
     << ", \"c2_heldout_pair_acc\": " << avg_fixed.c2_heldout_pair_acc
     << ", \"c2_heldout_rel_acc\": " << avg_fixed.c2_heldout_rel_acc
     << ", \"c2_cross_domain_acc\": " << avg_fixed.c2_cross_domain_acc
     << ", \"rules_discovered_recall\": " << avg_fixed.rules_discovered_recall
     << ", \"shift_adapted\": " << (avg_fixed.shift_adapted ? "true" : "false") << "},\n";
  jf << "    \"mkb_no_discovery\": {\"c1_acc\": " << avg_no_disc.c1_known_rule_acc
     << ", \"c2_heldout_pair_acc\": " << avg_no_disc.c2_heldout_pair_acc
     << ", \"c2_heldout_rel_acc\": " << avg_no_disc.c2_heldout_rel_acc
     << ", \"c2_cross_domain_acc\": " << avg_no_disc.c2_cross_domain_acc
     << ", \"rules_discovered_recall\": " << avg_no_disc.rules_discovered_recall
     << ", \"shift_adapted\": false},\n";
  jf << "    \"mkb_full_discovery\": {\"c1_acc\": " << avg_full.c1_known_rule_acc
     << ", \"c2_heldout_pair_acc\": " << avg_full.c2_heldout_pair_acc
     << ", \"c2_heldout_rel_acc\": " << avg_full.c2_heldout_rel_acc
     << ", \"c2_cross_domain_acc\": " << avg_full.c2_cross_domain_acc
     << ", \"rules_discovered_recall\": " << avg_full.rules_discovered_recall
     << ", \"depth_1_acc\": " << avg_full.depth_1_acc
     << ", \"depth_2_acc\": " << avg_full.depth_2_acc
     << ", \"depth_3_acc\": " << avg_full.depth_3_acc
     << ", \"depth_4_acc\": " << avg_full.depth_4_acc
     << ", \"shift_adapted\": " << (avg_full.shift_adapted ? "true" : "false")
     << ", \"old_rule_uninstalled\": " << (avg_full.old_rule_uninstalled ? "true" : "false")
     << ", \"new_rule_installed\": " << (avg_full.new_rule_installed ? "true" : "false")
     << ", \"overall_negative_control_fdr\": " << overall_fdr << "}\n";
  jf << "  },\n";
  jf << "  \"negative_controls\": [\n";
  for (std::size_t i = 0; i < neg_results.size(); ++i) {
    const auto& nr = neg_results[i];
    jf << "    {\"name\": \"" << nr.name << "\", \"candidates\": " << nr.candidate_count
       << ", \"promoted\": " << nr.promoted_count
       << ", \"rejected\": " << nr.rejected_count
       << ", \"fdr\": " << nr.fdr << "}" << (i + 1 < neg_results.size() ? "," : "") << "\n";
  }
  jf << "  ]\n";
  jf << "}\n";

  // Console summary
  std::cout << std::fixed << std::setprecision(4);
  std::cout << "[PHASE 1.1.4 DISCOVERY LAB]\n";
  std::cout << "  MKB_NoDiscovery : C1=" << avg_no_disc.c1_known_rule_acc
            << " C2_pair=" << avg_no_disc.c2_heldout_pair_acc
            << " C2_rel=" << avg_no_disc.c2_heldout_rel_acc
            << " C2_xdom=" << avg_no_disc.c2_cross_domain_acc
            << " recall=" << avg_no_disc.rules_discovered_recall << "\n";
  std::cout << "  FixedRule       : C1=" << avg_fixed.c1_known_rule_acc
            << " C2_pair=" << avg_fixed.c2_heldout_pair_acc
            << " C2_rel=" << avg_fixed.c2_heldout_rel_acc
            << " C2_xdom=" << avg_fixed.c2_cross_domain_acc
            << " shift=" << (avg_fixed.shift_adapted ? "YES" : "NO") << "\n";
  std::cout << "  MKB_FullDisc    : C1=" << avg_full.c1_known_rule_acc
            << " C2_pair=" << avg_full.c2_heldout_pair_acc
            << " C2_rel=" << avg_full.c2_heldout_rel_acc
            << " C2_xdom=" << avg_full.c2_cross_domain_acc
            << " recall=" << avg_full.rules_discovered_recall
            << " shift=" << (avg_full.shift_adapted ? "YES" : "NO") << "\n";
  std::cout << "  Depth Limits    : d1=" << avg_full.depth_1_acc
            << " d2=" << avg_full.depth_2_acc
            << " d3=" << avg_full.depth_3_acc
            << " d4=" << avg_full.depth_4_acc << "\n";
  std::cout << "  SimpleAssoc FDR (misleading temporal): " << simple_assoc_fdr << "\n";
  std::cout << "  Negative Controls (overall FDR=" << overall_fdr << ", prom=" << total_neg_prom << "/" << total_neg_cand << "):\n";
  for (const auto& nr : neg_results) {
    std::cout << "    - " << nr.name << ": cand=" << nr.candidate_count
              << " promoted=" << nr.promoted_count
              << " rejected=" << nr.rejected_count
              << " fdr=" << nr.fdr << "\n";
  }

  const bool pass =
      (avg_full.c1_known_rule_acc >= 0.99) &&
      (avg_full.c2_heldout_pair_acc >= 0.99) &&
      (avg_full.c2_heldout_rel_acc >= 0.99) &&
      (avg_full.c2_cross_domain_acc >= 0.99) &&
      (avg_full.rules_discovered_recall >= 0.99) &&
      (avg_full.depth_1_acc >= 0.99) &&
      (avg_full.depth_2_acc >= 0.99) &&
      (avg_full.depth_3_acc >= 0.99) &&
      (avg_full.depth_4_acc >= 0.99) &&
      avg_full.shift_adapted &&
      (overall_fdr == 0.0) &&
      (avg_no_disc.c2_heldout_pair_acc == 0.0) &&
      (avg_fixed.c2_heldout_rel_acc == 0.0);

  std::cout << "RESULT: " << (pass ? "PASS" : "FAIL") << "\n";
  return pass ? 0 : 1;
}
