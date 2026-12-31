#include "redqueen/core/fingerprint.hpp"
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
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace redqueen::mkb;

namespace {

struct EvalStats {
  double accuracy = 0.0;
  double precision = 0.0;
  double recall = 0.0;
  std::size_t tp = 0;
  std::size_t fp = 0;
  std::size_t fn = 0;
  std::size_t tn = 0;
};

struct ScenarioMetrics {
  std::uint32_t seed = 0;
  std::uint64_t dataset_fp = 0;
  std::size_t train_triples = 0;
  std::size_t bg_edges = 0;
  std::size_t recomb_test_count = 0;
  std::size_t rel_disc_test_count = 0;

  double c1_known_rule_acc = 0.0;
  double c2_heldout_pair_acc = 0.0;
  double c2_heldout_rel_acc = 0.0;
  double c2_cross_domain_acc = 0.0;
  double abstention_acc = 0.0;
  double depth_1_acc = 0.0;
  double depth_2_acc = 0.0;
  double depth_3_acc = 0.0;
  double depth_4_acc = 0.0;
  double rules_discovered_recall = 0.0;
  EvalStats heldout_eval{};
  bool shift_adapted = false;
  bool old_rule_uninstalled = false;
  bool new_rule_installed = false;
  std::size_t true_rules_promoted = 0;
};

struct MemorizationMetrics {
  double seen_acc = 0.0;
  double c1_acc = 0.0;
  double heldout_pair_acc = 0.0;
  double heldout_rel_acc = 0.0;
  double cross_domain_acc = 0.0;
  double precision = 0.0;
  double recall = 0.0;
  std::size_t tp = 0;
  std::size_t fp = 0;
  std::size_t fn = 0;
};

struct NegControlResult {
  std::string name;
  std::uint32_t seed = 0;
  std::size_t promoted_count = 0;
  std::size_t candidate_count = 0;
  std::size_t rejected_count = 0;
  double fdr = 0.0;
  std::size_t simple_assoc_promoted = 0;
  std::size_t simple_assoc_candidates = 0;
  double simple_assoc_fdr = 0.0;
};

void fnv_mix(std::uint64_t& h, std::uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) {
    h ^= (v >> (b * 8)) & 0xFFULL;
    h *= 1099511628211ULL;
  }
}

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
              double conf,
              std::uint64_t* dataset_fp_opt = nullptr) {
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
  if (dataset_fp_opt) {
    fnv_mix(*dataset_fp_opt, src);
    fnv_mix(*dataset_fp_opt, rtid);
    fnv_mix(*dataset_fp_opt, tgt);
    fnv_mix(*dataset_fp_opt, static_cast<std::uint64_t>(pol));
    fnv_mix(*dataset_fp_opt, step);
  }
}

EvalStats eval_queries_with_negatives(
    const MkbConceptStore& store,
    const std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>>& pos_q,
    const std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>>& neg_q,
    std::size_t max_depth) {
  EvalStats es;
  for (const auto& [src, rel, tgt] : pos_q) {
    auto res = MkbCognitiveEngine::reason_multihop(store, src, tgt, rel, max_depth, 128, 0.20);
    const bool pred_pos = res.path_found && res.inferred_relation_type == rel && !res.conflict_detected;
    if (pred_pos) ++es.tp;
    else ++es.fn;
  }
  for (const auto& [src, rel, tgt] : neg_q) {
    auto res = MkbCognitiveEngine::reason_multihop(store, src, tgt, rel, max_depth, 128, 0.20);
    const bool pred_pos = res.path_found && res.inferred_relation_type == rel && !res.conflict_detected;
    if (pred_pos) ++es.fp;
    else ++es.tn;
  }
  const std::size_t tot = es.tp + es.tn + es.fp + es.fn;
  es.accuracy = tot ? static_cast<double>(es.tp + es.tn) / static_cast<double>(tot) : 0.0;
  es.precision = (es.tp + es.fp) ? static_cast<double>(es.tp) / static_cast<double>(es.tp + es.fp) : 0.0;
  es.recall = (es.tp + es.fn) ? static_cast<double>(es.tp) / static_cast<double>(es.tp + es.fn) : 0.0;
  return es;
}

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

// Naive co-occurrence baseline ("SimpleAssociation"): promotes any (r1, r2 -> r_tgt) pattern
// observed at support >= 2 on positive triples without temporal ordering, lift, diversity,
// or contradiction gates. Serves as calibrated positive-rate comparator on negative controls.
std::pair<std::size_t, std::size_t> eval_simple_association(const MkbConceptStore& store) {
  std::map<std::tuple<BinaryRelationTypeId, BinaryRelationTypeId, BinaryRelationTypeId>, std::size_t> counts;
  const auto& rels = store.relations();
  for (const auto& [id1, r1] : rels) {
    (void)id1;
    if (!r1.active || r1.polarity != Polarity::Affirmed) continue;
    for (const auto& [id2, r2] : rels) {
      (void)id2;
      if (!r2.active || r2.polarity != Polarity::Affirmed) continue;
      if (r1.target_concept_id != r2.source_concept_id) continue;
      for (const auto& [idt, rt] : rels) {
        (void)idt;
        if (!rt.active || rt.polarity != Polarity::Affirmed) continue;
        if (rt.source_concept_id == r1.source_concept_id &&
            rt.target_concept_id == r2.target_concept_id &&
            !(rt.relation_type_id == r1.relation_type_id && rt.target_concept_id == r1.target_concept_id)) {
          counts[{r1.relation_type_id, r2.relation_type_id, rt.relation_type_id}]++;
        }
      }
    }
  }
  std::size_t cand = counts.size();
  std::size_t prom = 0;
  for (const auto& [k, c] : counts) {
    (void)k;
    if (c >= 2) ++prom;
  }
  return {prom, cand};
}

NegControlResult make_neg_res(const std::string& name, std::uint32_t seed,
                              const MkbConceptStore& store,
                              const MkbRuleDiscoveryEngine& engine,
                              const RuleDiscoveryCycleSummary& sum) {
  auto [sa_prom, sa_cand] = eval_simple_association(store);
  NegControlResult res{
      name,
      seed,
      sum.active_rules_total,
      sum.candidate_rules_total,
      engine.rejected_rules().size(),
      sum.candidate_rules_total
          ? static_cast<double>(sum.active_rules_total) / static_cast<double>(sum.candidate_rules_total)
          : 0.0,
      sa_prom,
      sa_cand,
      sa_cand ? static_cast<double>(sa_prom) / static_cast<double>(sa_cand) : 0.0};
  return res;
}

NegControlResult run_neg_random(std::uint32_t seed) {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  std::mt19937 rng(seed);
  std::size_t n_nodes = 12 + (rng() % 7);
  std::size_t n_edges = 60 + (rng() % 30);
  std::vector<BinaryConceptId> nodes;
  for (std::size_t i = 0; i < n_nodes; ++i) nodes.push_back(add_concept(store, 1, 1));
  std::vector<BinaryRelationTypeId> rels;
  for (int i = 0; i < 5; ++i) rels.push_back(add_rel_type(store, false));
  std::uniform_int_distribution<std::size_t> nd(0, nodes.size() - 1);
  std::uniform_int_distribution<std::size_t> rd(0, rels.size() - 1);
  std::uniform_real_distribution<double> cd(0.55, 0.92);
  std::uint64_t step = 10;
  for (std::size_t e = 0; e < n_edges; ++e) {
    auto a = nodes[nd(rng)], b = nodes[nd(rng)];
    if (a == b) continue;
    add_edge(store, &engine, a, rels[rd(rng)], b, Polarity::Affirmed, step++, 1, cd(rng));
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  return make_neg_res("random_noise", seed, store, engine, sum);
}

NegControlResult run_neg_spurious(std::uint32_t seed) {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  std::mt19937 rng(seed);
  auto r1 = add_rel_type(store), r2 = add_rel_type(store), r_common = add_rel_type(store);
  std::uint64_t step = 10;
  const int np = 5 + static_cast<int>(rng() % 4);
  for (int i = 0; i < np; ++i) {
    auto a = add_concept(store, step, 1), b = add_concept(store, step, 1), c = add_concept(store, step, 1);
    add_edge(store, &engine, a, r1, b, Polarity::Affirmed, step, 1, 0.88);
    add_edge(store, &engine, b, r2, c, Polarity::Affirmed, step + 1, 1, 0.88);
    add_edge(store, &engine, a, r_common, c, Polarity::Affirmed, step + 2, 1, 0.88);
    step += 5;
  }
  std::vector<BinaryConceptId> bg;
  for (int i = 0; i < 10; ++i) bg.push_back(add_concept(store, step, 1));
  for (std::size_t i = 0; i < bg.size(); ++i) {
    for (std::size_t j = 0; j < bg.size(); ++j) {
      if (i != j && (rng() % 10) < 8) {
        add_edge(store, &engine, bg[i], r_common, bg[j], Polarity::Affirmed, step++, 1, 0.85);
      }
    }
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  return make_neg_res("spurious_correlation", seed, store, engine, sum);
}

NegControlResult run_neg_misleading_temporal(std::uint32_t seed) {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  std::mt19937 rng(seed);
  auto r1 = add_rel_type(store), r2 = add_rel_type(store), r_eff = add_rel_type(store);
  std::uint64_t step = 20;
  const int n = 6 + static_cast<int>(rng() % 4);
  for (int i = 0; i < n; ++i) {
    auto a = add_concept(store, step, 1), b = add_concept(store, step, 1), c = add_concept(store, step, 1);
    add_edge(store, &engine, a, r_eff, c, Polarity::Affirmed, step, 1, 0.90);
    add_edge(store, &engine, a, r1, b, Polarity::Affirmed, step + 3 + (rng() % 4), 1, 0.90);
    add_edge(store, &engine, b, r2, c, Polarity::Affirmed, step + 8, 1, 0.90);
    step += 10;
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  return make_neg_res("misleading_temporal", seed, store, engine, sum);
}

NegControlResult run_neg_contradictory(std::uint32_t seed) {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  std::mt19937 rng(seed);
  auto r1 = add_rel_type(store), r2 = add_rel_type(store), r_tgt = add_rel_type(store);
  std::uint64_t step = 10;
  for (int i = 0; i < 8 + static_cast<int>(rng() % 4); ++i) {
    auto a = add_concept(store, step, 1), b = add_concept(store, step, 1), c = add_concept(store, step, 1);
    add_edge(store, &engine, a, r1, b, Polarity::Affirmed, step, 1, 0.88);
    add_edge(store, &engine, b, r2, c, Polarity::Affirmed, step + 1, 1, 0.88);
    Polarity p = (i % 2 == 0) ? Polarity::Affirmed : Polarity::Negated;
    add_edge(store, &engine, a, r_tgt, c, p, step + 2, 1, 0.88);
    step += 5;
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  return make_neg_res("contradictory_evidence", seed, store, engine, sum);
}

NegControlResult run_neg_insufficient_sample(std::uint32_t seed) {
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  auto r1 = add_rel_type(store), r2 = add_rel_type(store), r_tgt = add_rel_type(store);
  auto a = add_concept(store, 1, 1), b = add_concept(store, 1, 1), c = add_concept(store, 1, 1);
  std::uint64_t step = 10;
  const int n = 8 + static_cast<int>(seed % 5);
  for (int i = 0; i < n; ++i) {
    add_edge(store, &engine, a, r1, b, Polarity::Affirmed, step, 1, 0.90);
    add_edge(store, &engine, b, r2, c, Polarity::Affirmed, step + 1, 1, 0.90);
    add_edge(store, &engine, a, r_tgt, c, Polarity::Affirmed, step + 2, 1, 0.90);
    step += 5;
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  return make_neg_res("insufficient_sample_diversity", seed, store, engine, sum);
}

std::pair<ScenarioMetrics, MemorizationMetrics> run_full_seed(
    std::uint32_t seed, bool enable_discovery, bool fixed_rule_only) {
  ScenarioMetrics m;
  MemorizationMetrics mem;
  m.seed = seed;
  m.dataset_fp = 14695981039346656037ULL;

  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  std::mt19937 rng(seed);
  std::uniform_int_distribution<std::size_t> d_train(6, 9);
  std::uniform_int_distribution<std::size_t> d_test(6, 8);
  std::uniform_int_distribution<std::size_t> d_bg(12, 20);
  std::uniform_int_distribution<std::uint64_t> d_gap(1, 3);
  std::uniform_real_distribution<double> d_conf(0.82, 0.96);

  const std::size_t n_train_r1 = d_train(rng);
  const std::size_t n_train_r2 = d_train(rng);
  const std::size_t n_test_recomb = d_test(rng);
  const std::size_t n_test_rel = d_test(rng);
  const std::size_t n_bg = d_bg(rng);
  m.bg_edges = n_bg;
  m.recomb_test_count = n_test_recomb;
  m.rel_disc_test_count = n_test_rel;

  auto r_a = add_rel_type(store, false);
  auto r_b = add_rel_type(store, false);
  auto r_c1_tgt = add_rel_type(store, true);   // Pre-registered rule (Concept-Pair Recombination)
  auto r_c = add_rel_type(store, false);
  auto r_d = add_rel_type(store, false);
  auto r_c2_tgt = add_rel_type(store, true);   // Unseen Rule 1 (MUST BE DISCOVERED)
  auto r_e = add_rel_type(store, false);
  auto r_f = add_rel_type(store, false);
  auto r_c2_tgt2 = add_rel_type(store, true);  // Unseen Rule 2 (MUST BE DISCOVERED)
  auto r_decoy = add_rel_type(store, false);   // Decoy relation type
  auto r_shift_tgt = add_rel_type(store, true);

  // ---- Held-Out Concept-Pair Recombination (pre-registered r_a o r_b -> r_c1_tgt) ----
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
  std::set<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> seen_direct;
  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> c1_queries;
  std::uint64_t step = 10;
  for (std::size_t i = 0; i < n_test_recomb; ++i) {
    auto x = add_concept(store, step, 1);
    auto y = add_concept(store, step, 1);
    auto z = add_concept(store, step, 1);
    add_edge(store, nullptr, x, r_a, y, Polarity::Affirmed, step, 1, d_conf(rng), &m.dataset_fp);
    add_edge(store, nullptr, y, r_b, z, Polarity::Affirmed, step + d_gap(rng), 1, d_conf(rng), &m.dataset_fp);
    c1_queries.push_back({x, r_c1_tgt, z});
    step += 5;
  }
  m.c1_known_rule_acc = eval_queries_multihop(store, c1_queries, 3);
  mem.c1_acc = eval_memorization(seen_direct, c1_queries);

  // ---- Observational Training Phase (zero preloaded compositions for r_c/r_e) ----
  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> seen_eval_queries;
  for (std::size_t i = 0; i < n_train_r1; ++i) {
    auto a = add_concept(store, step, 1);
    auto b = add_concept(store, step, 1);
    auto c = add_concept(store, step, 1);
    const std::uint64_t g1 = d_gap(rng);
    const std::uint64_t g2 = d_gap(rng);
    add_edge(store, &engine, a, r_c, b, Polarity::Affirmed, step, 1, d_conf(rng), &m.dataset_fp);
    add_edge(store, &engine, b, r_d, c, Polarity::Affirmed, step + g1, 1, d_conf(rng), &m.dataset_fp);
    add_edge(store, &engine, a, r_c2_tgt, c, Polarity::Affirmed, step + g1 + g2, 1, d_conf(rng), &m.dataset_fp);
    seen_direct.insert({a, r_c2_tgt, c});
    seen_eval_queries.push_back({a, r_c2_tgt, c});
    // Add distractor/decoy edge on some training nodes
    if ((rng() % 2) == 0) {
      auto dec = add_concept(store, step, 1);
      add_edge(store, &engine, a, r_decoy, dec, Polarity::Affirmed, step + g1, 1, 0.70, &m.dataset_fp);
    }
    step += 6;
  }
  for (std::size_t i = 0; i < n_train_r2; ++i) {
    auto a = add_concept(store, step, 1);
    auto b = add_concept(store, step, 1);
    auto c = add_concept(store, step, 1);
    const std::uint64_t g1 = d_gap(rng);
    const std::uint64_t g2 = d_gap(rng);
    add_edge(store, &engine, a, r_e, b, Polarity::Affirmed, step, 1, d_conf(rng), &m.dataset_fp);
    add_edge(store, &engine, b, r_f, c, Polarity::Affirmed, step + g1, 1, d_conf(rng), &m.dataset_fp);
    add_edge(store, &engine, a, r_c2_tgt2, c, Polarity::Affirmed, step + g1 + g2, 1, d_conf(rng), &m.dataset_fp);
    seen_direct.insert({a, r_c2_tgt2, c});
    seen_eval_queries.push_back({a, r_c2_tgt2, c});
    step += 6;
  }
  // Background distractor edges (vary across seeds)
  auto r_bg = add_rel_type(store, false);
  for (std::size_t i = 0; i < n_bg; ++i) {
    auto u = add_concept(store, step, 1);
    auto v = add_concept(store, step, 1);
    add_edge(store, &engine, u, (i % 2 == 0) ? r_bg : r_decoy, v, Polarity::Affirmed, step++, 1, d_conf(rng), &m.dataset_fp);
  }
  m.train_triples = store.relations().size();

  if (enable_discovery) {
    (void)engine.run_discovery_cycle(store, step + 1, true);
  } else if (fixed_rule_only) {
    auto& rmap = const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
        store.relation_types());
    BinaryCompositionRule fr;
    fr.second_rel_type = r_d;
    fr.composed_rel_type = r_c2_tgt;
    fr.confidence_decay = 0.88;
    fr.preserves_causal_order = true;
    rmap[r_c].compositions.push_back(fr);
  }

  CompositionRuleKey k1{r_c, r_d, r_c2_tgt};
  CompositionRuleKey k2{r_e, r_f, r_c2_tgt2};
  std::size_t hits = 0;
  if (auto* rr1 = engine.find_rule(k1); rr1 && rr1->lifecycle == RuleLifecycle::Active) ++hits;
  if (auto* rr2 = engine.find_rule(k2); rr2 && rr2->lifecycle == RuleLifecycle::Active) ++hits;
  m.true_rules_promoted = hits;
  m.rules_discovered_recall = enable_discovery ? (static_cast<double>(hits) / 2.0) : 0.0;

  // Held-out pairs & negative decoy queries (zero entity overlap with train!)
  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> ho_pairs, ho_neg;
  for (std::size_t i = 0; i < n_test_recomb; ++i) {
    auto x = add_concept(store, step, 1);
    auto y = add_concept(store, step, 1);
    auto z = add_concept(store, step, 1);
    auto z_decoy = add_concept(store, step, 1);
    add_edge(store, nullptr, x, r_c, y, Polarity::Affirmed, step, 1, d_conf(rng), &m.dataset_fp);
    add_edge(store, nullptr, y, r_d, z, Polarity::Affirmed, step + 1, 1, d_conf(rng), &m.dataset_fp);
    add_edge(store, nullptr, y, r_decoy, z_decoy, Polarity::Affirmed, step + 1, 1, d_conf(rng), &m.dataset_fp);
    ho_pairs.push_back({x, r_c2_tgt, z});
    ho_neg.push_back({x, r_c2_tgt, z_decoy});
    step += 5;
  }
  m.c2_heldout_pair_acc = eval_queries_multihop(store, ho_pairs, 3);
  mem.heldout_pair_acc = eval_memorization(seen_direct, ho_pairs);
  mem.seen_acc = eval_memorization(seen_direct, seen_eval_queries);

  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> ho_rels, abst_queries;
  for (std::size_t i = 0; i < n_test_rel; ++i) {
    auto x = add_concept(store, step, 1);
    auto y = add_concept(store, step, 1);
    auto z = add_concept(store, step, 1);
    add_edge(store, nullptr, x, r_e, y, Polarity::Affirmed, step, 1, d_conf(rng), &m.dataset_fp);
    add_edge(store, nullptr, y, r_f, z, Polarity::Affirmed, step + 1, 1, d_conf(rng), &m.dataset_fp);
    ho_rels.push_back({x, r_c2_tgt2, z});
    // Incomplete evidence probe: x -r_e-> y with missing second hop -> must abstain!
    abst_queries.push_back({x, r_c2_tgt2, y});
    step += 5;
  }
  m.c2_heldout_rel_acc = eval_queries_multihop(store, ho_rels, 3);
  mem.heldout_rel_acc = eval_memorization(seen_direct, ho_rels);

  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> pos_all = ho_pairs;
  pos_all.insert(pos_all.end(), ho_rels.begin(), ho_rels.end());
  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> neg_all = ho_neg;
  neg_all.insert(neg_all.end(), abst_queries.begin(), abst_queries.end());
  m.heldout_eval = eval_queries_with_negatives(store, pos_all, neg_all, 3);

  std::size_t abst_ok = 0;
  for (const auto& [src, rel, tgt] : abst_queries) {
    auto r = MkbCognitiveEngine::reason_multihop(store, src, tgt, rel, 3, 128, 0.20);
    if (!r.path_found && r.incomplete_path) ++abst_ok;
  }
  m.abstention_acc = abst_queries.empty() ? 0.0 : static_cast<double>(abst_ok) / static_cast<double>(abst_queries.size());

  // Memorization metrics on combined held-out positives & negatives
  for (const auto& q : pos_all) {
    if (seen_direct.count(q) > 0) ++mem.tp;
    else ++mem.fn;
  }
  for (const auto& q : neg_all) {
    if (seen_direct.count(q) > 0) ++mem.fp;
  }
  mem.recall = (mem.tp + mem.fn) ? static_cast<double>(mem.tp) / static_cast<double>(mem.tp + mem.fn) : 0.0;
  mem.precision = (mem.tp + mem.fp) ? static_cast<double>(mem.tp) / static_cast<double>(mem.tp + mem.fp) : 0.0;

  std::vector<std::tuple<BinaryConceptId, BinaryRelationTypeId, BinaryConceptId>> ho_dom;
  for (std::size_t i = 0; i < n_test_recomb; ++i) {
    auto x = add_concept(store, step, 99), y = add_concept(store, step, 99), z = add_concept(store, step, 99);
    add_edge(store, nullptr, x, r_c, y, Polarity::Affirmed, step, 99, d_conf(rng), &m.dataset_fp);
    add_edge(store, nullptr, y, r_d, z, Polarity::Affirmed, step + 1, 99, d_conf(rng), &m.dataset_fp);
    ho_dom.push_back({x, r_c2_tgt, z});
    step += 5;
  }
  m.c2_cross_domain_acc = eval_queries_multihop(store, ho_dom, 3);
  mem.cross_domain_acc = eval_memorization(seen_direct, ho_dom);

  {
    auto n0 = add_concept(store, step, 2), n1 = add_concept(store, step, 2);
    add_edge(store, nullptr, n0, r_c2_tgt, n1, Polarity::Affirmed, step++, 2, 0.92);
    auto m0 = add_concept(store, step, 2), m1 = add_concept(store, step, 2),
         m2 = add_concept(store, step, 2), m3 = add_concept(store, step, 2), m4 = add_concept(store, step, 2);
    add_edge(store, nullptr, m0, r_c, m1, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, m1, r_d, m2, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, m2, r_c2_tgt, m3, Polarity::Affirmed, step++, 2, 0.92);
    add_edge(store, nullptr, m3, r_c2_tgt, m4, Polarity::Affirmed, step++, 2, 0.92);
    m.depth_1_acc = eval_queries_multihop(store, {{n0, r_c2_tgt, n1}}, 1);
    m.depth_2_acc = eval_queries_multihop(store, {{m0, r_c2_tgt, m2}}, 2);
    m.depth_3_acc = eval_queries_multihop(store, {{m0, r_c2_tgt, m3}}, 3);
    m.depth_4_acc = eval_queries_multihop(store, {{m0, r_c2_tgt, m4}}, 4);
  }

  if (enable_discovery) {
    for (int i = 0; i < 6; ++i) {
      auto a = add_concept(store, step, 3), b = add_concept(store, step, 3), c = add_concept(store, step, 3);
      add_edge(store, &engine, a, r_c, b, Polarity::Affirmed, step, 3, 0.90);
      add_edge(store, &engine, b, r_d, c, Polarity::Affirmed, step + 1, 3, 0.90);
      add_edge(store, &engine, a, r_c2_tgt, c, Polarity::Negated, step + 2, 3, 0.90);
      add_edge(store, &engine, a, r_shift_tgt, c, Polarity::Affirmed, step + 2, 3, 0.90);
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

  return {m, mem};
}

struct SummaryStats {
  double mean = 0.0, stddev = 0.0, min_v = 0.0, max_v = 0.0;
};

SummaryStats summarize(const std::vector<double>& xs) {
  SummaryStats s;
  if (xs.empty()) return s;
  s.min_v = *std::min_element(xs.begin(), xs.end());
  s.max_v = *std::max_element(xs.begin(), xs.end());
  s.mean = std::accumulate(xs.begin(), xs.end(), 0.0) / static_cast<double>(xs.size());
  double sq = 0.0;
  for (double x : xs) sq += (x - s.mean) * (x - s.mean);
  s.stddev = std::sqrt(sq / static_cast<double>(xs.size()));
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir = "logs/phase1_1_6";
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
  }
  std::filesystem::create_directories(out_dir);

  const std::vector<std::uint32_t> seeds = {101, 202, 303, 404, 505};
  std::vector<ScenarioMetrics> per_seed_no_disc, per_seed_fixed, per_seed_full;
  std::vector<MemorizationMetrics> per_seed_mem;

  for (std::uint32_t sd : seeds) {
    auto [a, ma] = run_full_seed(sd, false, false);
    auto [f, mf] = run_full_seed(sd, false, true);
    auto [d, md] = run_full_seed(sd, true, false);
    (void)ma; (void)mf;
    per_seed_no_disc.push_back(a);
    per_seed_fixed.push_back(f);
    per_seed_full.push_back(d);
    per_seed_mem.push_back(md);
  }

  auto write_stats = [&](std::ofstream& os, const SummaryStats& s) {
    os << "{\"mean\": " << s.mean << ", \"stddev\": " << s.stddev
       << ", \"min\": " << s.min_v << ", \"max\": " << s.max_v << "}";
  };

  auto vec_from = [](const std::vector<ScenarioMetrics>& v, auto fn) {
    std::vector<double> r;
    r.reserve(v.size());
    for (const auto& x : v) r.push_back(fn(x));
    return r;
  };
  auto vec_from_mem = [](const std::vector<MemorizationMetrics>& v, auto fn) {
    std::vector<double> r;
    r.reserve(v.size());
    for (const auto& x : v) r.push_back(fn(x));
    return r;
  };

  auto avg_mem_seen = summarize(vec_from_mem(per_seed_mem, [](const auto& x) { return x.seen_acc; }));
  auto avg_mem_ho_pair = summarize(vec_from_mem(per_seed_mem, [](const auto& x) { return x.heldout_pair_acc; }));
  auto avg_mem_ho_rel = summarize(vec_from_mem(per_seed_mem, [](const auto& x) { return x.heldout_rel_acc; }));
  auto avg_mem_xdom = summarize(vec_from_mem(per_seed_mem, [](const auto& x) { return x.cross_domain_acc; }));
  auto avg_mem_rec = summarize(vec_from_mem(per_seed_mem, [](const auto& x) { return x.recall; }));

  auto avg_full_c1 = summarize(vec_from(per_seed_full, [](const auto& x) { return x.c1_known_rule_acc; }));
  auto avg_full_pair = summarize(vec_from(per_seed_full, [](const auto& x) { return x.c2_heldout_pair_acc; }));
  auto avg_full_rel = summarize(vec_from(per_seed_full, [](const auto& x) { return x.c2_heldout_rel_acc; }));
  auto avg_full_xdom = summarize(vec_from(per_seed_full, [](const auto& x) { return x.c2_cross_domain_acc; }));
  auto avg_full_abst = summarize(vec_from(per_seed_full, [](const auto& x) { return x.abstention_acc; }));
  auto avg_full_ho_eval = summarize(vec_from(per_seed_full, [](const auto& x) { return x.heldout_eval.accuracy; }));
  auto avg_full_ho_prec = summarize(vec_from(per_seed_full, [](const auto& x) { return x.heldout_eval.precision; }));
  auto avg_full_ho_rec = summarize(vec_from(per_seed_full, [](const auto& x) { return x.heldout_eval.recall; }));

  auto avg_fixed_c1 = summarize(vec_from(per_seed_fixed, [](const auto& x) { return x.c1_known_rule_acc; }));
  auto avg_fixed_pair = summarize(vec_from(per_seed_fixed, [](const auto& x) { return x.c2_heldout_pair_acc; }));
  auto avg_fixed_rel = summarize(vec_from(per_seed_fixed, [](const auto& x) { return x.c2_heldout_rel_acc; }));

  auto avg_nodisc_c1 = summarize(vec_from(per_seed_no_disc, [](const auto& x) { return x.c1_known_rule_acc; }));
  auto avg_nodisc_pair = summarize(vec_from(per_seed_no_disc, [](const auto& x) { return x.c2_heldout_pair_acc; }));
  auto avg_nodisc_rel = summarize(vec_from(per_seed_no_disc, [](const auto& x) { return x.c2_heldout_rel_acc; }));

  std::vector<NegControlResult> neg_results;
  for (std::uint32_t sd : seeds) {
    neg_results.push_back(run_neg_random(sd));
    neg_results.push_back(run_neg_spurious(sd));
    neg_results.push_back(run_neg_misleading_temporal(sd));
    neg_results.push_back(run_neg_contradictory(sd));
    neg_results.push_back(run_neg_insufficient_sample(sd));
  }
  struct NegDistAgg {
    std::size_t cand = 0, prom = 0, rej = 0, sa_cand = 0, sa_prom = 0;
  };
  std::map<std::string, NegDistAgg> neg_by_dist;
  std::size_t total_neg_cand = 0, total_neg_prom = 0, total_sa_cand = 0, total_sa_prom = 0;
  for (const auto& nr : neg_results) {
    total_neg_cand += nr.candidate_count;
    total_neg_prom += nr.promoted_count;
    total_sa_cand += nr.simple_assoc_candidates;
    total_sa_prom += nr.simple_assoc_promoted;
    auto& a = neg_by_dist[nr.name];
    a.cand += nr.candidate_count;
    a.prom += nr.promoted_count;
    a.rej += nr.rejected_count;
    a.sa_cand += nr.simple_assoc_candidates;
    a.sa_prom += nr.simple_assoc_promoted;
  }
  const double overall_fdr = total_neg_cand
                                 ? static_cast<double>(total_neg_prom) / static_cast<double>(total_neg_cand)
                                 : 0.0;
  const double overall_sa_fdr = total_sa_cand
                                    ? static_cast<double>(total_sa_prom) / static_cast<double>(total_sa_cand)
                                    : 0.0;

  std::ofstream jf(out_dir + "/phase1_1_4_repaired_discovery.json");
  jf << std::fixed << std::setprecision(6) << "{\n";
  jf << "  \"phase\": \"1.1.4_repaired_in_1.1.6\",\n";
  jf << "  \"rule_type\": \"observational_composition_discovery_not_full_causality\",\n";
  jf << "  \"seeds\": [101, 202, 303, 404, 505],\n";
  jf << "  \"baselines\": {\n";
  jf << "    \"DirectMemorization\": {\"seen_acc\": "; write_stats(jf, avg_mem_seen);
  jf << ", \"heldout_pair_acc\": "; write_stats(jf, avg_mem_ho_pair);
  jf << ", \"heldout_rel_acc\": "; write_stats(jf, avg_mem_ho_rel);
  jf << ", \"cross_domain_acc\": "; write_stats(jf, avg_mem_xdom);
  jf << ", \"heldout_recall\": "; write_stats(jf, avg_mem_rec); jf << "},\n";
  jf << "    \"FixedRule\": {\"known_rule_recomb_acc\": "; write_stats(jf, avg_fixed_c1);
  jf << ", \"heldout_pair_acc\": "; write_stats(jf, avg_fixed_pair);
  jf << ", \"heldout_rel_acc\": "; write_stats(jf, avg_fixed_rel); jf << "},\n";
  jf << "    \"MkbNoDiscovery\": {\"known_rule_recomb_acc\": "; write_stats(jf, avg_nodisc_c1);
  jf << ", \"heldout_pair_acc\": "; write_stats(jf, avg_nodisc_pair);
  jf << ", \"heldout_rel_acc\": "; write_stats(jf, avg_nodisc_rel); jf << "},\n";
  jf << "    \"MkbObservationalDiscovery\": {\"known_rule_recomb_acc\": "; write_stats(jf, avg_full_c1);
  jf << ", \"heldout_pair_acc\": "; write_stats(jf, avg_full_pair);
  jf << ", \"heldout_rel_acc\": "; write_stats(jf, avg_full_rel);
  jf << ", \"cross_domain_acc\": "; write_stats(jf, avg_full_xdom);
  jf << ", \"abstention_acc\": "; write_stats(jf, avg_full_abst);
  jf << ", \"heldout_with_neg_acc\": "; write_stats(jf, avg_full_ho_eval);
  jf << ", \"heldout_precision\": "; write_stats(jf, avg_full_ho_prec);
  jf << ", \"heldout_recall\": "; write_stats(jf, avg_full_ho_rec); jf << "}\n";
  jf << "  },\n";
  jf << "  \"negative_controls\": {\n";
  jf << "    \"mkb_discovery_promoted\": " << total_neg_prom
     << ", \"mkb_discovery_candidates\": " << total_neg_cand
     << ", \"mkb_discovery_fdr_on_tested_suite\": " << overall_fdr << ",\n";
  jf << "    \"simple_association_promoted\": " << total_sa_prom
     << ", \"simple_association_candidates\": " << total_sa_cand
     << ", \"simple_association_fdr_on_tested_suite\": " << overall_sa_fdr << ",\n";
  jf << "    \"by_distribution\": [\n";
  std::size_t di = 0;
  for (const auto& [dname, agg] : neg_by_dist) {
    const double dfdr = agg.cand ? static_cast<double>(agg.prom) / static_cast<double>(agg.cand) : 0.0;
    const double sfdr = agg.sa_cand ? static_cast<double>(agg.sa_prom) / static_cast<double>(agg.sa_cand) : 0.0;
    jf << "      {\"distribution\": \"" << dname << "\", \"mkb_promoted\": " << agg.prom
       << ", \"mkb_candidates\": " << agg.cand << ", \"mkb_rejected\": " << agg.rej
       << ", \"mkb_fdr\": " << dfdr
       << ", \"simple_assoc_promoted\": " << agg.sa_prom
       << ", \"simple_assoc_candidates\": " << agg.sa_cand
       << ", \"simple_assoc_fdr\": " << sfdr << "}"
       << (++di < neg_by_dist.size() ? "," : "") << "\n";
  }
  jf << "    ]\n  },\n";
  jf << "  \"per_seed_full\": [\n";
  for (std::size_t i = 0; i < per_seed_full.size(); ++i) {
    const auto& s = per_seed_full[i];
    const auto& mm = per_seed_mem[i];
    jf << "    {\"seed\": " << s.seed << ", \"dataset_fp\": \""
       << redqueen::core::ExperimentFingerprint::fnv1a_hex(s.dataset_fp)
       << "\", \"train_triples\": " << s.train_triples
       << ", \"bg_edges\": " << s.bg_edges
       << ", \"recomb_tests\": " << s.recomb_test_count
       << ", \"rel_disc_tests\": " << s.rel_disc_test_count
       << ", \"recomb_acc\": " << s.c1_known_rule_acc
       << ", \"heldout_pair_acc\": " << s.c2_heldout_pair_acc
       << ", \"heldout_rel_acc\": " << s.c2_heldout_rel_acc
       << ", \"cross_domain_acc\": " << s.c2_cross_domain_acc
       << ", \"abstention_acc\": " << s.abstention_acc
       << ", \"tp\": " << s.heldout_eval.tp << ", \"fp\": " << s.heldout_eval.fp
       << ", \"fn\": " << s.heldout_eval.fn << ", \"tn\": " << s.heldout_eval.tn
       << ", \"mem_seen_acc\": " << mm.seen_acc << ", \"mem_ho_pair_acc\": " << mm.heldout_pair_acc
       << ", \"mem_tp\": " << mm.tp << ", \"mem_fp\": " << mm.fp << ", \"mem_fn\": " << mm.fn
       << ", \"depth_1_acc\": " << s.depth_1_acc << ", \"depth_2_acc\": " << s.depth_2_acc
       << ", \"depth_3_acc\": " << s.depth_3_acc << ", \"depth_4_acc\": " << s.depth_4_acc
       << ", \"shift_adapted\": " << (s.shift_adapted ? "true" : "false") << "}"
       << (i + 1 < per_seed_full.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";

  const bool pass =
      (avg_mem_seen.mean >= 0.99) &&
      (avg_mem_ho_pair.mean == 0.0) &&
      (avg_full_pair.mean >= 0.99) &&
      (avg_full_rel.mean >= 0.99) &&
      (avg_full_xdom.mean >= 0.99) &&
      (avg_full_ho_eval.mean >= 0.99) &&
      (avg_full_abst.mean >= 0.99) &&
      (total_neg_prom == 0) && (total_neg_cand > 0) && (total_sa_prom > 0) &&
      (avg_nodisc_pair.mean == 0.0) &&
      (avg_fixed_rel.mean == 0.0);

  std::cout << "[REPAIRED PHASE 1.1.4 DISCOVERY LAB] mem_seen=" << avg_mem_seen.mean
            << " mem_ho=" << avg_mem_ho_pair.mean
            << " full_ho_pair=" << avg_full_pair.mean
            << " full_ho_rel=" << avg_full_rel.mean
            << " neg_prom=" << total_neg_prom << "/" << total_neg_cand
            << " => " << (pass ? "PASS" : "FAIL") << "\n";
  return pass ? 0 : 1;
}
