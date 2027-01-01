#include "redqueen/core/memory_arena.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/mkb/mkb_cognitive_engine.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_rule_discovery.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using namespace redqueen;
using namespace redqueen::mkb;
using namespace redqueen::engine;

namespace {

int g_pass = 0;
int g_fail = 0;

struct CheckRecord {
  std::string section;
  std::string name;
  bool passed = false;
  std::string detail;
};
std::vector<CheckRecord> g_records;

void record_check(const std::string& section,
                  const std::string& name,
                  bool cond,
                  const std::string& detail = "") {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::cerr << "[FAIL][" << section << "] " << name
              << (detail.empty() ? "" : " :: " + detail) << "\n";
  }
  g_records.push_back({section, name, cond, detail});
}

math::Vector mk_vec(std::initializer_list<double> xs) {
  math::Vector v(xs.size(), 0.0);
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

math::Vector mk_vec_v(const std::vector<double>& xs) {
  math::Vector v(xs.size(), 0.0);
  for (std::size_t i = 0; i < xs.size(); ++i) v[i] = xs[i];
  return v;
}

double mse_vec(const math::Vector& a, const math::Vector& b) {
  if (a.size() != b.size() || a.empty()) return 1.0;
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(a.size());
}

std::uint64_t fbits(double x) noexcept {
  std::uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

std::uint64_t fnv_mix(std::uint64_t h, std::uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) {
    h ^= (v >> (b * 8)) & 0xFFULL;
    h *= 1099511628211ULL;
  }
  return h;
}

std::string hex64(std::uint64_t v) {
  std::ostringstream os;
  os << "0x" << std::hex << std::setfill('0') << std::setw(16) << v;
  return os.str();
}

BinaryExperienceRecord make_exp(std::uint64_t step,
                                std::uint32_t source_code,
                                const std::vector<double>& obs = {},
                                double conf = 0.90) {
  BinaryExperienceRecord exp;
  exp.timestamp_step = step;
  exp.source_code = source_code;
  exp.observation_vector = obs;
  exp.evidence_weight = 1.0;
  exp.confidence = conf;
  return exp;
}

ProceduralSkill make_skill(const std::vector<double>& gdir) {
  ProceduralSkill sk;
  sk.id = 1;
  sk.name = "audit_skill";
  sk.rel_goal_dir = mk_vec_v(gdir);
  sk.rel_subgoal = mk_vec_v(gdir);
  sk.first_action = mk_vec({0.35, -0.10});
  sk.expected_gain = 0.6;
  sk.confidence = 0.92;
  sk.validation_ema = 0.90;
  sk.validation_successes = 6;
  sk.source_domain_id = "default";
  sk.required_budget = 0.10;
  return sk;
}

// ============================================================================
// AUDIT B: 5 Native MKB Causal Interventions WITHOUT override_mkb_target
//   1. MKB OFF
//   2. MKB ON irrelevant concepts/relations
//   3. MKB ON relevant 1-hop & 2-hop concepts/relations
//   4. MKB ON wrong / contradictory knowledge -> conflict -> deferral/abstention
//   5. MKB updated from new experience -> downstream query prediction adapts
// ============================================================================
struct AuditBResult {
  double mse_off = 0.0;
  double mse_irrelevant = 0.0;
  double mse_relevant = 0.0;
  double mse_updated = 0.0;
  double mse_before_update = 0.0;
  bool conflict_deferred = false;
  bool conflict_abstained = false;
  bool irrelevant_did_not_decode_wrong = false;
};

AuditBResult run_audit_b() {
  AuditBResult summary;
  const math::Vector obs_a = mk_vec({1.0, 0.0, 0.0, 0.0});
  const math::Vector obs_c = mk_vec({0.0, 0.0, 1.0, 0.0});
  const math::Vector tgt_a = mk_vec({0.80, -0.75});
  const math::Vector tgt_c_ep1 = mk_vec({-0.68, -0.82});
  const math::Vector tgt_c_ep2 = mk_vec({0.64, 0.88});

  auto run_intervention = [&](int arm,
                              double& out_2hop_mse,
                              bool& out_multihop_used,
                              bool& out_deferred,
                              bool& out_abstained,
                              std::size_t& out_skills_approved,
                              bool& out_trace_valid) {
    RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 2;
    cfg.action_dim = 2;
    cfg.vsa_dim = 256;
    cfg.seed = 11701ULL;
    cfg.enable_mkb_cognitive_coupling = (arm != 0);
    RedQueenAgent ag(cfg);
    ag.register_procedural_skill(make_skill({1.0, 0.0, 0.0, 0.0}));

    // Experience Concept A and Concept C cleanly via deliberate_step
    for (int i = 0; i < 6; ++i) {
      DeliberationInput ia;
      ia.observation = obs_a;
      ia.target = tgt_a;
      ia.enable_plasticity = true;
      ia.allow_dam_write = false;
      ia.allow_mkb_online_update = true;
      ia.force_strategy = true;
      ia.forced_strategy = CognitiveStrategy::PredictiveInference;
      (void)ag.deliberate_step(ia);

      DeliberationInput ic;
      ic.observation = obs_c;
      ic.target = tgt_c_ep1;
      ic.enable_plasticity = true;
      ic.allow_dam_write = false;
      ic.allow_mkb_online_update = true;
      ic.force_strategy = true;
      ic.forced_strategy = CognitiveStrategy::PredictiveInference;
      (void)ag.deliberate_step(ic);
    }

    auto& ms = ag.mkb_store();
    auto attr = ms.register_attribute_schema(AttributeValueKind::Boolean, true, -1, 1).value;
    BinaryRelationType rs;
    rs.is_antisymmetric = true;
    auto r1 = ms.register_relation_type(rs).value;
    auto r2 = ms.register_relation_type(rs).value;
    auto reff = ms.register_relation_type(rs).value;
    auto r_unrel = ms.register_relation_type(rs).value;
    {
      auto& rmap = const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
          ms.relation_types());
      rmap[r1].compositions.push_back({r2, reff, 0.92, true});
    }

    BinaryConceptId ca = ms.find_nearest_concept({1, 0, 0, 0}, 0.5).concept_id;
    BinaryConceptId cc = ms.find_nearest_concept({0, 0, 1, 0}, 0.5).concept_id;
    BinaryConceptId cb = ms.create_or_link_prototype(401, 0, {0, 1, 0, 0}, {0, 0}, {0, 0}, 0.25, 13).value;
    if (auto* mc_c = ms.find_concept_mut(cc)) {
      mc_c->expected_target = {tgt_c_ep1[0], tgt_c_ep1[1]};
    }

    auto ex = ms.record_experience(make_exp(14, 0xA1, {1, 0, 0, 0}, 0.92)).value;
    AttributeValue bt; bt.kind = AttributeValueKind::Boolean; bt.bool_val = true;

    if (arm == 1) {
      // Arm 1 (Irrelevant MKB): attach unrelated relation only to a completely separate concept,
      // and leave Concept A without reff/r1/attr links!
      BinaryConceptId cz1 = ms.create_or_link_prototype(402, 0, {0, 0, 0, 1}, {0, 0}, {0.9, -0.9}, 0.25, 14).value;
      BinaryConceptId cz2 = ms.create_or_link_prototype(403, 0, {0, 0.7, 0.7, 0}, {0, 0}, {-0.9, 0.9}, 0.25, 14).value;
      ms.assert_attribute(cz1, attr, bt, Polarity::Affirmed, 0.9, 14, ex);
      ms.assert_relation(cz1, r_unrel, cz2, 0.9, 14, 1, Polarity::Affirmed, ex);
    } else if (arm >= 2) {
      ms.assert_attribute(ca, attr, bt, Polarity::Affirmed, 0.93, 14, ex);
      ms.assert_relation(ca, r1, cb, 0.93, 14, 1, Polarity::Affirmed, ex);
      ms.assert_relation(cb, r2, cc, 0.91, 15, 1, Polarity::Affirmed, ex);
    }

    if (arm == 3) {
      // Arm 3 (Wrong / Contradictory MKB): negate B->C from distinct source & add conflicting attribute on A
      auto ex2 = ms.record_experience(make_exp(16, 0xA2, {0, 1, 0, 0}, 0.91)).value;
      ms.assert_relation(cb, r2, cc, 0.90, 16, 2, Polarity::Negated, ex2);
      AttributeValue bf; bf.kind = AttributeValueKind::Boolean; bf.bool_val = false;
      ms.assert_attribute(ca, attr, bf, Polarity::Affirmed, 0.90, 16, ex2);
    }

    if (arm == 4) {
      // Arm 4 (Online Update): update Concept C with Episode-2 experience BEFORE querying from A
      for (int i = 0; i < 6; ++i) {
        DeliberationInput upd;
        upd.observation = obs_c;
        upd.target = tgt_c_ep2;
        upd.enable_plasticity = true;
        upd.allow_dam_write = false;
        upd.allow_mkb_online_update = true;
        upd.force_strategy = true;
        upd.forced_strategy = CognitiveStrategy::PredictiveInference;
        (void)ag.deliberate_step(upd);
      }
    }

    DeliberationInput q;
    q.observation = obs_a;
    q.enable_plasticity = false;
    q.allow_dam_retrieval = false;
    q.allow_mkb_attribute_retrieval = (arm != 0);
    q.allow_mkb_relation_retrieval = (arm != 0);
    q.allow_mkb_multihop_reasoning = (arm != 0);
    q.allow_mkb_online_update = (arm == 4);
    q.mkb_query_attr_ids = {attr};
    q.mkb_query_relation_type = reff;
    q.mkb_multihop_max_depth = 3;
    q.goal_obs = mk_vec({2.0, 0.0, 0.0, 0.0});
    q.allow_procedural_skill_gating = true;

    const auto res = ag.deliberate_step(q);
    out_2hop_mse = mse_vec(res.output_prediction, arm == 4 ? tgt_c_ep2 : tgt_c_ep1);
    out_multihop_used = res.mkb_flow_trace.reconstruction_source == "mkb_multihop_decode";
    out_deferred = res.action_deferred;
    out_abstained = res.decision_abstention_applied;
    out_skills_approved = res.skills_approved;
    out_trace_valid = res.decision_trace.temporal_order_valid &&
                      !res.decision_trace.stage_sequence.empty();
  };

  double mse_off = 0, mse_irr = 0, mse_rel = 0, mse_con = 0, mse_upd = 0;
  bool mh_off = false, mh_irr = false, mh_rel = false, mh_con = false, mh_upd = false;
  bool def_off = false, def_irr = false, def_rel = false, def_con = false, def_upd = false;
  bool abs_off = false, abs_irr = false, abs_rel = false, abs_con = false, abs_upd = false;
  std::size_t sk_off = 0, sk_irr = 0, sk_rel = 0, sk_con = 0, sk_upd = 0;
  bool tr_off = false, tr_irr = false, tr_rel = false, tr_con = false, tr_upd = false;

  run_intervention(0, mse_off, mh_off, def_off, abs_off, sk_off, tr_off);
  run_intervention(1, mse_irr, mh_irr, def_irr, abs_irr, sk_irr, tr_irr);
  run_intervention(2, mse_rel, mh_rel, def_rel, abs_rel, sk_rel, tr_rel);
  run_intervention(3, mse_con, mh_con, def_con, abs_con, sk_con, tr_con);
  run_intervention(4, mse_upd, mh_upd, def_upd, abs_upd, sk_upd, tr_upd);

  // Also check that updated Arm 4 differs from un-updated Ep1 target
  double mse_rel_against_ep2 = 0.0;
  {
    RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 2; cfg.action_dim = 2; cfg.vsa_dim = 256; cfg.seed = 11701ULL;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent ag(cfg);
    for (int i = 0; i < 6; ++i) {
      DeliberationInput ia; ia.observation = obs_a; ia.target = tgt_a; ia.allow_dam_write = false; ia.allow_mkb_online_update = true;
      ia.force_strategy = true; ia.forced_strategy = CognitiveStrategy::PredictiveInference; (void)ag.deliberate_step(ia);
      DeliberationInput ic; ic.observation = obs_c; ic.target = tgt_c_ep1; ic.allow_dam_write = false; ic.allow_mkb_online_update = true;
      ic.force_strategy = true; ic.forced_strategy = CognitiveStrategy::PredictiveInference; (void)ag.deliberate_step(ic);
    }
    auto& ms = ag.mkb_store();
    BinaryRelationType rs; rs.is_antisymmetric = true;
    auto r1 = ms.register_relation_type(rs).value;
    auto r2 = ms.register_relation_type(rs).value;
    auto reff = ms.register_relation_type(rs).value;
    const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(ms.relation_types())[r1].compositions.push_back({r2, reff, 0.92, true});
    auto ca = ms.find_nearest_concept({1,0,0,0}, 0.5).concept_id;
    auto cc = ms.find_nearest_concept({0,0,1,0}, 0.5).concept_id;
    auto cb = ms.create_or_link_prototype(401, 0, {0,1,0,0}, {0,0}, {0,0}, 0.25, 13).value;
    ms.assert_relation(ca, r1, cb, 0.93, 14, 1, Polarity::Affirmed);
    ms.assert_relation(cb, r2, cc, 0.91, 15, 1, Polarity::Affirmed);
    DeliberationInput q; q.observation = obs_a; q.enable_plasticity = false; q.allow_dam_retrieval = false;
    q.mkb_query_relation_type = reff; q.mkb_multihop_max_depth = 3;
    mse_rel_against_ep2 = mse_vec(ag.deliberate_step(q).output_prediction, tgt_c_ep2);
  }

  summary.mse_off = mse_off;
  summary.mse_irrelevant = mse_irr;
  summary.mse_relevant = mse_rel;
  summary.mse_updated = mse_upd;
  summary.mse_before_update = mse_rel_against_ep2;
  summary.conflict_deferred = def_con;
  summary.conflict_abstained = abs_con;
  summary.irrelevant_did_not_decode_wrong = !mh_irr;

  record_check("AuditB", "b1_mkb_off_does_not_decode_or_defer", !mh_off && !def_off && tr_off);
  record_check("AuditB", "b2_mkb_irrelevant_does_not_hallucinate_multihop", !mh_irr && std::fabs(mse_irr - mse_off) < 1e-9 && tr_irr);
  record_check("AuditB", "b3_mkb_relevant_improves_2hop_without_override", mh_rel && mse_rel < mse_irr * 0.25 && tr_rel);
  record_check("AuditB", "b4_mkb_contradictory_triggers_abstention_and_skill_block",
               !mh_con && def_con && abs_con && sk_con == 0 && !def_rel && tr_con);
  record_check("AuditB", "b5_mkb_online_update_propagates_to_multihop_query",
               mh_upd && mse_upd < mse_rel_against_ep2 * 0.25 && tr_upd);
  return summary;
}

// ============================================================================
// AUDIT C: Closed-Loop MkbRuleDiscoveryEngine Revision, Withdrawal & Neg Controls
// ============================================================================
struct AuditCResult {
  std::size_t active_before_shift = 0;
  std::size_t active_after_shift = 0;
  std::size_t rejected_after_shift = 0;
  std::size_t uninstalled_count = 0;
  bool post_withdrawal_old_rule_blocked = false;
  bool post_shift_new_rule_works = false;
  bool spurious_control_rejected = false;
  bool temporal_control_rejected = false;
};

AuditCResult run_audit_c() {
  AuditCResult summary;
  const std::vector<std::uint64_t> seeds = {701, 702, 703};
  bool all_withdrawn = true;
  bool all_new_works = true;
  bool all_rev_logged = true;

  for (std::uint64_t seed : seeds) {
    MkbConceptStore store;
    MkbRuleDiscoveryEngine eng;
    BinaryRelationType rs; rs.is_antisymmetric = true;
    auto r1 = store.register_relation_type(rs).value;
    auto r2 = store.register_relation_type(rs).value;
    auto r_old = store.register_relation_type(rs).value;
    auto r_new = store.register_relation_type(rs).value;

    std::uint64_t step = 10 + (seed % 10);
    // Phase 1: Observe r1 o r2 -> r_old across multiple concepts and domains
    for (int i = 0; i < 6; ++i) {
      auto a = store.create_concept(step, static_cast<std::uint32_t>(i % 2 + 1)).value;
      auto b = store.create_concept(step, static_cast<std::uint32_t>(i % 2 + 1)).value;
      auto c = store.create_concept(step, static_cast<std::uint32_t>(i % 2 + 1)).value;
      store.assert_relation(a, r1, b, 0.92, step, 1, Polarity::Affirmed);
      store.assert_relation(b, r2, c, 0.91, step + 1, 1, Polarity::Affirmed);
      store.assert_relation(a, r_old, c, 0.91, step + 2, 1, Polarity::Affirmed);
      eng.observe_triple(a, r1, b, Polarity::Affirmed, step, static_cast<std::uint32_t>(i % 2 + 1));
      eng.observe_triple(b, r2, c, Polarity::Affirmed, step + 1, static_cast<std::uint32_t>(i % 2 + 1));
      eng.observe_triple(a, r_old, c, Polarity::Affirmed, step + 2, static_cast<std::uint32_t>(i % 2 + 1));
      step += 5;
    }

    auto sum1 = eng.run_discovery_cycle(store, step + 1, true);
    const CompositionRuleKey key_old{r1, r2, r_old};
    const CompositionRuleKey key_new{r1, r2, r_new};
    const auto* rule_old_1 = eng.find_rule(key_old);

    // Held-out concept pair works under r_old BEFORE shift
    auto hx = store.create_concept(step, 55).value;
    auto hy = store.create_concept(step, 55).value;
    auto hz = store.create_concept(step, 55).value;
    store.assert_relation(hx, r1, hy, 0.92, step, 55, Polarity::Affirmed);
    store.assert_relation(hy, r2, hz, 0.92, step + 1, 55, Polarity::Affirmed);
    auto mh_before = MkbCognitiveEngine::reason_multihop(store, hx, hz, r_old, 3, 64, 0.2);

    if (!rule_old_1 || rule_old_1->lifecycle != RuleLifecycle::Active ||
        !rule_old_1->installed_in_store || !mh_before.path_found) {
      all_withdrawn = false;
    }

    // Phase 2: Distribution shift — r_old gets falsified + negated, r1 o r2 now produces r_new
    step += 20;
    for (int i = 0; i < 7; ++i) {
      auto a = store.create_concept(step, 3).value;
      auto b = store.create_concept(step, 3).value;
      auto c = store.create_concept(step, 3).value;
      store.assert_relation(a, r1, b, 0.92, step, 3, Polarity::Affirmed);
      store.assert_relation(b, r2, c, 0.92, step + 1, 3, Polarity::Affirmed);
      store.assert_relation(a, r_old, c, 0.90, step + 2, 3, Polarity::Negated);
      store.assert_relation(a, r_new, c, 0.93, step + 2, 3, Polarity::Affirmed);
      eng.observe_triple(a, r1, b, Polarity::Affirmed, step, 3);
      eng.observe_triple(b, r2, c, Polarity::Affirmed, step + 1, 3);
      eng.observe_triple(a, r_old, c, Polarity::Negated, step + 2, 3);
      eng.observe_triple(a, r_new, c, Polarity::Affirmed, step + 2, 3);
      eng.record_rule_outcome(key_old, false, step + 3);
      step += 5;
    }

    auto sum2 = eng.run_discovery_cycle(store, step + 1, true);
    const auto* rule_old_2 = eng.find_rule(key_old);
    const auto* rule_new_2 = eng.find_rule(key_new);

    // Crucial Post-Withdrawal Closed-Loop Check: MkbCognitiveEngine MUST STOP inferring r_old!
    auto mh_old_after = MkbCognitiveEngine::reason_multihop(store, hx, hz, r_old, 3, 64, 0.2);
    auto mh_new_after = MkbCognitiveEngine::reason_multihop(store, hx, hz, r_new, 3, 64, 0.2);

    if (!rule_old_2 || rule_old_2->lifecycle != RuleLifecycle::Rejected ||
        rule_old_2->installed_in_store || mh_old_after.path_found) {
      all_withdrawn = false;
    }
    if (!rule_new_2 || rule_new_2->lifecycle != RuleLifecycle::Active ||
        !rule_new_2->installed_in_store || !mh_new_after.path_found ||
        mh_new_after.inferred_relation_type != r_new) {
      all_new_works = false;
    }
    if (!rule_old_2 || rule_old_2->revision_history.size() < 2) {
      all_rev_logged = false;
    }

    if (seed == seeds.front()) {
      summary.active_before_shift = sum1.active_rules_total;
      summary.active_after_shift = sum2.active_rules_total;
      summary.rejected_after_shift = eng.rejected_rules().size();
      summary.uninstalled_count = sum2.rules_uninstalled_from_store;
      summary.post_withdrawal_old_rule_blocked = !mh_old_after.path_found;
      summary.post_shift_new_rule_works = mh_new_after.path_found;
    }
  }

  // Negative Control 1: High base-rate spurious target relation (no lift over base)
  {
    MkbConceptStore s;
    MkbRuleDiscoveryEngine e;
    auto r1 = s.register_relation_type({}).value;
    auto r2 = s.register_relation_type({}).value;
    auto rbase = s.register_relation_type({}).value;
    std::vector<BinaryConceptId> nodes;
    for (int i = 0; i < 6; ++i) nodes.push_back(s.create_concept(1, 1).value);
    std::uint64_t st = 10;
    // Dense background rbase between ALL pairs
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      for (std::size_t j = 0; j < nodes.size(); ++j) {
        if (i == j) continue;
        s.assert_relation(nodes[i], rbase, nodes[j], 0.9, st, 1, Polarity::Affirmed);
        e.observe_triple(nodes[i], rbase, nodes[j], Polarity::Affirmed, st, 1);
      }
    }
    st += 5;
    for (std::size_t i = 0; i + 2 < nodes.size(); ++i) {
      s.assert_relation(nodes[i], r1, nodes[i + 1], 0.9, st, 1);
      s.assert_relation(nodes[i + 1], r2, nodes[i + 2], 0.9, st + 1, 1);
      e.observe_triple(nodes[i], r1, nodes[i + 1], Polarity::Affirmed, st, 1);
      e.observe_triple(nodes[i + 1], r2, nodes[i + 2], Polarity::Affirmed, st + 1, 1);
      st += 3;
    }
    auto sum = e.run_discovery_cycle(s, st + 1, true);
    summary.spurious_control_rejected = (sum.active_rules_total == 0);
  }

  // Negative Control 2: Anti-causal temporal order (effect before cause)
  {
    MkbConceptStore s;
    MkbRuleDiscoveryEngine e;
    auto r1 = s.register_relation_type({}).value;
    auto r2 = s.register_relation_type({}).value;
    auto rt = s.register_relation_type({}).value;
    std::uint64_t st = 10;
    for (int i = 0; i < 6; ++i) {
      auto a = s.create_concept(st, 1).value;
      auto b = s.create_concept(st, 1).value;
      auto c = s.create_concept(st, 1).value;
      e.observe_triple(a, rt, c, Polarity::Affirmed, st, 1);
      e.observe_triple(a, r1, b, Polarity::Affirmed, st + 4, 1);
      e.observe_triple(b, r2, c, Polarity::Affirmed, st + 8, 1);
      st += 10;
    }
    auto sum = e.run_discovery_cycle(s, st + 1, true);
    summary.temporal_control_rejected = (sum.active_rules_total == 0);
  }

  record_check("AuditC", "c1_rule_promotion_then_withdrawal_closed_loop", all_withdrawn);
  record_check("AuditC", "c2_shifted_rule_replaces_withdrawn_rule_multihop", all_new_works);
  record_check("AuditC", "c3_revision_history_logged", all_rev_logged);
  record_check("AuditC", "c4_negative_controls_spurious_and_temporal",
               summary.spurious_control_rejected && summary.temporal_control_rejected);
  return summary;
}

// ============================================================================
// AUDIT D: All 9 Multi-Hop Reasoning Scenarios (Engine + Agent Integration)
// ============================================================================
struct AuditDResult {
  bool s1_1hop = false;
  bool s2_2hop = false;
  bool s3_3hop = false;
  bool s4_4hop_bounded = false;
  bool s5_missing_intermediate = false;
  bool s6_contradictory_relation = false;
  bool s7_ambiguous_relation = false;
  bool s8_incorrect_intermediate = false;
  bool s9_ood_relation = false;
};

AuditDResult run_audit_d() {
  AuditDResult out;

  // Scenarios 1-4, 8, 9
  {
    MkbConceptStore st;
    BinaryRelationType tr_spec; tr_spec.is_transitive = true; tr_spec.is_antisymmetric = true;
    BinaryRelationType nt_spec; nt_spec.is_transitive = false; nt_spec.is_antisymmetric = true;
    auto r_tr = st.register_relation_type(tr_spec).value;
    auto r_1 = st.register_relation_type(nt_spec).value;
    auto r_2 = st.register_relation_type(nt_spec).value;
    auto r_eff = st.register_relation_type(nt_spec).value;
    const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
        st.relation_types())[r_1].compositions.push_back({r_2, r_eff, 0.91, true});

    std::vector<BinaryConceptId> chain;
    for (int i = 0; i < 6; ++i) chain.push_back(st.create_concept(1, 1).value);
    for (int i = 0; i < 5; ++i) {
      st.assert_relation(chain[static_cast<std::size_t>(i)], r_tr,
                         chain[static_cast<std::size_t>(i + 1)], 0.95, 2 + i, 1);
    }

    // 1-hop
    auto res1 = MkbCognitiveEngine::reason_multihop(st, chain[0], chain[1], r_tr, 4, 64, 0.25);
    out.s1_1hop = res1.path_found && res1.hops_used == 1 && !res1.conflict_detected;

    // 2-hop via composition rule (r_1 o r_2 -> r_eff)
    auto c2a = st.create_concept(10, 2).value;
    auto c2b = st.create_concept(10, 2).value;
    auto c2c = st.create_concept(10, 2).value;
    st.assert_relation(c2a, r_1, c2b, 0.92, 10, 1);
    st.assert_relation(c2b, r_2, c2c, 0.90, 11, 1);
    auto res2 = MkbCognitiveEngine::reason_multihop(st, c2a, c2c, r_eff, 3, 64, 0.25);
    out.s2_2hop = res2.path_found && res2.hops_used == 2 && res2.inferred_relation_type == r_eff;

    // 3-hop transitive
    auto res3 = MkbCognitiveEngine::reason_multihop(st, chain[0], chain[3], r_tr, 4, 64, 0.25);
    out.s3_3hop = res3.path_found && res3.hops_used == 3;

    // 4-hop bounded: hop 4 succeeds, hop 5 rejected when max_depth=4
    auto res4_ok = MkbCognitiveEngine::reason_multihop(st, chain[0], chain[4], r_tr, 4, 64, 0.25);
    auto res5_blk = MkbCognitiveEngine::reason_multihop(st, chain[0], chain[5], r_tr, 4, 64, 0.25);
    out.s4_4hop_bounded = res4_ok.path_found && res4_ok.hops_used == 4 &&
                          !res5_blk.path_found && res5_blk.incomplete_path;

    // 5. Missing intermediate concept
    auto cm0 = st.create_concept(20, 3).value;
    auto cm_gap = st.create_concept(20, 3).value;
    auto cm2 = st.create_concept(20, 3).value;
    st.assert_relation(cm0, r_tr, cm_gap, 0.9, 20, 1); // no edge from cm_gap -> cm2
    auto res_miss = MkbCognitiveEngine::reason_multihop(st, cm0, cm2, r_tr, 4, 64, 0.25);
    out.s5_missing_intermediate = !res_miss.path_found && res_miss.incomplete_path &&
                                  res_miss.epistemic_state == EpistemicState::InsufficientInfo;

    // 8. Incorrect intermediate inference:
    // (a) Non-transitive r_1 chained twice must NOT infer r_1!
    auto cn0 = st.create_concept(30, 4).value;
    auto cn1 = st.create_concept(30, 4).value;
    auto cn2 = st.create_concept(30, 4).value;
    st.assert_relation(cn0, r_1, cn1, 0.92, 30, 1);
    st.assert_relation(cn1, r_1, cn2, 0.92, 31, 1);
    auto res_nt = MkbCognitiveEngine::reason_multihop(st, cn0, cn2, r_1, 3, 64, 0.25);
    // (b) Weak/noise edge below min_edge_confidence pruned
    auto cw0 = st.create_concept(35, 4).value;
    auto cw1 = st.create_concept(35, 4).value;
    auto cw2 = st.create_concept(35, 4).value;
    st.assert_relation(cw0, r_tr, cw1, 0.12, 35, 1);
    st.assert_relation(cw1, r_tr, cw2, 0.95, 36, 1);
    auto res_weak = MkbCognitiveEngine::reason_multihop(st, cw0, cw2, r_tr, 3, 64, 0.25);
    out.s8_incorrect_intermediate = (!res_nt.path_found && res_nt.distractors_pruned > 0) &&
                                    (!res_weak.path_found && res_weak.distractors_pruned > 0);

    // 9. OOD relation
    const BinaryRelationTypeId ood_rel = make_tagged_id(MkbIdNamespace::RelationType, 99999ULL);
    auto res_ood = MkbCognitiveEngine::reason_multihop(st, chain[0], chain[2], ood_rel, 3, 64, 0.25);
    out.s9_ood_relation = !res_ood.path_found &&
                          res_ood.epistemic_state == EpistemicState::Unknown &&
                          res_ood.epistemic_uncertainty >= 0.90;
  }

  // Scenario 6: Contradictory relation
  {
    MkbConceptStore st;
    BinaryRelationType tr; tr.is_transitive = true;
    auto r = st.register_relation_type(tr).value;
    auto a = st.create_concept(1, 1).value;
    auto b = st.create_concept(1, 1).value;
    auto c = st.create_concept(1, 1).value;
    st.assert_relation(a, r, b, 0.92, 1, 1, Polarity::Affirmed);
    st.assert_relation(b, r, c, 0.90, 2, 1, Polarity::Affirmed);
    st.assert_relation(b, r, c, 0.89, 3, 2, Polarity::Negated);
    auto res = MkbCognitiveEngine::reason_multihop(st, a, c, r, 3, 64, 0.25);
    out.s6_contradictory_relation = res.conflict_detected &&
                                    res.epistemic_state == EpistemicState::Contradictory &&
                                    is_blocking_contradiction(res.contradiction_status);
  }

  std::string d_s7_str;
  // Scenario 7: Ambiguous open-ended relation + full Agent Deliberation abstention check
  {
    RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 2; cfg.action_dim = 2; cfg.vsa_dim = 256; cfg.seed = 11707ULL;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent ag(cfg);
    ag.register_procedural_skill(make_skill({1.0, 0.0, 0.0, 0.0}));
    auto& ms = ag.mkb_store();
    BinaryRelationType rs; rs.is_transitive = true; rs.is_antisymmetric = true;
    auto r = ms.register_relation_type(rs).value;
    auto ca = ms.create_or_link_prototype(1, 0, {1, 0, 0, 0}, {0, 0}, {0.5, 0.5}, 0.25, 1).value;
    auto cb1 = ms.create_or_link_prototype(2, 0, {0, 1, 0, 0}, {0, 0}, {0.2, 0.2}, 0.25, 1).value;
    auto cb2 = ms.create_or_link_prototype(3, 0, {0, 0, 1, 0}, {0, 0}, {0.3, 0.3}, 0.25, 1).value;
    auto cc1 = ms.create_or_link_prototype(4, 0, {0, 0, 0, 1}, {0, 0}, {0.8, -0.8}, 0.25, 1).value;
    auto cc2 = ms.create_or_link_prototype(5, 0, {0.5, 0.5, 0, 0}, {0, 0}, {-0.8, 0.8}, 0.25, 1).value;
    ms.assert_relation(ca, r, cb1, 0.90, 2, 1, Polarity::Affirmed);
    ms.assert_relation(cb1, r, cc1, 0.89, 3, 1, Polarity::Affirmed);
    ms.assert_relation(ca, r, cb2, 0.89, 2, 1, Polarity::Affirmed);
    ms.assert_relation(cb2, r, cc2, 0.89, 3, 1, Polarity::Affirmed);

    auto mh = MkbCognitiveEngine::reason_multihop(ms, ca, kInvalidMkbId, r, 3, 64, 0.25);

    DeliberationInput q;
    q.observation = mk_vec({1, 0, 0, 0});
    q.enable_plasticity = false;
    q.allow_dam_retrieval = false;
    q.allow_mkb_attribute_retrieval = true;
    q.allow_mkb_relation_retrieval = true;
    q.allow_mkb_multihop_reasoning = true;
    q.mkb_query_relation_type = r;
    q.mkb_multihop_max_depth = 3;
    q.goal_obs = mk_vec({2, 0, 0, 0});
    q.allow_procedural_skill_gating = true;
    auto dres = ag.deliberate_step(q);

    out.s7_ambiguous_relation =
        mh.ambiguity_detected &&
        mh.competing_target_concept != kInvalidMkbId &&
        mh.epistemic_state == EpistemicState::Ambiguous &&
        dres.mkb_epistemic_state == EpistemicState::Ambiguous &&
        dres.action_deferred &&
        dres.decision_abstention_applied &&
        !dres.mkb_decoded_prediction_used;
    std::ostringstream d_s7;
    d_s7 << "mh_amb=" << mh.ambiguity_detected
         << " comp=" << (mh.competing_target_concept != kInvalidMkbId)
         << " mh_st=" << static_cast<int>(mh.epistemic_state)
         << " dres_st=" << static_cast<int>(dres.mkb_epistemic_state)
         << " def=" << dres.action_deferred
         << " abs=" << dres.decision_abstention_applied
         << " used_dec=" << dres.mkb_decoded_prediction_used
         << " active_cid=" << dres.active_mkb_concept_id
         << " dres_mh_amb=" << dres.mkb_multihop_result.ambiguity_detected;
    d_s7_str = d_s7.str();
  }

  record_check("AuditD", "s1_1hop", out.s1_1hop);
  record_check("AuditD", "s2_2hop_composition", out.s2_2hop);
  record_check("AuditD", "s3_3hop_transitive", out.s3_3hop);
  record_check("AuditD", "s4_4hop_bounded", out.s4_4hop_bounded);
  record_check("AuditD", "s5_missing_intermediate", out.s5_missing_intermediate);
  record_check("AuditD", "s6_contradictory_relation", out.s6_contradictory_relation);
  record_check("AuditD", "s7_ambiguous_relation_and_agent_abstention", out.s7_ambiguous_relation,
               out.s7_ambiguous_relation ? "" : d_s7_str);
  record_check("AuditD", "s8_incorrect_intermediate_pruned_and_blocked", out.s8_incorrect_intermediate);
  record_check("AuditD", "s9_ood_relation_unknown", out.s9_ood_relation);
  return out;
}

// ============================================================================
// AUDIT E: 10 Continual Learning + MKB Interaction Scenarios & Memory Accounting
// ============================================================================
struct AuditEResult {
  std::int64_t plateau_uord_delta = 0;
  std::int64_t plateau_aligned_delta = 0;
  std::size_t plateau_concepts = 0;
  std::size_t plateau_experiences = 0;
  std::size_t plateau_cl_bank = 0;
  std::size_t plateau_dam = 0;
  double forgetting_mse_t1_after_t3 = 0.0;
};

AuditEResult run_audit_e() {
  AuditEResult summary;

  // Scenarios 1, 2, 3, 8: New learning, Retention, Repeated learning, Catastrophic Forgetting
  {
    RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 2; cfg.action_dim = 2; cfg.vsa_dim = 256; cfg.seed = 2026117ULL;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent ag(cfg);

    const math::Vector o1 = mk_vec({1, 0, 0, 0}), t1 = mk_vec({0.85, -0.75});
    const math::Vector o2 = mk_vec({0, 1, 0, 0}), t2 = mk_vec({-0.80, 0.70});
    const math::Vector o3 = mk_vec({0, 0, 1, 0}), t3 = mk_vec({0.40, 0.85});

    auto train = [&](const math::Vector& o, const math::Vector& t, int n) {
      for (int i = 0; i < n; ++i) {
        DeliberationInput in;
        in.observation = o; in.target = t;
        in.enable_plasticity = true;
        in.allow_mkb_online_update = true;
        in.force_strategy = true;
        in.forced_strategy = CognitiveStrategy::PredictiveInference;
        (void)ag.deliberate_step(in);
      }
    };
    auto eval = [&](const math::Vector& o, const math::Vector& t) {
      DeliberationInput in;
      in.observation = o;
      in.enable_plasticity = false;
      in.allow_mkb_attribute_retrieval = true;
      in.allow_mkb_relation_retrieval = true;
      return mse_vec(ag.deliberate_step(in).output_prediction, t);
    };

    train(o1, t1, 12);
    const double mse_t1_init = eval(o1, t1);
    const std::size_t concepts_after_t1 = ag.mkb_store().concepts().size();

    // Scenario 3: Repeated learning of o1 should stay tight and NOT explode concepts
    train(o1, t1, 20);
    const double mse_t1_rep = eval(o1, t1);
    const std::size_t concepts_after_rep = ag.mkb_store().concepts().size();

    // Train Task 2 and Task 3 + consolidate
    train(o2, t2, 12);
    (void)ag.consolidate(4, 0.02);
    const double mse_t1_after_t2 = eval(o1, t1);
    train(o3, t3, 12);
    (void)ag.consolidate(4, 0.02);
    const double mse_t1_after_t3 = eval(o1, t1);
    summary.forgetting_mse_t1_after_t3 = mse_t1_after_t3;

    record_check("AuditE", "e1_new_learning_converges", mse_t1_init < 0.20);
    record_check("AuditE", "e2_retention_after_task2", mse_t1_after_t2 < 0.20);
    record_check("AuditE", "e3_repeated_learning_no_concept_explosion",
                 mse_t1_rep < 0.20 && concepts_after_rep <= concepts_after_t1 + 1);
    record_check("AuditE", "e8_catastrophic_forgetting_controlled_after_3_tasks", mse_t1_after_t3 < 0.22);
  }

  // Scenarios 4, 5, 6, 7: Conflict, Wrong-Concept Correction, Rule Revision, Post-Update Retrieval
  {
    RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 2; cfg.action_dim = 2; cfg.vsa_dim = 256; cfg.seed = 33317ULL;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent ag(cfg);
    auto& ms = ag.mkb_store();
    auto aid = ms.register_attribute_schema(AttributeValueKind::Boolean, true, -1, 1).value;
    auto r1 = ms.register_relation_type({}).value;
    auto r2 = ms.register_relation_type({}).value;
    auto r_eff = ms.register_relation_type({}).value;

    auto ca = ms.create_or_link_prototype(10, 0, {1, 0, 0, 0}, {0, 0}, {0.5, -0.5}, 0.25, 1).value;
    auto cb = ms.create_or_link_prototype(11, 0, {0, 1, 0, 0}, {0, 0}, {0.0, 0.0}, 0.25, 1).value;
    auto cc = ms.create_or_link_prototype(12, 0, {0, 0, 1, 0}, {0, 0}, {-0.7, -0.7}, 0.25, 1).value;
    AttributeValue vt; vt.kind = AttributeValueKind::Boolean; vt.bool_val = true;
    AttributeValue vf; vf.kind = AttributeValueKind::Boolean; vf.bool_val = false;
    ms.assert_attribute(ca, aid, vt, Polarity::Affirmed, 0.90, 2);
    ms.assert_attribute(ca, aid, vf, Polarity::Affirmed, 0.90, 3); // Conflict

    DeliberationInput qc;
    qc.observation = mk_vec({1, 0, 0, 0});
    qc.enable_plasticity = false;
    qc.allow_dam_retrieval = false;
    qc.mkb_query_attr_ids = {aid};
    auto r_conf = ag.deliberate_step(qc);
    record_check("AuditE", "e4_conflict_detected_and_deferred",
                 is_blocking_contradiction(r_conf.mkb_contradiction_status) && r_conf.action_deferred);

    // Scenario 5: Wrong-concept correction via resolve_attribute_conflict + expected_target correction
    std::uint64_t ver_true = 1;
    for (const auto& ab : ms.find_concept(ca)->attributes) {
      if (ab.attr_id == aid && ab.value.bool_val) ver_true = ab.version;
    }
    auto res_ok = ms.resolve_attribute_conflict(ca, aid, ver_true, 4);
    ms.update_prototype_state(ca, {1, 0, 0, 0}, {0, 0}, {0.85, 0.85}, 0.25, 5, 5);
    auto r_fixed = ag.deliberate_step(qc);
    const double mse_corrected = mse_vec(r_fixed.output_prediction, mk_vec({0.85, 0.85}));
    std::ostringstream d_e5;
    d_e5 << "res_ok=" << res_ok.ok()
         << " contra=" << contradiction_status_name(r_fixed.mkb_contradiction_status)
         << " deferred=" << r_fixed.action_deferred
         << " mse=" << mse_corrected
         << " pred=(" << r_fixed.output_prediction[0] << "," << r_fixed.output_prediction[1] << ")"
         << " src=" << r_fixed.mkb_flow_trace.reconstruction_source
         << " used_decode=" << r_fixed.mkb_decoded_prediction_used;
    record_check("AuditE", "e5_wrong_concept_correction_restores_accuracy",
                 res_ok.ok() && !is_blocking_contradiction(r_fixed.mkb_contradiction_status) &&
                     !r_fixed.action_deferred && mse_corrected < 0.25,
                 d_e5.str());

    // Scenario 6 & 7: Rule discovery inside agent.mkb_rule_discovery() + online concept C update -> post-update retrieval from A
    auto& rd = ag.mkb_rule_discovery();
    std::uint64_t st = 20;
    for (int i = 0; i < 6; ++i) {
      auto x = ms.create_concept(st, 1).value;
      auto y = ms.create_concept(st, 1).value;
      auto z = ms.create_concept(st, 1).value;
      ms.assert_relation(x, r1, y, 0.91, st, 1);
      ms.assert_relation(y, r2, z, 0.91, st + 1, 1);
      ms.assert_relation(x, r_eff, z, 0.91, st + 2, 1);
      rd.observe_triple(x, r1, y, Polarity::Affirmed, st, 1);
      rd.observe_triple(y, r2, z, Polarity::Affirmed, st + 1, 1);
      rd.observe_triple(x, r_eff, z, Polarity::Affirmed, st + 2, 1);
      st += 5;
    }
    auto dsum = rd.run_discovery_cycle(ms, st + 1, true);
    ms.assert_relation(ca, r1, cb, 0.93, st + 2, 1);
    ms.assert_relation(cb, r2, cc, 0.93, st + 3, 1);
    ms.update_prototype_state(cc, {0, 0, 1, 0}, {0, 0}, {0.90, -0.90}, 0.25, 8, st + 4);

    DeliberationInput qmh;
    qmh.observation = mk_vec({1, 0, 0, 0});
    qmh.enable_plasticity = false;
    qmh.allow_dam_retrieval = false;
    qmh.mkb_query_attr_ids = {aid};
    qmh.mkb_query_relation_type = r_eff;
    qmh.mkb_multihop_max_depth = 3;
    auto rmh = ag.deliberate_step(qmh);
    const double mse_post_upd = mse_vec(rmh.output_prediction, mk_vec({0.90, -0.90}));
    std::ostringstream d_e7;
    d_e7 << "path_found=" << rmh.mkb_multihop_result.path_found
         << " mse=" << mse_post_upd
         << " pred=(" << rmh.output_prediction[0] << "," << rmh.output_prediction[1] << ")"
         << " src=" << rmh.mkb_flow_trace.reconstruction_source
         << " deferred=" << rmh.action_deferred
         << " mh_conf=" << rmh.mkb_multihop_result.chain_confidence;
    record_check("AuditE", "e6_agent_rule_revision_and_discovery_active", dsum.active_rules_total == 1);
    record_check("AuditE", "e7_post_update_retrieval_uses_updated_target",
                 rmh.mkb_multihop_result.path_found && mse_post_upd < 0.25,
                 d_e7.str());
  }

  // Scenarios 9 & 10: Bounded memory growth + 10000-step long-horizon plateau (5k->10k post-DAM saturation)
  {
    RedQueenConfig cfg;
    cfg.obs_dim = 6; cfg.target_dim = 2; cfg.action_dim = 2; cfg.vsa_dim = 256; cfg.seed = 44417ULL;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent ag(cfg);

    std::size_t uord_5k = 0, aligned_5k = 0, uord_10k = 0, aligned_10k = 0;
    for (std::size_t t = 1; t <= 10000; ++t) {
      math::Vector obs(6, 0.0), tgt(2, 0.0);
      for (std::size_t i = 0; i < 6; ++i) obs[i] = std::sin(0.19 * static_cast<double>(t) + 0.43 * static_cast<double>(i));
      tgt[0] = std::cos(0.13 * static_cast<double>(t));
      tgt[1] = std::sin(0.17 * static_cast<double>(t));
      DeliberationInput in;
      in.observation = obs; in.target = tgt;
      in.enable_plasticity = true;
      in.allow_mkb_attribute_retrieval = true;
      in.allow_mkb_relation_retrieval = true;
      in.allow_mkb_multihop_reasoning = true;
      in.allow_mkb_online_update = true;
      (void)ag.deliberate_step(in);
      if (t == 5000) {
        uord_5k = mallinfo2().uordblks;
        aligned_5k = core::MemoryTracker::instance().snapshot().tracked_live_bytes;
      }
    }
    const auto mt10 = core::MemoryTracker::instance().snapshot();
    uord_10k = mallinfo2().uordblks;
    aligned_10k = mt10.tracked_live_bytes;
    summary.plateau_uord_delta = static_cast<std::int64_t>(uord_10k) - static_cast<std::int64_t>(uord_5k);
    summary.plateau_aligned_delta = static_cast<std::int64_t>(aligned_10k) - static_cast<std::int64_t>(aligned_5k);
    summary.plateau_concepts = ag.mkb_store().concepts().size();
    summary.plateau_experiences = ag.mkb_store().experiences().size();
    summary.plateau_cl_bank = ag.continual_bank().records().size();
    summary.plateau_dam = ag.ltm().hippocampus().retention_stats().pattern_count;

    const bool containers_bounded =
        summary.plateau_experiences <= 2600 &&
        summary.plateau_concepts <= 300 &&
        summary.plateau_cl_bank <= 600 &&
        summary.plateau_dam <= 4096;  // DenseAssociativeMemoryConfig::max_patterns = 4096
    const bool heap_plateau =
        std::abs(summary.plateau_uord_delta) < 512 * 1024 &&
        std::abs(summary.plateau_aligned_delta) < 512 * 1024;
    record_check("AuditE", "e9_bounded_container_growth_10k_steps", containers_bounded);
    record_check("AuditE", "e10_long_horizon_heap_and_aligned_plateau_5k_10k", heap_plateau && mt10.os_vm_rss_kb > 0);
  }
  return summary;
}

// ============================================================================
// AUDIT F: Determinism & Populated-MKB Parity Fingerprint
// ============================================================================
struct ParityDigest {
  std::uint64_t linalg_digest = 0;
  std::uint64_t mkb_store_digest = 0;
  std::uint64_t rule_discovery_digest = 0;
  std::uint64_t multihop_digest = 0;
  std::uint64_t agent_pred_digest = 0;
  std::uint64_t agent_dec_digest = 0;
  bool all_finite = true;
};

ParityDigest run_populated_parity_digest() {
  ParityDigest d;
  d.linalg_digest = 14695981039346656037ULL;
  for (std::size_t n : {std::size_t(5), std::size_t(17), std::size_t(65), std::size_t(259)}) {
    math::Vector a(n, 0.0), b(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = std::sin(0.11 * static_cast<double>(i + 1) + 0.05 * static_cast<double>(n));
      b[i] = std::cos(0.17 * static_cast<double>(i + 1) - 0.03 * static_cast<double>(n));
    }
    const double dotv = math::dot(a.span(), b.span());
    const double cosv = math::cosine_similarity(a.span(), b.span());
    if (!std::isfinite(dotv) || !std::isfinite(cosv)) d.all_finite = false;
    d.linalg_digest = fnv_mix(d.linalg_digest, fbits(dotv));
    d.linalg_digest = fnv_mix(d.linalg_digest, fbits(cosv));
  }

  RedQueenConfig cfg;
  cfg.seed = 98765117ULL;
  cfg.obs_dim = 8; cfg.latent_dim = 12; cfg.action_dim = 4; cfg.target_dim = 4; cfg.vsa_dim = 512;
  cfg.enable_mkb_cognitive_coupling = true;
  RedQueenAgent ag(cfg);
  ag.register_procedural_skill(make_skill({1, 0, 0, 0, 0, 0, 0, 0}));
  auto& ms = ag.mkb_store();
  auto a_b = ms.register_attribute_schema(AttributeValueKind::Boolean, true, -1, 1).value;
  auto a_v = ms.register_attribute_schema(AttributeValueKind::NumericVector, false, -1, 1).value;
  BinaryRelationType rs; rs.is_antisymmetric = true;
  auto r1 = ms.register_relation_type(rs).value;
  auto r2 = ms.register_relation_type(rs).value;
  auto rg = ms.register_relation_type(rs).value;

  std::vector<BinaryConceptId> cids;
  for (int i = 0; i < 12; ++i) {
    std::vector<double> o(8, 0.0), l(12, 0.0), t(4, 0.0);
    for (std::size_t k = 0; k < 8; ++k) o[k] = std::cos(0.31 * (i + 1) + 0.47 * k);
    for (std::size_t k = 0; k < 4; ++k) t[k] = std::sin(0.23 * (i + 1) + 0.59 * k);
    auto cid = ms.create_or_link_prototype(static_cast<std::size_t>(50 + i),
                                          static_cast<std::uint64_t>(0x5000 + i),
                                          o, l, t, 0.30, static_cast<std::uint64_t>(i + 1)).value;
    cids.push_back(cid);
    auto ex = ms.record_experience(make_exp(static_cast<std::uint64_t>(i + 1), 1, o, 0.9)).value;
    AttributeValue bv; bv.kind = AttributeValueKind::Boolean; bv.bool_val = (i % 2 == 0);
    AttributeValue vv; vv.kind = AttributeValueKind::NumericVector; vv.vec_val = t;
    ms.assert_attribute(cid, a_b, bv, Polarity::Affirmed, 0.89, static_cast<std::uint64_t>(i + 1), ex);
    ms.assert_attribute(cid, a_v, vv, Polarity::Affirmed, 0.87, static_cast<std::uint64_t>(i + 1), ex);
  }

  auto& rd = ag.mkb_rule_discovery();
  std::uint64_t step = 20;
  for (int i = 0; i < 4; ++i) {
    auto a = cids[static_cast<std::size_t>(i * 3)];
    auto b = cids[static_cast<std::size_t>(i * 3 + 1)];
    auto c = cids[static_cast<std::size_t>(i * 3 + 2)];
    ms.assert_relation(a, r1, b, 0.92, step, 1);
    ms.assert_relation(b, r2, c, 0.90, step + 1, 1);
    ms.assert_relation(a, rg, c, 0.91, step + 2, 1);
    rd.observe_triple(a, r1, b, Polarity::Affirmed, step, 1);
    rd.observe_triple(b, r2, c, Polarity::Affirmed, step + 1, 1);
    rd.observe_triple(a, rg, c, Polarity::Affirmed, step + 2, 1);
    step += 5;
  }
  (void)rd.run_discovery_cycle(ms, step + 1, true);

  d.mkb_store_digest = 14695981039346656037ULL;
  d.mkb_store_digest = fnv_mix(d.mkb_store_digest, ms.concepts().size());
  d.mkb_store_digest = fnv_mix(d.mkb_store_digest, ms.relations().size());
  d.mkb_store_digest = fnv_mix(d.mkb_store_digest, ms.experiences().size());
  for (BinaryConceptId cid : cids) {
    const auto* cr = ms.find_concept(cid);
    auto nn = ms.find_nearest_concept(cr->obs_centroid, 0.5);
    d.mkb_store_digest = fnv_mix(d.mkb_store_digest, nn.concept_id);
    d.mkb_store_digest = fnv_mix(d.mkb_store_digest, fbits(nn.cosine));
  }

  d.rule_discovery_digest = 14695981039346656037ULL;
  for (const auto& rl : rd.rules()) {
    d.rule_discovery_digest = fnv_mix(d.rule_discovery_digest, rl.rule_id);
    d.rule_discovery_digest = fnv_mix(d.rule_discovery_digest, static_cast<std::uint64_t>(rl.lifecycle));
    d.rule_discovery_digest = fnv_mix(d.rule_discovery_digest, fbits(rl.confidence));
  }

  auto mh = MkbCognitiveEngine::reason_multihop(ms, cids[0], cids[2], rg, 3);
  d.multihop_digest = 14695981039346656037ULL;
  d.multihop_digest = fnv_mix(d.multihop_digest, mh.path_found ? 1ULL : 0ULL);
  d.multihop_digest = fnv_mix(d.multihop_digest, mh.hops_used);
  d.multihop_digest = fnv_mix(d.multihop_digest, fbits(mh.chain_confidence));

  d.agent_pred_digest = 14695981039346656037ULL;
  d.agent_dec_digest = 14695981039346656037ULL;
  for (int t = 0; t < 24; ++t) {
    const auto* cr = ms.find_concept(cids[static_cast<std::size_t>(t % cids.size())]);
    DeliberationInput inp;
    inp.observation = mk_vec_v(cr->obs_centroid);
    inp.target = mk_vec_v(cr->expected_target);
    inp.enable_plasticity = (t % 3 != 2);
    inp.allow_mkb_attribute_retrieval = true;
    inp.allow_mkb_relation_retrieval = true;
    inp.allow_mkb_multihop_reasoning = true;
    inp.allow_mkb_online_update = true;
    inp.mkb_query_attr_ids = {a_b, a_v};
    inp.mkb_query_relation_type = (t % 6 == 5) ? rg : r1;
    inp.goal_obs = mk_vec({1, 0, 0, 0, 0, 0, 0, 0});
    inp.allow_procedural_skill_gating = true;
    auto r = ag.deliberate_step(inp);
    if (!r.output_prediction.is_finite() || !std::isfinite(r.mkb_unified_uncertainty)) {
      d.all_finite = false;
    }
    for (std::size_t k = 0; k < r.output_prediction.size(); ++k) {
      d.agent_pred_digest = fnv_mix(d.agent_pred_digest, fbits(r.output_prediction[k]));
    }
    d.agent_dec_digest = fnv_mix(d.agent_dec_digest, static_cast<std::uint64_t>(r.reasoning_decision));
    d.agent_dec_digest = fnv_mix(d.agent_dec_digest, static_cast<std::uint64_t>(r.mkb_epistemic_state));
    d.agent_dec_digest = fnv_mix(d.agent_dec_digest, r.action_deferred ? 1ULL : 0ULL);
  }
  return d;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir;
  std::string parity_tag;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    else if (a == "--parity-tag" && i + 1 < argc) parity_tag = argv[++i];
  }

  const auto b = run_audit_b();
  const auto c = run_audit_c();
  const auto d = run_audit_d();
  const auto e = run_audit_e();
  const auto f1 = run_populated_parity_digest();
  const auto f2 = run_populated_parity_digest();

  record_check("AuditF", "f1_populated_mkb_deterministic_bit_identical",
               f1.all_finite && f1.linalg_digest == f2.linalg_digest &&
                   f1.mkb_store_digest == f2.mkb_store_digest &&
                   f1.rule_discovery_digest == f2.rule_discovery_digest &&
                   f1.multihop_digest == f2.multihop_digest &&
                   f1.agent_pred_digest == f2.agent_pred_digest &&
                   f1.agent_dec_digest == f2.agent_dec_digest);

  if (!out_dir.empty()) {
    std::filesystem::create_directories(out_dir);
    if (!parity_tag.empty()) {
      std::ofstream pf(out_dir + "/audit_1_1_7_parity_" + parity_tag + ".json");
      pf << "{\n"
         << "  \"backend_tag\": \"" << parity_tag << "\",\n"
         << "  \"all_finite\": " << (f1.all_finite ? "true" : "false") << ",\n"
         << "  \"linalg_digest\": \"" << hex64(f1.linalg_digest) << "\",\n"
         << "  \"mkb_store_digest\": \"" << hex64(f1.mkb_store_digest) << "\",\n"
         << "  \"rule_discovery_digest\": \"" << hex64(f1.rule_discovery_digest) << "\",\n"
         << "  \"multihop_digest\": \"" << hex64(f1.multihop_digest) << "\",\n"
         << "  \"agent_pred_digest\": \"" << hex64(f1.agent_pred_digest) << "\",\n"
         << "  \"agent_dec_digest\": \"" << hex64(f1.agent_dec_digest) << "\"\n"
         << "}\n";
    } else {
      std::ofstream jf(out_dir + "/audit_1_1_7_results.json");
      jf << std::fixed << std::setprecision(6) << "{\n"
         << "  \"passed\": " << g_pass << ",\n"
         << "  \"failed\": " << g_fail << ",\n"
         << "  \"audit_b\": {\n"
         << "    \"mse_off\": " << b.mse_off << ",\n"
         << "    \"mse_irrelevant\": " << b.mse_irrelevant << ",\n"
         << "    \"mse_relevant\": " << b.mse_relevant << ",\n"
         << "    \"mse_before_update\": " << b.mse_before_update << ",\n"
         << "    \"mse_updated\": " << b.mse_updated << ",\n"
         << "    \"conflict_deferred\": " << (b.conflict_deferred ? "true" : "false") << ",\n"
         << "    \"conflict_abstained\": " << (b.conflict_abstained ? "true" : "false") << "\n"
         << "  },\n"
         << "  \"audit_c\": {\n"
         << "    \"active_before_shift\": " << c.active_before_shift << ",\n"
         << "    \"active_after_shift\": " << c.active_after_shift << ",\n"
         << "    \"rejected_after_shift\": " << c.rejected_after_shift << ",\n"
         << "    \"uninstalled_count\": " << c.uninstalled_count << ",\n"
         << "    \"post_withdrawal_old_rule_blocked\": " << (c.post_withdrawal_old_rule_blocked ? "true" : "false") << ",\n"
         << "    \"post_shift_new_rule_works\": " << (c.post_shift_new_rule_works ? "true" : "false") << ",\n"
         << "    \"spurious_control_rejected\": " << (c.spurious_control_rejected ? "true" : "false") << ",\n"
         << "    \"temporal_control_rejected\": " << (c.temporal_control_rejected ? "true" : "false") << "\n"
         << "  },\n"
         << "  \"audit_d_scenarios\": {\n"
         << "    \"1hop\": " << (d.s1_1hop ? "true" : "false") << ",\n"
         << "    \"2hop\": " << (d.s2_2hop ? "true" : "false") << ",\n"
         << "    \"3hop\": " << (d.s3_3hop ? "true" : "false") << ",\n"
         << "    \"4hop_bounded\": " << (d.s4_4hop_bounded ? "true" : "false") << ",\n"
         << "    \"missing_intermediate\": " << (d.s5_missing_intermediate ? "true" : "false") << ",\n"
         << "    \"contradictory_relation\": " << (d.s6_contradictory_relation ? "true" : "false") << ",\n"
         << "    \"ambiguous_relation\": " << (d.s7_ambiguous_relation ? "true" : "false") << ",\n"
         << "    \"incorrect_intermediate\": " << (d.s8_incorrect_intermediate ? "true" : "false") << ",\n"
         << "    \"ood_relation\": " << (d.s9_ood_relation ? "true" : "false") << "\n"
         << "  },\n"
         << "  \"audit_e\": {\n"
         << "    \"forgetting_mse_t1_after_t3\": " << e.forgetting_mse_t1_after_t3 << ",\n"
         << "    \"plateau_2k_6k_uord_delta\": " << e.plateau_uord_delta << ",\n"
         << "    \"plateau_2k_6k_aligned_delta\": " << e.plateau_aligned_delta << ",\n"
         << "    \"concepts_6k\": " << e.plateau_concepts << ",\n"
         << "    \"experiences_6k\": " << e.plateau_experiences << ",\n"
         << "    \"cl_bank_6k\": " << e.plateau_cl_bank << ",\n"
         << "    \"dam_patterns_6k\": " << e.plateau_dam << "\n"
         << "  },\n"
         << "  \"checks\": [\n";
      for (std::size_t i = 0; i < g_records.size(); ++i) {
        const auto& r = g_records[i];
        jf << "    {\"section\": \"" << r.section << "\", \"name\": \"" << r.name
           << "\", \"passed\": " << (r.passed ? "true" : "false") << "}"
           << (i + 1 < g_records.size() ? "," : "") << "\n";
      }
      jf << "  ]\n}\n";
    }
  }

  std::cout << "[PHASE 1.1.7 AUDIT] passed=" << g_pass << " failed=" << g_fail << "\n";
  return (g_fail == 0) ? 0 : 1;
}
