#include "redqueen/core/fingerprint.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/mkb/mkb_cognitive_engine.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_rule_discovery.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace redqueen;
using namespace redqueen::mkb;
using namespace redqueen::engine;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::cerr << "[FAIL] " << name << "\n";
  }
}

math::Vector mk_vec(std::initializer_list<double> xs) {
  math::Vector v(xs.size(), 0.0);
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

double mse_v(const math::Vector& a, const math::Vector& b) {
  if (a.size() != b.size() || a.empty()) return 1.0;
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(a.size());
}

std::uint64_t fbits(double d) noexcept {
  std::uint64_t u = 0;
  std::memcpy(&u, &d, sizeof(u));
  return u;
}

std::uint64_t mix64(std::uint64_t h, std::uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) {
    h ^= (v >> (b * 8)) & 0xFFULL;
    h *= 1099511628211ULL;
  }
  return h;
}

void test_legacy_mkb_off_defaults() {
  RedQueenConfig cfg;
  check(!cfg.enable_mkb_cognitive_coupling, "default_mkb_coupling_is_off");
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.action_dim = 2;
  RedQueenAgent a1(cfg), a2(cfg);

  for (int t = 0; t < 5; ++t) {
    DeliberationInput in;
    in.observation = mk_vec({0.8, -0.2, 0.1, 0.0});
    in.target = mk_vec({0.5, -0.5});
    in.enable_plasticity = true;
    auto r1 = a1.deliberate_step(in);
    auto r2 = a2.deliberate_step(in);
    check(!r1.mkb_gate_used && !r1.mkb_decoded_prediction_used, "mkb_off_does_not_gate_or_decode");
    check(r1.output_prediction.size() == 2 &&
              fbits(r1.output_prediction[0]) == fbits(r2.output_prediction[0]) &&
              fbits(r1.output_prediction[1]) == fbits(r2.output_prediction[1]),
          "mkb_off_bit_identical_determinism");
  }
  check(a1.mkb_store().concepts().empty(), "mkb_off_leaves_store_empty");
}

void test_b1_native_mkb_without_override() {
  const math::Vector obs_a = mk_vec({1.0, 0.0, 0.0, 0.0});
  const math::Vector obs_c = mk_vec({0.0, 0.0, 1.0, 0.0});
  const math::Vector tgt_a = mk_vec({0.80, -0.75});
  const math::Vector tgt_d_1hop = mk_vec({-0.80, 0.70});
  const math::Vector tgt_c_ep1 = mk_vec({-0.65, -0.80});
  const math::Vector tgt_c_ep2 = mk_vec({0.60, 0.85});

  auto run_arm = [&](int arm, double& out_1hop_mse, double& out_2hop_mse,
                     double& out_ep2_mse, bool& out_abstained) {
    RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 2;
    cfg.action_dim = 2;
    cfg.vsa_dim = 256;
    cfg.seed = 777;
    cfg.enable_mkb_cognitive_coupling = (arm > 0);
    RedQueenAgent ag(cfg);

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
    auto r1hop = ms.register_relation_type(rs).value;
    auto reff = ms.register_relation_type(rs).value;
    {
      auto& rmap = const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
          ms.relation_types());
      rmap[r1].compositions.push_back({r2, reff, 0.92, true});
    }

    BinaryConceptId ca = ms.find_nearest_concept({1, 0, 0, 0}, 0.5).concept_id;
    BinaryConceptId cb = ms.create_or_link_prototype(301, 0, {0, 1, 0, 0}, {0, 0}, {0, 0}, 0.25, 13).value;
    BinaryConceptId cc = ms.find_nearest_concept({0, 0, 1, 0}, 0.5).concept_id;
    BinaryConceptId cd = ms.create_or_link_prototype(303, 0, {0, 0, 0, 1}, {0, 0}, {tgt_d_1hop[0], tgt_d_1hop[1]}, 0.25, 13).value;
    if (auto* mc_c = ms.find_concept_mut(cc)) {
      mc_c->expected_target = {tgt_c_ep1[0], tgt_c_ep1[1]};
    }

    AttributeValue bv;
    bv.kind = AttributeValueKind::Boolean;
    bv.bool_val = true;
    ms.assert_attribute(ca, attr, bv, Polarity::Affirmed, 0.92, 14);
    ms.assert_relation(ca, r1hop, cd, 0.92, 14, 1, Polarity::Affirmed);
    ms.assert_relation(ca, r1, cb, 0.92, 14, 1, Polarity::Affirmed);
    ms.assert_relation(cb, r2, cc, 0.90, 15, 1, Polarity::Affirmed);

    // 1-hop
    DeliberationInput q1;
    q1.observation = obs_a;
    q1.enable_plasticity = false;
    q1.allow_dam_retrieval = false;
    q1.allow_mkb_attribute_retrieval = (arm >= 1);
    q1.allow_mkb_relation_retrieval = (arm >= 1);
    q1.allow_mkb_multihop_reasoning = (arm >= 2);
    q1.mkb_query_attr_ids = {attr};
    q1.mkb_query_relation_type = r1hop;
    auto res1 = ag.deliberate_step(q1);
    out_1hop_mse = mse_v(res1.output_prediction, tgt_d_1hop);

    // 2-hop
    DeliberationInput q2;
    q2.observation = obs_a;
    q2.enable_plasticity = false;
    q2.allow_dam_retrieval = false;
    q2.allow_mkb_attribute_retrieval = (arm >= 1);
    q2.allow_mkb_relation_retrieval = (arm >= 1);
    q2.allow_mkb_multihop_reasoning = (arm >= 2);
    q2.mkb_query_attr_ids = {attr};
    q2.mkb_query_relation_type = reff;
    auto res2 = ag.deliberate_step(q2);
    out_2hop_mse = mse_v(res2.output_prediction, tgt_c_ep1);

    // Episode-2 update on C -> re-query from A
    for (int i = 0; i < 6; ++i) {
      DeliberationInput u;
      u.observation = obs_c;
      u.target = tgt_c_ep2;
      u.enable_plasticity = true;
      u.allow_dam_write = false;
      u.allow_mkb_online_update = (arm == 3);
      u.force_strategy = true;
      u.forced_strategy = CognitiveStrategy::PredictiveInference;
      (void)ag.deliberate_step(u);
    }
    DeliberationInput q3 = q2;
    q3.allow_mkb_online_update = (arm == 3);
    auto res3 = ag.deliberate_step(q3);
    out_ep2_mse = mse_v(res3.output_prediction, tgt_c_ep2);

    // Contradiction abstention on cb -> cc
    ms.assert_relation(cb, r2, cc, 0.88, 25, 2, Polarity::Negated);
    DeliberationInput q4 = q2;
    auto res4 = ag.deliberate_step(q4);
    out_abstained = res4.action_deferred && res4.decision_abstention_applied;
  };

  double m1_off = 0, m2_off = 0, me_off = 0; bool a_off = false;
  double m1_ret = 0, m2_ret = 0, me_ret = 0; bool a_ret = false;
  double m1_mh = 0, m2_mh = 0, me_mh = 0; bool a_mh = false;
  double m1_full = 0, m2_full = 0, me_full = 0; bool a_full = false;
  run_arm(0, m1_off, m2_off, me_off, a_off);
  run_arm(1, m1_ret, m2_ret, me_ret, a_ret);
  run_arm(2, m1_mh, m2_mh, me_mh, a_mh);
  run_arm(3, m1_full, m2_full, me_full, a_full);

  check(m1_ret < m1_off * 0.25, "b1_retrieval_improves_1hop_without_override");
  check(m2_mh < m2_ret * 0.25, "b1_multihop_improves_2hop_without_override");
  check(me_full < me_mh * 0.25, "b1_online_update_improves_ep2_without_override");
  check(!a_off && a_mh && a_full, "b1_contradiction_triggers_abstention_when_multihop_active");
}

void test_g_mem_guard_on_online_update() {
  RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.action_dim = 2;
  cfg.enable_mkb_cognitive_coupling = true;
  RedQueenAgent ag(cfg);

  // Warm up with FastAssociativeRecall forced strategy (g_mem = 0.85 >= 0.70): MKB online update must be skipped!
  DeliberationInput in;
  in.observation = mk_vec({1.0, 0.0, 0.0, 0.0});
  in.target = mk_vec({0.5, -0.5});
  in.enable_plasticity = true;
  in.allow_mkb_online_update = true;
  in.force_strategy = true;
  in.forced_strategy = CognitiveStrategy::FastAssociativeRecall;
  auto r = ag.deliberate_step(in);
  check(!r.mkb_flow_trace.learning_update_performed, "g_mem_above_0_7_blocks_mkb_online_update");
}

void test_rule_discovery_heldout_and_neg_controls() {
  // Positive held-out test + incomplete-evidence abstention
  MkbConceptStore store;
  MkbRuleDiscoveryEngine engine;
  auto add_r = [&](bool tr) {
    BinaryRelationType t;
    t.is_transitive = tr;
    t.is_antisymmetric = true;
    return store.register_relation_type(t).value;
  };
  auto r1 = add_r(false), r2 = add_r(false), rt = add_r(true);
  std::uint64_t step = 10;
  for (int i = 0; i < 6; ++i) {
    auto a = store.create_concept(step, 1).value;
    auto b = store.create_concept(step, 1).value;
    auto c = store.create_concept(step, 1).value;
    store.assert_relation(a, r1, b, 0.90, step, 1, Polarity::Affirmed);
    store.assert_relation(b, r2, c, 0.90, step + 1, 1, Polarity::Affirmed);
    store.assert_relation(a, rt, c, 0.90, step + 2, 1, Polarity::Affirmed);
    engine.observe_triple(a, r1, b, Polarity::Affirmed, step, 1);
    engine.observe_triple(b, r2, c, Polarity::Affirmed, step + 1, 1);
    engine.observe_triple(a, rt, c, Polarity::Affirmed, step + 2, 1);
    step += 5;
  }
  auto sum = engine.run_discovery_cycle(store, step + 1, true);
  check(sum.active_rules_total == 1, "b4_discovers_observed_rule");

  // Unseen concept triple
  auto hx = store.create_concept(step, 99).value;
  auto hy = store.create_concept(step, 99).value;
  auto hz = store.create_concept(step, 99).value;
  store.assert_relation(hx, r1, hy, 0.92, step, 99, Polarity::Affirmed);
  store.assert_relation(hy, r2, hz, 0.92, step + 1, 99, Polarity::Affirmed);
  auto res = MkbCognitiveEngine::reason_multihop(store, hx, hz, rt, 3, 64, 0.2);
  check(res.path_found && res.inferred_relation_type == rt, "b4_heldout_cross_domain_recomb");

  // Incomplete chain abstention
  auto inc = MkbCognitiveEngine::reason_multihop(store, hx, hy, rt, 3, 64, 0.2);
  check(!inc.path_found && inc.incomplete_path, "b4_incomplete_evidence_abstains");

  // Negative control: misleading temporal order must be rejected
  MkbConceptStore nstore;
  MkbRuleDiscoveryEngine neng;
  auto nr1 = nstore.register_relation_type({}).value;
  auto nr2 = nstore.register_relation_type({}).value;
  auto nrt = nstore.register_relation_type({}).value;
  step = 10;
  for (int i = 0; i < 6; ++i) {
    auto a = nstore.create_concept(step, 1).value;
    auto b = nstore.create_concept(step, 1).value;
    auto c = nstore.create_concept(step, 1).value;
    nstore.assert_relation(a, nrt, c, 0.90, step, 1, Polarity::Affirmed);
    nstore.assert_relation(a, nr1, b, 0.90, step + 3, 1, Polarity::Affirmed);
    nstore.assert_relation(b, nr2, c, 0.90, step + 6, 1, Polarity::Affirmed);
    neng.observe_triple(a, nrt, c, Polarity::Affirmed, step, 1);
    neng.observe_triple(a, nr1, b, Polarity::Affirmed, step + 3, 1);
    neng.observe_triple(b, nr2, c, Polarity::Affirmed, step + 6, 1);
    step += 10;
  }
  auto nsum = neng.run_discovery_cycle(nstore, step + 1, true);
  check(nsum.active_rules_total == 0, "b5_misleading_temporal_rejected");
}

void test_populated_mkb_digest_determinism() {
  auto run_once = []() {
    RedQueenConfig cfg;
    cfg.obs_dim = 6;
    cfg.latent_dim = 8;
    cfg.target_dim = 2;
    cfg.action_dim = 2;
    cfg.seed = 31415;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent ag(cfg);
    auto& ms = ag.mkb_store();
    auto attr = ms.register_attribute_schema(AttributeValueKind::BinaryNumber).value;
    auto cid = ms.create_or_link_prototype(11, 0x11, {1, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
                                           {0.4, -0.4}, 0.25, 1).value;
    AttributeValue av;
    av.kind = AttributeValueKind::BinaryNumber;
    av.num_val = BinaryNumericValue::from_i64(42);
    ms.assert_attribute(cid, attr, av, Polarity::Affirmed, 0.9, 2);

    std::uint64_t h = 14695981039346656037ULL;
    for (int t = 0; t < 10; ++t) {
      DeliberationInput in;
      in.observation = mk_vec({1.0, 0.0, 0.0, 0.0, 0.0, 0.0});
      in.target = mk_vec({0.4, -0.4});
      in.allow_mkb_attribute_retrieval = true;
      in.allow_mkb_online_update = true;
      in.mkb_query_attr_ids = {attr};
      auto r = ag.deliberate_step(in);
      for (std::size_t d = 0; d < r.output_prediction.size(); ++d) {
        h = mix64(h, fbits(r.output_prediction[d]));
      }
      h = mix64(h, static_cast<std::uint64_t>(r.reasoning_decision));
    }
    return h;
  };
  check(run_once() == run_once(), "c1_populated_mkb_deterministic_digest");
}

void test_portable_project_root_from_tmp() {
  const auto orig = std::filesystem::current_path();
  std::filesystem::current_path("/tmp");
  const auto root = core::ExperimentFingerprint::find_project_root();
  std::filesystem::current_path(orig);
  check(!root.empty() && std::filesystem::exists(root / "include/redqueen/core/fingerprint.hpp"),
        "d_find_project_root_works_from_tmp");
}

}  // namespace

int main() {
  test_legacy_mkb_off_defaults();
  test_b1_native_mkb_without_override();
  test_g_mem_guard_on_online_update();
  test_rule_discovery_heldout_and_neg_controls();
  test_populated_mkb_digest_determinism();
  test_portable_project_root_from_tmp();

  std::cout << "[PHASE 1.1.6 CLOSURE TESTS] passed=" << g_pass << " failed=" << g_fail << "\n";
  return (g_fail == 0) ? 0 : 1;
}
