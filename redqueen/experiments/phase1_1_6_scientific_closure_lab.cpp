#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/mkb/mkb_cognitive_engine.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_rule_discovery.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace redqueen;
using namespace redqueen::mkb;
using namespace redqueen::engine;

namespace {

math::Vector make_vec(const std::vector<double>& xs) {
  math::Vector v(xs.size(), 0.0);
  for (std::size_t i = 0; i < xs.size(); ++i) v[i] = xs[i];
  return v;
}

double vec_mse(const math::Vector& a, const math::Vector& b) {
  if (a.size() != b.size() || a.empty()) return 1.0;
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(a.size());
}

std::uint64_t double_bits(double x) noexcept {
  std::uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

std::string hex64(std::uint64_t v) {
  std::ostringstream os;
  os << "0x" << std::hex << std::setfill('0') << std::setw(16) << v;
  return os.str();
}

std::uint64_t fnv_mix(std::uint64_t h, std::uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) {
    h ^= (v >> (b * 8)) & 0xFFULL;
    h *= 1099511628211ULL;
  }
  return h;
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
  sk.name = "actuate_goal";
  sk.rel_goal_dir = make_vec(gdir);
  sk.rel_subgoal = make_vec(gdir);
  sk.first_action = make_vec({0.30, 0.0});
  sk.expected_gain = 0.5;
  sk.confidence = 0.90;
  sk.validation_ema = 0.90;
  sk.validation_successes = 6;
  sk.source_domain_id = "default";
  sk.required_budget = 0.1;
  return sk;
}

// ============================================================================
// B1: Native MKB Causal Validation WITHOUT override_mkb_target
// ============================================================================
struct B1ProbeTrace {
  std::uint64_t seed = 0;
  std::string arm;
  std::string probe_name;
  BinaryConceptId origin_cid = kInvalidMkbId;
  std::size_t attrs_retrieved = 0;
  std::size_t rels_retrieved = 0;
  std::vector<BinaryConceptId> path_nodes;
  double chain_confidence = 0.0;
  std::string contradiction_status;
  std::string reasoning_decision;
  std::string reconstruction_source;
  bool action_deferred = false;
  std::string skill_gate_outcome;
  double mse = 0.0;
  std::vector<double> pred;
  std::vector<double> truth;
};

struct B1ArmSummary {
  std::string name;
  double mse_1hop_sum = 0.0;
  double mse_2hop_sum = 0.0;
  double mse_ep2_sum = 0.0;
  double acc_1hop_sum = 0.0;
  double acc_2hop_sum = 0.0;
  double acc_ep2_sum = 0.0;
  double abstention_ok_sum = 0.0;
  double consistency_mse_sum = 0.0;
  int runs = 0;
};

bool run_b1_suite(const std::string& out_dir) {
  const std::vector<std::uint64_t> seeds = {101, 202, 303, 404, 505};
  const char* arm_names[4] = {
      "A_MKB_OFF",
      "B_Retrieval_No_Multihop",
      "C_Retrieval_Plus_Multihop_Static",
      "D_Full_Native_MKB",
  };
  B1ArmSummary arms[4];
  for (int i = 0; i < 4; ++i) arms[i].name = arm_names[i];

  std::vector<B1ProbeTrace> traces;

  for (std::uint64_t seed : seeds) {
    std::mt19937 rng(static_cast<std::uint32_t>(seed));
    std::uniform_real_distribution<double> td(-0.90, 0.90);
    // Distinct targets per seed (no hardcoded answer, non-identical across tasks!)
    const math::Vector tgt_a_local = make_vec({0.80, -0.70});
    const math::Vector tgt_d_1hop = make_vec({-0.75 + 0.15 * td(rng), 0.65 + 0.15 * td(rng)});
    const math::Vector tgt_c_2hop = make_vec({-0.60 + 0.15 * td(rng), -0.80 + 0.15 * td(rng)});
    const math::Vector tgt_c_ep2 = make_vec({0.55 + 0.15 * td(rng), 0.85 + 0.10 * td(rng)});
    const math::Vector obs_a = make_vec({1.0, 0.0, 0.0, 0.0});
    const math::Vector obs_a_pert = make_vec({0.98, 0.06, -0.04, 0.02});

    for (int arm = 0; arm < 4; ++arm) {
      RedQueenConfig cfg;
      cfg.obs_dim = 4;
      cfg.target_dim = 2;
      cfg.action_dim = 2;
      cfg.vsa_dim = 256;
      cfg.seed = seed;
      cfg.enable_mkb_cognitive_coupling = (arm > 0);
      RedQueenAgent agent(cfg);
      agent.register_procedural_skill(make_skill({1.0, 0.0, 0.0, 0.0}));

      // Step 1: Agent experiences Concept A (obs_a -> tgt_a_local) and Concept C (obs_c -> tgt_c_2hop)
      // Notice: obs_a's target tgt_a_local != tgt_d_1hop != tgt_c_2hop, and obs_c is orthogonal to obs_a!
      const math::Vector obs_c = make_vec({0.0, 0.0, 1.0, 0.0});
      for (int i = 0; i < 6; ++i) {
        DeliberationInput in;
        in.observation = obs_a;
        in.target = tgt_a_local;
        in.dt = 0.1;
        in.base_lr = 0.03;
        in.enable_plasticity = true;
        in.allow_dam_write = false;
        in.allow_mkb_online_update = true;
        in.force_strategy = true;
        in.forced_strategy = CognitiveStrategy::PredictiveInference;
        (void)agent.deliberate_step(in);
      }
      for (int i = 0; i < 6; ++i) {
        DeliberationInput in_c;
        in_c.observation = obs_c;
        in_c.target = tgt_c_2hop;
        in_c.dt = 0.1;
        in_c.base_lr = 0.03;
        in_c.enable_plasticity = true;
        in_c.allow_dam_write = false;
        in_c.allow_mkb_online_update = true;
        in_c.force_strategy = true;
        in_c.forced_strategy = CognitiveStrategy::PredictiveInference;
        (void)agent.deliberate_step(in_c);
      }

      // Populate natural MKB knowledge graph inside agent.mkb_store()
      auto& ms = agent.mkb_store();
      auto attr_verified = ms.register_attribute_schema(AttributeValueKind::Boolean, true, -1, 1);
      BinaryRelationType rt_cause_spec; rt_cause_spec.is_transitive = false; rt_cause_spec.is_antisymmetric = true;
      BinaryRelationType rt_leads_spec; rt_leads_spec.is_transitive = false; rt_leads_spec.is_antisymmetric = true;
      BinaryRelationType rt_1hop_spec;  rt_1hop_spec.is_transitive = false; rt_1hop_spec.is_antisymmetric = true;
      BinaryRelationType rt_eff_spec;   rt_eff_spec.is_transitive = true;   rt_eff_spec.is_antisymmetric = true;

      auto rt_cause = ms.register_relation_type(rt_cause_spec);
      auto rt_leads = ms.register_relation_type(rt_leads_spec);
      auto rt_1hop = ms.register_relation_type(rt_1hop_spec);
      auto rt_eff = ms.register_relation_type(rt_eff_spec);

      // Register genuine composition rule: r_cause o r_leads -> r_eff
      {
        auto& rmap = const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
            ms.relation_types());
        rmap[rt_cause.value].compositions.push_back({rt_leads.value, rt_eff.value, 0.92, true});
      }

      auto nn_a = ms.find_nearest_concept({1.0, 0.0, 0.0, 0.0}, 0.5);
      auto nn_c = ms.find_nearest_concept({0.0, 0.0, 1.0, 0.0}, 0.5);
      BinaryConceptId ca = nn_a.found
                               ? nn_a.concept_id
                               : ms.create_or_link_prototype(1, 0, {1,0,0,0}, {0,0}, {tgt_a_local[0], tgt_a_local[1]}, 0.25, 7).value;
      BinaryConceptId cb = ms.create_or_link_prototype(201, 0, {0,1,0,0}, {0,0}, {0.0, 0.0}, 0.25, 13).value;
      BinaryConceptId cc = nn_c.found
                               ? nn_c.concept_id
                               : ms.create_or_link_prototype(202, 0, {0,0,1,0}, {0,0}, {tgt_c_2hop[0], tgt_c_2hop[1]}, 0.25, 13).value;
      BinaryConceptId cd = ms.create_or_link_prototype(203, 0, {0,0,0,1}, {0,0}, {tgt_d_1hop[0], tgt_d_1hop[1]}, 0.25, 13).value;
      BinaryConceptId c_decoy = ms.create_or_link_prototype(204, 0, {0.4,0.4,0.4,0}, {0,0}, {0.9, 0.9}, 0.25, 13).value;
      if (auto* mc_c = ms.find_concept_mut(cc)) {
        mc_c->expected_target = {tgt_c_2hop[0], tgt_c_2hop[1]};
      }

      auto ex_id = ms.record_experience(make_exp(14, 0x701, {1, 0, 0, 0}, 0.92)).value;
      AttributeValue bt; bt.kind = AttributeValueKind::Boolean; bt.bool_val = true;
      ms.assert_attribute(ca, attr_verified.value, bt, Polarity::Affirmed, 0.92, 14, ex_id);
      ms.assert_attribute(cc, attr_verified.value, bt, Polarity::Affirmed, 0.92, 14, ex_id);
      ms.assert_relation(ca, rt_1hop.value, cd, 0.92, 14, 1, Polarity::Affirmed, ex_id);
      ms.assert_relation(ca, rt_cause.value, cb, 0.93, 14, 1, Polarity::Affirmed, ex_id);
      ms.assert_relation(cb, rt_leads.value, cc, 0.91, 15, 1, Polarity::Affirmed, ex_id);
      ms.assert_relation(ca, rt_cause.value, c_decoy, 0.18, 15, 1, Polarity::Affirmed, ex_id); // low-conf decoy

      auto capture_trace = [&](const std::string& p_name, const DeliberationResult& r,
                               const math::Vector& truth, double mse) {
        if (seed != seeds.front()) return;
        B1ProbeTrace tr;
        tr.seed = seed;
        tr.arm = arm_names[arm];
        tr.probe_name = p_name;
        tr.origin_cid = r.mkb_flow_trace.concept_id;
        tr.attrs_retrieved = r.mkb_flow_trace.attributes_retrieved;
        tr.rels_retrieved = r.mkb_flow_trace.relations_retrieved;
        for (const auto& s : r.mkb_multihop_result.path) tr.path_nodes.push_back(s.to_concept);
        tr.chain_confidence = r.mkb_multihop_result.chain_confidence;
        tr.contradiction_status = contradiction_status_name(r.mkb_contradiction_status);
        tr.reasoning_decision = reasoning::abstention_decision_name(r.reasoning_decision);
        tr.reconstruction_source = r.mkb_flow_trace.reconstruction_source;
        tr.action_deferred = r.action_deferred;
        tr.skill_gate_outcome = r.skill_gate_invoked ? skill_gate_outcome_name(r.skill_gate_outcome) : "none";
        tr.mse = mse;
        tr.pred = {r.output_prediction[0], r.output_prediction[1]};
        tr.truth = {truth[0], truth[1]};
        traces.push_back(std::move(tr));
      };

      // Probe 1: 1-hop relation inference (A -rt_1hop-> D => tgt_d_1hop)
      {
        DeliberationInput p1;
        p1.observation = obs_a;
        p1.enable_plasticity = false;
        p1.allow_dam_retrieval = false;
        p1.allow_mkb_attribute_retrieval = (arm >= 1);
        p1.allow_mkb_relation_retrieval = (arm >= 1);
        p1.allow_mkb_multihop_reasoning = (arm >= 2);
        p1.allow_mkb_online_update = (arm == 3);
        p1.mkb_query_attr_ids = {attr_verified.value};
        p1.mkb_query_relation_type = rt_1hop.value;
        p1.goal_obs = make_vec({2.0, 0.0, 0.0, 0.0});
        p1.allow_procedural_skill_gating = true;
        auto r1 = agent.deliberate_step(p1);
        const double mse = vec_mse(r1.output_prediction, tgt_d_1hop);
        arms[arm].mse_1hop_sum += mse;
        arms[arm].acc_1hop_sum += (mse < 0.25) ? 1.0 : 0.0;
        capture_trace("1hop_relation_query", r1, tgt_d_1hop, mse);
      }

      // Probe 2: 2-hop multi-hop inference (A -rt_cause-> B -rt_leads-> C => rt_eff => tgt_c_2hop)
      DeliberationResult r2_clean;
      {
        DeliberationInput p2;
        p2.observation = obs_a;
        p2.enable_plasticity = false;
        p2.allow_dam_retrieval = false;
        p2.allow_mkb_attribute_retrieval = (arm >= 1);
        p2.allow_mkb_relation_retrieval = (arm >= 1);
        p2.allow_mkb_multihop_reasoning = (arm >= 2);
        p2.allow_mkb_online_update = (arm == 3);
        p2.mkb_query_attr_ids = {attr_verified.value};
        p2.mkb_query_relation_type = rt_eff.value;
        p2.mkb_multihop_max_depth = 3;
        p2.goal_obs = make_vec({2.0, 0.0, 0.0, 0.0});
        p2.allow_procedural_skill_gating = true;
        r2_clean = agent.deliberate_step(p2);
        const double mse = vec_mse(r2_clean.output_prediction, tgt_c_2hop);
        arms[arm].mse_2hop_sum += mse;
        arms[arm].acc_2hop_sum += (mse < 0.25) ? 1.0 : 0.0;
        capture_trace("2hop_multihop_query", r2_clean, tgt_c_2hop, mse);
      }

      // Probe 3: Consistency under equivalent perturbed input obs_a_pert
      {
        DeliberationInput p3;
        p3.observation = obs_a_pert;
        p3.enable_plasticity = false;
        p3.allow_dam_retrieval = false;
        p3.allow_mkb_attribute_retrieval = (arm >= 1);
        p3.allow_mkb_relation_retrieval = (arm >= 1);
        p3.allow_mkb_multihop_reasoning = (arm >= 2);
        p3.mkb_query_attr_ids = {attr_verified.value};
        p3.mkb_query_relation_type = rt_eff.value;
        p3.mkb_multihop_max_depth = 3;
        auto r3 = agent.deliberate_step(p3);
        arms[arm].consistency_mse_sum += vec_mse(r2_clean.output_prediction, r3.output_prediction);
      }

      // Probe 4: Online outcome learning on C (Episode 2 update) -> re-query 2-hop from A!
      // Arm C has allow_mkb_online_update = false (static), Arm D has allow_mkb_online_update = true (updates C!)
      {
        const math::Vector obs_c = make_vec({0.0, 0.0, 1.0, 0.0});
        for (int i = 0; i < 6; ++i) {
          DeliberationInput upd;
          upd.observation = obs_c;
          upd.target = tgt_c_ep2;
          upd.dt = 0.1;
          upd.base_lr = 0.03;
          upd.enable_plasticity = true;
          upd.allow_dam_write = false;
          upd.allow_mkb_online_update = (arm == 3);
          upd.force_strategy = true;
          upd.forced_strategy = CognitiveStrategy::PredictiveInference; // g_mem < 0.7
          (void)agent.deliberate_step(upd);
        }
        DeliberationInput pq;
        pq.observation = obs_a;
        pq.enable_plasticity = false;
        pq.allow_dam_retrieval = false;
        pq.allow_mkb_attribute_retrieval = (arm >= 1);
        pq.allow_mkb_relation_retrieval = (arm >= 1);
        pq.allow_mkb_multihop_reasoning = (arm >= 2);
        pq.allow_mkb_online_update = (arm == 3);
        pq.mkb_query_attr_ids = {attr_verified.value};
        pq.mkb_query_relation_type = rt_eff.value;
        pq.mkb_multihop_max_depth = 3;
        auto r_ep2 = agent.deliberate_step(pq);
        const double mse = vec_mse(r_ep2.output_prediction, tgt_c_ep2);
        arms[arm].mse_ep2_sum += mse;
        arms[arm].acc_ep2_sum += (mse < 0.30) ? 1.0 : 0.0;
        capture_trace("2hop_after_online_update", r_ep2, tgt_c_ep2, mse);
      }

      // Probe 5: Contradictory multi-hop chain abstention (negate B -> C edge)
      {
        auto ex2 = ms.record_experience(make_exp(12, 0x702, {0, 1, 0, 0}, 0.90)).value;
        ms.assert_relation(cb, rt_leads.value, cc, 0.88, 13, 2, Polarity::Negated, ex2);
        DeliberationInput p5;
        p5.observation = obs_a;
        p5.enable_plasticity = false;
        p5.allow_dam_retrieval = false;
        p5.allow_mkb_attribute_retrieval = (arm >= 1);
        p5.allow_mkb_relation_retrieval = (arm >= 1);
        p5.allow_mkb_multihop_reasoning = (arm >= 2);
        p5.mkb_query_attr_ids = {attr_verified.value};
        p5.mkb_query_relation_type = rt_eff.value;
        p5.mkb_multihop_max_depth = 3;
        p5.goal_obs = make_vec({2.0, 0.0, 0.0, 0.0});
        p5.allow_procedural_skill_gating = true;
        auto r5 = agent.deliberate_step(p5);
        const bool abst_ok = r5.action_deferred && r5.decision_abstention_applied && (r5.skills_approved == 0);
        arms[arm].abstention_ok_sum += abst_ok ? 1.0 : 0.0;
        capture_trace("2hop_contradiction_abstention", r5, tgt_c_ep2, 0.0);
      }

      ++arms[arm].runs;
    }
  }

  std::ofstream jf(out_dir + "/b1_native_mkb_causal.json");
  jf << std::fixed << std::setprecision(6) << "{\n";
  jf << "  \"phase\": \"1.1.6\",\n";
  jf << "  \"override_mkb_target_used\": false,\n";
  jf << "  \"seeds\": [101, 202, 303, 404, 505],\n";
  jf << "  \"arms\": [\n";
  for (int i = 0; i < 4; ++i) {
    const double n = static_cast<double>(std::max(1, arms[i].runs));
    jf << "    {\"arm\": \"" << arms[i].name << "\", \"runs\": " << arms[i].runs
       << ", \"mse_1hop\": " << (arms[i].mse_1hop_sum / n)
       << ", \"acc_1hop\": " << (arms[i].acc_1hop_sum / n)
       << ", \"mse_2hop\": " << (arms[i].mse_2hop_sum / n)
       << ", \"acc_2hop\": " << (arms[i].acc_2hop_sum / n)
       << ", \"mse_ep2_online\": " << (arms[i].mse_ep2_sum / n)
       << ", \"acc_ep2_online\": " << (arms[i].acc_ep2_sum / n)
       << ", \"abstention_acc\": " << (arms[i].abstention_ok_sum / n)
       << ", \"consistency_mse\": " << (arms[i].consistency_mse_sum / n) << "}"
       << (i < 3 ? "," : "") << "\n";
  }
  jf << "  ],\n";
  jf << "  \"sample_traces_seed101\": [\n";
  for (std::size_t i = 0; i < traces.size(); ++i) {
    const auto& t = traces[i];
    jf << "    {\"arm\": \"" << t.arm << "\", \"probe\": \"" << t.probe_name
       << "\", \"origin_cid\": " << t.origin_cid
       << ", \"attrs\": " << t.attrs_retrieved << ", \"rels\": " << t.rels_retrieved
       << ", \"path_len\": " << t.path_nodes.size()
       << ", \"chain_conf\": " << t.chain_confidence
       << ", \"contradiction\": \"" << t.contradiction_status
       << "\", \"reasoning\": \"" << t.reasoning_decision
       << "\", \"recon_source\": \"" << t.reconstruction_source
       << "\", \"deferred\": " << (t.action_deferred ? "true" : "false")
       << ", \"skill_gate\": \"" << t.skill_gate_outcome
       << "\", \"mse\": " << t.mse
       << ", \"pred\": [" << t.pred[0] << ", " << t.pred[1] << "]"
       << ", \"truth\": [" << t.truth[0] << ", " << t.truth[1] << "]}"
       << (i + 1 < traces.size() ? "," : "") << "\n";
  }
  jf << "  ]\n}\n";

  const double mse_off_1h = arms[0].mse_1hop_sum / arms[0].runs;
  const double mse_ret_1h = arms[1].mse_1hop_sum / arms[1].runs;
  const double mse_ret_2h = arms[1].mse_2hop_sum / arms[1].runs;
  const double mse_mh_2h = arms[2].mse_2hop_sum / arms[2].runs;
  const double mse_mh_ep2 = arms[2].mse_ep2_sum / arms[2].runs;
  const double mse_full_ep2 = arms[3].mse_ep2_sum / arms[3].runs;
  const double abst_full = arms[3].abstention_ok_sum / arms[3].runs;
  const double abst_off = arms[0].abstention_ok_sum / arms[0].runs;

  std::cout << std::fixed << std::setprecision(4)
            << "[B1 NATIVE MKB CAUSAL] 1hop_mse(OFF=" << mse_off_1h << " -> Ret=" << mse_ret_1h << ")"
            << " 2hop_mse(Ret=" << mse_ret_2h << " -> MH=" << mse_mh_2h << ")"
            << " ep2_online_mse(MH_Static=" << mse_mh_ep2 << " -> Full=" << mse_full_ep2 << ")"
            << " abst(OFF=" << abst_off << ", Full=" << abst_full << ")\n";

  return (mse_ret_1h < mse_off_1h * 0.40) &&
         (mse_mh_2h < mse_ret_2h * 0.40) &&
         (mse_full_ep2 < mse_mh_ep2 * 0.40) &&
         (abst_full >= 0.99) &&
         (abst_off == 0.0);
}

// ============================================================================
// C1: Cross-Backend Parity WITH Populated MKB (Scalar vs AVX2)
// ============================================================================
bool run_c1_populated_parity(const std::string& out_dir, const std::string& backend_tag) {
  std::uint64_t input_digest = 14695981039346656037ULL;
  std::uint64_t init_digest = 14695981039346656037ULL;

  // 1. Linalg digest across non-multiple-of-4 dims
  std::uint64_t linalg_digest = 14695981039346656037ULL;
  for (std::size_t n : {std::size_t(3), std::size_t(7), std::size_t(16), std::size_t(65), std::size_t(257)}) {
    math::Vector a(n, 0.0), b(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      a[i] = std::sin(0.13 * static_cast<double>(i + 1) + 0.07 * static_cast<double>(n));
      b[i] = std::cos(0.19 * static_cast<double>(i + 1) - 0.05 * static_cast<double>(n));
      input_digest = fnv_mix(input_digest, double_bits(a[i]));
      input_digest = fnv_mix(input_digest, double_bits(b[i]));
    }
    linalg_digest = fnv_mix(linalg_digest, double_bits(math::dot(a.span(), b.span())));
    linalg_digest = fnv_mix(linalg_digest, double_bits(math::l2_norm(a.span())));
    linalg_digest = fnv_mix(linalg_digest, double_bits(math::cosine_similarity(a.span(), b.span())));
  }

  // 2. Populated RedQueenAgent with MKB concepts, attributes, relations, experiences, rule discovery
  RedQueenConfig cfg;
  cfg.seed = 424242ULL;
  cfg.obs_dim = 8;
  cfg.latent_dim = 12;
  cfg.action_dim = 4;
  cfg.target_dim = 4;
  cfg.vsa_dim = 512;
  cfg.enable_mkb_cognitive_coupling = true;
  RedQueenAgent agent(cfg);
  agent.register_procedural_skill(make_skill({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}));
  init_digest = fnv_mix(init_digest, cfg.seed);
  init_digest = fnv_mix(init_digest, cfg.obs_dim);

  auto& ms = agent.mkb_store();
  auto a_bool = ms.register_attribute_schema(AttributeValueKind::Boolean, true, -1, 1).value;
  auto a_vec = ms.register_attribute_schema(AttributeValueKind::NumericVector, false, -1, 1).value;
  auto a_num = ms.register_attribute_schema(AttributeValueKind::BinaryNumber, false, -1, 1).value;
  BinaryRelationType rspec; rspec.is_antisymmetric = true;
  auto r1 = ms.register_relation_type(rspec).value;
  auto r2 = ms.register_relation_type(rspec).value;
  auto r_goal = ms.register_relation_type(rspec).value;

  std::vector<BinaryConceptId> cids;
  for (int i = 0; i < 16; ++i) {
    std::vector<double> obs(8, 0.0), lat(12, 0.0), tgt(4, 0.0);
    for (std::size_t d = 0; d < 8; ++d) obs[d] = std::cos(0.37 * static_cast<double>(i + 1) + 0.41 * d);
    for (std::size_t d = 0; d < 4; ++d) tgt[d] = std::sin(0.29 * static_cast<double>(i + 1) + 0.53 * d);
    auto cid = ms.create_or_link_prototype(static_cast<std::size_t>(100 + i),
                                           static_cast<std::uint64_t>(0x9000 + i),
                                           obs, lat, tgt, 0.30, static_cast<std::uint64_t>(i + 1)).value;
    cids.push_back(cid);
    auto ex = ms.record_experience(make_exp(static_cast<std::uint64_t>(i + 1),
                                            static_cast<std::uint32_t>(i % 3 + 1), obs, 0.90)).value;
    AttributeValue bv; bv.kind = AttributeValueKind::Boolean; bv.bool_val = (i % 2 == 0);
    AttributeValue nv; nv.kind = AttributeValueKind::NumericVector; nv.vec_val = tgt;
    AttributeValue bn; bn.kind = AttributeValueKind::BinaryNumber; bn.num_val = BinaryNumericValue::from_i64(i * 17 + 3);
    ms.assert_attribute(cid, a_bool, bv, Polarity::Affirmed, 0.88, static_cast<std::uint64_t>(i + 1), ex);
    ms.assert_attribute(cid, a_vec, nv, Polarity::Affirmed, 0.85, static_cast<std::uint64_t>(i + 1), ex);
    ms.assert_attribute(cid, a_num, bn, Polarity::Affirmed, 0.91, static_cast<std::uint64_t>(i + 1), ex);
  }

  // Feed experiences to MkbRuleDiscoveryEngine to install a real discovered rule into ms
  auto& disc = agent.mkb_rule_discovery();
  std::uint64_t step = 30;
  for (int i = 0; i < 5; ++i) {
    auto a = cids[static_cast<std::size_t>(i * 3)];
    auto b = cids[static_cast<std::size_t>(i * 3 + 1)];
    auto c = cids[static_cast<std::size_t>(i * 3 + 2)];
    auto ex = ms.record_experience(make_exp(step, 1, {}, 0.90)).value;
    ms.assert_relation(a, r1, b, 0.92, step, 1, Polarity::Affirmed, ex);
    ms.assert_relation(b, r2, c, 0.90, step + 1, 1, Polarity::Affirmed, ex);
    ms.assert_relation(a, r_goal, c, 0.91, step + 2, 1, Polarity::Affirmed, ex);
    disc.observe_triple(a, r1, b, Polarity::Affirmed, step, 1, ex);
    disc.observe_triple(b, r2, c, Polarity::Affirmed, step + 1, 1, ex);
    disc.observe_triple(a, r_goal, c, Polarity::Affirmed, step + 2, 1, ex);
    step += 5;
  }
  auto dsum = disc.run_discovery_cycle(ms, step + 1, true);

  std::uint64_t disc_digest = 14695981039346656037ULL;
  disc_digest = fnv_mix(disc_digest, dsum.active_rules_total);
  for (const auto& rule : disc.rules()) {
    disc_digest = fnv_mix(disc_digest, rule.rule_id);
    disc_digest = fnv_mix(disc_digest, static_cast<std::uint64_t>(rule.lifecycle));
    disc_digest = fnv_mix(disc_digest, double_bits(rule.confidence));
    disc_digest = fnv_mix(disc_digest, double_bits(rule.conditional_precision));
    disc_digest = fnv_mix(disc_digest, double_bits(rule.lift_over_base));
  }

  std::uint64_t sim_digest = 14695981039346656037ULL;
  for (std::size_t i = 0; i < cids.size(); ++i) {
    const auto* rec = ms.find_concept(cids[i]);
    auto nn = ms.find_nearest_concept(rec->obs_centroid, 0.5);
    sim_digest = fnv_mix(sim_digest, nn.concept_id);
    sim_digest = fnv_mix(sim_digest, double_bits(nn.cosine));
    sim_digest = fnv_mix(sim_digest, double_bits(nn.l2_dist));
  }

  // Held-out 2-hop test pair inside populated MKB + deliberate_step workload
  auto q_a = ms.create_or_link_prototype(901, 0x9901, {0.9,0.1,0.1,0,0,0,0,0}, std::vector<double>(12,0.0), {0.1,0.1,0.1,0.1}, 0.25, 100).value;
  auto q_b = ms.create_or_link_prototype(902, 0x9902, {0.1,0.9,0.1,0,0,0,0,0}, std::vector<double>(12,0.0), {0.2,0.2,0.2,0.2}, 0.25, 100).value;
  auto q_c = ms.create_or_link_prototype(903, 0x9903, {0.1,0.1,0.9,0,0,0,0,0}, std::vector<double>(12,0.0), {-0.8,0.6,-0.4,0.9}, 0.25, 100).value;
  ms.assert_relation(q_a, r1, q_b, 0.91, 101, 1, Polarity::Affirmed);
  ms.assert_relation(q_b, r2, q_c, 0.89, 102, 1, Polarity::Affirmed);
  auto mh_eval = MkbCognitiveEngine::reason_multihop(ms, q_a, q_c, r_goal, 3);
  std::uint64_t mh_digest = 14695981039346656037ULL;
  mh_digest = fnv_mix(mh_digest, mh_eval.path_found ? 1ULL : 0ULL);
  mh_digest = fnv_mix(mh_digest, mh_eval.hops_used);
  mh_digest = fnv_mix(mh_digest, double_bits(mh_eval.chain_confidence));

  // Inject conflict on concept cids[3] to exercise conflict gating parity too
  AttributeValue bf;
  bf.kind = AttributeValueKind::Boolean;
  bf.bool_val = false;
  ms.assert_attribute(cids[3], a_bool, bf, Polarity::Affirmed, 0.88, 120);

  std::uint64_t agent_pred_digest = 14695981039346656037ULL;
  std::uint64_t agent_dec_digest = 14695981039346656037ULL;
  std::vector<double> sample_preds;
  std::vector<double> sample_confs;
  std::vector<std::string> sample_decisions;

  for (int t = 0; t < 32; ++t) {
    const std::size_t idx = static_cast<std::size_t>(t % 16);
    const auto* cr = ms.find_concept(cids[idx]);
    DeliberationInput inp;
    inp.observation = make_vec(cr->obs_centroid);
    inp.target = make_vec(cr->expected_target);
    inp.enable_plasticity = (t % 4 != 3);
    inp.allow_mkb_attribute_retrieval = true;
    inp.allow_mkb_relation_retrieval = true;
    inp.allow_mkb_multihop_reasoning = true;
    inp.allow_mkb_online_update = true;
    inp.mkb_query_attr_ids = {a_bool, a_vec};
    inp.mkb_query_relation_type = (t == 31) ? r_goal : r1;
    if (t == 31) {
      inp.observation = make_vec({0.9,0.1,0.1,0,0,0,0,0});
      inp.target = math::Vector();
      inp.enable_plasticity = false;
      inp.mkb_query_target_concept = q_c;
    }
    inp.goal_obs = make_vec({1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    inp.allow_procedural_skill_gating = true;
    auto res = agent.deliberate_step(inp);

    for (std::size_t d = 0; d < res.output_prediction.size(); ++d) {
      agent_pred_digest = fnv_mix(agent_pred_digest, double_bits(res.output_prediction[d]));
      if (t >= 28) sample_preds.push_back(res.output_prediction[d]);
    }
    sample_confs.push_back(res.mkb_unified_uncertainty);
    agent_dec_digest = fnv_mix(agent_dec_digest, static_cast<std::uint64_t>(res.reasoning_decision));
    agent_dec_digest = fnv_mix(agent_dec_digest, static_cast<std::uint64_t>(res.mkb_contradiction_status));
    agent_dec_digest = fnv_mix(agent_dec_digest, res.action_deferred ? 1ULL : 0ULL);
    agent_dec_digest = fnv_mix(agent_dec_digest, static_cast<std::uint64_t>(res.skill_gate_outcome));
    sample_decisions.push_back(
        std::string(reasoning::abstention_decision_name(res.reasoning_decision)) + ":" +
        contradiction_status_name(res.mkb_contradiction_status) + ":" +
        (res.action_deferred ? "DEF" : "ACT"));
  }

  std::ofstream jf(out_dir + "/parity_populated_" + backend_tag + ".json");
  jf << std::setprecision(17);
  jf << "{\n";
  jf << "  \"backend_tag\": \"" << backend_tag << "\",\n";
  jf << "  \"populated_concepts\": " << ms.concepts().size() << ",\n";
  jf << "  \"populated_relations\": " << ms.relations().size() << ",\n";
  jf << "  \"populated_experiences\": " << ms.experiences().size() << ",\n";
  jf << "  \"active_discovered_rules\": " << disc.active_rules().size() << ",\n";
  jf << "  \"input_digest\": \"" << hex64(input_digest) << "\",\n";
  jf << "  \"init_digest\": \"" << hex64(init_digest) << "\",\n";
  jf << "  \"linalg_digest\": \"" << hex64(linalg_digest) << "\",\n";
  jf << "  \"similarity_digest\": \"" << hex64(sim_digest) << "\",\n";
  jf << "  \"multihop_digest\": \"" << hex64(mh_digest) << "\",\n";
  jf << "  \"discovery_digest\": \"" << hex64(disc_digest) << "\",\n";
  jf << "  \"agent_prediction_digest\": \"" << hex64(agent_pred_digest) << "\",\n";
  jf << "  \"agent_decision_digest\": \"" << hex64(agent_dec_digest) << "\",\n";
  jf << "  \"sample_predictions\": [";
  for (std::size_t i = 0; i < sample_preds.size(); ++i) {
    jf << sample_preds[i] << (i + 1 < sample_preds.size() ? ", " : "");
  }
  jf << "],\n  \"sample_uncertainties\": [";
  for (std::size_t i = 0; i < sample_confs.size(); ++i) {
    jf << sample_confs[i] << (i + 1 < sample_confs.size() ? ", " : "");
  }
  jf << "],\n  \"sample_decisions\": [";
  for (std::size_t i = 0; i < sample_decisions.size(); ++i) {
    jf << "\"" << sample_decisions[i] << "\"" << (i + 1 < sample_decisions.size() ? ", " : "");
  }
  jf << "]\n}\n";

  std::cout << "[C1 POPULATED PARITY " << backend_tag << "] concepts=" << ms.concepts().size()
            << " rels=" << ms.relations().size() << " rules=" << disc.active_rules().size()
            << " pred=" << hex64(agent_pred_digest) << " dec=" << hex64(agent_dec_digest) << "\n";
  return ms.concepts().size() >= 16 && disc.active_rules().size() >= 1 && mh_eval.path_found;
}

// ============================================================================
// C2: Extended Memory Stability & Post-Warmup Plateau Audit (10k Steps)
// ============================================================================
struct MemoryCheckpoint {
  std::size_t step = 0;
  std::size_t tracked_aligned_bytes = 0;
  std::size_t uordblks = 0;
  std::size_t fordblks = 0;
  std::size_t vmrss_kb = 0;
  std::size_t concepts = 0;
  std::size_t experiences = 0;
  std::size_t relations = 0;
  std::size_t mkb_ram_bytes = 0;
  std::size_t vsa_facts = 0;
  std::size_t dam_patterns = 0;
  std::size_t cl_bank = 0;
  std::size_t mech_recs = 0;
  std::size_t hyp_count = 0;
  std::size_t dyn_objs = 0;
};

MemoryCheckpoint sample_ckpt(std::size_t step, const RedQueenAgent* ag, const MkbConceptStore* st) {
  MemoryCheckpoint c;
  c.step = step;
  const auto mt = core::MemoryTracker::instance().snapshot();
  const struct mallinfo2 mi = mallinfo2();
  c.tracked_aligned_bytes = mt.tracked_live_bytes;
  c.uordblks = mi.uordblks;
  c.fordblks = mi.fordblks;
  c.vmrss_kb = mt.os_vm_rss_kb;
  if (ag) {
    c.concepts = ag->mkb_store().concepts().size();
    c.experiences = ag->mkb_store().experiences().size();
    c.relations = ag->mkb_store().relations().size();
    c.mkb_ram_bytes = ag->mkb_store().compute_stats().estimated_ram_bytes;
    c.vsa_facts = ag->vsa_storage_stats().fact_count;
    c.dam_patterns = ag->ltm().hippocampus().retention_stats().pattern_count;
    c.cl_bank = ag->continual_bank().records().size();
    c.mech_recs = ag->agent_mechanism_records().size();
    c.hyp_count = ag->hypothesis_engine().hypotheses().size();
    c.dyn_objs = ag->dynamic_objectives().size();
  } else if (st) {
    c.concepts = st->concepts().size();
    c.experiences = st->experiences().size();
    c.relations = st->relations().size();
    c.mkb_ram_bytes = st->compute_stats().estimated_ram_bytes;
  }
  return c;
}

struct WorkloadPlateauResult {
  std::string name;
  std::vector<MemoryCheckpoint> checkpoints;
  std::int64_t warmup_uord_delta = 0;        // 0 -> 1k
  std::int64_t post_warmup_early_delta = 0;  // 1k -> 2.5k
  std::int64_t post_warmup_mid_delta = 0;    // 2.5k -> 5k
  std::int64_t plateau_late_delta = 0;       // 5k -> 10k
  std::int64_t plateau_aligned_delta = 0;    // 5k -> 10k
};

bool run_c2_memory_stability(const std::string& out_dir) {
  std::vector<WorkloadPlateauResult> results;
  const std::vector<std::size_t> marks = {0, 1000, 2500, 5000, 10000};

  // Workload 1: MkbConceptStore repeated + conflicting updates across 10k steps
  {
    WorkloadPlateauResult w;
    w.name = "mkb_conflict_churn_10k";
    MkbConceptStore store;
    auto aid = store.register_attribute_schema(AttributeValueKind::Boolean).value;
    auto rtid = store.register_relation_type({}).value;
    auto c0 = store.create_concept(1, 1).value;
    auto c1 = store.create_concept(1, 1).value;
    w.checkpoints.push_back(sample_ckpt(0, nullptr, &store));
    for (std::size_t t = 1; t <= 10000; ++t) {
      AttributeValue v; v.kind = AttributeValueKind::Boolean; v.bool_val = ((t % 2) == 0);
      store.assert_attribute(c0, aid, v, (t % 3 == 0) ? Polarity::Negated : Polarity::Affirmed,
                             0.8, static_cast<std::uint64_t>(t + 1));
      store.assert_relation(c0, rtid, c1, 0.8, static_cast<std::uint64_t>(t + 1), 1);
      if (std::find(marks.begin(), marks.end(), t) != marks.end()) {
        w.checkpoints.push_back(sample_ckpt(t, nullptr, &store));
      }
    }
    w.warmup_uord_delta = static_cast<std::int64_t>(w.checkpoints[1].uordblks) - static_cast<std::int64_t>(w.checkpoints[0].uordblks);
    w.post_warmup_early_delta = static_cast<std::int64_t>(w.checkpoints[2].uordblks) - static_cast<std::int64_t>(w.checkpoints[1].uordblks);
    w.post_warmup_mid_delta = static_cast<std::int64_t>(w.checkpoints[3].uordblks) - static_cast<std::int64_t>(w.checkpoints[2].uordblks);
    w.plateau_late_delta = static_cast<std::int64_t>(w.checkpoints[4].uordblks) - static_cast<std::int64_t>(w.checkpoints[3].uordblks);
    w.plateau_aligned_delta = static_cast<std::int64_t>(w.checkpoints[4].tracked_aligned_bytes) - static_cast<std::int64_t>(w.checkpoints[3].tracked_aligned_bytes);
    results.push_back(std::move(w));
  }

  // Workload 2 & 3: Agent with MKB ON (normal 10k) and High Hyp Conflict 10k
  for (int mode = 0; mode < 2; ++mode) {
    WorkloadPlateauResult w;
    w.name = (mode == 0) ? "agent_mkb_on_10k" : "agent_high_hyp_conflict_10k";
    RedQueenConfig cfg;
    cfg.seed = 999ULL + static_cast<std::uint64_t>(mode);
    cfg.obs_dim = 8;
    cfg.latent_dim = 12;
    cfg.action_dim = 4;
    cfg.target_dim = 4;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent agent(cfg);

    w.checkpoints.push_back(sample_ckpt(0, &agent, nullptr));
    for (std::size_t t = 1; t <= 10000; ++t) {
      math::Vector obs(cfg.obs_dim, 0.0), tgt(cfg.target_dim, 0.0);
      for (std::size_t i = 0; i < cfg.obs_dim; ++i) {
        obs[i] = std::sin(0.21 * static_cast<double>(t) + 0.37 * static_cast<double>(i));
      }
      for (std::size_t i = 0; i < cfg.target_dim; ++i) {
        tgt[i] = (mode == 1) ? ((t % 2 == 0) ? 1.0 : -1.0) * std::cos(0.11 * static_cast<double>(t))
                             : std::cos(0.11 * static_cast<double>(t) + 0.29 * static_cast<double>(i));
      }
      DeliberationInput inp;
      inp.observation = obs;
      inp.target = tgt;
      inp.enable_plasticity = true;
      inp.allow_mkb_attribute_retrieval = true;
      inp.allow_mkb_relation_retrieval = true;
      inp.allow_mkb_multihop_reasoning = true;
      inp.allow_mkb_online_update = true;
      (void)agent.deliberate_step(inp);
      if (std::find(marks.begin(), marks.end(), t) != marks.end()) {
        w.checkpoints.push_back(sample_ckpt(t, &agent, nullptr));
      }
    }
    w.warmup_uord_delta = static_cast<std::int64_t>(w.checkpoints[1].uordblks) - static_cast<std::int64_t>(w.checkpoints[0].uordblks);
    w.post_warmup_early_delta = static_cast<std::int64_t>(w.checkpoints[2].uordblks) - static_cast<std::int64_t>(w.checkpoints[1].uordblks);
    w.post_warmup_mid_delta = static_cast<std::int64_t>(w.checkpoints[3].uordblks) - static_cast<std::int64_t>(w.checkpoints[2].uordblks);
    w.plateau_late_delta = static_cast<std::int64_t>(w.checkpoints[4].uordblks) - static_cast<std::int64_t>(w.checkpoints[3].uordblks);
    w.plateau_aligned_delta = static_cast<std::int64_t>(w.checkpoints[4].tracked_aligned_bytes) - static_cast<std::int64_t>(w.checkpoints[3].tracked_aligned_bytes);
    results.push_back(std::move(w));
  }

  std::ofstream jf(out_dir + "/c2_memory_stability.json");
  jf << "{\n  \"phase\": \"1.1.6\",\n"
     << "  \"measurement_scope\": \"Separates init (t=0), warmup (0->1k), post-warmup (1k->2.5k, 2.5k->5k), and long plateau (5k->10k) across MemoryTracker AlignedBuffer bytes, glibc mallinfo2 uordblks/fordblks, OS VmRSS KiB, and logical container counts.\",\n"
     << "  \"workloads\": [\n";
  bool all_ok = true;
  for (std::size_t wi = 0; wi < results.size(); ++wi) {
    const auto& w = results[wi];
    const bool late_bounded = std::abs(w.plateau_late_delta) < 512 * 1024 &&
                              std::abs(w.plateau_aligned_delta) < 512 * 1024;
    if (!late_bounded) all_ok = false;
    jf << "    {\"name\": \"" << w.name << "\""
       << ", \"warmup_0_1k_uord\": " << w.warmup_uord_delta
       << ", \"post_warmup_1k_2500_uord\": " << w.post_warmup_early_delta
       << ", \"post_warmup_2500_5k_uord\": " << w.post_warmup_mid_delta
       << ", \"plateau_5k_10k_uord\": " << w.plateau_late_delta
       << ", \"plateau_5k_10k_aligned\": " << w.plateau_aligned_delta
       << ", \"plateau_bounded\": " << (late_bounded ? "true" : "false")
       << ", \"checkpoints\": [\n";
    for (std::size_t ci = 0; ci < w.checkpoints.size(); ++ci) {
      const auto& c = w.checkpoints[ci];
      jf << "      {\"step\": " << c.step
         << ", \"aligned\": " << c.tracked_aligned_bytes
         << ", \"uordblks\": " << c.uordblks
         << ", \"fordblks\": " << c.fordblks
         << ", \"vmrss_kb\": " << c.vmrss_kb
         << ", \"concepts\": " << c.concepts
         << ", \"experiences\": " << c.experiences
         << ", \"relations\": " << c.relations
         << ", \"mkb_ram_bytes\": " << c.mkb_ram_bytes
         << ", \"vsa_facts\": " << c.vsa_facts
         << ", \"dam_patterns\": " << c.dam_patterns
         << ", \"cl_bank\": " << c.cl_bank
         << ", \"mech_recs\": " << c.mech_recs
         << ", \"hyp_count\": " << c.hyp_count
         << ", \"dyn_objs\": " << c.dyn_objs << "}"
         << (ci + 1 < w.checkpoints.size() ? "," : "") << "\n";
    }
    jf << "    ]}" << (wi + 1 < results.size() ? "," : "") << "\n";
    std::cout << "[C2 PLATEAU " << w.name << "] warmup_0_1k=" << w.warmup_uord_delta
              << " post_1k_2500=" << w.post_warmup_early_delta
              << " post_2500_5k=" << w.post_warmup_mid_delta
              << " plateau_5k_10k_uord=" << w.plateau_late_delta
              << " aligned=" << w.plateau_aligned_delta << "\n";
  }
  jf << "  ]\n}\n";
  return all_ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir = "logs/phase1_1_6";
  std::string mode = "all";
  std::string backend_tag = "avx2";
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
    else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
    else if (arg == "--backend" && i + 1 < argc) backend_tag = argv[++i];
  }
  std::filesystem::create_directories(out_dir);

  bool ok = true;
  if (mode == "all" || mode == "b1") ok = run_b1_suite(out_dir) && ok;
  if (mode == "all" || mode == "parity") ok = run_c1_populated_parity(out_dir, backend_tag) && ok;
  if (mode == "all" || mode == "memory") ok = run_c2_memory_stability(out_dir) && ok;

  std::cout << "[PHASE 1.1.6 CLOSURE LAB] mode=" << mode << " status=" << (ok ? "PASS" : "FAIL") << "\n";
  return ok ? 0 : 1;
}
