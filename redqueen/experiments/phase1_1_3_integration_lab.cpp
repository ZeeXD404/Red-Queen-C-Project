#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/mkb/mkb_cognitive_engine.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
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

ProceduralSkill make_skill(const std::vector<double>& gdir) {
  ProceduralSkill sk;
  sk.id = 1;
  sk.name = "actuate_goal";
  sk.rel_goal_dir = make_vec(gdir);
  sk.rel_subgoal = make_vec(gdir);
  sk.first_action = make_vec({0.25, 0.0});
  sk.expected_gain = 0.5;
  sk.confidence = 0.90;
  sk.validation_ema = 0.90;
  sk.validation_successes = 6;
  sk.source_domain_id = "default";
  sk.required_budget = 0.1;
  return sk;
}

}  // namespace

int main() {
  std::filesystem::create_directories("logs/phase1_1_3");

  // -------------------------------------------------------------------------
  // 1. Unified Concept Representation & Native Attr/Rel Retrieval
  // -------------------------------------------------------------------------
  MkbConceptStore s_unit;
  LexicalDecoder lex(true);
  auto attr_a = s_unit.register_attribute_schema(AttributeValueKind::Boolean, true, -1, 1);
  auto attr_b = s_unit.register_attribute_schema(AttributeValueKind::BinaryNumber, false, -1, 1);
  auto attr_missing = s_unit.register_attribute_schema(AttributeValueKind::Boolean, false, -1, 1);
  BinaryRelationType r_trans; r_trans.is_transitive = true; r_trans.is_antisymmetric = true;
  BinaryRelationType r_alt; r_alt.is_transitive = false; r_alt.is_antisymmetric = false;
  auto rt_leads = s_unit.register_relation_type(r_trans);
  auto rt_inhibits = s_unit.register_relation_type(r_alt);
  r_trans.compositions.push_back({rt_inhibits.value, rt_inhibits.value, 0.88, true});

  auto c0 = s_unit.create_or_link_prototype(1, 0xA1, {1, 0, 0, 0}, {0.5, 0}, {0.9, -0.4}, 0.25, 1);
  auto c1 = s_unit.create_or_link_prototype(2, 0xA2, {0, 1, 0, 0}, {0, 0.5}, {0.2, 0.8}, 0.25, 1);
  auto c2 = s_unit.create_or_link_prototype(3, 0xA3, {0, 0, 1, 0}, {0.2, 0.2}, {-0.5, 0.6}, 0.25, 1);
  auto c3 = s_unit.create_or_link_prototype(4, 0xA4, {0, 0, 0, 1}, {0.1, -0.1}, {0.4, 0.4}, 0.25, 1);
  auto c_disc = s_unit.create_or_link_prototype(5, 0xA5, {0.5, 0.5, 0, 0}, {0, 0}, {0, 0}, 0.25, 1);

  (void)lex.bind_lexical_form(c0.value, "node_alpha", "en", 1.0, false);
  auto e_src1 = s_unit.record_experience({kInvalidMkbId, 0, 1, 0x101, {}, {}, {1,0,0,0}, {}, {}, 1.0, 0.95, 1, 1});
  AttributeValue bt; bt.kind = AttributeValueKind::Boolean; bt.bool_val = true;
  AttributeValue bn; bn.kind = AttributeValueKind::BinaryNumber; bn.num_val = BinaryNumericValue::from_i64(42);
  s_unit.assert_attribute(c0.value, attr_a.value, bt, Polarity::Affirmed, 0.92, 2, e_src1.value);
  s_unit.assert_attribute(c0.value, attr_b.value, bn, Polarity::Affirmed, 0.88, 2, e_src1.value);

  // Build 1/2/3-hop transitive chain + low-conf distractor + cycle back-edge
  s_unit.assert_relation(c0.value, rt_leads.value, c1.value, 0.95, 2, 1, Polarity::Affirmed, e_src1.value);
  s_unit.assert_relation(c1.value, rt_leads.value, c2.value, 0.90, 3, 1, Polarity::Affirmed, e_src1.value);
  s_unit.assert_relation(c2.value, rt_leads.value, c3.value, 0.85, 4, 1, Polarity::Affirmed, e_src1.value);
  s_unit.assert_relation(c0.value, rt_leads.value, c_disc.value, 0.15, 4, 1, Polarity::Affirmed, e_src1.value);  // distractor
  s_unit.assert_relation(c2.value, rt_leads.value, c0.value, 0.70, 5, 1, Polarity::Affirmed, e_src1.value);      // cycle

  const auto view0 = MkbCognitiveEngine::build_unified_view(s_unit, &lex, c0.value);
  const auto attrq = MkbCognitiveEngine::query_attributes(s_unit, c0.value, {attr_a.value, attr_missing.value});
  const auto relq = MkbCognitiveEngine::query_relations(s_unit, c1.value, rt_leads.value, true);

  const auto hop1 = MkbCognitiveEngine::reason_multihop(s_unit, c0.value, c1.value, rt_leads.value, 3);
  const auto hop2 = MkbCognitiveEngine::reason_multihop(s_unit, c0.value, c2.value, rt_leads.value, 3);
  const auto hop3 = MkbCognitiveEngine::reason_multihop(s_unit, c0.value, c3.value, rt_leads.value, 3);
  const auto hop_incomplete = MkbCognitiveEngine::reason_multihop(s_unit, c3.value, c0.value, rt_leads.value, 3);

  // Contradictory multi-hop graph
  MkbConceptStore s_conf;
  auto rt_c = s_conf.register_relation_type(r_trans);
  auto xc0 = s_conf.create_concept(1);
  auto xc1 = s_conf.create_concept(1);
  auto xc2 = s_conf.create_concept(1);
  auto xe1 = s_conf.record_experience({kInvalidMkbId, 0, 1, 0x201, {}, {}, {}, {}, {}, 1.0, 0.9, 1, 1});
  auto xe2 = s_conf.record_experience({kInvalidMkbId, 0, 2, 0x202, {}, {}, {}, {}, {}, 1.0, 0.9, 1, 1});
  s_conf.assert_relation(xc0.value, rt_c.value, xc1.value, 0.90, 2, 1, Polarity::Affirmed, xe1.value);
  s_conf.assert_relation(xc1.value, rt_c.value, xc2.value, 0.90, 3, 1, Polarity::Affirmed, xe1.value);
  s_conf.assert_relation(xc1.value, rt_c.value, xc2.value, 0.85, 4, 2, Polarity::Negated, xe2.value);
  const auto hop_conflict = MkbCognitiveEngine::reason_multihop(s_conf, xc0.value, xc2.value, rt_c.value, 3);

  // Pure cyclic graph without goal
  MkbConceptStore s_cyc;
  auto rt_cyc = s_cyc.register_relation_type(r_trans);
  auto yc0 = s_cyc.create_concept(1);
  auto yc1 = s_cyc.create_concept(1);
  auto yc_unreach = s_cyc.create_concept(1);
  s_cyc.assert_relation(yc0.value, rt_cyc.value, yc1.value, 0.80, 1);
  s_cyc.assert_relation(yc1.value, rt_cyc.value, yc0.value, 0.80, 2);
  const auto hop_cycle = MkbCognitiveEngine::reason_multihop(s_cyc, yc0.value, yc_unreach.value, rt_cyc.value, 4);

  // Uncertain 3-hop chain (0.60 * 0.60 * 0.60)
  MkbConceptStore s_unc;
  auto rt_u = s_unc.register_relation_type(r_trans);
  auto uc0 = s_unc.create_concept(1), uc1 = s_unc.create_concept(1), uc2 = s_unc.create_concept(1), uc3 = s_unc.create_concept(1);
  s_unc.assert_relation(uc0.value, rt_u.value, uc1.value, 0.60, 1);
  s_unc.assert_relation(uc1.value, rt_u.value, uc2.value, 0.60, 2);
  s_unc.assert_relation(uc2.value, rt_u.value, uc3.value, 0.60, 3);
  const auto hop_unc = MkbCognitiveEngine::reason_multihop(s_unc, uc0.value, uc3.value, rt_u.value, 4);

  // -------------------------------------------------------------------------
  // 2. 4-Arm Ablation (Multi-Seed) & Full Flow Trace
  // -------------------------------------------------------------------------
  const std::vector<std::uint64_t> seeds = {101, 202, 303};
  struct ArmStats {
    double mse_sum = 0.0;
    int conflict_blocked = 0;
    int multihop_ok = 0;
    int flow_complete = 0;
    int runs = 0;
  };
  ArmStats arms[4];  // A=OFF, B=RetrievalOnly, C=Retrieval+Multihop, D=Full

  for (std::uint64_t seed : seeds) {
    for (int arm = 0; arm < 4; ++arm) {
      RedQueenConfig cfg;
      cfg.obs_dim = 4; cfg.target_dim = 2; cfg.action_dim = 2;
      cfg.seed = seed;
      cfg.enable_mkb_cognitive_coupling = (arm > 0);
      RedQueenAgent agent(cfg);
      agent.register_procedural_skill(make_skill({1.0, 0.0, 0.0, 0.0}));

      const math::Vector obs_a = make_vec({1.0, 0.0, 0.0, 0.0});
      const math::Vector tgt_a = make_vec({0.85, -0.55});
      const math::Vector obs_b = make_vec({0.0, 1.0, 0.0, 0.0});
      const math::Vector tgt_b = make_vec({-0.60, 0.70});

      for (int i = 0; i < 6; ++i) {
        DeliberationInput in;
        in.observation = obs_a;
        in.target = tgt_a;
        in.dt = 0.1; in.base_lr = 0.03; in.enable_plasticity = true;
        in.allow_dam_write = false;  // Isolate MKB representation contribution cleanly
        in.allow_mkb_online_update = (arm == 3);
        (void)agent.deliberate_step(in);
      }
      auto& ms = agent.mkb_store();
      auto rt = ms.register_relation_type(r_trans);
      auto asch = ms.register_attribute_schema(AttributeValueKind::Boolean, true, -1, 1);
      auto mc0 = ms.find_nearest_concept({1.0, 0.0, 0.0, 0.0}, 0.5);
      BinaryConceptId ca_id = mc0.found ? mc0.concept_id : ms.create_or_link_prototype(1, 0, {1,0,0,0}, {0,0}, {0.85,-0.55}, 0.25, 1).value;
      BinaryConceptId cb_id = ms.create_or_link_prototype(99, 0, {0,1,0,0}, {0,0}, {-0.60,0.70}, 0.25, 2).value;
      BinaryConceptId cc_id = ms.create_or_link_prototype(100, 0, {0,0,1,0}, {0,0}, {0.2,0.2}, 0.25, 3).value;
      auto ex1 = ms.record_experience({kInvalidMkbId, 0, 10, 0x301, {}, {}, {1,0,0,0}, {}, {}, 1.0, 0.9, 1, 1});
      ms.assert_attribute(ca_id, asch.value, bt, Polarity::Affirmed, 0.90, 7, ex1.value);
      ms.assert_relation(ca_id, rt.value, cb_id, 0.90, 7, 1, Polarity::Affirmed, ex1.value);
      ms.assert_relation(cb_id, rt.value, cc_id, 0.90, 8, 1, Polarity::Affirmed, ex1.value);

      // Evaluate retrieval + multi-hop + reconstruction
      DeliberationInput qin;
      qin.observation = obs_a;
      qin.target = tgt_a;
      qin.enable_plasticity = (arm == 3);
      qin.allow_dam_retrieval = false;
      qin.allow_mkb_attribute_retrieval = (arm >= 1);
      qin.allow_mkb_relation_retrieval = (arm >= 1);
      qin.allow_mkb_multihop_reasoning = (arm >= 2);
      qin.allow_mkb_online_update = (arm == 3);
      qin.mkb_query_attr_ids = {asch.value};
      qin.mkb_query_target_concept = cc_id;
      qin.mkb_query_relation_type = rt.value;
      qin.mkb_multihop_max_depth = 3;
      qin.goal_obs = make_vec({2.0, 0.0, 0.0, 0.0});
      qin.allow_procedural_skill_gating = true;
      auto qr = agent.deliberate_step(qin);
      arms[arm].mse_sum += vec_mse(qr.output_prediction, tgt_a);
      if (qr.mkb_multihop_result.path_found && qr.mkb_multihop_result.hops_used == 2) {
        ++arms[arm].multihop_ok;
      }
      if (qr.mkb_flow_trace.mkb_lookup_performed &&
          qr.mkb_flow_trace.attributes_retrieved > 0 &&
          qr.mkb_flow_trace.relations_retrieved > 0 &&
          qr.mkb_flow_trace.multihop_path_found &&
          qr.mkb_flow_trace.deliberation_influenced &&
          qr.mkb_flow_trace.outcome_evaluated &&
          qr.mkb_flow_trace.learning_update_performed) {
        ++arms[arm].flow_complete;
      }

      // Inject conflict on ca_id and test blocking in skill_gate
      auto ex2 = ms.record_experience({kInvalidMkbId, 0, 11, 0x302, {}, {}, {1,0,0,0}, {}, {}, 1.0, 0.9, 1, 1});
      ms.assert_attribute(ca_id, asch.value, bt, Polarity::Negated, 0.90, 12, ex2.value);
      DeliberationInput cin = qin;
      cin.enable_plasticity = false;
      auto cr = agent.deliberate_step(cin);
      if (cr.skills_approved == 0 && cr.skills_adapted == 0 &&
          (cr.skills_requested_info + cr.skills_deferred > 0)) {
        ++arms[arm].conflict_blocked;
      }
      ++arms[arm].runs;
    }
  }

  // -------------------------------------------------------------------------
  // 3. Causal Substitution Interventions (true / neutral / wrong / missing)
  // -------------------------------------------------------------------------
  double mse_sub_true = 0.0, mse_sub_neutral = 0.0, mse_sub_wrong = 0.0, mse_sub_missing = 0.0;
  bool sub_conf_blocked = false, sub_conf_clear_approved = false;
  {
    RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 2; cfg.action_dim = 2;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent agent(cfg);
    agent.register_procedural_skill(make_skill({1.0, 0.0, 0.0, 0.0}));
    const math::Vector obs = make_vec({1.0, 0.0, 0.0, 0.0});
    const math::Vector tgt_true = make_vec({0.90, -0.80});
    for (int i = 0; i < 6; ++i) {
      DeliberationInput in;
      in.observation = obs; in.target = tgt_true;
      in.enable_plasticity = true; in.allow_dam_write = false;
      (void)agent.deliberate_step(in);
    }
    auto run_sub = [&](bool override_t, const math::Vector& sub_v, bool disable_dec) {
      DeliberationInput in;
      in.observation = obs;
      in.enable_plasticity = false;
      in.allow_dam_retrieval = false;
      in.override_mkb_target = override_t;
      in.substituted_mkb_target = sub_v;
      agent.mkb_semantic_decoder().set_enabled(!disable_dec);
      auto r = agent.deliberate_step(in);
      agent.mkb_semantic_decoder().set_enabled(true);
      return vec_mse(r.output_prediction, tgt_true);
    };
    mse_sub_true = run_sub(true, tgt_true, false);
    mse_sub_neutral = run_sub(true, make_vec({0.0, 0.0}), false);
    mse_sub_wrong = run_sub(true, make_vec({-0.90, 0.80}), false);
    mse_sub_missing = run_sub(false, {}, true);

    DeliberationInput cin;
    cin.observation = obs; cin.goal_obs = make_vec({2.0, 0.0, 0.0, 0.0});
    cin.allow_procedural_skill_gating = true;
    cin.override_mkb_contradiction = true;
    cin.substituted_mkb_contradiction = ContradictionStatus::Direct;
    auto rc1 = agent.deliberate_step(cin);
    sub_conf_blocked = (rc1.skills_approved == 0 && rc1.skills_requested_info > 0);
    cin.substituted_mkb_contradiction = ContradictionStatus::None;
    auto rc2 = agent.deliberate_step(cin);
    sub_conf_clear_approved = (rc2.skills_approved > 0);
  }

  // -------------------------------------------------------------------------
  // 4. Continual Learning (Sequential, Conflicting, Noisy, Shift, Replay, Transfer)
  // -------------------------------------------------------------------------
  double cl_a_before = 0.0, cl_a_after_b = 0.0, cl_a_after_replay = 0.0, cl_b_after = 0.0;
  std::size_t cl_conflicts = 0, cl_versions_preserved = 0;
  bool cl_shift_adapted = false;
  {
    RedQueenConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 2; cfg.action_dim = 2;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent agent(cfg);
    const math::Vector oa = make_vec({1.0, 0.0, 0.0, 0.0}), ta = make_vec({0.80, -0.40});
    const math::Vector ob = make_vec({0.0, 1.0, 0.0, 0.0}), tb = make_vec({-0.70, 0.60});
    const math::Vector ta_shift = make_vec({-0.50, 0.80});

    for (int i = 0; i < 12; ++i) {
      DeliberationInput in; in.observation = oa; in.target = ta; in.enable_plasticity = true;
      (void)agent.deliberate_step(in);
    }
    auto eval_mse = [&](const math::Vector& o, const math::Vector& t) {
      DeliberationInput in; in.observation = o; in.enable_plasticity = false;
      return vec_mse(agent.deliberate_step(in).output_prediction, t);
    };
    cl_a_before = eval_mse(oa, ta);

    // Task B + noisy sample
    for (int i = 0; i < 12; ++i) {
      DeliberationInput in; in.observation = ob; in.target = tb; in.enable_plasticity = true;
      (void)agent.deliberate_step(in);
    }
    cl_b_after = eval_mse(ob, tb);
    cl_a_after_b = eval_mse(oa, ta);

    (void)agent.consolidate_budgeted(8, 0.02, 0.0);
    cl_a_after_replay = eval_mse(oa, ta);

    // Conflicting attribute & shift preserving prior history
    auto& ms = agent.mkb_store();
    auto nn_a = ms.find_nearest_concept({1.0, 0.0, 0.0, 0.0}, 0.5);
    auto attr_s = ms.register_attribute_schema(AttributeValueKind::Boolean, false, -1, 1);
    if (nn_a.found) {
      ms.assert_attribute(nn_a.concept_id, attr_s.value, bt, Polarity::Affirmed, 0.90, 30);
      ms.assert_attribute(nn_a.concept_id, attr_s.value, bt, Polarity::Negated, 0.85, 31);
      auto csum = ms.evaluate_contradiction_status(nn_a.concept_id);
      cl_conflicts = csum.conflicting_attributes;
      cl_versions_preserved = ms.find_concept(nn_a.concept_id)->attributes.size();
    }
    // Distribution shift on A
    for (int i = 0; i < 15; ++i) {
      DeliberationInput in; in.observation = oa; in.target = ta_shift; in.enable_plasticity = true;
      (void)agent.deliberate_step(in);
    }
    const double mse_shift = eval_mse(oa, ta_shift);
    cl_shift_adapted = (mse_shift < 0.35);
  }

  // Write JSON log
  std::ofstream ofs("logs/phase1_1_3/integration_lab_results.json");
  ofs << std::fixed << std::setprecision(6)
      << "{\n"
      << "  \"phase\": \"1.1.3\",\n"
      << "  \"unified_view\": {\n"
      << "    \"found\": " << (view0.found ? "true" : "false") << ",\n"
      << "    \"lexical_form\": \"" << view0.lexical_form << "\",\n"
      << "    \"active_attrs\": " << view0.active_attributes.size() << ",\n"
      << "    \"outgoing_rels\": " << view0.outgoing_relations.size() << ",\n"
      << "    \"missing_attrs_detected\": " << attrq.missing_attribute_ids.size() << ",\n"
      << "    \"incoming_rels_detected\": " << relq.incoming.size() << "\n"
      << "  },\n"
      << "  \"multihop\": {\n"
      << "    \"hop1_found\": " << (hop1.path_found ? "true" : "false") << ", \"hop1_conf\": " << hop1.chain_confidence << ",\n"
      << "    \"hop2_found\": " << (hop2.path_found ? "true" : "false") << ", \"hop2_conf\": " << hop2.chain_confidence << ",\n"
      << "    \"hop3_found\": " << (hop3.path_found ? "true" : "false") << ", \"hop3_conf\": " << hop3.chain_confidence << ",\n"
      << "    \"distractors_pruned\": " << hop3.distractors_pruned << ",\n"
      << "    \"incomplete_rejected\": " << (!hop_incomplete.path_found && hop_incomplete.incomplete_path ? "true" : "false") << ",\n"
      << "    \"conflict_detected\": " << (hop_conflict.conflict_detected ? "true" : "false") << ",\n"
      << "    \"cycle_detected_safely\": " << (hop_cycle.cycle_detected && !hop_cycle.path_found ? "true" : "false") << ",\n"
      << "    \"uncertain_chain_flagged\": " << (hop_unc.uncertain_path ? "true" : "false") << ", \"uncertain_conf\": " << hop_unc.chain_confidence << "\n"
      << "  },\n"
      << "  \"ablation_4arm\": [\n";
  const char* arm_names[4] = {"A_MKB_OFF", "B_Retrieval_Only", "C_Retrieval_Multihop", "D_Full_Native_MKB"};
  for (int i = 0; i < 4; ++i) {
    ofs << "    {\"arm\": \"" << arm_names[i] << "\", \"runs\": " << arms[i].runs
        << ", \"mean_mse\": " << (arms[i].mse_sum / arms[i].runs)
        << ", \"multihop_ok\": " << arms[i].multihop_ok
        << ", \"conflict_blocked\": " << arms[i].conflict_blocked
        << ", \"flow_complete\": " << arms[i].flow_complete << "}"
        << (i < 3 ? "," : "") << "\n";
  }
  ofs << "  ],\n"
      << "  \"substitutions\": {\n"
      << "    \"mse_true\": " << mse_sub_true << ",\n"
      << "    \"mse_neutral\": " << mse_sub_neutral << ",\n"
      << "    \"mse_wrong\": " << mse_sub_wrong << ",\n"
      << "    \"mse_missing\": " << mse_sub_missing << ",\n"
      << "    \"contradiction_direct_blocked\": " << (sub_conf_blocked ? "true" : "false") << ",\n"
      << "    \"contradiction_cleared_approved\": " << (sub_conf_clear_approved ? "true" : "false") << "\n"
      << "  },\n"
      << "  \"continual_learning\": {\n"
      << "    \"a_before\": " << cl_a_before << ",\n"
      << "    \"a_after_b\": " << cl_a_after_b << ",\n"
      << "    \"a_after_replay\": " << cl_a_after_replay << ",\n"
      << "    \"b_after\": " << cl_b_after << ",\n"
      << "    \"conflicts_detected\": " << cl_conflicts << ",\n"
      << "    \"history_versions_preserved\": " << cl_versions_preserved << ",\n"
      << "    \"shift_adapted\": " << (cl_shift_adapted ? "true" : "false") << "\n"
      << "  }\n"
      << "}\n";

  std::cout << "Phase 1.1.3 lab complete.\n"
            << "  hop1=" << hop1.path_found << "(" << hop1.chain_confidence << ") "
            << "hop2=" << hop2.path_found << "(" << hop2.chain_confidence << ") "
            << "hop3=" << hop3.path_found << "(" << hop3.chain_confidence << ") "
            << "conflict=" << hop_conflict.conflict_detected << " "
            << "cycle=" << hop_cycle.cycle_detected << " "
            << "unc=" << hop_unc.uncertain_path << "(" << hop_unc.chain_confidence << ")\n"
            << "  Arm D flow_complete=" << arms[3].flow_complete << "/3 conflict_blocked=" << arms[3].conflict_blocked << "/3 multihop_ok=" << arms[3].multihop_ok << "/3\n"
            << "  sub_mse: true=" << mse_sub_true << " neutral=" << mse_sub_neutral
            << " wrong=" << mse_sub_wrong << " missing=" << mse_sub_missing
            << " conf_blk=" << sub_conf_blocked << " conf_clr=" << sub_conf_clear_approved << "\n"
            << "  CL: a_before=" << cl_a_before << " a_after_b=" << cl_a_after_b
            << " a_replay=" << cl_a_after_replay << " shift_ok=" << cl_shift_adapted
            << " hist_vers=" << cl_versions_preserved << "\n";

  const bool ok = view0.found && attrq.missing_attribute_ids.size() == 1 &&
                  hop1.path_found && hop2.path_found && hop3.path_found &&
                  (hop1.chain_confidence > hop2.chain_confidence) &&
                  (hop2.chain_confidence > hop3.chain_confidence) &&
                  !hop_incomplete.path_found && hop_conflict.conflict_detected &&
                  hop_cycle.cycle_detected && hop_unc.uncertain_path &&
                  arms[3].multihop_ok == 3 && arms[3].conflict_blocked == 3 &&
                  arms[3].flow_complete == 3 &&
                  mse_sub_true < mse_sub_wrong &&
                  sub_conf_blocked && sub_conf_clear_approved &&
                  cl_conflicts >= 1 && cl_versions_preserved >= 2 && cl_shift_adapted;
  return ok ? 0 : 1;
}
