#include "redqueen/engine/procedural_gating.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/mkb/mkb_bridge.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"

#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace redqueen;
using namespace redqueen::mkb;
using namespace redqueen::engine;

namespace {

bool approx(double a, double b, double tol = 1e-9) {
  return std::fabs(a - b) <= tol;
}

math::Vector make_vec(std::initializer_list<double> xs) {
  math::Vector v(xs.size(), 0.0);
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

ProceduralSkill make_clean_skill(const math::Vector& goal_dir) {
  ProceduralSkill sk;
  sk.id = 1;
  sk.name = "move_to_goal";
  sk.rel_goal_dir = goal_dir;
  sk.rel_subgoal = goal_dir;
  sk.first_action = math::Vector(2, 0.2);
  sk.expected_gain = 0.5;
  sk.confidence = 0.90;
  sk.validation_ema = 0.90;
  sk.validation_successes = 5;
  sk.validation_failures = 0;
  sk.source_domain_id = "default";
  sk.required_budget = 0.1;
  return sk;
}

}  // namespace

int main(int argc, char** argv) {
  std::string log_path = "";
  if (argc >= 2) log_path = argv[1];

  const double kNaN = std::numeric_limits<double>::quiet_NaN();
  const double kPosInf = std::numeric_limits<double>::infinity();
  const double kNegInf = -std::numeric_limits<double>::infinity();

  int passed = 0;
  int failed = 0;
  auto check = [&](bool cond, const char* name) {
    if (cond) {
      ++passed;
      std::cout << "[PASS] " << name << "\n";
    } else {
      ++failed;
      std::cout << "[FAIL] " << name << "\n";
    }
  };

  // =========================================================================
  // PART A: Legacy Behavior in MKB OFF mode (symbolic promotion restored)
  // =========================================================================
  std::uint64_t off_sym_promos = 0;
  std::size_t off_mkb_concepts = 0;
  {
    RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 2;
    cfg.action_dim = 2;
    assert(!cfg.enable_mkb_cognitive_coupling);
    RedQueenAgent agent(cfg);
    math::Vector obs = make_vec({1.0, 0.2, 0.1, 0.0});
    math::Vector tgt = make_vec({0.5, -0.3});
    for (int i = 0; i < 12; ++i) {
      DeliberationInput in;
      in.observation = obs;
      in.target = tgt;
      in.dt = 0.1;
      in.base_lr = 0.03;
      in.enable_plasticity = true;
      auto r = agent.deliberate_step(in);
      check(!r.mkb_gate_used, "A.off_mkb_gate_never_used");
      if (r.mkb_gate_used) break;
    }
    // Strengthen record support count to meet promotion criteria (>=3, conf>=0.75, stab>=0.65)
    (void)agent.consolidate_budgeted(8, 0.01, 0.0);
    off_sym_promos = agent.continual_stats().symbolic_promotions;
    off_mkb_concepts = agent.mkb_store().concepts().size();
    check(off_mkb_concepts == 0, "A.off_mkb_store_remains_empty");
  }

  // =========================================================================
  // PART B: Explicit Contradiction Safety Semantics (10 Cases)
  // =========================================================================
  MkbConceptStore store;
  auto a_bool = store.register_attribute_schema(AttributeValueKind::Boolean, false, -1, 1);
  auto a_vec = store.register_attribute_schema(AttributeValueKind::NumericVector, false, -1, 1);
  check(a_bool.ok() && a_vec.ok(), "B.schema_registered");

  BinaryRelationType rspec;
  rspec.is_functional_subject_rel = true;
  auto rt_func = store.register_relation_type(rspec);
  check(rt_func.ok(), "B.rel_type_registered");

  MkbUncertaintyGate gate;
  const math::Vector gdir = make_vec({1.0, 0.0, 0.0, 0.0});
  const ProceduralSkill sk = make_clean_skill(gdir);

  // Case B1: Direct contradiction (high conf opposite polarity)
  auto c_direct = store.create_or_link_prototype(1, 0, {1, 0, 0, 0}, {0, 0}, {1, 0}, 0.25, 1);
  check(c_direct.ok(), "B1.concept_created");
  auto e1 = store.record_experience({kInvalidMkbId, 0, 1, 0x101, {}, {}, {1, 0, 0, 0}, {}, {}, 1.0, 0.9, 1, 1});
  AttributeValue v_true; v_true.kind = AttributeValueKind::Boolean; v_true.bool_val = true;
  bool ctrig = false;
  store.assert_attribute(c_direct.value, a_bool.value, v_true, Polarity::Affirmed, 0.85, 2, e1.value, &ctrig);
  store.assert_attribute(c_direct.value, a_bool.value, v_true, Polarity::Negated, 0.85, 3, e1.value, &ctrig);
  check(ctrig, "B1.conflict_triggered");
  auto cs1 = store.evaluate_contradiction_status(c_direct.value);
  check(cs1.status == ContradictionStatus::Direct, "B1.status_is_Direct");
  SkillGateContext ctx1;
  ctx1.epistemic_uncertainty = 0.20;  // Intentionally BELOW 0.72!
  ctx1.max_allowed_uncertainty = 0.72;
  ctx1.contradiction_status = cs1.status;
  auto gd1 = evaluate_skill_gate(sk, ctx1);
  check(!gd1.executable && gd1.outcome == SkillGateOutcome::RequestMoreInformation,
        "B1.direct_contradiction_blocks_even_below_072");

  // Case B2: Weak contradiction (dominant 0.90 sup>=2 vs low-conf dissent 0.20 sup=1)
  auto c_weak = store.create_or_link_prototype(2, 0, {0, 1, 0, 0}, {0, 0}, {0, 1}, 0.25, 1);
  auto ew = store.record_experience({kInvalidMkbId, 0, 2, 0x102, {}, {}, {0, 1, 0, 0}, {}, {}, 1.0, 0.9, 1, 1});
  store.assert_attribute(c_weak.value, a_bool.value, v_true, Polarity::Affirmed, 0.90, 2, ew.value);
  store.assert_attribute(c_weak.value, a_bool.value, v_true, Polarity::Affirmed, 0.90, 3, ew.value);
  store.assert_attribute(c_weak.value, a_bool.value, v_true, Polarity::Affirmed, 0.90, 4, ew.value);
  store.assert_attribute(c_weak.value, a_bool.value, v_true, Polarity::Negated, 0.20, 5, ew.value);
  auto cs2 = store.evaluate_contradiction_status(c_weak.value);
  check(cs2.status == ContradictionStatus::Weak, "B2.status_is_Weak");
  SkillGateContext ctx2;
  ctx2.epistemic_uncertainty = 0.20;
  ctx2.contradiction_status = cs2.status;
  auto gd2 = evaluate_skill_gate(sk, ctx2);
  check(gd2.executable && gd2.outcome == SkillGateOutcome::Approve,
        "B2.weak_contradiction_not_hard_blocked");

  // Case B3: Multi-source contradiction
  auto c_ms = store.create_or_link_prototype(3, 0, {0, 0, 1, 0}, {0, 0}, {1, 1}, 0.25, 1);
  auto em1 = store.record_experience({kInvalidMkbId, 0, 1, 0x201, {}, {}, {0, 0, 1, 0}, {}, {}, 1.0, 0.9, 1, 1});
  auto em2 = store.record_experience({kInvalidMkbId, 0, 2, 0x202, {}, {}, {0, 0, 1, 0}, {}, {}, 1.0, 0.9, 1, 1});
  store.assert_attribute(c_ms.value, a_bool.value, v_true, Polarity::Affirmed, 0.85, 2, em1.value);
  store.assert_attribute(c_ms.value, a_bool.value, v_true, Polarity::Negated, 0.82, 3, em2.value);
  auto cs3 = store.evaluate_contradiction_status(c_ms.value);
  check(cs3.status == ContradictionStatus::MultiSource && cs3.distinct_sources >= 2,
        "B3.status_is_MultiSource_with_provenance");
  SkillGateContext ctx3;
  ctx3.epistemic_uncertainty = 0.15;
  ctx3.contradiction_status = cs3.status;
  auto gd3 = evaluate_skill_gate(sk, ctx3);
  check(!gd3.executable, "B3.multisource_contradiction_blocks");

  // Case B4: Unresolved contradiction via gate & direct SkillGate
  SkillGateContext ctx4;
  ctx4.epistemic_uncertainty = 0.10;
  ctx4.contradiction_status = ContradictionStatus::Unresolved;
  auto gd4 = evaluate_skill_gate(sk, ctx4);
  check(!gd4.executable && gd4.outcome == SkillGateOutcome::Defer,
        "B4.unresolved_contradiction_defers");

  // Case B5: Resolved contradiction allows execution again
  auto st_res = store.resolve_attribute_conflict(c_direct.value, a_bool.value, 1, 10);
  check(st_res.ok(), "B5.resolve_ok");
  auto cs5 = store.evaluate_contradiction_status(c_direct.value);
  check(cs5.status == ContradictionStatus::None, "B5.resolved_status_is_None");
  SkillGateContext ctx5;
  ctx5.epistemic_uncertainty = 0.15;
  ctx5.contradiction_status = cs5.status;
  check(evaluate_skill_gate(sk, ctx5).executable, "B5.resolved_approves");

  // Case B6: Insufficient evidence is NOT conflated with contradiction
  auto c_empty = store.create_concept(1);
  auto cs6 = store.evaluate_contradiction_status(c_empty.value);
  check(cs6.status == ContradictionStatus::InsufficientEvidence &&
            !is_blocking_contradiction(cs6.status),
        "B6.insufficient_evidence_distinct");

  // Case B7: Invalid evidence (NaN query) flags InvalidEvidence and blocks
  auto g_nan = gate.evaluate_observation(store, {kNaN, 0.0, 0.0, 0.0});
  check(g_nan.invalid_input && g_nan.contradiction_status == ContradictionStatus::InvalidEvidence &&
            g_nan.should_abstain,
        "B7.nan_query_flags_InvalidEvidence");
  SkillGateContext ctx7;
  ctx7.epistemic_uncertainty = 0.10;
  ctx7.contradiction_status = g_nan.contradiction_status;
  check(!evaluate_skill_gate(sk, ctx7).executable, "B7.invalid_evidence_blocks_skill_gate");

  // Case B8: Irrelevant contradiction does not block unrelated skill
  SkillGateContext ctx8;
  ctx8.epistemic_uncertainty = 0.10;
  ctx8.contradiction_status = ContradictionStatus::Direct;
  ctx8.contradiction_relevant = false;
  check(evaluate_skill_gate(sk, ctx8).executable, "B8.irrelevant_contradiction_ignored");

  // Case B9: Direct functional relation conflict tracked with provenance
  auto c_t1 = store.create_concept(1);
  auto c_t2 = store.create_concept(1);
  bool rel_conf = false;
  store.assert_relation(c_empty.value, rt_func.value, c_t1.value, 0.80, 2, 1, Polarity::Affirmed, e1.value);
  store.assert_relation(c_empty.value, rt_func.value, c_t2.value, 0.80, 3, 2, Polarity::Affirmed, em2.value, &rel_conf);
  auto cs9 = store.evaluate_contradiction_status(c_empty.value);
  check(rel_conf && is_blocking_contradiction(cs9.status) && cs9.conflicting_relations >= 2 &&
            !cs9.provenance_experience_ids.empty(),
        "B9.relation_conflict_detected_with_provenance");

  // Case B10: End-to-end RedQueenAgent contradiction -> reason_about() + deliberate_step() + skill_gate
  {
    RedQueenConfig ccfg;
    ccfg.obs_dim = 4;
    ccfg.target_dim = 2;
    ccfg.action_dim = 2;
    ccfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent agent(ccfg);
    math::Vector obs = make_vec({1.0, 0.5, 0.0, 0.0});
    math::Vector tgt = make_vec({0.5, 0.5});
    for (int i = 0; i < 4; ++i) {
      DeliberationInput in;
      in.observation = obs;
      in.target = tgt;
      in.dt = 0.1;
      in.base_lr = 0.02;
      in.enable_plasticity = true;
      (void)agent.deliberate_step(in);
    }
    agent.register_procedural_skill(sk);
    auto& amkb = agent.mkb_store();
    auto nn = amkb.find_nearest_concept({1.0, 0.5, 0.0, 0.0}, 0.5);
    check(nn.found, "B10.agent_concept_found");
    auto asch = amkb.register_attribute_schema(AttributeValueKind::Boolean, false, -1, 1);
    auto ex1 = amkb.record_experience({kInvalidMkbId, 0, 1, 0x301, {}, {}, {1.0, 0.5, 0.0, 0.0}, {}, {}, 1.0, 0.9, 1, 1});
    auto ex2 = amkb.record_experience({kInvalidMkbId, 0, 2, 0x302, {}, {}, {1.0, 0.5, 0.0, 0.0}, {}, {}, 1.0, 0.9, 1, 1});
    amkb.assert_attribute(nn.concept_id, asch.value, v_true, Polarity::Affirmed, 0.85, 5, ex1.value);
    amkb.assert_attribute(nn.concept_id, asch.value, v_true, Polarity::Negated, 0.85, 6, ex2.value);

    auto rr = agent.reason_about(obs);
    check(rr.decision == reasoning::AbstentionDecision::ContradictoryEvidence && rr.conflict_detected,
          "B10.reason_about_abstains_on_contradiction");

    DeliberationInput din;
    din.observation = obs;
    din.goal_obs = make_vec({2.0, 0.5, 0.0, 0.0});
    din.allow_procedural_skill_gating = true;
    auto dr = agent.deliberate_step(din);
    check(is_blocking_contradiction(dr.mkb_contradiction_status) &&
              dr.skills_approved == 0 && dr.skills_adapted == 0 &&
              (dr.skills_requested_info + dr.skills_deferred > 0) &&
              !dr.mkb_conflict_provenance_ids.empty(),
          "B10.agent_skill_gate_blocks_direct_contradiction");
  }

  // =========================================================================
  // PART C: MKB Numerical Integrity (NaN, +-Inf, Zero-Norm, Overflow, Dim)
  // =========================================================================
  MkbConceptStore nstore;
  auto n_vec_sc = nstore.register_attribute_schema(AttributeValueKind::NumericVector, false, -1, 1);
  auto n_cid = nstore.create_or_link_prototype(10, 0, {1.0, 2.0, 3.0, 4.0}, {0.5, -0.5},
                                               {0.2, 0.8}, 0.30, 1);
  check(n_cid.ok(), "C.valid_proto_created");
  const auto snap_obs = nstore.find_concept(n_cid.value)->obs_centroid;
  const auto snap_tgt = nstore.find_concept(n_cid.value)->expected_target;
  const double snap_rad = nstore.find_concept(n_cid.value)->radius_ema;
  const std::uint64_t snap_ver = nstore.find_concept(n_cid.value)->version;

  check(!nstore.update_prototype_state(n_cid.value, {kNaN, 2.0, 3.0, 4.0}, {0.5, -0.5},
                                       {0.2, 0.8}, 0.30, 2, 2).ok(),
        "C.reject_nan_obs");
  check(!nstore.update_prototype_state(n_cid.value, {1.0, kPosInf, 3.0, 4.0}, {0.5, -0.5},
                                       {0.2, 0.8}, 0.30, 2, 2).ok(),
        "C.reject_posinf_obs");
  check(!nstore.update_prototype_state(n_cid.value, {1.0, 2.0, kNegInf, 4.0}, {0.5, -0.5},
                                       {0.2, 0.8}, 0.30, 2, 2).ok(),
        "C.reject_neginf_obs");
  check(!nstore.update_prototype_state(n_cid.value, {1.0, 2.0, 3.0, 4.0}, {0.5, -0.5},
                                       {kNaN, 0.8}, 0.30, 2, 2).ok(),
        "C.reject_nan_target");
  check(!nstore.update_prototype_state(n_cid.value, {1.0, 2.0, 3.0, 4.0}, {0.5, -0.5},
                                       {0.2, 0.8}, 0.0, 2, 2).ok(),
        "C.reject_zero_radius");
  check(!nstore.update_prototype_state(n_cid.value, {1.0, 2.0, 3.0, 4.0}, {0.5, -0.5},
                                       {0.2, 0.8}, -0.5, 2, 2).ok(),
        "C.reject_negative_radius");
  check(!nstore.update_prototype_state(n_cid.value, {1.0, 2.0}, {0.5, -0.5},
                                       {0.2, 0.8}, 0.30, 2, 2).ok(),
        "C.reject_dim_mismatch");

  const auto* after_rej = nstore.find_concept(n_cid.value);
  check(after_rej->obs_centroid == snap_obs && after_rej->expected_target == snap_tgt &&
            approx(after_rej->radius_ema, snap_rad) && after_rej->version == snap_ver,
        "C.previous_valid_state_preserved_verbatim");

  AttributeValue bad_nv;
  bad_nv.kind = AttributeValueKind::NumericVector;
  bad_nv.vec_val = {1.0, kNaN};
  check(!nstore.assert_attribute(n_cid.value, n_vec_sc.value, bad_nv, Polarity::Affirmed, 0.8, 3).ok(),
        "C.reject_nan_attr_vector");
  AttributeValue good_nv;
  good_nv.kind = AttributeValueKind::NumericVector;
  good_nv.vec_val = {1.0, 2.0};
  check(!nstore.assert_attribute(n_cid.value, n_vec_sc.value, good_nv, Polarity::Affirmed, kNaN, 3).ok(),
        "C.reject_nan_confidence");
  check(!nstore.assert_attribute(n_cid.value, n_vec_sc.value, good_nv, Polarity::Affirmed, 1.5, 3).ok(),
        "C.reject_gt1_confidence");
  check(!nstore.assert_attribute(n_cid.value, n_vec_sc.value, good_nv, Polarity::Affirmed, -0.1, 3).ok(),
        "C.reject_lt0_confidence");

  auto isum = nstore.ingest_experience(0x401, 4, 0, {kNaN, 0.0, 0.0, 0.0}, {0.0, 0.0}, {}, {}, 1.0, 0.8);
  check(!isum.ok && isum.error == MkbError::InvalidArgument, "C.ingest_rejects_nan");
  auto isum2 = nstore.ingest_experience(0x401, 4, 0, {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0}, {}, {}, -1.0, 0.8);
  check(!isum2.ok, "C.ingest_rejects_negative_weight");

  // Overflow/underflow-safe cosine & L2
  auto c_huge = nstore.create_or_link_prototype(11, 0, {1e200, 1e200, 0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}, 1.0, 1);
  auto c_tiny = nstore.create_or_link_prototype(12, 0, {1e-200, 0.0, 1e-200, 0.0}, {0.0, 0.0}, {0.0, 0.0}, 1.0, 1);
  check(c_huge.ok() && c_tiny.ok(), "C.extreme_scale_concepts_created");
  auto nn_huge = nstore.find_nearest_concept({1e200, 1e200, 0.0, 0.0}, 0.9);
  check(nn_huge.found && nn_huge.concept_id == c_huge.value && std::isfinite(nn_huge.cosine) &&
            std::isfinite(nn_huge.l2_dist),
        "C.overflow_safe_nearest_1e200");
  auto nn_tiny = nstore.find_nearest_concept({1e-200, 0.0, 1e-200, 0.0}, 0.9);
  check(nn_tiny.found && nn_tiny.concept_id == c_tiny.value && std::isfinite(nn_tiny.cosine),
        "C.underflow_safe_nearest_1e_200");
  auto nn_zero = nstore.find_nearest_concept({0.0, 0.0, 0.0, 0.0}, 0.5);
  check(!nn_zero.found, "C.zero_norm_query_safe");

  // Compose overflow guard
  auto comp_ov = nstore.compose_concepts(c_huge.value, rt_func.value, c_tiny.value, false, 5);
  check(!comp_ov.status.ok() || std::isfinite(comp_ov.epistemic_uncertainty),
        "C.compose_extreme_scale_safe");

  std::cout << "SUMMARY passed=" << passed << " failed=" << failed
            << " off_sym_promos=" << off_sym_promos
            << " off_mkb_concepts=" << off_mkb_concepts << "\n";

  if (!log_path.empty()) {
    std::ofstream ofs(log_path);
    if (ofs.is_open()) {
      ofs << "{\n"
          << "  \"suite\": \"test_phase1_1_2_safety\",\n"
          << "  \"passed\": " << passed << ",\n"
          << "  \"failed\": " << failed << ",\n"
          << "  \"off_symbolic_promotions\": " << off_sym_promos << ",\n"
          << "  \"off_mkb_concepts\": " << off_mkb_concepts << ",\n"
          << "  \"direct_contradiction_blocked_below_072\": "
          << (!gd1.executable ? "true" : "false") << ",\n"
          << "  \"weak_contradiction_allowed\": "
          << (gd2.executable ? "true" : "false") << ",\n"
          << "  \"multisource_detected\": "
          << (cs3.status == ContradictionStatus::MultiSource ? "true" : "false") << ",\n"
          << "  \"invalid_evidence_detected\": "
          << (g_nan.invalid_input ? "true" : "false") << ",\n"
          << "  \"previous_state_preserved_on_nan\": "
          << ((after_rej->obs_centroid == snap_obs) ? "true" : "false") << "\n"
          << "}\n";
    }
  }

  return (failed == 0) ? 0 : 1;
}
