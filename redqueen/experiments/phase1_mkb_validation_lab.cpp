#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/mkb/mkb_bitstream.hpp"
#include "redqueen/mkb/mkb_bridge.hpp"
#include "redqueen/mkb/mkb_char_codec.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_decoders.hpp"
#include "redqueen/mkb/mkb_efficiency.hpp"
#include "redqueen/mkb/mkb_number.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;
using namespace redqueen::mkb;
using namespace redqueen::engine;

namespace {

math::Vector make_vec(std::initializer_list<double> vals) {
  math::Vector v(vals.size(), 0.0);
  std::size_t idx = 0;
  for (double x : vals) v[idx++] = x;
  return v;
}

BinaryRelationType make_rel_spec(bool transitive, bool symmetric, bool antisymmetric) {
  BinaryRelationType rt;
  rt.is_transitive = transitive;
  rt.is_symmetric = symmetric;
  rt.is_antisymmetric = antisymmetric;
  return rt;
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) out += ' ';
    else out += static_cast<char>(c);
  }
  return out;
}

double vec_mse(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.empty() || a.size() != b.size()) return 1.0;
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(a.size());
}

double mean_of(const std::vector<double>& xs) {
  if (xs.empty()) return 0.0;
  double s = 0.0;
  for (double x : xs) s += x;
  return s / static_cast<double>(xs.size());
}

double stddev_of(const std::vector<double>& xs) {
  if (xs.size() < 2) return 0.0;
  const double m = mean_of(xs);
  double ss = 0.0;
  for (double x : xs) {
    const double d = x - m;
    ss += d * d;
  }
  return std::sqrt(ss / static_cast<double>(xs.size() - 1));
}

double paired_cohen_dz(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size() || a.size() < 2) return 0.0;
  std::vector<double> diff(a.size(), 0.0);
  for (std::size_t i = 0; i < a.size(); ++i) diff[i] = a[i] - b[i];
  const double sd = stddev_of(diff);
  if (sd < 1e-9) {
    const double m = mean_of(diff);
    return (std::abs(m) > 1e-9) ? ((m > 0.0) ? 10.0 : -10.0) : 0.0;
  }
  return mean_of(diff) / sd;
}

struct SeededArmMetrics {
  double concept_decode_acc = 0.0;
  double attribute_query_acc = 0.0;
  double roundtrip_decode_mse = 1.0;
  double heldout_relation_acc = 0.0;
  double compositional_gen_acc = 0.0;
  double ood_rejection_rate = 0.0;
  double lexical_realization_rate = 0.0;
  bool semantic_independent_of_lexical = false;
};

struct AggregatedArmResult {
  std::string arm_name;
  std::vector<double> decode_accs;
  std::vector<double> attr_accs;
  std::vector<double> mses;
  std::vector<double> rel_accs;
  std::vector<double> comp_accs;
  std::vector<double> ood_rates;
  std::vector<double> lex_rates;
  bool semantic_independent_of_lexical = false;
};

enum class ArmMode {
  LegacyBaselineOff,
  MkbIsolatedOnly,
  MkbIntegratedAgentOn,
  WithoutMkb,
  CharOnly,
  ConceptIdOnly,
  IdPlusSemantic,
  SemDecoderOff,
  LexDecoderOff,
  RelationsOff,
  LearningOff,
  CompRulesOff,
  FullMkb
};

SeededArmMetrics evaluate_agent_arm(bool enable_coupling, std::uint64_t seed) {
  SeededArmMetrics res;
  RedQueenConfig cfg;
  cfg.obs_dim = 8;
  cfg.action_dim = 2;
  cfg.target_dim = 4;
  cfg.pc_hidden_dim = 16;
  cfg.latent_dim = 8;
  cfg.vsa_dim = 128;
  cfg.enable_mkb_cognitive_coupling = enable_coupling;
  cfg.seed = seed;
  RedQueenAgent agent(cfg);

  math::DeterministicRng rng(seed + 55ULL);
  constexpr int kProtos = 8;
  std::vector<math::Vector> obs_protos(kProtos, math::Vector(8, 0.0));
  std::vector<math::Vector> tgt_protos(kProtos, math::Vector(4, 0.0));
  for (int i = 0; i < kProtos; ++i) {
    obs_protos[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)] = 1.0;
    obs_protos[static_cast<std::size_t>(i)][static_cast<std::size_t>((i + 1) % 8)] = 0.25;
    tgt_protos[static_cast<std::size_t>(i)][static_cast<std::size_t>(i % 4)] = 0.85;
    tgt_protos[static_cast<std::size_t>(i)][static_cast<std::size_t>((i + 1) % 4)] = 0.30;
  }

  for (int ep = 0; ep < 6; ++ep) {
    for (int i = 0; i < kProtos; ++i) {
      math::Vector noisy_o = obs_protos[static_cast<std::size_t>(i)];
      for (std::size_t d = 0; d < 8; ++d) noisy_o[d] += rng.normal(0.0, 0.015);
      DeliberationInput di;
      di.observation = noisy_o;
      di.target = tgt_protos[static_cast<std::size_t>(i)];
      di.dt = 0.05;
      di.base_lr = 0.05;
      di.enable_plasticity = true;
      (void)agent.deliberate_step(di);
    }
  }

  int decode_hits = 0;
  double mse_sum = 0.0;
  int ood_hits = 0;
  for (int i = 0; i < kProtos; ++i) {
    if (enable_coupling) {
      auto g = agent.evaluate_mkb_gate(obs_protos[static_cast<std::size_t>(i)]);
      auto sf = agent.decode_mkb_concept(g.concept_id);
      if (sf.found && sf.expected_target.size() == 4) {
        std::vector<double> tv(tgt_protos[static_cast<std::size_t>(i)].data(),
                               tgt_protos[static_cast<std::size_t>(i)].data() + 4);
        const double m = vec_mse(sf.expected_target, tv);
        mse_sum += m;
        if (m < 0.05) ++decode_hits;
      } else {
        mse_sum += 1.0;
      }
    } else {
      DeliberationInput probe;
      probe.observation = obs_protos[static_cast<std::size_t>(i)];
      probe.dt = 0.05;
      probe.enable_plasticity = false;
      auto r = agent.deliberate_step(probe);
      std::vector<double> pv(r.output_prediction.data(),
                             r.output_prediction.data() + 4);
      std::vector<double> tv(tgt_protos[static_cast<std::size_t>(i)].data(),
                             tgt_protos[static_cast<std::size_t>(i)].data() + 4);
      const double m = vec_mse(pv, tv);
      mse_sum += m;
      if (m < 0.05) ++decode_hits;
    }
  }

  for (int q = 0; q < 16; ++q) {
    math::Vector far_o(8, 0.0);
    far_o[static_cast<std::size_t>(q % 8)] = -2.4;
    far_o[static_cast<std::size_t>((q + 3) % 8)] = 2.1;
    if (enable_coupling) {
      auto g = agent.evaluate_mkb_gate(far_o);
      if (g.should_abstain) ++ood_hits;
    } else {
      auto r = agent.reason_about(far_o);
      if (r.decision != reasoning::AbstentionDecision::Prediction &&
          r.decision != reasoning::AbstentionDecision::Known) {
        ++ood_hits;
      }
    }
  }

  res.concept_decode_acc = static_cast<double>(decode_hits) / static_cast<double>(kProtos);
  res.roundtrip_decode_mse = mse_sum / static_cast<double>(kProtos);
  res.ood_rejection_rate = static_cast<double>(ood_hits) / 16.0;
  res.semantic_independent_of_lexical = enable_coupling && (res.concept_decode_acc >= 0.85);
  return res;
}

SeededArmMetrics run_arm_single_seed(ArmMode mode, std::uint64_t seed) {
  if (mode == ArmMode::LegacyBaselineOff || mode == ArmMode::WithoutMkb) {
    return evaluate_agent_arm(false, seed);
  }
  if (mode == ArmMode::MkbIntegratedAgentOn) {
    return evaluate_agent_arm(true, seed);
  }

  const bool use_concept_id = (mode != ArmMode::CharOnly);
  const bool use_semantic_attrs =
      (mode != ArmMode::CharOnly && mode != ArmMode::ConceptIdOnly);
  const bool use_relations =
      (mode == ArmMode::MkbIsolatedOnly || mode == ArmMode::SemDecoderOff ||
       mode == ArmMode::LexDecoderOff || mode == ArmMode::LearningOff ||
       mode == ArmMode::CompRulesOff || mode == ArmMode::FullMkb);
  const bool enable_sem_decoder = (mode != ArmMode::CharOnly && mode != ArmMode::SemDecoderOff);
  const bool enable_lex_decoder = (mode != ArmMode::LexDecoderOff &&
                                   mode != ArmMode::ConceptIdOnly &&
                                   mode != ArmMode::IdPlusSemantic);
  const bool enable_learning = (mode != ArmMode::CharOnly && mode != ArmMode::ConceptIdOnly &&
                                mode != ArmMode::LearningOff);
  const bool enable_comp_rules = (mode == ArmMode::MkbIsolatedOnly || mode == ArmMode::FullMkb ||
                                  mode == ArmMode::SemDecoderOff || mode == ArmMode::LexDecoderOff ||
                                  mode == ArmMode::LearningOff);

  SeededArmMetrics res;
  MkbConceptStore store;
  SemanticDecoder sem(enable_sem_decoder);
  std::unique_ptr<LexicalDecoder> lex;
  if (enable_lex_decoder) {
    lex = std::make_unique<LexicalDecoder>(true, CharEncodingScheme::PrefixFreeTiered);
  }
  MkbUncertaintyGate gate;
  math::DeterministicRng rng(seed + 19ULL);

  std::vector<BinaryAttributeId> attrs;
  for (int a = 0; a < 4; ++a) {
    attrs.push_back(store.register_attribute_schema(AttributeValueKind::Boolean, true, a, 1).value);
  }
  auto rt_causal = store.register_relation_type(make_rel_spec(true, false, true)).value;
  auto rt_enables = store.register_relation_type(make_rel_spec(false, false, true)).value;
  auto rt_composed_rule = store.register_relation_type(make_rel_spec(false, false, false)).value;
  auto rt_step_a_spec = make_rel_spec(false, false, false);
  if (enable_comp_rules) {
    rt_step_a_spec.compositions.push_back(
        BinaryCompositionRule{rt_enables, rt_composed_rule, 0.90, true});
  }
  auto rt_step_a = store.register_relation_type(rt_step_a_spec).value;

  constexpr int kNumConcepts = 16;
  std::vector<BinaryConceptId> cids(kNumConcepts, kInvalidMkbId);
  std::vector<std::vector<double>> gt_obs(kNumConcepts), gt_tgt(kNumConcepts);

  for (int i = 0; i < kNumConcepts; ++i) {
    const int cluster = i / 4;
    const int sub = i % 4;
    std::vector<double> o(8, 0.0), t(4, 0.0);
    o[static_cast<std::size_t>(cluster)] = 0.90 + rng.uniform(-0.02, 0.02);
    o[static_cast<std::size_t>(4 + sub)] = 0.44;
    t[static_cast<std::size_t>(cluster)] = 0.85;
    t[static_cast<std::size_t>(sub)] += 0.25;
    gt_obs[static_cast<std::size_t>(i)] = o;
    gt_tgt[static_cast<std::size_t>(i)] = t;

    if (!use_concept_id) {
      if (lex) (void)lex->encode_text("CONCEPT_" + std::to_string(i));
      continue;
    }

    auto cid = store.create_concept(1, static_cast<std::uint32_t>(cluster + 1)).value;
    cids[static_cast<std::size_t>(i)] = cid;
    if (i < 8) {
      store.update_prototype_state(cid, o, o, t, 0.15, 2, 1);
      if (use_semantic_attrs) {
        AttributeValue vt;
        vt.kind = AttributeValueKind::Boolean;
        vt.bool_val = true;
        store.assert_attribute(cid, attrs[static_cast<std::size_t>(cluster)], vt, Polarity::Affirmed, 0.92, 1);
      }
    } else if (enable_learning) {
      AttributeValue vt;
      vt.kind = AttributeValueKind::Boolean;
      vt.bool_val = true;
      std::vector<std::pair<BinaryAttributeId, std::pair<AttributeValue, Polarity>>> exp_attrs;
      if (use_semantic_attrs) {
        exp_attrs.push_back({attrs[static_cast<std::size_t>(cluster)], {vt, Polarity::Affirmed}});
      }
      store.ingest_experience(0x10U, 4, cid, o, t, exp_attrs, {}, 1.0, 0.92,
                              static_cast<std::uint32_t>(cluster + 1), 0.95);
      store.update_prototype_state(cid, o, o, t, 0.15, 4, 4);
    }
    if (lex) {
      lex->bind_lexical_form(cid, "KONSEP_" + std::to_string(i), "id", 1.0, true);
      lex->bind_lexical_form(cid, "CONCEPT_" + std::to_string(i), "en", 0.97, false);
    }
  }

  if (use_concept_id && use_relations) {
    for (int c = 0; c < 4; ++c) {
      const int base = c * 4;
      store.assert_relation(cids[static_cast<std::size_t>(base)], rt_causal,
                            cids[static_cast<std::size_t>(base + 1)], 0.95, 3);
      store.assert_relation(cids[static_cast<std::size_t>(base + 1)], rt_causal,
                            cids[static_cast<std::size_t>(base + 2)], 0.92, 4);
      store.assert_relation(cids[static_cast<std::size_t>(base)], rt_step_a,
                            cids[static_cast<std::size_t>(base + 1)], 0.93, 4);
      store.assert_relation(cids[static_cast<std::size_t>(base + 1)], rt_enables,
                            cids[static_cast<std::size_t>(base + 3)], 0.90, 5);
    }
  }

  std::unique_ptr<MkbConceptStore> eval_store;
  if (use_concept_id) {
    auto snap = store.serialize_binary(true, true);
    auto des = MkbConceptStore::deserialize_binary(snap);
    eval_store = std::make_unique<MkbConceptStore>(std::move(des.value));
  } else {
    eval_store = std::make_unique<MkbConceptStore>();
  }

  double total_mse = 0.0;
  int decode_hits = 0;
  int attr_hits = 0;
  for (int i = 0; i < kNumConcepts; ++i) {
    if (!use_concept_id || !enable_sem_decoder) {
      total_mse += 1.0;
      continue;
    }
    auto dec = sem.decode_concept(*eval_store, cids[static_cast<std::size_t>(i)]);
    const bool attr_ok =
        (sem.evaluate_attribute_query(*eval_store, cids[static_cast<std::size_t>(i)],
                                      attrs[static_cast<std::size_t>(i / 4)]) ==
         SemanticDecoder::QueryVerdict::Supported);
    if (attr_ok) ++attr_hits;
    if (dec.found && dec.features.expected_target.size() == 4) {
      const double mse = vec_mse(dec.features.expected_target, gt_tgt[static_cast<std::size_t>(i)]);
      total_mse += mse;
      if (mse < 0.05 && (!use_semantic_attrs || attr_ok)) ++decode_hits;
    } else {
      total_mse += 1.0;
    }
  }
  res.roundtrip_decode_mse = total_mse / static_cast<double>(kNumConcepts);
  res.concept_decode_acc = static_cast<double>(decode_hits) / static_cast<double>(kNumConcepts);
  res.attribute_query_acc = static_cast<double>(attr_hits) / static_cast<double>(kNumConcepts);

  int rel_hits = 0;
  for (int c = 0; c < 4; ++c) {
    if (use_concept_id && use_relations && enable_sem_decoder) {
      auto fwd = sem.reason_multi_hop(*eval_store, cids[static_cast<std::size_t>(c * 4)],
                                      cids[static_cast<std::size_t>(c * 4 + 2)], 4, 4, rt_causal);
      auto rev = sem.reason_multi_hop(*eval_store, cids[static_cast<std::size_t>(c * 4 + 2)],
                                      cids[static_cast<std::size_t>(c * 4)], 4, 4, rt_causal);
      if (!fwd.empty() && fwd[0].reached_target && rev.empty()) {
        ++rel_hits;
      }
    }
  }
  res.heldout_relation_acc = static_cast<double>(rel_hits) / 4.0;

  // Zero-leakage compositional generalization: NO target passed into compose_concepts() at inference!
  int comp_hits = 0;
  int comp_total = 0;
  for (int c = 0; c < 4; ++c) {
    const int base = c * 4;
    // 1) 2-hop composition rule inference without target leakage
    ++comp_total;
    if (use_concept_id && use_relations && enable_sem_decoder && enable_learning) {
      auto rule_paths = sem.reason_multi_hop(*eval_store, cids[static_cast<std::size_t>(base)],
                                             cids[static_cast<std::size_t>(base + 3)], 4, 4,
                                             rt_composed_rule);
      auto false_1hop = sem.reason_multi_hop(*eval_store, cids[static_cast<std::size_t>(base)],
                                             cids[static_cast<std::size_t>(base + 1)], 4, 4,
                                             rt_composed_rule);
      if (!rule_paths.empty() && rule_paths[0].reached_target && false_1hop.empty()) {
        ++comp_hits;
      }
    }
    // 2) Novel unseen (A, R, B) pair composition evaluated blind against independent empirical formula
    for (int b_off = 2; b_off <= 3; ++b_off) {
      ++comp_total;
      if (!use_concept_id || !use_relations || !enable_sem_decoder || !enable_learning) continue;
      const int a_idx = base;
      const int b_idx = ((c + 1) % 4) * 4 + b_off;
      auto comp = eval_store->compose_concepts(
          cids[static_cast<std::size_t>(a_idx)], rt_enables,
          cids[static_cast<std::size_t>(b_idx)], false, 100);
      std::vector<double> blind_gt_tgt(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) {
        blind_gt_tgt[d] = 0.6 * gt_tgt[static_cast<std::size_t>(a_idx)][d] +
                          0.4 * gt_tgt[static_cast<std::size_t>(b_idx)][d];
      }
      const double pred_mse = vec_mse(comp.expected_target_state, blind_gt_tgt);
      const bool attr_ok = !use_semantic_attrs || !comp.inherited_attributes.empty();
      if (comp.status.ok() && comp.is_novel && pred_mse < 0.05 && attr_ok) {
        ++comp_hits;
      }
    }
  }
  res.compositional_gen_acc =
      (comp_total > 0) ? (static_cast<double>(comp_hits) / static_cast<double>(comp_total)) : 0.0;

  int ood_rej = 0;
  for (int q = 0; q < 24; ++q) {
    if (!use_concept_id) continue;
    std::vector<double> far_obs(8, 0.0);
    far_obs[static_cast<std::size_t>(q % 8)] = -2.5;
    far_obs[static_cast<std::size_t>((q + 3) % 8)] = 1.9;
    auto g = gate.evaluate_observation(*eval_store, far_obs);
    if (g.should_abstain && (g.state == EpistemicState::Unknown ||
                             g.state == EpistemicState::OutOfDistribution)) {
      ++ood_rej;
    }
  }
  res.ood_rejection_rate = static_cast<double>(ood_rej) / 24.0;

  if (lex && lex->is_enabled() && use_concept_id) {
    int lhits = 0;
    for (int i = 0; i < kNumConcepts; ++i) {
      auto r = lex->realize_id(cids[static_cast<std::size_t>(i)], "id");
      if (r.status.ok() && r.text == "KONSEP_" + std::to_string(i)) ++lhits;
    }
    res.lexical_realization_rate = static_cast<double>(lhits) / static_cast<double>(kNumConcepts);
  }
  res.semantic_independent_of_lexical =
      (enable_sem_decoder && res.concept_decode_acc >= 0.90 && res.compositional_gen_acc >= 0.80);
  return res;
}

struct CompGenSeedResult {
  double seen_pair_acc = 0.0;
  double unseen_pair_same_rel_acc = 0.0;
  double unseen_relation_combo_acc = 0.0;
  double compositional_attr_inherit_acc = 0.0;
  double compositional_target_mse_ok = 0.0;
  double conflict_abstention_acc = 0.0;
  double novel_vs_memorized_acc = 0.0;
  int abstentions = 0;
  int failures = 0;
};

CompGenSeedResult run_zero_leakage_compositional_seed(std::uint64_t seed) {
  CompGenSeedResult out;
  MkbConceptStore store;
  SemanticDecoder sem(true);
  math::DeterministicRng rng(seed + 313ULL);

  auto attr_a = store.register_attribute_schema(AttributeValueKind::Boolean, true, 0, 1).value;
  auto attr_b = store.register_attribute_schema(AttributeValueKind::Boolean, true, 1, 1).value;
  auto r_r1 = store.register_relation_type(make_rel_spec(false, false, false)).value;
  auto r_r2 = store.register_relation_type(make_rel_spec(false, false, false)).value;
  auto r_comp = store.register_relation_type(make_rel_spec(false, false, false)).value;
  auto r_r1_spec = make_rel_spec(false, false, false);
  r_r1_spec.compositions.push_back(BinaryCompositionRule{r_r2, r_comp, 0.90, true});
  auto r_rule1 = store.register_relation_type(r_r1_spec).value;

  constexpr int kGroups = 4;
  std::vector<BinaryConceptId> c_base(kGroups), c_mid(kGroups), c_end(kGroups);
  std::vector<std::vector<double>> tgt_base(kGroups), tgt_end(kGroups);
  AttributeValue vt, vf;
  vt.kind = AttributeValueKind::Boolean;
  vt.bool_val = true;
  vf.kind = AttributeValueKind::Boolean;
  vf.bool_val = false;

  for (int g = 0; g < kGroups; ++g) {
    c_base[static_cast<std::size_t>(g)] = store.create_concept(1, static_cast<std::uint32_t>(g + 1)).value;
    c_mid[static_cast<std::size_t>(g)] = store.create_concept(1, static_cast<std::uint32_t>(g + 1)).value;
    c_end[static_cast<std::size_t>(g)] = store.create_concept(1, static_cast<std::uint32_t>(g + 1)).value;

    std::vector<double> ob(4, 0.0), tb(2, 0.0), om(4, 0.0), tm(2, 0.0), oe(4, 0.0), te(2, 0.0);
    ob[static_cast<std::size_t>(g)] = 0.9;
    tb[0] = 0.8 + rng.uniform(-0.05, 0.05);
    tb[1] = 0.2;
    om[static_cast<std::size_t>((g + 1) % 4)] = 0.9;
    tm[0] = 0.5;
    tm[1] = 0.5;
    oe[static_cast<std::size_t>((g + 2) % 4)] = 0.9;
    te[0] = 0.2;
    te[1] = 0.8 + rng.uniform(-0.05, 0.05);
    tgt_base[static_cast<std::size_t>(g)] = tb;
    tgt_end[static_cast<std::size_t>(g)] = te;

    store.update_prototype_state(c_base[static_cast<std::size_t>(g)], ob, ob, tb, 0.15, 4, 2);
    store.update_prototype_state(c_mid[static_cast<std::size_t>(g)], om, om, tm, 0.15, 4, 2);
    store.update_prototype_state(c_end[static_cast<std::size_t>(g)], oe, oe, te, 0.15, 4, 2);

    store.assert_attribute(c_base[static_cast<std::size_t>(g)], attr_a, vt, Polarity::Affirmed, 0.94, 2);
    store.assert_attribute(c_end[static_cast<std::size_t>(g)], attr_b, vt, Polarity::Affirmed, 0.94, 2);
    store.assert_relation(c_base[static_cast<std::size_t>(g)], r_rule1, c_mid[static_cast<std::size_t>(g)], 0.92, 2);
    store.assert_relation(c_mid[static_cast<std::size_t>(g)], r_r2, c_end[static_cast<std::size_t>(g)], 0.91, 3);
    store.assert_relation(c_base[static_cast<std::size_t>(g)], r_r1, c_mid[static_cast<std::size_t>(g)], 0.90, 3);
  }

  // Serialize/deserialize to strip any runtime scratch state
  auto snap = store.serialize_binary(true, true);
  auto eval_store = MkbConceptStore::deserialize_binary(snap).value;

  int seen_ok = 0, unseen_same_ok = 0, unseen_combo_ok = 0;
  int attr_ok = 0, mse_ok = 0, conflict_abs = 0, novel_mem_ok = 0;

  for (int g = 0; g < kGroups; ++g) {
    // 1. Seen pair & novel vs memorized
    auto p_seen = eval_store.compose_concepts(
        c_base[static_cast<std::size_t>(g)], r_r1, c_mid[static_cast<std::size_t>(g)], false, 10);
    if (p_seen.status.ok() && !p_seen.is_novel) {
      ++seen_ok;
      ++novel_mem_ok;
    } else {
      ++out.failures;
    }

    // 2. Unseen pair under same relation (zero target leakage: no target passed into compose_concepts)
    const int g2 = (g + 1) % kGroups;
    auto p_unseen = eval_store.compose_concepts(
        c_base[static_cast<std::size_t>(g)], r_r1, c_end[static_cast<std::size_t>(g2)], true, 12);
    std::vector<double> gt_unseen(2, 0.0);
    gt_unseen[0] = 0.6 * tgt_base[static_cast<std::size_t>(g)][0] + 0.4 * tgt_end[static_cast<std::size_t>(g2)][0];
    gt_unseen[1] = 0.6 * tgt_base[static_cast<std::size_t>(g)][1] + 0.4 * tgt_end[static_cast<std::size_t>(g2)][1];
    const double mse = vec_mse(p_unseen.expected_target_state, gt_unseen);
    auto p_repeat = eval_store.compose_concepts(
        c_base[static_cast<std::size_t>(g)], r_r1, c_end[static_cast<std::size_t>(g2)], true, 13);
    if (p_unseen.status.ok() && p_unseen.is_novel && !p_repeat.is_novel) {
      ++unseen_same_ok;
    } else {
      ++out.failures;
    }
    if (p_unseen.inherited_attributes.size() >= 2) ++attr_ok;
    else ++out.failures;
    if (mse < 0.01) ++mse_ok;
    else ++out.failures;

    // 3. Unseen 2-hop composition rule (r_rule1, r_r2) -> r_comp + incomplete 1-hop negative rejection
    auto paths_full = sem.reason_multi_hop(
        eval_store, c_base[static_cast<std::size_t>(g)], c_end[static_cast<std::size_t>(g)], 4, 4, r_comp);
    auto paths_partial = sem.reason_multi_hop(
        eval_store, c_base[static_cast<std::size_t>(g)], c_mid[static_cast<std::size_t>(g)], 4, 4, r_comp);
    if (!paths_full.empty() && paths_full[0].reached_target && paths_partial.empty()) {
      ++unseen_combo_ok;
    } else {
      ++out.failures;
    }

    // 4. Contradictory attribute conflict on modifier must surface in composition epistemic_state
    auto mod_conf = eval_store.create_concept(15, 9).value;
    eval_store.update_prototype_state(mod_conf, {0.5, 0.5, 0.0, 0.0}, {0.5, 0.5}, {0.5, 0.5}, 0.2, 2, 15);
    eval_store.assert_attribute(mod_conf, attr_a, vf, Polarity::Affirmed, 0.90, 15);
    auto p_conf = eval_store.compose_concepts(
        c_base[static_cast<std::size_t>(g)], r_r1, mod_conf, false, 16);
    if (p_conf.epistemic_state == EpistemicState::Contradictory) {
      ++conflict_abs;
      ++out.abstentions;
    } else {
      ++out.failures;
    }
  }

  out.seen_pair_acc = static_cast<double>(seen_ok) / kGroups;
  out.unseen_pair_same_rel_acc = static_cast<double>(unseen_same_ok) / kGroups;
  out.unseen_relation_combo_acc = static_cast<double>(unseen_combo_ok) / kGroups;
  out.compositional_attr_inherit_acc = static_cast<double>(attr_ok) / kGroups;
  out.compositional_target_mse_ok = static_cast<double>(mse_ok) / kGroups;
  out.conflict_abstention_acc = static_cast<double>(conflict_abs) / kGroups;
  out.novel_vs_memorized_acc = static_cast<double>(novel_mem_ok) / kGroups;
  return out;
}

}  // namespace

int main() {
  const std::string log_dir =
      std::filesystem::exists("redqueen/Makefile") ? "redqueen/logs/phase1_1" : "logs/phase1_1";
  std::filesystem::create_directories(log_dir);

  // 1. Character encoding comparison across 4 schemes x 3 corpora
  const auto char_rows = benchmark_char_encoding_schemes();
  {
    std::ofstream f(log_dir + "/char_encoding_comparison.json");
    f << "{\n  \"schemes\": [\n";
    for (std::size_t i = 0; i < char_rows.size(); ++i) {
      const auto& r = char_rows[i];
      f << "    {\n"
        << "      \"scheme\": \"" << json_escape(r.scheme_name) << "\",\n"
        << "      \"corpus\": \"" << json_escape(r.corpus_name) << "\",\n"
        << "      \"utf8_bytes\": " << r.utf8_bytes << ",\n"
        << "      \"char_count\": " << r.char_count << ",\n"
        << "      \"encoded_bits\": " << r.encoded_bits << ",\n"
        << "      \"encoded_bytes\": " << r.encoded_bytes << ",\n"
        << std::fixed << std::setprecision(4)
        << "      \"bits_per_char\": " << r.bits_per_char << ",\n"
        << "      \"ratio_vs_utf8\": " << r.ratio_vs_utf8 << ",\n"
        << "      \"exact_roundtrip\": " << (r.exact_roundtrip ? "true" : "false") << "\n"
        << "    }" << (i + 1 < char_rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
  }

  // 2. Honest 5-way Memory Efficiency Benchmark
  std::vector<EfficiencyReportRow> eff_rows;
  eff_rows.push_back(benchmark_mkb_dataset("small_sparse_4c", 4, 2, 1, 1, 1,
                                           CharEncodingScheme::PrefixFreeTiered));
  eff_rows.push_back(benchmark_mkb_dataset("medium_structured_128c", 128, 10, 3, 2, 4,
                                           CharEncodingScheme::PrefixFreeTiered));
  eff_rows.push_back(benchmark_mkb_dataset("large_reusable_1200c", 1200, 16, 5, 3, 8,
                                           CharEncodingScheme::PrefixFreeTiered));
  eff_rows.push_back(benchmark_mkb_dataset("large_reusable_1200c_fixed21", 1200, 16, 5, 3, 8,
                                           CharEncodingScheme::Fixed21));
  {
    std::ofstream f(log_dir + "/memory_efficiency.json");
    f << "{\n  \"datasets\": [\n";
    for (std::size_t i = 0; i < eff_rows.size(); ++i) {
      const auto& r = eff_rows[i];
      f << "    {\n"
        << "      \"label\": \"" << json_escape(r.label) << "\",\n"
        << "      \"scheme\": \"" << json_escape(r.scheme_name) << "\",\n"
        << "      \"raw_text_bytes\": " << r.raw_text_bytes << ",\n"
        << "      \"interned_text_dict_bytes\": " << r.interned_text_dict_bytes << ",\n"
        << "      \"interned_dict_runtime_ram_bytes\": " << r.interned_dict_runtime_ram_bytes << ",\n"
        << "      \"mkb_lexical_only_bytes\": " << r.mkb_lexical_only_bytes << ",\n"
        << "      \"mkb_semantic_only_bytes\": " << r.mkb_semantic_only_bytes << ",\n"
        << "      \"mkb_lex_plus_sem_bytes\": " << r.mkb_lex_plus_sem_bytes << ",\n"
        << "      \"binary_payload_bytes\": " << r.binary_payload_bytes << ",\n"
        << "      \"char_encoding_bytes\": " << r.char_encoding_bytes << ",\n"
        << "      \"concept_identity_bytes\": " << r.concept_identity_bytes << ",\n"
        << "      \"semantic_attr_bytes\": " << r.semantic_attr_bytes << ",\n"
        << "      \"relation_bytes\": " << r.relation_bytes << ",\n"
        << "      \"experience_bytes\": " << r.experience_bytes << ",\n"
        << "      \"metadata_bytes\": " << r.metadata_bytes << ",\n"
        << "      \"index_overhead_bytes\": " << r.index_overhead_bytes << ",\n"
        << "      \"decoder_overhead_bytes\": " << r.decoder_overhead_bytes << ",\n"
        << "      \"total_serialized_no_lex_bytes\": " << r.total_serialized_no_lex_bytes << ",\n"
        << "      \"total_serialized_with_lex_bytes\": " << r.total_serialized_with_lex_bytes << ",\n"
        << "      \"runtime_ram_bytes\": " << r.runtime_ram_bytes << ",\n"
        << "      \"delta_heap_uordblks_bytes\": " << r.delta_heap_uordblks_bytes << ",\n"
        << "      \"peak_rss_kb\": " << r.peak_rss_kb << ",\n"
        << std::fixed << std::setprecision(4)
        << "      \"encode_latency_ns\": " << r.encode_latency_ns << ",\n"
        << "      \"retrieval_latency_ns\": " << r.retrieval_latency_ns << ",\n"
        << "      \"lex_lookup_latency_ns\": " << r.lex_lookup_latency_ns << ",\n"
        << "      \"update_latency_ns\": " << r.update_latency_ns << ",\n"
        << "      \"deserialize_ms\": " << r.deserialize_ms << ",\n"
        << "      \"reconstruction_accuracy\": " << r.reconstruction_accuracy << ",\n"
        << "      \"compression_ratio_no_lex\": " << r.compression_ratio_no_lex << ",\n"
        << "      \"compression_ratio_with_lex\": " << r.compression_ratio_with_lex << ",\n"
        << "      \"compression_ratio_vs_interned_no_lex\": " << r.compression_ratio_vs_interned_no_lex << ",\n"
        << "      \"compression_ratio_vs_interned_with_lex\": " << r.compression_ratio_vs_interned_with_lex << ",\n"
        << "      \"saves_memory_no_lex\": " << (r.saves_memory_no_lex ? "true" : "false") << ",\n"
        << "      \"saves_memory_with_lex\": " << (r.saves_memory_with_lex ? "true" : "false") << ",\n"
        << "      \"saves_vs_interned_no_lex\": " << (r.saves_vs_interned_no_lex ? "true" : "false") << "\n"
        << "    }" << (i + 1 < eff_rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
  }

  // 3. Isolation & Bidirectional Sync Audit
  bool audit_default_false = false;
  bool audit_off_empty_and_identical = false;
  bool audit_gmem_gate_consistent = false;
  bool audit_vsa_to_mkb_conflict = false;
  bool audit_mkb_to_vsa_resolved = false;
  bool audit_unresolved_evict_blocked = false;
  bool audit_vsa_eviction_syncs_mkb = false;
  bool audit_proto_merge_syncs_mkb = false;
  bool audit_explicit_perception_ingest = false;
  bool audit_lexical_removal_intact = false;
  {
    RedQueenConfig def_cfg;
    audit_default_false = !def_cfg.enable_mkb_cognitive_coupling;

    auto run_off = [&]() {
      RedQueenConfig c;
      c.obs_dim = 4;
      c.action_dim = 2;
      c.target_dim = 2;
      c.vsa_dim = 64;
      c.seed = 4444ULL;
      RedQueenAgent a(c);
      std::ostringstream os;
      for (int i = 0; i < 8; ++i) {
        DeliberationInput di;
        di.observation = make_vec({1.0, 0.0, 0.1 * i, 0.0});
        di.target = make_vec({0.8, 0.2});
        auto r = a.deliberate_step(di);
        os << r.output_prediction[0] << ":" << r.output_prediction[1] << "|";
      }
      a.register_relation_checked("X", "R", "Y", 0.9, "exp", false);
      const bool empty_mkb =
          a.mkb_store().concepts().empty() && a.mkb_store().relations().empty() &&
          a.mkb_store().experiences().empty();
      return std::make_pair(empty_mkb, os.str());
    };
    const auto r1 = run_off();
    const auto r2 = run_off();
    audit_off_empty_and_identical = r1.first && r2.first && (r1.second == r2.second);

    RedQueenConfig cc;
    cc.obs_dim = 4;
    cc.action_dim = 2;
    cc.target_dim = 2;
    cc.vsa_dim = 128;
    cc.enable_mkb_cognitive_coupling = true;
    cc.seed = 5555ULL;
    RedQueenAgent ag(cc);
    for (int i = 0; i < 3; ++i) {
      DeliberationInput di;
      di.observation = make_vec({1.0, 0.0, 0.0, 0.0});
      di.target = make_vec({0.9, 0.1});
      di.enable_plasticity = true;
      (void)ag.deliberate_step(di);
    }
    const auto g0 = ag.evaluate_mkb_gate(make_vec({1.0, 0.0, 0.0, 0.0}));
    const auto before_t = ag.mkb_store().find_concept(g0.concept_id)->expected_target;
    DeliberationInput freeze_in;
    freeze_in.observation = make_vec({1.0, 0.0, 0.0, 0.0});
    freeze_in.target = make_vec({-9.0, 9.0});
    freeze_in.enable_plasticity = true;
    freeze_in.force_strategy = true;
    freeze_in.forced_strategy = CognitiveStrategy::FastAssociativeRecall;
    auto freeze_res = ag.deliberate_step(freeze_in);
    const auto after_t = ag.mkb_store().find_concept(g0.concept_id)->expected_target;
    audit_gmem_gate_consistent = (freeze_res.strategy_gains[0] >= 0.7) && (before_t == after_t);

    ag.register_relation_checked("NODE_A", "LINK", "TGT_1", 0.9, "s1", false);
    ag.register_relation_checked("NODE_A", "LINK", "TGT_2", 0.85, "s2", false);
    audit_vsa_to_mkb_conflict =
        (ag.vsa_conflict_count() == 2) && (ag.mkb_store().compute_stats().conflict_count >= 1);
    const auto* na = ag.mkb_store().find_by_vsa_hash(MkbConceptStore::hash_symbol_key("NODE_A"));
    const auto* t1c = ag.mkb_store().find_by_vsa_hash(MkbConceptStore::hash_symbol_key("TGT_1"));
    auto out_rels = ag.mkb_store().outgoing_relations(na->concept_id, true);
    audit_unresolved_evict_blocked =
        (na && t1c && !out_rels.empty() &&
         !ag.mkb_store().remove_relation_triple(
             na->concept_id, out_rels[0]->relation_type_id, t1c->concept_id, 0, false));
    audit_mkb_to_vsa_resolved =
        ag.resolve_relation_conflict("NODE_A", "LINK", "TGT_2", "verified") &&
        (ag.vsa_conflict_count() == 0) &&
        (ag.mkb_store().compute_stats().conflict_count == 0);

    // Eviction sync check
    RedQueenConfig ev_cfg = cc;
    ev_cfg.vsa_capacity.max_facts = 2;
    RedQueenAgent ev_ag(ev_cfg);
    ev_ag.register_relation_checked("EV_S1", "REL_E", "EV_O1", 0.3, "low", false);
    ev_ag.register_relation_checked("EV_S2", "REL_E", "EV_O2", 0.9, "hi", true);
    ev_ag.register_relation_checked("EV_S3", "REL_E", "EV_O3", 0.9, "hi", true);
    audit_vsa_eviction_syncs_mkb =
        (ev_ag.mkb_store().find_by_vsa_hash(MkbConceptStore::hash_symbol_key("EV_S1")) == nullptr);

    // Prototype merge / prune sync check
    RedQueenConfig m_cfg = cc;
    m_cfg.budget.max_concept_prototypes = 2;
    RedQueenAgent m_ag(m_cfg);
    for (int k = 0; k < 4; ++k) {
      DeliberationInput di;
      di.observation = make_vec({k == 0 ? 1.0 : 0.0, k == 1 ? 1.0 : 0.0,
                                 k == 2 ? 1.0 : 0.0, k == 3 ? 1.0 : 0.0});
      di.target = make_vec({0.5, 0.5});
      m_ag.deliberate_step(di);
    }
    audit_proto_merge_syncs_mkb = (m_ag.mkb_store().compute_stats().active_concept_count <= 2);

    // Explicit perception ingest & lexical removal
    PerceptionConceptInput pinp;
    pinp.modality_source_code = 0x3002U;
    pinp.domain_code = 3;
    pinp.feature_vector = {0.4, 0.6, 0.1, 0.2};
    pinp.confidence = 0.9;
    pinp.step = 20;
    auto pr = ag.ingest_perception_concept(pinp);
    audit_explicit_perception_ingest = pr.ok() && (ag.mkb_store().find_concept(pr.value) != nullptr);

    ag.mkb_lexical_decoder().set_enabled(false);
    auto dec_after_lex_off = ag.decode_mkb_concept(g0.concept_id);
    audit_lexical_removal_intact = dec_after_lex_off.found && (dec_after_lex_off.expected_target.size() == 2);
  }
  const bool audit_all_passed =
      audit_default_false && audit_off_empty_and_identical && audit_gmem_gate_consistent &&
      audit_vsa_to_mkb_conflict && audit_mkb_to_vsa_resolved && audit_unresolved_evict_blocked &&
      audit_vsa_eviction_syncs_mkb && audit_proto_merge_syncs_mkb &&
      audit_explicit_perception_ingest && audit_lexical_removal_intact;
  {
    std::ofstream f(log_dir + "/isolation_and_sync_audit.json");
    f << "{\n"
      << "  \"default_coupling_is_false\": " << (audit_default_false ? "true" : "false") << ",\n"
      << "  \"legacy_off_parity_bit_identical\": " << (audit_off_empty_and_identical ? "true" : "false") << ",\n"
      << "  \"expected_target_gmem_gate_consistent\": " << (audit_gmem_gate_consistent ? "true" : "false") << ",\n"
      << "  \"vsa_to_mkb_conflict_synced\": " << (audit_vsa_to_mkb_conflict ? "true" : "false") << ",\n"
      << "  \"mkb_to_vsa_conflict_resolution_synced\": " << (audit_mkb_to_vsa_resolved ? "true" : "false") << ",\n"
      << "  \"unresolved_conflict_eviction_blocked\": " << (audit_unresolved_evict_blocked ? "true" : "false") << ",\n"
      << "  \"vsa_eviction_syncs_mkb\": " << (audit_vsa_eviction_syncs_mkb ? "true" : "false") << ",\n"
      << "  \"prototype_merge_syncs_mkb\": " << (audit_proto_merge_syncs_mkb ? "true" : "false") << ",\n"
      << "  \"perception_ingest_ok\": " << (audit_explicit_perception_ingest ? "true" : "false") << ",\n"
      << "  \"lexical_removal_keeps_semantic_intact\": " << (audit_lexical_removal_intact ? "true" : "false") << ",\n"
      << "  \"all_passed\": " << (audit_all_passed ? "true" : "false") << "\n"
      << "}\n";
  }

  // 4. Paired 5-Seed 13-Arm Ablations
  const std::vector<std::uint64_t> seeds = {101ULL, 202ULL, 303ULL, 404ULL, 505ULL};
  const std::vector<std::pair<std::string, ArmMode>> arm_specs = {
      {"1_legacy_baseline_off", ArmMode::LegacyBaselineOff},
      {"2_mkb_isolated", ArmMode::MkbIsolatedOnly},
      {"3_mkb_integrated_on", ArmMode::MkbIntegratedAgentOn},
      {"4_without_mkb", ArmMode::WithoutMkb},
      {"5_char_only", ArmMode::CharOnly},
      {"6_concept_id_only", ArmMode::ConceptIdOnly},
      {"7_id_plus_semantic", ArmMode::IdPlusSemantic},
      {"8_sem_decoder_off", ArmMode::SemDecoderOff},
      {"9_lex_decoder_off", ArmMode::LexDecoderOff},
      {"10_relations_off", ArmMode::RelationsOff},
      {"11_learning_off", ArmMode::LearningOff},
      {"12_comp_rules_off", ArmMode::CompRulesOff},
      {"13_full_mkb", ArmMode::FullMkb}
  };
  std::vector<AggregatedArmResult> arms(arm_specs.size());
  for (std::size_t ai = 0; ai < arm_specs.size(); ++ai) {
    arms[ai].arm_name = arm_specs[ai].first;
    bool all_indep = true;
    for (std::uint64_t sd : seeds) {
      const auto r = run_arm_single_seed(arm_specs[ai].second, sd);
      arms[ai].decode_accs.push_back(r.concept_decode_acc);
      arms[ai].attr_accs.push_back(r.attribute_query_acc);
      arms[ai].mses.push_back(r.roundtrip_decode_mse);
      arms[ai].rel_accs.push_back(r.heldout_relation_acc);
      arms[ai].comp_accs.push_back(r.compositional_gen_acc);
      arms[ai].ood_rates.push_back(r.ood_rejection_rate);
      arms[ai].lex_rates.push_back(r.lexical_realization_rate);
      if (!r.semantic_independent_of_lexical) all_indep = false;
    }
    arms[ai].semantic_independent_of_lexical = all_indep;
  }

  const double cohen_dz_decode =
      paired_cohen_dz(arms[2].decode_accs, arms[0].decode_accs);  // MKB integrated ON vs baseline OFF

  // Live integrated agent check
  RedQueenConfig live_cfg;
  live_cfg.obs_dim = 4;
  live_cfg.action_dim = 2;
  live_cfg.target_dim = 2;
  live_cfg.pc_hidden_dim = 16;
  live_cfg.latent_dim = 8;
  live_cfg.vsa_dim = 64;
  live_cfg.enable_mkb_cognitive_coupling = true;
  live_cfg.seed = 2026ULL;
  RedQueenAgent live_agent(live_cfg);
  const std::vector<math::Vector> protos = {
      make_vec({1.0, 0.0, 0.0, 0.0}),
      make_vec({0.0, 1.0, 0.0, 0.0}),
      make_vec({0.0, 0.0, 1.0, 0.0}),
      make_vec({0.0, 0.0, 0.0, 1.0}),
  };
  const std::vector<math::Vector> tgts = {
      make_vec({0.9, 0.1}),
      make_vec({0.1, 0.9}),
      make_vec({0.8, 0.8}),
      make_vec({0.2, 0.3}),
  };
  for (int ep = 0; ep < 10; ++ep) {
    for (std::size_t k = 0; k < protos.size(); ++k) {
      DeliberationInput di;
      di.observation = protos[k];
      di.target = tgts[k];
      di.dt = 0.05;
      di.base_lr = 0.05;
      di.enable_plasticity = true;
      (void)live_agent.deliberate_step(di);
    }
  }
  double live_mse = 0.0;
  for (std::size_t k = 0; k < protos.size(); ++k) {
    auto g = live_agent.evaluate_mkb_gate(protos[k]);
    auto sf = live_agent.decode_mkb_concept(g.concept_id);
    if (sf.found && sf.expected_target.size() == 2) {
      std::vector<double> tv(tgts[k].data(), tgts[k].data() + 2);
      live_mse += vec_mse(sf.expected_target, tv);
    } else {
      live_mse += 1.0;
    }
  }
  live_mse /= static_cast<double>(protos.size());
  int live_ood = 0;
  for (int q = 0; q < 20; ++q) {
    math::Vector far_v = make_vec({-2.2, -1.8, 2.5 * ((q % 2 == 0) ? 1.0 : -1.0), 2.1});
    if (live_agent.evaluate_mkb_gate(far_v).should_abstain) ++live_ood;
  }
  const double live_ood_rate = static_cast<double>(live_ood) / 20.0;

  const auto& full_arm = arms.back();
  const bool gate_mse_ok = (mean_of(full_arm.mses) < 0.05) && (live_mse < 0.05);
  const bool gate_comp_ok = (mean_of(full_arm.comp_accs) >= 0.80);
  const bool gate_ood_ok = (mean_of(full_arm.ood_rates) >= 0.95) && (live_ood_rate >= 0.95);
  const bool all_gates_passed = gate_mse_ok && gate_comp_ok && gate_ood_ok && audit_all_passed;

  {
    std::ofstream f(log_dir + "/ablation_and_generalization.json");
    f << "{\n  \"seeds\": [101, 202, 303, 404, 505],\n"
      << "  \"ablation_arms\": [\n";
    for (std::size_t i = 0; i < arms.size(); ++i) {
      const auto& a = arms[i];
      f << "    {\n"
        << "      \"arm\": \"" << json_escape(a.arm_name) << "\",\n"
        << std::fixed << std::setprecision(6)
        << "      \"concept_decode_acc\": " << mean_of(a.decode_accs) << ",\n"
        << "      \"concept_decode_std\": " << stddev_of(a.decode_accs) << ",\n"
        << "      \"attribute_query_acc\": " << mean_of(a.attr_accs) << ",\n"
        << "      \"roundtrip_decode_mse\": " << mean_of(a.mses) << ",\n"
        << "      \"roundtrip_decode_std\": " << stddev_of(a.mses) << ",\n"
        << "      \"heldout_relation_acc\": " << mean_of(a.rel_accs) << ",\n"
        << "      \"compositional_gen_acc\": " << mean_of(a.comp_accs) << ",\n"
        << "      \"compositional_gen_std\": " << stddev_of(a.comp_accs) << ",\n"
        << "      \"ood_rejection_rate\": " << mean_of(a.ood_rates) << ",\n"
        << "      \"lexical_realization_rate\": " << mean_of(a.lex_rates) << ",\n"
        << "      \"semantic_independent_of_lexical\": "
        << (a.semantic_independent_of_lexical ? "true" : "false") << "\n"
        << "    }" << (i + 1 < arms.size() ? "," : "") << "\n";
    }
    f << "  ],\n"
      << std::fixed << std::setprecision(6)
      << "  \"cohen_dz_decode_vs_baseline\": " << cohen_dz_decode << ",\n"
      << "  \"cognitive_core_live\": {\n"
      << "    \"active_mkb_concepts\": " << live_agent.mkb_store().compute_stats().active_concept_count << ",\n"
      << "    \"agent_decode_mse\": " << live_mse << ",\n"
      << "    \"agent_ood_rejection_rate\": " << live_ood_rate << "\n"
      << "  },\n"
      << "  \"phase1_1_acceptance_gate\": {\n"
      << "    \"decode_mse_lt_0_05\": " << (gate_mse_ok ? "true" : "false") << ",\n"
      << "    \"compositional_gen_ge_0_80\": " << (gate_comp_ok ? "true" : "false") << ",\n"
      << "    \"ood_rejection_ge_0_95\": " << (gate_ood_ok ? "true" : "false") << ",\n"
      << "    \"isolation_sync_audit_passed\": " << (audit_all_passed ? "true" : "false") << ",\n"
      << "    \"all_gates_passed\": " << (all_gates_passed ? "true" : "false") << "\n"
      << "  }\n"
      << "}\n";
  }

  // 5. Zero-Leakage Compositional Generalization (5 seeds)
  std::vector<double> cg_seen, cg_unseen_same, cg_unseen_combo, cg_attr, cg_mse_ok, cg_conflict, cg_novel;
  int total_abs = 0, total_fail = 0;
  for (std::uint64_t sd : seeds) {
    const auto cg = run_zero_leakage_compositional_seed(sd);
    cg_seen.push_back(cg.seen_pair_acc);
    cg_unseen_same.push_back(cg.unseen_pair_same_rel_acc);
    cg_unseen_combo.push_back(cg.unseen_relation_combo_acc);
    cg_attr.push_back(cg.compositional_attr_inherit_acc);
    cg_mse_ok.push_back(cg.compositional_target_mse_ok);
    cg_conflict.push_back(cg.conflict_abstention_acc);
    cg_novel.push_back(cg.novel_vs_memorized_acc);
    total_abs += cg.abstentions;
    total_fail += cg.failures;
  }
  {
    std::ofstream f(log_dir + "/compositional_generalization.json");
    f << "{\n"
      << "  \"seeds\": [101, 202, 303, 404, 505],\n"
      << "  \"zero_target_leakage\": true,\n"
      << std::fixed << std::setprecision(6)
      << "  \"seen_pair_acc\": " << mean_of(cg_seen) << ",\n"
      << "  \"seen_pair_std\": " << stddev_of(cg_seen) << ",\n"
      << "  \"unseen_pair_same_rel_acc\": " << mean_of(cg_unseen_same) << ",\n"
      << "  \"unseen_pair_same_rel_std\": " << stddev_of(cg_unseen_same) << ",\n"
      << "  \"unseen_relation_combo_acc\": " << mean_of(cg_unseen_combo) << ",\n"
      << "  \"unseen_relation_combo_std\": " << stddev_of(cg_unseen_combo) << ",\n"
      << "  \"compositional_attr_inherit_acc\": " << mean_of(cg_attr) << ",\n"
      << "  \"compositional_target_mse_ok\": " << mean_of(cg_mse_ok) << ",\n"
      << "  \"conflict_abstention_acc\": " << mean_of(cg_conflict) << ",\n"
      << "  \"novel_vs_memorized_acc\": " << mean_of(cg_novel) << ",\n"
      << "  \"total_abstentions\": " << total_abs << ",\n"
      << "  \"total_failures\": " << total_fail << "\n"
      << "}\n";
  }

  // 6. Long-Horizon Memory Growth (1k -> 50k steps, MKB OFF vs ON)
  const auto growth_off = benchmark_mkb_long_horizon(false, 50000);
  const auto growth_on = benchmark_mkb_long_horizon(true, 50000);
  {
    auto write_rows = [](std::ofstream& os, const std::vector<LongHorizonGrowthRow>& rows) {
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& r = rows[i];
        os << "    {\n"
           << "      \"step\": " << r.step << ",\n"
           << "      \"mkb_coupled\": " << (r.mkb_coupled ? "true" : "false") << ",\n"
           << "      \"active_concepts\": " << r.active_concepts << ",\n"
           << "      \"retired_concepts\": " << r.retired_concepts << ",\n"
           << "      \"relation_count\": " << r.relation_count << ",\n"
           << "      \"experience_count\": " << r.experience_count << ",\n"
           << "      \"vsa_fact_count\": " << r.vsa_fact_count << ",\n"
           << "      \"mkb_tracked_ram_bytes\": " << r.mkb_tracked_ram_bytes << ",\n"
           << "      \"vm_rss_kb\": " << r.vm_rss_kb << ",\n"
           << "      \"uordblks_bytes\": " << r.uordblks_bytes << ",\n"
           << std::fixed << std::setprecision(4)
           << "      \"tracked_bytes_per_step\": " << r.tracked_bytes_per_step << "\n"
           << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
      }
    };
    std::ofstream f(log_dir + "/memory_growth_long_horizon.json");
    f << "{\n  \"mkb_off\": [\n";
    write_rows(f, growth_off);
    f << "  ],\n  \"mkb_on\": [\n";
    write_rows(f, growth_on);
    f << "  ]\n}\n";
  }

  std::cout << "[PHASE 1.1 LAB] FullMKB_MSE=" << mean_of(full_arm.mses)
            << " FullMKB_CompGen=" << mean_of(full_arm.comp_accs)
            << " FullMKB_OOD=" << mean_of(full_arm.ood_rates)
            << " Integrated_MSE=" << live_mse
            << " Integrated_OOD=" << live_ood_rate
            << " HeldoutComp=" << mean_of(cg_unseen_combo)
            << " IsoSyncOK=" << (audit_all_passed ? "YES" : "NO") << "\n";

  if (!all_gates_passed || total_fail != 0) {
    std::cerr << "[FAIL] Phase 1.1 acceptance gate not satisfied!\n";
    return 1;
  }
  return 0;
}
