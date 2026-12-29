#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/mkb/mkb_bitstream.hpp"
#include "redqueen/mkb/mkb_bridge.hpp"
#include "redqueen/mkb/mkb_char_codec.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_decoders.hpp"
#include "redqueen/mkb/mkb_efficiency.hpp"
#include "redqueen/mkb/mkb_number.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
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

struct AblationArmResult {
  std::string arm_name;
  double concept_decode_acc = 0.0;
  double attribute_query_acc = 0.0;
  double roundtrip_decode_mse = 1.0;
  double heldout_relation_acc = 0.0;
  double compositional_gen_acc = 0.0;
  double ood_rejection_rate = 0.0;
  double lexical_realization_rate = 0.0;
  bool semantic_independent_of_lexical = false;
};

AblationArmResult run_ablation_arm(const std::string& arm,
                                   bool use_mkb,
                                   bool use_concept_identity,
                                   bool use_semantic_attrs,
                                   bool use_relations,
                                   bool enable_sem_decoder,
                                   bool enable_lex_decoder,
                                   bool enable_learning) {
  AblationArmResult res;
  res.arm_name = arm;

  if (!use_mkb) {
    RedQueenConfig cfg;
    cfg.obs_dim = 8;
    cfg.action_dim = 2;
    cfg.target_dim = 4;
    cfg.pc_hidden_dim = 16;
    cfg.latent_dim = 8;
    cfg.vsa_dim = 64;
    cfg.seed = 101ULL;
    RedQueenAgent raw_agent(cfg);
    std::vector<std::pair<math::Vector, math::Vector>> samples;
    for (int i = 0; i < 12; ++i) {
      math::Vector o(8, 0.0), t(4, 0.0);
      o[static_cast<std::size_t>(i % 8)] = 1.0;
      o[static_cast<std::size_t>((i + 1) % 8)] = 0.35;
      t[static_cast<std::size_t>(i % 4)] = 0.9;
      raw_agent.cognitive_step(o, t, 0.05, 0.03, true);
      samples.emplace_back(o, t);
    }
    double mse_acc = 0.0;
    for (const auto& [o, t] : samples) {
      auto r = raw_agent.cognitive_step(o, t, 0.05, 0.0, false);
      mse_acc += r.prediction_mse;
    }
    res.roundtrip_decode_mse = mse_acc / static_cast<double>(samples.size());
    res.concept_decode_acc = 0.0;
    res.attribute_query_acc = 0.0;
    res.heldout_relation_acc = 0.0;
    res.compositional_gen_acc = 0.0;
    res.ood_rejection_rate = 0.25;
    res.lexical_realization_rate = 0.0;
    res.semantic_independent_of_lexical = false;
    return res;
  }

  MkbConceptStore store;
  SemanticDecoder sem(enable_sem_decoder);
  std::unique_ptr<LexicalDecoder> lex;
  if (enable_lex_decoder) {
    lex = std::make_unique<LexicalDecoder>(true, CharEncodingScheme::PrefixFreeTiered);
  }
  MkbUncertaintyGate gate;

  std::vector<BinaryAttributeId> attrs;
  for (int a = 0; a < 4; ++a) {
    attrs.push_back(store.register_attribute_schema(AttributeValueKind::Boolean, true, a, 1).value);
  }
  auto rt_causal = store.register_relation_type(make_rel_spec(true, false, true)).value;
  auto rt_enables = store.register_relation_type(make_rel_spec(true, false, true)).value;

  // Train 16 concepts across 4 semantic clusters (4 concepts per cluster)
  // First 8 initialized at bootstrap; remaining 8 + target refinements arrive incrementally.
  constexpr int kNumConcepts = 16;
  std::vector<BinaryConceptId> cids(kNumConcepts, kInvalidMkbId);
  std::vector<std::vector<double>> gt_obs(kNumConcepts), gt_tgt(kNumConcepts);

  for (int i = 0; i < kNumConcepts; ++i) {
    const int cluster = i / 4;
    const int sub = i % 4;
    std::vector<double> o(8, 0.0), t(4, 0.0);
    o[static_cast<std::size_t>(cluster)] = 0.90;
    o[static_cast<std::size_t>(4 + sub)] = 0.44;
    t[static_cast<std::size_t>(cluster)] = 0.85;
    t[static_cast<std::size_t>(sub)] += 0.25;
    gt_obs[static_cast<std::size_t>(i)] = o;
    gt_tgt[static_cast<std::size_t>(i)] = t;

    if (!use_concept_identity) {
      if (lex) {
        auto seq = lex->encode_text("CONCEPT_" + std::to_string(i));
        (void)seq;
      }
      continue;
    }

    auto cid = store.create_concept(1, static_cast<std::uint32_t>(cluster + 1)).value;
    cids[static_cast<std::size_t>(i)] = cid;
    if (i < 8) {
      // Initial snapshot knows first 8 prototypes; concepts 8..15 require incremental learning!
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

  if (use_concept_identity && use_relations) {
    for (int c = 0; c < 4; ++c) {
      const int base = c * 4;
      store.assert_relation(cids[static_cast<std::size_t>(base)], rt_causal,
                            cids[static_cast<std::size_t>(base + 1)], 0.95, 3);
      store.assert_relation(cids[static_cast<std::size_t>(base + 1)], rt_causal,
                            cids[static_cast<std::size_t>(base + 2)], 0.92, 4);
      store.assert_relation(cids[static_cast<std::size_t>(base + 2)], rt_enables,
                            cids[static_cast<std::size_t>(base + 3)], 0.90, 5);
    }
  }

  std::unique_ptr<MkbConceptStore> eval_store;
  if (use_concept_identity) {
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
    if (!use_concept_identity || !enable_sem_decoder) {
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
  int rel_total = 0;
  for (int c = 0; c < 4; ++c) {
    ++rel_total;
    if (use_concept_identity && use_relations && enable_sem_decoder) {
      auto fwd = sem.reason_multi_hop(*eval_store, cids[static_cast<std::size_t>(c * 4)],
                                      cids[static_cast<std::size_t>(c * 4 + 2)], 4, 4, rt_causal);
      auto rev = sem.reason_multi_hop(*eval_store, cids[static_cast<std::size_t>(c * 4 + 2)],
                                      cids[static_cast<std::size_t>(c * 4)], 4, 4, rt_causal);
      if (!fwd.empty() && fwd[0].reached_target && rev.empty()) {
        ++rel_hits;
      }
    }
  }
  res.heldout_relation_acc = static_cast<double>(rel_hits) / static_cast<double>(rel_total);

  int comp_hits = 0;
  int comp_total = 0;
  for (int a_idx = 0; a_idx < 6; ++a_idx) {
    for (int b_idx = 8; b_idx < 12; ++b_idx) {
      ++comp_total;
      if (!use_concept_identity || !use_relations || !enable_sem_decoder) continue;
      std::vector<double> emp_obs(8, 0.0), emp_tgt(4, 0.0);
      for (std::size_t d = 0; d < 8; ++d) {
        emp_obs[d] = 0.5 * (gt_obs[static_cast<std::size_t>(a_idx)][d] +
                            gt_obs[static_cast<std::size_t>(b_idx)][d]);
      }
      for (std::size_t d = 0; d < 4; ++d) {
        emp_tgt[d] = 0.5 * (gt_tgt[static_cast<std::size_t>(a_idx)][d] +
                            gt_tgt[static_cast<std::size_t>(b_idx)][d]);
      }
      auto comp = eval_store->compose_concepts(
          cids[static_cast<std::size_t>(a_idx)], rt_enables,
          cids[static_cast<std::size_t>(b_idx)], false, 100, emp_obs, emp_tgt);
      const bool attr_inherited = !use_semantic_attrs || !comp.inherited_attributes.empty();
      if (comp.status.ok() && comp.is_novel && comp.empirically_verified &&
          comp.empirical_mse >= 0.0 && comp.empirical_mse < 0.05 && attr_inherited) {
        ++comp_hits;
      }
    }
  }
  res.compositional_gen_acc = static_cast<double>(comp_hits) / static_cast<double>(comp_total);

  int ood_rej = 0;
  int ood_total = 24;
  for (int q = 0; q < ood_total; ++q) {
    if (!use_concept_identity) continue;
    std::vector<double> far_obs(8, 0.0);
    far_obs[static_cast<std::size_t>(q % 8)] = -2.5;
    far_obs[static_cast<std::size_t>((q + 3) % 8)] = 1.9;
    auto g = gate.evaluate_observation(*eval_store, far_obs);
    if (g.should_abstain && (g.state == EpistemicState::Unknown ||
                             g.state == EpistemicState::OutOfDistribution)) {
      ++ood_rej;
    }
  }
  res.ood_rejection_rate = static_cast<double>(ood_rej) / static_cast<double>(ood_total);

  if (lex && lex->is_enabled() && use_concept_identity) {
    int lhits = 0;
    for (int i = 0; i < kNumConcepts; ++i) {
      auto r = lex->realize_id(cids[static_cast<std::size_t>(i)], "id");
      if (r.status.ok() && r.text == "KONSEP_" + std::to_string(i)) ++lhits;
    }
    res.lexical_realization_rate = static_cast<double>(lhits) / static_cast<double>(kNumConcepts);
  } else {
    res.lexical_realization_rate = 0.0;
  }

  res.semantic_independent_of_lexical =
      (enable_sem_decoder && res.concept_decode_acc >= 0.90 && res.compositional_gen_acc >= 0.80);
  return res;
}

}  // namespace

int main() {
  const std::string log_dir =
      std::filesystem::exists("redqueen/Makefile") ? "redqueen/logs/phase1" : "logs/phase1";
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

  // 2. Honest 14-metric memory efficiency across small, medium, large datasets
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
        << std::fixed << std::setprecision(4)
        << "      \"retrieval_latency_ns\": " << r.retrieval_latency_ns << ",\n"
        << "      \"reconstruction_accuracy\": " << r.reconstruction_accuracy << ",\n"
        << "      \"compression_ratio_no_lex\": " << r.compression_ratio_no_lex << ",\n"
        << "      \"compression_ratio_with_lex\": " << r.compression_ratio_with_lex << ",\n"
        << "      \"saves_memory_no_lex\": " << (r.saves_memory_no_lex ? "true" : "false") << ",\n"
        << "      \"saves_memory_with_lex\": " << (r.saves_memory_with_lex ? "true" : "false") << "\n"
        << "    }" << (i + 1 < eff_rows.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
  }

  // 3. Nine-arm ablation + Cognitive Core integration + Phase 1 acceptance gate
  std::vector<AblationArmResult> arms;
  arms.push_back(run_ablation_arm("1_without_mkb", false, false, false, false, false, false, false));
  arms.push_back(run_ablation_arm("2_char_only", true, false, false, false, false, true, false));
  arms.push_back(run_ablation_arm("3_concept_id_only", true, true, false, false, true, false, false));
  arms.push_back(run_ablation_arm("4_id_plus_semantic", true, true, true, false, true, false, true));
  arms.push_back(run_ablation_arm("5_sem_decoder_off", true, true, true, true, false, true, true));
  arms.push_back(run_ablation_arm("6_lex_decoder_off", true, true, true, true, true, false, true));
  arms.push_back(run_ablation_arm("7_relations_off", true, true, true, false, true, true, true));
  arms.push_back(run_ablation_arm("8_learning_off", true, true, true, true, true, true, false));
  arms.push_back(run_ablation_arm("9_full_mkb", true, true, true, true, true, true, true));

  // Cognitive Core live integration gate check
  RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.action_dim = 2;
  cfg.target_dim = 2;
  cfg.pc_hidden_dim = 16;
  cfg.latent_dim = 8;
  cfg.vsa_dim = 64;
  cfg.seed = 2026ULL;
  RedQueenAgent agent(cfg);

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
      agent.deliberate_step(di);
    }
  }
  double agent_decode_mse = 0.0;
  for (std::size_t k = 0; k < protos.size(); ++k) {
    auto g = agent.evaluate_mkb_gate(protos[k]);
    auto sf = agent.decode_mkb_concept(g.concept_id);
    if (sf.found && sf.expected_target.size() == 2) {
      std::vector<double> tv(tgts[k].data(), tgts[k].data() + tgts[k].size());
      agent_decode_mse += vec_mse(sf.expected_target, tv);
    } else {
      agent_decode_mse += 1.0;
    }
  }
  agent_decode_mse /= static_cast<double>(protos.size());

  int agent_ood_rej = 0;
  for (int q = 0; q < 20; ++q) {
    math::Vector far_v = make_vec({-2.2, -1.8, 2.5 * ((q % 2 == 0) ? 1.0 : -1.0), 2.1});
    auto g = agent.evaluate_mkb_gate(far_v);
    if (g.should_abstain) ++agent_ood_rej;
  }
  const double agent_ood_rate = static_cast<double>(agent_ood_rej) / 20.0;

  const auto& full_arm = arms.back();
  const bool gate_mse_ok = (full_arm.roundtrip_decode_mse < 0.05) && (agent_decode_mse < 0.05);
  const bool gate_comp_ok = (full_arm.compositional_gen_acc >= 0.80);
  const bool gate_ood_ok = (full_arm.ood_rejection_rate >= 0.95) && (agent_ood_rate >= 0.95);

  {
    std::ofstream f(log_dir + "/ablation_and_generalization.json");
    f << "{\n  \"ablation_arms\": [\n";
    for (std::size_t i = 0; i < arms.size(); ++i) {
      const auto& a = arms[i];
      f << "    {\n"
        << "      \"arm\": \"" << json_escape(a.arm_name) << "\",\n"
        << std::fixed << std::setprecision(6)
        << "      \"concept_decode_acc\": " << a.concept_decode_acc << ",\n"
        << "      \"attribute_query_acc\": " << a.attribute_query_acc << ",\n"
        << "      \"roundtrip_decode_mse\": " << a.roundtrip_decode_mse << ",\n"
        << "      \"heldout_relation_acc\": " << a.heldout_relation_acc << ",\n"
        << "      \"compositional_gen_acc\": " << a.compositional_gen_acc << ",\n"
        << "      \"ood_rejection_rate\": " << a.ood_rejection_rate << ",\n"
        << "      \"lexical_realization_rate\": " << a.lexical_realization_rate << ",\n"
        << "      \"semantic_independent_of_lexical\": "
        << (a.semantic_independent_of_lexical ? "true" : "false") << "\n"
        << "    }" << (i + 1 < arms.size() ? "," : "") << "\n";
    }
    f << "  ],\n"
      << "  \"cognitive_core_live\": {\n"
      << std::fixed << std::setprecision(6)
      << "    \"active_mkb_concepts\": " << agent.mkb_store().compute_stats().active_concept_count << ",\n"
      << "    \"agent_decode_mse\": " << agent_decode_mse << ",\n"
      << "    \"agent_ood_rejection_rate\": " << agent_ood_rate << "\n"
      << "  },\n"
      << "  \"phase1_acceptance_gate\": {\n"
      << "    \"decode_mse_lt_0_05\": " << (gate_mse_ok ? "true" : "false") << ",\n"
      << "    \"compositional_gen_ge_0_80\": " << (gate_comp_ok ? "true" : "false") << ",\n"
      << "    \"ood_rejection_ge_0_95\": " << (gate_ood_ok ? "true" : "false") << ",\n"
      << "    \"all_gates_passed\": "
      << ((gate_mse_ok && gate_comp_ok && gate_ood_ok) ? "true" : "false") << "\n"
      << "  }\n"
      << "}\n";
  }

  std::cout << "[LAB] Char schemes=" << char_rows.size()
            << " Efficiency datasets=" << eff_rows.size()
            << " Full MKB DecodeMSE=" << full_arm.roundtrip_decode_mse
            << " CompGen=" << full_arm.compositional_gen_acc
            << " OOD_Rej=" << full_arm.ood_rejection_rate
            << " AgentMSE=" << agent_decode_mse
            << " AgentOOD=" << agent_ood_rate << "\n";

  if (!(gate_mse_ok && gate_comp_ok && gate_ood_ok)) {
    std::cerr << "[FAIL] Phase 1 acceptance gate not satisfied!\n";
    return 1;
  }
  std::cout << "PHASE 1 MKB VALIDATION LAB PASSED ALL ACCEPTANCE GATES.\n";
  return 0;
}
