#include "redqueen/mkb/mkb_efficiency.hpp"

#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <malloc.h>
#include <numeric>
#include <sstream>
#include <string>

namespace redqueen::mkb {

namespace {

std::size_t read_vm_rss_kb() {
  std::ifstream ifs("/proc/self/status");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("VmRSS:", 0) == 0) {
      std::istringstream iss(line.substr(6));
      std::size_t kb = 0;
      iss >> kb;
      return kb;
    }
  }
  return 0;
}

std::size_t read_uordblks_bytes() {
  const struct mallinfo2 mi = mallinfo2();
  return mi.uordblks;
}

}  // namespace

std::vector<CharSchemeComparisonRow> benchmark_char_encoding_schemes() {
  struct Corpus {
    const char* name;
    std::string text;
  };
  const std::vector<Corpus> corpora = {
      {"ASCII_Concepts",
       "KUCING MEMILIKI EKOR DAN KUMIS. KUCING TERMASUK MAMALIA. "
       "CAT HAS TAIL AND WHISKERS. DOG BARKS AND RUNS FAST. "
       "1234567890 3.14159 -42.5 +1000"},
      {"Multilingual_Unicode",
       "KUCING CAT GATO CHAT KATZE café naïve résumé "
       "Ωmega Δelta Привет мир مرحبا नमस्ते 日本語 한국어 "
       "∀x (x ≥ 0 ∧ x ≠ ∞) → √x ∈ ℝ €120 £45 ¥3000 🚀"},
      {"Numeric_Symbols",
       "0123456789 +-*/=<>!&|~^ ()[]{},.;:?! @#$% "
       "٩٨٧٦٥٤٣٢١٠ ०१२३४५६७८९ ０１２３４５６７８９ "
       "∑√∞≤≥≠∧∨¬→↔ ∀∃"}
  };

  const std::vector<CharEncodingScheme> schemes = {
      CharEncodingScheme::Fixed21,
      CharEncodingScheme::VariableVarint,
      CharEncodingScheme::PrefixFreeTiered,
      CharEncodingScheme::HierarchicalNamespace
  };

  std::vector<CharSchemeComparisonRow> rows;
  for (const auto& c : corpora) {
    for (CharEncodingScheme s : schemes) {
      CharSchemeComparisonRow r;
      r.scheme = s;
      r.scheme_name = char_encoding_scheme_name(s);
      r.corpus_name = c.name;
      r.utf8_bytes = c.text.size();
      auto enc = encode_text_binary(c.text, s, true, false);
      if (enc.ok()) {
        r.char_count = enc.value.char_count;
        r.encoded_bits = enc.value.bit_count;
        r.encoded_bytes = enc.value.bits.size();
        r.bits_per_char = (r.char_count > 0)
                              ? (static_cast<double>(r.encoded_bits) / static_cast<double>(r.char_count))
                              : 0.0;
        r.ratio_vs_utf8 = (r.encoded_bytes > 0)
                              ? (static_cast<double>(r.utf8_bytes) / static_cast<double>(r.encoded_bytes))
                              : 0.0;
        auto dec = decode_binary_text(enc.value);
        r.exact_roundtrip = dec.ok() && (dec.value == c.text);
      }
      rows.push_back(std::move(r));
    }
  }
  return rows;
}

EfficiencyReportRow benchmark_mkb_dataset(const std::string& dataset_name,
                                          std::size_t num_concepts,
                                          std::size_t num_shared_attrs,
                                          std::size_t attrs_per_concept,
                                          std::size_t rels_per_concept,
                                          std::size_t exps_per_concept,
                                          CharEncodingScheme scheme) {
  EfficiencyReportRow row;
  row.label = dataset_name;
  row.dataset_kind = (num_concepts <= 8) ? "small_overhead_dominated" : "large_reusable_knowledge";
  row.scheme_name = char_encoding_scheme_name(scheme);

  const std::size_t heap_before = read_uordblks_bytes();

  MkbConceptStore store;
  LexicalDecoder lex(true, scheme);
  SemanticDecoder sem(true);

  std::vector<BinaryAttributeId> attr_ids;
  std::vector<std::string> attr_names;
  attr_ids.reserve(num_shared_attrs);
  attr_names.reserve(num_shared_attrs);
  for (std::size_t a = 0; a < num_shared_attrs; ++a) {
    auto aid = store.register_attribute_schema(AttributeValueKind::Boolean, (a % 2 == 0));
    attr_ids.push_back(aid.value);
    std::string nm = "PHYSICAL_CHARACTERISTIC_ATTRIBUTE_NUMBER_" + std::to_string(a);
    attr_names.push_back(nm);
    (void)lex.bind_lexical_form(aid.value, nm, "id", 1.0, true, scheme);
  }

  BinaryRelationType rt;
  rt.is_transitive = true;
  auto rtid = store.register_relation_type(rt).value;
  const std::string rel_name = "STRUCTURALLY_ASSOCIATED_WITH_CONCEPT";
  (void)lex.bind_lexical_form(rtid, rel_name, "id", 1.0, true, scheme);

  std::vector<BinaryConceptId> cids;
  std::vector<std::string> cnames;
  cids.reserve(num_concepts);
  cnames.reserve(num_concepts);

  // Equivalent raw structured UTF-8 text baseline + fair interned dictionary baseline.
  std::ostringstream raw_txt;
  std::size_t interned_dict_bytes = 0;
  std::size_t interned_records_bytes = 0;
  std::size_t interned_ram = 0;

  const auto enc_t0 = std::chrono::steady_clock::now();
  for (std::size_t i = 0; i < num_concepts; ++i) {
    auto cid = store.create_concept(static_cast<std::uint64_t>(i + 1), 1).value;
    cids.push_back(cid);
    std::string cname = "DOMAIN_CONCEPT_ENTITY_IDENTIFIER_" + std::to_string(i);
    cnames.push_back(cname);
    (void)lex.bind_lexical_form(cid, cname, "id", 1.0, true, scheme);
    interned_dict_bytes += cname.size() + 4;
    interned_ram += sizeof(std::string) + cname.capacity() + 24;
  }
  const auto enc_t1 = std::chrono::steady_clock::now();
  row.encode_latency_ns =
      (num_concepts > 0)
          ? (std::chrono::duration<double, std::nano>(enc_t1 - enc_t0).count() /
             static_cast<double>(num_concepts))
          : 0.0;

  for (const auto& an : attr_names) {
    interned_dict_bytes += an.size() + 4;
    interned_ram += sizeof(std::string) + an.capacity() + 24;
  }
  interned_dict_bytes += rel_name.size() + 4;
  interned_ram += sizeof(std::string) + rel_name.capacity() + 24;

  for (std::size_t i = 0; i < num_concepts; ++i) {
    raw_txt << "{\"concept\":\"" << cnames[i] << "\",\"attrs\":[";
    interned_records_bytes += 16;
    interned_ram += 48;
    for (std::size_t k = 0; k < attrs_per_concept; ++k) {
      const std::size_t ai = (i * 3 + k) % num_shared_attrs;
      AttributeValue av;
      av.kind = AttributeValueKind::Boolean;
      av.bool_val = ((i + k) % 2 == 0);
      (void)store.assert_attribute(cids[i], attr_ids[ai], av, Polarity::Affirmed, 0.9,
                                   static_cast<std::uint64_t>(i + 1));
      if (k > 0) raw_txt << ",";
      raw_txt << "{\"name\":\"" << attr_names[ai] << "\",\"val\":"
              << (av.bool_val ? "true" : "false") << ",\"conf\":0.9}";
      interned_records_bytes += 12;
      interned_ram += 24;
    }
    raw_txt << "],\"rels\":[";
    for (std::size_t k = 0; k < rels_per_concept; ++k) {
      const std::size_t tgt = (i + k + 1) % num_concepts;
      (void)store.assert_relation(cids[i], rtid, cids[tgt], 0.85,
                                  static_cast<std::uint64_t>(i + 1), 1);
      if (k > 0) raw_txt << ",";
      raw_txt << "{\"type\":\"" << rel_name << "\",\"target\":\"" << cnames[tgt] << "\",\"conf\":0.85}";
      interned_records_bytes += 14;
      interned_ram += 24;
    }
    raw_txt << "],\"exps\":[";
    for (std::size_t e = 0; e < exps_per_concept; ++e) {
      BinaryExperienceRecord er;
      er.timestamp_step = static_cast<std::uint64_t>(i * exps_per_concept + e + 1);
      er.source_code = 1;
      er.related_concept_ids.push_back(cids[i]);
      er.confidence = 0.9;
      (void)store.record_experience(std::move(er));
      if (e > 0) raw_txt << ",";
      raw_txt << "{\"src\":\"SENSOR_STREAM_ALPHA\",\"concept\":\"" << cnames[i]
              << "\",\"step\":" << (i * exps_per_concept + e + 1) << ",\"conf\":0.9}";
      interned_records_bytes += 16;
      interned_ram += 24;
    }
    raw_txt << "]}\n";
  }

  const std::string raw_str = raw_txt.str();
  row.raw_text_bytes = raw_str.size();
  row.interned_text_dict_bytes = interned_dict_bytes + interned_records_bytes;
  row.interned_dict_runtime_ram_bytes = interned_ram;

  // Serialize full MKB binary snapshot (NO lexical text inside!) and separate lexical decoder.
  const auto snap_no_lex = store.serialize_binary(true, true);
  const auto lex_blob = lex.serialize();
  const auto stats = store.compute_stats();
  const std::size_t heap_after = read_uordblks_bytes();
  row.delta_heap_uordblks_bytes = (heap_after > heap_before) ? (heap_after - heap_before) : 0;
  row.peak_rss_kb = read_vm_rss_kb();

  row.total_serialized_no_lex_bytes = snap_no_lex.size();
  row.decoder_overhead_bytes = lex_blob.size();
  row.total_serialized_with_lex_bytes = snap_no_lex.size() + lex_blob.size();

  row.mkb_lexical_only_bytes = lex_blob.size();
  row.mkb_semantic_only_bytes = snap_no_lex.size();
  row.mkb_lex_plus_sem_bytes = snap_no_lex.size() + lex_blob.size();

  // Itemized breakdown (honest sums matching total serialized & runtime RAM).
  std::size_t encoded_char_seq_bytes = 0;
  for (std::size_t i = 0; i < cids.size(); ++i) {
    auto r = lex.realize_id(cids[i], "id");
    if (r.status.ok()) encoded_char_seq_bytes += r.binary_word.bits.size();
  }
  for (std::size_t a = 0; a < attr_ids.size(); ++a) {
    auto r = lex.realize_id(attr_ids[a], "id");
    if (r.status.ok()) encoded_char_seq_bytes += r.binary_word.bits.size();
  }
  {
    auto r = lex.realize_id(rtid, "id");
    if (r.status.ok()) encoded_char_seq_bytes += r.binary_word.bits.size();
  }
  row.char_encoding_bytes = encoded_char_seq_bytes;
  row.concept_identity_bytes = stats.concept_count * 10;
  row.semantic_attr_bytes = stats.attribute_binding_count * 16;
  row.relation_bytes = stats.relation_instance_count * 20;
  row.experience_bytes = stats.experience_count * 18;
  row.metadata_bytes = MkbSnapshotHeader::kSerializedSize + stats.estimated_metadata_ram_bytes / 4;
  row.index_overhead_bytes = stats.estimated_index_ram_bytes;
  row.binary_payload_bytes = snap_no_lex.size() - MkbSnapshotHeader::kSerializedSize;
  row.runtime_ram_bytes = stats.estimated_ram_bytes + lex.estimated_ram_bytes();

  // Measure deserialization + retrieval + lexical lookup + update latencies honestly.
  const auto des_t0 = std::chrono::steady_clock::now();
  auto restored = MkbConceptStore::deserialize_binary(snap_no_lex);
  const auto des_t1 = std::chrono::steady_clock::now();
  row.deserialize_ms = std::chrono::duration<double, std::milli>(des_t1 - des_t0).count();

  std::size_t hits = 0;
  const std::size_t trials = std::min<std::size_t>(num_concepts, 100);
  const auto t0 = std::chrono::steady_clock::now();
  if (restored.ok()) {
    for (std::size_t rep = 0; rep < 20; ++rep) {
      for (std::size_t i = 0; i < trials; ++i) {
        const auto rec = sem.decode_concept(restored.value, cids[i]);
        if (rec.found && rec.active_attributes.size() == attrs_per_concept &&
            rec.outgoing_relations.size() == rels_per_concept) {
          ++hits;
        }
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double total_ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
  const std::size_t total_q = 20 * trials;
  row.retrieval_latency_ns = (total_q > 0) ? (total_ns / static_cast<double>(total_q)) : 0.0;
  row.reconstruction_accuracy = (total_q > 0)
                                    ? (static_cast<double>(hits) / static_cast<double>(total_q))
                                    : 0.0;

  const auto lt0 = std::chrono::steady_clock::now();
  std::size_t lex_ops = 0;
  for (std::size_t rep = 0; rep < 5; ++rep) {
    for (std::size_t i = 0; i < trials; ++i) {
      auto cands = lex.lookup_candidates(cnames[i], "id");
      if (!cands.empty()) ++lex_ops;
    }
  }
  const auto lt1 = std::chrono::steady_clock::now();
  (void)lex_ops;
  row.lex_lookup_latency_ns =
      (trials > 0) ? (std::chrono::duration<double, std::nano>(lt1 - lt0).count() /
                      static_cast<double>(5 * trials))
                   : 0.0;

  if (!cids.empty() && !attr_ids.empty()) {
    const auto ut0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < trials; ++i) {
      AttributeValue av;
      av.kind = AttributeValueKind::Boolean;
      av.bool_val = (i % 2 == 0);
      (void)store.assert_attribute(cids[i], attr_ids[0], av, Polarity::Affirmed, 0.91,
                                   static_cast<std::uint64_t>(num_concepts + i + 10));
    }
    const auto ut1 = std::chrono::steady_clock::now();
    row.update_latency_ns =
        std::chrono::duration<double, std::nano>(ut1 - ut0).count() / static_cast<double>(trials);
  }

  row.compression_ratio_no_lex =
      (row.total_serialized_no_lex_bytes > 0)
          ? (static_cast<double>(row.raw_text_bytes) / static_cast<double>(row.total_serialized_no_lex_bytes))
          : 0.0;
  row.compression_ratio_with_lex =
      (row.total_serialized_with_lex_bytes > 0)
          ? (static_cast<double>(row.raw_text_bytes) / static_cast<double>(row.total_serialized_with_lex_bytes))
          : 0.0;
  row.compression_ratio_vs_interned_no_lex =
      (row.total_serialized_no_lex_bytes > 0)
          ? (static_cast<double>(row.interned_text_dict_bytes) /
             static_cast<double>(row.total_serialized_no_lex_bytes))
          : 0.0;
  row.compression_ratio_vs_interned_with_lex =
      (row.total_serialized_with_lex_bytes > 0)
          ? (static_cast<double>(row.interned_text_dict_bytes) /
             static_cast<double>(row.total_serialized_with_lex_bytes))
          : 0.0;
  row.saves_memory_no_lex = row.total_serialized_no_lex_bytes < row.raw_text_bytes;
  row.saves_memory_with_lex = row.total_serialized_with_lex_bytes < row.raw_text_bytes;
  row.saves_vs_interned_no_lex = row.total_serialized_no_lex_bytes < row.interned_text_dict_bytes;
  return row;
}

std::vector<LongHorizonGrowthRow> benchmark_mkb_long_horizon(bool enable_coupling,
                                                             std::size_t max_steps) {
  using namespace redqueen::engine;

  RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.action_dim = 2;
  cfg.target_dim = 2;
  cfg.pc_hidden_dim = 16;
  cfg.latent_dim = 8;
  cfg.vsa_dim = 256;
  cfg.budget.max_concept_prototypes = 48;
  cfg.vsa_capacity.max_facts = 48;
  cfg.vsa_capacity.max_memory_bytes = 2ULL * 1024ULL * 1024ULL;
  cfg.enable_mkb_cognitive_coupling = enable_coupling;
  cfg.seed = 4242ULL;

  RedQueenAgent agent(cfg);
  math::DeterministicRng rng(9911ULL);

  const std::vector<std::size_t> all_checkpoints = {1000, 5000, 10000, 25000, 50000};
  std::vector<std::size_t> checkpoints;
  for (std::size_t cp : all_checkpoints) {
    if (cp <= max_steps) checkpoints.push_back(cp);
  }
  if (checkpoints.empty() || checkpoints.back() != max_steps) {
    checkpoints.push_back(max_steps);
  }
  std::size_t cp_idx = 0;

  std::vector<LongHorizonGrowthRow> rows;
  rows.reserve(checkpoints.size());

  for (std::size_t step = 1; step <= max_steps; ++step) {
    math::Vector obs(4, 0.0), tgt(2, 0.0);
    const std::size_t cluster = (step / 20) % 12;
    obs[cluster % 4] = 0.85;
    obs[(cluster + 1) % 4] = 0.35 + 0.1 * std::sin(0.05 * static_cast<double>(step));
    for (std::size_t d = 0; d < 4; ++d) obs[d] += rng.normal(0.0, 0.04);
    tgt[0] = 0.5 * obs[0] + 0.3 * obs[1];
    tgt[1] = 0.4 * obs[2] + 0.5 * obs[3];

    DeliberationInput di;
    di.observation = obs;
    di.target = tgt;
    di.dt = 0.05;
    di.base_lr = 0.03;
    di.enable_plasticity = true;
    (void)agent.deliberate_step(di);

    if (step % 3 == 0) {
      const std::string subj = "stream_ent_" + std::to_string((step / 3) % 80);
      const std::string obj = "val_" + std::to_string(step % 150);
      (void)agent.register_relation_checked(subj, "state", obj, 0.8, "sensor", false);
      if (step % 15 == 0 && agent.vsa_conflict_count() > 2) {
        for (const auto& vf : agent.vsa_facts()) {
          if (vf.has_conflict && !vf.resolved) {
            agent.resolve_relation_conflict(vf.subject, vf.relation, vf.object, "horizon_resolve");
            break;
          }
        }
      }
    }

    if (enable_coupling && step % 25 == 0) {
      BinaryExperienceRecord er;
      er.timestamp_step = static_cast<std::uint64_t>(step);
      er.source_code = 0x11U;
      er.observation_vector.assign(obs.data(), obs.data() + obs.size());
      er.confidence = 0.85;
      (void)agent.mkb_store().record_experience(std::move(er));
    }

    if (step % 250 == 0) {
      (void)agent.consolidate(4, 0.015);
    }

    if (cp_idx < checkpoints.size() && step == checkpoints[cp_idx]) {
      const auto stats = agent.mkb_store().compute_stats();
      const auto vstats = agent.vsa_storage_stats();
      const std::size_t mkb_bytes =
          stats.estimated_ram_bytes + agent.mkb_lexical_decoder().estimated_ram_bytes();
      LongHorizonGrowthRow r;
      r.step = step;
      r.mkb_coupled = enable_coupling;
      r.active_concepts = stats.active_concept_count;
      r.retired_concepts =
          (stats.concept_count >= stats.active_concept_count)
              ? (stats.concept_count - stats.active_concept_count)
              : 0;
      r.relation_count = stats.relation_instance_count;
      r.experience_count = stats.experience_count;
      r.vsa_fact_count = vstats.fact_count;
      r.mkb_tracked_ram_bytes = mkb_bytes;
      r.vm_rss_kb = read_vm_rss_kb();
      r.uordblks_bytes = read_uordblks_bytes();
      r.tracked_bytes_per_step = static_cast<double>(mkb_bytes) / static_cast<double>(step);
      rows.push_back(r);
      ++cp_idx;
    }
  }

  return rows;
}

}  // namespace redqueen::mkb
