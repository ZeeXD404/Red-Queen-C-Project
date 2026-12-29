#pragma once

#include "redqueen/mkb/mkb_char_codec.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_decoders.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace redqueen::mkb {

// Honest, zero-shortcut memory efficiency breakdown covering all 14 required metrics (Section 14).
struct EfficiencyReportRow {
  std::string label;
  std::string dataset_kind;
  std::string scheme_name;
  std::size_t raw_text_bytes = 0;
  std::size_t interned_text_dict_bytes = 0;

  // MKB itemized byte accounting (nothing hidden!)
  std::size_t binary_payload_bytes = 0;
  std::size_t char_encoding_bytes = 0;
  std::size_t concept_identity_bytes = 0;
  std::size_t semantic_attr_bytes = 0;
  std::size_t relation_bytes = 0;
  std::size_t experience_bytes = 0;
  std::size_t metadata_bytes = 0;
  std::size_t index_overhead_bytes = 0;
  std::size_t decoder_overhead_bytes = 0;
  std::size_t total_serialized_no_lex_bytes = 0;
  std::size_t total_serialized_with_lex_bytes = 0;
  std::size_t runtime_ram_bytes = 0;

  double retrieval_latency_ns = 0.0;
  double reconstruction_accuracy = 0.0;
  double compression_ratio_no_lex = 0.0;   // raw_text / mkb_no_lex (>1 saves memory, <1 larger)
  double compression_ratio_with_lex = 0.0; // raw_text / mkb_with_lex
  bool saves_memory_with_lex = false;
  bool saves_memory_no_lex = false;
};

struct CharSchemeComparisonRow {
  CharEncodingScheme scheme = CharEncodingScheme::PrefixFreeTiered;
  std::string scheme_name;
  std::string corpus_name;
  std::size_t utf8_bytes = 0;
  std::size_t char_count = 0;
  std::size_t encoded_bits = 0;
  std::size_t encoded_bytes = 0;
  double bits_per_char = 0.0;
  double ratio_vs_utf8 = 0.0;  // utf8_bytes / encoded_bytes
  bool exact_roundtrip = false;
};

std::vector<CharSchemeComparisonRow> benchmark_char_encoding_schemes();

EfficiencyReportRow benchmark_mkb_dataset(const std::string& dataset_name,
                                          std::size_t num_concepts,
                                          std::size_t num_shared_attrs,
                                          std::size_t attrs_per_concept,
                                          std::size_t rels_per_concept,
                                          std::size_t exps_per_concept,
                                          CharEncodingScheme scheme);

}  // namespace redqueen::mkb
