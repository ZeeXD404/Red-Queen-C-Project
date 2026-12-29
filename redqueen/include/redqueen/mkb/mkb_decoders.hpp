#pragma once

#include "redqueen/mkb/mkb_char_codec.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace redqueen::mkb {

// --- Strictly Separated Semantic Decoder (ZERO lexical/text table access!) ---

struct SemanticIdentityView {
  bool found = false;
  BinaryConceptId concept_id = kInvalidMkbId;
  BinaryConceptId canonical_id = kInvalidMkbId;
  std::string binary_identity_bits;
  std::uint16_t schema_version = kMkbSchemaVersion;
  std::uint64_t version = 0;
  ConceptLifecycle lifecycle = ConceptLifecycle::Active;
  bool has_prototype_link = false;
  std::size_t prototype_id = 0;
  std::uint64_t vsa_symbol_hash = 0;
  std::vector<std::uint64_t> dam_record_ids;
  bool is_composed = false;
  std::vector<BinaryConceptId> composition_components;
  BinaryRelationTypeId composition_relation_type = kInvalidMkbId;
};

struct SemanticFeatureState {
  bool found = false;
  BinaryConceptId concept_id = kInvalidMkbId;
  std::vector<double> expected_obs;
  std::vector<double> expected_latent;
  std::vector<double> expected_target;
  double radius = 0.35;
  double epistemic_uncertainty = 1.0;
  EpistemicState epistemic_state = EpistemicState::Unknown;
};

struct SemanticAttributeView {
  BinaryAttributeId attr_id = kInvalidMkbId;
  AttributeValue value;
  Polarity polarity = Polarity::Affirmed;
  AttributeEssentiality essentiality = AttributeEssentiality::Unverified;
  double confidence = 0.0;
  double uncertainty = 1.0;
  std::uint32_t support_count = 0;
  std::uint32_t contradiction_count = 0;
  std::uint64_t version = 0;
  bool active = false;
  bool has_conflict = false;
  std::vector<BinaryExperienceId> experience_ids;
};

struct SemanticRelationPath {
  std::vector<BinaryConceptId> nodes;
  std::vector<BinaryRelationId> relation_ids;
  std::vector<BinaryRelationTypeId> relation_types;
  double cumulative_confidence = 1.0;
  bool has_conflict = false;
  bool reached_target = false;
};

struct SemanticEvidenceView {
  std::size_t total_experience_count = 0;
  std::size_t total_support_count = 0;
  std::size_t total_contradiction_count = 0;
  std::size_t unresolved_attribute_conflicts = 0;
  std::size_t unresolved_relation_conflicts = 0;
  std::vector<BinaryExperienceId> experience_ids;
  std::vector<std::uint32_t> source_codes;
};

struct SemanticReconstruction {
  bool found = false;
  bool enabled = true;
  SemanticIdentityView identity;
  SemanticFeatureState features;
  std::vector<SemanticAttributeView> active_attributes;
  std::vector<SemanticAttributeView> historical_attributes;
  std::vector<BinaryRelationRecord> outgoing_relations;
  std::vector<BinaryRelationRecord> incoming_relations;
  SemanticEvidenceView evidence;
  EpistemicState epistemic_state = EpistemicState::Unknown;
  double epistemic_uncertainty = 1.0;
  bool has_unknown_gaps = false;
  bool has_conflicts = false;
};

// Reconstructs full identity, numeric predictions, attributes, directed relations,
// multi-hop reasoning paths, evidence, and uncertainty strictly from binary MKB structures.
class SemanticDecoder {
 public:
  explicit SemanticDecoder(bool enabled = true) noexcept : enabled_(enabled) {}
  void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
  bool is_enabled() const noexcept { return enabled_; }

  SemanticIdentityView decode_identity(const MkbConceptStore& store, BinaryConceptId cid) const;
  SemanticFeatureState decode_concept_features(const MkbConceptStore& store, BinaryConceptId cid) const;
  SemanticReconstruction decode_concept(const MkbConceptStore& store, BinaryConceptId cid) const;

  // Directed multi-hop traversal purely in binary concept/relation ID space (no text labels!).
  // Enforces directionality (A->R->B != B->R->A), cycle rejection, transitivity, and conflict checks.
  std::vector<SemanticRelationPath> reason_multi_hop(
      const MkbConceptStore& store,
      BinaryConceptId start_concept,
      BinaryConceptId target_concept,
      std::size_t max_depth = 4,
      std::size_t max_paths = 8,
      BinaryRelationTypeId required_rel_type = kInvalidMkbId) const;

  // Pure binary attribute reasoning: checks whether a concept satisfies (attr_id, polarity, optional value).
  enum class QueryVerdict : std::uint8_t {
    Supported = 0,
    Refuted = 1,
    Contradictory = 2,
    Unknown = 3
  };
  QueryVerdict evaluate_attribute_query(const MkbConceptStore& store,
                                        BinaryConceptId cid,
                                        BinaryAttributeId aid,
                                        const AttributeValue* expected_val_opt = nullptr,
                                        double* out_confidence = nullptr) const;

 private:
  bool enabled_ = true;
};

// --- Strictly Separated Lexical Decoder (maps binary character codes <-> text <-> MKB IDs) ---

struct LexicalFormEntry {
  BinaryWordId word_id = kInvalidMkbId;
  BinaryTextSequence binary_word;      // Encoded strictly via CharacterRegistry schemes
  std::vector<std::uint32_t> char_ids;
  std::string lang_tag = "und";        // e.g. "id", "en", "es", "und"
  std::uint8_t target_ns = static_cast<std::uint8_t>(MkbIdNamespace::Concept);
  std::uint64_t target_id = kInvalidMkbId;
  double equivalence_confidence = 1.0; // Explicit evidence-backed synonym confidence
  bool is_preferred = false;
};

struct LexicalSelectionResult {
  MkbStatus status;
  std::string text;
  std::string lang_tag;
  BinaryWordId word_id = kInvalidMkbId;
  BinaryTextSequence binary_word;
  double equivalence_confidence = 0.0;
};

// Holds ALL lexical surface mappings completely OUTSIDE MkbConceptStore.
// Deleting or disabling LexicalDecoder leaves SemanticDecoder 100% functional!
class LexicalDecoder {
 public:
  explicit LexicalDecoder(bool enabled = true,
                          CharEncodingScheme default_scheme = CharEncodingScheme::PrefixFreeTiered);

  void set_enabled(bool enabled) noexcept { enabled_ = enabled; }
  bool is_enabled() const noexcept { return enabled_; }
  CharEncodingScheme default_scheme() const noexcept { return default_scheme_; }
  void set_default_scheme(CharEncodingScheme s) noexcept { default_scheme_ = s; }

  // Binds a lexical word/phrase (e.g. "KUCING", "CAT", "GATO") to a binary concept/attribute/relation ID.
  // Never auto-merges distinct concepts just because words look similar!
  MkbResult<BinaryWordId> bind_lexical_form(std::uint64_t target_id,
                                            std::string_view utf8_text,
                                            std::string_view lang_tag = "und",
                                            double equivalence_confidence = 1.0,
                                            bool preferred = false,
                                            CharEncodingScheme scheme = CharEncodingScheme::PrefixFreeTiered);

  // Removes all lexical bindings referencing target_id and compacts storage when needed.
  void unbind_target(std::uint64_t target_id);

  // Encodes raw text into binary character sequence (independent of concepts).
  MkbResult<BinaryTextSequence> encode_text(std::string_view utf8_text,
                                            CharEncodingScheme scheme = CharEncodingScheme::PrefixFreeTiered,
                                            bool normalize_nfc = true,
                                            bool compatibility_fold = false);

  // Decodes binary character sequence back into UTF-8 text.
  MkbResult<std::string> decode_text(const BinaryTextSequence& seq) const;

  // Resolves a binary concept/attribute/relation ID into its preferred lexical form.
  LexicalSelectionResult realize_id(std::uint64_t target_id,
                                    std::string_view preferred_lang = "") const;

  // Resolves a lexical word back to all candidate target IDs linked to it (handles homonyms!).
  std::vector<std::pair<std::uint64_t, double>> lookup_candidates(std::string_view utf8_text,
                                                                  std::string_view lang_tag = "") const;

  // Deterministic compositional realization of a binary relation triple into lexical sentence.
  MkbResult<std::string> realize_relation_triple(const BinaryRelationRecord& rel,
                                                 std::string_view preferred_lang = "") const;

  const CharacterRegistry& char_registry() const noexcept { return char_reg_; }
  CharacterRegistry& char_registry_mut() noexcept { return char_reg_; }
  std::size_t lexical_entry_count() const noexcept { return entries_.size(); }
  std::size_t estimated_ram_bytes() const noexcept;

  std::vector<std::uint8_t> serialize() const;
  static MkbResult<LexicalDecoder> deserialize(const std::vector<std::uint8_t>& blob);

 private:
  void rebuild_indices();

  bool enabled_ = true;
  CharEncodingScheme default_scheme_ = CharEncodingScheme::PrefixFreeTiered;
  std::uint64_t next_word_seq_ = 1;
  CharacterRegistry char_reg_;
  std::vector<LexicalFormEntry> entries_;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> id_to_entries_;
  std::unordered_map<std::uint64_t, std::vector<std::size_t>> word_hash_to_entries_;
};

}  // namespace redqueen::mkb
