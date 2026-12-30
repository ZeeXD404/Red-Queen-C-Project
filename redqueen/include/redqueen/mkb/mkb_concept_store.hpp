#pragma once

#include "redqueen/math/tensor.hpp"
#include "redqueen/mkb/mkb_bitstream.hpp"
#include "redqueen/mkb/mkb_char_codec.hpp"
#include "redqueen/mkb/mkb_number.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace redqueen::mkb {

// Distinct 4-bit binary namespace tag embedded in the top nibble of every 64-bit MKB identity,
// mathematically guaranteeing zero ID collisions across characters, concepts, attributes,
// relations, experiences, and lexical words even when numeric counters match.
enum class MkbIdNamespace : std::uint8_t {
  Character = 0x1,
  Concept = 0x2,
  Attribute = 0x3,
  RelationType = 0x4,
  RelationInstance = 0x5,
  Experience = 0x6,
  Word = 0x7,
  ConflictGroup = 0x8
};

constexpr std::uint64_t make_tagged_id(MkbIdNamespace ns, std::uint64_t seq) noexcept {
  return (static_cast<std::uint64_t>(ns) << 60) | (seq & 0x0FFFFFFFFFFFFFFFULL);
}

constexpr MkbIdNamespace extract_id_namespace(std::uint64_t id) noexcept {
  return static_cast<MkbIdNamespace>((id >> 60) & 0x0FULL);
}

constexpr std::uint64_t extract_id_sequence(std::uint64_t id) noexcept {
  return id & 0x0FFFFFFFFFFFFFFFULL;
}

using BinaryConceptId = std::uint64_t;
using BinaryAttributeId = std::uint64_t;
using BinaryRelationTypeId = std::uint64_t;
using BinaryRelationId = std::uint64_t;
using BinaryExperienceId = std::uint64_t;
using BinaryWordId = std::uint64_t;

inline constexpr std::uint64_t kInvalidMkbId = 0ULL;

// Renders a compact bit-code string (namespace tag + minimal significant seq bits) for inspection.
std::string format_binary_identity(std::uint64_t tagged_id);

// Unified epistemic status shared across SemanticDecoder, MkbUncertaintyGate, and Cognitive Core.
enum class EpistemicState : std::uint8_t {
  Known = 0,
  Unknown = 1,
  WeakEvidence = 2,
  Ambiguous = 3,
  Contradictory = 4,
  OutOfDistribution = 5,
  InsufficientInfo = 6
};

const char* epistemic_state_name(EpistemicState st) noexcept;

// Phase 1.1.2: Explicit contradiction semantics shared across MKB, HypothesisEngine,
// SkillGate, and Deliberation. Prevents conflating weak dissent, insufficient evidence,
// invalid numeric evidence, and blocking direct/multi-source contradictions.
enum class ContradictionStatus : std::uint8_t {
  None = 0,
  Weak = 1,
  Direct = 2,
  MultiSource = 3,
  Unresolved = 4,
  InsufficientEvidence = 5,
  InvalidEvidence = 6
};

const char* contradiction_status_name(ContradictionStatus st) noexcept;

constexpr bool is_blocking_contradiction(ContradictionStatus st) noexcept {
  return st == ContradictionStatus::Direct ||
         st == ContradictionStatus::MultiSource ||
         st == ContradictionStatus::Unresolved ||
         st == ContradictionStatus::InvalidEvidence;
}

struct ContradictionSummary {
  ContradictionStatus status = ContradictionStatus::None;
  std::size_t conflicting_attributes = 0;
  std::size_t conflicting_relations = 0;
  std::size_t distinct_sources = 0;
  std::size_t unresolved_groups = 0;
  double conflict_severity = 0.0;
  std::vector<std::uint64_t> conflict_group_ids;
  std::vector<BinaryExperienceId> provenance_experience_ids;
};

enum class ConceptLifecycle : std::uint8_t {
  Active = 0,
  Deprecated = 1,
  Merged = 2,
  Archived = 3
};

enum class AttributeEssentiality : std::uint8_t {
  Unverified = 0,
  Essential = 1,
  NonEssential = 2,
  VariableIndividual = 3
};

const char* attribute_essentiality_name(AttributeEssentiality e) noexcept;

enum class AttributeValueKind : std::uint8_t {
  Boolean = 0,
  BinaryNumber = 1,
  ConceptRef = 2,
  NumericVector = 3,
  BinaryTokenSeq = 4,
  PresenceOnly = 5
};

enum class Polarity : std::uint8_t {
  Affirmed = 0,
  Negated = 1
};

enum class RelationDirection : std::uint8_t {
  Forward = 0  // Always explicitly directed: source -> relation_type -> target (never swapped silently)
};

// Binary typed value payload carried inside concept-attribute assertions.
struct AttributeValue {
  AttributeValueKind kind = AttributeValueKind::PresenceOnly;
  bool bool_val = false;
  BinaryNumericValue num_val{};
  BinaryConceptId concept_ref = kInvalidMkbId;
  std::vector<double> vec_val;
  BinaryTextSequence token_seq;  // Optional binary character payload (no raw std::string required)

  bool equals_semantic(const AttributeValue& other, double vec_tol = 1e-6) const noexcept;
  void write_binary(BinaryWriter& w, bool strip_tokens) const;
  static MkbResult<AttributeValue> read_binary(BinaryReader& r);
  std::size_t estimated_ram_bytes() const noexcept;
};

// Unique attribute schema entry (shared across concepts to eliminate storage duplication).
struct BinaryAttributeSchema {
  BinaryAttributeId attr_id = kInvalidMkbId;
  AttributeValueKind expected_kind = AttributeValueKind::PresenceOnly;
  std::uint16_t schema_version = kMkbSchemaVersion;
  std::uint64_t created_step = 0;
  bool default_essential_candidate = false;
  // Optional numeric feature-dimension binding when projecting attributes <-> numeric vectors.
  std::int32_t feature_dim_hint = -1;
};

// Individual versioned assertion binding an attribute to a concept (never silently overwritten).
struct ConceptAttributeBinding {
  BinaryAttributeId attr_id = kInvalidMkbId;
  AttributeValue value;
  Polarity polarity = Polarity::Affirmed;
  AttributeEssentiality essentiality = AttributeEssentiality::Unverified;
  double confidence = 0.5;
  double uncertainty = 0.5;
  std::uint32_t support_count = 1;
  std::uint32_t contradiction_count = 0;
  std::uint64_t version = 1;
  std::uint64_t valid_from_step = 0;
  std::uint64_t superseded_by_version = 0;
  std::uint64_t conflict_group_id = 0;
  bool active = true;
  bool has_conflict = false;
  std::vector<BinaryExperienceId> experience_ids;
};

// Relation composition rule in pure binary ID space: (R1, R2) -> R_composed.
struct BinaryCompositionRule {
  BinaryRelationTypeId second_rel_type = kInvalidMkbId;
  BinaryRelationTypeId composed_rel_type = kInvalidMkbId;
  double confidence_decay = 0.90;
  bool preserves_causal_order = true;
};

// Binary relation type schema (reusable ID, structural logic properties, no hardcoded concept names).
struct BinaryRelationType {
  BinaryRelationTypeId rel_type_id = kInvalidMkbId;
  bool is_transitive = false;
  bool is_symmetric = false;
  bool is_antisymmetric = true;
  bool is_reflexive = false;
  bool is_functional_subject_rel = false;
  BinaryRelationTypeId inverse_rel_type = kInvalidMkbId;
  std::vector<BinaryRelationTypeId> incompatible_rel_types;
  std::vector<BinaryCompositionRule> compositions;
  std::uint16_t schema_version = kMkbSchemaVersion;
};

// Directed, versioned, provenance-tracked binary relation between two concepts.
struct BinaryRelationRecord {
  BinaryRelationId relation_id = kInvalidMkbId;
  BinaryConceptId source_concept_id = kInvalidMkbId;
  BinaryRelationTypeId relation_type_id = kInvalidMkbId;
  BinaryConceptId target_concept_id = kInvalidMkbId;
  RelationDirection direction = RelationDirection::Forward;
  Polarity polarity = Polarity::Affirmed;
  double confidence = 0.5;
  double evidence_weight = 1.0;
  std::uint32_t support_count = 1;
  std::uint32_t contradiction_count = 0;
  std::uint64_t version = 1;
  std::uint64_t created_step = 0;
  std::uint64_t conflict_group_id = 0;
  std::uint8_t provenance_kind = 0;  // 0=direct, 1=experienced, 2=composed, 3=consolidated, 4=transferred, 5=perception
  bool active = true;
  bool has_conflict = false;
  bool resolved = true;
  std::vector<BinaryExperienceId> experience_ids;
};

// Immutable append-only binary experience record.
struct BinaryExperienceRecord {
  BinaryExperienceId experience_id = kInvalidMkbId;
  std::uint64_t sequence_order = 0;
  std::uint64_t timestamp_step = 0;
  std::uint32_t source_code = 0;  // Compact binary source ID (no repeated raw strings)
  std::vector<BinaryConceptId> context_concept_ids;
  std::vector<BinaryConceptId> related_concept_ids;
  std::vector<double> observation_vector;
  std::vector<std::pair<BinaryAttributeId, AttributeValue>> observed_attributes;
  std::vector<std::uint64_t> produced_delta_ids;  // IDs of created/revised concepts, attrs, rels
  double evidence_weight = 1.0;
  double confidence = 1.0;
  std::uint64_t version = 1;
  std::uint8_t provenance_kind = 1;
};

// Unified bidirectional ConceptRecord (Phase 1 P1.1 — bridges MKB binary identity with Cognitive Core).
struct ConceptRecord {
  BinaryConceptId concept_id = kInvalidMkbId;
  std::uint16_t schema_version = kMkbSchemaVersion;
  std::uint64_t version = 1;
  ConceptLifecycle lifecycle = ConceptLifecycle::Active;
  BinaryConceptId merged_into_id = kInvalidMkbId;

  // Core numeric prototype state (for Cognitive Core decoding & similarity)
  std::vector<double> obs_centroid;
  std::vector<double> latent_centroid;
  std::vector<double> expected_target;
  double radius_ema = 0.35;
  double epistemic_uncertainty = 1.0;
  std::uint64_t activation_count = 0;
  std::uint64_t created_step = 0;
  std::uint64_t last_active_step = 0;

  // Bidirectional Cognitive Core anchors (zero reliance on literal text tags!)
  bool has_prototype_link = false;
  std::size_t prototype_id = 0;
  std::uint64_t vsa_symbol_hash = 0;  // Deterministic hash of linked VSA symbol (if any)
  std::vector<std::uint64_t> dam_record_ids;
  std::vector<std::uint64_t> experience_ids;

  // Binary semantic representation: attributes (active + historical version chain)
  std::vector<ConceptAttributeBinding> attributes;

  // Whether this concept was formed through compositional combination
  bool is_composed = false;
  std::vector<BinaryConceptId> composition_components;
  BinaryRelationTypeId composition_relation_type = kInvalidMkbId;

  // Optional domain tag ID (compact binary integer)
  std::uint32_t domain_code = 0;
};

struct CompositionResult {
  MkbStatus status;
  bool is_novel = false;
  bool empirically_verified = false;
  double empirical_mse = -1.0;
  BinaryConceptId composed_concept_id = kInvalidMkbId;
  std::vector<ConceptAttributeBinding> inherited_attributes;
  std::vector<std::pair<BinaryRelationTypeId, BinaryConceptId>> derived_relations;
  std::vector<double> expected_obs_state;
  std::vector<double> expected_target_state;
  double epistemic_uncertainty = 1.0;
  EpistemicState epistemic_state = EpistemicState::InsufficientInfo;
};

struct LearningUpdateSummary {
  bool ok = true;
  MkbError error = MkbError::Ok;
  std::string error_message;
  BinaryExperienceId experience_id = kInvalidMkbId;
  BinaryConceptId concept_id = kInvalidMkbId;
  bool concept_created = false;
  bool concept_updated = false;
  std::size_t attributes_added = 0;
  std::size_t attributes_reinforced = 0;
  std::size_t conflicts_detected = 0;
  std::size_t relations_added = 0;
  std::size_t revisions_created = 0;
  EpistemicState epistemic_state = EpistemicState::InsufficientInfo;
};

struct MkbStoreStats {
  std::size_t concept_count = 0;
  std::size_t active_concept_count = 0;
  std::size_t attribute_schema_count = 0;
  std::size_t attribute_binding_count = 0;
  std::size_t relation_type_count = 0;
  std::size_t relation_instance_count = 0;
  std::size_t experience_count = 0;
  std::size_t conflict_count = 0;
  std::uint64_t collision_count = 0;
  std::size_t estimated_ram_bytes = 0;
  std::size_t estimated_index_ram_bytes = 0;
  std::size_t estimated_metadata_ram_bytes = 0;
};

// Pure binary concept knowledge store (contains ZERO lexical text tables inside!).
class MkbConceptStore {
 public:
  MkbConceptStore();

  // --- Concept Identity Allocation & Lifecycle ---
  MkbResult<BinaryConceptId> create_concept(std::uint64_t step = 0,
                                            std::uint32_t domain_code = 0,
                                            BinaryConceptId optional_fixed_id = kInvalidMkbId);

  MkbResult<BinaryConceptId> create_or_link_prototype(
      std::size_t prototype_id,
      std::uint64_t vsa_symbol_hash,
      const std::vector<double>& obs_centroid,
      const std::vector<double>& latent_centroid,
      const std::vector<double>& expected_target,
      double radius_ema,
      std::uint64_t step,
      std::uint32_t domain_code = 0);

  MkbResult<BinaryConceptId> create_or_link_vsa_symbol(std::uint64_t vsa_symbol_hash,
                                                       std::uint64_t step = 0,
                                                       std::uint32_t domain_code = 0);

  MkbStatus update_prototype_state(BinaryConceptId cid,
                                   const std::vector<double>& obs_centroid,
                                   const std::vector<double>& latent_centroid,
                                   const std::vector<double>& expected_target,
                                   double radius_ema,
                                   std::uint64_t activation_count,
                                   std::uint64_t step);

  MkbStatus link_dam_record(BinaryConceptId cid,
                            std::uint64_t dam_record_id,
                            std::size_t max_links = 16);
  MkbStatus merge_concepts(BinaryConceptId keep_id, BinaryConceptId merge_id,
                           std::uint64_t step, bool require_explicit_equivalence = true);
  MkbStatus deprecate_concept(BinaryConceptId cid, std::uint64_t step);
  std::size_t compact_retired_concepts(std::size_t keep_max_retired = 0,
                                       std::vector<BinaryConceptId>* out_removed_ids = nullptr);
  bool remove_relation_triple(BinaryConceptId src,
                              BinaryRelationTypeId rtid,
                              BinaryConceptId tgt,
                              std::uint8_t provenance_kind = 0,
                              bool allow_evict_unresolved = false);
  BinaryConceptId erase_orphaned_vsa_concept(std::uint64_t vsa_symbol_hash);
  std::size_t cap_relations_by_type(BinaryRelationTypeId rtid, std::size_t max_edges);
  std::size_t compact_experiences(std::size_t max_experiences);
  BinaryConceptId resolve_canonical_id(BinaryConceptId cid) const noexcept;

  const ConceptRecord* find_concept(BinaryConceptId cid) const noexcept;
  ConceptRecord* find_concept_mut(BinaryConceptId cid) noexcept;
  const ConceptRecord* find_by_prototype(std::size_t prototype_id) const noexcept;
  const ConceptRecord* find_by_vsa_hash(std::uint64_t vsa_symbol_hash) const noexcept;
  std::vector<BinaryConceptId> all_concept_ids(bool active_only = true) const;

  // --- Binary Attribute Schema & Versioned Assertions ---
  MkbResult<BinaryAttributeId> register_attribute_schema(
      AttributeValueKind kind = AttributeValueKind::PresenceOnly,
      bool default_essential_candidate = false,
      std::int32_t feature_dim_hint = -1,
      std::uint64_t step = 0,
      BinaryAttributeId optional_fixed_id = kInvalidMkbId);

  const BinaryAttributeSchema* find_attribute_schema(BinaryAttributeId aid) const noexcept;

  // Adds or updates an attribute binding while preserving full history and detecting conflicts.
  MkbStatus assert_attribute(BinaryConceptId cid,
                             BinaryAttributeId aid,
                             AttributeValue value,
                             Polarity polarity,
                             double confidence,
                             std::uint64_t step,
                             BinaryExperienceId exp_id = kInvalidMkbId,
                             bool* out_conflict_triggered = nullptr,
                             bool* out_reinforced = nullptr);

  // Resolves an unresolved attribute conflict by promoting chosen version without deleting others.
  MkbStatus resolve_attribute_conflict(BinaryConceptId cid,
                                       BinaryAttributeId aid,
                                       std::uint64_t selected_version,
                                       std::uint64_t step);

  // Recomputes essentiality classification from accumulated support/contradiction evidence.
  void refresh_attribute_essentiality(BinaryConceptId cid, BinaryAttributeId aid);

  // --- Binary Relation Types & Directed Assertions ---
  MkbResult<BinaryRelationTypeId> register_relation_type(
      const BinaryRelationType& spec,
      BinaryRelationTypeId optional_fixed_id = kInvalidMkbId);

  const BinaryRelationType* find_relation_type(BinaryRelationTypeId rtid) const noexcept;

  MkbResult<BinaryRelationId> assert_relation(BinaryConceptId src,
                                              BinaryRelationTypeId rtid,
                                              BinaryConceptId tgt,
                                              double confidence,
                                              std::uint64_t step,
                                              std::uint8_t provenance_kind = 0,
                                              Polarity polarity = Polarity::Affirmed,
                                              BinaryExperienceId exp_id = kInvalidMkbId,
                                              bool* out_conflict = nullptr);

  MkbStatus resolve_relation_conflict(BinaryRelationId chosen_rel_id, std::uint64_t step);
  MkbStatus resolve_functional_relation_conflict(BinaryConceptId src,
                                                   BinaryRelationTypeId rtid,
                                                   BinaryConceptId chosen_tgt,
                                                   std::uint64_t step);

  const BinaryRelationRecord* find_relation(BinaryRelationId rid) const noexcept;
  std::vector<const BinaryRelationRecord*> outgoing_relations(BinaryConceptId src,
                                                              bool active_only = true) const;
  std::vector<const BinaryRelationRecord*> incoming_relations(BinaryConceptId tgt,
                                                              bool active_only = true) const;
  std::vector<BinaryConceptId> find_concepts_with_attribute(BinaryAttributeId aid,
                                                            bool affirmed_only = true) const;

  // --- Immutable Append-Only Experience Log ---
  MkbResult<BinaryExperienceId> record_experience(BinaryExperienceRecord exp);
  const BinaryExperienceRecord* find_experience(BinaryExperienceId eid) const noexcept;
  const std::vector<BinaryExperienceRecord>& experiences() const noexcept { return experiences_; }

  // --- High-level Learning, Revision & Compositional Formation ---
  LearningUpdateSummary ingest_experience(
      std::uint32_t source_code,
      std::uint64_t step,
      BinaryConceptId target_concept_or_zero,
      const std::vector<double>& obs_vec,
      const std::vector<double>& target_vec,
      const std::vector<std::pair<BinaryAttributeId, std::pair<AttributeValue, Polarity>>>& attrs,
      const std::vector<std::tuple<BinaryRelationTypeId, BinaryConceptId, Polarity>>& rels,
      double evidence_weight = 1.0,
      double confidence = 0.85,
      std::uint32_t domain_code = 0,
      double auto_match_threshold = 0.96);

  // Records a Cognitive Core consolidation anchor directly via binary experience/evidence.
  MkbStatus record_consolidation_anchor(BinaryConceptId cid,
                                        double confidence,
                                        std::size_t support_count,
                                        double stability_score,
                                        std::uint64_t step,
                                        const std::vector<uint64_t>& dam_ids = {});

  // Composes (Concept_A, Relation, Concept_B) into a testable binary structure.
  // Never falsely marks an already-stored identical composition as novel!
  CompositionResult compose_concepts(BinaryConceptId concept_a,
                                     BinaryRelationTypeId rel_type,
                                     BinaryConceptId concept_b,
                                     bool persist_if_novel,
                                     std::uint64_t step,
                                     const std::vector<double>& empirical_obs_opt = {},
                                     const std::vector<double>& empirical_target_opt = {});

  // Computes concept-level epistemic state directly from binary attributes, conflicts, and evidence.
  EpistemicState evaluate_epistemic_state(BinaryConceptId cid, double* out_uncertainty = nullptr) const;
  ContradictionSummary evaluate_contradiction_status(BinaryConceptId cid) const;

  // Deterministic binary similarity search across stored concept centroids (supporting helper).
  struct NearestConcept {
    bool found = false;
    BinaryConceptId concept_id = kInvalidMkbId;
    double cosine = 0.0;
    double l2_dist = 0.0;
    double second_cosine = 0.0;
    double margin = 0.0;
    bool ambiguous = false;
  };
  NearestConcept find_nearest_concept(const std::vector<double>& obs_query,
                                      double min_cosine = 0.50,
                                      std::uint32_t domain_code = 0,
                                      bool filter_domain = false) const;

  // Stats & integrity
  MkbStoreStats compute_stats() const noexcept;
  std::uint16_t schema_version() const noexcept { return schema_version_; }
  void bump_schema_version() noexcept { ++schema_version_; }
  void clear();

  // Deterministic versioned binary serialization (contains zero lexical surface text when
  // strip_token_payloads == true).
  std::vector<std::uint8_t> serialize_binary(bool strip_token_payloads = true,
                                             bool include_experiences = true) const;
  static MkbResult<MkbConceptStore> deserialize_binary(const std::vector<std::uint8_t>& blob,
                                                       MkbSnapshotHeader* out_header = nullptr);

  // Accessors for decoders & audit tools
  const std::unordered_map<BinaryConceptId, ConceptRecord>& concepts() const noexcept { return concepts_; }
  const std::unordered_map<BinaryAttributeId, BinaryAttributeSchema>& attribute_schemas() const noexcept {
    return attr_schemas_;
  }
  const std::unordered_map<BinaryRelationTypeId, BinaryRelationType>& relation_types() const noexcept {
    return rel_types_;
  }
  const std::unordered_map<BinaryRelationId, BinaryRelationRecord>& relations() const noexcept {
    return relations_;
  }

  // Deterministic FNV-1a-64 helper for hashing external VSA symbol IDs (zero text retention).
  static std::uint64_t hash_symbol_key(std::string_view key) noexcept;

 private:
  void rebuild_indices();

  std::uint16_t schema_version_ = kMkbSchemaVersion;
  std::uint64_t next_concept_seq_ = 1;
  std::uint64_t next_attr_seq_ = 1;
  std::uint64_t next_rel_type_seq_ = 1;
  std::uint64_t next_rel_seq_ = 1;
  std::uint64_t next_exp_seq_ = 1;
  std::uint64_t next_conflict_group_ = 1;
  std::uint64_t collisions_ = 0;

  std::unordered_map<BinaryConceptId, ConceptRecord> concepts_;
  std::unordered_map<BinaryAttributeId, BinaryAttributeSchema> attr_schemas_;
  std::unordered_map<BinaryRelationTypeId, BinaryRelationType> rel_types_;
  std::unordered_map<BinaryRelationId, BinaryRelationRecord> relations_;
  std::vector<BinaryExperienceRecord> experiences_;

  // Internal lookup indices (counted honestly in memory efficiency benchmarks!)
  std::unordered_map<std::size_t, BinaryConceptId> proto_to_concept_;
  std::unordered_map<std::uint64_t, BinaryConceptId> vsa_hash_to_concept_;
  std::unordered_map<BinaryConceptId, std::vector<BinaryRelationId>> out_rel_idx_;
  std::unordered_map<BinaryConceptId, std::vector<BinaryRelationId>> in_rel_idx_;
  std::unordered_map<BinaryAttributeId, std::vector<BinaryConceptId>> attr_to_concepts_;
  std::unordered_map<BinaryExperienceId, std::size_t> exp_id_to_pos_;
};

}  // namespace redqueen::mkb
