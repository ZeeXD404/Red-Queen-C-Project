#include "redqueen/mkb/mkb_concept_store.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace redqueen::mkb {

std::string format_binary_identity(std::uint64_t tagged_id) {
  if (tagged_id == kInvalidMkbId) return "0000";
  const std::uint8_t ns = static_cast<std::uint8_t>(extract_id_namespace(tagged_id));
  const std::uint64_t seq = extract_id_sequence(tagged_id);
  std::string bits;
  for (int i = 3; i >= 0; --i) bits.push_back(((ns >> i) & 1U) ? '1' : '0');
  bits.push_back(':');
  if (seq == 0) {
    bits.push_back('0');
  } else {
    int top = 59;
    while (top > 0 && ((seq >> top) & 1ULL) == 0ULL) --top;
    for (int i = top; i >= 0; --i) bits.push_back(((seq >> i) & 1ULL) ? '1' : '0');
  }
  return bits;
}

const char* epistemic_state_name(EpistemicState st) noexcept {
  switch (st) {
    case EpistemicState::Known: return "Known";
    case EpistemicState::Unknown: return "Unknown";
    case EpistemicState::WeakEvidence: return "WeakEvidence";
    case EpistemicState::Ambiguous: return "Ambiguous";
    case EpistemicState::Contradictory: return "Contradictory";
    case EpistemicState::OutOfDistribution: return "OutOfDistribution";
    case EpistemicState::InsufficientInfo: return "InsufficientInfo";
  }
  return "Unknown";
}

const char* contradiction_status_name(ContradictionStatus st) noexcept {
  switch (st) {
    case ContradictionStatus::None: return "None";
    case ContradictionStatus::Weak: return "Weak";
    case ContradictionStatus::Direct: return "Direct";
    case ContradictionStatus::MultiSource: return "MultiSource";
    case ContradictionStatus::Unresolved: return "Unresolved";
    case ContradictionStatus::InsufficientEvidence: return "InsufficientEvidence";
    case ContradictionStatus::InvalidEvidence: return "InvalidEvidence";
  }
  return "InvalidEvidence";
}

const char* attribute_essentiality_name(AttributeEssentiality e) noexcept {
  switch (e) {
    case AttributeEssentiality::Unverified: return "Unverified";
    case AttributeEssentiality::Essential: return "Essential";
    case AttributeEssentiality::NonEssential: return "NonEssential";
    case AttributeEssentiality::VariableIndividual: return "VariableIndividual";
  }
  return "Unverified";
}

std::uint64_t MkbConceptStore::hash_symbol_key(std::string_view key) noexcept {
  std::uint64_t h = 14695981039346656037ULL;
  for (unsigned char c : key) {
    h ^= c;
    h *= 1099511628211ULL;
  }
  return h;
}

bool AttributeValue::equals_semantic(const AttributeValue& other, double vec_tol) const noexcept {
  if (kind != other.kind) return false;
  switch (kind) {
    case AttributeValueKind::PresenceOnly:
      return true;
    case AttributeValueKind::Boolean:
      return bool_val == other.bool_val;
    case AttributeValueKind::BinaryNumber:
      return num_val.compare(other.num_val) == 0;
    case AttributeValueKind::ConceptRef:
      return concept_ref == other.concept_ref;
    case AttributeValueKind::NumericVector:
      if (vec_val.size() != other.vec_val.size()) return false;
      for (std::size_t i = 0; i < vec_val.size(); ++i) {
        if (!std::isfinite(vec_val[i]) || !std::isfinite(other.vec_val[i])) return false;
        if (std::fabs(vec_val[i] - other.vec_val[i]) > vec_tol) return false;
      }
      return true;
    case AttributeValueKind::BinaryTokenSeq:
      return token_seq.scheme == other.token_seq.scheme &&
             token_seq.char_count == other.token_seq.char_count &&
             token_seq.bit_count == other.token_seq.bit_count &&
             token_seq.bits == other.token_seq.bits;
  }
  return false;
}

void AttributeValue::write_binary(BinaryWriter& w, bool strip_tokens) const {
  w.write_u8(static_cast<std::uint8_t>(kind));
  switch (kind) {
    case AttributeValueKind::PresenceOnly:
      break;
    case AttributeValueKind::Boolean:
      w.write_bool(bool_val);
      break;
    case AttributeValueKind::BinaryNumber: {
      const auto nb = num_val.serialize();
      w.write_raw(nb.data(), nb.size());
      break;
    }
    case AttributeValueKind::ConceptRef:
      w.write_varuint(concept_ref);
      break;
    case AttributeValueKind::NumericVector:
      w.write_f64_vec(vec_val);
      break;
    case AttributeValueKind::BinaryTokenSeq:
      if (strip_tokens) {
        BinaryTextSequence empty;
        empty.scheme = token_seq.scheme;
        w.write_bytes(empty.serialize());
      } else {
        w.write_bytes(token_seq.serialize());
      }
      break;
  }
}

MkbResult<AttributeValue> AttributeValue::read_binary(BinaryReader& r) {
  std::uint8_t k = 0;
  auto st = r.read_u8(k);
  if (!st.ok()) return MkbResult<AttributeValue>::fail(st.error, st.message);
  if (k > static_cast<std::uint8_t>(AttributeValueKind::PresenceOnly)) {
    return MkbResult<AttributeValue>::fail(MkbError::CorruptedFraming, "invalid AttributeValueKind");
  }
  AttributeValue out;
  out.kind = static_cast<AttributeValueKind>(k);
  switch (out.kind) {
    case AttributeValueKind::PresenceOnly:
      break;
    case AttributeValueKind::Boolean:
      st = r.read_bool(out.bool_val);
      if (!st.ok()) return MkbResult<AttributeValue>::fail(st.error, st.message);
      break;
    case AttributeValueKind::BinaryNumber: {
      auto nv = BinaryNumericValue::deserialize(r);
      if (!nv.ok()) return MkbResult<AttributeValue>::fail(nv.status.error, nv.status.message);
      out.num_val = std::move(nv.value);
      break;
    }
    case AttributeValueKind::ConceptRef: {
      std::uint64_t ref = 0;
      st = r.read_varuint(ref);
      if (!st.ok()) return MkbResult<AttributeValue>::fail(st.error, st.message);
      out.concept_ref = ref;
      break;
    }
    case AttributeValueKind::NumericVector:
      st = r.read_f64_vec(out.vec_val);
      if (!st.ok()) return MkbResult<AttributeValue>::fail(st.error, st.message);
      break;
    case AttributeValueKind::BinaryTokenSeq: {
      std::vector<std::uint8_t> raw;
      st = r.read_bytes(raw);
      if (!st.ok()) return MkbResult<AttributeValue>::fail(st.error, st.message);
      auto ts = BinaryTextSequence::deserialize(raw);
      if (!ts.ok()) return MkbResult<AttributeValue>::fail(ts.status.error, ts.status.message);
      out.token_seq = std::move(ts.value);
      break;
    }
  }
  return MkbResult<AttributeValue>::success(std::move(out));
}

std::size_t AttributeValue::estimated_ram_bytes() const noexcept {
  return sizeof(AttributeValue) + vec_val.capacity() * sizeof(double) +
         token_seq.bits.capacity() + num_val.estimated_ram_bytes();
}

namespace {
bool is_finite_vec(const std::vector<double>& v) noexcept {
  for (double x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

bool is_valid_unit_scalar(double x) noexcept {
  return std::isfinite(x) && x >= 0.0 && x <= 1.0;
}

bool is_valid_positive_finite(double x) noexcept {
  return std::isfinite(x) && x > 0.0;
}

bool is_valid_attribute_value(const AttributeValue& v) noexcept {
  if (v.kind == AttributeValueKind::NumericVector) {
    return is_finite_vec(v.vec_val);
  }
  if (v.kind == AttributeValueKind::BinaryNumber) {
    if (v.num_val.kind == NumericKind::Rational) {
      return v.num_val.denominator.compare(BigInt(0)) > 0;
    }
  }
  return true;
}

double vec_cosine(const std::vector<double>& a, const std::vector<double>& b) noexcept {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double max_a = 0.0;
  double max_b = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<double>::quiet_NaN();
    max_a = std::max(max_a, std::fabs(a[i]));
    max_b = std::max(max_b, std::fabs(b[i]));
  }
  if (max_a <= 1e-300 || max_b <= 1e-300) return 0.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double sa = a[i] / max_a;
    const double sb = b[i] / max_b;
    dot += sa * sb;
    na += sa * sa;
    nb += sb * sb;
  }
  const double den = std::sqrt(na) * std::sqrt(nb);
  if (!std::isfinite(den) || den <= 1e-15) return 0.0;
  return std::clamp(dot / den, -1.0, 1.0);
}

double vec_l2(const std::vector<double>& a, const std::vector<double>& b) noexcept {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double max_d = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return std::numeric_limits<double>::quiet_NaN();
    const double d = std::fabs(a[i] - b[i]);
    if (!std::isfinite(d)) return std::numeric_limits<double>::infinity();
    max_d = std::max(max_d, d);
  }
  if (max_d == 0.0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double q = (a[i] - b[i]) / max_d;
    s += q * q;
  }
  const double out = max_d * std::sqrt(s);
  return std::isfinite(out) ? out : std::numeric_limits<double>::infinity();
}

constexpr std::size_t kMaxLocalExpLinks = 32;

void append_bounded_id(std::vector<std::uint64_t>& vec,
                       std::uint64_t id,
                       std::size_t max_links) {
  if (id == kInvalidMkbId) return;
  if (std::find(vec.begin(), vec.end(), id) != vec.end()) return;
  if (max_links > 0 && vec.size() >= max_links) {
    if (max_links == 1) {
      vec[0] = id;
      return;
    }
    // Preserve earliest provenance anchor at index 0 and keep a rolling window of newest IDs.
    vec.erase(vec.begin() + 1);
  }
  vec.push_back(id);
}
}  // namespace

MkbConceptStore::MkbConceptStore() = default;

MkbResult<BinaryConceptId> MkbConceptStore::create_concept(std::uint64_t step,
                                                           std::uint32_t domain_code,
                                                           BinaryConceptId optional_fixed_id) {
  BinaryConceptId cid = optional_fixed_id;
  if (cid != kInvalidMkbId) {
    if (extract_id_namespace(cid) != MkbIdNamespace::Concept) {
      ++collisions_;
      return MkbResult<BinaryConceptId>::fail(MkbError::InvalidArgument, "wrong namespace tag for concept");
    }
    if (concepts_.find(cid) != concepts_.end()) {
      ++collisions_;
      return MkbResult<BinaryConceptId>::fail(MkbError::CollisionDetected, "concept_id already exists");
    }
    const std::uint64_t seq = extract_id_sequence(cid);
    if (seq >= next_concept_seq_) next_concept_seq_ = seq + 1;
  } else {
    cid = make_tagged_id(MkbIdNamespace::Concept, next_concept_seq_++);
    while (concepts_.find(cid) != concepts_.end()) {
      ++collisions_;
      cid = make_tagged_id(MkbIdNamespace::Concept, next_concept_seq_++);
    }
  }
  ConceptRecord rec;
  rec.concept_id = cid;
  rec.schema_version = schema_version_;
  rec.version = 1;
  rec.lifecycle = ConceptLifecycle::Active;
  rec.created_step = step;
  rec.last_active_step = step;
  rec.domain_code = domain_code;
  concepts_.emplace(cid, std::move(rec));
  return MkbResult<BinaryConceptId>::success(cid);
}

MkbResult<BinaryConceptId> MkbConceptStore::create_or_link_prototype(
    std::size_t prototype_id,
    std::uint64_t vsa_symbol_hash,
    const std::vector<double>& obs_centroid,
    const std::vector<double>& latent_centroid,
    const std::vector<double>& expected_target,
    double radius_ema,
    std::uint64_t step,
    std::uint32_t domain_code) {
  if (!is_finite_vec(obs_centroid) || !is_finite_vec(latent_centroid) ||
      !is_finite_vec(expected_target)) {
    return MkbResult<BinaryConceptId>::fail(MkbError::InvalidArgument,
                                            "non-finite centroid/target in create_or_link_prototype");
  }
  if (!is_valid_positive_finite(radius_ema)) {
    return MkbResult<BinaryConceptId>::fail(MkbError::InvalidArgument,
                                            "invalid radius_ema in create_or_link_prototype");
  }
  auto pit = proto_to_concept_.find(prototype_id);
  if (pit != proto_to_concept_.end()) {
    const BinaryConceptId existing = resolve_canonical_id(pit->second);
    const MkbStatus st = update_prototype_state(existing, obs_centroid, latent_centroid,
                                                expected_target, radius_ema, 0, step);
    if (!st.ok()) return MkbResult<BinaryConceptId>::fail(st.error, st.message);
    return MkbResult<BinaryConceptId>::success(existing);
  }
  auto cr = create_concept(step, domain_code);
  if (!cr.ok()) return cr;
  ConceptRecord* rec = find_concept_mut(cr.value);
  if (!rec) return MkbResult<BinaryConceptId>::fail(MkbError::InvalidState, "created concept missing");
  rec->has_prototype_link = true;
  rec->prototype_id = prototype_id;
  rec->vsa_symbol_hash = vsa_symbol_hash;
  rec->obs_centroid = obs_centroid;
  rec->latent_centroid = latent_centroid;
  rec->expected_target = expected_target;
  rec->radius_ema = radius_ema;
  rec->activation_count = 1;
  rec->epistemic_uncertainty = 0.65;
  proto_to_concept_[prototype_id] = cr.value;
  if (vsa_symbol_hash != 0) vsa_hash_to_concept_[vsa_symbol_hash] = cr.value;
  return cr;
}

MkbResult<BinaryConceptId> MkbConceptStore::create_or_link_vsa_symbol(
    std::uint64_t vsa_symbol_hash,
    std::uint64_t step,
    std::uint32_t domain_code) {
  if (vsa_symbol_hash != 0) {
    if (const auto* existing = find_by_vsa_hash(vsa_symbol_hash)) {
      if (existing->lifecycle == ConceptLifecycle::Active) {
        return MkbResult<BinaryConceptId>::success(existing->concept_id);
      }
    }
  }
  auto cr = create_concept(step, domain_code);
  if (!cr.ok()) return cr;
  if (auto* rec = find_concept_mut(cr.value)) {
    rec->vsa_symbol_hash = vsa_symbol_hash;
    rec->activation_count = 1;
  }
  if (vsa_symbol_hash != 0) {
    vsa_hash_to_concept_[vsa_symbol_hash] = cr.value;
  }
  return cr;
}

MkbStatus MkbConceptStore::update_prototype_state(BinaryConceptId cid,
                                                  const std::vector<double>& obs_centroid,
                                                  const std::vector<double>& latent_centroid,
                                                  const std::vector<double>& expected_target,
                                                  double radius_ema,
                                                  std::uint64_t activation_count,
                                                  std::uint64_t step) {
  ConceptRecord* rec = find_concept_mut(cid);
  if (!rec) return MkbStatus::fail(MkbError::NotFound, "concept not found");
  if (!is_finite_vec(obs_centroid) || !is_finite_vec(latent_centroid) ||
      !is_finite_vec(expected_target)) {
    return MkbStatus::fail(MkbError::InvalidArgument,
                           "non-finite centroid/target rejected; previous state preserved");
  }
  if (!is_valid_positive_finite(radius_ema)) {
    return MkbStatus::fail(MkbError::InvalidArgument,
                           "invalid radius_ema rejected; previous state preserved");
  }
  if ((!rec->obs_centroid.empty() && !obs_centroid.empty() &&
       rec->obs_centroid.size() != obs_centroid.size()) ||
      (!rec->latent_centroid.empty() && !latent_centroid.empty() &&
       rec->latent_centroid.size() != latent_centroid.size()) ||
      (!rec->expected_target.empty() && !expected_target.empty() &&
       rec->expected_target.size() != expected_target.size())) {
    return MkbStatus::fail(MkbError::InvalidArgument,
                           "dimension mismatch rejected; previous state preserved");
  }
  rec->obs_centroid = obs_centroid;
  rec->latent_centroid = latent_centroid;
  rec->expected_target = expected_target;
  rec->radius_ema = radius_ema;
  if (activation_count > 0) rec->activation_count = activation_count;
  else ++rec->activation_count;
  rec->last_active_step = step;
  ++rec->version;
  // Uncertainty decreases gradually with repeated grounded observations, floor above 0.05.
  const double n = static_cast<double>(std::max<std::uint64_t>(1, rec->activation_count));
  const double new_unc = 0.85 / std::sqrt(n);
  if (std::isfinite(new_unc)) {
    rec->epistemic_uncertainty = std::clamp(new_unc, 0.05, 1.0);
  }
  return MkbStatus::success();
}

MkbStatus MkbConceptStore::link_dam_record(BinaryConceptId cid,
                                           std::uint64_t dam_record_id,
                                           std::size_t max_links) {
  ConceptRecord* rec = find_concept_mut(cid);
  if (!rec) return MkbStatus::fail(MkbError::NotFound, "concept not found");
  append_bounded_id(rec->dam_record_ids, dam_record_id, max_links);
  return MkbStatus::success();
}

MkbStatus MkbConceptStore::merge_concepts(BinaryConceptId keep_id,
                                          BinaryConceptId merge_id,
                                          std::uint64_t step,
                                          bool require_explicit_equivalence) {
  if (!require_explicit_equivalence) {
    return MkbStatus::fail(MkbError::InvalidArgument, "merging requires explicit equivalence");
  }
  keep_id = resolve_canonical_id(keep_id);
  merge_id = resolve_canonical_id(merge_id);
  if (keep_id == merge_id) return MkbStatus::success();
  ConceptRecord* keep = find_concept_mut(keep_id);
  ConceptRecord* drop = find_concept_mut(merge_id);
  if (!keep || !drop) return MkbStatus::fail(MkbError::NotFound, "concept missing for merge");

  // Transfer DAM links, experience links, and non-conflicting attribute assertions.
  for (std::uint64_t did : drop->dam_record_ids) {
    if (std::find(keep->dam_record_ids.begin(), keep->dam_record_ids.end(), did) ==
        keep->dam_record_ids.end()) {
      keep->dam_record_ids.push_back(did);
    }
  }
  for (std::uint64_t eid : drop->experience_ids) {
    if (std::find(keep->experience_ids.begin(), keep->experience_ids.end(), eid) ==
        keep->experience_ids.end()) {
      keep->experience_ids.push_back(eid);
    }
  }
  for (const auto& ab : drop->attributes) {
    if (!ab.active) continue;
    const BinaryExperienceId eid = ab.experience_ids.empty() ? kInvalidMkbId : ab.experience_ids.front();
    (void)assert_attribute(keep_id, ab.attr_id, ab.value, ab.polarity, ab.confidence, step, eid);
  }
  keep->activation_count += drop->activation_count;
  keep->last_active_step = std::max(keep->last_active_step, step);
  ++keep->version;

  // Redirect relations touching merge_id to keep_id without losing provenance.
  for (auto& [rid, rel] : relations_) {
    if (rel.source_concept_id == merge_id) rel.source_concept_id = keep_id;
    if (rel.target_concept_id == merge_id) rel.target_concept_id = keep_id;
  }

  drop->lifecycle = ConceptLifecycle::Merged;
  drop->merged_into_id = keep_id;
  drop->last_active_step = step;
  ++drop->version;
  rebuild_indices();
  return MkbStatus::success();
}

MkbStatus MkbConceptStore::deprecate_concept(BinaryConceptId cid, std::uint64_t step) {
  ConceptRecord* rec = find_concept_mut(cid);
  if (!rec) return MkbStatus::fail(MkbError::NotFound, "concept not found");
  rec->lifecycle = ConceptLifecycle::Deprecated;
  rec->last_active_step = step;
  ++rec->version;
  return MkbStatus::success();
}

std::size_t MkbConceptStore::compact_retired_concepts(
    std::size_t keep_max_retired,
    std::vector<BinaryConceptId>* out_removed_ids) {
  if (out_removed_ids) out_removed_ids->clear();
  std::vector<std::pair<std::uint64_t, BinaryConceptId>> retired;
  for (const auto& [cid, rec] : concepts_) {
    if (rec.lifecycle == ConceptLifecycle::Deprecated ||
        rec.lifecycle == ConceptLifecycle::Merged) {
      retired.emplace_back(rec.last_active_step, cid);
    }
  }
  if (retired.size() <= keep_max_retired) return 0;
  std::sort(retired.begin(), retired.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  });
  const std::size_t to_remove = retired.size() - keep_max_retired;
  std::vector<BinaryConceptId> removed;
  removed.reserve(to_remove);
  for (std::size_t i = 0; i < to_remove; ++i) {
    const BinaryConceptId cid = retired[i].second;
    concepts_.erase(cid);
    removed.push_back(cid);
  }
  for (auto it = relations_.begin(); it != relations_.end();) {
    if (concepts_.find(it->second.source_concept_id) == concepts_.end() ||
        concepts_.find(it->second.target_concept_id) == concepts_.end()) {
      it = relations_.erase(it);
    } else {
      ++it;
    }
  }
  rebuild_indices();
  if (out_removed_ids) *out_removed_ids = std::move(removed);
  return to_remove;
}

bool MkbConceptStore::remove_relation_triple(BinaryConceptId src,
                                             BinaryRelationTypeId rtid,
                                             BinaryConceptId tgt,
                                             std::uint8_t provenance_kind,
                                             bool allow_evict_unresolved) {
  src = resolve_canonical_id(src);
  tgt = resolve_canonical_id(tgt);
  auto out_it = out_rel_idx_.find(src);
  if (out_it == out_rel_idx_.end()) return false;
  std::vector<BinaryRelationId> victims;
  for (BinaryRelationId rid : out_it->second) {
    auto rit = relations_.find(rid);
    if (rit == relations_.end()) continue;
    const auto& r = rit->second;
    if (r.relation_type_id == rtid && r.target_concept_id == tgt &&
        r.provenance_kind == provenance_kind) {
      if (!allow_evict_unresolved && r.has_conflict && !r.resolved) continue;
      victims.push_back(rid);
    }
  }
  if (victims.empty()) return false;
  for (BinaryRelationId rid : victims) {
    relations_.erase(rid);
    auto& ov = out_rel_idx_[src];
    ov.erase(std::remove(ov.begin(), ov.end(), rid), ov.end());
    auto in_it = in_rel_idx_.find(tgt);
    if (in_it != in_rel_idx_.end()) {
      in_it->second.erase(std::remove(in_it->second.begin(), in_it->second.end(), rid),
                          in_it->second.end());
      if (in_it->second.empty()) in_rel_idx_.erase(in_it);
    }
  }
  if (out_it->second.empty()) out_rel_idx_.erase(out_it);
  return true;
}

BinaryConceptId MkbConceptStore::erase_orphaned_vsa_concept(std::uint64_t vsa_symbol_hash) {
  if (vsa_symbol_hash == 0) return kInvalidMkbId;
  auto vit = vsa_hash_to_concept_.find(vsa_symbol_hash);
  if (vit == vsa_hash_to_concept_.end()) return kInvalidMkbId;
  const BinaryConceptId cid = vit->second;
  const ConceptRecord* rec = find_concept(cid);
  if (!rec) {
    vsa_hash_to_concept_.erase(vit);
    return kInvalidMkbId;
  }
  if (rec->has_prototype_link) return kInvalidMkbId;
  auto out_it = out_rel_idx_.find(cid);
  if (out_it != out_rel_idx_.end() && !out_it->second.empty()) return kInvalidMkbId;
  auto in_it = in_rel_idx_.find(cid);
  if (in_it != in_rel_idx_.end() && !in_it->second.empty()) return kInvalidMkbId;
  vsa_hash_to_concept_.erase(vit);
  concepts_.erase(cid);
  return cid;
}

std::size_t MkbConceptStore::cap_relations_by_type(BinaryRelationTypeId rtid, std::size_t max_edges) {
  std::vector<std::tuple<double, std::uint64_t, BinaryRelationId>> candidates;
  for (const auto& [rid, r] : relations_) {
    if (r.relation_type_id == rtid) {
      if (r.has_conflict && !r.resolved) continue;
      const double score = static_cast<double>(r.support_count) + r.confidence;
      candidates.emplace_back(score, r.created_step, rid);
    }
  }
  if (candidates.size() <= max_edges) return 0;
  std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    if (std::get<0>(a) != std::get<0>(b)) return std::get<0>(a) < std::get<0>(b);
    if (std::get<1>(a) != std::get<1>(b)) return std::get<1>(a) < std::get<1>(b);
    return std::get<2>(a) < std::get<2>(b);
  });
  const std::size_t to_drop = candidates.size() - max_edges;
  for (std::size_t i = 0; i < to_drop; ++i) {
    relations_.erase(std::get<2>(candidates[i]));
  }
  rebuild_indices();
  return to_drop;
}

std::size_t MkbConceptStore::compact_experiences(std::size_t max_experiences) {
  if (experiences_.size() <= max_experiences) return 0;
  const std::size_t to_drop = experiences_.size() - max_experiences;
  experiences_.erase(experiences_.begin(),
                     experiences_.begin() + static_cast<std::ptrdiff_t>(to_drop));
  exp_id_to_pos_.clear();
  for (std::size_t i = 0; i < experiences_.size(); ++i) {
    exp_id_to_pos_[experiences_[i].experience_id] = i;
  }
  return to_drop;
}

BinaryConceptId MkbConceptStore::resolve_canonical_id(BinaryConceptId cid) const noexcept {
  BinaryConceptId cur = cid;
  for (int hops = 0; hops < 16; ++hops) {
    auto it = concepts_.find(cur);
    if (it == concepts_.end()) return cur;
    if (it->second.lifecycle != ConceptLifecycle::Merged ||
        it->second.merged_into_id == kInvalidMkbId) {
      return cur;
    }
    cur = it->second.merged_into_id;
  }
  return cur;
}

const ConceptRecord* MkbConceptStore::find_concept(BinaryConceptId cid) const noexcept {
  auto it = concepts_.find(cid);
  return (it == concepts_.end()) ? nullptr : &it->second;
}

ConceptRecord* MkbConceptStore::find_concept_mut(BinaryConceptId cid) noexcept {
  auto it = concepts_.find(cid);
  return (it == concepts_.end()) ? nullptr : &it->second;
}

const ConceptRecord* MkbConceptStore::find_by_prototype(std::size_t prototype_id) const noexcept {
  auto it = proto_to_concept_.find(prototype_id);
  if (it == proto_to_concept_.end()) return nullptr;
  return find_concept(resolve_canonical_id(it->second));
}

const ConceptRecord* MkbConceptStore::find_by_vsa_hash(std::uint64_t vsa_symbol_hash) const noexcept {
  auto it = vsa_hash_to_concept_.find(vsa_symbol_hash);
  if (it == vsa_hash_to_concept_.end()) return nullptr;
  return find_concept(resolve_canonical_id(it->second));
}

std::vector<BinaryConceptId> MkbConceptStore::all_concept_ids(bool active_only) const {
  std::vector<BinaryConceptId> ids;
  ids.reserve(concepts_.size());
  for (const auto& [id, rec] : concepts_) {
    if (!active_only || rec.lifecycle == ConceptLifecycle::Active) ids.push_back(id);
  }
  std::sort(ids.begin(), ids.end());
  return ids;
}

MkbResult<BinaryAttributeId> MkbConceptStore::register_attribute_schema(
    AttributeValueKind kind,
    bool default_essential_candidate,
    std::int32_t feature_dim_hint,
    std::uint64_t step,
    BinaryAttributeId optional_fixed_id) {
  BinaryAttributeId aid = optional_fixed_id;
  if (aid != kInvalidMkbId) {
    if (extract_id_namespace(aid) != MkbIdNamespace::Attribute) {
      ++collisions_;
      return MkbResult<BinaryAttributeId>::fail(MkbError::InvalidArgument, "wrong namespace for attribute");
    }
    if (attr_schemas_.find(aid) != attr_schemas_.end()) {
      ++collisions_;
      return MkbResult<BinaryAttributeId>::fail(MkbError::CollisionDetected, "attribute_id already exists");
    }
    const std::uint64_t seq = extract_id_sequence(aid);
    if (seq >= next_attr_seq_) next_attr_seq_ = seq + 1;
  } else {
    aid = make_tagged_id(MkbIdNamespace::Attribute, next_attr_seq_++);
    while (attr_schemas_.find(aid) != attr_schemas_.end()) {
      ++collisions_;
      aid = make_tagged_id(MkbIdNamespace::Attribute, next_attr_seq_++);
    }
  }
  BinaryAttributeSchema sc;
  sc.attr_id = aid;
  sc.expected_kind = kind;
  sc.schema_version = schema_version_;
  sc.created_step = step;
  sc.default_essential_candidate = default_essential_candidate;
  sc.feature_dim_hint = feature_dim_hint;
  attr_schemas_.emplace(aid, sc);
  return MkbResult<BinaryAttributeId>::success(aid);
}

const BinaryAttributeSchema* MkbConceptStore::find_attribute_schema(BinaryAttributeId aid) const noexcept {
  auto it = attr_schemas_.find(aid);
  return (it == attr_schemas_.end()) ? nullptr : &it->second;
}

MkbStatus MkbConceptStore::assert_attribute(BinaryConceptId cid,
                                            BinaryAttributeId aid,
                                            AttributeValue value,
                                            Polarity polarity,
                                            double confidence,
                                            std::uint64_t step,
                                            BinaryExperienceId exp_id,
                                            bool* out_conflict_triggered,
                                            bool* out_reinforced) {
  if (out_conflict_triggered) *out_conflict_triggered = false;
  if (out_reinforced) *out_reinforced = false;

  cid = resolve_canonical_id(cid);
  ConceptRecord* rec = find_concept_mut(cid);
  if (!rec) return MkbStatus::fail(MkbError::NotFound, "concept not found");
  const BinaryAttributeSchema* schema = find_attribute_schema(aid);
  if (!schema) return MkbStatus::fail(MkbError::NotFound, "attribute schema not found");
  if (schema->expected_kind != value.kind && value.kind != AttributeValueKind::PresenceOnly) {
    return MkbStatus::fail(MkbError::TypeMismatch, "attribute value kind mismatch");
  }
  if (!is_valid_unit_scalar(confidence)) {
    return MkbStatus::fail(MkbError::InvalidArgument,
                           "invalid confidence (must be finite in [0,1]); previous state preserved");
  }
  if (!is_valid_attribute_value(value)) {
    return MkbStatus::fail(MkbError::InvalidArgument,
                           "non-finite attribute value rejected; previous state preserved");
  }
  const double clamped_conf = std::clamp(confidence, 0.0, 1.0);
  std::uint64_t max_ver = 0;
  std::size_t active_same_idx = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> active_diff_idxs;

  for (std::size_t i = 0; i < rec->attributes.size(); ++i) {
    const auto& b = rec->attributes[i];
    if (b.attr_id != aid) continue;
    if (b.version > max_ver) max_ver = b.version;
    if (!b.active) continue;
    if (b.polarity == polarity && b.value.equals_semantic(value)) {
      active_same_idx = i;
    } else {
      active_diff_idxs.push_back(i);
    }
  }

  if (exp_id != kInvalidMkbId) {
    append_bounded_id(rec->experience_ids, exp_id, kMaxLocalExpLinks);
  }

  // Case 1: Reinforces an existing active assertion with identical value & polarity.
  if (active_same_idx != std::numeric_limits<std::size_t>::max()) {
    auto& b = rec->attributes[active_same_idx];
    ++b.support_count;
    // Bayesian-inspired confidence reinforcement capped below certainty unless repeatedly corroborated.
    b.confidence = std::clamp(1.0 - (1.0 - b.confidence) * (1.0 - 0.5 * clamped_conf), 0.05, 0.995);
    b.uncertainty = std::clamp(1.0 - b.confidence, 0.005, 1.0);
    if (exp_id != kInvalidMkbId) {
      append_bounded_id(b.experience_ids, exp_id, kMaxLocalExpLinks);
    }
    if (out_reinforced) *out_reinforced = true;
    rec->last_active_step = std::max(rec->last_active_step, step);
    ++rec->version;
    refresh_attribute_essentiality(cid, aid);
    return MkbStatus::success();
  }

  // Case 2: Conflicts with one or more existing active assertions (preserve BOTH versions!).
  ConceptAttributeBinding nb;
  nb.attr_id = aid;
  nb.value = std::move(value);
  nb.polarity = polarity;
  nb.confidence = clamped_conf;
  nb.uncertainty = std::clamp(1.0 - clamped_conf, 0.05, 1.0);
  nb.support_count = 1;
  nb.contradiction_count = static_cast<std::uint32_t>(active_diff_idxs.size());
  nb.version = max_ver + 1;
  nb.valid_from_step = step;
  nb.active = true;
  if (exp_id != kInvalidMkbId) nb.experience_ids.push_back(exp_id);

  if (!active_diff_idxs.empty()) {
    std::uint64_t cg = rec->attributes[active_diff_idxs[0]].conflict_group_id;
    if (cg == 0) cg = make_tagged_id(MkbIdNamespace::ConflictGroup, next_conflict_group_++);
    nb.has_conflict = true;
    nb.conflict_group_id = cg;
    for (std::size_t di : active_diff_idxs) {
      rec->attributes[di].has_conflict = true;
      rec->attributes[di].conflict_group_id = cg;
      ++rec->attributes[di].contradiction_count;
      rec->attributes[di].uncertainty = std::max(rec->attributes[di].uncertainty, 0.55);
    }
    if (out_conflict_triggered) *out_conflict_triggered = true;
  }

  rec->attributes.push_back(std::move(nb));
  auto& idx_vec = attr_to_concepts_[aid];
  if (std::find(idx_vec.begin(), idx_vec.end(), cid) == idx_vec.end()) {
    idx_vec.push_back(cid);
  }
  rec->last_active_step = std::max(rec->last_active_step, step);
  ++rec->version;
  refresh_attribute_essentiality(cid, aid);
  return MkbStatus::success();
}

MkbStatus MkbConceptStore::resolve_attribute_conflict(BinaryConceptId cid,
                                                      BinaryAttributeId aid,
                                                      std::uint64_t selected_version,
                                                      std::uint64_t step) {
  cid = resolve_canonical_id(cid);
  ConceptRecord* rec = find_concept_mut(cid);
  if (!rec) return MkbStatus::fail(MkbError::NotFound, "concept not found");
  bool found = false;
  for (const auto& b : rec->attributes) {
    if (b.attr_id == aid && b.version == selected_version) {
      found = true;
      break;
    }
  }
  if (!found) return MkbStatus::fail(MkbError::NotFound, "selected attribute version not found");
  for (auto& b : rec->attributes) {
    if (b.attr_id != aid) continue;
    if (b.version == selected_version) {
      b.active = true;
      b.has_conflict = false;
      b.superseded_by_version = 0;
      b.uncertainty = std::clamp(1.0 - b.confidence, 0.05, 0.85);
    } else if (b.active) {
      b.active = false;
      b.has_conflict = false;
      b.superseded_by_version = selected_version;
    }
  }
  rec->last_active_step = std::max(rec->last_active_step, step);
  ++rec->version;
  refresh_attribute_essentiality(cid, aid);
  return MkbStatus::success();
}

void MkbConceptStore::refresh_attribute_essentiality(BinaryConceptId cid, BinaryAttributeId aid) {
  ConceptRecord* rec = find_concept_mut(cid);
  if (!rec) return;
  const BinaryAttributeSchema* sc = find_attribute_schema(aid);
  std::uint32_t total_support = 0;
  std::uint32_t total_contra = 0;
  for (const auto& b : rec->attributes) {
    if (b.attr_id != aid) continue;
    if (b.active) total_support += b.support_count;
    total_contra += b.contradiction_count;
  }
  for (auto& b : rec->attributes) {
    if (b.attr_id != aid || !b.active) continue;
    if (b.has_conflict || total_contra > 0) {
      const double ratio = static_cast<double>(b.support_count) /
                           static_cast<double>(std::max<std::uint32_t>(1, total_support + total_contra));
      if (ratio >= 0.70 && b.support_count >= 3) {
        b.essentiality = AttributeEssentiality::NonEssential;
      } else {
        b.essentiality = AttributeEssentiality::VariableIndividual;
      }
    } else if ((b.support_count >= 2 && b.confidence >= 0.75) ||
               (sc && sc->default_essential_candidate && b.confidence >= 0.80)) {
      b.essentiality = AttributeEssentiality::Essential;
    } else {
      b.essentiality = AttributeEssentiality::Unverified;
    }
  }
}

MkbResult<BinaryRelationTypeId> MkbConceptStore::register_relation_type(
    const BinaryRelationType& spec,
    BinaryRelationTypeId optional_fixed_id) {
  BinaryRelationTypeId rtid = optional_fixed_id;
  if (rtid != kInvalidMkbId) {
    if (extract_id_namespace(rtid) != MkbIdNamespace::RelationType) {
      ++collisions_;
      return MkbResult<BinaryRelationTypeId>::fail(MkbError::InvalidArgument, "wrong namespace for rel_type");
    }
    if (rel_types_.find(rtid) != rel_types_.end()) {
      ++collisions_;
      return MkbResult<BinaryRelationTypeId>::fail(MkbError::CollisionDetected, "rel_type_id already exists");
    }
    const std::uint64_t seq = extract_id_sequence(rtid);
    if (seq >= next_rel_type_seq_) next_rel_type_seq_ = seq + 1;
  } else {
    rtid = make_tagged_id(MkbIdNamespace::RelationType, next_rel_type_seq_++);
    while (rel_types_.find(rtid) != rel_types_.end()) {
      ++collisions_;
      rtid = make_tagged_id(MkbIdNamespace::RelationType, next_rel_type_seq_++);
    }
  }
  BinaryRelationType copy = spec;
  copy.rel_type_id = rtid;
  copy.schema_version = schema_version_;
  rel_types_.emplace(rtid, std::move(copy));
  return MkbResult<BinaryRelationTypeId>::success(rtid);
}

const BinaryRelationType* MkbConceptStore::find_relation_type(BinaryRelationTypeId rtid) const noexcept {
  auto it = rel_types_.find(rtid);
  return (it == rel_types_.end()) ? nullptr : &it->second;
}

MkbResult<BinaryRelationId> MkbConceptStore::assert_relation(BinaryConceptId src,
                                                             BinaryRelationTypeId rtid,
                                                             BinaryConceptId tgt,
                                                             double confidence,
                                                             std::uint64_t step,
                                                             std::uint8_t provenance_kind,
                                                             Polarity polarity,
                                                             BinaryExperienceId exp_id,
                                                             bool* out_conflict) {
  if (out_conflict) *out_conflict = false;
  src = resolve_canonical_id(src);
  tgt = resolve_canonical_id(tgt);
  if (!find_concept(src) || !find_concept(tgt)) {
    return MkbResult<BinaryRelationId>::fail(MkbError::NotFound, "source or target concept not found");
  }
  const BinaryRelationType* rtype = find_relation_type(rtid);
  if (!rtype) {
    return MkbResult<BinaryRelationId>::fail(MkbError::NotFound, "relation type not found");
  }
  if (!is_valid_unit_scalar(confidence)) {
    return MkbResult<BinaryRelationId>::fail(MkbError::InvalidArgument,
                                             "invalid relation confidence (must be finite in [0,1])");
  }
  const double conf = std::clamp(confidence, 0.0, 1.0);

  // Check exact duplicate reinforcement and polarity/incompatibility/antisymmetry conflicts.
  std::vector<BinaryRelationId> conflicts;
  std::uint64_t max_ver = 0;
  auto out_it = out_rel_idx_.find(src);
  if (out_it != out_rel_idx_.end()) {
    for (BinaryRelationId existing_id : out_it->second) {
      auto rit = relations_.find(existing_id);
      if (rit == relations_.end()) continue;
      auto& rel = rit->second;
      if (!rel.active) continue;
      if (rel.relation_type_id == rtid && rel.polarity == polarity &&
          rel.target_concept_id == tgt) {
        ++rel.support_count;
        rel.confidence = std::clamp(1.0 - (1.0 - rel.confidence) * (1.0 - 0.5 * conf), 0.05, 0.995);
        rel.evidence_weight += 1.0;
        if (exp_id != kInvalidMkbId) {
          append_bounded_id(rel.experience_ids, exp_id, kMaxLocalExpLinks);
        }
        return MkbResult<BinaryRelationId>::success(rel.relation_id);
      }
      if (rel.target_concept_id == tgt) {
        const bool same_rel_opposite = (rel.relation_type_id == rtid && rel.polarity != polarity);
        const bool incomp =
            (rel.polarity == Polarity::Affirmed && polarity == Polarity::Affirmed &&
             std::find(rtype->incompatible_rel_types.begin(), rtype->incompatible_rel_types.end(),
                       rel.relation_type_id) != rtype->incompatible_rel_types.end());
        if (same_rel_opposite || incomp) {
          conflicts.push_back(rel.relation_id);
        }
      } else if (rtype->is_functional_subject_rel && rel.relation_type_id == rtid &&
                 rel.polarity == Polarity::Affirmed && polarity == Polarity::Affirmed) {
        conflicts.push_back(rel.relation_id);
      }
    }
  }
  // Directional antisymmetry check: if A -> R -> B is antisymmetric, B -> R -> A conflicts!
  if (rtype->is_antisymmetric && src != tgt && polarity == Polarity::Affirmed) {
    auto rev_it = out_rel_idx_.find(tgt);
    if (rev_it != out_rel_idx_.end()) {
      for (BinaryRelationId rev_id : rev_it->second) {
        auto rit = relations_.find(rev_id);
        if (rit == relations_.end() || !rit->second.active) continue;
        if (rit->second.target_concept_id == src && rit->second.relation_type_id == rtid &&
            rit->second.polarity == Polarity::Affirmed) {
          conflicts.push_back(rev_id);
        }
      }
    }
  }

  BinaryRelationRecord rec;
  rec.relation_id = make_tagged_id(MkbIdNamespace::RelationInstance, next_rel_seq_++);
  rec.source_concept_id = src;
  rec.relation_type_id = rtid;
  rec.target_concept_id = tgt;
  rec.direction = RelationDirection::Forward;
  rec.polarity = polarity;
  rec.confidence = conf;
  rec.evidence_weight = 1.0;
  rec.support_count = 1;
  rec.version = max_ver + 1;
  rec.created_step = step;
  rec.provenance_kind = provenance_kind;
  rec.active = true;
  if (exp_id != kInvalidMkbId) rec.experience_ids.push_back(exp_id);

  if (!conflicts.empty()) {
    std::uint64_t cg = 0;
    for (BinaryRelationId cid : conflicts) {
      if (relations_[cid].conflict_group_id != 0) {
        cg = relations_[cid].conflict_group_id;
        break;
      }
    }
    if (cg == 0) cg = make_tagged_id(MkbIdNamespace::ConflictGroup, next_conflict_group_++);
    rec.has_conflict = true;
    rec.resolved = false;
    rec.conflict_group_id = cg;
    rec.contradiction_count = static_cast<std::uint32_t>(conflicts.size());
    for (BinaryRelationId cid : conflicts) {
      auto& old = relations_[cid];
      old.has_conflict = true;
      old.resolved = false;
      old.conflict_group_id = cg;
      ++old.contradiction_count;
    }
    if (out_conflict) *out_conflict = true;
  }

  const BinaryRelationId rid = rec.relation_id;
  relations_.emplace(rid, std::move(rec));
  out_rel_idx_[src].push_back(rid);
  in_rel_idx_[tgt].push_back(rid);
  return MkbResult<BinaryRelationId>::success(rid);
}

MkbStatus MkbConceptStore::resolve_relation_conflict(BinaryRelationId chosen_rel_id, std::uint64_t step) {
  (void)step;
  auto it = relations_.find(chosen_rel_id);
  if (it == relations_.end()) return MkbStatus::fail(MkbError::NotFound, "relation not found");
  const std::uint64_t cg = it->second.conflict_group_id;
  if (cg == 0) {
    it->second.has_conflict = false;
    it->second.resolved = true;
    return MkbStatus::success();
  }
  for (auto& [rid, rel] : relations_) {
    if (rel.conflict_group_id != cg) continue;
    if (rid == chosen_rel_id) {
      rel.active = true;
      rel.has_conflict = false;
      rel.resolved = true;
    } else {
      rel.active = false;
      rel.has_conflict = false;
      rel.resolved = true;
    }
  }
  return MkbStatus::success();
}

MkbStatus MkbConceptStore::resolve_functional_relation_conflict(BinaryConceptId src,
                                                                BinaryRelationTypeId rtid,
                                                                BinaryConceptId chosen_tgt,
                                                                std::uint64_t step) {
  (void)step;
  src = resolve_canonical_id(src);
  chosen_tgt = resolve_canonical_id(chosen_tgt);
  auto it = out_rel_idx_.find(src);
  if (it == out_rel_idx_.end()) return MkbStatus::fail(MkbError::NotFound, "source relation not found");
  BinaryRelationId chosen_id = kInvalidMkbId;
  std::uint64_t best_ver = 0;
  for (BinaryRelationId rid : it->second) {
    auto rit = relations_.find(rid);
    if (rit == relations_.end()) continue;
    if (rit->second.relation_type_id == rtid && rit->second.target_concept_id == chosen_tgt &&
        rit->second.version >= best_ver) {
      best_ver = rit->second.version;
      chosen_id = rid;
    }
  }
  if (chosen_id == kInvalidMkbId) {
    return MkbStatus::fail(MkbError::NotFound, "chosen functional relation target not found");
  }
  for (BinaryRelationId rid : it->second) {
    auto rit = relations_.find(rid);
    if (rit == relations_.end() || rit->second.relation_type_id != rtid) continue;
    if (rid == chosen_id) {
      rit->second.active = true;
      rit->second.has_conflict = false;
      rit->second.resolved = true;
    } else {
      rit->second.active = false;
      rit->second.has_conflict = false;
      rit->second.resolved = true;
    }
  }
  return MkbStatus::success();
}

const BinaryRelationRecord* MkbConceptStore::find_relation(BinaryRelationId rid) const noexcept {
  auto it = relations_.find(rid);
  return (it == relations_.end()) ? nullptr : &it->second;
}

std::vector<const BinaryRelationRecord*> MkbConceptStore::outgoing_relations(
    BinaryConceptId src, bool active_only) const {
  std::vector<const BinaryRelationRecord*> out;
  auto it = out_rel_idx_.find(resolve_canonical_id(src));
  if (it == out_rel_idx_.end()) return out;
  for (BinaryRelationId rid : it->second) {
    const auto* r = find_relation(rid);
    if (!r) continue;
    if (!active_only || r->active) out.push_back(r);
  }
  return out;
}

std::vector<const BinaryRelationRecord*> MkbConceptStore::incoming_relations(
    BinaryConceptId tgt, bool active_only) const {
  std::vector<const BinaryRelationRecord*> out;
  auto it = in_rel_idx_.find(resolve_canonical_id(tgt));
  if (it == in_rel_idx_.end()) return out;
  for (BinaryRelationId rid : it->second) {
    const auto* r = find_relation(rid);
    if (!r) continue;
    if (!active_only || r->active) out.push_back(r);
  }
  return out;
}

std::vector<BinaryConceptId> MkbConceptStore::find_concepts_with_attribute(
    BinaryAttributeId aid, bool affirmed_only) const {
  std::vector<BinaryConceptId> out;
  auto it = attr_to_concepts_.find(aid);
  if (it == attr_to_concepts_.end()) return out;
  for (BinaryConceptId cid : it->second) {
    const auto* c = find_concept(resolve_canonical_id(cid));
    if (!c || c->lifecycle != ConceptLifecycle::Active) continue;
    for (const auto& ab : c->attributes) {
      if (!ab.active || ab.attr_id != aid) continue;
      if (!affirmed_only || ab.polarity == Polarity::Affirmed) {
        out.push_back(c->concept_id);
        break;
      }
    }
  }
  return out;
}

MkbResult<BinaryExperienceId> MkbConceptStore::record_experience(BinaryExperienceRecord exp) {
  if (exp.experience_id == kInvalidMkbId) {
    exp.experience_id = make_tagged_id(MkbIdNamespace::Experience, next_exp_seq_++);
  } else {
    if (extract_id_namespace(exp.experience_id) != MkbIdNamespace::Experience) {
      ++collisions_;
      return MkbResult<BinaryExperienceId>::fail(MkbError::InvalidArgument, "wrong namespace for experience");
    }
    if (exp_id_to_pos_.find(exp.experience_id) != exp_id_to_pos_.end()) {
      ++collisions_;
      return MkbResult<BinaryExperienceId>::fail(MkbError::CollisionDetected, "experience_id collision");
    }
    const std::uint64_t seq = extract_id_sequence(exp.experience_id);
    if (seq >= next_exp_seq_) next_exp_seq_ = seq + 1;
  }
  exp.sequence_order = experiences_.size();
  const BinaryExperienceId eid = exp.experience_id;
  exp_id_to_pos_[eid] = experiences_.size();
  experiences_.push_back(std::move(exp));
  return MkbResult<BinaryExperienceId>::success(eid);
}

const BinaryExperienceRecord* MkbConceptStore::find_experience(BinaryExperienceId eid) const noexcept {
  auto it = exp_id_to_pos_.find(eid);
  if (it == exp_id_to_pos_.end() || it->second >= experiences_.size()) return nullptr;
  return &experiences_[it->second];
}

LearningUpdateSummary MkbConceptStore::ingest_experience(
    std::uint32_t source_code,
    std::uint64_t step,
    BinaryConceptId target_concept_or_zero,
    const std::vector<double>& obs_vec,
    const std::vector<double>& target_vec,
    const std::vector<std::pair<BinaryAttributeId, std::pair<AttributeValue, Polarity>>>& attrs,
    const std::vector<std::tuple<BinaryRelationTypeId, BinaryConceptId, Polarity>>& rels,
    double evidence_weight,
    double confidence,
    std::uint32_t domain_code,
    double auto_match_threshold) {
  LearningUpdateSummary sum;

  if (!is_finite_vec(obs_vec) || !is_finite_vec(target_vec)) {
    sum.ok = false;
    sum.error = MkbError::InvalidArgument;
    sum.error_message = "non-finite obs_vec or target_vec rejected";
    sum.epistemic_state = EpistemicState::Unknown;
    return sum;
  }
  if (!is_valid_positive_finite(evidence_weight) || !is_valid_unit_scalar(confidence) ||
      !std::isfinite(auto_match_threshold)) {
    sum.ok = false;
    sum.error = MkbError::InvalidArgument;
    sum.error_message = "invalid evidence_weight, confidence, or auto_match_threshold rejected";
    sum.epistemic_state = EpistemicState::Unknown;
    return sum;
  }
  for (const auto& [aid, vp] : attrs) {
    (void)aid;
    if (!is_valid_attribute_value(vp.first)) {
      sum.ok = false;
      sum.error = MkbError::InvalidArgument;
      sum.error_message = "non-finite attribute value in ingest_experience rejected";
      sum.epistemic_state = EpistemicState::Unknown;
      return sum;
    }
  }

  BinaryExperienceRecord exp;
  exp.timestamp_step = step;
  exp.source_code = source_code;
  exp.observation_vector = obs_vec;
  exp.evidence_weight = evidence_weight;
  exp.confidence = std::clamp(confidence, 0.0, 1.0);
  for (const auto& [aid, vp] : attrs) {
    exp.observed_attributes.emplace_back(aid, vp.first);
  }
  auto er = record_experience(std::move(exp));
  if (!er.ok()) {
    sum.ok = false;
    sum.error = er.status.error;
    sum.error_message = er.status.message;
    return sum;
  }
  sum.experience_id = er.value;

  BinaryConceptId cid = target_concept_or_zero;
  if (cid == kInvalidMkbId && !obs_vec.empty()) {
    const auto nn = find_nearest_concept(obs_vec, auto_match_threshold, domain_code, domain_code != 0);
    if (nn.found && !nn.ambiguous && nn.l2_dist < 0.25) {
      cid = nn.concept_id;
    }
  }
  if (cid == kInvalidMkbId || !find_concept(cid)) {
    auto cr = create_concept(step, domain_code);
    if (!cr.ok()) return sum;
    cid = cr.value;
    sum.concept_created = true;
    auto* c = find_concept_mut(cid);
    if (c) {
      c->obs_centroid = obs_vec;
      c->expected_target = target_vec;
      c->activation_count = 1;
      c->epistemic_uncertainty = std::clamp(1.0 - confidence * 0.5, 0.25, 0.95);
    }
  } else {
    cid = resolve_canonical_id(cid);
    auto* c = find_concept_mut(cid);
    if (c) {
      ++c->activation_count;
      const double alpha = std::clamp(1.0 / static_cast<double>(c->activation_count), 0.05, 0.25);
      if (c->obs_centroid.empty()) {
        c->obs_centroid = obs_vec;
      } else if (c->obs_centroid.size() == obs_vec.size()) {
        for (std::size_t i = 0; i < obs_vec.size(); ++i) {
          c->obs_centroid[i] += alpha * (obs_vec[i] - c->obs_centroid[i]);
        }
      }
      if (c->expected_target.empty()) {
        c->expected_target = target_vec;
      } else if (c->expected_target.size() == target_vec.size()) {
        for (std::size_t i = 0; i < target_vec.size(); ++i) {
          c->expected_target[i] += alpha * (target_vec[i] - c->expected_target[i]);
        }
      }
      c->last_active_step = step;
      ++c->version;
      c->epistemic_uncertainty =
          std::clamp(0.85 / std::sqrt(static_cast<double>(c->activation_count)), 0.05, 1.0);
      sum.concept_updated = true;
    }
  }
  sum.concept_id = cid;
  if (auto* exp_mut = (exp_id_to_pos_.count(sum.experience_id)
                           ? &experiences_[exp_id_to_pos_[sum.experience_id]]
                           : nullptr)) {
    exp_mut->related_concept_ids.push_back(cid);
    exp_mut->produced_delta_ids.push_back(cid);
  }

  for (const auto& [aid, vp] : attrs) {
    bool conflict = false, reinforced = false;
    auto st = assert_attribute(cid, aid, vp.first, vp.second, confidence, step, sum.experience_id,
                               &conflict, &reinforced);
    if (st.ok()) {
      if (reinforced) ++sum.attributes_reinforced;
      else ++sum.attributes_added;
      if (conflict) {
        ++sum.conflicts_detected;
        ++sum.revisions_created;
      }
    }
  }

  for (const auto& [rtid, tgt, pol] : rels) {
    bool conflict = false;
    auto rr = assert_relation(cid, rtid, tgt, confidence, step, 1, pol, sum.experience_id, &conflict);
    if (rr.ok()) {
      ++sum.relations_added;
      if (conflict) ++sum.conflicts_detected;
      if (auto* exp_mut = (exp_id_to_pos_.count(sum.experience_id)
                               ? &experiences_[exp_id_to_pos_[sum.experience_id]]
                               : nullptr)) {
        exp_mut->produced_delta_ids.push_back(rr.value);
      }
    }
  }

  sum.epistemic_state = evaluate_epistemic_state(cid);
  return sum;
}

MkbStatus MkbConceptStore::record_consolidation_anchor(BinaryConceptId cid,
                                                       double confidence,
                                                       std::size_t support_count,
                                                       double stability_score,
                                                       std::uint64_t step,
                                                       const std::vector<uint64_t>& dam_ids) {
  cid = resolve_canonical_id(cid);
  ConceptRecord* rec = find_concept_mut(cid);
  if (!rec) return MkbStatus::fail(MkbError::NotFound, "concept not found");
  for (std::uint64_t did : dam_ids) {
    (void)link_dam_record(cid, did);
  }
  BinaryExperienceRecord exp;
  exp.timestamp_step = step;
  exp.source_code = 0xC001U;  // Consolidation subsystem binary source tag
  exp.related_concept_ids.push_back(cid);
  exp.observation_vector = rec->obs_centroid;
  exp.evidence_weight = static_cast<double>(std::max<std::size_t>(1, support_count));
  exp.confidence = std::clamp(confidence * stability_score, 0.05, 0.99);
  exp.provenance_kind = 3;  // consolidated
  auto er = record_experience(std::move(exp));
  if (!er.ok()) return er.status;
  append_bounded_id(rec->experience_ids, er.value, kMaxLocalExpLinks);
  rec->activation_count += static_cast<std::uint64_t>(support_count);
  rec->epistemic_uncertainty =
      std::min(rec->epistemic_uncertainty, std::clamp(1.0 - confidence * stability_score, 0.05, 0.90));
  rec->last_active_step = std::max(rec->last_active_step, step);
  ++rec->version;
  return MkbStatus::success();
}

CompositionResult MkbConceptStore::compose_concepts(
    BinaryConceptId concept_a,
    BinaryRelationTypeId rel_type,
    BinaryConceptId concept_b,
    bool persist_if_novel,
    std::uint64_t step,
    const std::vector<double>& empirical_obs_opt,
    const std::vector<double>& empirical_target_opt) {
  CompositionResult res;
  concept_a = resolve_canonical_id(concept_a);
  concept_b = resolve_canonical_id(concept_b);
  const auto* ca = find_concept(concept_a);
  const auto* cb = find_concept(concept_b);
  const auto* rt = find_relation_type(rel_type);
  if (!ca || !cb || !rt) {
    res.status = MkbStatus::fail(MkbError::NotFound, "missing concept or relation type for composition");
    res.epistemic_state = EpistemicState::Unknown;
    return res;
  }

  // Detect whether this exact directed triple was already memorized/stored directly OR already composed.
  bool memorized = false;
  for (const auto* r : outgoing_relations(concept_a, true)) {
    if (r->relation_type_id == rel_type && r->target_concept_id == concept_b &&
        r->polarity == Polarity::Affirmed) {
      memorized = true;
      break;
    }
  }
  if (!memorized) {
    for (const auto& [cid, rec] : concepts_) {
      (void)cid;
      if (rec.lifecycle == ConceptLifecycle::Active && rec.is_composed &&
          rec.composition_relation_type == rel_type &&
          rec.composition_components.size() == 2 &&
          rec.composition_components[0] == concept_a &&
          rec.composition_components[1] == concept_b) {
        memorized = true;
        res.composed_concept_id = rec.concept_id;
        break;
      }
    }
  }
  res.is_novel = !memorized;

  // Inherit essential & affirmed attributes from concept_a (primary) and concept_b (modifier/target),
  // preserving explicit conflicts/negations rather than silently overriding them.
  std::unordered_map<BinaryAttributeId, std::size_t> attr_pos;
  for (const auto& ab : ca->attributes) {
    if (!ab.active) continue;
    ConceptAttributeBinding copy = ab;
    copy.confidence *= 0.92;
    copy.uncertainty = std::clamp(1.0 - copy.confidence, 0.05, 1.0);
    attr_pos[copy.attr_id] = res.inherited_attributes.size();
    res.inherited_attributes.push_back(std::move(copy));
  }
  for (const auto& ab : cb->attributes) {
    if (!ab.active) continue;
    auto it = attr_pos.find(ab.attr_id);
    if (it == attr_pos.end()) {
      ConceptAttributeBinding copy = ab;
      copy.confidence *= 0.85;
      copy.uncertainty = std::clamp(1.0 - copy.confidence, 0.05, 1.0);
      attr_pos[copy.attr_id] = res.inherited_attributes.size();
      res.inherited_attributes.push_back(std::move(copy));
    } else {
      auto& existing = res.inherited_attributes[it->second];
      if (existing.polarity != ab.polarity || !existing.value.equals_semantic(ab.value)) {
        existing.has_conflict = true;
        existing.uncertainty = std::max(existing.uncertainty, 0.65);
      }
    }
  }

  // Derive relation closure via transitivity and explicit binary composition rules (R1 o R2 -> R3).
  res.derived_relations.emplace_back(rel_type, concept_b);
  for (const auto* r2 : outgoing_relations(concept_b, true)) {
    if (r2->polarity != Polarity::Affirmed) continue;
    if (rt->is_transitive && r2->relation_type_id == rel_type && r2->target_concept_id != concept_a) {
      res.derived_relations.emplace_back(rel_type, r2->target_concept_id);
    }
    for (const auto& rule : rt->compositions) {
      if (rule.second_rel_type == r2->relation_type_id && r2->target_concept_id != concept_a) {
        res.derived_relations.emplace_back(rule.composed_rel_type, r2->target_concept_id);
      }
    }
  }

  // Predict numeric feature state by combining component centroids (grounded numeric prediction).
  const bool obs_a_fin = is_finite_vec(ca->obs_centroid);
  const bool obs_b_fin = is_finite_vec(cb->obs_centroid);
  if (!obs_a_fin || !obs_b_fin) {
    res.status = MkbStatus::fail(MkbError::InvalidState,
                                 "non-finite component obs_centroid in compose_concepts");
    res.epistemic_state = EpistemicState::Unknown;
    return res;
  }
  const bool tgt_a_fin = is_finite_vec(ca->expected_target);
  const bool tgt_b_fin = is_finite_vec(cb->expected_target);
  if (!tgt_a_fin || !tgt_b_fin) {
    res.status = MkbStatus::fail(MkbError::InvalidState,
                                 "non-finite component expected_target in compose_concepts");
    res.epistemic_state = EpistemicState::Unknown;
    return res;
  }
  if (!ca->obs_centroid.empty() && ca->obs_centroid.size() == cb->obs_centroid.size()) {
    res.expected_obs_state.resize(ca->obs_centroid.size(), 0.0);
    for (std::size_t i = 0; i < ca->obs_centroid.size(); ++i) {
      const double v = 0.6 * ca->obs_centroid[i] + 0.4 * cb->obs_centroid[i];
      if (!std::isfinite(v)) {
        res.status = MkbStatus::fail(MkbError::InvalidState,
                                     "overflow in composed expected_obs_state");
        res.epistemic_state = EpistemicState::Unknown;
        return res;
      }
      res.expected_obs_state[i] = v;
    }
  } else if (!ca->obs_centroid.empty()) {
    res.expected_obs_state = ca->obs_centroid;
  } else {
    res.expected_obs_state = cb->obs_centroid;
  }
  if (!ca->expected_target.empty() && ca->expected_target.size() == cb->expected_target.size()) {
    res.expected_target_state.resize(ca->expected_target.size(), 0.0);
    for (std::size_t i = 0; i < ca->expected_target.size(); ++i) {
      const double v = 0.6 * ca->expected_target[i] + 0.4 * cb->expected_target[i];
      if (!std::isfinite(v)) {
        res.status = MkbStatus::fail(MkbError::InvalidState,
                                     "overflow in composed expected_target_state");
        res.epistemic_state = EpistemicState::Unknown;
        return res;
      }
      res.expected_target_state[i] = v;
    }
  } else if (!ca->expected_target.empty()) {
    res.expected_target_state = ca->expected_target;
  } else {
    res.expected_target_state = cb->expected_target;
  }

  // Empirical verification if ground-truth observation/target provided.
  if (!empirical_obs_opt.empty() && empirical_obs_opt.size() == res.expected_obs_state.size()) {
    if (is_finite_vec(empirical_obs_opt)) {
      const double dist = vec_l2(empirical_obs_opt, res.expected_obs_state);
      if (std::isfinite(dist)) {
        res.empirical_mse = (dist * dist) / static_cast<double>(empirical_obs_opt.size());
        res.empirically_verified = std::isfinite(res.empirical_mse) && (res.empirical_mse <= 0.15);
      }
    }
  } else if (!empirical_target_opt.empty() && empirical_target_opt.size() == res.expected_target_state.size()) {
    if (is_finite_vec(empirical_target_opt)) {
      const double dist = vec_l2(empirical_target_opt, res.expected_target_state);
      if (std::isfinite(dist)) {
        res.empirical_mse = (dist * dist) / static_cast<double>(empirical_target_opt.size());
        res.empirically_verified = std::isfinite(res.empirical_mse) && (res.empirical_mse <= 0.15);
      }
    }
  }

  bool any_conflict = false;
  for (const auto& ab : res.inherited_attributes) {
    if (ab.has_conflict) any_conflict = true;
  }
  const double ua = std::isfinite(ca->epistemic_uncertainty) ? ca->epistemic_uncertainty : 1.0;
  const double ub = std::isfinite(cb->epistemic_uncertainty) ? cb->epistemic_uncertainty : 1.0;
  const double base_unc = std::clamp(0.5 * (ua + ub) +
                                         (res.is_novel ? 0.12 : 0.0) +
                                         (any_conflict ? 0.25 : 0.0),
                                     0.05, 1.0);
  res.epistemic_uncertainty = base_unc;
  if (any_conflict) {
    res.epistemic_state = EpistemicState::Contradictory;
  } else if (base_unc < 0.45) {
    res.epistemic_state = EpistemicState::Known;
  } else if (base_unc < 0.72) {
    res.epistemic_state = EpistemicState::WeakEvidence;
  } else {
    res.epistemic_state = EpistemicState::InsufficientInfo;
  }

  if (persist_if_novel && res.is_novel) {
    auto cr = create_concept(step, ca->domain_code);
    if (cr.ok()) {
      res.composed_concept_id = cr.value;
      auto* comp = find_concept_mut(cr.value);
      if (comp) {
        comp->is_composed = true;
        comp->composition_components = {concept_a, concept_b};
        comp->composition_relation_type = rel_type;
        comp->obs_centroid = res.expected_obs_state;
        comp->expected_target = res.expected_target_state;
        comp->epistemic_uncertainty = res.epistemic_uncertainty;
        comp->activation_count = 1;
      }
      for (const auto& ab : res.inherited_attributes) {
        (void)assert_attribute(cr.value, ab.attr_id, ab.value, ab.polarity, ab.confidence, step);
      }
      for (const auto& [drt, dtgt] : res.derived_relations) {
        (void)assert_relation(cr.value, drt, dtgt, std::clamp(1.0 - res.epistemic_uncertainty, 0.2, 0.9),
                              step, 2);
      }
    }
  }
  res.status = MkbStatus::success();
  return res;
}

ContradictionSummary MkbConceptStore::evaluate_contradiction_status(BinaryConceptId cid) const {
  ContradictionSummary sum;
  const auto* c = find_concept(resolve_canonical_id(cid));
  if (!c) {
    sum.status = ContradictionStatus::InvalidEvidence;
    sum.conflict_severity = 1.0;
    return sum;
  }
  if (!is_finite_vec(c->obs_centroid) || !is_finite_vec(c->latent_centroid) ||
      !is_finite_vec(c->expected_target) || !std::isfinite(c->radius_ema) ||
      !std::isfinite(c->epistemic_uncertainty)) {
    sum.status = ContradictionStatus::InvalidEvidence;
    sum.conflict_severity = 1.0;
    return sum;
  }

  auto push_unique = [](std::vector<std::uint64_t>& vec, std::uint64_t v) {
    if (v != 0 && std::find(vec.begin(), vec.end(), v) == vec.end()) {
      vec.push_back(v);
    }
  };

  std::size_t active_attrs = 0;
  std::size_t active_rels = 0;
  bool any_invalid = false;
  bool any_weak_conflict = false;
  bool any_direct_conflict = false;
  bool any_unresolved_conflict = false;
  std::vector<std::uint32_t> source_codes;
  std::vector<std::uint64_t> group_attr_counts;

  struct GroupStats {
    std::uint64_t gid = 0;
    double max_conf = 0.0;
    double second_conf = 0.0;
    std::uint32_t max_sup = 0;
    std::uint32_t min_sup = std::numeric_limits<std::uint32_t>::max();
    std::size_t members = 0;
    bool has_direct_polarity = false;
    bool has_unresolved_rel = false;
    std::vector<std::uint64_t> eids;
  };
  std::vector<GroupStats> groups;
  auto get_group = [&](std::uint64_t gid) -> GroupStats& {
    for (auto& g : groups) {
      if (g.gid == gid) return g;
    }
    GroupStats ng;
    ng.gid = gid;
    groups.push_back(std::move(ng));
    return groups.back();
  };

  for (const auto& ab : c->attributes) {
    if (!ab.active) continue;
    ++active_attrs;
    if (!std::isfinite(ab.confidence) || !std::isfinite(ab.uncertainty) ||
        !is_valid_attribute_value(ab.value)) {
      any_invalid = true;
      continue;
    }
    if (ab.has_conflict) {
      ++sum.conflicting_attributes;
      const std::uint64_t gid = (ab.conflict_group_id != 0) ? ab.conflict_group_id : ab.attr_id;
      push_unique(sum.conflict_group_ids, gid);
      auto& g = get_group(gid);
      ++g.members;
      if (ab.confidence >= g.max_conf) {
        g.second_conf = g.max_conf;
        g.max_conf = ab.confidence;
      } else if (ab.confidence > g.second_conf) {
        g.second_conf = ab.confidence;
      }
      g.max_sup = std::max(g.max_sup, ab.support_count);
      g.min_sup = std::min(g.min_sup, ab.support_count);
      if (ab.polarity == Polarity::Negated) g.has_direct_polarity = true;
      for (BinaryExperienceId eid : ab.experience_ids) {
        push_unique(sum.provenance_experience_ids, eid);
        push_unique(g.eids, eid);
        if (const auto* exp = find_experience(eid)) {
          if (std::find(source_codes.begin(), source_codes.end(), exp->source_code) ==
              source_codes.end()) {
            source_codes.push_back(exp->source_code);
          }
        }
      }
    }
  }

  for (const auto* r : outgoing_relations(c->concept_id, true)) {
    ++active_rels;
    if (!std::isfinite(r->confidence) || !std::isfinite(r->evidence_weight)) {
      any_invalid = true;
      continue;
    }
    if (r->has_conflict && !r->resolved) {
      ++sum.conflicting_relations;
      const std::uint64_t gid = (r->conflict_group_id != 0) ? r->conflict_group_id : r->relation_id;
      push_unique(sum.conflict_group_ids, gid);
      auto& g = get_group(gid);
      ++g.members;
      g.has_unresolved_rel = true;
      if (r->confidence >= g.max_conf) {
        g.second_conf = g.max_conf;
        g.max_conf = r->confidence;
      } else if (r->confidence > g.second_conf) {
        g.second_conf = r->confidence;
      }
      g.max_sup = std::max(g.max_sup, r->support_count);
      g.min_sup = std::min(g.min_sup, r->support_count);
      if (r->polarity == Polarity::Negated) g.has_direct_polarity = true;
      for (BinaryExperienceId eid : r->experience_ids) {
        push_unique(sum.provenance_experience_ids, eid);
        push_unique(g.eids, eid);
        if (const auto* exp = find_experience(eid)) {
          if (std::find(source_codes.begin(), source_codes.end(), exp->source_code) ==
              source_codes.end()) {
            source_codes.push_back(exp->source_code);
          }
        }
      }
      const std::uint32_t pk_tag = 0x80000000U | static_cast<std::uint32_t>(r->provenance_kind);
      if (std::find(source_codes.begin(), source_codes.end(), pk_tag) == source_codes.end()) {
        source_codes.push_back(pk_tag);
      }
    }
  }

  if (any_invalid) {
    sum.status = ContradictionStatus::InvalidEvidence;
    sum.conflict_severity = 1.0;
    return sum;
  }

  sum.unresolved_groups = groups.size();
  sum.distinct_sources = std::max(source_codes.size(), sum.provenance_experience_ids.size());

  double max_sev = 0.0;
  for (const auto& g : groups) {
    const double dissent_conf = (g.members >= 2) ? g.second_conf : g.max_conf;
    const double dominant_conf = g.max_conf;
    const double sup_ratio = (g.max_sup > 0 && g.min_sup != std::numeric_limits<std::uint32_t>::max())
                                 ? static_cast<double>(g.min_sup) / static_cast<double>(g.max_sup)
                                 : 1.0;
    const bool is_weak_dissent =
        (g.members >= 2 && dissent_conf < 0.35 && dominant_conf >= 0.70 &&
         g.max_sup >= 2 * std::max<std::uint32_t>(1, g.min_sup));
    if (is_weak_dissent) {
      any_weak_conflict = true;
      max_sev = std::max(max_sev, std::clamp(0.30 * dissent_conf / std::max(0.05, dominant_conf), 0.05, 0.35));
    } else if (g.members >= 2 && (dissent_conf >= 0.45 || g.has_direct_polarity || g.has_unresolved_rel)) {
      any_direct_conflict = true;
      const double sev = std::clamp(0.55 + 0.45 * std::min(1.0, dissent_conf / std::max(0.05, dominant_conf)) *
                                               std::max(0.35, sup_ratio),
                                    0.55, 1.0);
      max_sev = std::max(max_sev, sev);
    } else if (g.members > 0) {
      any_unresolved_conflict = true;
      max_sev = std::max(max_sev, 0.50);
    }
  }
  sum.conflict_severity = max_sev;

  if (groups.empty()) {
    if (c->activation_count == 0 && active_attrs == 0 && active_rels == 0) {
      sum.status = ContradictionStatus::InsufficientEvidence;
    } else {
      sum.status = ContradictionStatus::None;
    }
  } else if (source_codes.size() >= 2 && (any_direct_conflict || any_unresolved_conflict)) {
    sum.status = ContradictionStatus::MultiSource;
  } else if (groups.size() >= 2 && (any_direct_conflict || any_unresolved_conflict)) {
    sum.status = ContradictionStatus::MultiSource;
  } else if (any_direct_conflict) {
    sum.status = ContradictionStatus::Direct;
  } else if (any_unresolved_conflict) {
    sum.status = ContradictionStatus::Unresolved;
  } else if (any_weak_conflict) {
    sum.status = ContradictionStatus::Weak;
  }
  (void)group_attr_counts;
  return sum;
}

EpistemicState MkbConceptStore::evaluate_epistemic_state(BinaryConceptId cid,
                                                         double* out_uncertainty) const {
  const auto* c = find_concept(resolve_canonical_id(cid));
  if (!c) {
    if (out_uncertainty) *out_uncertainty = 1.0;
    return EpistemicState::Unknown;
  }
  const ContradictionSummary cs = evaluate_contradiction_status(c->concept_id);
  if (cs.status == ContradictionStatus::InvalidEvidence) {
    if (out_uncertainty) *out_uncertainty = 1.0;
    return EpistemicState::Unknown;
  }
  if (is_blocking_contradiction(cs.status)) {
    if (out_uncertainty) {
      const double base_u = std::isfinite(c->epistemic_uncertainty) ? c->epistemic_uncertainty : 0.65;
      *out_uncertainty = std::clamp(std::max(0.60, std::max(base_u, cs.conflict_severity)), 0.0, 1.0);
    }
    return EpistemicState::Contradictory;
  }
  std::size_t active_attrs = 0;
  double conf_sum = 0.0;
  for (const auto& ab : c->attributes) {
    if (!ab.active) continue;
    ++active_attrs;
    conf_sum += ab.confidence;
  }
  const double mean_attr_conf = (active_attrs > 0) ? (conf_sum / static_cast<double>(active_attrs)) : 0.0;
  const double base_u = std::isfinite(c->epistemic_uncertainty) ? c->epistemic_uncertainty : 1.0;
  double unc = (active_attrs > 0)
                   ? std::clamp(0.5 * base_u + 0.5 * (1.0 - mean_attr_conf), 0.05, 1.0)
                   : std::clamp(base_u, 0.05, 1.0);
  if (cs.status == ContradictionStatus::Weak) {
    unc = std::clamp(unc + 0.10, 0.05, 1.0);
  }
  if (out_uncertainty) *out_uncertainty = unc;
  if (c->activation_count == 0 && active_attrs == 0) return EpistemicState::InsufficientInfo;
  if (unc <= 0.45 && (c->activation_count >= 2 || active_attrs >= 2)) return EpistemicState::Known;
  if (unc <= 0.72) return EpistemicState::WeakEvidence;
  return EpistemicState::InsufficientInfo;
}

MkbConceptStore::NearestConcept MkbConceptStore::find_nearest_concept(
    const std::vector<double>& obs_query,
    double min_cosine,
    std::uint32_t domain_code,
    bool filter_domain) const {
  NearestConcept out;
  if (obs_query.empty() || !is_finite_vec(obs_query) || !std::isfinite(min_cosine)) return out;
  double best_cos = -2.0, second_cos = -2.0, best_l2 = std::numeric_limits<double>::infinity();
  BinaryConceptId best_id = kInvalidMkbId;
  for (const auto& [cid, rec] : concepts_) {
    if (rec.lifecycle != ConceptLifecycle::Active) continue;
    if (filter_domain && rec.domain_code != domain_code) continue;
    if (rec.obs_centroid.size() != obs_query.size()) continue;
    if (!is_finite_vec(rec.obs_centroid)) continue;
    const double cos = vec_cosine(obs_query, rec.obs_centroid);
    const double l2 = vec_l2(obs_query, rec.obs_centroid);
    if (!std::isfinite(cos) || !std::isfinite(l2)) continue;
    if (cos > best_cos || (cos == best_cos && cid < best_id)) {
      second_cos = best_cos;
      best_cos = cos;
      best_l2 = l2;
      best_id = cid;
    } else if (cos > second_cos) {
      second_cos = cos;
    }
  }
  if (best_id != kInvalidMkbId && best_cos >= min_cosine) {
    out.found = true;
    out.concept_id = best_id;
    out.cosine = best_cos;
    out.second_cosine = (second_cos > -1.5) ? second_cos : 0.0;
    out.margin = best_cos - out.second_cosine;
    out.l2_dist = best_l2;
    out.ambiguous = (second_cos >= min_cosine && out.margin < 0.05);
  }
  return out;
}

MkbStoreStats MkbConceptStore::compute_stats() const noexcept {
  MkbStoreStats st;
  st.concept_count = concepts_.size();
  st.attribute_schema_count = attr_schemas_.size();
  st.relation_type_count = rel_types_.size();
  st.relation_instance_count = relations_.size();
  st.experience_count = experiences_.size();
  st.collision_count = collisions_;

  std::size_t ram = sizeof(MkbConceptStore);
  std::size_t meta = 0;
  std::size_t idx = 0;

  for (const auto& [cid, c] : concepts_) {
    if (c.lifecycle == ConceptLifecycle::Active) ++st.active_concept_count;
    ram += sizeof(ConceptRecord) + 48;
    ram += c.obs_centroid.capacity() * sizeof(double);
    ram += c.latent_centroid.capacity() * sizeof(double);
    ram += c.expected_target.capacity() * sizeof(double);
    ram += c.dam_record_ids.capacity() * sizeof(std::uint64_t);
    ram += c.experience_ids.capacity() * sizeof(std::uint64_t);
    ram += c.composition_components.capacity() * sizeof(BinaryConceptId);
    meta += 64;  // version, lifecycle, uncertainty, timestamps
    for (const auto& ab : c.attributes) {
      ++st.attribute_binding_count;
      if (ab.has_conflict && ab.active) ++st.conflict_count;
      ram += sizeof(ConceptAttributeBinding) + ab.value.estimated_ram_bytes() +
             ab.experience_ids.capacity() * sizeof(BinaryExperienceId);
      meta += 40;
    }
  }
  for (const auto& [aid, sc] : attr_schemas_) {
    (void)aid; (void)sc;
    ram += sizeof(BinaryAttributeSchema) + 48;
    meta += 16;
  }
  for (const auto& [rtid, rt] : rel_types_) {
    (void)rtid;
    ram += sizeof(BinaryRelationType) + 48 +
           rt.incompatible_rel_types.capacity() * sizeof(BinaryRelationTypeId) +
           rt.compositions.capacity() * sizeof(BinaryCompositionRule);
  }
  for (const auto& [rid, r] : relations_) {
    (void)rid;
    if (r.has_conflict && r.active) ++st.conflict_count;
    ram += sizeof(BinaryRelationRecord) + 48 + r.experience_ids.capacity() * sizeof(BinaryExperienceId);
    meta += 40;
  }
  for (const auto& e : experiences_) {
    ram += sizeof(BinaryExperienceRecord) +
           e.context_concept_ids.capacity() * sizeof(BinaryConceptId) +
           e.related_concept_ids.capacity() * sizeof(BinaryConceptId) +
           e.observation_vector.capacity() * sizeof(double) +
           e.produced_delta_ids.capacity() * sizeof(std::uint64_t);
    for (const auto& [aid, av] : e.observed_attributes) {
      (void)aid;
      ram += sizeof(BinaryAttributeId) + av.estimated_ram_bytes();
    }
    meta += 48;
  }

  // Honest index RAM accounting (all unordered_map buckets/nodes & adjacency vectors).
  idx += proto_to_concept_.size() * 64;
  idx += vsa_hash_to_concept_.size() * 64;
  idx += exp_id_to_pos_.size() * 64;
  for (const auto& [k, v] : out_rel_idx_) {
    (void)k;
    idx += 64 + v.capacity() * sizeof(BinaryRelationId);
  }
  for (const auto& [k, v] : in_rel_idx_) {
    (void)k;
    idx += 64 + v.capacity() * sizeof(BinaryRelationId);
  }
  for (const auto& [k, v] : attr_to_concepts_) {
    (void)k;
    idx += 64 + v.capacity() * sizeof(BinaryConceptId);
  }

  st.estimated_ram_bytes = ram + idx;
  st.estimated_index_ram_bytes = idx;
  st.estimated_metadata_ram_bytes = meta;
  return st;
}

void MkbConceptStore::rebuild_indices() {
  proto_to_concept_.clear();
  vsa_hash_to_concept_.clear();
  out_rel_idx_.clear();
  in_rel_idx_.clear();
  attr_to_concepts_.clear();
  exp_id_to_pos_.clear();

  for (const auto& [cid, c] : concepts_) {
    if (c.lifecycle == ConceptLifecycle::Active) {
      if (c.has_prototype_link) proto_to_concept_[c.prototype_id] = cid;
      if (c.vsa_symbol_hash != 0) vsa_hash_to_concept_[c.vsa_symbol_hash] = cid;
    }
    for (const auto& ab : c.attributes) {
      auto& vec = attr_to_concepts_[ab.attr_id];
      if (std::find(vec.begin(), vec.end(), cid) == vec.end()) vec.push_back(cid);
    }
  }
  for (const auto& [rid, r] : relations_) {
    out_rel_idx_[r.source_concept_id].push_back(rid);
    in_rel_idx_[r.target_concept_id].push_back(rid);
  }
  for (std::size_t i = 0; i < experiences_.size(); ++i) {
    exp_id_to_pos_[experiences_[i].experience_id] = i;
  }
}

void MkbConceptStore::clear() {
  concepts_.clear();
  attr_schemas_.clear();
  rel_types_.clear();
  relations_.clear();
  experiences_.clear();
  proto_to_concept_.clear();
  vsa_hash_to_concept_.clear();
  out_rel_idx_.clear();
  in_rel_idx_.clear();
  attr_to_concepts_.clear();
  exp_id_to_pos_.clear();
  next_concept_seq_ = 1;
  next_attr_seq_ = 1;
  next_rel_type_seq_ = 1;
  next_rel_seq_ = 1;
  next_exp_seq_ = 1;
  next_conflict_group_ = 1;
  collisions_ = 0;
}

std::vector<std::uint8_t> MkbConceptStore::serialize_binary(bool strip_token_payloads,
                                                            bool include_experiences) const {
  BinaryWriter w;
  w.write_u16(schema_version_);
  w.write_varuint(next_concept_seq_);
  w.write_varuint(next_attr_seq_);
  w.write_varuint(next_rel_type_seq_);
  w.write_varuint(next_rel_seq_);
  w.write_varuint(next_exp_seq_);
  w.write_varuint(next_conflict_group_);
  w.write_varuint(collisions_);

  // Sorted attribute schemas
  std::vector<BinaryAttributeId> attr_ids;
  attr_ids.reserve(attr_schemas_.size());
  for (const auto& [id, sc] : attr_schemas_) {
    (void)sc;
    attr_ids.push_back(id);
  }
  std::sort(attr_ids.begin(), attr_ids.end());
  w.write_varuint(static_cast<std::uint64_t>(attr_ids.size()));
  for (BinaryAttributeId aid : attr_ids) {
    const auto& sc = attr_schemas_.at(aid);
    w.write_varuint(sc.attr_id);
    w.write_u8(static_cast<std::uint8_t>(sc.expected_kind));
    w.write_u16(sc.schema_version);
    w.write_varuint(sc.created_step);
    w.write_bool(sc.default_essential_candidate);
    w.write_varint(sc.feature_dim_hint);
  }

  // Sorted relation types
  std::vector<BinaryRelationTypeId> rt_ids;
  rt_ids.reserve(rel_types_.size());
  for (const auto& [id, rt] : rel_types_) {
    (void)rt;
    rt_ids.push_back(id);
  }
  std::sort(rt_ids.begin(), rt_ids.end());
  w.write_varuint(static_cast<std::uint64_t>(rt_ids.size()));
  for (BinaryRelationTypeId rtid : rt_ids) {
    const auto& rt = rel_types_.at(rtid);
    w.write_varuint(rt.rel_type_id);
    w.write_bool(rt.is_transitive);
    w.write_bool(rt.is_symmetric);
    w.write_bool(rt.is_antisymmetric);
    w.write_bool(rt.is_reflexive);
    w.write_bool(rt.is_functional_subject_rel);
    w.write_varuint(rt.inverse_rel_type);
    w.write_varuint(static_cast<std::uint64_t>(rt.incompatible_rel_types.size()));
    for (BinaryRelationTypeId inc : rt.incompatible_rel_types) w.write_varuint(inc);
    w.write_varuint(static_cast<std::uint64_t>(rt.compositions.size()));
    for (const auto& cr : rt.compositions) {
      w.write_varuint(cr.second_rel_type);
      w.write_varuint(cr.composed_rel_type);
      w.write_f64(cr.confidence_decay);
      w.write_bool(cr.preserves_causal_order);
    }
    w.write_u16(rt.schema_version);
  }

  // Sorted concepts (ZERO raw strings!)
  std::vector<BinaryConceptId> c_ids;
  c_ids.reserve(concepts_.size());
  for (const auto& [id, c] : concepts_) {
    (void)c;
    c_ids.push_back(id);
  }
  std::sort(c_ids.begin(), c_ids.end());
  w.write_varuint(static_cast<std::uint64_t>(c_ids.size()));
  for (BinaryConceptId cid : c_ids) {
    const auto& c = concepts_.at(cid);
    w.write_varuint(c.concept_id);
    w.write_u16(c.schema_version);
    w.write_varuint(c.version);
    w.write_u8(static_cast<std::uint8_t>(c.lifecycle));
    w.write_varuint(c.merged_into_id);
    w.write_f64_vec(c.obs_centroid);
    w.write_f64_vec(c.latent_centroid);
    w.write_f64_vec(c.expected_target);
    w.write_f64(c.radius_ema);
    w.write_f64(c.epistemic_uncertainty);
    w.write_varuint(c.activation_count);
    w.write_varuint(c.created_step);
    w.write_varuint(c.last_active_step);
    w.write_bool(c.has_prototype_link);
    w.write_varuint(static_cast<std::uint64_t>(c.prototype_id));
    w.write_u64(c.vsa_symbol_hash);
    w.write_varuint(static_cast<std::uint64_t>(c.dam_record_ids.size()));
    for (std::uint64_t d : c.dam_record_ids) w.write_varuint(d);
    w.write_varuint(static_cast<std::uint64_t>(c.experience_ids.size()));
    for (std::uint64_t e : c.experience_ids) w.write_varuint(e);
    w.write_bool(c.is_composed);
    w.write_varuint(static_cast<std::uint64_t>(c.composition_components.size()));
    for (BinaryConceptId cc : c.composition_components) w.write_varuint(cc);
    w.write_varuint(c.composition_relation_type);
    w.write_varuint(c.domain_code);
    w.write_varuint(static_cast<std::uint64_t>(c.attributes.size()));
    for (const auto& ab : c.attributes) {
      w.write_varuint(ab.attr_id);
      ab.value.write_binary(w, strip_token_payloads);
      w.write_u8(static_cast<std::uint8_t>(ab.polarity));
      w.write_u8(static_cast<std::uint8_t>(ab.essentiality));
      w.write_f64(ab.confidence);
      w.write_f64(ab.uncertainty);
      w.write_varuint(ab.support_count);
      w.write_varuint(ab.contradiction_count);
      w.write_varuint(ab.version);
      w.write_varuint(ab.valid_from_step);
      w.write_varuint(ab.superseded_by_version);
      w.write_varuint(ab.conflict_group_id);
      w.write_bool(ab.active);
      w.write_bool(ab.has_conflict);
      w.write_varuint(static_cast<std::uint64_t>(ab.experience_ids.size()));
      for (BinaryExperienceId eid : ab.experience_ids) w.write_varuint(eid);
    }
  }

  // Sorted relations
  std::vector<BinaryRelationId> r_ids;
  r_ids.reserve(relations_.size());
  for (const auto& [id, r] : relations_) {
    (void)r;
    r_ids.push_back(id);
  }
  std::sort(r_ids.begin(), r_ids.end());
  w.write_varuint(static_cast<std::uint64_t>(r_ids.size()));
  for (BinaryRelationId rid : r_ids) {
    const auto& r = relations_.at(rid);
    w.write_varuint(r.relation_id);
    w.write_varuint(r.source_concept_id);
    w.write_varuint(r.relation_type_id);
    w.write_varuint(r.target_concept_id);
    w.write_u8(static_cast<std::uint8_t>(r.direction));
    w.write_u8(static_cast<std::uint8_t>(r.polarity));
    w.write_f64(r.confidence);
    w.write_f64(r.evidence_weight);
    w.write_varuint(r.support_count);
    w.write_varuint(r.contradiction_count);
    w.write_varuint(r.version);
    w.write_varuint(r.created_step);
    w.write_varuint(r.conflict_group_id);
    w.write_u8(r.provenance_kind);
    w.write_bool(r.active);
    w.write_bool(r.has_conflict);
    w.write_bool(r.resolved);
    w.write_varuint(static_cast<std::uint64_t>(r.experience_ids.size()));
    for (BinaryExperienceId eid : r.experience_ids) w.write_varuint(eid);
  }

  // Experiences (optional)
  if (include_experiences) {
    w.write_varuint(static_cast<std::uint64_t>(experiences_.size()));
    for (const auto& e : experiences_) {
      w.write_varuint(e.experience_id);
      w.write_varuint(e.sequence_order);
      w.write_varuint(e.timestamp_step);
      w.write_varuint(e.source_code);
      w.write_varuint(static_cast<std::uint64_t>(e.context_concept_ids.size()));
      for (BinaryConceptId cid : e.context_concept_ids) w.write_varuint(cid);
      w.write_varuint(static_cast<std::uint64_t>(e.related_concept_ids.size()));
      for (BinaryConceptId cid : e.related_concept_ids) w.write_varuint(cid);
      w.write_f64_vec(e.observation_vector);
      w.write_varuint(static_cast<std::uint64_t>(e.observed_attributes.size()));
      for (const auto& [aid, av] : e.observed_attributes) {
        w.write_varuint(aid);
        av.write_binary(w, strip_token_payloads);
      }
      w.write_varuint(static_cast<std::uint64_t>(e.produced_delta_ids.size()));
      for (std::uint64_t d : e.produced_delta_ids) w.write_varuint(d);
      w.write_f64(e.evidence_weight);
      w.write_f64(e.confidence);
      w.write_varuint(e.version);
      w.write_u8(e.provenance_kind);
    }
  } else {
    w.write_varuint(0ULL);
  }

  std::uint32_t flags = kMkbFlagNone;
  if (strip_token_payloads) flags |= kMkbFlagNoLexicalSurface;
  if (include_experiences) flags |= kMkbFlagIncludesExperiences;
  return wrap_mkb_snapshot(w.data(), flags, schema_version_);
}

MkbResult<MkbConceptStore> MkbConceptStore::deserialize_binary(const std::vector<std::uint8_t>& blob,
                                                               MkbSnapshotHeader* out_header) {
  auto payload = unwrap_mkb_snapshot(blob, out_header);
  if (!payload.ok()) {
    return MkbResult<MkbConceptStore>::fail(payload.status.error, payload.status.message);
  }
  BinaryReader r(payload.value);
  MkbConceptStore st;
  if (!r.read_u16(st.schema_version_) || !r.read_varuint(st.next_concept_seq_) ||
      !r.read_varuint(st.next_attr_seq_) || !r.read_varuint(st.next_rel_type_seq_) ||
      !r.read_varuint(st.next_rel_seq_) || !r.read_varuint(st.next_exp_seq_) ||
      !r.read_varuint(st.next_conflict_group_) || !r.read_varuint(st.collisions_)) {
    return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "bad MkbConceptStore header");
  }

  std::uint64_t n_attrs = 0;
  if (!r.read_varuint(n_attrs)) {
    return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "attr count");
  }
  for (std::uint64_t i = 0; i < n_attrs; ++i) {
    BinaryAttributeSchema sc;
    std::uint8_t k = 0;
    std::int64_t fdim = -1;
    if (!r.read_varuint(sc.attr_id) || !r.read_u8(k) || !r.read_u16(sc.schema_version) ||
        !r.read_varuint(sc.created_step) || !r.read_bool(sc.default_essential_candidate) ||
        !r.read_varint(fdim)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "attr schema");
    }
    sc.expected_kind = static_cast<AttributeValueKind>(k);
    sc.feature_dim_hint = static_cast<std::int32_t>(fdim);
    st.attr_schemas_.emplace(sc.attr_id, sc);
  }

  std::uint64_t n_rts = 0;
  if (!r.read_varuint(n_rts)) {
    return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "rel_type count");
  }
  for (std::uint64_t i = 0; i < n_rts; ++i) {
    BinaryRelationType rt;
    std::uint64_t n_inc = 0, n_comp = 0;
    if (!r.read_varuint(rt.rel_type_id) || !r.read_bool(rt.is_transitive) ||
        !r.read_bool(rt.is_symmetric) || !r.read_bool(rt.is_antisymmetric) ||
        !r.read_bool(rt.is_reflexive) || !r.read_bool(rt.is_functional_subject_rel) ||
        !r.read_varuint(rt.inverse_rel_type) || !r.read_varuint(n_inc)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "rel_type");
    }
    rt.incompatible_rel_types.resize(static_cast<std::size_t>(n_inc));
    for (std::uint64_t j = 0; j < n_inc; ++j) {
      if (!r.read_varuint(rt.incompatible_rel_types[static_cast<std::size_t>(j)])) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "rel_type incomp");
      }
    }
    if (!r.read_varuint(n_comp)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "rel_type comp count");
    }
    rt.compositions.resize(static_cast<std::size_t>(n_comp));
    for (std::uint64_t j = 0; j < n_comp; ++j) {
      auto& cr = rt.compositions[static_cast<std::size_t>(j)];
      if (!r.read_varuint(cr.second_rel_type) || !r.read_varuint(cr.composed_rel_type) ||
          !r.read_f64(cr.confidence_decay) || !r.read_bool(cr.preserves_causal_order)) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "rel_type comp");
      }
    }
    if (!r.read_u16(rt.schema_version)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "rel_type ver");
    }
    st.rel_types_.emplace(rt.rel_type_id, std::move(rt));
  }

  std::uint64_t n_concepts = 0;
  if (!r.read_varuint(n_concepts)) {
    return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "concept count");
  }
  for (std::uint64_t i = 0; i < n_concepts; ++i) {
    ConceptRecord c;
    std::uint8_t lc = 0;
    std::uint64_t pid = 0, ndam = 0, nexp = 0, ncc = 0, nab = 0, dom = 0;
    if (!r.read_varuint(c.concept_id) || !r.read_u16(c.schema_version) || !r.read_varuint(c.version) ||
        !r.read_u8(lc) || !r.read_varuint(c.merged_into_id) ||
        !r.read_f64_vec(c.obs_centroid) || !r.read_f64_vec(c.latent_centroid) ||
        !r.read_f64_vec(c.expected_target) || !r.read_f64(c.radius_ema) ||
        !r.read_f64(c.epistemic_uncertainty) || !r.read_varuint(c.activation_count) ||
        !r.read_varuint(c.created_step) || !r.read_varuint(c.last_active_step) ||
        !r.read_bool(c.has_prototype_link) || !r.read_varuint(pid) ||
        !r.read_u64(c.vsa_symbol_hash) || !r.read_varuint(ndam)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "concept header");
    }
    c.lifecycle = static_cast<ConceptLifecycle>(lc);
    c.prototype_id = static_cast<std::size_t>(pid);
    c.dam_record_ids.resize(static_cast<std::size_t>(ndam));
    for (std::uint64_t j = 0; j < ndam; ++j) {
      if (!r.read_varuint(c.dam_record_ids[static_cast<std::size_t>(j)])) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "concept dam_ids");
      }
    }
    if (!r.read_varuint(nexp)) return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "concept exps");
    c.experience_ids.resize(static_cast<std::size_t>(nexp));
    for (std::uint64_t j = 0; j < nexp; ++j) {
      if (!r.read_varuint(c.experience_ids[static_cast<std::size_t>(j)])) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "concept exp_ids");
      }
    }
    if (!r.read_bool(c.is_composed) || !r.read_varuint(ncc)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "concept comp");
    }
    c.composition_components.resize(static_cast<std::size_t>(ncc));
    for (std::uint64_t j = 0; j < ncc; ++j) {
      if (!r.read_varuint(c.composition_components[static_cast<std::size_t>(j)])) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "concept comp id");
      }
    }
    if (!r.read_varuint(c.composition_relation_type) || !r.read_varuint(dom) || !r.read_varuint(nab)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "concept meta");
    }
    c.domain_code = static_cast<std::uint32_t>(dom);
    c.attributes.reserve(static_cast<std::size_t>(nab));
    for (std::uint64_t j = 0; j < nab; ++j) {
      ConceptAttributeBinding ab;
      std::uint8_t pol = 0, ess = 0;
      std::uint64_t sup = 0, con = 0, ne = 0;
      if (!r.read_varuint(ab.attr_id)) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "ab attr_id");
      }
      auto av = AttributeValue::read_binary(r);
      if (!av.ok()) return MkbResult<MkbConceptStore>::fail(av.status.error, av.status.message);
      ab.value = std::move(av.value);
      if (!r.read_u8(pol) || !r.read_u8(ess) || !r.read_f64(ab.confidence) ||
          !r.read_f64(ab.uncertainty) || !r.read_varuint(sup) || !r.read_varuint(con) ||
          !r.read_varuint(ab.version) || !r.read_varuint(ab.valid_from_step) ||
          !r.read_varuint(ab.superseded_by_version) || !r.read_varuint(ab.conflict_group_id) ||
          !r.read_bool(ab.active) || !r.read_bool(ab.has_conflict) || !r.read_varuint(ne)) {
        return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "ab body");
      }
      ab.polarity = static_cast<Polarity>(pol);
      ab.essentiality = static_cast<AttributeEssentiality>(ess);
      ab.support_count = static_cast<std::uint32_t>(sup);
      ab.contradiction_count = static_cast<std::uint32_t>(con);
      ab.experience_ids.resize(static_cast<std::size_t>(ne));
      for (std::uint64_t k = 0; k < ne; ++k) {
        if (!r.read_varuint(ab.experience_ids[static_cast<std::size_t>(k)])) {
          return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "ab exp_ids");
        }
      }
      c.attributes.push_back(std::move(ab));
    }
    st.concepts_.emplace(c.concept_id, std::move(c));
  }

  std::uint64_t n_rels = 0;
  if (!r.read_varuint(n_rels)) return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "rel count");
  for (std::uint64_t i = 0; i < n_rels; ++i) {
    BinaryRelationRecord rel;
    std::uint8_t dir = 0, pol = 0;
    std::uint64_t sup = 0, con = 0, ne = 0;
    if (!r.read_varuint(rel.relation_id) || !r.read_varuint(rel.source_concept_id) ||
        !r.read_varuint(rel.relation_type_id) || !r.read_varuint(rel.target_concept_id) ||
        !r.read_u8(dir) || !r.read_u8(pol) || !r.read_f64(rel.confidence) ||
        !r.read_f64(rel.evidence_weight) || !r.read_varuint(sup) || !r.read_varuint(con) ||
        !r.read_varuint(rel.version) || !r.read_varuint(rel.created_step) ||
        !r.read_varuint(rel.conflict_group_id) || !r.read_u8(rel.provenance_kind) ||
        !r.read_bool(rel.active) || !r.read_bool(rel.has_conflict) || !r.read_bool(rel.resolved) ||
        !r.read_varuint(ne)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "relation body");
    }
    rel.direction = static_cast<RelationDirection>(dir);
    rel.polarity = static_cast<Polarity>(pol);
    rel.support_count = static_cast<std::uint32_t>(sup);
    rel.contradiction_count = static_cast<std::uint32_t>(con);
    rel.experience_ids.resize(static_cast<std::size_t>(ne));
    for (std::uint64_t k = 0; k < ne; ++k) {
      if (!r.read_varuint(rel.experience_ids[static_cast<std::size_t>(k)])) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "rel exp_ids");
      }
    }
    st.relations_.emplace(rel.relation_id, std::move(rel));
  }

  std::uint64_t n_exps = 0;
  if (!r.read_varuint(n_exps)) return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "exp count");
  st.experiences_.reserve(static_cast<std::size_t>(n_exps));
  for (std::uint64_t i = 0; i < n_exps; ++i) {
    BinaryExperienceRecord e;
    std::uint64_t src = 0, nc = 0, nr = 0, na = 0, nd = 0;
    if (!r.read_varuint(e.experience_id) || !r.read_varuint(e.sequence_order) ||
        !r.read_varuint(e.timestamp_step) || !r.read_varuint(src) || !r.read_varuint(nc)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "exp header");
    }
    e.source_code = static_cast<std::uint32_t>(src);
    e.context_concept_ids.resize(static_cast<std::size_t>(nc));
    for (std::uint64_t k = 0; k < nc; ++k) {
      if (!r.read_varuint(e.context_concept_ids[static_cast<std::size_t>(k)])) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "exp ctx");
      }
    }
    if (!r.read_varuint(nr)) return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "exp nr");
    e.related_concept_ids.resize(static_cast<std::size_t>(nr));
    for (std::uint64_t k = 0; k < nr; ++k) {
      if (!r.read_varuint(e.related_concept_ids[static_cast<std::size_t>(k)])) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "exp rels");
      }
    }
    if (!r.read_f64_vec(e.observation_vector) || !r.read_varuint(na)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "exp obs/attrs");
    }
    e.observed_attributes.reserve(static_cast<std::size_t>(na));
    for (std::uint64_t k = 0; k < na; ++k) {
      BinaryAttributeId aid = kInvalidMkbId;
      if (!r.read_varuint(aid)) return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "exp aid");
      auto av = AttributeValue::read_binary(r);
      if (!av.ok()) return MkbResult<MkbConceptStore>::fail(av.status.error, av.status.message);
      e.observed_attributes.emplace_back(aid, std::move(av.value));
    }
    if (!r.read_varuint(nd)) return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "exp nd");
    e.produced_delta_ids.resize(static_cast<std::size_t>(nd));
    for (std::uint64_t k = 0; k < nd; ++k) {
      if (!r.read_varuint(e.produced_delta_ids[static_cast<std::size_t>(k)])) {
        return MkbResult<MkbConceptStore>::fail(MkbError::UnexpectedEof, "exp deltas");
      }
    }
    if (!r.read_f64(e.evidence_weight) || !r.read_f64(e.confidence) ||
        !r.read_varuint(e.version) || !r.read_u8(e.provenance_kind)) {
      return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "exp tail");
    }
    st.experiences_.push_back(std::move(e));
  }

  if (!r.eof()) {
    return MkbResult<MkbConceptStore>::fail(MkbError::CorruptedFraming, "trailing bytes in MkbConceptStore");
  }
  st.rebuild_indices();
  return MkbResult<MkbConceptStore>::success(std::move(st));
}

}  // namespace redqueen::mkb
