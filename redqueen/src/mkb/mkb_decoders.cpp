#include "redqueen/mkb/mkb_decoders.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <set>

namespace redqueen::mkb {

// --- SemanticDecoder ---

SemanticIdentityView SemanticDecoder::decode_identity(const MkbConceptStore& store,
                                                      BinaryConceptId cid) const {
  SemanticIdentityView view;
  if (!enabled_) return view;
  const BinaryConceptId canon = store.resolve_canonical_id(cid);
  const ConceptRecord* rec = store.find_concept(canon);
  if (!rec) return view;
  view.found = true;
  view.concept_id = cid;
  view.canonical_id = canon;
  view.binary_identity_bits = format_binary_identity(canon);
  view.schema_version = rec->schema_version;
  view.version = rec->version;
  view.lifecycle = rec->lifecycle;
  view.has_prototype_link = rec->has_prototype_link;
  view.prototype_id = rec->prototype_id;
  view.vsa_symbol_hash = rec->vsa_symbol_hash;
  view.dam_record_ids = rec->dam_record_ids;
  view.is_composed = rec->is_composed;
  view.composition_components = rec->composition_components;
  view.composition_relation_type = rec->composition_relation_type;
  return view;
}

SemanticFeatureState SemanticDecoder::decode_concept_features(const MkbConceptStore& store,
                                                              BinaryConceptId cid) const {
  SemanticFeatureState out;
  if (!enabled_) return out;
  const BinaryConceptId canon = store.resolve_canonical_id(cid);
  const ConceptRecord* rec = store.find_concept(canon);
  if (!rec) {
    out.epistemic_state = EpistemicState::Unknown;
    out.epistemic_uncertainty = 1.0;
    return out;
  }
  out.found = true;
  out.concept_id = canon;
  out.expected_obs = rec->obs_centroid;
  out.expected_latent = rec->latent_centroid;
  out.expected_target = rec->expected_target;
  out.radius = rec->radius_ema;
  out.epistemic_state = store.evaluate_epistemic_state(canon, &out.epistemic_uncertainty);
  return out;
}

SemanticReconstruction SemanticDecoder::decode_concept(const MkbConceptStore& store,
                                                       BinaryConceptId cid) const {
  SemanticReconstruction out;
  out.enabled = enabled_;
  if (!enabled_) return out;

  const BinaryConceptId canon = store.resolve_canonical_id(cid);
  const ConceptRecord* rec = store.find_concept(canon);
  if (!rec) {
    out.found = false;
    out.epistemic_state = EpistemicState::Unknown;
    out.epistemic_uncertainty = 1.0;
    out.has_unknown_gaps = true;
    return out;
  }
  out.found = true;
  out.identity = decode_identity(store, canon);
  out.features = decode_concept_features(store, canon);
  out.epistemic_state = out.features.epistemic_state;
  out.epistemic_uncertainty = out.features.epistemic_uncertainty;

  std::set<std::uint32_t> source_set;
  std::set<BinaryExperienceId> exp_set(rec->experience_ids.begin(), rec->experience_ids.end());

  for (const auto& ab : rec->attributes) {
    SemanticAttributeView av;
    av.attr_id = ab.attr_id;
    av.value = ab.value;
    av.polarity = ab.polarity;
    av.essentiality = ab.essentiality;
    av.confidence = ab.confidence;
    av.uncertainty = ab.uncertainty;
    av.support_count = ab.support_count;
    av.contradiction_count = ab.contradiction_count;
    av.version = ab.version;
    av.active = ab.active;
    av.has_conflict = ab.has_conflict;
    av.experience_ids = ab.experience_ids;
    for (BinaryExperienceId eid : ab.experience_ids) exp_set.insert(eid);

    out.evidence.total_support_count += ab.support_count;
    out.evidence.total_contradiction_count += ab.contradiction_count;
    if (ab.active && ab.has_conflict) {
      ++out.evidence.unresolved_attribute_conflicts;
      out.has_conflicts = true;
    }
    if (ab.active) out.active_attributes.push_back(std::move(av));
    else out.historical_attributes.push_back(std::move(av));
  }

  for (const auto* r : store.outgoing_relations(canon, true)) {
    out.outgoing_relations.push_back(*r);
    if (r->has_conflict && !r->resolved) {
      ++out.evidence.unresolved_relation_conflicts;
      out.has_conflicts = true;
    }
    for (BinaryExperienceId eid : r->experience_ids) exp_set.insert(eid);
  }
  for (const auto* r : store.incoming_relations(canon, true)) {
    out.incoming_relations.push_back(*r);
    for (BinaryExperienceId eid : r->experience_ids) exp_set.insert(eid);
  }

  out.evidence.experience_ids.assign(exp_set.begin(), exp_set.end());
  out.evidence.total_experience_count = out.evidence.experience_ids.size();
  for (BinaryExperienceId eid : out.evidence.experience_ids) {
    if (const auto* e = store.find_experience(eid)) {
      source_set.insert(e->source_code);
    }
  }
  out.evidence.source_codes.assign(source_set.begin(), source_set.end());
  out.has_unknown_gaps =
      out.active_attributes.empty() && out.outgoing_relations.empty() && out.features.expected_obs.empty();
  return out;
}

std::vector<SemanticRelationPath> SemanticDecoder::reason_multi_hop(
    const MkbConceptStore& store,
    BinaryConceptId start_concept,
    BinaryConceptId target_concept,
    std::size_t max_depth,
    std::size_t max_paths,
    BinaryRelationTypeId required_rel_type) const {
  std::vector<SemanticRelationPath> solutions;
  if (!enabled_) return solutions;

  const BinaryConceptId start = store.resolve_canonical_id(start_concept);
  const BinaryConceptId target = store.resolve_canonical_id(target_concept);
  if (!store.find_concept(start) || !store.find_concept(target)) return solutions;

  struct State {
    SemanticRelationPath path;
    BinaryRelationTypeId last_rel_type = kInvalidMkbId;
    bool has_pending_comp = false;
    BinaryRelationTypeId pending_first_rel = kInvalidMkbId;
  };
  std::queue<State> q;
  State init;
  init.path.nodes.push_back(start);
  init.path.cumulative_confidence = 1.0;
  q.push(std::move(init));

  std::size_t expansions = 0;
  constexpr std::size_t kMaxExpansions = 256;

  while (!q.empty() && solutions.size() < max_paths && expansions < kMaxExpansions) {
    State cur = std::move(q.front());
    q.pop();
    ++expansions;
    const BinaryConceptId u = cur.path.nodes.back();
    if (cur.path.relation_ids.size() >= max_depth) continue;

    for (const auto* rel : store.outgoing_relations(u, true)) {
      if (rel->polarity != Polarity::Affirmed) continue;
      bool next_pending_comp = false;
      BinaryRelationTypeId next_first_rel = kInvalidMkbId;
      double extra_comp_decay = 1.0;

      if (required_rel_type != kInvalidMkbId) {
        if (!cur.has_pending_comp && rel->relation_type_id == required_rel_type) {
          next_pending_comp = false;
          next_first_rel = kInvalidMkbId;
        } else if (cur.has_pending_comp) {
          const auto* prev_rt = store.find_relation_type(cur.pending_first_rel);
          bool comp_matched = false;
          if (prev_rt) {
            for (const auto& cr : prev_rt->compositions) {
              if (cr.second_rel_type == rel->relation_type_id &&
                  cr.composed_rel_type == required_rel_type) {
                comp_matched = true;
                extra_comp_decay = cr.confidence_decay;
                break;
              }
            }
          }
          if (!comp_matched) continue;
          next_pending_comp = false;
          next_first_rel = kInvalidMkbId;
        } else {
          const auto* cur_rt = store.find_relation_type(rel->relation_type_id);
          bool starts_comp = false;
          if (cur_rt) {
            for (const auto& cr : cur_rt->compositions) {
              if (cr.composed_rel_type == required_rel_type) {
                starts_comp = true;
                break;
              }
            }
          }
          if (!starts_comp) continue;
          next_pending_comp = true;
          next_first_rel = rel->relation_type_id;
        }
      }

      const BinaryConceptId v = store.resolve_canonical_id(rel->target_concept_id);
      if (std::find(cur.path.nodes.begin(), cur.path.nodes.end(), v) != cur.path.nodes.end()) {
        continue;  // Strict cycle prevention
      }

      // Check transitivity constraint when stepping along repeated relation type > 1 hop
      // (unless completing an explicit composition rule (R1, R1) -> R_comp).
      if (!cur.has_pending_comp && !cur.path.relation_types.empty() &&
          cur.path.relation_types.back() == rel->relation_type_id) {
        const auto* rt = store.find_relation_type(rel->relation_type_id);
        if (rt && !rt->is_transitive) {
          continue;
        }
      }

      State next;
      next.path = cur.path;
      next.path.nodes.push_back(v);
      next.path.relation_ids.push_back(rel->relation_id);
      next.path.relation_types.push_back(rel->relation_type_id);
      next.path.cumulative_confidence *= rel->confidence * extra_comp_decay;
      if (rel->has_conflict && !rel->resolved) next.path.has_conflict = true;
      next.last_rel_type = rel->relation_type_id;
      next.has_pending_comp = next_pending_comp;
      next.pending_first_rel = next_first_rel;

      if (v == target) {
        if (!next.has_pending_comp) {
          next.path.reached_target = true;
          solutions.push_back(std::move(next.path));
          if (solutions.size() >= max_paths) break;
        }
      } else {
        q.push(std::move(next));
      }
    }
  }
  std::sort(solutions.begin(), solutions.end(),
            [](const SemanticRelationPath& a, const SemanticRelationPath& b) {
              if (a.has_conflict != b.has_conflict) return !a.has_conflict;
              return a.cumulative_confidence > b.cumulative_confidence;
            });
  return solutions;
}

SemanticDecoder::QueryVerdict SemanticDecoder::evaluate_attribute_query(
    const MkbConceptStore& store,
    BinaryConceptId cid,
    BinaryAttributeId aid,
    const AttributeValue* expected_val_opt,
    double* out_confidence) const {
  if (out_confidence) *out_confidence = 0.0;
  if (!enabled_) return QueryVerdict::Unknown;
  const ConceptRecord* rec = store.find_concept(store.resolve_canonical_id(cid));
  if (!rec) return QueryVerdict::Unknown;

  bool saw_affirmed = false;
  bool saw_negated = false;
  bool saw_conflict = false;
  double best_aff = 0.0, best_neg = 0.0;

  for (const auto& ab : rec->attributes) {
    if (!ab.active || ab.attr_id != aid) continue;
    if (ab.has_conflict) saw_conflict = true;
    const bool val_match = (expected_val_opt == nullptr) || ab.value.equals_semantic(*expected_val_opt);
    if (ab.polarity == Polarity::Affirmed && val_match) {
      saw_affirmed = true;
      best_aff = std::max(best_aff, ab.confidence);
    } else if (ab.polarity == Polarity::Negated || (expected_val_opt != nullptr && !val_match)) {
      saw_negated = true;
      best_neg = std::max(best_neg, ab.confidence);
    }
  }

  if (saw_conflict || (saw_affirmed && saw_negated)) {
    if (out_confidence) *out_confidence = std::max(best_aff, best_neg);
    return QueryVerdict::Contradictory;
  }
  if (saw_affirmed) {
    if (out_confidence) *out_confidence = best_aff;
    return QueryVerdict::Supported;
  }
  if (saw_negated) {
    if (out_confidence) *out_confidence = best_neg;
    return QueryVerdict::Refuted;
  }
  return QueryVerdict::Unknown;
}

// --- LexicalDecoder ---

LexicalDecoder::LexicalDecoder(bool enabled, CharEncodingScheme default_scheme)
    : enabled_(enabled), default_scheme_(default_scheme) {}

MkbResult<BinaryWordId> LexicalDecoder::bind_lexical_form(std::uint64_t target_id,
                                                          std::string_view utf8_text,
                                                          std::string_view lang_tag,
                                                          double equivalence_confidence,
                                                          bool preferred,
                                                          CharEncodingScheme scheme) {
  if (!enabled_) {
    return MkbResult<BinaryWordId>::fail(MkbError::InvalidState, "LexicalDecoder disabled");
  }
  if (target_id == kInvalidMkbId || utf8_text.empty()) {
    return MkbResult<BinaryWordId>::fail(MkbError::InvalidArgument, "empty target or text");
  }
  auto ids = char_reg_.encode_word_ids(utf8_text, true, false);
  if (!ids.ok()) return MkbResult<BinaryWordId>::fail(ids.status.error, ids.status.message);
  auto bin = char_reg_.encode_word_binary(utf8_text, scheme, true, false);
  if (!bin.ok()) return MkbResult<BinaryWordId>::fail(bin.status.error, bin.status.message);

  // Check if exact same (target_id, lang_tag, binary_word) already bound.
  const std::uint64_t wh = MkbConceptStore::hash_symbol_key(utf8_text);
  auto it = id_to_entries_.find(target_id);
  if (it != id_to_entries_.end()) {
    for (std::size_t idx : it->second) {
      auto& e = entries_[idx];
      if (e.lang_tag == lang_tag && e.binary_word.bits == bin.value.bits &&
          e.binary_word.bit_count == bin.value.bit_count) {
        e.equivalence_confidence = std::clamp(equivalence_confidence, 0.0, 1.0);
        if (preferred) e.is_preferred = true;
        return MkbResult<BinaryWordId>::success(e.word_id);
      }
    }
  }

  LexicalFormEntry entry;
  entry.word_id = make_tagged_id(MkbIdNamespace::Word, next_word_seq_++);
  entry.binary_word = std::move(bin.value);
  entry.char_ids = std::move(ids.value);
  entry.lang_tag = std::string(lang_tag);
  entry.target_ns = static_cast<std::uint8_t>(extract_id_namespace(target_id));
  entry.target_id = target_id;
  entry.equivalence_confidence = std::clamp(equivalence_confidence, 0.0, 1.0);
  entry.is_preferred = preferred;

  const std::size_t pos = entries_.size();
  const BinaryWordId wid = entry.word_id;
  entries_.push_back(std::move(entry));
  id_to_entries_[target_id].push_back(pos);
  word_hash_to_entries_[wh].push_back(pos);
  return MkbResult<BinaryWordId>::success(wid);
}

void LexicalDecoder::rebuild_indices() {
  id_to_entries_.clear();
  word_hash_to_entries_.clear();
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    const auto& e = entries_[i];
    id_to_entries_[e.target_id].push_back(i);
    auto txt = char_reg_.decode_word_ids(e.char_ids);
    if (txt.ok()) {
      word_hash_to_entries_[MkbConceptStore::hash_symbol_key(txt.value)].push_back(i);
    }
  }
}

void LexicalDecoder::unbind_target(std::uint64_t target_id) {
  auto it = id_to_entries_.find(target_id);
  if (it == id_to_entries_.end()) return;
  entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                [target_id](const LexicalFormEntry& e) {
                                  return e.target_id == target_id;
                                }),
                 entries_.end());
  rebuild_indices();
}

MkbResult<BinaryTextSequence> LexicalDecoder::encode_text(std::string_view utf8_text,
                                                          CharEncodingScheme scheme,
                                                          bool normalize_nfc,
                                                          bool compatibility_fold) {
  return char_reg_.encode_word_binary(utf8_text, scheme, normalize_nfc, compatibility_fold);
}

MkbResult<std::string> LexicalDecoder::decode_text(const BinaryTextSequence& seq) const {
  if (!enabled_) {
    return MkbResult<std::string>::fail(MkbError::InvalidState, "LexicalDecoder disabled");
  }
  return char_reg_.decode_word_binary(seq);
}

LexicalSelectionResult LexicalDecoder::realize_id(std::uint64_t target_id,
                                                  std::string_view preferred_lang) const {
  LexicalSelectionResult out;
  if (!enabled_) {
    out.status = MkbStatus::fail(MkbError::InvalidState, "LexicalDecoder disabled");
    return out;
  }
  auto it = id_to_entries_.find(target_id);
  if (it == id_to_entries_.end() || it->second.empty()) {
    out.status = MkbStatus::fail(MkbError::UnknownLexicalForm, "no lexical form bound to ID");
    return out;
  }
  std::size_t best_idx = it->second[0];
  double best_score = -1.0;
  for (std::size_t idx : it->second) {
    const auto& e = entries_[idx];
    double score = e.equivalence_confidence;
    if (e.is_preferred) score += 0.5;
    if (!preferred_lang.empty() && e.lang_tag == preferred_lang) score += 1.0;
    if (score > best_score) {
      best_score = score;
      best_idx = idx;
    }
  }
  const auto& chosen = entries_[best_idx];
  auto txt = char_reg_.decode_word_ids(chosen.char_ids);
  if (!txt.ok()) {
    out.status = txt.status;
    return out;
  }
  out.status = MkbStatus::success();
  out.text = std::move(txt.value);
  out.lang_tag = chosen.lang_tag;
  out.word_id = chosen.word_id;
  out.binary_word = chosen.binary_word;
  out.equivalence_confidence = chosen.equivalence_confidence;
  return out;
}

std::vector<std::pair<std::uint64_t, double>> LexicalDecoder::lookup_candidates(
    std::string_view utf8_text,
    std::string_view lang_tag) const {
  std::vector<std::pair<std::uint64_t, double>> out;
  if (!enabled_) return out;
  const std::uint64_t wh = MkbConceptStore::hash_symbol_key(utf8_text);
  auto it = word_hash_to_entries_.find(wh);
  if (it == word_hash_to_entries_.end()) return out;
  for (std::size_t idx : it->second) {
    const auto& e = entries_[idx];
    if (!lang_tag.empty() && e.lang_tag != lang_tag) continue;
    // Verify decoded binary word matches exact query string (zero hash-collision false match!).
    auto txt = char_reg_.decode_word_ids(e.char_ids);
    if (!txt.ok() || txt.value != utf8_text) continue;
    out.emplace_back(e.target_id, e.equivalence_confidence);
  }
  std::sort(out.begin(), out.end(),
            [](const auto& a, const auto& b) { return a.second > b.second; });
  return out;
}

MkbResult<std::string> LexicalDecoder::realize_relation_triple(const BinaryRelationRecord& rel,
                                                               std::string_view preferred_lang) const {
  if (!enabled_) {
    return MkbResult<std::string>::fail(MkbError::InvalidState, "LexicalDecoder disabled");
  }
  const auto s = realize_id(rel.source_concept_id, preferred_lang);
  const auto r = realize_id(rel.relation_type_id, preferred_lang);
  const auto o = realize_id(rel.target_concept_id, preferred_lang);
  if (!s.status.ok() || !r.status.ok() || !o.status.ok()) {
    return MkbResult<std::string>::fail(MkbError::UnknownLexicalForm,
                                        "missing lexical form for relation triple");
  }
  std::string out = s.text + " ";
  if (rel.polarity == Polarity::Negated) out += "NOT ";
  out += r.text + " " + o.text;
  return MkbResult<std::string>::success(std::move(out));
}

std::size_t LexicalDecoder::estimated_ram_bytes() const noexcept {
  std::size_t bytes = sizeof(LexicalDecoder) + estimate_char_registry_ram_bytes(char_reg_);
  for (const auto& e : entries_) {
    bytes += sizeof(LexicalFormEntry) + e.binary_word.bits.capacity() +
             e.char_ids.capacity() * sizeof(std::uint32_t) + e.lang_tag.capacity();
  }
  for (const auto& [k, v] : id_to_entries_) {
    (void)k;
    bytes += 64 + v.capacity() * sizeof(std::size_t);
  }
  for (const auto& [k, v] : word_hash_to_entries_) {
    (void)k;
    bytes += 64 + v.capacity() * sizeof(std::size_t);
  }
  return bytes;
}

std::vector<std::uint8_t> LexicalDecoder::serialize() const {
  BinaryWriter w;
  w.write_bool(enabled_);
  w.write_u8(static_cast<std::uint8_t>(default_scheme_));
  w.write_varuint(next_word_seq_);
  w.write_bytes(char_reg_.serialize());
  w.write_varuint(static_cast<std::uint64_t>(entries_.size()));
  for (const auto& e : entries_) {
    w.write_varuint(e.word_id);
    w.write_bytes(e.binary_word.serialize());
    w.write_varuint(static_cast<std::uint64_t>(e.char_ids.size()));
    for (std::uint32_t cid : e.char_ids) w.write_varuint(cid);
    w.write_string(e.lang_tag);
    w.write_u8(e.target_ns);
    w.write_varuint(e.target_id);
    w.write_f64(e.equivalence_confidence);
    w.write_bool(e.is_preferred);
  }
  return wrap_mkb_snapshot(w.data(), kMkbFlagNone, char_reg_.schema_version());
}

MkbResult<LexicalDecoder> LexicalDecoder::deserialize(const std::vector<std::uint8_t>& blob) {
  auto payload = unwrap_mkb_snapshot(blob);
  if (!payload.ok()) return MkbResult<LexicalDecoder>::fail(payload.status.error, payload.status.message);
  BinaryReader r(payload.value);
  bool en = true;
  std::uint8_t ds = 0;
  std::uint64_t nw = 1, n = 0;
  std::vector<std::uint8_t> reg_bytes;
  if (!r.read_bool(en) || !r.read_u8(ds) || !r.read_varuint(nw) ||
      !r.read_bytes(reg_bytes) || !r.read_varuint(n)) {
    return MkbResult<LexicalDecoder>::fail(MkbError::CorruptedFraming, "bad LexicalDecoder header");
  }
  auto reg = CharacterRegistry::deserialize(reg_bytes);
  if (!reg.ok()) return MkbResult<LexicalDecoder>::fail(reg.status.error, reg.status.message);
  LexicalDecoder out(en, static_cast<CharEncodingScheme>(ds));
  out.next_word_seq_ = nw;
  out.char_reg_ = std::move(reg.value);
  out.entries_.reserve(static_cast<std::size_t>(n));
  for (std::uint64_t i = 0; i < n; ++i) {
    LexicalFormEntry e;
    std::vector<std::uint8_t> bwb;
    std::uint64_t ncid = 0;
    if (!r.read_varuint(e.word_id) || !r.read_bytes(bwb) || !r.read_varuint(ncid)) {
      return MkbResult<LexicalDecoder>::fail(MkbError::UnexpectedEof, "lex entry");
    }
    auto bw = BinaryTextSequence::deserialize(bwb);
    if (!bw.ok()) return MkbResult<LexicalDecoder>::fail(bw.status.error, bw.status.message);
    e.binary_word = std::move(bw.value);
    e.char_ids.resize(static_cast<std::size_t>(ncid));
    for (std::uint64_t j = 0; j < ncid; ++j) {
      std::uint64_t c = 0;
      if (!r.read_varuint(c)) return MkbResult<LexicalDecoder>::fail(MkbError::UnexpectedEof, "lex char_id");
      e.char_ids[static_cast<std::size_t>(j)] = static_cast<std::uint32_t>(c);
    }
    if (!r.read_string(e.lang_tag) || !r.read_u8(e.target_ns) || !r.read_varuint(e.target_id) ||
        !r.read_f64(e.equivalence_confidence) || !r.read_bool(e.is_preferred)) {
      return MkbResult<LexicalDecoder>::fail(MkbError::CorruptedFraming, "lex entry tail");
    }
    auto txt = out.char_reg_.decode_word_ids(e.char_ids);
    const std::size_t pos = out.entries_.size();
    out.id_to_entries_[e.target_id].push_back(pos);
    if (txt.ok()) {
      out.word_hash_to_entries_[MkbConceptStore::hash_symbol_key(txt.value)].push_back(pos);
    }
    out.entries_.push_back(std::move(e));
  }
  return MkbResult<LexicalDecoder>::success(std::move(out));
}

}  // namespace redqueen::mkb
