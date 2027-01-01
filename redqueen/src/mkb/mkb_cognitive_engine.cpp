#include "redqueen/mkb/mkb_cognitive_engine.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace redqueen::mkb {

namespace {

void push_unique_exp(std::vector<BinaryExperienceId>& out, BinaryExperienceId eid) {
  if (eid == kInvalidMkbId) return;
  if (std::find(out.begin(), out.end(), eid) == out.end()) out.push_back(eid);
}

void push_unique_concept(std::vector<BinaryConceptId>& out, BinaryConceptId cid) {
  if (cid == kInvalidMkbId) return;
  if (std::find(out.begin(), out.end(), cid) == out.end()) out.push_back(cid);
}

}  // namespace

UnifiedMkbConceptView MkbCognitiveEngine::build_unified_view(
    const MkbConceptStore& store,
    const LexicalDecoder* lexical,
    BinaryConceptId cid) {
  UnifiedMkbConceptView view;
  cid = store.resolve_canonical_id(cid);
  const ConceptRecord* rec = store.find_concept(cid);
  if (!rec) return view;

  view.found = true;
  view.concept_id = rec->concept_id;
  if (lexical && lexical->is_enabled()) {
    const auto lr = lexical->realize_id(rec->concept_id, "");
    if (lr.status.ok()) view.lexical_form = lr.text;
  }
  view.vsa_symbol_hash = rec->vsa_symbol_hash;
  view.obs_centroid = rec->obs_centroid;
  view.latent_centroid = rec->latent_centroid;
  view.expected_target = rec->expected_target;
  for (const auto& ab : rec->attributes) {
    if (ab.active) view.active_attributes.push_back(ab);
  }
  for (const auto* r : store.outgoing_relations(rec->concept_id, true)) {
    view.outgoing_relations.push_back(*r);
  }
  for (const auto* r : store.incoming_relations(rec->concept_id, true)) {
    view.incoming_relations.push_back(*r);
  }
  view.dam_record_ids = rec->dam_record_ids;
  view.experience_ids = rec->experience_ids;
  view.activation_count = rec->activation_count;

  double unc = 1.0;
  view.epistemic_state = store.evaluate_epistemic_state(rec->concept_id, &unc);
  view.uncertainty = std::isfinite(unc) ? std::clamp(unc, 0.0, 1.0) : 1.0;
  view.confidence = std::clamp(1.0 - view.uncertainty, 0.0, 1.0);
  view.contradiction = store.evaluate_contradiction_status(rec->concept_id);
  return view;
}

MkbAttributeQueryResult MkbCognitiveEngine::query_attributes(
    const MkbConceptStore& store,
    BinaryConceptId cid,
    const std::vector<BinaryAttributeId>& filter_attr_ids) {
  MkbAttributeQueryResult res;
  cid = store.resolve_canonical_id(cid);
  const ConceptRecord* rec = store.find_concept(cid);
  if (!rec) {
    res.contradiction_status = ContradictionStatus::InvalidEvidence;
    res.epistemic_state = EpistemicState::Unknown;
    return res;
  }

  res.concept_found = true;
  res.concept_id = rec->concept_id;
  double unc = 1.0;
  res.epistemic_state = store.evaluate_epistemic_state(rec->concept_id, &unc);
  res.epistemic_uncertainty = std::isfinite(unc) ? std::clamp(unc, 0.0, 1.0) : 1.0;
  const auto csum = store.evaluate_contradiction_status(rec->concept_id);
  res.contradiction_status = csum.status;

  double conf_sum = 0.0;
  std::unordered_set<BinaryAttributeId> seen_attr_ids;
  for (const auto& ab : rec->attributes) {
    if (!ab.active) continue;
    if (!filter_attr_ids.empty() &&
        std::find(filter_attr_ids.begin(), filter_attr_ids.end(), ab.attr_id) ==
            filter_attr_ids.end()) {
      continue;
    }
    res.matched_attributes.push_back(ab);
    seen_attr_ids.insert(ab.attr_id);
    if (std::isfinite(ab.confidence)) conf_sum += ab.confidence;
    if (ab.has_conflict) res.has_conflict = true;
  }

  for (BinaryAttributeId req_id : filter_attr_ids) {
    if (seen_attr_ids.find(req_id) == seen_attr_ids.end()) {
      res.missing_attribute_ids.push_back(req_id);
    }
  }

  if (!res.matched_attributes.empty()) {
    res.mean_confidence = conf_sum / static_cast<double>(res.matched_attributes.size());
    if (res.has_conflict && !is_blocking_contradiction(res.contradiction_status) &&
        res.contradiction_status != ContradictionStatus::Weak) {
      res.contradiction_status = ContradictionStatus::Direct;
    }
  } else if (!filter_attr_ids.empty()) {
    res.epistemic_state = EpistemicState::InsufficientInfo;
    res.epistemic_uncertainty = std::max(res.epistemic_uncertainty, 0.85);
    res.contradiction_status = ContradictionStatus::InsufficientEvidence;
  }
  return res;
}

MkbRelationQueryResult MkbCognitiveEngine::query_relations(
    const MkbConceptStore& store,
    BinaryConceptId cid,
    BinaryRelationTypeId filter_rel_type,
    bool include_incoming) {
  MkbRelationQueryResult res;
  cid = store.resolve_canonical_id(cid);
  const ConceptRecord* rec = store.find_concept(cid);
  if (!rec) {
    res.contradiction_status = ContradictionStatus::InvalidEvidence;
    return res;
  }

  res.concept_found = true;
  res.concept_id = rec->concept_id;
  double unc = 1.0;
  (void)store.evaluate_epistemic_state(rec->concept_id, &unc);
  res.epistemic_uncertainty = std::isfinite(unc) ? std::clamp(unc, 0.0, 1.0) : 1.0;

  bool any_rel_conflict = false;
  std::size_t conflict_count = 0;
  for (const auto* r : store.outgoing_relations(rec->concept_id, true)) {
    if (filter_rel_type != kInvalidMkbId && r->relation_type_id != filter_rel_type) continue;
    res.outgoing.push_back(*r);
    if (r->has_conflict && !r->resolved) {
      any_rel_conflict = true;
      ++conflict_count;
    }
    for (BinaryExperienceId eid : r->experience_ids) {
      push_unique_exp(res.provenance_experience_ids, eid);
    }
  }

  if (include_incoming) {
    for (const auto* r : store.incoming_relations(rec->concept_id, true)) {
      if (filter_rel_type != kInvalidMkbId && r->relation_type_id != filter_rel_type) continue;
      res.incoming.push_back(*r);
      if (r->has_conflict && !r->resolved) {
        any_rel_conflict = true;
        ++conflict_count;
      }
      for (BinaryExperienceId eid : r->experience_ids) {
        push_unique_exp(res.provenance_experience_ids, eid);
      }
    }
  }

  res.has_conflict = any_rel_conflict;
  if (any_rel_conflict) {
    res.contradiction_status =
        (conflict_count >= 2 && res.provenance_experience_ids.size() >= 2)
            ? ContradictionStatus::MultiSource
            : ContradictionStatus::Direct;
    res.epistemic_uncertainty = std::max(res.epistemic_uncertainty, 0.78);
  } else if (res.outgoing.empty() && res.incoming.empty()) {
    res.contradiction_status = ContradictionStatus::InsufficientEvidence;
    res.epistemic_uncertainty = std::max(res.epistemic_uncertainty, 0.80);
  } else {
    res.contradiction_status = ContradictionStatus::None;
  }
  return res;
}

MkbMultiHopResult MkbCognitiveEngine::reason_multihop(
    const MkbConceptStore& store,
    BinaryConceptId start_concept,
    BinaryConceptId goal_concept,
    BinaryRelationTypeId target_rel_type,
    std::size_t max_depth,
    std::size_t max_expansions,
    double min_edge_confidence) {
  MkbMultiHopResult out;
  start_concept = store.resolve_canonical_id(start_concept);
  if (goal_concept != kInvalidMkbId) goal_concept = store.resolve_canonical_id(goal_concept);
  out.start_concept = start_concept;
  out.target_concept = goal_concept;

  if (!store.find_concept(start_concept) || max_depth == 0 || max_expansions == 0) {
    out.incomplete_path = true;
    out.epistemic_state = EpistemicState::Unknown;
    out.contradiction_status = ContradictionStatus::InvalidEvidence;
    return out;
  }
  if (target_rel_type != kInvalidMkbId && !store.find_relation_type(target_rel_type)) {
    out.incomplete_path = true;
    out.uncertain_path = true;
    out.epistemic_uncertainty = 0.95;
    out.epistemic_state = EpistemicState::Unknown;
    out.contradiction_status = ContradictionStatus::InsufficientEvidence;
    return out;
  }

  struct FrontierState {
    BinaryConceptId current = kInvalidMkbId;
    BinaryRelationTypeId eff_rel = kInvalidMkbId;
    double conf = 1.0;
    bool has_conflict = false;
    bool has_negation = false;
    std::vector<MkbMultiHopStep> steps;
    std::vector<BinaryConceptId> visited;
  };

  std::vector<FrontierState> frontier;
  FrontierState root;
  root.current = start_concept;
  root.visited.push_back(start_concept);
  frontier.push_back(std::move(root));

  bool found_any = false;
  FrontierState best_goal;
  bool found_affirmed_goal = false;
  bool found_negated_goal = false;
  std::size_t goal_conflict_sources = 0;
  std::vector<std::pair<BinaryConceptId, double>> open_target_best_conf;

  while (!frontier.empty() && out.expansions_used < max_expansions) {
    // Deterministic best-first ordering by confidence (tie-break by shorter path, smaller node ID).
    auto best_it = std::max_element(
        frontier.begin(), frontier.end(),
        [](const FrontierState& a, const FrontierState& b) {
          if (std::fabs(a.conf - b.conf) > 1e-12) return a.conf < b.conf;
          if (a.steps.size() != b.steps.size()) return a.steps.size() > b.steps.size();
          return a.current > b.current;
        });
    FrontierState cur = std::move(*best_it);
    frontier.erase(best_it);
    ++out.expansions_used;

    if (cur.steps.size() >= max_depth) continue;

    auto out_rels = store.outgoing_relations(cur.current, true);
    // Deterministic edge ordering by confidence desc, then relation_id asc.
    std::sort(out_rels.begin(), out_rels.end(),
              [](const BinaryRelationRecord* a, const BinaryRelationRecord* b) {
                if (std::fabs(a->confidence - b->confidence) > 1e-12) {
                  return a->confidence > b->confidence;
                }
                return a->relation_id < b->relation_id;
              });

    for (const auto* r : out_rels) {
      if (!r || !std::isfinite(r->confidence) || r->confidence < min_edge_confidence) {
        ++out.distractors_pruned;
        continue;
      }
      const BinaryConceptId nxt = store.resolve_canonical_id(r->target_concept_id);
      if (std::find(cur.visited.begin(), cur.visited.end(), nxt) != cur.visited.end()) {
        out.cycle_detected = true;
        continue;
      }

      // Compute composed relation type across hop using registered binary rules or transitivity.
      BinaryRelationTypeId next_eff_rel = r->relation_type_id;
      double decay = 0.94;
      bool composed_step = false;
      if (!cur.steps.empty() && cur.eff_rel != kInvalidMkbId) {
        const BinaryRelationType* prev_rt = store.find_relation_type(cur.eff_rel);
        bool valid_chain = false;
        if (prev_rt) {
          if (prev_rt->is_transitive && cur.eff_rel == r->relation_type_id) {
            next_eff_rel = cur.eff_rel;
            decay = 0.92;
            valid_chain = true;
          } else {
            for (const auto& rule : prev_rt->compositions) {
              if (rule.second_rel_type == r->relation_type_id) {
                next_eff_rel = rule.composed_rel_type;
                decay = std::isfinite(rule.confidence_decay)
                            ? std::clamp(rule.confidence_decay, 0.1, 1.0)
                            : 0.90;
                composed_step = true;
                valid_chain = true;
                break;
              }
            }
          }
        }
        // When filtering by a specific target_rel_type, only continue chains that follow
        // transitivity or a registered binary composition rule (prevents hallucinating typed
        // relations across non-transitive or unregistered intermediate edges).
        if (!valid_chain && target_rel_type != kInvalidMkbId) {
          ++out.distractors_pruned;
          continue;
        }
        if (!valid_chain) {
          next_eff_rel = r->relation_type_id;
          decay = 0.80;
        }
      }

      const double next_conf = std::clamp(cur.conf * r->confidence * decay, 0.0, 1.0);
      const bool edge_conf = (r->has_conflict && !r->resolved);
      const bool edge_neg = (r->polarity == Polarity::Negated);

      FrontierState ns;
      ns.current = nxt;
      ns.eff_rel = next_eff_rel;
      ns.conf = next_conf;
      ns.has_conflict = cur.has_conflict || edge_conf;
      ns.has_negation = cur.has_negation || edge_neg;
      ns.steps = cur.steps;
      ns.visited = cur.visited;
      ns.visited.push_back(nxt);

      MkbMultiHopStep st;
      st.from_concept = cur.current;
      st.relation_type = r->relation_type_id;
      st.to_concept = nxt;
      st.relation_id = r->relation_id;
      st.edge_confidence = r->confidence;
      st.composed_step = composed_step;
      st.conflicting_edge = edge_conf;
      st.polarity = r->polarity;
      st.experience_ids = r->experience_ids;
      ns.steps.push_back(std::move(st));

      push_unique_concept(out.reached_concepts, nxt);

      const bool goal_match =
          (goal_concept != kInvalidMkbId && nxt == goal_concept) &&
          (target_rel_type == kInvalidMkbId || next_eff_rel == target_rel_type);
      const bool open_rel_match =
          (goal_concept == kInvalidMkbId && target_rel_type != kInvalidMkbId &&
           next_eff_rel == target_rel_type);

      if (goal_match || open_rel_match) {
        if (ns.has_negation) found_negated_goal = true;
        else found_affirmed_goal = true;
        if (ns.has_conflict) ++goal_conflict_sources;
        if (open_rel_match && !ns.has_negation && !ns.has_conflict) {
          bool updated_t = false;
          for (auto& kv_t : open_target_best_conf) {
            if (kv_t.first == ns.current) {
              kv_t.second = std::max(kv_t.second, ns.conf);
              updated_t = true;
              break;
            }
          }
          if (!updated_t) open_target_best_conf.emplace_back(ns.current, ns.conf);
        }
        if (!found_any || ns.conf > best_goal.conf) {
          best_goal = ns;
          found_any = true;
        }
      }

      if (ns.steps.size() < max_depth && frontier.size() < 256) {
        frontier.push_back(std::move(ns));
      }
    }
  }

  if (!found_any) {
    out.path_found = false;
    out.incomplete_path = true;
    out.epistemic_uncertainty = 0.90;
    out.epistemic_state = EpistemicState::InsufficientInfo;
    out.contradiction_status = ContradictionStatus::InsufficientEvidence;
    return out;
  }

  out.path_found = true;
  out.path = best_goal.steps;
  out.hops_used = best_goal.steps.size();
  out.target_concept = best_goal.current;
  out.inferred_relation_type = best_goal.eff_rel;
  out.chain_confidence = best_goal.conf;
  out.epistemic_uncertainty = std::clamp(1.0 - best_goal.conf, 0.05, 1.0);
  out.uncertain_path = (best_goal.conf < 0.55);

  for (const auto& s : best_goal.steps) {
    for (BinaryExperienceId eid : s.experience_ids) {
      push_unique_exp(out.provenance_experience_ids, eid);
    }
  }

  const bool polarity_clash = (found_affirmed_goal && found_negated_goal);
  out.conflict_detected = best_goal.has_conflict || polarity_clash;

  if (!out.conflict_detected && goal_concept == kInvalidMkbId &&
      open_target_best_conf.size() >= 2) {
    BinaryConceptId runner_up_cid = kInvalidMkbId;
    double runner_up_conf = -1.0;
    for (const auto& kv_t : open_target_best_conf) {
      if (kv_t.first == best_goal.current) continue;
      if (kv_t.second > runner_up_conf) {
        runner_up_conf = kv_t.second;
        runner_up_cid = kv_t.first;
      }
    }
    if (runner_up_cid != kInvalidMkbId && runner_up_conf >= min_edge_confidence &&
        (best_goal.conf - runner_up_conf) <= 0.08) {
      out.ambiguity_detected = true;
      out.competing_target_concept = runner_up_cid;
      out.uncertain_path = true;
      out.epistemic_uncertainty = std::max(out.epistemic_uncertainty, 0.72);
    }
  }

  if (out.conflict_detected) {
    out.epistemic_state = EpistemicState::Contradictory;
    out.contradiction_status =
        (goal_conflict_sources >= 2 || out.provenance_experience_ids.size() >= 2)
            ? ContradictionStatus::MultiSource
            : ContradictionStatus::Direct;
    out.epistemic_uncertainty = std::max(out.epistemic_uncertainty, 0.78);
  } else if (out.ambiguity_detected) {
    out.epistemic_state = EpistemicState::Ambiguous;
    out.contradiction_status = ContradictionStatus::InsufficientEvidence;
  } else if (out.uncertain_path) {
    out.epistemic_state = EpistemicState::WeakEvidence;
    out.contradiction_status = ContradictionStatus::None;
  } else {
    out.epistemic_state = EpistemicState::Known;
    out.contradiction_status = ContradictionStatus::None;
  }
  return out;
}

LearningUpdateSummary MkbCognitiveEngine::apply_online_update(
    MkbConceptStore& store,
    BinaryConceptId cid,
    std::uint64_t step,
    std::uint32_t source_code,
    const std::vector<double>& obs_vec,
    const std::vector<double>& target_vec,
    const std::vector<std::pair<BinaryAttributeId, std::pair<AttributeValue, Polarity>>>& attrs,
    const std::vector<std::tuple<BinaryRelationTypeId, BinaryConceptId, Polarity>>& rels,
    double confidence,
    double evidence_weight) {
  return store.ingest_experience(source_code, step, cid, obs_vec, target_vec, attrs, rels,
                                 evidence_weight, confidence, 0, 0.96);
}

}  // namespace redqueen::mkb
