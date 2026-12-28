#include "redqueen/reasoning/multi_hop_reasoner.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace redqueen::reasoning {

namespace {

bool contains_str(const std::vector<std::string>& vec, const std::string& val) {
  return std::find(vec.begin(), vec.end(), val) != vec.end();
}

void add_unique_str(std::vector<std::string>& vec, const std::string& val) {
  if (!val.empty() && !contains_str(vec, val)) {
    vec.push_back(val);
  }
}

void add_unique_u64(std::vector<std::uint64_t>& vec, std::uint64_t val) {
  if (val != 0 && std::find(vec.begin(), vec.end(), val) == vec.end()) {
    vec.push_back(val);
  }
}

}  // namespace

MultiHopReasoner::MultiHopReasoner() {
  register_default_schemas();
}

void MultiHopReasoner::register_default_schemas() {
  schemas_.clear();

  // Transitive causal / enabling / hierarchical relations
  register_relation_schema({
      "causes", "*", "*", true, false, true, false,
      {"prevents", "blocks", "inhibits"},
      {{"causes", "causes", 0.92, true},
       {"enables", "causes", 0.90, true},
       {"implies", "causes", 0.88, true},
       {"prevents", "prevents", 0.85, true}},
      {}, {}
  });
  register_relation_schema({
      "enables", "*", "*", true, false, true, false,
      {"blocks", "prevents", "disables"},
      {{"enables", "enables", 0.93, true},
       {"causes", "causes", 0.90, true},
       {"leads_to", "enables", 0.90, true},
       {"unlocks", "enables", 0.90, true}},
      {}, {}
  });
  register_relation_schema({
      "implies", "*", "*", true, false, true, false,
      {"contradicts", "negates"},
      {{"implies", "implies", 0.92, true},
       {"causes", "implies", 0.88, true}},
      {}, {}
  });
  register_relation_schema({
      "requires", "*", "*", true, false, true, false,
      {"forbids", "blocks"},
      {{"requires", "requires", 0.92, true},
       {"enables", "requires", 0.88, true}},
      {}, {}
  });
  register_relation_schema({
      "leads_to", "*", "*", true, false, true, false,
      {"blocks", "prevents"},
      {{"leads_to", "leads_to", 0.92, true},
       {"enables", "leads_to", 0.90, true},
       {"causes", "leads_to", 0.88, true}},
      {}, {}
  });
  register_relation_schema({
      "part_of", "*", "*", true, false, true, false,
      {"disjoint_from"},
      {{"part_of", "part_of", 0.94, true},
       {"located_in", "located_in", 0.90, true}},
      {}, {}
  });
  register_relation_schema({
      "located_in", "*", "*", true, false, true, false,
      {"disjoint_from"},
      {{"located_in", "located_in", 0.93, true}},
      {}, {}
  });
  register_relation_schema({
      "is_a", "*", "*", true, false, true, false,
      {"disjoint_from"},
      {{"is_a", "is_a", 0.95, true}},
      {}, {}
  });
  register_relation_schema({
      "unlocks", "*", "*", false, false, true, false,
      {"locks", "blocks"},
      {{"enables", "enables", 0.90, true},
       {"leads_to", "enables", 0.88, true}},
      {}, {}
  });

  // Explicitly NON-transitive relations (must NOT blindly chain across hops)
  register_relation_schema({
      "near", "*", "*", false, true, false, false,
      {"far_from"},
      {},
      {}, {}
  });
  register_relation_schema({
      "friend_of", "*", "*", false, true, false, false,
      {"enemy_of"},
      {},
      {}, {}
  });
  register_relation_schema({
      "opposite_of", "*", "*", false, true, false, false,
      {"same_as"},
      {},
      {}, {}
  });
  register_relation_schema({
      "blocks", "*", "*", false, false, true, false,
      {"enables", "causes", "unlocks"},
      {},
      {}, {}
  });
  register_relation_schema({
      "prevents", "*", "*", false, false, true, false,
      {"causes", "enables", "leads_to"},
      {},
      {}, {}
  });
  register_relation_schema({
      "sibling_of", "*", "*", false, true, false, false,
      {},
      {},
      {}, {}
  });
  register_relation_schema({
      "transforms", "*", "*", true, false, false, false,
      {"destroys"},
      {{"transforms", "transforms", 0.91, true}},
      {}, {}
  });
}

void MultiHopReasoner::register_relation_schema(const RelationTypeSchema& schema) {
  if (!schema.relation_name.empty()) {
    schemas_[schema.relation_name] = schema;
  }
}

const RelationTypeSchema* MultiHopReasoner::find_schema(const std::string& relation) const noexcept {
  auto it = schemas_.find(relation);
  return (it != schemas_.end()) ? &it->second : nullptr;
}

std::uint64_t MultiHopReasoner::add_edge(TypedKnowledgeEdge edge, VsaReasoningEngine* vsa_opt) {
  if (edge.edge_id == 0) {
    edge.edge_id = next_edge_id_++;
  } else if (edge.edge_id >= next_edge_id_) {
    next_edge_id_ = edge.edge_id + 1;
  }
  edge.confidence = std::clamp(edge.confidence, 0.0, 1.0);
  edge.evidence_weight = std::clamp(edge.evidence_weight, 0.0, 2.0);
  if (vsa_opt != nullptr && edge.vsa_vector.empty() && !edge.subject.empty() &&
      !edge.relation.empty() && !edge.object.empty()) {
    edge.vsa_vector = vsa_opt->encode_relation(edge.subject, edge.relation, edge.object);
  }
  edges_.push_back(std::move(edge));
  return edges_.back().edge_id;
}

bool MultiHopReasoner::update_edge_confidence(std::uint64_t edge_id,
                                              double new_conf,
                                              bool resolved) {
  for (auto& e : edges_) {
    if (e.edge_id == edge_id) {
      e.confidence = std::clamp(new_conf, 0.0, 1.0);
      e.resolved = resolved;
      if (resolved) e.has_conflict = false;
      return true;
    }
  }
  return false;
}

void MultiHopReasoner::clear_edges() {
  edges_.clear();
}

bool MultiHopReasoner::types_compatible(const std::string& actual,
                                        const std::string& expected) const noexcept {
  if (expected.empty() || expected == "*" || actual.empty() || actual == "*") {
    return true;
  }
  return actual == expected;
}

bool MultiHopReasoner::relations_incompatible(const std::string& rel_a,
                                              const std::string& rel_b) const noexcept {
  if (rel_a.empty() || rel_b.empty()) return false;
  if (const auto* sa = find_schema(rel_a)) {
    if (contains_str(sa->incompatible_relations, rel_b)) return true;
  }
  if (const auto* sb = find_schema(rel_b)) {
    if (contains_str(sb->incompatible_relations, rel_a)) return true;
  }
  return false;
}

bool MultiHopReasoner::check_composition(const std::string& prev_rel,
                                         const std::string& next_rel,
                                         std::string& out_composed,
                                         double& out_decay,
                                         std::string& out_reason) const {
  if (prev_rel.empty()) {
    out_composed = next_rel;
    out_decay = 1.0;
    return true;
  }
  const auto* prev_schema = find_schema(prev_rel);
  const auto* next_schema = find_schema(next_rel);

  if (prev_schema != nullptr) {
    for (const auto& rule : prev_schema->compositions) {
      if (rule.second_relation == next_rel) {
        out_composed = rule.composed_relation;
        out_decay = rule.confidence_decay;
        return true;
      }
    }
  }
  if (prev_rel == next_rel) {
    if (prev_schema != nullptr && prev_schema->is_transitive) {
      out_composed = prev_rel;
      out_decay = 0.92;
      return true;
    }
    if (prev_schema == nullptr) {
      // Unknown relation with no schema cannot silently assume transitivity.
      out_reason = "unregistered_relation_not_transitive:" + prev_rel;
      return false;
    }
    out_reason = "non_transitive_relation:" + prev_rel;
    return false;
  }
  if (next_schema != nullptr && next_schema->is_transitive && prev_schema != nullptr &&
      prev_schema->is_transitive && !relations_incompatible(prev_rel, next_rel)) {
    out_composed = next_rel;
    out_decay = 0.88;
    return true;
  }
  out_reason = "invalid_composition:" + prev_rel + "+" + next_rel;
  return false;
}

std::string MultiHopReasoner::canonical_state_key(const std::string& node,
                                                  const std::string& composed_rel,
                                                  const std::vector<std::string>& state_tags) {
  std::vector<std::string> sorted = state_tags;
  std::sort(sorted.begin(), sorted.end());
  std::string key = node + "|" + composed_rel + "|";
  for (const auto& t : sorted) {
    key += t;
    key.push_back(';');
  }
  return key;
}

MultiHopResult MultiHopReasoner::query(const MultiHopQuery& q,
                                       const std::vector<TypedKnowledgeEdge>& transient_edges,
                                       VsaReasoningEngine* vsa_opt) const {
  MultiHopResult res;
  if (q.start_node.empty()) {
    res.decision = AbstentionDecision::InsufficientEvidence;
    res.rationale = "empty_start_node";
    return res;
  }
  if (q.mode == MultiHopSearchMode::NoSearchBaseline) {
    res.decision = AbstentionDecision::Abstain;
    res.rationale = "no_search_baseline";
    return res;
  }

  // Merge active KB edges + transient query edges with deterministic edge IDs.
  std::vector<TypedKnowledgeEdge> pool;
  pool.reserve(edges_.size() + transient_edges.size());
  for (const auto& e : edges_) {
    if (e.active) pool.push_back(e);
  }
  std::uint64_t temp_id = next_edge_id_ + 1000000ULL;
  for (auto e : transient_edges) {
    if (!e.active) continue;
    if (e.edge_id == 0) e.edge_id = temp_id++;
    if (vsa_opt != nullptr && e.vsa_vector.empty() && !e.subject.empty() &&
        !e.relation.empty() && !e.object.empty()) {
      e.vsa_vector = vsa_opt->encode_relation(e.subject, e.relation, e.object);
    }
    pool.push_back(std::move(e));
  }

  if (pool.empty()) {
    res.decision = AbstentionDecision::InsufficientEvidence;
    res.rationale = "empty_knowledge_graph";
    return res;
  }

  // Pre-scan direct contradictions across identical (subj, rel) or incompatible relations on same pair.
  std::unordered_map<std::string, std::vector<std::size_t>> pair_edges;
  for (std::size_t i = 0; i < pool.size(); ++i) {
    pair_edges[pool[i].subject + "->" + pool[i].object].push_back(i);
  }

  const std::size_t effective_depth =
      (q.mode == MultiHopSearchMode::RelationRetrievalOnly)
          ? 1
          : std::clamp<std::size_t>(q.max_depth, 1, 8);
  const std::size_t effective_beam =
      (q.mode == MultiHopSearchMode::GreedySearch)
          ? 1
          : std::clamp<std::size_t>(q.beam_width, 1, 16);
  const std::size_t max_exp = std::max<std::size_t>(1, q.max_expansions);

  MultiHopCandidatePath root;
  root.nodes.push_back(q.start_node);
  root.node_types.push_back(q.start_type.empty() ? "*" : q.start_type);
  root.current_state_tags = q.initial_state_tags;
  root.raw_confidence = 1.0;
  root.score = 1.0;
  if (vsa_opt != nullptr) {
    root.vsa_state_vec = vsa_opt->symbol(q.start_node);
  }

  std::vector<MultiHopCandidatePath> frontier;
  frontier.push_back(std::move(root));
  std::vector<MultiHopCandidatePath> completed;

  std::unordered_map<std::string, double> global_best_state_score;
  global_best_state_score[canonical_state_key(q.start_node, "", q.initial_state_tags)] = 1.0;

  for (std::size_t depth = 0;
       depth < effective_depth && !frontier.empty() && res.nodes_expanded < max_exp;
       ++depth) {
    std::vector<MultiHopCandidatePath> next_frontier;
    for (const auto& br : frontier) {
      if (br.reached_goal || br.hit_cycle || br.pruned) {
        completed.push_back(br);
        continue;
      }
      const std::string& cur_node = br.nodes.back();
      const std::string& cur_type = br.node_types.back();

      std::vector<const TypedKnowledgeEdge*> outgoing;
      for (const auto& e : pool) {
        if (e.subject == cur_node) {
          outgoing.push_back(&e);
        }
      }
      if (outgoing.empty()) {
        if (br.hops.size() > 0) completed.push_back(br);
        continue;
      }

      // Deterministic ordering so search is reproducible across builds/platforms.
      std::sort(outgoing.begin(), outgoing.end(),
                [](const TypedKnowledgeEdge* a, const TypedKnowledgeEdge* b) {
                  if (std::abs(a->confidence - b->confidence) > 1e-12) {
                    return a->confidence > b->confidence;
                  }
                  if (a->object != b->object) return a->object < b->object;
                  return a->relation < b->relation;
                });

      for (const auto* edge : outgoing) {
        if (res.nodes_expanded >= max_exp) {
          res.budget_exhausted = true;
          ++res.branches_pruned;
          break;
        }
        ++res.nodes_expanded;

        const RelationTypeSchema* rschema = find_schema(edge->relation);

        // 1. Cycle check
        if (q.ablation.enable_cycle_dedup && contains_str(br.nodes, edge->object)) {
          ++res.cycles_rejected;
          res.cycle_detected = true;
          add_unique_str(res.rejection_reasons, "cycle_rejected:" + cur_node + "->" + edge->object);
          continue;
        }

        // 2. Type compatibility check
        if (q.ablation.enable_type_checks) {
          const std::string eff_subj_type =
              (edge->subject_type.empty() || edge->subject_type == "*") ? cur_type : edge->subject_type;
          const std::string schema_subj = rschema ? rschema->subject_type : "*";
          const std::string schema_obj = rschema ? rschema->object_type : "*";
          if (!types_compatible(cur_type, edge->subject_type) ||
              !types_compatible(eff_subj_type, schema_subj) ||
              !types_compatible(edge->object_type, schema_obj)) {
            ++res.type_mismatch_rejected;
            ++res.branches_pruned;
            add_unique_str(res.rejection_reasons,
                           "type_mismatch:" + cur_node + "(" + cur_type + ")-[" + edge->relation + "]");
            continue;
          }
        }

        // 3. Transitivity & composition check
        std::string next_composed = edge->relation;
        double comp_decay = 1.0;
        if (q.ablation.enable_transitivity_checks && !br.composed_relation.empty()) {
          std::string comp_reason;
          if (!check_composition(br.composed_relation, edge->relation, next_composed, comp_decay,
                                 comp_reason)) {
            ++res.invalid_transitivity_rejected;
            ++res.branches_pruned;
            add_unique_str(res.rejection_reasons, comp_reason);
            continue;
          }
        } else if (!br.composed_relation.empty()) {
          next_composed = edge->relation;
          comp_decay = 0.92;
        }

        // 4. Intermediate state & precondition checks
        std::vector<std::string> next_state_tags = br.current_state_tags;
        bool precond_ok = true;
        std::string pre_fail_reason;
        if (q.ablation.enable_intermediate_state_tracking) {
          for (const auto& pc : edge->preconditions) {
            if (!contains_str(next_state_tags, pc)) {
              precond_ok = false;
              pre_fail_reason = "missing_precondition:" + pc;
              break;
            }
          }
          if (precond_ok && rschema != nullptr) {
            for (const auto& pc : rschema->precondition_tags) {
              if (!contains_str(next_state_tags, pc)) {
                precond_ok = false;
                pre_fail_reason = "missing_schema_precondition:" + pc;
                break;
              }
            }
          }
          if (precond_ok) {
            for (const auto& c : q.active_constraints) {
              if (contains_str(edge->effects, "violates:" + c) ||
                  c == ("forbid_rel:" + edge->relation) ||
                  c == ("forbid_node:" + edge->object)) {
                precond_ok = false;
                pre_fail_reason = "constraint_violated:" + c;
                break;
              }
            }
          }
          if (!precond_ok) {
            ++res.precondition_rejected;
            ++res.branches_pruned;
            add_unique_str(res.rejection_reasons, pre_fail_reason);
            continue;
          }
          for (const auto& ef : edge->effects) add_unique_str(next_state_tags, ef);
          if (rschema != nullptr) {
            for (const auto& ef : rschema->effect_tags) add_unique_str(next_state_tags, ef);
          }
          add_unique_str(next_state_tags, "visited_rel:" + edge->relation);
        }

        // 5. Contradiction checks
        bool edge_conflict = (edge->has_conflict && !edge->resolved);
        if (q.ablation.enable_contradiction_checks) {
          for (const auto& prev_rel : br.relations) {
            if (relations_incompatible(prev_rel, edge->relation)) {
              edge_conflict = true;
              break;
            }
          }
          auto pit = pair_edges.find(edge->subject + "->" + edge->object);
          if (pit != pair_edges.end()) {
            for (std::size_t idx : pit->second) {
              if (relations_incompatible(pool[idx].relation, edge->relation)) {
                edge_conflict = true;
                break;
              }
            }
          }
        }

        // 6. Confidence & VSA state propagation
        const double raw_edge_conf = std::clamp(edge->confidence, 0.0, 1.0);
        double hop_conf = q.ablation.enable_confidence_propagation
                              ? (raw_edge_conf * comp_decay *
                                 std::clamp(0.6 + 0.4 * edge->evidence_weight, 0.4, 1.2))
                              : 0.85;
        hop_conf = std::clamp(hop_conf, 0.01, 1.0);
        double cum_conf = q.ablation.enable_confidence_propagation
                              ? (br.raw_confidence * hop_conf)
                              : br.raw_confidence;
        double conflict_penalty = (q.ablation.enable_contradiction_checks && edge_conflict) ? 0.32 : 1.0;

        double vsa_align = 0.0;
        math::Vector next_vsa_state = br.vsa_state_vec;
        if (vsa_opt != nullptr && !edge->vsa_vector.empty()) {
          const math::Vector expected_rel =
              vsa_opt->encode_relation(edge->subject, edge->relation, edge->object);
          vsa_align = std::clamp(vsa_opt->similarity(edge->vsa_vector, expected_rel), -1.0, 1.0);
          const math::Vector shifted = vsa_opt->permute(expected_rel, static_cast<std::ptrdiff_t>(depth + 1));
          if (next_vsa_state.size() == shifted.size()) {
            next_vsa_state = vsa_opt->bundle({next_vsa_state, shifted});
          } else {
            next_vsa_state = shifted;
          }
        }

        MultiHopCandidatePath nb = br;
        nb.nodes.push_back(edge->object);
        nb.node_types.push_back(edge->object_type.empty() ? "*" : edge->object_type);
        nb.relations.push_back(edge->relation);
        nb.current_state_tags = std::move(next_state_tags);
        nb.composed_relation = next_composed;
        nb.vsa_state_vec = std::move(next_vsa_state);
        nb.raw_confidence = std::clamp(cum_conf, 0.0, 1.0);
        nb.has_conflict = nb.has_conflict || edge_conflict;
        if (nb.has_conflict) ++res.contradictions_found;

        const double goal_bonus =
            (!q.target_goal.empty() && edge->object == q.target_goal) ? 1.15 : 1.0;
        const double rel_bonus =
            (!q.target_relation.empty() && nb.composed_relation == q.target_relation) ? 1.08 : 1.0;
        nb.score = nb.raw_confidence * conflict_penalty * goal_bonus * rel_bonus;

        HopStepRecord hrec;
        hrec.hop_index = depth + 1;
        hrec.edge_id = edge->edge_id;
        hrec.subject = edge->subject;
        hrec.subject_type = edge->subject_type;
        hrec.relation = edge->relation;
        hrec.composed_relation_so_far = nb.composed_relation;
        hrec.object = edge->object;
        hrec.object_type = edge->object_type;
        hrec.edge_confidence = raw_edge_conf;
        hrec.cumulative_confidence = nb.raw_confidence;
        hrec.vsa_alignment = vsa_align;
        hrec.source_id = edge->source_id;
        hrec.experience_id = edge->experience_id;
        hrec.provenance = edge->provenance;
        hrec.has_conflict = edge_conflict;
        hrec.intermediate_state_tags = nb.current_state_tags;
        nb.hops.push_back(std::move(hrec));

        // Canonical state+path deduplication across beam
        if (q.ablation.enable_cycle_dedup) {
          const std::string skey = canonical_state_key(
              edge->object, nb.composed_relation,
              q.ablation.enable_intermediate_state_tracking ? nb.current_state_tags
                                                          : std::vector<std::string>{});
          auto it = global_best_state_score.find(skey);
          if (it != global_best_state_score.end() && nb.score <= it->second + 1e-12) {
            ++res.duplicates_pruned;
            ++res.branches_pruned;
            continue;
          }
          global_best_state_score[skey] = nb.score;
        }

        if (!q.target_goal.empty() && edge->object == q.target_goal) {
          nb.reached_goal = true;
          completed.push_back(std::move(nb));
          continue;
        }
        next_frontier.push_back(std::move(nb));
      }
    }

    std::sort(next_frontier.begin(), next_frontier.end(),
              [](const MultiHopCandidatePath& a, const MultiHopCandidatePath& b) {
                if (std::abs(a.score - b.score) > 1e-12) return a.score > b.score;
                return a.hops.size() < b.hops.size();
              });
    if (next_frontier.size() > effective_beam) {
      res.branches_pruned += (next_frontier.size() - effective_beam);
      next_frontier.resize(effective_beam);
    }
    frontier = std::move(next_frontier);
  }

  for (auto& rem : frontier) {
    if (!rem.hops.empty()) completed.push_back(std::move(rem));
  }

  // Filter valid candidate paths matching goal/relation criteria if specified.
  std::vector<const MultiHopCandidatePath*> candidates;
  for (const auto& p : completed) {
    if (p.hops.empty() || p.hit_cycle) continue;
    if (!q.target_goal.empty() && !p.reached_goal) continue;
    if (!q.target_relation.empty() && p.composed_relation != q.target_relation && !p.reached_goal) {
      continue;
    }
    candidates.push_back(&p);
  }
  // If target_goal was omitted and target_relation filter yielded nothing, allow non-empty paths.
  if (candidates.empty() && q.target_goal.empty()) {
    for (const auto& p : completed) {
      if (!p.hops.empty() && !p.hit_cycle) candidates.push_back(&p);
    }
  }

  if (candidates.empty()) {
    res.found = false;
    res.abstained = true;
    res.decision = (res.contradictions_found > 0)
                       ? AbstentionDecision::ContradictoryEvidence
                       : AbstentionDecision::InsufficientEvidence;
    res.rationale = (res.invalid_transitivity_rejected > 0)
                        ? "no_valid_typed_path_after_transitivity_filter"
                        : "no_valid_multi_hop_path";
    res.explored_paths = std::move(completed);
    return res;
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const MultiHopCandidatePath* a, const MultiHopCandidatePath* b) {
              if (a->reached_goal != b->reached_goal) return a->reached_goal > b->reached_goal;
              if (a->has_conflict != b->has_conflict) return a->has_conflict < b->has_conflict;
              if (std::abs(a->score - b->score) > 1e-12) return a->score > b->score;
              return a->hops.size() < b->hops.size();
            });

  const MultiHopCandidatePath* best = candidates[0];
  double runner_up_conf = 0.0;
  bool distinct_competing_outcome = false;
  bool incompatible_competing_outcome = false;

  for (std::size_t i = 1; i < candidates.size(); ++i) {
    const MultiHopCandidatePath* alt = candidates[i];
    const bool diff_end = (alt->nodes.back() != best->nodes.back());
    const bool diff_rel = (alt->composed_relation != best->composed_relation);
    if (diff_end || diff_rel) {
      runner_up_conf = std::max(runner_up_conf, alt->raw_confidence);
      distinct_competing_outcome = true;
      if (relations_incompatible(best->composed_relation, alt->composed_relation)) {
        incompatible_competing_outcome = true;
      }
      if (q.ablation.enable_contradiction_checks && diff_end &&
          std::abs(best->raw_confidence - alt->raw_confidence) < q.ambiguity_margin) {
        res.ambiguity_detected = true;
      }
    }
  }

  res.best_path = *best;
  res.found = true;
  res.conclusion_node = best->nodes.back();
  res.conclusion_type = best->node_types.back();
  res.composed_relation = best->composed_relation;
  res.calibrated_confidence = std::clamp(best->raw_confidence, 0.0, 1.0);
  res.runner_up_confidence = runner_up_conf;
  res.confidence_margin =
      distinct_competing_outcome ? (res.calibrated_confidence - runner_up_conf)
                                 : res.calibrated_confidence;
  res.hops_used = best->hops.size();
  res.final_intermediate_state_tags = best->current_state_tags;
  for (const auto& h : best->hops) {
    add_unique_u64(res.supporting_edge_ids, h.edge_id);
    if (!h.source_id.empty()) {
      res.provenance_chain.push_back(h.source_id + ":" + h.subject + "-[" + h.relation + "]->" +
                                     h.object);
    }
  }

  if (q.ablation.enable_contradiction_checks &&
      (best->has_conflict || incompatible_competing_outcome)) {
    res.contradiction_detected = true;
  }

  if (res.contradiction_detected && best->has_conflict) {
    res.decision = AbstentionDecision::ContradictoryEvidence;
    res.abstained = true;
    res.rationale = "unresolved_contradiction_in_winning_chain";
  } else if (res.ambiguity_detected && q.ablation.enable_contradiction_checks) {
    res.decision = AbstentionDecision::Ambiguous;
    res.abstained = true;
    res.rationale = "competing_multi_hop_conclusions_within_ambiguity_margin";
  } else if (res.calibrated_confidence < q.min_confidence_threshold) {
    res.decision = AbstentionDecision::InsufficientEvidence;
    res.abstained = true;
    res.rationale = "chain_confidence_below_threshold";
  } else {
    res.decision = AbstentionDecision::Prediction;
    res.abstained = false;
    res.rationale = "valid_typed_multi_hop_chain";
  }

  if (completed.size() > 24) completed.resize(24);
  res.explored_paths = std::move(completed);
  return res;
}

}  // namespace redqueen::reasoning
