#include "redqueen/reasoning/structural_transfer.hpp"

#include "redqueen/math/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>

namespace redqueen::reasoning {

namespace {

bool contains_s(const std::vector<std::string>& v, const std::string& s) {
  return std::find(v.begin(), v.end(), s) != v.end();
}

void push_uniq(std::vector<std::string>& v, const std::string& s) {
  if (!s.empty() && !contains_s(v, s)) v.push_back(s);
}

double vec_cosine_safe(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  if (na <= 1e-12 || nb <= 1e-12) return 0.0;
  return std::clamp(dot / (std::sqrt(na) * std::sqrt(nb)), -1.0, 1.0);
}

std::string pair_key(const std::string& src_id, const std::string& tgt_dom) {
  return src_id + "=>" + tgt_dom;
}

}  // namespace

const char* transfer_decision_name(TransferDecision d) noexcept {
  switch (d) {
    case TransferDecision::Apply:
      return "Apply";
    case TransferDecision::Adapt:
      return "Adapt";
    case TransferDecision::RejectNegativeTransfer:
      return "RejectNegativeTransfer";
    case TransferDecision::DeferInsufficientStructuralMatch:
      return "DeferInsufficientStructuralMatch";
  }
  return "Unknown";
}

void StructuralAdapter::register_schema(StructureGraph schema) {
  if (schema.schema_id.empty()) return;
  for (auto& existing : schemas_) {
    if (existing.schema_id == schema.schema_id) {
      existing = std::move(schema);
      return;
    }
  }
  if (schemas_.size() >= 64) {
    auto worst = std::min_element(schemas_.begin(), schemas_.end(),
                                  [](const StructureGraph& a, const StructureGraph& b) {
                                    return a.reliability_ema < b.reliability_ema;
                                  });
    if (worst != schemas_.end()) schemas_.erase(worst);
  }
  schemas_.push_back(std::move(schema));
}

void StructuralAdapter::clear() {
  schemas_.clear();
  pair_ledger_.clear();
}

StructureGraph StructuralAdapter::extract_from_typed_edges(
    const std::string& schema_id,
    const std::string& domain_id,
    const std::vector<TypedKnowledgeEdge>& edges,
    const math::Vector& transform_delta,
    const math::Vector& subgoal_rel_delta) {
  StructureGraph g;
  g.schema_id = schema_id;
  g.domain_id = domain_id;
  g.transform_delta = transform_delta;
  g.subgoal_rel_delta = subgoal_rel_delta;

  std::unordered_map<std::string, std::size_t> name_to_idx;
  auto ensure_node = [&](const std::string& name, const std::string& sem_type) -> std::size_t {
    auto it = name_to_idx.find(name);
    if (it != name_to_idx.end()) return it->second;
    std::size_t idx = g.nodes.size();
    StructureNode nd;
    nd.name = name;
    nd.role = "role_" + std::to_string(idx);
    nd.semantic_type = sem_type.empty() ? "*" : sem_type;
    if (sem_type == "goal") nd.is_goal_role = true;
    if (sem_type == "hazard") nd.is_hazard_role = true;
    if (sem_type == "switch") nd.is_switch_role = true;
    g.nodes.push_back(std::move(nd));
    name_to_idx[name] = idx;
    return idx;
  };

  for (const auto& e : edges) {
    if (!e.active) continue;
    const std::size_t si = ensure_node(e.subject, e.subject_type);
    const std::size_t di = ensure_node(e.object, e.object_type);
    StructureEdge se;
    se.src_idx = si;
    se.dst_idx = di;
    se.relation = e.relation;
    se.weight = e.confidence;
    const bool neg_rel = (e.relation == "blocks" || e.relation == "prevents" ||
                          e.relation == "inhibits" || e.relation == "hazards");
    se.causal_sign = neg_rel ? -1.0 : 1.0;
    se.is_causal = true;
    if (!e.preconditions.empty()) {
      se.precondition_tag = e.preconditions.front();
      for (const auto& p : e.preconditions) push_uniq(g.preconditions, p);
    }
    if (!e.effects.empty()) {
      se.effect_tag = e.effects.front();
      for (const auto& ef : e.effects) push_uniq(g.invariants, ef);
    }
    g.edges.push_back(std::move(se));
  }
  return g;
}

double StructuralAdapter::compute_surface_similarity(const StructureGraph& a,
                                                     const StructureGraph& b) {
  if (a.nodes.empty() || b.nodes.empty()) return 0.0;

  // Name/token overlap + raw unaligned feature similarity (deliberately superficial!)
  std::unordered_set<std::string> names_a;
  for (const auto& n : a.nodes) {
    if (!n.name.empty()) names_a.insert(n.name);
  }
  std::size_t overlap = 0;
  std::unordered_set<std::string> union_names = names_a;
  for (const auto& n : b.nodes) {
    if (!n.name.empty()) {
      if (names_a.count(n.name) > 0) ++overlap;
      union_names.insert(n.name);
    }
  }
  const double name_jacc =
      union_names.empty() ? 0.0
                          : static_cast<double>(overlap) / static_cast<double>(union_names.size());

  // Unaligned node feature similarity across matching positional indices
  const std::size_t min_n = std::min(a.nodes.size(), b.nodes.size());
  double feat_sim_sum = 0.0;
  std::size_t feat_cnt = 0;
  for (std::size_t i = 0; i < min_n; ++i) {
    if (!a.nodes[i].feature_sig.empty() && !b.nodes[i].feature_sig.empty()) {
      feat_sim_sum += 0.5 * (1.0 + vec_cosine_safe(a.nodes[i].feature_sig, b.nodes[i].feature_sig));
      ++feat_cnt;
    }
  }
  const double feat_sim = (feat_cnt > 0) ? (feat_sim_sum / static_cast<double>(feat_cnt)) : 0.0;

  // Raw domain/transform appearance similarity (unmapped)
  double raw_delta_sim = 0.0;
  if (!a.transform_delta.empty() && !b.transform_delta.empty()) {
    raw_delta_sim = 0.5 * (1.0 + vec_cosine_safe(a.transform_delta, b.transform_delta));
  }

  if (feat_cnt > 0 && !a.transform_delta.empty() && !b.transform_delta.empty()) {
    return std::clamp(0.45 * name_jacc + 0.35 * feat_sim + 0.20 * raw_delta_sim, 0.0, 1.0);
  }
  if (feat_cnt > 0) {
    return std::clamp(0.55 * name_jacc + 0.45 * feat_sim, 0.0, 1.0);
  }
  return std::clamp(name_jacc, 0.0, 1.0);
}

double StructuralAdapter::compute_functional_equivalence(const StructureGraph& a,
                                                         const StructureGraph& b,
                                                         const std::vector<int>& mapping) {
  // Compare transform magnitudes & role-aligned state delta behavior, invariant to label renaming.
  double edge_flow_match = 0.0;
  std::size_t matched_edges = 0;
  for (const auto& ea : a.edges) {
    if (ea.src_idx >= mapping.size() || ea.dst_idx >= mapping.size()) continue;
    const int tb_s = mapping[ea.src_idx];
    const int tb_d = mapping[ea.dst_idx];
    if (tb_s < 0 || tb_d < 0) continue;
    for (const auto& eb : b.edges) {
      if (static_cast<int>(eb.src_idx) == tb_s && static_cast<int>(eb.dst_idx) == tb_d) {
        const double w_sim = 1.0 - std::min(1.0, std::abs(ea.weight - eb.weight));
        const double s_sim = (ea.causal_sign * eb.causal_sign > 0.0) ? 1.0 : 0.0;
        edge_flow_match += 0.5 * w_sim + 0.5 * s_sim;
        ++matched_edges;
        break;
      }
    }
  }
  const double denom_e = static_cast<double>(std::max<std::size_t>(1, std::max(a.edges.size(), b.edges.size())));
  const double flow_score = edge_flow_match / denom_e;

  double transform_score = flow_score;
  if (!a.transform_delta.empty() && !b.transform_delta.empty()) {
    const double na = math::l2_norm(a.transform_delta.span());
    const double nb = math::l2_norm(b.transform_delta.span());
    const double mag_sim =
        (na + nb > 1e-9) ? (1.0 - std::min(1.0, std::abs(na - nb) / std::max(na, nb))) : 1.0;
    const double cos_t = 0.5 * (1.0 + vec_cosine_safe(a.transform_delta, b.transform_delta));
    transform_score = 0.55 * flow_score + 0.25 * mag_sim + 0.20 * cos_t;
  } else if (matched_edges == 0 && !a.subgoal_rel_delta.empty() && !b.subgoal_rel_delta.empty()) {
    transform_score = 0.5 * (1.0 + vec_cosine_safe(a.subgoal_rel_delta, b.subgoal_rel_delta));
  }
  return std::clamp(transform_score, 0.0, 1.0);
}

math::Vector StructuralAdapter::adapt_vector_by_mapping(const math::Vector& src_vec,
                                                        const StructureGraph& a,
                                                        const StructureGraph& b,
                                                        const std::vector<int>& mapping) {
  if (src_vec.empty()) return {};
  math::Vector out = src_vec;
  // If role mapping reveals aligned coordinate roles (feature signatures encode active target basis),
  // align magnitude/direction safely to target transform scale when available.
  if (!b.transform_delta.empty() && b.transform_delta.size() == src_vec.size() &&
      !a.transform_delta.empty() && a.transform_delta.size() == src_vec.size()) {
    const double na = math::l2_norm(a.transform_delta.span());
    const double nb = math::l2_norm(b.transform_delta.span());
    if (na > 1e-9 && nb > 1e-9) {
      const double scale = std::clamp(nb / na, 0.25, 4.0);
      for (double& x : out.span()) x *= scale;
    }
  }
  (void)mapping;
  return out;
}

TransferCandidate StructuralAdapter::align_and_evaluate(
    const StructureGraph& source,
    const StructureGraph& target,
    const std::vector<std::string>& target_constraints,
    bool enable_negative_transfer_guard) const {
  TransferCandidate cand;
  cand.source_schema_id = source.schema_id;
  cand.target_domain_id = target.domain_id;
  cand.metrics.surface_similarity = compute_surface_similarity(source, target);

  if (source.nodes.empty() || target.nodes.empty()) {
    cand.decision = TransferDecision::DeferInsufficientStructuralMatch;
    cand.validation_passed = false;
    cand.notes = "empty_structure_graph";
    return cand;
  }

  // Precompute in/out degrees for role compatibility pruning.
  std::vector<std::size_t> src_in(source.nodes.size(), 0), src_out(source.nodes.size(), 0);
  std::vector<std::size_t> tgt_in(target.nodes.size(), 0), tgt_out(target.nodes.size(), 0);
  for (const auto& e : source.edges) {
    if (e.src_idx < source.nodes.size()) ++src_out[e.src_idx];
    if (e.dst_idx < source.nodes.size()) ++src_in[e.dst_idx];
  }
  for (const auto& e : target.edges) {
    if (e.src_idx < target.nodes.size()) ++tgt_out[e.src_idx];
    if (e.dst_idx < target.nodes.size()) ++tgt_in[e.dst_idx];
  }

  auto node_compat = [&](std::size_t si, std::size_t ti) -> double {
    const auto& sn = source.nodes[si];
    const auto& tn = target.nodes[ti];
    if (sn.semantic_type != "*" && tn.semantic_type != "*" &&
        sn.semantic_type != tn.semantic_type) {
      return -1.0;  // Hard type mismatch
    }
    if (sn.is_goal_role != tn.is_goal_role || sn.is_hazard_role != tn.is_hazard_role ||
        sn.is_switch_role != tn.is_switch_role) {
      return -1.0;
    }
    const double d_in = std::abs(static_cast<double>(src_in[si]) - static_cast<double>(tgt_in[ti]));
    const double d_out = std::abs(static_cast<double>(src_out[si]) - static_cast<double>(tgt_out[ti]));
    const double deg_sim = 1.0 / (1.0 + 0.5 * (d_in + d_out));
    const double role_bonus = (!sn.role.empty() && sn.role == tn.role) ? 0.15 : 0.0;
    return std::clamp(deg_sim + role_bonus, 0.0, 1.0);
  };

  auto score_mapping = [&](const std::vector<int>& map,
                           double& out_struct_sim,
                           double& out_causal_equiv,
                           std::size_t& out_causal_inversions) {
    std::size_t mapped_nodes = 0;
    double node_compat_sum = 0.0;
    for (std::size_t si = 0; si < source.nodes.size(); ++si) {
      if (map[si] >= 0) {
        ++mapped_nodes;
        node_compat_sum += std::max(0.0, node_compat(si, static_cast<std::size_t>(map[si])));
      }
    }
    const double node_cov =
        node_compat_sum / static_cast<double>(std::max(source.nodes.size(), target.nodes.size()));

    double edge_struct_sum = 0.0;
    double causal_sum = 0.0;
    std::size_t causal_total = 0;
    std::size_t causal_inversions = 0;

    for (const auto& se : source.edges) {
      if (se.is_causal) ++causal_total;
      if (se.src_idx >= map.size() || se.dst_idx >= map.size()) continue;
      const int ts = map[se.src_idx];
      const int td = map[se.dst_idx];
      if (ts < 0 || td < 0) continue;

      bool exact_match = false;
      bool dir_match = false;
      bool sign_inverted = false;
      for (const auto& te : target.edges) {
        if (static_cast<int>(te.src_idx) == ts && static_cast<int>(te.dst_idx) == td) {
          dir_match = true;
          if (te.relation == se.relation) {
            exact_match = true;
          }
          if (se.is_causal && te.is_causal) {
            if (se.causal_sign * te.causal_sign < 0.0) {
              sign_inverted = true;
            }
          }
          if (exact_match) break;
        }
      }
      if (exact_match) {
        edge_struct_sum += 1.0;
      } else if (dir_match) {
        edge_struct_sum += 0.45;
      }

      if (se.is_causal) {
        if (sign_inverted) {
          ++causal_inversions;
        } else if (exact_match) {
          causal_sum += 1.0;
        } else if (dir_match) {
          causal_sum += 0.40;
        }
      }
    }

    const double max_edges =
        static_cast<double>(std::max<std::size_t>(1, std::max(source.edges.size(), target.edges.size())));
    const double edge_cov = edge_struct_sum / max_edges;
    out_struct_sim = source.edges.empty() && target.edges.empty()
                         ? node_cov
                         : std::clamp(0.30 * node_cov + 0.70 * edge_cov, 0.0, 1.0);

    double precond_match = 1.0;
    if (!source.preconditions.empty()) {
      std::size_t satisfied = 0;
      for (const auto& p : source.preconditions) {
        if (contains_s(target.preconditions, p) || contains_s(target.invariants, p) ||
            contains_s(target_constraints, p)) {
          ++satisfied;
        }
      }
      precond_match = static_cast<double>(satisfied) / static_cast<double>(source.preconditions.size());
    }
    const double causal_edge_ratio =
        (causal_total > 0) ? (causal_sum / static_cast<double>(causal_total)) : edge_cov;
    const double inv_pen = (causal_inversions > 0)
                               ? (0.55 * static_cast<double>(causal_inversions) /
                                  static_cast<double>(std::max<std::size_t>(1, causal_total)))
                               : 0.0;
    out_causal_equiv = std::clamp(0.70 * causal_edge_ratio + 0.30 * precond_match - inv_pen, 0.0, 1.0);
    out_causal_inversions = causal_inversions;
  };

  // Bounded constraint-preserving backtracking over source -> target role bijections.
  const std::size_t n_src = std::min<std::size_t>(source.nodes.size(), 10);
  const std::size_t n_tgt = std::min<std::size_t>(target.nodes.size(), 10);
  std::vector<int> cur_map(source.nodes.size(), -1);
  std::vector<int> best_map(source.nodes.size(), -1);
  std::vector<bool> used_tgt(target.nodes.size(), false);
  double best_combined = -1.0;
  double best_struct = 0.0;
  double best_causal = 0.0;
  std::size_t best_inversions = 0;
  std::size_t search_steps = 0;
  constexpr std::size_t kMaxSearchSteps = 512;

  auto dfs = [&](auto& self, std::size_t si) -> void {
    if (search_steps >= kMaxSearchSteps) return;
    if (si >= n_src) {
      ++search_steps;
      double s_sim = 0.0, c_eq = 0.0;
      std::size_t inv = 0;
      score_mapping(cur_map, s_sim, c_eq, inv);
      const double obj = 0.55 * s_sim + 0.45 * c_eq - 0.35 * static_cast<double>(inv);
      if (obj > best_combined) {
        best_combined = obj;
        best_map = cur_map;
        best_struct = s_sim;
        best_causal = c_eq;
        best_inversions = inv;
      }
      return;
    }

    // Order target candidates by local node compatibility for fast pruning.
    std::vector<std::pair<double, std::size_t>> cands;
    for (std::size_t ti = 0; ti < n_tgt; ++ti) {
      if (used_tgt[ti]) continue;
      const double nc = node_compat(si, ti);
      if (nc >= 0.0) cands.emplace_back(nc, ti);
    }
    std::sort(cands.begin(), cands.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& [nc, ti] : cands) {
      (void)nc;
      used_tgt[ti] = true;
      cur_map[si] = static_cast<int>(ti);
      self(self, si + 1);
      cur_map[si] = -1;
      used_tgt[ti] = false;
      if (search_steps >= kMaxSearchSteps) return;
    }
    // Also allow leaving node unmapped if target has fewer compatible nodes.
    if (cands.empty()) {
      cur_map[si] = -1;
      self(self, si + 1);
    }
  };
  dfs(dfs, 0);

  cand.metrics.structural_similarity = best_struct;
  cand.metrics.causal_equivalence = best_causal;
  cand.metrics.functional_equivalence = compute_functional_equivalence(source, target, best_map);

  for (std::size_t si = 0; si < best_map.size(); ++si) {
    if (best_map[si] >= 0) {
      const std::size_t ti = static_cast<std::size_t>(best_map[si]);
      RoleMappingEntry entry;
      entry.src_idx = si;
      entry.tgt_idx = ti;
      entry.src_role = source.nodes[si].name.empty() ? source.nodes[si].role : source.nodes[si].name;
      entry.tgt_role = target.nodes[ti].name.empty() ? target.nodes[ti].role : target.nodes[ti].name;
      entry.compatibility = std::max(0.0, node_compat(si, ti));
      cand.role_mapping.push_back(std::move(entry));
    }
  }

  cand.adapted_transform_delta =
      adapt_vector_by_mapping(source.transform_delta, source, target, best_map);
  cand.adapted_subgoal_rel =
      adapt_vector_by_mapping(source.subgoal_rel_delta, source, target, best_map);
  cand.adapted_preconditions = source.preconditions;

  // Negative transfer & constraint violation checks
  bool neg_risk_triggered = false;
  double risk = 0.0;
  if (best_inversions > 0) {
    neg_risk_triggered = true;
    risk = std::max(risk, 0.85);
    push_uniq(cand.negative_transfer_reasons, "causal_sign_inversion_under_mapping");
  }
  for (const auto& tc : target_constraints) {
    if (contains_s(source.invariants, "violates:" + tc) ||
        tc == ("forbid_schema:" + source.schema_id)) {
      neg_risk_triggered = true;
      risk = std::max(risk, 0.90);
      push_uniq(cand.negative_transfer_reasons, "target_constraint_violated:" + tc);
    }
  }
  if (cand.metrics.surface_similarity >= 0.45 &&
      (cand.metrics.structural_similarity < 0.45 || cand.metrics.causal_equivalence < 0.40)) {
    neg_risk_triggered = true;
    risk = std::max(risk, 0.80);
    push_uniq(cand.negative_transfer_reasons,
              "high_surface_similarity_with_structural_or_causal_mismatch");
  }
  const auto prec = get_pair_record(source.schema_id, target.domain_id);
  if (prec.attempts >= 2 && prec.failures > prec.successes && prec.reliability_ema < 0.40) {
    neg_risk_triggered = true;
    risk = std::max(risk, 0.78);
    push_uniq(cand.negative_transfer_reasons, "historical_negative_transfer_ledger");
  }

  cand.negative_transfer_risk = std::clamp(risk, 0.0, 1.0);
  cand.confidence = std::clamp(
      0.40 * cand.metrics.structural_similarity + 0.35 * cand.metrics.causal_equivalence +
          0.25 * cand.metrics.functional_equivalence * prec.reliability_ema,
      0.0, 1.0);

  if (enable_negative_transfer_guard && neg_risk_triggered) {
    cand.decision = TransferDecision::RejectNegativeTransfer;
    cand.validation_passed = false;
    cand.notes = "blocked_by_negative_transfer_guard";
  } else if (cand.metrics.structural_similarity >= 0.78 &&
             cand.metrics.causal_equivalence >= 0.75 &&
             cand.metrics.surface_similarity >= 0.65) {
    cand.decision = TransferDecision::Apply;
    cand.validation_passed = validate_candidate(cand, 0.50, 0.48, &cand.validation_error);
    cand.notes = cand.validation_passed ? "direct_structural_and_causal_match" : cand.validation_error;
  } else if (cand.metrics.structural_similarity >= 0.50 &&
             cand.metrics.causal_equivalence >= 0.48) {
    cand.decision = TransferDecision::Adapt;
    cand.validation_passed = validate_candidate(cand, 0.50, 0.48, &cand.validation_error);
    cand.notes = cand.validation_passed ? "adapted_across_isomorphic_structure" : cand.validation_error;
  } else {
    cand.decision = TransferDecision::DeferInsufficientStructuralMatch;
    cand.validation_passed = false;
    cand.notes = "insufficient_structural_or_causal_equivalence";
  }
  return cand;
}

TransferCandidate StructuralAdapter::find_best_transfer(
    const StructureGraph& target,
    const std::vector<std::string>& target_constraints,
    bool enable_negative_transfer_guard) const {
  TransferCandidate best;
  best.target_domain_id = target.domain_id;
  best.decision = TransferDecision::DeferInsufficientStructuralMatch;
  double best_score = -1.0;

  for (const auto& sc : schemas_) {
    auto cand = align_and_evaluate(sc, target, target_constraints, enable_negative_transfer_guard);
    const double s =
        (cand.decision == TransferDecision::Apply || cand.decision == TransferDecision::Adapt)
            ? cand.confidence
            : (0.1 * cand.confidence - cand.negative_transfer_risk);
    if (best.source_schema_id.empty() || s > best_score) {
      best_score = s;
      best = std::move(cand);
    }
  }
  return best;
}

bool StructuralAdapter::validate_candidate(const TransferCandidate& cand,
                                           double min_structural_sim,
                                           double min_causal_equiv,
                                           std::string* out_error) {
  auto fail = [&](const std::string& msg) {
    if (out_error) *out_error = msg;
    return false;
  };
  if (cand.decision == TransferDecision::RejectNegativeTransfer) {
    return fail("candidate_flagged_negative_transfer");
  }
  if (cand.metrics.structural_similarity < min_structural_sim) {
    return fail("structural_similarity_below_min");
  }
  if (cand.metrics.causal_equivalence < min_causal_equiv) {
    return fail("causal_equivalence_below_min");
  }
  // Check bijection uniqueness
  std::unordered_set<std::size_t> used_src, used_tgt;
  for (const auto& rm : cand.role_mapping) {
    if (used_src.count(rm.src_idx) > 0 || used_tgt.count(rm.tgt_idx) > 0) {
      return fail("non_injective_role_mapping");
    }
    used_src.insert(rm.src_idx);
    used_tgt.insert(rm.tgt_idx);
  }
  if (!cand.adapted_transform_delta.empty() && !cand.adapted_transform_delta.is_finite()) {
    return fail("non_finite_adapted_transform");
  }
  if (!cand.adapted_subgoal_rel.empty() && !cand.adapted_subgoal_rel.is_finite()) {
    return fail("non_finite_adapted_subgoal");
  }
  if (out_error) out_error->clear();
  return true;
}

void StructuralAdapter::record_transfer_outcome(const std::string& source_schema_id,
                                                const std::string& target_domain_id,
                                                double prediction_error,
                                                bool success) {
  if (source_schema_id.empty()) return;
  auto& rec = pair_ledger_[pair_key(source_schema_id, target_domain_id)];
  ++rec.attempts;
  if (success) {
    ++rec.successes;
  } else {
    ++rec.failures;
  }
  const double target_val = success ? std::clamp(std::exp(-2.0 * std::max(0.0, prediction_error)), 0.4, 1.0)
                                    : 0.1;
  rec.reliability_ema = 0.70 * rec.reliability_ema + 0.30 * target_val;

  for (auto& sc : schemas_) {
    if (sc.schema_id == source_schema_id) {
      if (success) {
        ++sc.validation_successes;
      } else {
        ++sc.validation_failures;
      }
      sc.reliability_ema = 0.75 * sc.reliability_ema + 0.25 * target_val;
    }
  }
}

DomainTransferRecord StructuralAdapter::get_pair_record(const std::string& source_schema_id,
                                                        const std::string& target_domain_id) const {
  auto it = pair_ledger_.find(pair_key(source_schema_id, target_domain_id));
  if (it != pair_ledger_.end()) return it->second;
  return DomainTransferRecord{};
}

}  // namespace redqueen::reasoning
