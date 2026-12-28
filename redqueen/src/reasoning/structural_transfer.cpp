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
                                                         const std::vector<int>& mapping,
                                                         bool enable_role_mapping) {
  // Compare role-aligned edge flow and role-mapped state deltas, invariant to label/index permutation.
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
    const VectorMappingResult mapped =
        map_vector_with_provenance(a.transform_delta, a, b, mapping, enable_role_mapping);
    const math::Vector& cmp_vec = mapped.mapped_vector;
    const double na = math::l2_norm(cmp_vec.span());
    const double nb = math::l2_norm(b.transform_delta.span());
    const double mag_sim =
        (na + nb > 1e-9) ? (1.0 - std::min(1.0, std::abs(na - nb) / std::max(na, nb))) : 1.0;
    const double cos_t = 0.5 * (1.0 + vec_cosine_safe(cmp_vec, b.transform_delta));
    if (a.edges.empty() && b.edges.empty()) {
      transform_score = 0.55 * cos_t + 0.45 * mag_sim;
    } else {
      transform_score = 0.55 * flow_score + 0.25 * mag_sim + 0.20 * cos_t;
    }
    if (!mapped.safe_transfer) {
      transform_score *= 0.5;
    }
  } else if (matched_edges == 0 && !a.subgoal_rel_delta.empty() && !b.subgoal_rel_delta.empty()) {
    const VectorMappingResult mapped_sg =
        map_vector_with_provenance(a.subgoal_rel_delta, a, b, mapping, enable_role_mapping);
    transform_score = 0.5 * (1.0 + vec_cosine_safe(mapped_sg.mapped_vector, b.subgoal_rel_delta));
  }
  return std::clamp(transform_score, 0.0, 1.0);
}

VectorMappingResult StructuralAdapter::map_vector_with_provenance(
    const math::Vector& src_vec,
    const StructureGraph& source,
    const StructureGraph& target,
    const std::vector<int>& mapping,
    bool enable_role_mapping) {
  VectorMappingResult res;
  res.was_scalar_rescaled = false;

  if (src_vec.empty()) {
    res.mapping_mode = "empty";
    res.safe_transfer = true;
    return res;
  }

  auto node_role_label = [](const StructureNode& n, std::size_t idx) -> std::string {
    if (!n.role.empty()) return n.role;
    if (!n.name.empty()) return n.name;
    return "role_" + std::to_string(idx);
  };

  if (!enable_role_mapping) {
    // Explicit ablation mode: ignores role mapping and copies identity positions only.
    const std::size_t out_dim =
        (!target.coordinate_roles.empty())
            ? target.coordinate_roles.size()
            : ((src_vec.size() == source.nodes.size() && !target.nodes.empty())
                   ? target.nodes.size()
                   : src_vec.size());
    res.mapped_vector = math::Vector(out_dim, 0.0);
    res.mapping_mode = "ablation_identity";
    res.role_mapping_applied = false;
    res.dimension_mismatch = (src_vec.size() != out_dim);
    const std::size_t copy_n = std::min(src_vec.size(), out_dim);
    for (std::size_t i = 0; i < copy_n; ++i) {
      res.mapped_vector[i] = src_vec[i];
      res.provenance.push_back(
          {i, i, "src_dim_" + std::to_string(i), "tgt_dim_" + std::to_string(i),
           src_vec[i], res.mapped_vector[i], "ablation_identity"});
    }
    res.safe_transfer = !res.dimension_mismatch;
    return res;
  }

  // Case 1: Explicit coordinate_roles on source and/or target
  if (!source.coordinate_roles.empty() || !target.coordinate_roles.empty()) {
    const std::size_t src_dim = src_vec.size();
    const std::size_t src_role_count = source.coordinate_roles.size();
    const std::size_t tgt_dim = !target.coordinate_roles.empty()
                                    ? target.coordinate_roles.size()
                                    : target.nodes.size();
    res.mapping_mode = "explicit_coordinate_roles";
    res.role_mapping_applied = true;
    res.dimension_mismatch = (src_dim != tgt_dim) || (src_dim != src_role_count);
    res.mapped_vector = math::Vector(tgt_dim, 0.0);

    std::vector<bool> tgt_filled(tgt_dim, false);
    for (std::size_t i = 0; i < src_dim; ++i) {
      if (i >= src_role_count) {
        res.unsupported_dimensions.push_back(i);
        res.safe_transfer = false;
        res.requires_more_info = true;
        res.provenance.push_back({i, tgt_dim, "undefined_src_role_" + std::to_string(i), "",
                                  src_vec[i], 0.0, "unsupported_source_dim"});
        continue;
      }
      const std::string& srole = source.coordinate_roles[i];
      // Find matching target coordinate role directly, or via node role correspondence pi.
      int tgt_pos = -1;
      if (!target.coordinate_roles.empty()) {
        for (std::size_t j = 0; j < target.coordinate_roles.size(); ++j) {
          if (target.coordinate_roles[j] == srole) {
            tgt_pos = static_cast<int>(j);
            break;
          }
        }
      } else {
        for (std::size_t si = 0; si < source.nodes.size() && si < mapping.size(); ++si) {
          if (node_role_label(source.nodes[si], si) == srole && mapping[si] >= 0 &&
              static_cast<std::size_t>(mapping[si]) < tgt_dim) {
            tgt_pos = mapping[si];
            break;
          }
        }
      }
      if (tgt_pos >= 0 && static_cast<std::size_t>(tgt_pos) < tgt_dim && !tgt_filled[tgt_pos]) {
        const std::size_t j = static_cast<std::size_t>(tgt_pos);
        const std::string trole = !target.coordinate_roles.empty()
                                      ? target.coordinate_roles[j]
                                      : node_role_label(target.nodes[j], j);
        res.mapped_vector[j] = src_vec[i];
        tgt_filled[j] = true;
        res.provenance.push_back({i, j, srole, trole, src_vec[i], src_vec[i], "mapped"});
      } else {
        push_uniq(res.missing_source_roles, srole);
        if (std::abs(src_vec[i]) > 1e-12) {
          res.missing_nonzero_source_mass = true;
          res.safe_transfer = false;
          res.requires_more_info = true;
        }
        res.provenance.push_back({i, tgt_dim, srole, "", src_vec[i], 0.0, "unmapped_source"});
      }
    }
    for (std::size_t j = 0; j < tgt_dim; ++j) {
      if (!tgt_filled[j]) {
        const std::string trole = !target.coordinate_roles.empty()
                                      ? target.coordinate_roles[j]
                                      : node_role_label(target.nodes[j], j);
        push_uniq(res.additional_target_roles, trole);
        res.provenance.push_back(
            {src_dim, j, "", trole, 0.0, 0.0, "additional_target_zero_filled"});
      }
    }
    if (!res.safe_transfer && res.error.empty()) {
      res.error = !res.unsupported_dimensions.empty()
                      ? "unsupported_source_vector_dimensions"
                      : "unmapped_nonzero_source_role";
    }
    return res;
  }

  // Case 2: Unsupported source vector dimension exceeding source role/node cardinality
  if (src_vec.size() > source.nodes.size()) {
    res.mapping_mode = "unsupported_overflow";
    res.role_mapping_applied = true;
    res.dimension_mismatch = true;
    res.safe_transfer = false;
    res.requires_more_info = true;
    res.error = "source_vector_dim_exceeds_source_roles";
    res.mapped_vector = math::Vector(target.nodes.size(), 0.0);
    for (std::size_t i = source.nodes.size(); i < src_vec.size(); ++i) {
      res.unsupported_dimensions.push_back(i);
      res.provenance.push_back({i, target.nodes.size(), "no_role_" + std::to_string(i), "",
                                src_vec[i], 0.0, "unsupported_source_dim"});
    }
    return res;
  }

  // Case 3: Exact node-indexed role bijection (src_vec.size() == source.nodes.size())
  if (src_vec.size() == source.nodes.size()) {
    const std::size_t tgt_dim = target.nodes.size();
    res.mapping_mode = "exact_node_bijection";
    res.role_mapping_applied = true;
    res.dimension_mismatch = (src_vec.size() != tgt_dim);
    res.mapped_vector = math::Vector(tgt_dim, 0.0);

    std::vector<bool> tgt_filled(tgt_dim, false);
    for (std::size_t si = 0; si < source.nodes.size(); ++si) {
      const std::string srole = node_role_label(source.nodes[si], si);
      const int ti_signed = (si < mapping.size()) ? mapping[si] : -1;
      if (ti_signed >= 0 && static_cast<std::size_t>(ti_signed) < tgt_dim &&
          !tgt_filled[static_cast<std::size_t>(ti_signed)]) {
        const std::size_t ti = static_cast<std::size_t>(ti_signed);
        const std::string trole = node_role_label(target.nodes[ti], ti);
        res.mapped_vector[ti] = src_vec[si];
        tgt_filled[ti] = true;
        res.provenance.push_back({si, ti, srole, trole, src_vec[si], src_vec[si], "mapped"});
      } else {
        push_uniq(res.missing_source_roles, srole);
        if (std::abs(src_vec[si]) > 1e-12) {
          res.missing_nonzero_source_mass = true;
          res.safe_transfer = false;
          res.requires_more_info = true;
        }
        res.provenance.push_back({si, tgt_dim, srole, "", src_vec[si], 0.0, "unmapped_source"});
      }
    }
    for (std::size_t ti = 0; ti < tgt_dim; ++ti) {
      if (!tgt_filled[ti]) {
        const std::string trole = node_role_label(target.nodes[ti], ti);
        push_uniq(res.additional_target_roles, trole);
        res.provenance.push_back(
            {source.nodes.size(), ti, "", trole, 0.0, 0.0, "additional_target_zero_filled"});
      }
    }
    if (!res.safe_transfer && res.error.empty()) {
      res.error = "unmapped_nonzero_source_role";
    }
    return res;
  }

  // Case 4: Partial subspace vector (src_vec.size() < source.nodes.size(), no explicit coordinate_roles).
  // Preserves role bijection within the active coordinate subspace without fabricating scalar rescaling.
  res.mapping_mode = "partial_node_subspace";
  res.role_mapping_applied = true;
  const std::size_t out_dim = src_vec.size();
  res.mapped_vector = math::Vector(out_dim, 0.0);
  std::vector<bool> out_filled(out_dim, false);
  for (std::size_t si = 0; si < src_vec.size(); ++si) {
    const std::string srole = node_role_label(source.nodes[si], si);
    const int ti_signed = (si < mapping.size()) ? mapping[si] : -1;
    if (ti_signed >= 0 && static_cast<std::size_t>(ti_signed) < out_dim &&
        !out_filled[static_cast<std::size_t>(ti_signed)]) {
      const std::size_t ti = static_cast<std::size_t>(ti_signed);
      const std::string trole = node_role_label(target.nodes[ti], ti);
      res.mapped_vector[ti] = src_vec[si];
      out_filled[ti] = true;
      res.provenance.push_back({si, ti, srole, trole, src_vec[si], src_vec[si], "mapped"});
    } else if (ti_signed >= 0 && static_cast<std::size_t>(ti_signed) < target.nodes.size()) {
      // Mapped outside subspace dimension: record explicitly as unmapped within subspace.
      push_uniq(res.missing_source_roles, srole);
      res.dimension_mismatch = true;
      if (std::abs(src_vec[si]) > 1e-12) {
        res.missing_nonzero_source_mass = true;
        res.safe_transfer = false;
        res.requires_more_info = true;
      }
      res.provenance.push_back({si, static_cast<std::size_t>(ti_signed), srole,
                                node_role_label(target.nodes[static_cast<std::size_t>(ti_signed)],
                                                static_cast<std::size_t>(ti_signed)),
                                src_vec[si], 0.0, "unmapped_source"});
    } else {
      push_uniq(res.missing_source_roles, srole);
      if (std::abs(src_vec[si]) > 1e-12) {
        res.missing_nonzero_source_mass = true;
        res.safe_transfer = false;
        res.requires_more_info = true;
      }
      res.provenance.push_back({si, out_dim, srole, "", src_vec[si], 0.0, "unmapped_source"});
    }
  }
  if (!res.safe_transfer && res.error.empty()) {
    res.error = "subspace_role_mapping_incomplete";
  }
  return res;
}

math::Vector StructuralAdapter::adapt_vector_by_mapping(const math::Vector& src_vec,
                                                        const StructureGraph& a,
                                                        const StructureGraph& b,
                                                        const std::vector<int>& mapping,
                                                        bool enable_role_mapping) {
  return map_vector_with_provenance(src_vec, a, b, mapping, enable_role_mapping).mapped_vector;
}

TransferCandidate StructuralAdapter::align_and_evaluate(
    const StructureGraph& source,
    const StructureGraph& target,
    const std::vector<std::string>& target_constraints,
    bool enable_negative_transfer_guard,
    bool enable_role_mapping) const {
  TransferCandidate cand;
  cand.source_schema_id = source.schema_id;
  cand.target_domain_id = target.domain_id;
  cand.source_provenance = source.provenance;
  cand.metrics.surface_similarity = compute_surface_similarity(source, target);

  if (source.nodes.empty() || target.nodes.empty()) {
    cand.decision = TransferDecision::DeferInsufficientStructuralMatch;
    cand.validation_passed = false;
    cand.requires_more_info = true;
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

  auto node_constraints_conflict = [](const StructureNode& sn, const StructureNode& tn,
                                      const std::vector<std::string>& tcons) -> bool {
    for (const auto& st : sn.constraint_tags) {
      if (st.rfind("requires:", 0) == 0) {
        const std::string key = st.substr(9);
        if (contains_s(tn.constraint_tags, "forbid:" + key) ||
            contains_s(tcons, "forbid:" + key)) {
          return true;
        }
      }
      if (st.rfind("forbid:", 0) == 0) {
        const std::string key = st.substr(7);
        if (contains_s(tn.constraint_tags, "requires:" + key) ||
            contains_s(tn.constraint_tags, key) ||
            contains_s(tcons, "requires:" + key) ||
            contains_s(tcons, key)) {
          return true;
        }
      }
      if (st.rfind("violates:", 0) == 0) {
        const std::string key = st.substr(9);
        if (contains_s(tn.constraint_tags, key) || contains_s(tcons, key)) {
          return true;
        }
      }
    }
    return false;
  };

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
    const double role_match =
        (!sn.role.empty() && !tn.role.empty() && sn.role == tn.role) ? 1.0 : 0.0;
    double score = 0.70 * deg_sim + 0.30 * role_match;
    if (node_constraints_conflict(sn, tn, target_constraints)) {
      score *= 0.25;  // Penalize severely; negative-transfer guard records explicit violation below.
    }
    return std::clamp(score, 0.0, 1.0);
  };

  auto is_generic_role = [](const std::string& r) {
    return r.empty() || r.rfind("role_", 0) == 0;
  };

  auto score_mapping = [&](const std::vector<int>& map,
                           double& out_struct_sim,
                           double& out_causal_equiv,
                           std::size_t& out_causal_inversions,
                           double& out_align_obj) {
    double node_compat_sum = 0.0;
    std::size_t mapped_cnt = 0;
    std::size_t exact_role_cnt = 0;
    for (std::size_t si = 0; si < source.nodes.size(); ++si) {
      if (map[si] >= 0) {
        ++mapped_cnt;
        const std::size_t ti = static_cast<std::size_t>(map[si]);
        node_compat_sum += std::max(0.0, node_compat(si, ti));
        if (!is_generic_role(source.nodes[si].role) &&
            source.nodes[si].role == target.nodes[ti].role) {
          ++exact_role_cnt;
        }
      }
    }
    const double max_nodes =
        static_cast<double>(std::max<std::size_t>(1, std::max(source.nodes.size(), target.nodes.size())));
    const double min_nodes =
        static_cast<double>(std::max<std::size_t>(1, std::min(source.nodes.size(), target.nodes.size())));
    const double node_cov = node_compat_sum / max_nodes;
    const double mapped_ratio = static_cast<double>(mapped_cnt) / min_nodes;
    const double exact_role_ratio = static_cast<double>(exact_role_cnt) / min_nodes;

    double edge_struct_sum = 0.0;
    double edge_dir_sum = 0.0;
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
      if (dir_match) {
        edge_dir_sum += 1.0;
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
    const double edge_dir_cov = edge_dir_sum / max_edges;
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
        (causal_total > 0) ? (causal_sum / static_cast<double>(causal_total)) : node_cov;
    const double inv_pen = (causal_inversions > 0)
                               ? (0.55 * static_cast<double>(causal_inversions) /
                                  static_cast<double>(std::max<std::size_t>(1, causal_total)))
                               : 0.0;
    out_causal_equiv = std::clamp(0.70 * causal_edge_ratio + 0.30 * precond_match - inv_pen, 0.0, 1.0);
    out_causal_inversions = causal_inversions;

    // Alignment objective separates structural/role correspondence from causal-sign rejection:
    // - exact_role_ratio keeps explicit roles (e.g. input->input, output->output) aligned
    // - edge_dir_cov aligns directed graph edges EVEN when sign flips, so the negative-transfer
    //   guard catches causal inversions instead of letting DFS hide them by dropping nodes
    // - mapped_ratio favors maximal feasible correspondence (subject to role preservation)
    const double topo_dir = source.edges.empty() && target.edges.empty() ? node_cov : edge_dir_cov;
    // Detect whether any explicit non-generic source role appears in target
    std::size_t shared_explicit_roles = 0;
    for (const auto& sn : source.nodes) {
      if (is_generic_role(sn.role)) continue;
      for (const auto& tn : target.nodes) {
        if (tn.role == sn.role) {
          ++shared_explicit_roles;
          break;
        }
      }
    }
    if (shared_explicit_roles > 0) {
      // Strong explicit role preservation: align shared roles faithfully before checking edges.
      out_align_obj = 0.50 * exact_role_ratio + 0.25 * topo_dir + 0.15 * node_cov + 0.10 * mapped_ratio;
    } else {
      out_align_obj = 0.45 * topo_dir + 0.30 * node_cov + 0.25 * mapped_ratio;
    }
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
      double s_sim = 0.0, c_eq = 0.0, align_obj = 0.0;
      std::size_t inv = 0;
      score_mapping(cur_map, s_sim, c_eq, inv, align_obj);
      if (align_obj > best_combined) {
        best_combined = align_obj;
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
    // Also allow leaving node unmapped when target lacks an explicit matching role or has fewer nodes.
    cur_map[si] = -1;
    self(self, si + 1);
  };
  dfs(dfs, 0);

  // Build explicit role mapping entries
  for (std::size_t si = 0; si < best_map.size(); ++si) {
    if (best_map[si] >= 0) {
      const std::size_t ti = static_cast<std::size_t>(best_map[si]);
      RoleMappingEntry entry;
      entry.src_idx = si;
      entry.tgt_idx = ti;
      entry.src_role = !source.nodes[si].role.empty() ? source.nodes[si].role : source.nodes[si].name;
      entry.tgt_role = !target.nodes[ti].role.empty() ? target.nodes[ti].role : target.nodes[ti].name;
      entry.compatibility = std::max(0.0, node_compat(si, ti));
      cand.role_mapping.push_back(std::move(entry));
    }
  }

  // Role-aware coordinate mapping with full provenance (NO scalar rescaling!)
  cand.transform_mapping = map_vector_with_provenance(
      source.transform_delta, source, target, best_map, enable_role_mapping);
  cand.subgoal_mapping = map_vector_with_provenance(
      source.subgoal_rel_delta, source, target, best_map, enable_role_mapping);
  cand.adapted_transform_delta = cand.transform_mapping.mapped_vector;
  cand.adapted_subgoal_rel = cand.subgoal_mapping.mapped_vector;
  cand.adapted_preconditions = source.preconditions;

  cand.role_mapping_applied =
      cand.transform_mapping.role_mapping_applied || cand.subgoal_mapping.role_mapping_applied;
  cand.dimension_mismatch =
      cand.transform_mapping.dimension_mismatch || cand.subgoal_mapping.dimension_mismatch ||
      (source.nodes.size() != target.nodes.size());
  cand.was_scalar_rescaled =
      cand.transform_mapping.was_scalar_rescaled || cand.subgoal_mapping.was_scalar_rescaled;

  for (const auto& r : cand.transform_mapping.missing_source_roles) {
    push_uniq(cand.missing_source_roles, r);
  }
  for (const auto& r : cand.subgoal_mapping.missing_source_roles) {
    push_uniq(cand.missing_source_roles, r);
  }
  for (const auto& r : cand.transform_mapping.additional_target_roles) {
    push_uniq(cand.additional_target_roles, r);
  }
  for (const auto& r : cand.subgoal_mapping.additional_target_roles) {
    push_uniq(cand.additional_target_roles, r);
  }
  for (std::size_t d : cand.transform_mapping.unsupported_dimensions) {
    cand.unsupported_dimensions.push_back(d);
  }
  for (std::size_t d : cand.subgoal_mapping.unsupported_dimensions) {
    if (std::find(cand.unsupported_dimensions.begin(), cand.unsupported_dimensions.end(), d) ==
        cand.unsupported_dimensions.end()) {
      cand.unsupported_dimensions.push_back(d);
    }
  }
  cand.requires_more_info =
      cand.transform_mapping.requires_more_info || cand.subgoal_mapping.requires_more_info;

  cand.metrics.structural_similarity = best_struct;
  cand.metrics.causal_equivalence = best_causal;
  cand.metrics.functional_equivalence =
      compute_functional_equivalence(source, target, best_map, enable_role_mapping);

  // Negative transfer & constraint violation checks (graph-level AND node-level)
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
  for (std::size_t si = 0; si < best_map.size(); ++si) {
    if (best_map[si] >= 0) {
      const std::size_t ti = static_cast<std::size_t>(best_map[si]);
      if (node_constraints_conflict(source.nodes[si], target.nodes[ti], target_constraints)) {
        neg_risk_triggered = true;
        risk = std::max(risk, 0.88);
        push_uniq(cand.negative_transfer_reasons,
                  "node_constraint_incompatible:" + source.nodes[si].role + "->" +
                      target.nodes[ti].role);
      }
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

  const bool unsafe_vector_mapping =
      !cand.transform_mapping.safe_transfer || !cand.subgoal_mapping.safe_transfer;

  if (enable_negative_transfer_guard && neg_risk_triggered) {
    cand.decision = TransferDecision::RejectNegativeTransfer;
    cand.validation_passed = false;
    cand.notes = "blocked_by_negative_transfer_guard";
  } else if (unsafe_vector_mapping || !cand.unsupported_dimensions.empty()) {
    cand.decision = TransferDecision::DeferInsufficientStructuralMatch;
    cand.validation_passed = false;
    cand.requires_more_info = true;
    cand.validation_error = !cand.transform_mapping.error.empty()
                                ? cand.transform_mapping.error
                                : (!cand.subgoal_mapping.error.empty()
                                       ? cand.subgoal_mapping.error
                                       : "unsafe_coordinate_mapping");
    cand.notes = "deferred_unsafe_or_incomplete_role_mapping";
  } else if (cand.metrics.structural_similarity >= 0.78 &&
             cand.metrics.causal_equivalence >= 0.75 &&
             cand.metrics.surface_similarity >= 0.65 &&
             !cand.dimension_mismatch) {
    cand.decision = TransferDecision::Apply;
    cand.validation_passed = validate_candidate(cand, 0.50, 0.48, &cand.validation_error);
    cand.notes = cand.validation_passed ? "direct_structural_and_causal_match" : cand.validation_error;
  } else if (cand.metrics.structural_similarity >= 0.50 &&
             cand.metrics.causal_equivalence >= 0.48) {
    cand.decision = TransferDecision::Adapt;
    cand.validation_passed = validate_candidate(cand, 0.50, 0.48, &cand.validation_error);
    cand.notes = cand.validation_passed
                     ? (cand.dimension_mismatch ? "adapted_with_explicit_extra_target_roles"
                                                : "adapted_across_isomorphic_structure")
                     : cand.validation_error;
  } else {
    cand.decision = TransferDecision::DeferInsufficientStructuralMatch;
    cand.validation_passed = false;
    cand.requires_more_info = true;
    cand.notes = "insufficient_structural_or_causal_equivalence";
  }
  return cand;
}

TransferCandidate StructuralAdapter::find_best_transfer(
    const StructureGraph& target,
    const std::vector<std::string>& target_constraints,
    bool enable_negative_transfer_guard,
    bool enable_role_mapping) const {
  TransferCandidate best;
  best.target_domain_id = target.domain_id;
  best.decision = TransferDecision::DeferInsufficientStructuralMatch;
  double best_score = -1.0;

  for (const auto& sc : schemas_) {
    auto cand = align_and_evaluate(sc, target, target_constraints, enable_negative_transfer_guard,
                                   enable_role_mapping);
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
  if (!cand.unsupported_dimensions.empty()) {
    return fail("unsupported_dimensions_present");
  }
  if (cand.transform_mapping.missing_nonzero_source_mass ||
      cand.subgoal_mapping.missing_nonzero_source_mass) {
    return fail("unmapped_nonzero_source_role");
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
