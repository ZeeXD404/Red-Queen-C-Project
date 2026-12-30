#include "redqueen/mkb/mkb_rule_discovery.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace redqueen::mkb {

const char* rule_evidence_kind_name(RuleEvidenceKind kind) noexcept {
  switch (kind) {
    case RuleEvidenceKind::Correlation: return "Correlation";
    case RuleEvidenceKind::Association: return "Association";
    case RuleEvidenceKind::Temporal: return "Temporal";
    case RuleEvidenceKind::CausalEvidence: return "CausalEvidence";
    case RuleEvidenceKind::Compositional: return "Compositional";
  }
  return "Unknown";
}

const char* rule_lifecycle_name(RuleLifecycle lc) noexcept {
  switch (lc) {
    case RuleLifecycle::Proposed: return "Proposed";
    case RuleLifecycle::Active: return "Active";
    case RuleLifecycle::Revised: return "Revised";
    case RuleLifecycle::Rejected: return "Rejected";
  }
  return "Unknown";
}

MkbRuleDiscoveryEngine::MkbRuleDiscoveryEngine(RuleDiscoveryConfig cfg)
    : cfg_(std::move(cfg)) {}

void MkbRuleDiscoveryEngine::clear() {
  next_rule_id_ = 1;
  observed_triples_.clear();
  pair_latest_obs_.clear();
  rel_affirmed_counts_.clear();
  observed_pairs_.clear();
  rules_.clear();
  rule_index_.clear();
  online_stats_.clear();
  shift_epoch_step_.clear();
}

void MkbRuleDiscoveryEngine::append_provenance(std::vector<BinaryExperienceId>& dst,
                                               BinaryExperienceId eid) const {
  if (eid == kInvalidMkbId) return;
  if (dst.size() >= cfg_.max_provenance_per_rule) return;
  if (std::find(dst.begin(), dst.end(), eid) == dst.end()) {
    dst.push_back(eid);
  }
}

void MkbRuleDiscoveryEngine::observe_triple(BinaryConceptId src,
                                            BinaryRelationTypeId rel_type,
                                            BinaryConceptId tgt,
                                            Polarity polarity,
                                            std::uint64_t step,
                                            std::uint32_t domain_code,
                                            BinaryExperienceId exp_id) {
  if (src == kInvalidMkbId || rel_type == kInvalidMkbId || tgt == kInvalidMkbId) {
    return;
  }
  ObservedTriple t;
  t.src = src;
  t.rel = rel_type;
  t.tgt = tgt;
  t.polarity = polarity;
  t.step = step;
  t.domain_code = domain_code;
  t.exp_id = exp_id;

  observed_triples_.push_back(t);
  PairKey pk{src, tgt};
  observed_pairs_.insert(pk);
  auto& rel_map = pair_latest_obs_[pk];
  auto it = rel_map.find(rel_type);
  if (it == rel_map.end() || step >= it->second.step) {
    rel_map[rel_type] = t;
  }
  if (polarity == Polarity::Affirmed) {
    ++rel_affirmed_counts_[rel_type];
  }
}

void MkbRuleDiscoveryEngine::record_rule_outcome(const CompositionRuleKey& key,
                                                 bool matched_reality,
                                                 std::uint64_t step,
                                                 BinaryExperienceId exp_id) {
  auto& st = online_stats_[key];
  const double err = matched_reality ? 0.0 : 1.0;
  if (matched_reality) {
    ++st.hits;
  } else {
    ++st.misses;
  }
  if (!st.has_obs) {
    st.error_ema = err;
    st.has_obs = true;
  } else {
    const double a = std::clamp(cfg_.ema_alpha, 0.01, 1.0);
    st.error_ema = (1.0 - a) * st.error_ema + a * err;
  }
  st.last_step = step;
  append_provenance(st.exp_ids, exp_id);
}

bool MkbRuleDiscoveryEngine::install_rule_in_store(MkbConceptStore& store,
                                                   const DiscoveredCompositionRule& rule) {
  auto& rmap = const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
      store.relation_types());
  auto it = rmap.find(rule.key.r1);
  if (it == rmap.end()) return false;

  auto& comps = it->second.compositions;
  for (auto& c : comps) {
    if (c.second_rel_type == rule.key.r2 && c.composed_rel_type == rule.key.composed_rel) {
      c.confidence_decay = std::clamp(rule.confidence_decay, 0.10, 0.99);
      c.preserves_causal_order = rule.preserves_causal_order;
      return false;  // Updated in place; not newly added
    }
  }
  BinaryCompositionRule cr;
  cr.second_rel_type = rule.key.r2;
  cr.composed_rel_type = rule.key.composed_rel;
  cr.confidence_decay = std::clamp(rule.confidence_decay, 0.10, 0.99);
  cr.preserves_causal_order = rule.preserves_causal_order;
  comps.push_back(cr);
  return true;
}

bool MkbRuleDiscoveryEngine::uninstall_rule_from_store(MkbConceptStore& store,
                                                       const CompositionRuleKey& key) {
  auto& rmap = const_cast<std::unordered_map<BinaryRelationTypeId, BinaryRelationType>&>(
      store.relation_types());
  auto it = rmap.find(key.r1);
  if (it == rmap.end()) return false;

  auto& comps = it->second.compositions;
  const auto old_sz = comps.size();
  comps.erase(
      std::remove_if(comps.begin(), comps.end(),
                     [&](const BinaryCompositionRule& c) {
                       return c.second_rel_type == key.r2 &&
                              c.composed_rel_type == key.composed_rel;
                     }),
      comps.end());
  return comps.size() != old_sz;
}

void MkbRuleDiscoveryEngine::push_revision(DiscoveredCompositionRule& rule,
                                           std::uint64_t step,
                                           RuleLifecycle next_lc,
                                           RuleEvidenceKind next_kind,
                                           std::uint8_t reason_code) {
  if (rule.lifecycle == next_lc && rule.kind == next_kind && reason_code != 1) {
    return;
  }
  RuleRevisionEntry rev;
  rev.step = step;
  rev.from_lifecycle = rule.lifecycle;
  rev.to_lifecycle = next_lc;
  rev.from_kind = rule.kind;
  rev.to_kind = next_kind;
  rev.confidence_after = rule.confidence;
  rev.uncertainty_after = rule.uncertainty;
  rev.reason_code = reason_code;
  rule.revision_history.push_back(rev);
  rule.lifecycle = next_lc;
  rule.kind = next_kind;
  rule.last_updated_step = step;
}

RuleDiscoveryCycleSummary MkbRuleDiscoveryEngine::run_discovery_cycle(
    MkbConceptStore& store,
    std::uint64_t step,
    bool install_into_store) {
  RuleDiscoveryCycleSummary summary;

  // Build deterministic adjacency of observed affirmed triples grouped by source concept.
  std::map<BinaryConceptId, std::vector<ObservedTriple>> adj;
  std::map<PairKey, std::vector<ObservedTriple>> direct_by_pair;

  for (const auto& t : observed_triples_) {
    if (t.polarity == Polarity::Affirmed) {
      adj[t.src].push_back(t);
    }
    direct_by_pair[PairKey{t.src, t.tgt}].push_back(t);
  }

  // Also ensure any direct edges present in the MkbConceptStore (not yet observed via
  // observe_triple) contribute calmly if observed_triples_ is empty.
  if (observed_triples_.empty()) {
    std::vector<BinaryRelationId> rids;
    rids.reserve(store.relations().size());
    for (const auto& kv : store.relations()) {
      if (kv.second.active) rids.push_back(kv.first);
    }
    std::sort(rids.begin(), rids.end());
    for (BinaryRelationId rid : rids) {
      const auto* rec = store.find_relation(rid);
      if (!rec) continue;
      ObservedTriple t;
      t.src = rec->source_concept_id;
      t.rel = rec->relation_type_id;
      t.tgt = rec->target_concept_id;
      t.polarity = rec->polarity;
      t.step = rec->created_step;
      const auto* sc = store.find_concept(rec->source_concept_id);
      t.domain_code = sc ? sc->domain_code : 0;
      t.exp_id = rec->experience_ids.empty() ? kInvalidMkbId : rec->experience_ids.front();
      if (t.polarity == Polarity::Affirmed) {
        adj[t.src].push_back(t);
      }
      direct_by_pair[PairKey{t.src, t.tgt}].push_back(t);
    }
  }

  // Aggregate unique (r1, r2, r_target) candidate rule statistics over all observed 2-hop paths.
  // We track premise_pairs per (r1, r2) so negative instances (where premise holds and r_target
  // is explicitly negated OR absent under another outcome) count against precision accurately.
  std::map<std::pair<BinaryRelationTypeId, BinaryRelationTypeId>,
           std::set<std::tuple<BinaryConceptId, BinaryConceptId, BinaryConceptId>>>
      premise_triples;
  // Track premise triples with the earliest timestamp they were observed so post-shift
  // replacement rules are evaluated on the new regime rather than penalized by pre-shift pairs.
  std::map<std::pair<BinaryRelationTypeId, BinaryRelationTypeId>,
           std::map<std::tuple<BinaryConceptId, BinaryConceptId, BinaryConceptId>, std::uint64_t>>
      premise_triple_step;
  std::map<CompositionRuleKey, RuleAccum> accums;

  for (const auto& kv : adj) {
    const BinaryConceptId a = kv.first;
    const auto& out_a = kv.second;
    for (const auto& e1 : out_a) {
      const BinaryConceptId b = e1.tgt;
      if (b == a) continue;
      auto it_b = adj.find(b);
      if (it_b == adj.end()) continue;
      for (const auto& e2 : it_b->second) {
        const BinaryConceptId c = e2.tgt;
        if (c == a || c == b) continue;

        auto tkey = std::make_tuple(a, b, c);
        const std::uint64_t pstep = std::max(e1.step, e2.step);
        premise_triples[{e1.rel, e2.rel}].insert(tkey);
        auto& pmap = premise_triple_step[{e1.rel, e2.rel}];
        auto pit = pmap.find(tkey);
        if (pit == pmap.end() || pstep > pit->second) {
          pmap[tkey] = pstep;
        }

        auto it_ac = direct_by_pair.find(PairKey{a, c});
        if (it_ac == direct_by_pair.end()) continue;

        for (const auto& d : it_ac->second) {
          CompositionRuleKey key{e1.rel, e2.rel, d.rel};
          auto& acc = accums[key];
          if (acc.first_step == 0 || d.step < acc.first_step) acc.first_step = d.step;
          if (d.step > acc.last_step) acc.last_step = d.step;
          if (d.polarity == Polarity::Affirmed) {
            ++acc.support;
            acc.triples.insert({a, b, c});
            acc.sources.insert(a);
            acc.targets.insert(c);
            acc.domains.insert(e1.domain_code);
            acc.domains.insert(e2.domain_code);
            acc.domains.insert(d.domain_code);
            if (e1.step <= d.step && e2.step <= d.step) {
              ++acc.temporal_ok;
            } else {
              ++acc.temporal_bad;
            }
          } else {
            ++acc.counter;
          }
          append_provenance(acc.exp_ids, e1.exp_id);
          append_provenance(acc.exp_ids, e2.exp_id);
          append_provenance(acc.exp_ids, d.exp_id);
        }
      }
    }
  }

  // Also ensure rules that already have online outcome records stay evaluated even if re-run.
  for (const auto& kv : online_stats_) {
    if (accums.find(kv.first) == accums.end() && rule_index_.count(kv.first) > 0) {
      accums[kv.first];  // keep slot
    }
  }

  const double total_pairs = std::max<double>(1.0, static_cast<double>(observed_pairs_.size()));

  // Pre-pass: if any previously Active rule has suffered a distribution shift, advance the
  // premise evaluation epoch for its (r1, r2) signature so post-shift replacement candidates
  // are judged against the new regime rather than pre-shift stale triples.
  for (const auto& r : rules_) {
    if (r.lifecycle != RuleLifecycle::Active) continue;
    const auto os_it = online_stats_.find(r.key);
    if (os_it == online_stats_.end() || !os_it->second.has_obs) continue;
    if ((os_it->second.hits + os_it->second.misses) >= 3 &&
        os_it->second.error_ema >= cfg_.shift_reject_error_ema) {
      auto& ep = shift_epoch_step_[{r.key.r1, r.key.r2}];
      if (r.last_updated_step > ep) ep = r.last_updated_step;
    }
  }

  for (auto& kv : accums) {
    const CompositionRuleKey& key = kv.first;
    RuleAccum& acc = kv.second;

    const auto ep_it = shift_epoch_step_.find({key.r1, key.r2});
    const std::uint64_t epoch_step = (ep_it != shift_epoch_step_.end()) ? ep_it->second : 0;
    if (epoch_step > 0 && acc.first_step > epoch_step) {
      const auto pms_it = premise_triple_step.find({key.r1, key.r2});
      std::size_t post_cnt = 0;
      if (pms_it != premise_triple_step.end()) {
        for (const auto& pkv : pms_it->second) {
          if (pkv.second > epoch_step) ++post_cnt;
        }
      }
      acc.premise_pairs = post_cnt;
    } else {
      const auto it_pt = premise_triples.find({key.r1, key.r2});
      acc.premise_pairs = (it_pt != premise_triples.end()) ? it_pt->second.size() : 0;
    }

    // Look up or create rule record
    DiscoveredCompositionRule* rule = nullptr;
    bool is_new = false;
    auto ridx_it = rule_index_.find(key);
    if (ridx_it == rule_index_.end()) {
      if (rules_.size() >= cfg_.max_rules) continue;
      DiscoveredCompositionRule nr;
      nr.rule_id = next_rule_id_++;
      nr.key = key;
      nr.created_step = step;
      nr.last_updated_step = step;
      nr.kind = RuleEvidenceKind::Correlation;
      nr.lifecycle = RuleLifecycle::Proposed;
      rule_index_[key] = rules_.size();
      rules_.push_back(std::move(nr));
      rule = &rules_.back();
      is_new = true;
      ++summary.rules_proposed;
    } else {
      rule = &rules_[ridx_it->second];
    }

    const RuleLifecycle prev_lc = rule->lifecycle;

    // Merge online prediction stats
    const auto os_it = online_stats_.find(key);
    if (os_it != online_stats_.end()) {
      rule->prediction_hits = os_it->second.hits;
      rule->prediction_misses = os_it->second.misses;
      rule->prediction_error_ema = os_it->second.error_ema;
      for (BinaryExperienceId eid : os_it->second.exp_ids) {
        append_provenance(rule->provenance_experience_ids, eid);
      }
    }

    if (acc.support > 0 || acc.counter > 0) {
      rule->support_count = acc.support;
      rule->counter_evidence_count = acc.counter;
      rule->temporal_consistent_count = acc.temporal_ok;
      rule->misleading_temporal_count = acc.temporal_bad;
      rule->premise_pair_count = acc.premise_pairs;
      rule->distinct_triples = acc.triples.size();
      rule->distinct_sources = acc.sources.size();
      rule->distinct_targets = acc.targets.size();
      rule->distinct_domains = acc.domains.size();
      rule->scope_domain_code =
          (acc.domains.size() >= 2) ? 0U : (acc.domains.empty() ? 0U : *acc.domains.begin());
      for (BinaryExperienceId eid : acc.exp_ids) {
        append_provenance(rule->provenance_experience_ids, eid);
      }
    }

    // Compute conditional precision combining observational support/counter + premise coverage
    // and online hypothesis test outcomes.
    const double obs_pos = static_cast<double>(rule->support_count + rule->prediction_hits);
    const double obs_neg = static_cast<double>(rule->counter_evidence_count + rule->prediction_misses);
    const double denom_obs = obs_pos + obs_neg;
    const double precision_obs = (denom_obs > 0.0) ? (obs_pos / denom_obs) : 0.0;

    // Also penalize rules where the premise (r1, r2) fires frequently without producing r_target
    // (controls against sparse lucky hits inside random graphs!).
    const double denom_cov = std::max(denom_obs, static_cast<double>(rule->premise_pair_count));
    const double cov_precision = (denom_cov > 0.0) ? (obs_pos / denom_cov) : 0.0;
    rule->conditional_precision = std::min(precision_obs, 0.5 * (precision_obs + cov_precision));

    // Base rate of r_target across observed pairs (spurious correlation control!)
    const auto br_it = rel_affirmed_counts_.find(key.composed_rel);
    const double br_count = (br_it != rel_affirmed_counts_.end())
                                ? static_cast<double>(br_it->second)
                                : 0.0;
    rule->base_rate = std::clamp(br_count / total_pairs, 0.0, 1.0);
    // When premise coverage is small vs total pairs, lift measures whether (r1, r2) genuinely
    // raises probability of r_target over the unconditional base rate.
    const double p_tgt_given_prem = (denom_cov > 0.0) ? (obs_pos / denom_cov) : 0.0;
    rule->lift_over_base = p_tgt_given_prem - rule->base_rate;

    // Temporal ordering consistency
    const double temp_denom =
        static_cast<double>(rule->temporal_consistent_count + rule->misleading_temporal_count);
    rule->temporal_consistency =
        (temp_denom > 0.0) ? (static_cast<double>(rule->temporal_consistent_count) / temp_denom)
                           : 0.0;
    rule->preserves_causal_order = (rule->temporal_consistency >= cfg_.min_temporal_consistency);

    // Epistemic confidence & uncertainty (Beta posterior mean approximation + sample shrinkage)
    const double alpha = 1.0 + obs_pos;
    const double beta = 1.0 + obs_neg + 0.25 * std::max<double>(0.0, static_cast<double>(rule->premise_pair_count) - obs_pos - obs_neg);
    const double posterior_mean = alpha / (alpha + beta);
    const double diversity_factor = std::min(
        1.0, static_cast<double>(rule->distinct_triples) /
                 std::max<double>(1.0, static_cast<double>(cfg_.min_distinct_triples)));
    rule->confidence = std::clamp(posterior_mean * (0.4 + 0.6 * diversity_factor), 0.0, 0.99);
    const double eff_temporal = cfg_.require_temporal_order ? rule->temporal_consistency : 1.0;
    rule->uncertainty = std::clamp(1.0 - rule->confidence * eff_temporal, 0.05, 1.0);
    rule->confidence_decay = std::clamp(0.70 + 0.25 * rule->confidence, 0.70, 0.95);

    const double counter_ratio =
        (denom_obs > 0.0) ? (obs_neg / denom_obs) : 0.0;

    // Evaluate evidence hierarchy & lifecycle transition
    const bool has_min_samples = (rule->support_count >= cfg_.min_support) &&
                                 (rule->distinct_triples >= cfg_.min_distinct_triples) &&
                                 (rule->distinct_sources >= cfg_.min_distinct_sources) &&
                                 (rule->distinct_targets >= cfg_.min_distinct_targets);
    const bool high_counter = (denom_obs >= 2.0) && (counter_ratio > cfg_.max_counter_ratio);
    const bool shift_failed =
        (os_it != online_stats_.end() && os_it->second.has_obs &&
         (os_it->second.hits + os_it->second.misses) >= 3 &&
         os_it->second.error_ema >= cfg_.shift_reject_error_ema);
    const bool temporal_violated =
        cfg_.require_temporal_order && (temp_denom >= 2.0) && !rule->preserves_causal_order;
    const bool spurious_only =
        has_min_samples && (rule->lift_over_base < cfg_.min_lift_over_base) &&
        (rule->base_rate > 0.55);

    if (is_new) {
      push_revision(*rule, step, RuleLifecycle::Proposed, RuleEvidenceKind::Correlation, 1);
    }

    RuleEvidenceKind classified_kind = RuleEvidenceKind::Correlation;
    if (has_min_samples && !high_counter && !shift_failed &&
        rule->conditional_precision >= cfg_.min_precision) {
      classified_kind = RuleEvidenceKind::Association;
      if (!cfg_.require_temporal_order || rule->preserves_causal_order) {
        classified_kind = RuleEvidenceKind::Temporal;
        if (!spurious_only && rule->lift_over_base >= cfg_.min_lift_over_base) {
          classified_kind = RuleEvidenceKind::CausalEvidence;
          if (rule->confidence >= cfg_.min_confidence_to_promote &&
              rule->prediction_error_ema <= cfg_.max_error_ema_for_active) {
            classified_kind = RuleEvidenceKind::Compositional;
          }
        }
      }
    }

    if (high_counter || shift_failed) {
      const std::uint8_t reason = shift_failed ? 8 : 5;
      if (prev_lc == RuleLifecycle::Active) {
        push_revision(*rule, step, RuleLifecycle::Revised, classified_kind, 4);
        ++summary.rules_revised;
      }
      push_revision(*rule, step, RuleLifecycle::Rejected, classified_kind, reason);
      if (prev_lc != RuleLifecycle::Rejected) ++summary.rules_rejected;
      if (rule->installed_in_store) {
        if (uninstall_rule_from_store(store, key)) {
          ++summary.rules_uninstalled_from_store;
        }
        rule->installed_in_store = false;
      }
    } else if (temporal_violated) {
      push_revision(*rule, step, RuleLifecycle::Rejected, RuleEvidenceKind::Association, 6);
      if (prev_lc != RuleLifecycle::Rejected) ++summary.rules_rejected;
      if (rule->installed_in_store) {
        if (uninstall_rule_from_store(store, key)) {
          ++summary.rules_uninstalled_from_store;
        }
        rule->installed_in_store = false;
      }
    } else if (spurious_only) {
      push_revision(*rule, step, RuleLifecycle::Rejected, RuleEvidenceKind::Correlation, 7);
      if (prev_lc != RuleLifecycle::Rejected) ++summary.rules_rejected;
      if (rule->installed_in_store) {
        if (uninstall_rule_from_store(store, key)) {
          ++summary.rules_uninstalled_from_store;
        }
        rule->installed_in_store = false;
      }
    } else if (classified_kind == RuleEvidenceKind::Compositional) {
      push_revision(*rule, step, RuleLifecycle::Active, RuleEvidenceKind::Compositional, 2);
      if (prev_lc != RuleLifecycle::Active) ++summary.rules_promoted;
      if (install_into_store) {
        if (install_rule_in_store(store, *rule)) {
          ++summary.rules_installed_in_store;
        }
        rule->installed_in_store = true;
      }
    } else {
      // Insufficient sample or not yet confident enough: remain Proposed (or demote Active -> Revised)
      if (prev_lc == RuleLifecycle::Active) {
        push_revision(*rule, step, RuleLifecycle::Revised, classified_kind, 4);
        ++summary.rules_revised;
        if (rule->installed_in_store) {
          if (uninstall_rule_from_store(store, key)) {
            ++summary.rules_uninstalled_from_store;
          }
          rule->installed_in_store = false;
        }
      } else {
        push_revision(*rule, step, RuleLifecycle::Proposed, classified_kind, 3);
      }
    }
  }

  summary.candidate_rules_total = rules_.size();
  for (const auto& r : rules_) {
    if (r.lifecycle == RuleLifecycle::Active) ++summary.active_rules_total;
  }
  return summary;
}

const DiscoveredCompositionRule* MkbRuleDiscoveryEngine::find_rule(
    const CompositionRuleKey& key) const noexcept {
  auto it = rule_index_.find(key);
  if (it == rule_index_.end() || it->second >= rules_.size()) return nullptr;
  return &rules_[it->second];
}

std::vector<const DiscoveredCompositionRule*> MkbRuleDiscoveryEngine::active_rules() const {
  std::vector<const DiscoveredCompositionRule*> out;
  for (const auto& r : rules_) {
    if (r.lifecycle == RuleLifecycle::Active) out.push_back(&r);
  }
  return out;
}

std::vector<const DiscoveredCompositionRule*> MkbRuleDiscoveryEngine::rejected_rules() const {
  std::vector<const DiscoveredCompositionRule*> out;
  for (const auto& r : rules_) {
    if (r.lifecycle == RuleLifecycle::Rejected) out.push_back(&r);
  }
  return out;
}

MkbMultiHopResult MkbRuleDiscoveryEngine::infer_multihop_with_discovered_rules(
    const MkbConceptStore& store,
    BinaryConceptId start_concept,
    BinaryConceptId goal_concept,
    BinaryRelationTypeId target_rel_type,
    std::size_t max_depth,
    std::size_t max_expansions,
    double min_edge_confidence) const {
  const std::size_t clamped_depth = std::clamp<std::size_t>(max_depth, 1, 4);
  return MkbCognitiveEngine::reason_multihop(store,
                                             start_concept,
                                             goal_concept,
                                             target_rel_type,
                                             clamped_depth,
                                             max_expansions,
                                             min_edge_confidence);
}

}  // namespace redqueen::mkb
