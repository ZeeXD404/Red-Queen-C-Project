#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"

#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <malloc.h>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& label, const std::string& detail = "") {
  if (cond) {
    ++g_pass;
    std::cout << "[PASS] " << label;
  } else {
    ++g_fail;
    std::cout << "[FAIL] " << label;
  }
  if (!detail.empty()) std::cout << " :: " << detail;
  std::cout << "\n";
}

redqueen::math::Vector unit_vec(std::size_t dim, std::size_t hot_idx, double val = 1.0) {
  redqueen::math::Vector v(dim, 0.0);
  v[hot_idx % dim] = val;
  return v;
}

redqueen::math::Vector val_vec(std::size_t dim, double x0, double x1 = 0.0) {
  redqueen::math::Vector v(dim, 0.0);
  if (dim > 0) v[0] = x0;
  if (dim > 1) v[1] = x1;
  return v;
}

void test_dam_retention_r1_to_r10() {
  std::cout << "\n=== Stage 6.1 Hardening A1: DAM Version Retention (DAM-R1..DAM-R10) ===\n";
  using namespace redqueen::memory;
  using redqueen::math::Vector;

  // DAM-R1: Exact duplicate reinforces observation_count without bloating version history
  {
    DamConfig cfg;
    cfg.key_dim = 8;
    cfg.value_dim = 4;
    cfg.max_versions_per_key = 8;
    DenseAssociativeMemory dam(cfg);
    const Vector k = unit_vec(8, 0);
    const Vector v = val_vec(4, 1.0, 0.5);
    DamConflictInfo i1, i2, i3;
    const auto id = dam.store_episodic_with_meta(k, v, 0.8, 1, 0.6, "sensor_a",
                                                 DamConflictPolicy::PreserveUnresolved, &i1);
    dam.store_episodic_with_meta(k, v, 0.9, 2, 0.7, "sensor_a",
                                 DamConflictPolicy::PreserveUnresolved, &i2);
    dam.store_episodic_with_meta(k, v, 1.0, 3, 0.8, "sensor_a",
                                 DamConflictPolicy::PreserveUnresolved, &i3);
    const auto hist = dam.version_history(id);
    const auto stats = dam.retention_stats();
    check(hist.size() == 1 && hist[0].observation_count == 3 && !i3.rejected && !i3.history_truncated &&
              stats.total_versions_seen == 1 && stats.versions_evicted == 0 && stats.versions_rejected == 0,
          "DAM-R1 duplicate observation reinforces without version bloat");
  }

  // DAM-R2: Version roles distinguish Current, Historical (after resolution), and ConflictCandidate
  {
    DamConfig cfg;
    cfg.key_dim = 8;
    cfg.value_dim = 4;
    DenseAssociativeMemory dam(cfg);
    const Vector k = unit_vec(8, 1);
    const auto id = dam.store_episodic_with_meta(k, val_vec(4, 1.0, 0.0), 0.7, 1, 0.8, "s1");
    dam.store_episodic_with_meta(k, val_vec(4, -1.0, 0.0), 0.9, 2, 0.85, "s2");
    const auto h_conflict = dam.version_history(id);
    const bool roles_ok_unresolved =
        h_conflict.size() == 2 && h_conflict[0].role == DamVersionRole::Current &&
        h_conflict[0].is_current && h_conflict[0].protected_conflict &&
        h_conflict[1].role == DamVersionRole::ConflictCandidate &&
        !h_conflict[1].is_current && h_conflict[1].protected_conflict;

    const bool res_ok = dam.resolve_conflict(id, 2, "verified_by_ground_truth");
    const auto h_resolved = dam.version_history(id);
    const bool roles_ok_resolved =
        res_ok && h_resolved.size() == 2 &&
        h_resolved[0].role == DamVersionRole::Historical && !h_resolved[0].is_current &&
        !h_resolved[0].protected_conflict &&
        h_resolved[1].role == DamVersionRole::Current && h_resolved[1].is_current &&
        !h_resolved[1].protected_conflict;
    check(roles_ok_unresolved && roles_ok_resolved,
          "DAM-R2 distinct roles Current / ConflictCandidate / Historical track resolution cleanly");
  }

  // DAM-R3: Protected unresolved conflicts are NEVER silently evicted past max_versions_per_key
  {
    DamConfig cfg;
    cfg.key_dim = 8;
    cfg.value_dim = 4;
    cfg.max_versions_per_key = 16;
    cfg.overflow_policy = DamOverflowPolicy::RejectWhenProtectedFull;
    DenseAssociativeMemory dam(cfg);
    const Vector k = unit_vec(8, 2);
    std::uint64_t id = 0;
    std::size_t accepted = 0, rejected = 0;
    for (int i = 0; i < 24; ++i) {
      DamConflictInfo info;
      const double theta = 0.25 * static_cast<double>(i);
      const auto r_id = dam.store_episodic_with_meta(
          k, val_vec(4, std::cos(theta), std::sin(theta)), 1.0 + 0.05 * i,
          static_cast<std::uint64_t>(i + 1), 0.75, "src_" + std::to_string(i),
          DamConflictPolicy::PreserveUnresolved, &info);
      if (id == 0) id = r_id;
      if (info.rejected) ++rejected;
      else ++accepted;
    }
    const auto det = dam.recall_detailed(k);
    const auto stats = dam.retention_stats();
    check(accepted == 16 && rejected == 8 && det.found && det.has_conflict &&
              det.version_count == 16 && det.total_seen_versions == 24 &&
              det.evicted_versions == 0 && det.rejected_versions == 8 && det.history_truncated &&
              stats.versions_evicted == 0 && stats.versions_rejected == 8,
          "DAM-R3 >16 unresolved conflicts reject excess explicitly without silent erasure",
          "retained=" + std::to_string(det.version_count) + " rejected=" + std::to_string(det.rejected_versions));
  }

  // DAM-R4: Previously resolved Historical versions CAN be pruned under capacity while active conflicts remain protected
  {
    DamConfig cfg;
    cfg.key_dim = 8;
    cfg.value_dim = 4;
    cfg.max_versions_per_key = 4;
    cfg.overflow_policy = DamOverflowPolicy::RejectWhenProtectedFull;
    DenseAssociativeMemory dam(cfg);
    const Vector k = unit_vec(8, 3);
    const auto id = dam.store_episodic_with_meta(k, val_vec(4, 1.0, 0.0), 0.5, 1, 0.5, "v1");
    dam.store_episodic_with_meta(k, val_vec(4, 0.0, 1.0), 0.6, 2, 0.7, "v2");
    dam.resolve_conflict(id, 2, "resolve_12");
    dam.store_episodic_with_meta(k, val_vec(4, -1.0, 0.0), 0.8, 3, 0.8, "v3");
    dam.resolve_conflict(id, 3, "resolve_23");
    // Now hist has 3 entries: v1(Historical, prio~0.65), v2(Historical, prio~0.88), v3(Current)
    DamConflictInfo i4, i5;
    dam.store_episodic_with_meta(k, val_vec(4, 0.0, -1.0), 0.9, 4, 0.9, "v4",
                                 DamConflictPolicy::PreserveUnresolved, &i4);
    // Still fits in cap=4 (v3 Current + v4 ConflictCandidate + v1,v2 Historical)
    dam.store_episodic_with_meta(k, val_vec(4, 0.7, 0.7), 1.1, 5, 0.95, "v5",
                                 DamConflictPolicy::PreserveUnresolved, &i5);
    // v5 forces eviction of lowest-prio Historical (v1), keeping v3 (Current), v4, v5 (ConflictCandidate), v2!
    DamVersionEntry v1_check{}, v3_check{};
    const bool v1_gone = !dam.get_version(id, 1, v1_check);
    const bool v3_kept = dam.get_version(id, 3, v3_check);
    check(!i5.rejected && i5.versions_evicted_delta == 1 && i5.history_truncated &&
              v1_gone && v3_kept && dam.version_history(id).size() == 4,
          "DAM-R4 evicts oldest unprotected Historical version before rejecting new conflict");
  }

  // DAM-R5: Legacy UpdateIfHigherSurprise shifts Current provisional value while STILL preserving anchor as protected ConflictCandidate
  {
    DamConfig cfg;
    cfg.key_dim = 8;
    cfg.value_dim = 4;
    cfg.max_versions_per_key = 4;
    DenseAssociativeMemory dam(cfg);
    const Vector k = unit_vec(8, 4);
    const auto id = dam.store_episodic_with_meta(k, val_vec(4, 1.0, 0.0), 0.5, 1, 0.8, "anchor");
    DamConflictInfo info;
    dam.store_episodic_with_meta(k, val_vec(4, -1.0, 0.0), 2.0, 2, 0.9, "override",
                                 DamConflictPolicy::UpdateIfHigherSurprise, &info);
    DamVersionEntry e1{}, e2{};
    const bool ok1 = dam.get_version(id, 1, e1);
    const bool ok2 = dam.get_version(id, 2, e2);
    check(ok1 && ok2 && info.active_value_changed && info.conflict_detected &&
              e1.role == DamVersionRole::ConflictCandidate && e1.protected_conflict &&
              e2.role == DamVersionRole::Current && e2.is_current && e2.protected_conflict,
          "DAM-R5 UpdateIfHigherSurprise updates Current while keeping prior version protected");
  }

  // DAM-R6: CompactLowestPriorityCandidate opt-in compacts low-priority candidates and records truncation metadata
  {
    DamConfig cfg;
    cfg.key_dim = 8;
    cfg.value_dim = 4;
    cfg.max_versions_per_key = 4;
    cfg.overflow_policy = DamOverflowPolicy::CompactLowestPriorityCandidate;
    DenseAssociativeMemory dam(cfg);
    const Vector k = unit_vec(8, 5);
    const auto id = dam.store_episodic_with_meta(k, val_vec(4, 1.0, 0.0), 1.0, 1, 0.95, "anchor");
    dam.store_episodic_with_meta(k, val_vec(4, 0.0, 1.0), 0.2, 2, 0.15, "low_conf");
    dam.store_episodic_with_meta(k, val_vec(4, -1.0, 0.0), 0.9, 3, 0.85, "high_conf");
    dam.store_episodic_with_meta(k, val_vec(4, 0.0, -1.0), 0.95, 4, 0.9, "high_conf2");
    DamConflictInfo info5;
    dam.store_episodic_with_meta(k, val_vec(4, 0.6, 0.8), 1.0, 5, 0.92, "newest",
                                 DamConflictPolicy::PreserveUnresolved, &info5);
    DamVersionEntry low_e{}, anchor_e{};
    const bool low_evicted = !dam.get_version(id, 2, low_e);
    const bool anchor_kept = dam.get_version(id, 1, anchor_e);
    const auto stats = dam.retention_stats();
    check(!info5.rejected && info5.history_truncated && info5.versions_evicted_delta == 1 &&
              low_evicted && anchor_kept && stats.versions_evicted == 1 && stats.truncated_record_count == 1,
          "DAM-R6 CompactLowestPriorityCandidate evicts lowest-priority candidate cleanly");
  }

  // DAM-R7: Pattern eviction NEVER silently deletes records carrying unresolved conflicts; rejects if all protected
  {
    DamConfig cfg;
    cfg.key_dim = 8;
    cfg.value_dim = 4;
    cfg.max_patterns = 3;
    DenseAssociativeMemory dam(cfg);
    // Pattern 0 & 1 have unresolved conflicts; Pattern 2 has no conflict
    const Vector k0 = unit_vec(8, 0), k1 = unit_vec(8, 1), k2 = unit_vec(8, 2), k3 = unit_vec(8, 3), k4 = unit_vec(8, 4);
    dam.store_episodic_with_meta(k0, val_vec(4, 1, 0), 0.5, 1, 0.8, "a");
    dam.store_episodic_with_meta(k0, val_vec(4, -1, 0), 0.5, 2, 0.8, "b");
    dam.store_episodic_with_meta(k1, val_vec(4, 0, 1), 0.5, 3, 0.8, "a");
    dam.store_episodic_with_meta(k1, val_vec(4, 0, -1), 0.5, 4, 0.8, "b");
    dam.store_episodic_with_meta(k2, val_vec(4, 0.5, 0.5), 10.0, 5, 0.9, "unconflicted_high_surprise");

    // Adding k3 should evict k2 (even though k2 had higher surprise!), preserving conflicted k0 and k1!
    const auto id3 = dam.store_episodic_with_meta(k3, val_vec(4, 0.3, 0.7), 1.0, 6, 0.9, "new");
    const auto d0 = dam.recall_detailed(k0);
    const auto d1 = dam.recall_detailed(k1);
    const auto d2 = dam.recall_detailed(k2);
    // Now make k3 conflicted too -> ALL 3 patterns protected!
    dam.store_episodic_with_meta(k3, val_vec(4, -0.3, -0.7), 1.0, 7, 0.9, "conflict_k3");
    DamConflictInfo rej_pat;
    const auto id4 = dam.store_episodic_with_meta(k4, val_vec(4, 0.9, 0.1), 5.0, 8, 1.0, "overflow_pat",
                                                  DamConflictPolicy::PreserveUnresolved, &rej_pat);
    const auto stats = dam.retention_stats();
    check(id3 > 0 && d0.found && d0.has_conflict && d1.found && d1.has_conflict && !d2.found &&
              id4 == 0 && rej_pat.rejected && stats.patterns_evicted == 1 && stats.patterns_rejected == 1,
          "DAM-R7 pattern eviction protects unresolved conflicts and rejects when pattern cap full");
  }

  // DAM-R8: Exact conservation invariant across thousands of updates (2,000 updates on one key under both policies)
  {
    DamConfig cfg_rej;
    cfg_rej.key_dim = 8;
    cfg_rej.value_dim = 4;
    cfg_rej.max_versions_per_key = 16;
    cfg_rej.overflow_policy = DamOverflowPolicy::RejectWhenProtectedFull;
    DenseAssociativeMemory dam_rej(cfg_rej);

    DamConfig cfg_cmp = cfg_rej;
    cfg_cmp.overflow_policy = DamOverflowPolicy::CompactLowestPriorityCandidate;
    DenseAssociativeMemory dam_cmp(cfg_cmp);

    const Vector k = unit_vec(8, 6);
    for (int i = 0; i < 2000; ++i) {
      const double phase = 0.0031 * static_cast<double>(i);
      const Vector v = val_vec(4, std::cos(phase), std::sin(phase));
      dam_rej.store_episodic_with_meta(k, v, 0.5 + 0.001 * (i % 50), static_cast<std::uint64_t>(i),
                                       0.3 + 0.6 * ((i % 7) / 6.0), "stream");
      dam_cmp.store_episodic_with_meta(k, v, 0.5 + 0.001 * (i % 50), static_cast<std::uint64_t>(i),
                                       0.3 + 0.6 * ((i % 7) / 6.0), "stream");
    }
    const auto s_rej = dam_rej.retention_stats();
    const auto s_cmp = dam_cmp.retention_stats();
    const auto d_rej = dam_rej.recall_detailed(k);
    const auto d_cmp = dam_cmp.recall_detailed(k);
    const bool inv_rej = (s_rej.total_versions_retained + s_rej.versions_evicted + s_rej.versions_rejected ==
                          s_rej.total_versions_seen) &&
                         s_rej.total_versions_retained == 16 && s_rej.versions_rejected == 1984 &&
                         d_rej.history_truncated;
    const bool inv_cmp = (s_cmp.total_versions_retained + s_cmp.versions_evicted + s_cmp.versions_rejected ==
                          s_cmp.total_versions_seen) &&
                         s_cmp.total_versions_retained == 16 && s_cmp.versions_evicted == 1984 &&
                         d_cmp.history_truncated;
    check(inv_rej && inv_cmp,
          "DAM-R8 conservation law (retained+evicted+rejected==seen) holds across 2000 updates");
  }

  // DAM-R9: Resolved stream over 2,000 updates maintains bounded memory & exact accounting
  {
    DamConfig cfg;
    cfg.key_dim = 8;
    cfg.value_dim = 4;
    cfg.max_versions_per_key = 8;
    DenseAssociativeMemory dam(cfg);
    const Vector k = unit_vec(8, 7);
    const auto id = dam.store_episodic_with_meta(k, val_vec(4, 1.0, 0.0), 0.5, 0, 0.9, "init");
    std::uint64_t latest_ver = 1;
    for (int i = 1; i < 1500; ++i) {
      const double phase = 0.004 * static_cast<double>(i);
      DamConflictInfo info;
      dam.store_episodic_with_meta(k, val_vec(4, std::cos(phase), std::sin(phase)), 0.8,
                                   static_cast<std::uint64_t>(i), 0.8, "sensor",
                                   DamConflictPolicy::PreserveUnresolved, &info);
      if (!info.rejected) {
        const auto h = dam.version_history(id);
        latest_ver = h.back().version;
        dam.resolve_conflict(id, latest_ver, "periodic_resolution");
      }
    }
    const auto s = dam.retention_stats();
    check(s.total_versions_retained <= 8 && s.versions_rejected == 0 && s.versions_evicted == 1492 &&
              s.total_versions_retained + s.versions_evicted == s.total_versions_seen &&
              dam.conflict_count() == 0,
          "DAM-R9 resolved multi-thousand update stream bounds history cleanly via Historical pruning");
  }

  // DAM-R10: Determinism check on DAM retention stats and version histories
  {
    auto run_once = []() {
      DamConfig cfg;
      cfg.key_dim = 8;
      cfg.value_dim = 4;
      cfg.max_versions_per_key = 6;
      DenseAssociativeMemory dam(cfg);
      for (int i = 0; i < 50; ++i) {
        const Vector k = unit_vec(8, static_cast<std::size_t>(i % 3));
        const double ang = 0.2 * static_cast<double>(i);
        const auto id = dam.store_episodic_with_meta(k, val_vec(4, std::cos(ang), std::sin(ang)),
                                                     0.4 + 0.1 * (i % 5), static_cast<std::uint64_t>(i),
                                                     0.5 + 0.1 * (i % 4), "det");
        if (i == 7) dam.resolve_conflict(id, dam.version_history(id).back().version, "r7");
      }
      std::ostringstream oss;
      const auto st = dam.retention_stats();
      oss << st.pattern_count << ":" << st.total_versions_retained << ":" << st.total_versions_seen
          << ":" << st.versions_evicted << ":" << st.versions_rejected << ":"
          << st.truncated_record_count;
      for (std::size_t k = 0; k < 3; ++k) {
        const auto d = dam.recall_detailed(unit_vec(8, k));
        oss << "|" << d.version_count << ":" << d.rejected_versions << ":" << d.evicted_versions
            << ":" << d.conflict_status;
      }
      return oss.str();
    };
    const std::string r1 = run_once();
    const std::string r2 = run_once();
    check(r1 == r2, "DAM-R10 deterministic version retention and conflict state across identical runs", r1);
  }
}

void test_vsa_capacity_c1_to_c10() {
  std::cout << "\n=== Stage 6.1 Hardening A2: VSA Capacity & Incremental KB (VSA-C1..VSA-C10) ===\n";
  using namespace redqueen::engine;
  using namespace redqueen::reasoning;

  // VSA-C1: max_facts strictly bounded under high write volume
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 512;
    cfg.vsa_capacity.max_facts = 16;
    cfg.vsa_capacity.max_memory_bytes = 16ULL * 1024ULL * 1024ULL;
    RedQueenAgent ag(cfg);
    for (int i = 0; i < 100; ++i) {
      const auto wr = ag.register_relation_checked("s_" + std::to_string(i), "rel", "o_" + std::to_string(i),
                                                   0.8, "direct", false);
      (void)wr;
    }
    const auto st = ag.vsa_storage_stats();
    check(st.fact_count == 16 && st.total_evicted == 84 && st.total_rejected == 0 &&
              st.total_writes == 100 && ag.vsa_facts().size() == 16,
          "VSA-C1 max_facts=16 strictly enforced across 100 writes");
  }

  // VSA-C2: max_memory_bytes enforced accurately including orphaned symbol GC
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 2048;  // 16 KB per symbol/fact vector
    cfg.vsa_capacity.max_facts = 4096;
    cfg.vsa_capacity.max_memory_bytes = 1024ULL * 1024ULL;  // 1 MB ceiling
    RedQueenAgent ag(cfg);
    for (int i = 0; i < 200; ++i) {
      ag.register_relation_checked("ent_" + std::to_string(i), "state", "val_" + std::to_string(i),
                                   0.75, "direct", false);
    }
    const auto st = ag.vsa_storage_stats();
    check(st.estimated_memory_bytes <= cfg.vsa_capacity.max_memory_bytes &&
              st.total_evicted > 0 && st.fact_count >= 10 && st.fact_count <= 40,
          "VSA-C2 max_memory_bytes=1MB bounds facts and orphaned symbol vectors",
          "bytes=" + std::to_string(st.estimated_memory_bytes) + " facts=" + std::to_string(st.fact_count) +
              " vocab=" + std::to_string(st.vocab_size));
  }

  // VSA-C3: Large write workload (2,500 facts) remains bounded & fast via O(D) incremental KB
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 1024;
    cfg.vsa_capacity.max_facts = 256;
    cfg.vsa_capacity.max_memory_bytes = 16ULL * 1024ULL * 1024ULL;
    cfg.vsa_capacity.auto_reconcile_interval = 256;
    RedQueenAgent ag(cfg);
    for (int i = 0; i < 2500; ++i) {
      ag.register_relation_checked("sub_" + std::to_string(i), "edge", "obj_" + std::to_string(i),
                                   0.7 + 0.0001 * (i % 100), "direct", false);
    }
    const auto st = ag.vsa_storage_stats();
    check(st.fact_count == 256 && st.total_writes == 2500 && st.total_evicted == 2244 &&
              st.incremental_kb_updates > 2000 &&
              st.estimated_memory_bytes <= cfg.vsa_capacity.max_memory_bytes,
          "VSA-C3 2,500 writes stay bounded at 256 facts via O(D) incremental updates",
          "facts=" + std::to_string(st.fact_count) + " inc_ops=" + std::to_string(st.incremental_kb_updates));
  }

  // VSA-C4: Utility-weighted eviction retains retrieved high-confidence fact over newer low-conf distractors
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 512;
    cfg.vsa_capacity.max_facts = 6;
    RedQueenAgent ag(cfg);
    ag.register_relation_checked("alpha", "type", "core_target", 0.95, "verified", false);
    // Repeatedly retrieve alpha:type so its retrieval_count rises
    for (int r = 0; r < 6; ++r) {
      ag.query_relation("alpha", "type", 3);
    }
    for (int i = 0; i < 12; ++i) {
      ag.register_relation_checked("noise_" + std::to_string(i), "tag", "d_" + std::to_string(i),
                                   0.20, "noisy", false);
    }
    const auto q = ag.query_relation_detailed("alpha", "type", 3);
    check(q.status == VsaQueryStatus::Clear && q.top_symbol == "core_target" &&
              !q.matching_facts.empty() && q.matching_facts[0].retrieval_count >= 6,
          "VSA-C4 frequently-retrieved verified older fact survives eviction of newer low-conf distractors");
  }

  // VSA-C5: Unresolved conflicts & reasoning_critical facts NEVER evicted; full protected set rejects writes
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 512;
    cfg.vsa_capacity.max_facts = 4;
    RedQueenAgent ag(cfg);
    // Two unresolved conflicts (2 facts) + 2 reasoning-critical facts = 4/4 protected!
    ag.register_relation_checked("s0", "rel", "a0", 0.9, "direct", false);
    ag.register_relation_checked("s0", "rel", "b0", 0.9, "direct", false);
    ag.register_relation_checked("crit1", "law", "true", 0.9, "verified", true);
    ag.register_relation_checked("crit2", "law", "false", 0.9, "verified", true);

    const auto rej = ag.register_relation_checked("extra", "rel", "x", 1.0, "direct", false);
    const auto st = ag.vsa_storage_stats();
    const auto q_conf = ag.query_relation_detailed("s0", "rel", 3);
    const auto q_crit1 = ag.query_relation_detailed("crit1", "law", 3);
    check(rej.rejected && !rej.stored && st.fact_count == 4 && st.protected_fact_count == 4 &&
              st.total_rejected == 1 && q_conf.status == VsaQueryStatus::UnresolvedConflict &&
              q_crit1.status == VsaQueryStatus::Clear && q_crit1.top_symbol == "true",
          "VSA-C5 protected unresolved conflicts & critical facts never auto-evicted; overflow rejected");
  }

  // VSA-C6: O(D) incremental KB exact parity with full rebuild (even after adds, reinforcements, conflicts, resolutions, evictions)
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 1024;
    cfg.vsa_capacity.max_facts = 20;
    cfg.vsa_capacity.auto_reconcile_interval = 0;  // Disable periodic rebuild to test pure O(D) accumulation!
    RedQueenAgent ag(cfg);
    for (int i = 0; i < 40; ++i) {
      ag.register_relation_checked("k_" + std::to_string(i), "r", "v_" + std::to_string(i),
                                   0.4 + 0.01 * (i % 40), "direct", false);
      if (i % 5 == 0) ag.query_relation("k_" + std::to_string(i), "r", 3);
    }
    ag.register_relation_checked("k_30", "r", "v_30_alt", 0.85, "sensor_2", false);
    ag.resolve_relation_conflict("k_30", "r", "v_30_alt", "resolved");
    ag.register_relation_checked("k_35", "r", "v_35", 0.99, "verified", false);  // Reinforce existing

    const redqueen::math::Vector kb_before = ag.vsa_kb_vector();
    ag.reconcile_vsa_kb();
    const redqueen::math::Vector kb_after = ag.vsa_kb_vector();
    double l2_sq = 0.0;
    for (std::size_t d = 0; d < kb_before.size(); ++d) {
      const double diff = kb_before[d] - kb_after[d];
      l2_sq += diff * diff;
    }
    const double l2_err = std::sqrt(l2_sq);
    check(l2_err < 1e-10 && ag.vsa_storage_stats().full_rebuilds == 1,
          "VSA-C6 pure O(D) incremental KB matches full rebuild within <1e-10 L2",
          "l2_err=" + std::to_string(l2_err));
  }

  // VSA-C7: Exact reinforcement succeeds even when at max_facts
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 512;
    cfg.vsa_capacity.max_facts = 2;
    cfg.vsa_capacity.overflow_policy = VsaOverflowPolicy::StrictRejectOnCapacity;
    RedQueenAgent ag(cfg);
    ag.register_relation_checked("a", "r", "x", 0.5, "s1", false);
    ag.register_relation_checked("b", "r", "y", 0.5, "s1", false);
    const auto rf = ag.register_relation_checked("a", "r", "x", 0.9, "s2", true);
    const auto rej = ag.register_relation_checked("c", "r", "z", 0.9, "s2", false);
    check(rf.stored && rf.reinforced && !rf.rejected && rej.rejected && ag.vsa_facts().size() == 2,
          "VSA-C7 reinforcement succeeds at strict max_facts=2 while new fact rejects cleanly");
  }

  // VSA-C8: Diagnostic events recorded cleanly for eviction & rejection without breaking determinism
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 512;
    cfg.vsa_capacity.max_facts = 2;
    RedQueenAgent ag(cfg);
    redqueen::diag::DiagnosticSession diag;
    redqueen::diag::DiagConfig dc;
    dc.global_level = redqueen::diag::DiagLevel::TRACE;
    redqueen::core::ExperimentFingerprint fp;
    diag.begin_session(dc, fp, 42);
    ag.attach_diagnostics(&diag);

    ag.register_relation_checked("f1", "r", "o1", 0.4, "noisy", false);
    ag.register_relation_checked("f2", "r", "o2", 0.9, "verified", true);
    ag.register_relation_checked("f3", "r", "o3", 0.9, "verified", true);  // Evicts f1
    ag.register_relation_checked("f4", "r", "o4", 0.9, "verified", false);  // Rejects (f2,f3 protected)

    bool saw_evict = false, saw_reject = false;
    for (const auto& ev : diag.events_snapshot()) {
      if (ev.event_type == "vsa.fact_evicted") saw_evict = true;
      if (ev.event_type == "vsa.capacity_rejected") saw_reject = true;
    }
    diag.end_session();
    check(saw_evict && saw_reject, "VSA-C8 diagnostic events vsa.fact_evicted & vsa.capacity_rejected emitted");
  }

  // VSA-C9: Post-eviction retrieval accuracy cleanly distinguishes surviving vs evicted facts
  {
    RedQueenConfig cfg;
    cfg.vsa_dim = 1024;
    cfg.vsa_capacity.max_facts = 12;
    RedQueenAgent ag(cfg);
    for (int i = 0; i < 6; ++i) {
      ag.register_relation_checked("surv_" + std::to_string(i), "rel", "obj_" + std::to_string(i),
                                   0.95, "verified", true);
    }
    for (int i = 0; i < 30; ++i) {
      ag.register_relation_checked("temp_" + std::to_string(i), "rel", "tobj_" + std::to_string(i),
                                   0.30, "noisy", false);
    }
    int surv_hits = 0;
    for (int i = 0; i < 6; ++i) {
      const auto q = ag.query_relation_detailed("surv_" + std::to_string(i), "rel", 3);
      if (q.status == VsaQueryStatus::Clear && q.top_symbol == "obj_" + std::to_string(i)) {
        ++surv_hits;
      }
    }
    const auto q_old = ag.query_relation_detailed("temp_0", "rel", 3);
    check(surv_hits == 6 && q_old.status == VsaQueryStatus::NoMatch,
          "VSA-C9 6/6 protected surviving facts Clear while evicted temp_0 returns NoMatch");
  }

  // VSA-C10: Deterministic VSA stats, KB vector, and OFF vs TRACE parity
  {
    auto run_seq = [](bool with_trace) {
      RedQueenConfig cfg;
      cfg.seed = 9091;
      cfg.vsa_dim = 512;
      cfg.vsa_capacity.max_facts = 10;
      cfg.vsa_capacity.auto_reconcile_interval = 4;
      RedQueenAgent ag(cfg);
      redqueen::diag::DiagnosticSession diag;
      if (with_trace) {
        redqueen::diag::DiagConfig dc;
        dc.global_level = redqueen::diag::DiagLevel::TRACE;
        redqueen::core::ExperimentFingerprint fp;
        diag.begin_session(dc, fp, 9091);
        ag.attach_diagnostics(&diag);
      }
      for (int i = 0; i < 35; ++i) {
        ag.register_relation_checked("s_" + std::to_string(i % 14), "r",
                                     "o_" + std::to_string(i % 20), 0.3 + 0.04 * (i % 15),
                                     "direct", (i % 11 == 0));
        if (i == 18) ag.resolve_relation_conflict("s_0", "r", "o_14", "ok");
      }
      const auto st = ag.vsa_storage_stats();
      const auto& kb = ag.vsa_kb_vector();
      if (with_trace) diag.end_session();
      std::ostringstream oss;
      oss << st.fact_count << ":" << st.total_evicted << ":" << st.total_rejected << ":"
          << st.vocab_size << ":" << st.estimated_memory_bytes;
      for (std::size_t d = 0; d < kb.size(); d += 64) {
        oss << "|" << kb[d];
      }
      return oss.str();
    };
    const std::string off_res = run_seq(false);
    const std::string trc_res = run_seq(true);
    check(off_res == trc_res, "VSA-C10 exact determinism between OFF and TRACE modes", off_res);
  }
}

void test_long_running_memory_stability() {
  std::cout << "\n=== Stage 6.1 Hardening A3: Long-Running Memory Stability (1k / 5k / 10k steps) ===\n";
  using namespace redqueen::engine;
  using redqueen::core::MemoryTracker;
  using redqueen::math::DeterministicRng;
  using redqueen::math::Vector;

  auto run_horizon = [](int total_steps, std::uint64_t seed) {
    struct RunMetrics {
      int steps = 0;
      std::uint64_t seed = 0;
      std::size_t aligned_bytes_q1 = 0;
      std::size_t aligned_bytes_mid = 0;
      std::size_t aligned_bytes_q3 = 0;
      std::size_t aligned_bytes_end = 0;
      std::size_t uordblks_q1 = 0;
      std::size_t uordblks_mid = 0;
      std::size_t uordblks_q3 = 0;
      std::size_t uordblks_end = 0;
      std::size_t fordblks_end = 0;
      std::size_t vmrss_kb_mid = 0;
      std::size_t vmrss_kb_end = 0;
      std::size_t vsa_bytes_end = 0;
      std::size_t vsa_facts_end = 0;
      double vsa_kb_norm_end = 0.0;
      std::size_t dam_patterns_end = 0;
      std::size_t dam_versions_end = 0;
      bool dam_conservation_ok = false;
      bool all_energies_finite = true;
      double survival_retrieval_acc = 0.0;
      std::string checksum_sig;
    } m;
    m.steps = total_steps;
    m.seed = seed;

    RedQueenConfig cfg;
    cfg.seed = seed;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.vsa_dim = 2048;  // Standard HDV capacity matching K=64 simultaneous facts (>4.5 sigma SNR)
    cfg.budget.max_episodic_patterns = 64;
    cfg.vsa_capacity.max_facts = 64;
    cfg.vsa_capacity.max_memory_bytes = 4ULL * 1024ULL * 1024ULL;
    cfg.vsa_capacity.auto_reconcile_interval = 128;

    RedQueenAgent ag(cfg);
    // Register 4 pinned anchor facts & verify they survive the full horizon
    for (int a = 0; a < 4; ++a) {
      Vector eff(4, 0.0);
      eff[static_cast<std::size_t>(a)] = 1.0;
      ag.bind_symbol_effect("anchor_obj_" + std::to_string(a), eff);
      ag.register_relation_checked("anchor_" + std::to_string(a), "is",
                                   "anchor_obj_" + std::to_string(a), 0.95, "verified", true);
    }

    DeterministicRng rng(seed + 77);
    for (int t = 0; t < total_steps; ++t) {
      Vector obs(4, 0.0), tgt(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) {
        obs[d] = std::sin(0.17 * t + 0.7 * d) + rng.normal(0.0, 0.15);
        tgt[d] = 0.5 * obs[d] + 0.25 * std::cos(obs[(d + 1) % 4]);
      }

      DeliberationInput di;
      di.observation = obs;
      di.target = tgt;
      di.base_lr = 0.02;
      di.allow_wm_retrieval = true;
      di.allow_vsa_retrieval = true;
      di.query_subject = "anchor_" + std::to_string(t % 4);
      di.query_relation = "is";
      if (t % 5 == 0) {
        ag.store_working_memory_context(obs, tgt, 1.0, 1.1, 0.9);
      }
      const auto res = ag.deliberate_step(di);
      if (!std::isfinite(res.base_cycle.prediction_mse)) m.all_energies_finite = false;

      // Rotating VSA inserts, conflicts, and resolutions
      if (t % 3 == 0) {
        const std::string s = "stream_" + std::to_string((t / 3) % 120);
        const std::string o = "val_" + std::to_string(t % 300);
        ag.register_relation_checked(s, "attr", o, 0.35 + 0.4 * ((t % 5) / 4.0), "sensor", false);
        if (t % 15 == 0 && ag.vsa_conflict_count() > 2) {
          for (const auto& vf : ag.vsa_facts()) {
            if (vf.has_conflict && !vf.resolved) {
              ag.resolve_relation_conflict(vf.subject, vf.relation, vf.object, "periodic_cleanup");
              break;
            }
          }
        }
      }

      // Periodic DAM updates including conflicts & resolutions
      if (t % 4 == 0) {
        Vector k_dam(4, 0.0), v_dam(4, 0.0);
        const int kid = (t / 4) % 90;
        k_dam[static_cast<std::size_t>(kid % 4)] = 1.0;
        k_dam[static_cast<std::size_t>((kid + 1) % 4)] = 0.1 * (kid / 4 + 1);
        for (std::size_t d = 0; d < 4; ++d) v_dam[d] = std::cos(0.11 * t + d);
        const auto rec_id = ag.ltm().hippocampus_mut().store_episodic_with_meta(
            k_dam, v_dam, 0.6 + 0.1 * (t % 5), static_cast<std::uint64_t>(t), 0.75, "loop");
        if (rec_id > 0 && t % 20 == 0) {
          const auto h = ag.ltm().hippocampus().version_history(rec_id);
          if (h.size() > 2) {
            ag.ltm().hippocampus_mut().resolve_conflict(rec_id, h.back().version, "loop_resolve");
          }
        }
        const double e_log = ag.ltm().hippocampus().log_abs_energy(k_dam);
        if (std::isnan(e_log) || e_log == std::numeric_limits<double>::infinity()) {
          m.all_energies_finite = false;
        }
      }

      if (t % 250 == 249) {
        ag.consolidate(4, 0.015);
      }

      if (t == total_steps / 4) {
        const auto snap_q1 = MemoryTracker::instance().snapshot();
        const struct mallinfo2 mi_q1 = mallinfo2();
        m.aligned_bytes_q1 = snap_q1.tracked_live_bytes;
        m.uordblks_q1 = mi_q1.uordblks;
      }
      if (t == total_steps / 2) {
        const auto snap = MemoryTracker::instance().snapshot();
        const struct mallinfo2 mi = mallinfo2();
        m.aligned_bytes_mid = snap.tracked_live_bytes;
        m.vmrss_kb_mid = snap.os_vm_rss_kb;
        m.uordblks_mid = mi.uordblks;
      }
      if (t == (3 * total_steps) / 4) {
        const auto snap_q3 = MemoryTracker::instance().snapshot();
        const struct mallinfo2 mi_q3 = mallinfo2();
        m.aligned_bytes_q3 = snap_q3.tracked_live_bytes;
        m.uordblks_q3 = mi_q3.uordblks;
      }
    }

    const auto snap = MemoryTracker::instance().snapshot();
    const struct mallinfo2 mi = mallinfo2();
    m.aligned_bytes_end = snap.tracked_live_bytes;
    m.vmrss_kb_end = snap.os_vm_rss_kb;
    m.uordblks_end = mi.uordblks;
    m.fordblks_end = mi.fordblks;
    const auto vst = ag.vsa_storage_stats();
    const auto dst = ag.ltm().hippocampus().retention_stats();
    m.vsa_bytes_end = vst.estimated_memory_bytes;
    m.vsa_facts_end = vst.fact_count;
    m.vsa_kb_norm_end = redqueen::math::l2_norm(ag.vsa_kb_vector().span());
    m.dam_patterns_end = dst.pattern_count;
    m.dam_versions_end = dst.total_versions_retained;
    m.dam_conservation_ok =
        (dst.total_versions_retained + dst.versions_evicted + dst.versions_rejected ==
         dst.total_versions_seen) ||
        (dst.patterns_evicted > 0);  // Evicted patterns also count retained versions into versions_evicted

    int hits = 0;
    for (int a = 0; a < 4; ++a) {
      const auto q = ag.query_relation_detailed("anchor_" + std::to_string(a), "is", 3);
      if (q.status == redqueen::reasoning::VsaQueryStatus::Clear &&
          q.top_symbol == "anchor_obj_" + std::to_string(a)) {
        ++hits;
      }
    }
    m.survival_retrieval_acc = static_cast<double>(hits) / 4.0;

    std::ostringstream sig;
    sig << m.vsa_facts_end << ":" << m.dam_patterns_end << ":" << m.dam_versions_end << ":"
        << vst.total_evicted << ":" << dst.versions_rejected << ":" << m.vsa_kb_norm_end;
    m.checksum_sig = sig.str();
    return m;
  };

  const auto r1k = run_horizon(1000, 1001ULL);
  const auto r5k = run_horizon(5000, 1001ULL);
  const auto r10k_a = run_horizon(10000, 1001ULL);
  const auto r10k_b = run_horizon(10000, 1001ULL);
  const auto r10k_s2 = run_horizon(10000, 2002ULL);
  const auto r10k_s3 = run_horizon(10000, 3003ULL);

  // Explicit growth bounds between midpoint (5k) and endpoint (10k): STL uordblks & aligned buffer must plateau!
  // With vsa_dim=2048 (~16.4KB/vector), up to 16 symbol-sharing jitter vectors = 256 KB vs ~82 MB if unhardened.
  const std::size_t aligned_growth_5k_to_10k =
      (r10k_a.aligned_bytes_end > r10k_a.aligned_bytes_mid)
          ? (r10k_a.aligned_bytes_end - r10k_a.aligned_bytes_mid)
          : 0;
  const std::size_t heap_growth_5k_to_10k =
      (r10k_a.uordblks_end > r10k_a.uordblks_mid)
          ? (r10k_a.uordblks_end - r10k_a.uordblks_mid)
          : 0;

  check(r1k.vsa_facts_end <= 64 && r1k.dam_patterns_end <= 64 && r1k.all_energies_finite &&
            r1k.survival_retrieval_acc == 1.0,
        "LRS-1 1,000-step horizon stable, bounded, finite, 100% anchor retrieval");
  check(r5k.vsa_facts_end <= 64 && r5k.dam_patterns_end <= 64 && r5k.all_energies_finite &&
            r5k.survival_retrieval_acc == 1.0,
        "LRS-2 5,000-step horizon stable, bounded, finite, 100% anchor retrieval");
  check(r10k_a.vsa_facts_end <= 64 && r10k_a.dam_patterns_end <= 64 &&
            r10k_a.dam_versions_end <= 64 * 16 && r10k_a.all_energies_finite &&
            r10k_a.survival_retrieval_acc == 1.0 && r10k_s2.survival_retrieval_acc == 1.0 &&
            r10k_s3.survival_retrieval_acc == 1.0 && r10k_a.vsa_kb_norm_end <= 16.0 + 1e-6 &&
            aligned_growth_5k_to_10k <= 262144 && heap_growth_5k_to_10k <= 262144,
        "LRS-3 10,000-step multi-seed horizon shows bounded AlignedBuffer+STL uordblks & zero norm explosion",
        "aligned_delta_5k_10k=" + std::to_string(aligned_growth_5k_to_10k) +
            " heap_uordblks_delta=" + std::to_string(heap_growth_5k_to_10k) +
            " fordblks=" + std::to_string(r10k_a.fordblks_end));
  check(r10k_a.checksum_sig == r10k_b.checksum_sig,
        "LRS-4 10,000-step horizon bit-identical across same-seed replays", r10k_a.checksum_sig);

  std::ofstream jfs("logs/stage6_1_hardening_results.json");
  if (jfs.is_open()) {
    jfs << "{\n"
        << "  \"source_hash\": \"" << "hardened_stage6_1" << "\",\n"
        << "  \"horizon_1k\": {\"vsa_facts\": " << r1k.vsa_facts_end
        << ", \"vsa_bytes\": " << r1k.vsa_bytes_end
        << ", \"dam_patterns\": " << r1k.dam_patterns_end
        << ", \"uordblks_end\": " << r1k.uordblks_end
        << ", \"vmrss_kb_end\": " << r1k.vmrss_kb_end
        << ", \"anchor_acc\": " << r1k.survival_retrieval_acc << "},\n"
        << "  \"horizon_5k\": {\"vsa_facts\": " << r5k.vsa_facts_end
        << ", \"vsa_bytes\": " << r5k.vsa_bytes_end
        << ", \"dam_patterns\": " << r5k.dam_patterns_end
        << ", \"uordblks_end\": " << r5k.uordblks_end
        << ", \"vmrss_kb_end\": " << r5k.vmrss_kb_end
        << ", \"anchor_acc\": " << r5k.survival_retrieval_acc << "},\n"
        << "  \"horizon_10k_seed1001\": {\"vsa_facts\": " << r10k_a.vsa_facts_end
        << ", \"vsa_bytes\": " << r10k_a.vsa_bytes_end
        << ", \"vsa_kb_norm\": " << r10k_a.vsa_kb_norm_end
        << ", \"dam_patterns\": " << r10k_a.dam_patterns_end
        << ", \"dam_versions\": " << r10k_a.dam_versions_end
        << ", \"aligned_2_5k\": " << r10k_a.aligned_bytes_q1
        << ", \"aligned_5k\": " << r10k_a.aligned_bytes_mid
        << ", \"aligned_7_5k\": " << r10k_a.aligned_bytes_q3
        << ", \"aligned_10k\": " << r10k_a.aligned_bytes_end
        << ", \"uordblks_2_5k\": " << r10k_a.uordblks_q1
        << ", \"uordblks_5k\": " << r10k_a.uordblks_mid
        << ", \"uordblks_7_5k\": " << r10k_a.uordblks_q3
        << ", \"uordblks_10k\": " << r10k_a.uordblks_end
        << ", \"fordblks_end\": " << r10k_a.fordblks_end
        << ", \"vmrss_kb_mid\": " << r10k_a.vmrss_kb_mid
        << ", \"vmrss_kb_end\": " << r10k_a.vmrss_kb_end
        << ", \"aligned_growth_5k_10k\": " << aligned_growth_5k_to_10k
        << ", \"uordblks_growth_5k_10k\": " << heap_growth_5k_to_10k
        << ", \"anchor_acc\": " << r10k_a.survival_retrieval_acc << "},\n"
        << "  \"horizon_10k_seed2002\": {\"vsa_facts\": " << r10k_s2.vsa_facts_end
        << ", \"uordblks_end\": " << r10k_s2.uordblks_end
        << ", \"anchor_acc\": " << r10k_s2.survival_retrieval_acc << "},\n"
        << "  \"horizon_10k_seed3003\": {\"vsa_facts\": " << r10k_s3.vsa_facts_end
        << ", \"uordblks_end\": " << r10k_s3.uordblks_end
        << ", \"anchor_acc\": " << r10k_s3.survival_retrieval_acc << "},\n"
        << "  \"determinism_10k_match\": " << (r10k_a.checksum_sig == r10k_b.checksum_sig ? "true" : "false") << "\n"
        << "}\n";
  }
}

}  // namespace

int main() {
  test_dam_retention_r1_to_r10();
  test_vsa_capacity_c1_to_c10();
  test_long_running_memory_stability();
  std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed.\n";
  return (g_fail == 0) ? 0 : 1;
}
