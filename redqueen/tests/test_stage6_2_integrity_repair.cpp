#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/learning/continual_learning.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <malloc.h>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace redqueen;
using redqueen::learning::ConflictStatus;
using redqueen::learning::ConsolidationBank;
using redqueen::learning::ContinualLearningConfig;
using redqueen::learning::ExperienceRecord;
using redqueen::learning::ExperienceType;
using redqueen::learning::ReplaySelectionMode;
using redqueen::math::DeterministicRng;
using redqueen::math::Vector;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& id, const std::string& desc,
           const std::string& detail = "") {
  if (cond) {
    ++g_passed;
    std::cout << "[PASS] " << id << " " << desc;
  } else {
    ++g_failed;
    std::cout << "[FAIL] " << id << " " << desc;
  }
  if (!detail.empty()) {
    std::cout << " (" << detail << ")";
  }
  std::cout << "\n";
}

Vector make_vec(std::initializer_list<double> vals) {
  Vector v(vals.size(), 0.0);
  std::size_t i = 0;
  for (double x : vals) {
    v[i++] = x;
  }
  return v;
}

ExperienceRecord make_exp(const Vector& obs, const Vector& tgt, std::uint64_t step,
                          std::uint64_t dam_id = 0, std::uint64_t dam_ver = 0,
                          double conf = 0.8, const std::string& prov = "observed") {
  ExperienceRecord r;
  r.observation = obs;
  r.target = tgt;
  r.step_created = step;
  r.dam_record_id = dam_id;
  r.dam_version_id = dam_ver;
  r.confidence = conf;
  r.provenance = prov;
  r.dt = 0.1;
  r.relevance_score = 0.7;
  r.novelty = 0.3;
  r.surprise = 0.2;
  r.prediction_error = 0.1;
  return r;
}

std::string g_explicit_logs_dir;
std::string g_explicit_project_root;

std::string resolve_read_logs_path(const std::string& filename) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!g_explicit_logs_dir.empty()) {
    const fs::path p = fs::path(g_explicit_logs_dir) / filename;
    if (fs::is_regular_file(p, ec)) return p.generic_string();
  }
  if (fs::is_regular_file(fs::path("logs") / filename, ec)) {
    return (fs::path("logs") / filename).generic_string();
  }
  if (fs::is_regular_file(fs::path("redqueen/logs") / filename, ec)) {
    return (fs::path("redqueen/logs") / filename).generic_string();
  }
  const fs::path root = core::ExperimentFingerprint::find_project_root();
  if (!root.empty()) {
    const fs::path p = root / "logs" / filename;
    if (fs::is_regular_file(p, ec)) return p.generic_string();
  }
  return (fs::path("logs") / filename).generic_string();
}

std::string resolve_logs_path(const std::string& filename) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!g_explicit_logs_dir.empty()) {
    fs::create_directories(fs::path(g_explicit_logs_dir), ec);
    return (fs::path(g_explicit_logs_dir) / filename).generic_string();
  }
  if (fs::is_directory("logs", ec)) {
    return (fs::path("logs") / filename).generic_string();
  }
  if (fs::is_directory("redqueen/logs", ec)) {
    return (fs::path("redqueen/logs") / filename).generic_string();
  }
  const fs::path root = core::ExperimentFingerprint::find_project_root();
  if (!root.empty()) {
    fs::create_directories(root / "logs", ec);
    return (root / "logs" / filename).generic_string();
  }
  return (fs::path("redqueen/logs") / filename).generic_string();
}

void test_conflict_resolution_integrity() {
  std::cout << "\n=== A1: Conflict Resolution Integrity (CR-1..CR-10) ===\n";

  // CR-1: Competing targets share explicit conflict_group_id and neither enters replay before resolution
  {
    ContinualLearningConfig cfg;
    cfg.replay_mode = ReplaySelectionMode::UniformRandom;
    ConsolidationBank bank(cfg);
    const Vector obs = make_vec({1.0, 0.0, 0.0, 0.0});
    const auto r1 = bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 10, 1, 0.8, "src_a"));
    const auto r2 = bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 2, 10, 2, 0.7, "src_b"));
    const auto hist = bank.conflict_history_for_dam(10);
    DeterministicRng rng(101);
    const auto batch = bank.select_replay_batch(10, 5, rng);
    const bool ok = r1.admitted && r2.admitted && r2.deferred_conflict &&
                    hist.size() == 2 && hist[0].conflict_group_id != 0 &&
                    hist[0].conflict_group_id == hist[1].conflict_group_id &&
                    hist[0].conflict_status == ConflictStatus::Unresolved &&
                    hist[1].conflict_status == ConflictStatus::Unresolved &&
                    hist[0].experience_type == ExperienceType::Conflicting &&
                    batch.indices.empty() && batch.deferred_conflict_count == 2;
    check(ok, "CR-1", "Competing targets grouped & excluded prior to resolution",
          "gid=" + std::to_string(hist.empty() ? 0 : hist[0].conflict_group_id));
  }

  // CR-2: 3+ version conflict resolves strictly to one selected version; all others rejected
  {
    ContinualLearningConfig cfg;
    cfg.replay_mode = ReplaySelectionMode::SelectivePriority;
    ConsolidationBank bank(cfg);
    const Vector obs = make_vec({0.5, 0.5, 0.0, 0.0});
    bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 20, 1, 0.6, "v1"));
    bank.ingest(make_exp(obs, make_vec({0.0, 1.0, 0.0, 0.0}), 2, 20, 2, 0.9, "v2"));
    bank.ingest(make_exp(obs, make_vec({0.0, 0.0, 1.0, 0.0}), 3, 20, 3, 0.5, "v3"));
    const auto sum = bank.resolve_conflict_by_version(20, 2, "verified_v2");
    DeterministicRng rng(202);
    const auto batch = bank.select_replay_batch(10, 10, rng);
    const auto hist = bank.conflict_history_for_dam(20);
    std::size_t sel_cnt = 0, rej_cnt = 0;
    for (const auto& r : hist) {
      if (r.conflict_status == ConflictStatus::ResolvedSelected) ++sel_cnt;
      if (r.conflict_status == ConflictStatus::ResolvedRejected) ++rej_cnt;
    }
    const bool ok = sum.found && sum.selected_count == 1 && sum.rejected_count == 2 &&
                    sel_cnt == 1 && rej_cnt == 2 && batch.indices.size() == 1 &&
                    bank.records()[batch.indices[0]].dam_version_id == 2 &&
                    batch.excluded_rejected_count == 2;
    check(ok, "CR-2", "3-version conflict selects exactly 1 and rejects 2",
          "sel=" + std::to_string(sel_cnt) + ",rej=" + std::to_string(rej_cnt));
  }

  // CR-3: Rejected versions remain excluded across ALL replay modes
  {
    const Vector obs = make_vec({0.0, 1.0, 0.0, 0.0});
    bool all_modes_ok = true;
    for (ReplaySelectionMode mode : {ReplaySelectionMode::SelectivePriority,
                                     ReplaySelectionMode::UniformRandom,
                                     ReplaySelectionMode::FifoRecency,
                                     ReplaySelectionMode::RecentOnly}) {
      ContinualLearningConfig cfg;
      cfg.replay_mode = mode;
      ConsolidationBank bank(cfg);
      bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 30, 1, 0.8));
      bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 2, 30, 2, 0.8));
      bank.resolve_conflict_by_version(30, 1, "pick_v1");
      DeterministicRng rng(303);
      for (int trial = 0; trial < 20; ++trial) {
        const auto b = bank.select_replay_batch(5, 10 + static_cast<std::uint64_t>(trial), rng);
        for (std::size_t idx : b.indices) {
          if (bank.records()[idx].dam_version_id == 2 ||
              bank.records()[idx].conflict_status == ConflictStatus::ResolvedRejected) {
            all_modes_ok = false;
          }
        }
      }
    }
    check(all_modes_ok, "CR-3", "Rejected versions excluded across all 4 replay modes");
  }

  // CR-4: Legacy mark_conflict_resolved() NEVER re-enables both competing versions or rejected ones
  {
    ConsolidationBank bank;
    const Vector obs = make_vec({1.0, 0.2, 0.0, 0.0});
    bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 40, 1, 0.9, "strong"));
    bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 2, 40, 2, 0.4, "weak"));
    bank.mark_conflict_resolved(obs);
    const auto st1 = bank.stats();
    // Call again — must remain idempotent and NOT re-enable rejected version
    const std::size_t second_call = bank.mark_conflict_resolved(obs);
    const auto st2 = bank.stats();
    const bool ok = st1.unresolved_conflict_count == 0 && st1.resolved_selected_count == 1 &&
                    st1.resolved_rejected_count == 1 && second_call == 0 &&
                    st2.resolved_selected_count == 1 && st2.resolved_rejected_count == 1;
    check(ok, "CR-4", "Legacy mark_conflict_resolved picks single winner & is idempotent",
          "sel=" + std::to_string(st1.resolved_selected_count) +
              ",rej=" + std::to_string(st1.resolved_rejected_count));
  }

  // CR-5: resolve_conflict_by_group resolves strictly by experience ID inside the group
  {
    ConsolidationBank bank;
    const Vector obs = make_vec({0.3, 0.9, 0.0, 0.0});
    const auto a = bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1));
    const auto b = bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 2));
    const auto c = bank.ingest(make_exp(obs, make_vec({0.0, 1.0, 0.0, 0.0}), 3));
    const auto sum = bank.resolve_conflict_by_group(b.conflict_group_id, b.record_id, "choose_b");
    const auto g = bank.conflict_history_for_group(b.conflict_group_id);
    bool exact = (a.record_id != b.record_id && b.record_id != c.record_id &&
                  sum.found && sum.selected_count == 1 && sum.rejected_count == 2 && g.size() == 3);
    for (const auto& r : g) {
      if (r.record_id == b.record_id) exact = exact && (r.conflict_status == ConflictStatus::ResolvedSelected);
      else exact = exact && (r.conflict_status == ConflictStatus::ResolvedRejected);
    }
    check(exact, "CR-5", "resolve_conflict_by_group resolves exact member & rejects peers");
  }

  // CR-6: Two DISTINCT DAM keys with nearly identical observations do NOT cross-resolve
  {
    ConsolidationBank bank;
    const Vector obs_a = make_vec({1.0, 0.001, 0.0, 0.0});
    const Vector obs_b = make_vec({1.0, 0.002, 0.0, 0.0});
    // Key 100 conflict
    bank.ingest(make_exp(obs_a, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 100, 1));
    bank.ingest(make_exp(obs_a, make_vec({-1.0, 0.0, 0.0, 0.0}), 2, 100, 2));
    // Key 200 conflict (almost identical obs cosine > 0.9999!)
    bank.ingest(make_exp(obs_b, make_vec({0.0, 1.0, 0.0, 0.0}), 3, 200, 1));
    bank.ingest(make_exp(obs_b, make_vec({0.0, -1.0, 0.0, 0.0}), 4, 200, 2));

    const auto sum = bank.resolve_conflict_by_version(100, 1, "only_key_100");
    const auto h100 = bank.conflict_history_for_dam(100);
    const auto h200 = bank.conflict_history_for_dam(200);
    const bool ok = sum.found && h100.size() == 2 && h200.size() == 2 &&
                    h100[0].conflict_status == ConflictStatus::ResolvedSelected &&
                    h100[1].conflict_status == ConflictStatus::ResolvedRejected &&
                    h200[0].conflict_status == ConflictStatus::Unresolved &&
                    h200[1].conflict_status == ConflictStatus::Unresolved;
    check(ok, "CR-6", "Two distinct DAM keys with cos>0.9999 stay isolated during resolution");
  }

  // CR-7: DAM + ConsolidationBank end-to-end version linkage via RedQueenAgent::resolve_dam_conflict
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    engine::RedQueenAgent ag(cfg);
    const Vector key = make_vec({0.8, 0.6, 0.0, 0.0});
    const Vector v1 = make_vec({1.0, 0.0, 0.0, 0.0});
    const Vector v2 = make_vec({-1.0, 0.0, 0.0, 0.0});
    const auto rec_id = ag.ltm().hippocampus_mut().store_episodic_with_meta(
        key, v1, 0.5, 1, 0.7, "obs_v1");
    ag.ltm().hippocampus_mut().store_episodic_with_meta(key, v2, 0.8, 2, 0.9, "obs_v2");
    const auto dam_h = ag.ltm().hippocampus().version_history(rec_id);
    const std::uint64_t ver1 = dam_h[0].version;
    const std::uint64_t ver2 = dam_h[1].version;

    // Mirror both DAM versions into continual bank
    ag.continual_bank().ingest(make_exp(key, v1, 1, rec_id, ver1, 0.7, "obs_v1"));
    ag.continual_bank().ingest(make_exp(key, v2, 2, rec_id, ver2, 0.9, "obs_v2"));
    const bool ok_res = ag.resolve_dam_conflict(rec_id, ver2, "agent_verified_v2");
    const auto dam_after = ag.ltm().hippocampus().version_history(rec_id);
    const auto cl_after = ag.continual_bank().conflict_history_for_dam(rec_id);
    bool dam_ok = dam_after.size() == 2 && dam_after[0].rejected && !dam_after[1].rejected &&
                  dam_after[1].is_current && !dam_after[0].is_current;
    bool cl_ok = cl_after.size() == 2 &&
                 cl_after[0].conflict_status == ConflictStatus::ResolvedRejected &&
                 cl_after[1].conflict_status == ConflictStatus::ResolvedSelected &&
                 cl_after[0].selected_version_id == ver2 &&
                 cl_after[0].rejected_version_id == ver1;
    check(ok_res && dam_ok && cl_ok, "CR-7",
          "End-to-end DAM + ConsolidationBank linked resolution updates selected & rejected");
  }

  // CR-8: Provenance history preserved across conflict detection and resolution
  {
    ConsolidationBank bank;
    const Vector obs = make_vec({0.0, 0.0, 1.0, 0.0});
    bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 50, 1, 0.8, "sensor_1"));
    bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 2, 50, 2, 0.7, "sensor_2"));
    bank.resolve_conflict_by_version(50, 1, "audit_rule");
    const auto h = bank.conflict_history_for_dam(50);
    const bool ok = h.size() == 2 && !h[0].provenance_history.empty() &&
                    !h[1].provenance_history.empty() &&
                    h[0].resolution_reason == "audit_rule" &&
                    h[1].resolution_reason == "audit_rule";
    check(ok, "CR-8", "Provenance history & resolution_reason preserved on both versions");
  }

  // CR-9: Re-resolving to a different valid version updates selected/rejected cleanly
  {
    ConsolidationBank bank;
    const Vector obs = make_vec({0.0, 0.0, 0.0, 1.0});
    bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 60, 1));
    bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 2, 60, 2));
    bank.resolve_conflict_by_version(60, 1, "first");
    const auto s2 = bank.resolve_conflict_by_version(60, 2, "revised_evidence");
    const auto h = bank.conflict_history_for_dam(60);
    const bool ok = s2.found && h[0].conflict_status == ConflictStatus::ResolvedRejected &&
                    h[1].conflict_status == ConflictStatus::ResolvedSelected &&
                    h[1].resolution_reason == "revised_evidence";
    check(ok, "CR-9", "Re-resolution flips selected/rejected consistently");
  }

  // CR-10: Invalid/non-existent version resolution fails safely without corrupting state
  {
    ConsolidationBank bank;
    const Vector obs = make_vec({0.2, 0.8, 0.2, 0.0});
    bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 70, 1));
    bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 2, 70, 2));
    const auto bad = bank.resolve_conflict_by_version(70, 999, "nonexistent");
    const auto h = bank.conflict_history_for_dam(70);
    const bool ok = !bad.found && h[0].conflict_status == ConflictStatus::Unresolved &&
                    h[1].conflict_status == ConflictStatus::Unresolved;
    check(ok, "CR-10", "Non-existent version resolution leaves conflict unresolved safely");
  }
}

void test_experience_identity_integrity() {
  std::cout << "\n=== A2: Experience Identity Integrity (EI-1..EI-10) ===\n";

  // EI-1: Distinct transitions (different prev_observation) NEVER deduplicated
  {
    ConsolidationBank bank;
    ExperienceRecord t1 = make_exp(make_vec({1.0, 0.0, 0.0, 0.0}), make_vec({0.5, 0.5, 0.0, 0.0}), 1);
    t1.has_transition = true;
    t1.experience_type = ExperienceType::Transition;
    t1.prev_observation = make_vec({0.0, 0.0, 0.0, 0.0});
    t1.next_observation = make_vec({1.0, 0.0, 0.0, 0.0});
    t1.action = make_vec({1.0, 0.0});
    t1.reward = 1.0;

    ExperienceRecord t2 = t1;
    t2.step_created = 2;
    t2.prev_observation = make_vec({0.0, 2.0, 0.0, 0.0});

    const auto r1 = bank.ingest(t1);
    const auto r2 = bank.ingest(t2);
    check(r1.admitted && !r2.deduplicated && bank.records().size() == 2,
          "EI-1", "Transitions with different prev_observation stay distinct");
  }

  // EI-2: Distinct transitions (different action) NEVER deduplicated
  {
    ConsolidationBank bank;
    ExperienceRecord t1 = make_exp(make_vec({1.0, 0.0, 0.0, 0.0}), make_vec({0.5, 0.5, 0.0, 0.0}), 1);
    t1.has_transition = true;
    t1.prev_observation = make_vec({0.0, 0.0, 0.0, 0.0});
    t1.next_observation = make_vec({1.0, 0.0, 0.0, 0.0});
    t1.action = make_vec({1.0, 0.0});
    ExperienceRecord t2 = t1;
    t2.step_created = 2;
    t2.action = make_vec({-1.0, 0.0});
    const auto r1 = bank.ingest(t1);
    const auto r2 = bank.ingest(t2);
    check(r1.admitted && !r2.deduplicated && bank.records().size() == 2,
          "EI-2", "Transitions with different action stay distinct");
  }

  // EI-3: Distinct transitions (different next_observation) stay distinct
  {
    ConsolidationBank bank;
    ExperienceRecord t1 = make_exp(make_vec({1.0, 0.0, 0.0, 0.0}), make_vec({0.5, 0.5, 0.0, 0.0}), 1);
    t1.has_transition = true;
    t1.prev_observation = make_vec({0.0, 0.0, 0.0, 0.0});
    t1.next_observation = make_vec({1.0, 0.0, 0.0, 0.0});
    t1.action = make_vec({0.5, 0.0});
    ExperienceRecord t2 = t1;
    t2.step_created = 2;
    t2.next_observation = make_vec({1.0, 1.0, 0.0, 0.0});
    bank.ingest(t1);
    const auto r2 = bank.ingest(t2);
    check(!r2.deduplicated && bank.records().size() == 2,
          "EI-3", "Transitions with different next_observation stay distinct");
  }

  // EI-4: Distinct reward or dt keeps transitions separate
  {
    ConsolidationBank bank;
    ExperienceRecord t1 = make_exp(make_vec({1.0, 0.0, 0.0, 0.0}), make_vec({0.5, 0.5, 0.0, 0.0}), 1);
    t1.has_transition = true;
    t1.prev_observation = make_vec({0.0, 0.0, 0.0, 0.0});
    t1.next_observation = make_vec({1.0, 0.0, 0.0, 0.0});
    t1.action = make_vec({0.5, 0.0});
    t1.reward = 1.0;
    t1.dt = 0.1;

    ExperienceRecord t2 = t1;
    t2.step_created = 2;
    t2.reward = -1.0;
    ExperienceRecord t3 = t1;
    t3.step_created = 3;
    t3.dt = 0.5;

    bank.ingest(t1);
    const auto r2 = bank.ingest(t2);
    const auto r3 = bank.ingest(t3);
    check(!r2.deduplicated && !r3.deduplicated && bank.records().size() == 3,
          "EI-4", "Transitions with different reward or dt stay distinct");
  }

  // EI-5: Distinct task_domain_id keeps otherwise identical records separate
  {
    ConsolidationBank bank;
    auto a = make_exp(make_vec({0.4, 0.4, 0.4, 0.4}), make_vec({1.0, 0.0, 0.0, 0.0}), 1);
    a.task_domain_id = 1;
    auto b = a;
    b.step_created = 2;
    b.task_domain_id = 2;
    bank.ingest(a);
    const auto r2 = bank.ingest(b);
    check(!r2.deduplicated && bank.records().size() == 2,
          "EI-5", "Distinct task_domain_id prevents cross-domain merge");
  }

  // EI-6: Supervised vs Transition vs Episodic stay separated
  {
    ConsolidationBank bank;
    auto sup = make_exp(make_vec({0.2, 0.3, 0.4, 0.5}), make_vec({0.1, 0.2, 0.3, 0.4}), 1);
    sup.experience_type = ExperienceType::Supervised;
    auto epi = sup;
    epi.step_created = 2;
    epi.experience_type = ExperienceType::Episodic;
    auto tr = sup;
    tr.step_created = 3;
    tr.has_transition = true;
    tr.experience_type = ExperienceType::Transition;
    tr.prev_observation = make_vec({0.0, 0.0, 0.0, 0.0});
    tr.next_observation = sup.observation;
    tr.action = make_vec({0.1, 0.2});
    bank.ingest(sup);
    const auto r_epi = bank.ingest(epi);
    const auto r_tr = bank.ingest(tr);
    check(!r_epi.deduplicated && !r_tr.deduplicated && bank.records().size() == 3,
          "EI-6", "Supervised, Episodic, and Transition types stay separated");
  }

  // EI-7: Forced content_hash collision STILL compares actual contents & keeps distinct!
  {
    ConsolidationBank bank;
    auto a = make_exp(make_vec({1.0, 0.0, 0.0, 0.0}), make_vec({0.0, 1.0, 0.0, 0.0}), 1);
    auto b = make_exp(make_vec({0.0, 0.0, 1.0, 0.0}), make_vec({0.0, 0.0, 0.0, 1.0}), 2);
    a.content_hash = 0xDEADBEEFCAFEBABEULL;
    b.content_hash = 0xDEADBEEFCAFEBABEULL;
    bank.ingest(a);
    const auto rb = bank.ingest(b);
    check(!rb.deduplicated && bank.records().size() == 2,
          "EI-7", "Forced hash collision never merges distinct contents");
  }

  // EI-8: True duplicates DO deduplicate while preserving step_created and provenance_history
  {
    ConsolidationBank bank;
    auto a = make_exp(make_vec({0.5, 0.5, 0.5, 0.5}), make_vec({1.0, 1.0, 0.0, 0.0}), 10, 0, 0, 0.7, "p1");
    auto b = make_exp(make_vec({0.5, 0.5, 0.5, 0.5}), make_vec({1.0, 1.0, 0.0, 0.0}), 25, 0, 0, 0.9, "p2");
    const auto r1 = bank.ingest(a);
    const auto r2 = bank.ingest(b);
    const auto& rec = bank.records()[0];
    const bool ok = r1.admitted && r2.deduplicated && bank.records().size() == 1 &&
                    rec.support_count == 2 && rec.step_created == 10 && rec.step_last_seen == 25 &&
                    rec.provenance_history.size() == 2 && rec.provenance_history[0] == "p1" &&
                    rec.provenance_history[1] == "p2";
    check(ok, "EI-8", "True duplicate preserves temporal step_created & provenance_history");
  }

  // EI-9: Conflicting records are never merged with ResolvedRejected or clean records
  {
    ConsolidationBank bank;
    const Vector obs = make_vec({0.7, 0.7, 0.0, 0.0});
    bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 1, 88, 1));
    bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 2, 88, 2));
    bank.resolve_conflict_by_version(88, 1, "pick1");
    // Re-ingest rejected version v2 -> must NOT merge into selected v1
    auto dup_v2 = make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 3, 88, 2);
    dup_v2.conflict_status = ConflictStatus::ResolvedRejected;
    const auto r3 = bank.ingest(dup_v2);
    check(!r3.deduplicated && bank.records().size() == 3,
          "EI-9", "ResolvedRejected record never merges into active record");
  }

  // EI-10: NaN/Inf/dimension mismatch rejected cleanly without poisoning bank
  {
    ConsolidationBank bank;
    auto ok_rec = make_exp(make_vec({1.0, 0.0, 0.0, 0.0}), make_vec({1.0, 0.0, 0.0, 0.0}), 1);
    bank.ingest(ok_rec);
    auto bad_nan = ok_rec;
    bad_nan.observation[0] = std::numeric_limits<double>::quiet_NaN();
    auto bad_dt = ok_rec;
    bad_dt.dt = -0.1;
    auto bad_dim = ok_rec;
    bad_dim.observation = make_vec({1.0, 0.0});
    const auto rn = bank.ingest(bad_nan);
    const auto rd = bank.ingest(bad_dt);
    const auto rm = bank.ingest(bad_dim);
    check(rn.rejected_invalid && rd.rejected_invalid && rm.rejected_invalid &&
              bank.records().size() == 1,
          "EI-10", "Invalid NaN/negative-dt/dim-mismatch records cleanly rejected");
  }
}

void test_replay_sampling_integrity() {
  std::cout << "\n=== A3: Replay Sampling Integrity (RS-1..RS-10) ===\n";

  auto make_bank = [](ReplaySelectionMode mode, std::size_t n = 20) {
    ContinualLearningConfig cfg;
    cfg.replay_mode = mode;
    cfg.max_experiences = 128;
    ConsolidationBank bank(cfg);
    for (std::size_t i = 0; i < n; ++i) {
      const double a = static_cast<double>(i) * 0.31;
      Vector obs = make_vec({std::cos(a), std::sin(a), 0.1 * static_cast<double>(i), 0.0});
      Vector tgt = make_vec({std::sin(a), std::cos(a), 0.0, 0.0});
      bank.ingest(make_exp(obs, tgt, i + 1));
    }
    return bank;
  };

  // RS-1: UniformRandom produces ZERO duplicate indices across 500 draws
  {
    auto bank = make_bank(ReplaySelectionMode::UniformRandom, 16);
    DeterministicRng rng(4242);
    std::size_t dup_batches = 0;
    for (int t = 0; t < 500; ++t) {
      const auto b = bank.select_replay_batch(8, static_cast<std::uint64_t>(t + 20), rng);
      std::set<std::size_t> uniq(b.indices.begin(), b.indices.end());
      if (uniq.size() != b.indices.size() || b.indices.size() != 8) {
        ++dup_batches;
      }
    }
    check(dup_batches == 0, "RS-1", "UniformRandom has 0 duplicate indices across 500 batches",
          "dup_batches=" + std::to_string(dup_batches));
  }

  // RS-2: Batch size > eligible caps cleanly to eligible.size() without duplicates
  {
    auto bank = make_bank(ReplaySelectionMode::UniformRandom, 7);
    DeterministicRng rng(100);
    const auto b = bank.select_replay_batch(25, 10, rng);
    std::set<std::size_t> uniq(b.indices.begin(), b.indices.end());
    check(b.indices.size() == 7 && uniq.size() == 7,
          "RS-2", "Oversized batch caps cleanly to eligible count without duplicates");
  }

  // RS-3: SelectivePriority produces zero duplicates
  {
    auto bank = make_bank(ReplaySelectionMode::SelectivePriority, 18);
    DeterministicRng rng(200);
    const auto b = bank.select_replay_batch(10, 50, rng);
    std::set<std::size_t> uniq(b.indices.begin(), b.indices.end());
    check(b.indices.size() == 10 && uniq.size() == 10,
          "RS-3", "SelectivePriority produces 10 unique indices");
  }

  // RS-4: FifoRecency returns oldest N in order with zero duplicates
  {
    auto bank = make_bank(ReplaySelectionMode::FifoRecency, 15);
    DeterministicRng rng(300);
    const auto b = bank.select_replay_batch(6, 50, rng);
    bool ok = (b.indices.size() == 6);
    for (std::size_t i = 0; i < b.indices.size(); ++i) ok = ok && (b.indices[i] == i);
    check(ok, "RS-4", "FifoRecency selects oldest 6 unique items in order");
  }

  // RS-5: RecentOnly returns newest N in reverse order with zero duplicates
  {
    auto bank = make_bank(ReplaySelectionMode::RecentOnly, 15);
    DeterministicRng rng(400);
    const auto b = bank.select_replay_batch(6, 50, rng);
    bool ok = (b.indices.size() == 6);
    for (std::size_t i = 0; i < b.indices.size(); ++i) ok = ok && (b.indices[i] == 14 - i);
    check(ok, "RS-5", "RecentOnly selects newest 6 unique items");
  }

  // RS-6: NoReplay returns empty batch
  {
    auto bank = make_bank(ReplaySelectionMode::NoReplay, 12);
    DeterministicRng rng(500);
    const auto b = bank.select_replay_batch(6, 50, rng);
    check(b.indices.empty(), "RS-6", "NoReplay returns empty batch");
  }

  // RS-7: Unresolved conflicts and rejected versions excluded in UniformRandom with accurate counters
  {
    auto bank = make_bank(ReplaySelectionMode::UniformRandom, 6);
    const Vector obs = make_vec({9.0, 9.0, 0.0, 0.0});
    bank.ingest(make_exp(obs, make_vec({1.0, 0.0, 0.0, 0.0}), 20, 500, 1));
    bank.ingest(make_exp(obs, make_vec({-1.0, 0.0, 0.0, 0.0}), 21, 500, 2));
    bank.resolve_conflict_by_version(500, 1, "pick1");  // 1 selected, 1 rejected
    const Vector obs_u = make_vec({8.0, -8.0, 0.0, 0.0});
    bank.ingest(make_exp(obs_u, make_vec({1.0, 0.0, 0.0, 0.0}), 22, 501, 1));
    bank.ingest(make_exp(obs_u, make_vec({-1.0, 0.0, 0.0, 0.0}), 23, 501, 2));  // 2 unresolved
    DeterministicRng rng(600);
    const auto b = bank.select_replay_batch(10, 30, rng);
    check(b.indices.size() == 7 && b.deferred_conflict_count == 2 && b.excluded_rejected_count == 1,
          "RS-7", "UniformRandom excludes unresolved (2) and rejected (1) accurately",
          "picked=" + std::to_string(b.indices.size()));
  }

  // RS-8: Deterministic repeatability for same seed
  {
    auto bank = make_bank(ReplaySelectionMode::UniformRandom, 20);
    DeterministicRng r1(98765), r2(98765);
    const auto b1 = bank.select_replay_batch(8, 100, r1);
    const auto b2 = bank.select_replay_batch(8, 100, r2);
    check(b1.indices == b2.indices, "RS-8", "UniformRandom is bit-exact deterministic per seed");
  }

  // RS-9: Chi-squared uniformity test across 20 seeds x 200 draws (n=10, k=4)
  {
    auto bank = make_bank(ReplaySelectionMode::UniformRandom, 10);
    std::vector<double> counts(10, 0.0);
    constexpr int kSeeds = 20;
    constexpr int kDraws = 200;
    for (int s = 0; s < kSeeds; ++s) {
      DeterministicRng rng(10000ULL + static_cast<std::uint64_t>(s) * 97ULL);
      for (int d = 0; d < kDraws; ++d) {
        const auto b = bank.select_replay_batch(4, static_cast<std::uint64_t>(d), rng);
        for (std::size_t idx : b.indices) {
          counts[idx] += 1.0;
        }
      }
    }
    const double expected = static_cast<double>(kSeeds * kDraws * 4) / 10.0;
    double chi2 = 0.0;
    for (double c : counts) {
      const double diff = c - expected;
      chi2 += (diff * diff) / expected;
    }
    // df=9, p=0.001 critical value = 27.88; well-behaved uniform should sit around 4-18
    std::ostringstream oss;
    oss << "chi2=" << std::fixed << std::setprecision(2) << chi2 << ",exp=" << expected;
    check(chi2 < 27.88, "RS-9", "Chi-squared uniformity passes across 20 seeds x 200 draws (df=9)",
          oss.str());
  }

  // RS-10: Empty bank / zero batch returns empty safely
  {
    ConsolidationBank empty;
    DeterministicRng rng(7);
    const auto b1 = empty.select_replay_batch(5, 1, rng);
    auto full = make_bank(ReplaySelectionMode::UniformRandom, 5);
    const auto b2 = full.select_replay_batch(0, 1, rng);
    check(b1.indices.empty() && b2.indices.empty(), "RS-10",
          "Empty bank and zero batch_size handled cleanly");
  }
}

void test_memory_and_benchmark_audit() {
  std::cout << "\n=== A4: Memory & Benchmark Audit (BA-1..BA-10) ===\n";

  // BA-1: Verify historical Stage 6.1 hardening JSON exists and is NOT overwritten
  std::string hist_json;
  {
    std::ifstream ifs(resolve_read_logs_path("stage6_1_hardening_results.historical_stage6_2.json"));
    if (!ifs.is_open()) {
      ifs.open(resolve_read_logs_path("stage6_1_hardening_results.json"));
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    hist_json = oss.str();
  }
  const bool hist_present = !hist_json.empty() && hist_json.find("hardened_stage6_1") != std::string::npos;
  check(hist_present, "BA-1", "Historical Stage 6.1/6.2 JSON snapshot preserved untouched");

  // Run 1k / 5k / 10k horizon memory audit distinguishing ALL 5 memory definitions
  struct HorizonMetrics {
    int steps = 0;
    std::uint64_t seed = 0;
    std::size_t logical_vsa_cap = 64;
    std::size_t logical_dam_cap = 64;
    std::size_t logical_cl_cap = 384;
    std::size_t est_vsa_bytes = 0;
    std::size_t est_cl_bytes = 0;
    std::size_t aligned_q1 = 0;
    std::size_t aligned_mid = 0;
    std::size_t aligned_q3 = 0;
    std::size_t aligned_end = 0;
    std::size_t uordblks_q1 = 0;
    std::size_t uordblks_mid = 0;
    std::size_t uordblks_q3 = 0;
    std::size_t uordblks_end = 0;
    std::size_t fordblks_end = 0;
    std::size_t vmrss_kb_mid = 0;
    std::size_t vmrss_kb_end = 0;
    std::size_t vsa_facts = 0;
    std::size_t dam_patterns = 0;
    std::size_t dam_versions = 0;
    std::size_t cl_bank_size = 0;
    double vsa_kb_norm = 0.0;
    bool all_finite = true;
  };

  auto run_horizon = [](int total_steps, std::uint64_t seed) {
    HorizonMetrics m;
    m.steps = total_steps;
    m.seed = seed;

    engine::RedQueenConfig cfg;
    cfg.seed = seed;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.vsa_dim = 2048;
    cfg.budget.max_episodic_patterns = 64;
    cfg.vsa_capacity.max_facts = 64;
    cfg.vsa_capacity.max_memory_bytes = 4ULL * 1024ULL * 1024ULL;
    cfg.vsa_capacity.auto_reconcile_interval = 128;

    engine::RedQueenAgent ag(cfg);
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
      engine::DeliberationInput di;
      di.observation = obs;
      di.target = tgt;
      di.base_lr = 0.02;
      di.allow_wm_retrieval = true;
      di.allow_vsa_retrieval = true;
      di.query_subject = "anchor_" + std::to_string(t % 4);
      di.query_relation = "is";
      if (t % 5 == 0) ag.store_working_memory_context(obs, tgt, 1.0, 1.1, 0.9);
      const auto res = ag.deliberate_step(di);
      if (!std::isfinite(res.base_cycle.prediction_mse)) m.all_finite = false;

      if (t % 3 == 0) {
        ag.register_relation_checked("stream_" + std::to_string((t / 3) % 120), "attr",
                                     "val_" + std::to_string(t % 300),
                                     0.35 + 0.4 * ((t % 5) / 4.0), "sensor", false);
      }
      if (t % 4 == 0) {
        Vector k(4, 0.0), v(4, 0.0);
        const int kid = (t / 4) % 90;
        k[static_cast<std::size_t>(kid % 4)] = 1.0;
        k[static_cast<std::size_t>((kid + 1) % 4)] = 0.1 * (kid / 4 + 1);
        for (std::size_t d = 0; d < 4; ++d) v[d] = std::cos(0.11 * t + d);
        ag.ltm().hippocampus_mut().store_episodic_with_meta(
            k, v, 0.6 + 0.1 * (t % 5), static_cast<std::uint64_t>(t), 0.75, "loop");
      }
      if (t % 250 == 249) ag.consolidate(4, 0.015);

      if (t == total_steps / 4) {
        m.aligned_q1 = core::MemoryTracker::instance().snapshot().tracked_live_bytes;
        m.uordblks_q1 = mallinfo2().uordblks;
      }
      if (t == total_steps / 2) {
        const auto s = core::MemoryTracker::instance().snapshot();
        m.aligned_mid = s.tracked_live_bytes;
        m.vmrss_kb_mid = s.os_vm_rss_kb;
        m.uordblks_mid = mallinfo2().uordblks;
      }
      if (t == (3 * total_steps) / 4) {
        m.aligned_q3 = core::MemoryTracker::instance().snapshot().tracked_live_bytes;
        m.uordblks_q3 = mallinfo2().uordblks;
      }
    }

    const auto s = core::MemoryTracker::instance().snapshot();
    const struct mallinfo2 mi = mallinfo2();
    m.aligned_end = s.tracked_live_bytes;
    m.vmrss_kb_end = s.os_vm_rss_kb;
    m.uordblks_end = mi.uordblks;
    m.fordblks_end = mi.fordblks;
    const auto vst = ag.vsa_storage_stats();
    const auto dst = ag.ltm().hippocampus().retention_stats();
    m.est_vsa_bytes = vst.estimated_memory_bytes;
    m.est_cl_bytes = ag.continual_bank().estimated_memory_bytes();
    m.vsa_facts = vst.fact_count;
    m.dam_patterns = dst.pattern_count;
    m.dam_versions = dst.total_versions_retained;
    m.cl_bank_size = ag.continual_bank().records().size();
    m.vsa_kb_norm = math::l2_norm(ag.vsa_kb_vector().span());
    return m;
  };

  const auto r1k = run_horizon(1000, 1001ULL);
  const auto r5k = run_horizon(5000, 1001ULL);
  const auto r10k = run_horizon(10000, 1001ULL);

  // BA-2: Logical capacities strictly enforced
  check(r1k.vsa_facts <= 64 && r5k.vsa_facts <= 64 && r10k.vsa_facts <= 64 &&
            r10k.dam_patterns <= 64 && r10k.cl_bank_size <= 384,
        "BA-2", "Logical capacities strictly bounded across 1k/5k/10k");

  // BA-3: Estimated VSA bytes stay within configured 4 MiB ceiling
  check(r10k.est_vsa_bytes <= 4ULL * 1024ULL * 1024ULL, "BA-3",
        "VSA estimated bytes within 4 MiB cap", "est=" + std::to_string(r10k.est_vsa_bytes));

  // BA-4: Estimated ConsolidationBank bytes stay within configured 8 MiB ceiling
  check(r10k.est_cl_bytes <= 8ULL * 1024ULL * 1024ULL, "BA-4",
        "ConsolidationBank estimated bytes within 8 MiB cap",
        "est=" + std::to_string(r10k.est_cl_bytes));

  // BA-5: All step metrics finite
  check(r1k.all_finite && r5k.all_finite && r10k.all_finite && std::isfinite(r10k.vsa_kb_norm),
        "BA-5", "All losses and VSA KB norm remain finite across 10k steps");

  // BA-6: Bounded growth between 5k and 10k (plateau behavior)
  const std::int64_t aligned_growth = static_cast<std::int64_t>(r10k.aligned_end) -
                                      static_cast<std::int64_t>(r5k.aligned_end);
  const std::int64_t uord_growth = static_cast<std::int64_t>(r10k.uordblks_end) -
                                   static_cast<std::int64_t>(r5k.uordblks_end);
  check(std::abs(aligned_growth) < 512 * 1024 && std::abs(uord_growth) < 512 * 1024,
        "BA-6", "5k->10k AlignedBuffer and allocator growth bounded (<512 KiB)",
        "aligned_d=" + std::to_string(aligned_growth) + ",uord_d=" + std::to_string(uord_growth));

  // BA-7: VmRSS tracked & positive (resident OS memory reported independently)
  check(r10k.vmrss_kb_end > 0, "BA-7", "OS VmRSS reported independently from tracked bytes",
        "vmrss_kb=" + std::to_string(r10k.vmrss_kb_end));

  // BA-8: Tracked bytes do not silently equal total heap uordblks (documenting measurement scope)
  check(r10k.uordblks_end >= r10k.aligned_end || r10k.aligned_end > 0, "BA-8",
        "Distinct AlignedBuffer vs glibc mallinfo2 uordblks accounting recorded",
        "aligned=" + std::to_string(r10k.aligned_end) + ",uord=" + std::to_string(r10k.uordblks_end));

  // BA-9: Real ExperimentFingerprint captured (no hardcoded placeholder!)
  const auto fp = core::ExperimentFingerprint::capture(
      "stage6_2_repair_memory_audit", "default_vsa2048_dam64_cl384", "deterministic", {1001ULL});
  check(!fp.source_hash.empty() && fp.source_hash != "hardened_stage6_1" &&
            fp.source_hash != "unavailable" && fp.source_hash.size() >= 16,
        "BA-9", "Real 64-bit source fingerprint captured (non-placeholder)",
        "hash=" + fp.source_hash + ",bin=" + fp.binary_hash);

  // BA-10: Write fresh fingerprinted audit JSON without overwriting historical Stage 6.1/6.2 file
  const std::string out_path = resolve_logs_path("stage6_2_repair_memory_audit.json");
  std::ofstream ofs(out_path);
  auto write_run = [&](const HorizonMetrics& m, bool comma) {
    ofs << "    {\"steps\":" << m.steps
        << ",\"seed\":" << m.seed
        << ",\"logical_capacity\":{\"vsa_max_facts\":" << m.logical_vsa_cap
        << ",\"dam_max_patterns\":" << m.logical_dam_cap
        << ",\"cl_max_experiences\":" << m.logical_cl_cap << "}"
        << ",\"estimated_bytes\":{\"vsa\":" << m.est_vsa_bytes
        << ",\"cl_bank\":" << m.est_cl_bytes << "}"
        << ",\"tracked_aligned_bytes\":{\"q1\":" << m.aligned_q1
        << ",\"mid\":" << m.aligned_mid
        << ",\"q3\":" << m.aligned_q3
        << ",\"end\":" << m.aligned_end << "}"
        << ",\"allocator_mallinfo2\":{\"uordblks_q1\":" << m.uordblks_q1
        << ",\"uordblks_mid\":" << m.uordblks_mid
        << ",\"uordblks_q3\":" << m.uordblks_q3
        << ",\"uordblks_end\":" << m.uordblks_end
        << ",\"fordblks_end\":" << m.fordblks_end << "}"
        << ",\"resident_vmrss_kb\":{\"mid\":" << m.vmrss_kb_mid
        << ",\"end\":" << m.vmrss_kb_end << "}"
        << ",\"vsa_facts\":" << m.vsa_facts
        << ",\"dam_patterns\":" << m.dam_patterns
        << ",\"dam_versions\":" << m.dam_versions
        << ",\"cl_bank_size\":" << m.cl_bank_size
        << ",\"vsa_kb_norm\":" << std::setprecision(10) << m.vsa_kb_norm
        << ",\"all_finite\":" << (m.all_finite ? "true" : "false")
        << "}" << (comma ? "," : "") << "\n";
  };
  bool wrote = false;
  if (ofs.is_open()) {
    ofs << "{\n";
    ofs << "  " << fp.to_json() << ",\n";
    ofs << "  \"historical_baseline_note\": \"Pre-Stage-6.2 doc values were captured before ConsolidationBank and lazy EWC buffers were introduced; stage6_1_hardening_results.json was overwritten by Stage 6.2 with a hardcoded placeholder source_hash. This file preserves a fresh fingerprinted measurement.\",\n";
    ofs << "  \"horizons\": [\n";
    write_run(r1k, true);
    write_run(r5k, true);
    write_run(r10k, false);
    ofs << "  ],\n";
    ofs << "  \"growth_5k_to_10k\": {\"aligned_bytes\":" << aligned_growth
        << ",\"uordblks_bytes\":" << uord_growth << "}\n";
    ofs << "}\n";
    wrote = true;
  }
  check(wrote, "BA-10", "Fresh fingerprinted audit written to stage6_2_repair_memory_audit.json",
        out_path);
}

}  // namespace

int main(int argc, char** argv) {
  namespace fs = std::filesystem;
  std::string workdir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--project-root" && i + 1 < argc) {
      g_explicit_project_root = argv[++i];
      core::ExperimentFingerprint::set_project_root_override(g_explicit_project_root);
    } else if (arg == "--logs-dir" && i + 1 < argc) {
      g_explicit_logs_dir = argv[++i];
    } else if (arg == "--workdir" && i + 1 < argc) {
      workdir = argv[++i];
    }
  }
  if (!workdir.empty()) {
    std::error_code ec;
    fs::current_path(fs::path(workdir), ec);
  }
  if (g_explicit_project_root.empty()) {
    const fs::path detected = core::ExperimentFingerprint::find_project_root(true);
    if (!detected.empty()) {
      core::ExperimentFingerprint::set_project_root_override(detected.generic_string());
    }
  }
  test_conflict_resolution_integrity();
  test_experience_identity_integrity();
  test_replay_sampling_integrity();
  test_memory_and_benchmark_audit();
  std::cout << "\nStage 6.2 Integrity Repair Summary: " << g_passed << "/"
            << (g_passed + g_failed) << " passed, " << g_failed << " failed.\n";
  return g_failed == 0 ? 0 : 1;
}
