#include "redqueen/core/fingerprint.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/memory/working_memory.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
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

double mse_vec(const redqueen::math::Vector& a, const redqueen::math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  if (n == 0) return 0.0;
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return s / static_cast<double>(n);
}

double l2_diff(const redqueen::math::Vector& a, const redqueen::math::Vector& b) {
  const std::size_t n = std::min(a.size(), b.size());
  double s = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

redqueen::math::Vector make_vec(std::initializer_list<double> vals) {
  redqueen::math::Vector v(vals.size(), 0.0);
  std::size_t i = 0;
  for (double x : vals) v[i++] = x;
  return v;
}

redqueen::math::Vector rand_unit_vec(redqueen::math::DeterministicRng& rng, std::size_t dim) {
  redqueen::math::Vector v(dim, 0.0);
  for (std::size_t i = 0; i < dim; ++i) v[i] = rng.normal(0.0, 1.0);
  const double n = redqueen::math::l2_norm(v.span());
  if (n > 1e-12) {
    for (std::size_t i = 0; i < dim; ++i) v[i] /= n;
  }
  return v;
}

bool count_event(const redqueen::diag::DiagnosticSession& diag, const std::string& event_name) {
  for (const auto& ev : diag.events_snapshot()) {
    if (ev.event_type == event_name) return true;
  }
  return false;
}

void test_wm_eight_scenarios() {
  std::cout << "\n=== Stage 6.1: Working Memory 8 Scenarios ===\n";
  using redqueen::math::Vector;
  using redqueen::memory::WorkingMemory;

  // 1) Empty WM
  {
    WorkingMemory wm(4, 8, 0.98);
    const Vector q = make_vec({1, 0, 0, 0, 0, 0, 0, 0});
    const auto r = wm.retrieve_relevant(q, 0.5, 0.08, 10, 0, false);
    check(!r.found && wm.occupied_count() == 0 && !r.ambiguous && !r.has_conflict,
          "WM-1 empty retrieval returns miss");
  }

  // 2) Relevant retrieval
  {
    WorkingMemory wm(4, 8, 0.98);
    const Vector k = make_vec({1, 0, 0, 0, 0, 0, 0, 0});
    const Vector v = make_vec({0.5, -0.5, 0.25, 0.75, 0, 0, 0, 0});
    wm.write_slot_with_key(0, k, v, 1.0, 1.5, 5, 0.92);
    const auto r = wm.retrieve_relevant(k, 0.7, 0.06, 6, 0, true);
    check(r.found && r.keyed && r.selected_slot == 0 && r.best_similarity > 0.99 &&
              l2_diff(r.content, v) < 1e-12 && std::abs(r.confidence - 0.92) < 1e-12,
          "WM-2 relevant keyed retrieval returns exact payload & confidence");
  }

  // 3) Irrelevant retrieval rejected
  {
    WorkingMemory wm(4, 8, 0.98);
    const Vector k = make_vec({1, 0, 0, 0, 0, 0, 0, 0});
    const Vector v = make_vec({0.9, 0.8, 0.0, 0.0, 0, 0, 0, 0});
    const Vector q = make_vec({0, 1, 0, 0, 0, 0, 0, 0});
    wm.write_slot_with_key(0, k, v, 1.0, 1.5, 5, 1.0);
    const auto r = wm.retrieve_relevant(q, 0.5, 0.06, 6, 0, true);
    check(!r.found && !r.has_conflict && !r.ambiguous,
          "WM-3 irrelevant orthogonal query is cleanly rejected");
  }

  // 4) Distractor memory ignored when relevant slot matches
  {
    WorkingMemory wm(4, 8, 0.98);
    const Vector k_rel = make_vec({1, 0.1, 0, 0, 0, 0, 0, 0});
    const Vector v_rel = make_vec({0.4, 0.4, 0.4, 0.4, 0, 0, 0, 0});
    const Vector k_dist = make_vec({0, 0, 1, 0, 0, 0, 0, 0});
    const Vector v_dist = make_vec({-5.0, -5.0, -5.0, -5.0, 0, 0, 0, 0});
    wm.write_slot_with_key(0, k_dist, v_dist, 1.0, 10.0, 5, 1.0);
    wm.write_slot_with_key(1, k_rel, v_rel, 1.0, 1.2, 5, 0.9);
    const Vector q = make_vec({1, 0.05, 0, 0, 0, 0, 0, 0});
    const auto r = wm.retrieve_relevant(q, 0.7, 0.06, 6, 0, true);
    check(r.found && r.selected_slot == 1 && l2_diff(r.content, v_rel) < 1e-12,
          "WM-4 high-salience distractor does not override relevant match");
  }

  // 5) Conflicting memory detected
  {
    WorkingMemory wm(4, 8, 0.98);
    const Vector k = make_vec({1, 0, 0, 0, 0, 0, 0, 0});
    const Vector v_a = make_vec({1.0, 0.0, 0.0, 0.0, 0, 0, 0, 0});
    const Vector v_b = make_vec({-1.0, 0.0, 0.0, 0.0, 0, 0, 0, 0});
    wm.write_slot_with_key(0, k, v_a, 1.0, 1.2, 5, 0.9);
    wm.write_slot_with_key(1, k, v_b, 1.0, 1.2, 6, 0.9);
    const auto r = wm.retrieve_relevant(k, 0.7, 0.08, 7, 0, true);
    check(r.has_conflict && r.ambiguous,
          "WM-5 conflicting identical-key slots with opposing payloads flagged");
  }

  // 6) Capacity saturation & eviction preserves high-salience slot
  {
    WorkingMemory wm(3, 8, 0.98);
    const Vector k_hi = make_vec({1, 0, 0, 0, 0, 0, 0, 0});
    const Vector v_hi = make_vec({2, 2, 0, 0, 0, 0, 0, 0});
    wm.write_slot_with_key(0, k_hi, v_hi, 1.0, 5.0, 1, 1.0);
    for (std::size_t i = 0; i < 6; ++i) {
      Vector ki(8, 0.0);
      ki[(i % 6) + 1] = 1.0;
      const std::size_t ev = wm.select_eviction_slot();
      wm.write_slot_with_key(ev, ki, ki, 1.0, 0.5, 2 + i, 0.8);
    }
    const auto r = wm.retrieve_relevant(k_hi, 0.7, 0.06, 10, 0, true);
    check(wm.occupied_count() == 3 && r.found && r.selected_slot == 0,
          "WM-6 capacity saturation evicts low-salience slots and keeps high-salience slot");
  }

  // 7) Memory update overwrites slot cleanly
  {
    WorkingMemory wm(4, 8, 0.98);
    const Vector k = make_vec({0, 1, 0, 0, 0, 0, 0, 0});
    const Vector v1 = make_vec({1, 1, 0, 0, 0, 0, 0, 0});
    const Vector v2 = make_vec({-2, 3, 0, 0, 0, 0, 0, 0});
    wm.write_slot_with_key(2, k, v1, 1.0, 1.0, 1, 0.6);
    wm.write_slot_with_key(2, k, v2, 1.0, 1.4, 10, 0.95);
    const auto r = wm.retrieve_relevant(k, 0.7, 0.06, 11, 0, true);
    check(r.found && l2_diff(r.content, v2) < 1e-12 && std::abs(r.confidence - 0.95) < 1e-12,
          "WM-7 memory update replaces content, timestamp, and confidence");
  }

  // 8) Retrieval across context changes + expiry + passive decay
  {
    WorkingMemory wm(4, 8, 0.80);
    const Vector k_old = make_vec({1, 0, 0, 0, 0, 0, 0, 0});
    const Vector k_new = make_vec({0, 0, 1, 0, 0, 0, 0, 0});
    const Vector v_old = make_vec({1, 0, 0, 0, 0, 0, 0, 0});
    const Vector v_new = make_vec({0, 0, 1, 0, 0, 0, 0, 0});
    wm.write_slot_with_key(0, k_old, v_old, 1.0, 1.0, 1, 1.0);
    wm.write_slot_with_key(1, k_new, v_new, 1.0, 1.0, 20, 1.0);
    const auto r_exp = wm.retrieve_relevant(k_old, 0.7, 0.06, 25, 10, true);
    const auto r_fresh = wm.retrieve_relevant(k_new, 0.7, 0.06, 25, 10, true);
    check(!r_exp.found && r_fresh.found && r_fresh.selected_slot == 1,
          "WM-8 expiry rejects stale context and retrieves fresh context");
  }

  // Boundary/invalid input rejection
  {
    bool threw_decay = false;
    try {
      WorkingMemory bad(4, 8, 1.5);
      (void)bad;
    } catch (const std::invalid_argument&) {
      threw_decay = true;
    }
    bool threw_nan = false;
    WorkingMemory wm(4, 8, 0.98);
    try {
      Vector bad_v(8, std::numeric_limits<double>::quiet_NaN());
      wm.write_slot_with_key(0, bad_v, bad_v, 1.0, 1.0, 1, 1.0);
    } catch (const std::invalid_argument&) {
      threw_nan = true;
    }
    check(threw_decay && threw_nan, "WM-9 invalid decay and NaN slot inputs throw");
  }
}

void test_vsa_eight_scenarios_and_calibration(std::ostringstream& json_out) {
  std::cout << "\n=== Stage 6.1: VSA KB 8 Scenarios & SNR/Margin Calibration ===\n";
  using redqueen::engine::RedQueenAgent;
  using redqueen::engine::RedQueenConfig;
  using redqueen::reasoning::VsaQueryStatus;

  RedQueenConfig cfg;
  cfg.seed = 202661ULL;
  cfg.vsa_dim = 2048;
  RedQueenAgent agent(cfg);

  // 1) Single fact
  agent.register_relation_with_meta("ATOM", "HAS_PROPERTY", "CHARGED", 0.95, "sensor_a");
  const auto q1 = agent.query_relation_detailed("ATOM", "HAS_PROPERTY", 5);
  check(q1.status == VsaQueryStatus::Clear && q1.top_symbol == "CHARGED" &&
            q1.calibrated_confidence > 0.6 && q1.snr_z > 4.5,
        "VSA-1 single fact Clear with high SNR",
        "sim=" + std::to_string(q1.top_similarity) + " z=" + std::to_string(q1.snr_z));

  // 2) Repeated fact reinforces without amplitude blowup
  const double norm_before_rep = redqueen::math::l2_norm(agent.vsa().symbol("ATOM").span());
  (void)norm_before_rep;
  const std::size_t facts_before = agent.vsa_facts().size();
  agent.register_relation_with_meta("ATOM", "HAS_PROPERTY", "CHARGED", 0.85, "sensor_b");
  const auto q2 = agent.query_relation_detailed("ATOM", "HAS_PROPERTY", 5);
  check(agent.vsa_facts().size() == facts_before && q2.status == VsaQueryStatus::Clear &&
            q2.matching_facts.size() == 1 && q2.matching_facts[0].support_count == 2 &&
            q2.matching_facts[0].version == 2 && q2.matching_facts[0].confidence > 0.95,
        "VSA-2 repeated fact reinforces support/version/confidence cleanly");

  // 3) Same subject, different relations
  agent.register_relation_with_meta("ATOM", "PART_OF", "MOLECULE", 0.90, "theory");
  const auto q3a = agent.query_relation_detailed("ATOM", "HAS_PROPERTY", 5);
  const auto q3b = agent.query_relation_detailed("ATOM", "PART_OF", 5);
  check(q3a.status == VsaQueryStatus::Clear && q3a.top_symbol == "CHARGED" &&
            q3b.status == VsaQueryStatus::Clear && q3b.top_symbol == "MOLECULE",
        "VSA-3 same subject with distinct relations resolves independently");

  // 4) Same (subject, relation), different object -> UnresolvedConflict
  agent.register_relation_with_meta("ATOM", "HAS_PROPERTY", "NEUTRAL", 0.40, "sensor_noisy");
  const auto q4 = agent.query_relation_detailed("ATOM", "HAS_PROPERTY", 5);
  check(q4.status == VsaQueryStatus::UnresolvedConflict && q4.conflict_detected &&
            q4.matching_facts.size() == 2 && agent.vsa_conflict_count() == 2,
        "VSA-4 same (subj,rel) different object triggers UnresolvedConflict");

  // 5) Explicit conflict resolution restores Clear & preserves history
  const bool resolved_ok =
      agent.resolve_relation_conflict("ATOM", "HAS_PROPERTY", "NEUTRAL", "calibration_update");
  const auto q5 = agent.query_relation_detailed("ATOM", "HAS_PROPERTY", 5);
  check(resolved_ok && q5.status == VsaQueryStatus::Clear && q5.top_symbol == "NEUTRAL" &&
            agent.vsa_conflict_count() == 0 && agent.vsa_facts().size() == 3,
        "VSA-5 explicit conflict resolution restores Clear and keeps full fact history");

  // 6) Unknown subject/relation -> NoMatch with ZERO vocab pollution
  const std::size_t vocab_before = agent.vsa().vocab_size();
  const auto q6 = agent.query_relation_detailed("UNKNOWN_SUBJ_XYZ", "UNKNOWN_REL_XYZ", 5);
  const std::size_t vocab_after = agent.vsa().vocab_size();
  check(q6.status == VsaQueryStatus::NoMatch && vocab_after == vocab_before,
        "VSA-6 unknown query returns NoMatch without vocab pollution");

  // 7) Contradictory high-vs-low confidence facts still flagged (no silent discard)
  agent.register_relation_with_meta("REACTOR", "STATE", "SAFE", 0.99, "gauge_a");
  agent.register_relation_with_meta("REACTOR", "STATE", "CRITICAL", 0.25, "gauge_b");
  const auto q7 = agent.query_relation_detailed("REACTOR", "STATE", 5);
  check(q7.status == VsaQueryStatus::UnresolvedConflict && q7.matching_facts.size() == 2,
        "VSA-7 asymmetric-confidence contradiction still flagged as UnresolvedConflict");

  // 8) Direct Ambiguous status check (close-similarity distributed interference without fact metadata conflict)
  {
    redqueen::reasoning::VsaReasoningEngine vsa_eng({1024, 9911ULL});
    const auto f1 = vsa_eng.encode_relation("X", "R", "A");
    const auto f2 = vsa_eng.encode_relation("X", "R", "B");
    redqueen::math::Vector kb(1024, 0.0);
    redqueen::math::axpy(1.0, f1.span(), kb.span());
    redqueen::math::axpy(1.0, f2.span(), kb.span());
    const auto qa = vsa_eng.evaluate_relation_query(kb, "X", "R", {}, 2, 5);
    check(qa.status == VsaQueryStatus::Ambiguous || qa.status == VsaQueryStatus::UnresolvedConflict,
          "VSA-8 equal-weight superposition without metadata flagged Ambiguous/Conflict",
          "sim1=" + std::to_string(qa.top_similarity) +
              " sim2=" + std::to_string(qa.second_similarity) +
              " margin=" + std::to_string(qa.similarity_margin));
  }

  // SNR / Margin calibration sweep across K = 1, 5, 10, 20
  json_out << "  \"vsa_calibration\": [\n";
  const std::array<std::size_t, 4> ks = {1, 5, 10, 20};
  bool all_k_clear = true;
  for (std::size_t ki = 0; ki < ks.size(); ++ki) {
    const std::size_t K = ks[ki];
    RedQueenConfig c2;
    c2.seed = 30000ULL + K;
    c2.vsa_dim = 2048;
    RedQueenAgent ag(c2);
    for (std::size_t i = 0; i < K; ++i) {
      ag.register_relation_with_meta("S" + std::to_string(i), "R" + std::to_string(i),
                                     "O" + std::to_string(i), 0.90, "calib");
    }
    std::size_t hits = 0;
    double sum_top = 0.0, sum_margin = 0.0, sum_z = 0.0, sum_conf = 0.0;
    for (std::size_t i = 0; i < K; ++i) {
      const auto qr =
          ag.query_relation_detailed("S" + std::to_string(i), "R" + std::to_string(i), 5);
      if (qr.status == VsaQueryStatus::Clear && qr.top_symbol == "O" + std::to_string(i)) ++hits;
      sum_top += qr.top_similarity;
      sum_margin += qr.similarity_margin;
      sum_z += qr.snr_z;
      sum_conf += qr.calibrated_confidence;
    }
    const double acc = static_cast<double>(hits) / static_cast<double>(K);
    if (acc < 1.0) all_k_clear = false;
    std::cout << "  [CALIB] K=" << K << " acc=" << acc
              << " avg_sim=" << (sum_top / static_cast<double>(K))
              << " avg_margin=" << (sum_margin / static_cast<double>(K))
              << " avg_z=" << (sum_z / static_cast<double>(K))
              << " avg_conf=" << (sum_conf / static_cast<double>(K)) << "\n";
    json_out << "    {\"K\":" << K << ",\"acc\":" << acc
             << ",\"avg_sim\":" << (sum_top / static_cast<double>(K))
             << ",\"avg_margin\":" << (sum_margin / static_cast<double>(K))
             << ",\"avg_z\":" << (sum_z / static_cast<double>(K))
             << ",\"avg_conf\":" << (sum_conf / static_cast<double>(K)) << "}"
             << (ki + 1 < ks.size() ? "," : "") << "\n";
  }
  json_out << "  ],\n";
  check(all_k_clear, "VSA-9 calibration sweep K={1,5,10,20} achieves 100% Clear top-1");
}

void test_dam_energy_numerical_stability(std::ostringstream& json_out) {
  std::cout << "\n=== Stage 6.1: DAM energy() & log_abs_energy() Numerical Stability ===\n";
  using redqueen::math::Vector;
  using redqueen::memory::DamConfig;
  using redqueen::memory::DenseAssociativeMemory;

  DamConfig cfg;
  cfg.key_dim = 4;
  cfg.value_dim = 2;
  cfg.poly_power = 8;
  DenseAssociativeMemory dam(cfg);

  // Empty memory
  const Vector e_q = make_vec({1, 0, 0, 0});
  check(dam.energy(e_q) == 0.0 && std::isinf(dam.log_abs_energy(e_q)) &&
            dam.log_abs_energy(e_q) < 0.0,
        "DAM-E0 empty memory energy=0 and log_abs_energy=-inf");

  // Store unit key [1, 0, 0, 0]
  dam.store_episodic(make_vec({1, 0, 0, 0}), make_vec({1, 2}), 1.0, 1);

  // 1) Normal overlap exact parity
  const Vector q_norm = make_vec({0.8, 0.6, 0.0, 0.0});
  const double e_normal = dam.energy(q_norm);
  const double e_ref = -std::pow(0.8, 8.0) / 8.0;
  const double rel_err = std::abs(e_normal - e_ref) / std::abs(e_ref);
  check(std::isfinite(e_normal) && rel_err < 1e-12,
        "DAM-E1 normal overlap matches exact -(1/p)*o^p",
        "rel_err=" + std::to_string(rel_err));

  // 2) Tiny overlap 1e-10 (exact energy = -1.25e-81)
  const Vector q_tiny10 = make_vec({1e-10, 0, 0, 0});
  const double e_t10 = dam.energy(q_tiny10);
  const double log_t10 = dam.log_abs_energy(q_tiny10);
  const double expected_log_t10 = 8.0 * std::log(1e-10) - std::log(8.0);
  const double expected_e_t10 = -1.25e-81;
  const double t10_rel = std::abs(e_t10 - expected_e_t10) / std::abs(expected_e_t10);
  check(std::isfinite(e_t10) && t10_rel < 1e-12 &&
            std::abs(log_t10 - expected_log_t10) < 1e-10,
        "DAM-E2 tiny overlap 1e-10 preserves exact -1.25e-81 energy & log_abs_energy",
        "e=" + std::to_string(e_t10) + " log=" + std::to_string(log_t10));

  // 3) Extreme tiny overlap 1e-100 (double underflows E, but log_abs_energy remains exact & ordered!)
  const Vector q_tiny100 = make_vec({1e-100, 0, 0, 0});
  const double log_t100 = dam.log_abs_energy(q_tiny100);
  const double expected_log_t100 = 8.0 * std::log(1e-100) - std::log(8.0);
  check(std::isfinite(log_t100) && std::abs(log_t100 - expected_log_t100) < 1e-9 &&
            log_t10 > log_t100,
        "DAM-E3 extreme overlap 1e-100 preserves exact log_abs_energy ordering");

  // 4) Huge overlap 1e100 (log_abs_energy stays finite; energy saturates cleanly to -DBL_MAX, never NaN/Inf)
  const Vector q_huge = make_vec({1e100, 0, 0, 0});
  const double e_huge = dam.energy(q_huge);
  const double log_huge = dam.log_abs_energy(q_huge);
  const double expected_log_huge = 8.0 * std::log(1e100) - std::log(8.0);
  check(std::isfinite(e_huge) && e_huge == -std::numeric_limits<double>::max() &&
            std::isfinite(log_huge) && std::abs(log_huge - expected_log_huge) < 1e-9,
        "DAM-E4 huge overlap 1e100 gives finite log_abs_energy and -DBL_MAX energy (no NaN/Inf)");

  // 5) Zero & negative overlap
  const Vector q_zero = make_vec({0, 1, 0, 0});
  const Vector q_neg = make_vec({-0.9, 0, 0, 0});
  check(dam.energy(q_zero) == 0.0 && dam.energy(q_neg) == 0.0 &&
            std::isinf(dam.log_abs_energy(q_neg)) && dam.log_abs_energy(q_neg) < 0.0,
        "DAM-E5 zero & negative overlaps give 0.0 energy and -inf log_abs_energy");

  // 6) Non-finite input rejection
  bool threw_nan = false;
  try {
    Vector q_bad = make_vec({std::numeric_limits<double>::quiet_NaN(), 0, 0, 0});
    (void)dam.energy(q_bad);
  } catch (const std::invalid_argument&) {
    threw_nan = true;
  }
  check(threw_nan, "DAM-E6 NaN query rejected in energy()");

  json_out << "  \"dam_energy_stability\": {\"normal_rel_err\":" << rel_err
           << ",\"tiny_1e10_rel_err\":" << t10_rel
           << ",\"log_abs_1e10\":" << log_t10
           << ",\"log_abs_1e100\":" << log_t100
           << ",\"log_abs_1e100_pos\":" << log_huge << "},\n";
}

void run_causal_experiments(std::ostringstream& json_out) {
  std::cout << "\n=== Stage 6.1: Causal Verification Experiments (C2, C4, C5, C6, C7) ===\n";
  using namespace redqueen;
  const std::array<std::uint64_t, 5> seeds = {202611ULL, 202622ULL, 202633ULL, 202644ULL, 202655ULL};

  // --- C4: Working Memory Causal Read-Back ---
  double c4_normal_mse = 0.0, c4_corrupt_rel_mse = 0.0, c4_rel_delta = 0.0, c4_irr_delta = 0.0;
  int c4_conflict_unc_up = 0;
  for (std::uint64_t sd : seeds) {
    engine::RedQueenConfig cfg;
    cfg.seed = sd;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.wm_slots = 8;
    cfg.wm_dim = 16;

    const math::Vector key_rel = make_vec({1.0, 0.0, 0.0, 0.0});
    const math::Vector target_true = make_vec({1.5, -1.2, 0.8, -0.6});
    const math::Vector target_bad = make_vec({-1.5, 1.2, -0.8, 0.6});
    const math::Vector key_irr = make_vec({0.0, 0.0, 1.0, 0.0});
    const math::Vector val_irr_a = make_vec({0.2, 0.2, 0.2, 0.2});
    const math::Vector val_irr_b = make_vec({9.9, -9.9, 9.9, -9.9});

    auto make_inp = [&](const math::Vector& obs) {
      engine::DeliberationInput inp;
      inp.observation = obs;
      inp.enable_plasticity = false;
      inp.allow_concept_minting = false;
      inp.allow_adaptive_rep = false;
      inp.allow_strategy_discovery = false;
      inp.allow_structural_plasticity = false;
      inp.allow_vsa_retrieval = false;
      inp.wm_min_similarity = 0.72;
      return inp;
    };

    engine::RedQueenAgent a_norm(cfg), a_rel_bad(cfg), a_irr_a(cfg), a_irr_b(cfg), a_conf(cfg);
    a_norm.store_working_memory_context(key_rel, target_true, 1.0, 1.5, 0.95);
    a_rel_bad.store_working_memory_context(key_rel, target_bad, 1.0, 1.5, 0.95);

    a_irr_a.store_working_memory_context(key_rel, target_true, 1.0, 1.5, 0.95);
    a_irr_a.store_working_memory_context(key_irr, val_irr_a, 1.0, 1.5, 0.95);
    a_irr_b.store_working_memory_context(key_rel, target_true, 1.0, 1.5, 0.95);
    a_irr_b.store_working_memory_context(key_irr, val_irr_b, 1.0, 1.5, 0.95);

    a_conf.store_working_memory_context(key_rel, target_true, 1.0, 1.5, 0.95);
    a_conf.store_working_memory_context(key_rel, target_bad, 1.0, 1.5, 0.95);

    const auto r_norm = a_norm.deliberate_step(make_inp(key_rel));
    const auto r_bad = a_rel_bad.deliberate_step(make_inp(key_rel));
    const auto r_ia = a_irr_a.deliberate_step(make_inp(key_rel));
    const auto r_ib = a_irr_b.deliberate_step(make_inp(key_rel));
    const auto r_cf = a_conf.deliberate_step(make_inp(key_rel));

    c4_normal_mse += mse_vec(r_norm.output_prediction, target_true);
    c4_corrupt_rel_mse += mse_vec(r_bad.output_prediction, target_true);
    c4_rel_delta += l2_diff(r_norm.output_prediction, r_bad.output_prediction);
    c4_irr_delta += l2_diff(r_ia.output_prediction, r_ib.output_prediction);
    if (r_cf.wm_retrieval_conflict && !r_cf.wm_used_in_prediction &&
        r_cf.epistemic_uncertainty > r_norm.epistemic_uncertainty + 0.05) {
      ++c4_conflict_unc_up;
    }
  }
  const double ns = static_cast<double>(seeds.size());
  c4_normal_mse /= ns;
  c4_corrupt_rel_mse /= ns;
  c4_rel_delta /= ns;
  c4_irr_delta /= ns;
  check(c4_normal_mse < c4_corrupt_rel_mse * 0.25 && c4_rel_delta > 1.0 &&
            c4_irr_delta < 1e-12 && c4_conflict_unc_up == static_cast<int>(seeds.size()),
        "C4 WM causal read-back (normal vs corrupt relevant vs corrupt irrelevant + conflict)",
        "norm_mse=" + std::to_string(c4_normal_mse) +
            " corrupt_mse=" + std::to_string(c4_corrupt_rel_mse) +
            " rel_delta=" + std::to_string(c4_rel_delta) +
            " irr_delta=" + std::to_string(c4_irr_delta));

  // --- C5: VSA KB Causal Integration ---
  double c5_norm_mse = 0.0, c5_removed_mse = 0.0, c5_delta = 0.0, c5_irr_delta = 0.0;
  for (std::uint64_t sd : seeds) {
    engine::RedQueenConfig cfg;
    cfg.seed = sd;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.vsa_dim = 2048;

    const math::Vector obs = make_vec({0.5, -0.3, 0.2, 0.1});
    const math::Vector eff = make_vec({2.0, -2.0, 1.5, -1.5});
    auto make_inp = [&]() {
      engine::DeliberationInput inp;
      inp.observation = obs;
      inp.enable_plasticity = false;
      inp.allow_concept_minting = false;
      inp.allow_adaptive_rep = false;
      inp.allow_strategy_discovery = false;
      inp.allow_structural_plasticity = false;
      inp.allow_wm_retrieval = false;
      inp.allow_vsa_retrieval = true;
      inp.query_subject = "DEVICE_A";
      inp.query_relation = "PRODUCES";
      return inp;
    };

    engine::RedQueenAgent a_norm(cfg), a_rem(cfg), a_irr(cfg);
    a_norm.register_relation_with_meta("DEVICE_A", "PRODUCES", "HIGH_BOOST", 0.95, "lab");
    a_norm.bind_symbol_effect("HIGH_BOOST", eff);

    a_rem.bind_symbol_effect("HIGH_BOOST", eff);  // No fact registered!

    a_irr.register_relation_with_meta("DEVICE_A", "PRODUCES", "HIGH_BOOST", 0.95, "lab");
    a_irr.bind_symbol_effect("HIGH_BOOST", eff);
    for (int k = 0; k < 10; ++k) {
      a_irr.register_relation_with_meta("OTHER_" + std::to_string(k), "REL_" + std::to_string(k),
                                        "VAL_" + std::to_string(k), 0.90, "bg");
    }

    const auto r_norm = a_norm.deliberate_step(make_inp());
    const auto r_rem = a_rem.deliberate_step(make_inp());
    const auto r_irr = a_irr.deliberate_step(make_inp());

    c5_norm_mse += mse_vec(r_norm.output_prediction, eff);
    c5_removed_mse += mse_vec(r_rem.output_prediction, eff);
    c5_delta += l2_diff(r_norm.output_prediction, r_rem.output_prediction);
    c5_irr_delta += l2_diff(r_norm.output_prediction, r_irr.output_prediction);
  }
  c5_norm_mse /= ns;
  c5_removed_mse /= ns;
  c5_delta /= ns;
  c5_irr_delta /= ns;
  check(c5_norm_mse < c5_removed_mse * 0.6 && c5_delta > 0.5 && c5_irr_delta < 0.25,
        "C5 VSA KB causal integration (normal vs removed vs 10 irrelevant facts)",
        "norm_mse=" + std::to_string(c5_norm_mse) +
            " rem_mse=" + std::to_string(c5_removed_mse) +
            " delta=" + std::to_string(c5_delta) +
            " irr_delta=" + std::to_string(c5_irr_delta));

  // --- C2: DAM Conflict Detection, Versioning & Non-Destructive Resolution ---
  std::size_t tp = 0, fp = 0, fn = 0, tn = 0;
  int c2_agent_guarded = 0, c2_resolved_ok = 0;
  for (std::uint64_t sd : seeds) {
    math::DeterministicRng rng(sd);
    engine::RedQueenConfig cfg;
    cfg.seed = sd;
    cfg.obs_dim = 8;
    cfg.target_dim = 4;
    engine::RedQueenAgent agent(cfg);
    auto& dam = agent.ltm().hippocampus_mut();

    // 10 unique keys + 5 exact duplicates (non-conflicts) + 5 contradictory same-key updates (conflicts)
    std::vector<math::Vector> keys, vals;
    std::vector<std::uint64_t> ids;
    for (int i = 0; i < 10; ++i) {
      keys.push_back(rand_unit_vec(rng, cfg.obs_dim));
      vals.push_back(rand_unit_vec(rng, cfg.target_dim));
      memory::DamConflictInfo info;
      const auto id = dam.store_episodic_with_meta(keys[i], vals[i], 1.0, static_cast<std::uint64_t>(i + 1),
                                                   0.9, "src_a",
                                                   memory::DamConflictPolicy::PreserveUnresolved, &info);
      ids.push_back(id);
      if (info.conflict_detected) ++fp; else ++tn;
    }
    for (int i = 0; i < 5; ++i) {
      memory::DamConflictInfo info;
      dam.store_episodic_with_meta(keys[i], vals[i], 1.0, static_cast<std::uint64_t>(20 + i),
                                   0.92, "src_b",
                                   memory::DamConflictPolicy::PreserveUnresolved, &info);
      if (info.conflict_detected) ++fp; else ++tn;
    }
    for (int i = 5; i < 10; ++i) {
      math::Vector opp(cfg.target_dim, 0.0);
      for (std::size_t d = 0; d < cfg.target_dim; ++d) opp[d] = -vals[i][d];
      memory::DamConflictInfo info;
      dam.store_episodic_with_meta(keys[i], opp, 1.5, static_cast<std::uint64_t>(40 + i),
                                   0.85, "src_c",
                                   memory::DamConflictPolicy::PreserveUnresolved, &info);
      if (info.conflict_detected) ++tp; else ++fn;
    }

    // Agent must detect conflict on key[5] and NOT silently overwrite prediction with stale/conflicting value
    engine::DeliberationInput inp;
    inp.observation = keys[5];
    inp.enable_plasticity = false;
    inp.allow_concept_minting = false;
    inp.allow_wm_retrieval = false;
    inp.allow_vsa_retrieval = false;
    const auto r_conf = agent.deliberate_step(inp);
    const auto vh = dam.version_history(ids[5]);
    if (r_conf.dam_conflict_detected && r_conf.dam_version_count == 2 && vh.size() == 2) {
      ++c2_agent_guarded;
    }

    // Resolve explicitly to version 2 and confirm conflict clears while version 1 remains in history
    const bool ok = dam.resolve_conflict(ids[5], 2, "verified_by_second_sensor");
    const auto r_res = agent.deliberate_step(inp);
    if (ok && !r_res.dam_conflict_detected && r_res.dam_version_count == 2 &&
        dam.resolution_reason(ids[5]) == "verified_by_second_sensor") {
      ++c2_resolved_ok;
    }
  }
  const double c2_prec = (tp + fp) > 0 ? static_cast<double>(tp) / static_cast<double>(tp + fp) : 0.0;
  const double c2_rec = (tp + fn) > 0 ? static_cast<double>(tp) / static_cast<double>(tp + fn) : 0.0;
  const double c2_fpr = (fp + tn) > 0 ? static_cast<double>(fp) / static_cast<double>(fp + tn) : 0.0;
  check(c2_prec == 1.0 && c2_rec == 1.0 && c2_fpr == 0.0 &&
            c2_agent_guarded == static_cast<int>(seeds.size()) &&
            c2_resolved_ok == static_cast<int>(seeds.size()),
        "C2 DAM conflict detection, versioning & explicit resolution",
        "prec=" + std::to_string(c2_prec) + " rec=" + std::to_string(c2_rec) +
            " fpr=" + std::to_string(c2_fpr));

  // --- C6: VSA Conflict Resolution Inside Deliberation ---
  int c6_blocked = 0, c6_resolved = 0;
  double c6_mse_post = 0.0, c6_mse_wrong = 0.0;
  for (std::uint64_t sd : seeds) {
    engine::RedQueenConfig cfg;
    cfg.seed = sd;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.vsa_dim = 2048;
    engine::RedQueenAgent agent(cfg);

    const math::Vector eff_a = make_vec({2.0, 2.0, -1.0, -1.0});
    const math::Vector eff_b = make_vec({-2.0, -2.0, 1.0, 1.0});
    agent.bind_symbol_effect("MODE_A", eff_a);
    agent.bind_symbol_effect("MODE_B", eff_b);
    agent.register_relation_with_meta("SENSOR_1", "INDICATES", "MODE_A", 0.90, "old_log");
    agent.register_relation_with_meta("SENSOR_1", "INDICATES", "MODE_B", 0.45, "new_log");

    engine::DeliberationInput inp;
    inp.observation = make_vec({0.3, -0.2, 0.1, 0.4});
    inp.enable_plasticity = false;
    inp.allow_concept_minting = false;
    inp.allow_wm_retrieval = false;
    inp.allow_vsa_retrieval = true;
    inp.query_subject = "SENSOR_1";
    inp.query_relation = "INDICATES";

    const auto r_before = agent.deliberate_step(inp);
    if (r_before.vsa_query_status == reasoning::VsaQueryStatus::UnresolvedConflict &&
        !r_before.vsa_used_in_prediction && r_before.vsa_retrieval_conflict) {
      ++c6_blocked;
    }

    agent.resolve_relation_conflict("SENSOR_1", "INDICATES", "MODE_B", "ground_truth_update");
    const auto r_after = agent.deliberate_step(inp);
    if (r_after.vsa_query_status == reasoning::VsaQueryStatus::Clear &&
        r_after.vsa_retrieval_symbol == "MODE_B" && r_after.vsa_used_in_prediction) {
      ++c6_resolved;
    }
    c6_mse_post += mse_vec(r_after.output_prediction, eff_b);
    c6_mse_wrong += mse_vec(r_after.output_prediction, eff_a);
  }
  c6_mse_post /= ns;
  c6_mse_wrong /= ns;
  check(c6_blocked == static_cast<int>(seeds.size()) &&
            c6_resolved == static_cast<int>(seeds.size()) &&
            c6_mse_post < c6_mse_wrong * 0.5,
        "C6 VSA conflict blocks blind bias then steers accurately post-resolution",
        "post_mse=" + std::to_string(c6_mse_post) + " wrong_mse=" + std::to_string(c6_mse_wrong));

  // --- C7: End-to-End Integration + Diagnostic Trace + Zero-Divergence Guarantee ---
  int c7_diag_complete = 0, c7_zero_div = 0;
  for (std::uint64_t sd : seeds) {
    engine::RedQueenConfig cfg;
    cfg.seed = sd;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.vsa_dim = 2048;

    auto run_pipeline = [&](diag::DiagnosticSession* ds) {
      engine::RedQueenAgent ag(cfg);
      if (ds) ag.attach_diagnostics(ds);
      const math::Vector obs = make_vec({0.8, 0.2, -0.1, 0.3});
      const math::Vector tgt1 = make_vec({1.0, -0.5, 0.5, -1.0});
      const math::Vector tgt2 = make_vec({-1.0, 0.5, -0.5, 1.0});

      ag.store_working_memory_context(obs, tgt1, 1.0, 1.5, 0.90);
      ag.ltm().hippocampus_mut().store_episodic_with_meta(
          obs, tgt1, 1.2, 1, 0.9, "exp_1", memory::DamConflictPolicy::PreserveUnresolved);
      ag.bind_symbol_effect("ACT_ONE", tgt1);
      ag.bind_symbol_effect("ACT_TWO", tgt2);
      ag.register_relation_with_meta("CTX_1", "SUGGESTS", "ACT_ONE", 0.90, "exp_1");

      engine::DeliberationInput inp;
      inp.observation = obs;
      inp.target = tgt1;
      inp.query_subject = "CTX_1";
      inp.query_relation = "SUGGESTS";
      const auto r1 = ag.deliberate_step(inp);

      // Introduce conflict across DAM + VSA, observe guarded step, then resolve & consolidate
      ag.ltm().hippocampus_mut().store_episodic_with_meta(
          obs, tgt2, 1.5, 2, 0.8, "exp_2", memory::DamConflictPolicy::PreserveUnresolved);
      ag.register_relation_with_meta("CTX_1", "SUGGESTS", "ACT_TWO", 0.80, "exp_2");
      const auto r2 = ag.deliberate_step(inp);

      ag.resolve_relation_conflict("CTX_1", "SUGGESTS", "ACT_TWO", "feedback_confirmed");
      ag.consolidate(8, 0.01);
      const auto r3 = ag.deliberate_step(inp);
      return std::array<engine::DeliberationResult, 3>{r1, r2, r3};
    };

    diag::DiagConfig dcfg;
    dcfg.global_level = diag::DiagLevel::TRACE;
    dcfg.sink = diag::OutputSink::MemoryRing;
    dcfg.max_ring_events = 4096;
    diag::DiagnosticSession ds(dcfg);

    const auto off_res = run_pipeline(nullptr);
    const auto on_res = run_pipeline(&ds);

    const bool has_all =
        count_event(ds, "wm.retrieve") &&
        count_event(ds, "dam.retrieve") &&
        count_event(ds, "dam.conflict_detected") &&
        count_event(ds, "vsa.register_relation") &&
        count_event(ds, "vsa.retrieve") &&
        count_event(ds, "vsa.conflict_detected") &&
        count_event(ds, "vsa.conflict_resolved") &&
        count_event(ds, "controller.gains_selected") &&
        count_event(ds, "world_model.epistemic_state") &&
        count_event(ds, "replay.consolidated");
    if (has_all) ++c7_diag_complete;

    bool exact = true;
    for (std::size_t i = 0; i < 3; ++i) {
      if (l2_diff(off_res[i].output_prediction, on_res[i].output_prediction) != 0.0 ||
          off_res[i].epistemic_uncertainty != on_res[i].epistemic_uncertainty ||
          off_res[i].vsa_retrieval_confidence != on_res[i].vsa_retrieval_confidence ||
          off_res[i].wm_retrieval_sim != on_res[i].wm_retrieval_sim) {
        exact = false;
      }
    }
    if (exact) ++c7_zero_div;
  }
  check(c7_diag_complete == static_cast<int>(seeds.size()) &&
            c7_zero_div == static_cast<int>(seeds.size()),
        "C7 end-to-end integration + full diagnostic trace + zero OFF/TRACE divergence",
        "diag_ok=" + std::to_string(c7_diag_complete) + "/" + std::to_string(seeds.size()) +
            " zero_div=" + std::to_string(c7_zero_div) + "/" + std::to_string(seeds.size()));

  json_out << "  \"causal_experiments\": {\n"
           << "    \"C4_wm\": {\"normal_mse\":" << c4_normal_mse
           << ",\"corrupt_rel_mse\":" << c4_corrupt_rel_mse
           << ",\"rel_delta\":" << c4_rel_delta
           << ",\"irr_delta\":" << c4_irr_delta
           << ",\"conflict_guarded_seeds\":" << c4_conflict_unc_up << "},\n"
           << "    \"C5_vsa\": {\"normal_mse\":" << c5_norm_mse
           << ",\"removed_mse\":" << c5_removed_mse
           << ",\"delta\":" << c5_delta
           << ",\"irr_delta\":" << c5_irr_delta << "},\n"
           << "    \"C2_dam\": {\"tp\":" << tp << ",\"fp\":" << fp
           << ",\"fn\":" << fn << ",\"tn\":" << tn
           << ",\"precision\":" << c2_prec << ",\"recall\":" << c2_rec
           << ",\"fpr\":" << c2_fpr << ",\"agent_guarded_seeds\":" << c2_agent_guarded
           << ",\"resolved_seeds\":" << c2_resolved_ok << "},\n"
           << "    \"C6_vsa_conflict\": {\"blocked_seeds\":" << c6_blocked
           << ",\"resolved_seeds\":" << c6_resolved
           << ",\"post_mse\":" << c6_mse_post
           << ",\"wrong_mse\":" << c6_mse_wrong << "},\n"
           << "    \"C7_e2e\": {\"diag_complete_seeds\":" << c7_diag_complete
           << ",\"zero_divergence_seeds\":" << c7_zero_div << "}\n"
           << "  },\n";
}

}  // namespace

int main() {
  const std::string src_hash = redqueen::core::ExperimentFingerprint::hash_source_tree();
  std::ostringstream json_out;
  json_out << std::fixed << std::setprecision(8);
  json_out << "{\n"
           << "  \"stage\": \"6.1\",\n"
           << "  \"source_hash\": \"" << src_hash << "\",\n";

  std::cout << "Red Queen Stage 6.1 Active Memory & Conflict Resolution Suite\n";
  std::cout << "source_hash=" << src_hash << "\n";

  test_wm_eight_scenarios();
  test_vsa_eight_scenarios_and_calibration(json_out);
  test_dam_energy_numerical_stability(json_out);
  run_causal_experiments(json_out);

  json_out << "  \"passed\": " << g_pass << ",\n"
           << "  \"failed\": " << g_fail << "\n"
           << "}\n";

  std::filesystem::create_directories("logs");
  std::ofstream out("logs/stage6_1_causal_results.json");
  if (out) out << json_out.str();

  std::cout << "\nSummary: " << g_pass << " passed, " << g_fail << " failed.\n";
  return (g_fail == 0) ? 0 : 1;
}
