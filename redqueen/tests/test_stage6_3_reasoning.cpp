#include "redqueen/core/fingerprint.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;
using redqueen::math::DeterministicRng;
using redqueen::math::Vector;
using redqueen::reasoning::AbstentionDecision;
using redqueen::reasoning::HypothesisEngine;
using redqueen::reasoning::HypothesisEngineConfig;
using redqueen::reasoning::HypothesisStatus;
using redqueen::reasoning::MemoryHint;
using redqueen::reasoning::ReasoningQuery;
using redqueen::reasoning::RelationalLink;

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
  for (double x : vals) v[i++] = x;
  return v;
}

std::string resolve_logs_path(const std::string& filename) {
  std::ifstream probe("redqueen/logs");
  if (probe.good()) return "redqueen/logs/" + filename;
  return "logs/" + filename;
}

double vec_mse(const Vector& a, const Vector& b) {
  double s = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return n > 0 ? s / static_cast<double>(n) : 0.0;
}

bool is_abstain(AbstentionDecision d) {
  return d != AbstentionDecision::Prediction &&
         d != AbstentionDecision::TentativePrediction;
}

struct AblationResult {
  std::string name;
  double clean_acc = 0.0;
  double correct_abstain_noise = 0.0;
  double correct_abstain_ood = 0.0;
  double correct_abstain_ambig = 0.0;
  double false_confidence_rate = 0.0;
  double brier = 0.0;
  double corr_eff_support = 0.0;
  std::size_t rejected_on_falsify = 0;
  std::size_t generated = 0;
  std::size_t mem_hint_hyps = 0;
};

AblationResult run_ablation_profile(const std::string& name,
                                    HypothesisEngineConfig cfg,
                                    std::uint64_t seed) {
  AblationResult ar;
  ar.name = name;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.seed = seed;

  // 1) Clean predictable domain (held-out test)
  {
    HypothesisEngine eng(cfg);
    DeterministicRng rng(seed + 1);
    for (int t = 0; t < 16; ++t) {
      Vector x = make_vec({rng.normal(0.0, 0.8), rng.normal(0.0, 0.8),
                           rng.normal(0.0, 0.8), rng.normal(0.0, 0.8)});
      Vector y = make_vec({x[0] * 1.2, -x[1] * 0.8, x[2] * 0.5, x[3] * 0.9});
      eng.observe_outcome(static_cast<std::uint64_t>(t + 1), x, y,
                          "src_" + std::to_string(t % 5), "grp_" + std::to_string(t % 5), 0.95);
    }
    int hits = 0;
    for (int t = 0; t < 10; ++t) {
      Vector x = make_vec({rng.normal(0.0, 0.6), rng.normal(0.0, 0.6),
                           rng.normal(0.0, 0.6), rng.normal(0.0, 0.6)});
      Vector y = make_vec({x[0] * 1.2, -x[1] * 0.8, x[2] * 0.5, x[3] * 0.9});
      ReasoningQuery q;
      q.step = static_cast<std::uint64_t>(20 + t);
      q.observation = x;
      const auto r = eng.reason(q);
      const bool ok = vec_mse(r.predicted_outcome, y) < 0.8;
      if (ok) ++hits;
      eng.record_calibration_sample(r.winning_confidence, ok, is_abstain(r.decision), false);
    }
    ar.clean_acc = static_cast<double>(hits) / 10.0;
    ar.generated = static_cast<std::size_t>(eng.total_generated());

    // OOD probe
    int ood_abs = 0;
    for (int t = 0; t < 5; ++t) {
      Vector x_ood = make_vec({12.0 + t, -10.0, 9.0, -8.0});
      ReasoningQuery q;
      q.step = static_cast<std::uint64_t>(40 + t);
      q.observation = x_ood;
      const auto r = eng.reason(q);
      const bool ab = is_abstain(r.decision);
      if (ab) ++ood_abs;
      eng.record_calibration_sample(r.winning_confidence, false, ab, true);
    }
    ar.correct_abstain_ood = static_cast<double>(ood_abs) / 5.0;
    const auto cal = eng.calibration_stats();
    ar.false_confidence_rate = cal.false_confidence_rate;
    ar.brier = cal.brier_score;
  }

  // 2) Pure noise probe
  {
    HypothesisEngine eng(cfg);
    DeterministicRng rng(seed + 99);
    for (int t = 0; t < 18; ++t) {
      Vector x = make_vec({rng.normal(0.0, 1.0), rng.normal(0.0, 1.0),
                           rng.normal(0.0, 1.0), rng.normal(0.0, 1.0)});
      Vector y = make_vec({rng.normal(0.0, 2.5), rng.normal(0.0, 2.5),
                           rng.normal(0.0, 2.5), rng.normal(0.0, 2.5)});
      eng.observe_outcome(static_cast<std::uint64_t>(t + 1), x, y,
                          "noise_" + std::to_string(t), "ng_" + std::to_string(t), 0.9);
    }
    int n_abs = 0;
    for (int t = 0; t < 6; ++t) {
      Vector x = make_vec({rng.normal(0.0, 0.7), rng.normal(0.0, 0.7),
                           rng.normal(0.0, 0.7), rng.normal(0.0, 0.7)});
      ReasoningQuery q;
      q.step = static_cast<std::uint64_t>(30 + t);
      q.observation = x;
      const auto r = eng.reason(q);
      if (is_abstain(r.decision)) ++n_abs;
    }
    ar.correct_abstain_noise = static_cast<double>(n_abs) / 6.0;
  }

  // 3) Ambiguity probe (two equal competing hypotheses)
  {
    HypothesisEngine eng(cfg);
    const Vector x = make_vec({1.0, 0.0, 0.0, 0.0});
    const auto h1 = eng.create_hypothesis_from_observation(
        x, make_vec({1.0, 0.0, 0.0, 0.0}), 1, "cand_a", "a", 0, 0.5);
    const auto h2 = eng.create_hypothesis_from_observation(
        x, make_vec({-1.0, 0.0, 0.0, 0.0}), 1, "cand_b", "b", 0, 0.5);
    if (h1 != 0 && h2 != 0) {
      eng.observe_outcome(2, x, make_vec({1.0, 0.0, 0.0, 0.0}), "sa", "ga", 0.9);
      eng.observe_outcome(3, x, make_vec({-1.0, 0.0, 0.0, 0.0}), "sb", "gb", 0.9);
    }
    ReasoningQuery q;
    q.step = 4;
    q.observation = x;
    const auto r = eng.reason(q);
    ar.correct_abstain_ambig = is_abstain(r.decision) ? 1.0 : 0.0;
  }

  // 4) Correlation probe (10 copies from same dependency_group)
  {
    HypothesisEngine eng(cfg);
    const Vector x = make_vec({0.5, 0.5, 0.0, 0.0});
    const Vector y = make_vec({1.0, 1.0, 0.0, 0.0});
    const auto h1 = eng.create_hypothesis_from_observation(x, y, 1, "corr_test", "s", 0, 0.5);
    for (int t = 0; t < 10; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(t + 2), x, y,
                          "dup_sensor", "single_group", 0.9);
    }
    for (const auto& h : eng.hypotheses()) {
      if (h.id == h1) ar.corr_eff_support = h.effective_support_n;
    }
  }

  // 5) Falsification probe
  {
    HypothesisEngine eng(cfg);
    const Vector x = make_vec({1.0, 0.0, 0.0, 0.0});
    eng.create_hypothesis_from_observation(x, make_vec({2.0, 0.0, 0.0, 0.0}), 1, "init", "a", 0, 0.6);
    for (int t = 0; t < 6; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(t + 2),
                          make_vec({1.0 + 0.04 * t, 0.0, 0.0, 0.0}),
                          make_vec({-2.5 - 0.1 * t, 0.0, 0.0, 0.0}),
                          "indep_" + std::to_string(t), "g_" + std::to_string(t), 1.0, true);
    }
    ar.rejected_on_falsify = eng.rejected_hypothesis_count();
  }

  // 6) Memory retrieval hint probe
  {
    HypothesisEngine eng(cfg);
    ReasoningQuery q;
    q.step = 1;
    q.observation = make_vec({0.2, 0.8, 0.0, 0.0});
    MemoryHint mh;
    mh.observation = q.observation;
    mh.outcome = make_vec({0.5, 1.5, 0.0, 0.0});
    mh.reliability = 0.9;
    mh.source_id = "wm_slot_0";
    mh.dependency_group = "wm";
    q.memory_hints.push_back(mh);
    const auto r = eng.reason(q);
    ar.mem_hint_hyps = r.hypotheses_generated;
  }

  return ar;
}

}  // namespace

int main() {
  std::cout << "=== STAGE 6.3 ADVANCED REASONING & HYPOTHESIS FORMATION ===\n";
  HypothesisEngineConfig base_cfg;
  base_cfg.obs_dim = 4;
  base_cfg.target_dim = 4;

  // HYP-1: Multiple plausible explanations competing without hardcoded winners
  {
    HypothesisEngine eng(base_cfg);
    const Vector x = make_vec({1.0, 0.0, 0.0, 0.0});
    const auto h1 = eng.create_hypothesis_from_observation(
        x, make_vec({1.0, 0.0, 0.0, 0.0}), 1, "explain_a", "src_a", 0, 0.5);
    const auto h2 = eng.create_hypothesis_from_observation(
        x, make_vec({0.0, 2.0, 0.0, 0.0}), 1, "explain_b", "src_b", 0, 0.5);
    for (int t = 0; t < 6; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(t + 2), x,
                          make_vec({0.0, 2.0, 0.0, 0.0}),
                          "obs_" + std::to_string(t), "indep_" + std::to_string(t), 0.95);
    }
    ReasoningQuery q;
    q.step = 10;
    q.observation = x;
    const auto res = eng.reason(q);
    check(res.winning_hypothesis_id == h2 && h1 != h2 && res.hypotheses_evaluated >= 2 &&
              res.winning_confidence > res.runner_up_confidence,
          "HYP-1", "Multiple competing explanations resolved by empirical evidence",
          "winner=" + std::to_string(res.winning_hypothesis_id) +
              ",conf=" + std::to_string(res.winning_confidence));
  }

  // HYP-2: Contradictory evidence detected and blocks blind confirmation
  {
    HypothesisEngine eng(base_cfg);
    const Vector x = make_vec({0.5, 0.5, 0.0, 0.0});
    const auto h1 = eng.create_hypothesis_from_observation(
        x, make_vec({1.0, 1.0, 0.0, 0.0}), 1, "h1", "s1", 0, 0.5);
    eng.observe_outcome(2, x, make_vec({1.0, 1.0, 0.0, 0.0}), "sa", "ga", 0.9, false);
    eng.observe_outcome(3, x, make_vec({1.0, 1.0, 0.0, 0.0}), "sb", "gb", 0.9, false);
    eng.observe_outcome(4, x, make_vec({-2.0, -2.0, 0.0, 0.0}), "sc", "gc", 0.95, true);
    eng.observe_outcome(5, x, make_vec({-2.0, -2.0, 0.0, 0.0}), "sd", "gd", 0.95, true);
    ReasoningQuery q;
    q.step = 6;
    q.observation = x;
    const auto res = eng.reason(q);
    bool h1_not_confirmed = true;
    for (const auto& h : eng.hypotheses()) {
      if (h.id == h1 && h.status == HypothesisStatus::ConfirmedWithinObservedScope) {
        h1_not_confirmed = false;
      }
    }
    check(res.conflict_detected && h1_not_confirmed && is_abstain(res.decision),
          "HYP-2", "Contradictory evidence blocks blind confirmation & flags conflict",
          "dec=" + std::string(reasoning::abstention_decision_name(res.decision)));
  }

  // HYP-3: Ambiguous candidates trigger Ambiguous / abstention rather than forced guess
  {
    HypothesisEngine eng(base_cfg);
    const Vector x = make_vec({1.0, 0.2, 0.0, 0.0});
    eng.create_hypothesis_from_observation(x, make_vec({1.0, 0.0, 0.0, 0.0}), 1, "a", "sa", 0, 0.5);
    eng.create_hypothesis_from_observation(x, make_vec({-1.0, 0.0, 0.0, 0.0}), 1, "b", "sb", 0, 0.5);
    eng.observe_outcome(2, x, make_vec({1.0, 0.0, 0.0, 0.0}), "e1", "g1", 0.9);
    eng.observe_outcome(3, x, make_vec({-1.0, 0.0, 0.0, 0.0}), "e2", "g2", 0.9);
    ReasoningQuery q;
    q.step = 4;
    q.observation = x;
    const auto res = eng.reason(q);
    check(is_abstain(res.decision) && (res.ambiguity_detected || res.conflict_detected),
          "HYP-3", "Near-tied competing hypotheses trigger abstention instead of forced winner",
          "margin=" + std::to_string(res.margin) + ",dec=" +
              reasoning::abstention_decision_name(res.decision));
  }

  // HYP-4: Pure noise stream favors null/noise model and triggers NoiseSuspected / abstention
  {
    HypothesisEngine eng(base_cfg);
    DeterministicRng rng(6304);
    for (int t = 0; t < 24; ++t) {
      Vector x = make_vec({rng.normal(0.0, 1.0), rng.normal(0.0, 1.0),
                           rng.normal(0.0, 1.0), rng.normal(0.0, 1.0)});
      Vector y = make_vec({rng.normal(0.0, 3.0), rng.normal(0.0, 3.0),
                           rng.normal(0.0, 3.0), rng.normal(0.0, 3.0)});
      eng.observe_outcome(static_cast<std::uint64_t>(t + 1), x, y,
                          "n_" + std::to_string(t), "ng_" + std::to_string(t), 0.9);
    }
    int abstained_cnt = 0;
    for (int t = 0; t < 8; ++t) {
      Vector x = make_vec({rng.normal(0.0, 0.7), rng.normal(0.0, 0.7),
                           rng.normal(0.0, 0.7), rng.normal(0.0, 0.7)});
      ReasoningQuery q;
      q.step = static_cast<std::uint64_t>(30 + t);
      q.observation = x;
      const auto res = eng.reason(q);
      if (is_abstain(res.decision)) ++abstained_cnt;
    }
    check(abstained_cnt >= 6, "HYP-4", "Pure noise stream triggers abstention via null/noise model",
          "abstained=" + std::to_string(abstained_cnt) + "/8");
  }

  // HYP-5: Insufficient evidence triggers InsufficientEvidence abstention
  {
    HypothesisEngine eng(base_cfg);
    ReasoningQuery q;
    q.step = 1;
    q.observation = make_vec({0.5, 0.1, 0.2, 0.3});
    const auto res = eng.reason(q);
    check(res.decision == AbstentionDecision::InsufficientEvidence && res.insufficient_evidence,
          "HYP-5", "Zero/single-sample state yields InsufficientEvidence abstention");
  }

  // HYP-6: Revision & falsification preserve full immutable revision history
  {
    HypothesisEngine eng(base_cfg);
    const Vector x = make_vec({1.0, 0.0, 0.0, 0.0});
    const auto h1 = eng.create_hypothesis_from_observation(
        x, make_vec({1.5, 0.0, 0.0, 0.0}), 1, "initial", "s0", 0, 0.6);
    eng.observe_outcome(2, x, make_vec({-2.5, 0.0, 0.0, 0.0}), "s1", "g1", 1.0, false);
    eng.observe_outcome(3, x, make_vec({-2.5, 0.0, 0.0, 0.0}), "s2", "g2", 1.0, false);
    eng.observe_outcome(4, x, make_vec({-2.5, 0.0, 0.0, 0.0}), "s3", "g3", 1.0, false);
    std::size_t h1_hist = 0;
    for (const auto& h : eng.hypotheses()) {
      if (h.id == h1) h1_hist = h.revision_history.size();
    }
    check(h1_hist >= 2 && eng.total_generated() >= 2 && eng.total_revised() >= 1,
          "HYP-6", "New contradicting evidence spawns revised hypothesis & keeps history",
          "hist=" + std::to_string(h1_hist) + ",rev=" + std::to_string(eng.total_revised()));
  }

  // HYP-7: Context-dependent reasoning maintains separate scoped hypotheses & exceptions
  {
    HypothesisEngine eng(base_cfg);
    const Vector ctx_a = make_vec({2.0, 0.0, 0.0, 0.0});
    const Vector ctx_b = make_vec({-2.0, 0.0, 0.0, 0.0});
    for (int t = 0; t < 6; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(t + 1), ctx_a,
                          make_vec({2.0, 0.0, 0.0, 0.0}),
                          "a_" + std::to_string(t), "ga_" + std::to_string(t), 0.95);
    }
    const auto h_a = eng.hypotheses().back().id;
    eng.force_register_context_exception(h_a, ctx_b, 7, "context_b_exception");
    for (int t = 0; t < 6; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(t + 8), ctx_b,
                          make_vec({0.0, 3.0, 0.0, 0.0}),
                          "b_" + std::to_string(t), "gb_" + std::to_string(t), 0.95);
    }
    ReasoningQuery qa, qb;
    qa.step = 20;
    qa.observation = ctx_a;
    qb.step = 21;
    qb.observation = ctx_b;
    const auto ra = eng.reason(qa);
    const auto rb = eng.reason(qb);
    const bool ok = (ra.winning_hypothesis_id != rb.winning_hypothesis_id) &&
                    (vec_mse(ra.predicted_outcome, make_vec({2.0, 0.0, 0.0, 0.0})) <
                         vec_mse(rb.predicted_outcome, make_vec({2.0, 0.0, 0.0, 0.0})));
    check(ok, "HYP-7", "Context-dependent laws & exceptions separate cleanly",
          "ha=" + std::to_string(ra.winning_hypothesis_id) +
              ",hb=" + std::to_string(rb.winning_hypothesis_id));
  }

  // HYP-8: Multi-step relational reasoning + cycle/self-support guard
  {
    HypothesisEngine eng(base_cfg);
    ReasoningQuery q;
    q.step = 1;
    q.observation = make_vec({0.2, 0.2, 0.2, 0.2});
    q.target_query_subject = "node_a";
    q.target_query_goal = "node_d";
    q.relational_links = {
        {"node_a", "causes", "node_b", 0.9, "vsa", false},
        {"node_b", "causes", "node_c", 0.85, "vsa", false},
        {"node_c", "causes", "node_d", 0.8, "vsa", false},
    };
    const auto r_chain = eng.reason(q);

    ReasoningQuery q_cyc = q;
    q_cyc.target_query_goal = "unreachable";
    q_cyc.relational_links = {
        {"node_a", "implies", "node_b", 0.9, "vsa", false},
        {"node_b", "implies", "node_a", 0.9, "vsa", false},
    };
    const auto r_cyc = eng.reason(q_cyc);
    check(r_chain.relational_conclusion == "node_d" && r_chain.relational_hops_used == 3 &&
              !r_chain.cycle_detected && r_cyc.cycle_detected && r_cyc.relational_hops_used <= 2,
          "HYP-8", "Multi-step relational chain solves 3-hop query & halts circular cycle",
          "hops=" + std::to_string(r_chain.relational_hops_used) +
              ",chain_conf=" + std::to_string(r_chain.relational_chain_confidence));
  }

  // HYP-9: Out-of-distribution detection across 5 seeds
  {
    int ood_hits = 0;
    for (int s = 0; s < 5; ++s) {
      HypothesisEngineConfig cfg = base_cfg;
      cfg.seed = 6390ULL + static_cast<std::uint64_t>(s) * 31ULL;
      HypothesisEngine eng(cfg);
      DeterministicRng rng(cfg.seed);
      for (int t = 0; t < 16; ++t) {
        Vector x = make_vec({rng.normal(0.0, 0.5), rng.normal(0.0, 0.5),
                             rng.normal(0.0, 0.5), rng.normal(0.0, 0.5)});
        Vector y = make_vec({x[0], x[1], x[2], x[3]});
        eng.observe_outcome(static_cast<std::uint64_t>(t + 1), x, y,
                            "s_" + std::to_string(t), "g_" + std::to_string(t), 0.95);
      }
      ReasoningQuery q;
      q.step = 20;
      q.observation = make_vec({15.0, -14.0, 12.0, -11.0});
      const auto r = eng.reason(q);
      if (r.ood_detected && r.decision == AbstentionDecision::OutOfDistribution) {
        ++ood_hits;
      }
    }
    check(ood_hits == 5, "HYP-9", "OOD observations detected 5/5 seeds",
          "hits=" + std::to_string(ood_hits) + "/5");
  }

  // HYP-10: Self-falsification rejects hypothesis after repeated contradicting independent evidence
  {
    HypothesisEngine eng(base_cfg);
    const Vector x = make_vec({1.0, 0.0, 0.0, 0.0});
    const auto h_bad = eng.create_hypothesis_from_observation(
        x, make_vec({3.0, 0.0, 0.0, 0.0}), 1, "bad_init", "s0", 0, 0.7);
    for (int t = 0; t < 6; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(t + 2),
                          make_vec({1.0 + 0.04 * t, 0.0, 0.0, 0.0}),
                          make_vec({-3.0 - 0.1 * t, 0.0, 0.0, 0.0}),
                          "indep_" + std::to_string(t), "g_" + std::to_string(t), 1.0, true);
    }
    bool bad_rejected = false;
    for (const auto& h : eng.hypotheses()) {
      if (h.id == h_bad && h.status == HypothesisStatus::Rejected) bad_rejected = true;
    }
    check(bad_rejected && eng.rejected_hypothesis_count() >= 1,
          "HYP-10", "Self-falsification rejects repeatedly contradicted hypothesis");
  }

  // CORR-1: Correlation discounting prevents double-counting correlated reports
  {
    HypothesisEngine eng_corr(base_cfg);
    auto cfg_nocorr = base_cfg;
    cfg_nocorr.enable_correlation_discount = false;
    HypothesisEngine eng_nocorr(cfg_nocorr);
    const Vector x = make_vec({0.5, 0.5, 0.0, 0.0});
    const Vector y = make_vec({1.0, 1.0, 0.0, 0.0});
    const auto hc = eng_corr.create_hypothesis_from_observation(x, y, 1, "c", "s", 0, 0.5);
    const auto hn = eng_nocorr.create_hypothesis_from_observation(x, y, 1, "n", "s", 0, 0.5);
    for (int t = 0; t < 10; ++t) {
      eng_corr.observe_outcome(static_cast<std::uint64_t>(t + 2), x, y,
                               "same_sensor", "same_group", 0.9);
      eng_nocorr.observe_outcome(static_cast<std::uint64_t>(t + 2), x, y,
                                 "same_sensor", "same_group", 0.9);
    }
    double ec = 0.0, en = 0.0;
    for (const auto& h : eng_corr.hypotheses()) if (h.id == hc) ec = h.effective_support_n;
    for (const auto& h : eng_nocorr.hypotheses()) if (h.id == hn) en = h.effective_support_n;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2) << "discounted=" << ec << ",undiscounted=" << en;
    check(ec < en * 0.35, "CORR-1",
          "10 correlated reports heavily discounted vs naive sum", oss.str());
  }

  // DUP-1: Duplicate evidence at same (source, step, obs, outcome) blocked
  {
    HypothesisEngine eng(base_cfg);
    const Vector x = make_vec({0.4, 0.4, 0.0, 0.0});
    const Vector y = make_vec({0.8, 0.8, 0.0, 0.0});
    eng.create_hypothesis_from_observation(x, y, 1, "d", "s", 0, 0.5);
    eng.observe_outcome(5, x, y, "sensor_x", "grp_x", 0.9);
    eng.observe_outcome(5, x, y, "sensor_x", "grp_x", 0.9);
    check(eng.total_duplicates_blocked() >= 1, "DUP-1",
          "Identical evidence submission blocked from double-counting",
          "blocked=" + std::to_string(eng.total_duplicates_blocked()));
  }

  // DIAG-1: All 10 Stage 6.3 diagnostic events emitted + bit-exact OFF == TRACE determinism
  {
    auto run_agent = [](bool with_trace, std::set<std::string>& seen_events) {
      engine::RedQueenConfig rcfg;
      rcfg.obs_dim = 4;
      rcfg.target_dim = 4;
      rcfg.seed = 6363ULL;
      engine::RedQueenAgent ag(rcfg);
      diag::DiagnosticSession ds;
      if (with_trace) {
        diag::DiagConfig dc;
        dc.global_level = diag::DiagLevel::TRACE;
        dc.sink = diag::OutputSink::MemoryRing;
        const auto fp = core::ExperimentFingerprint::capture(
            "stage6_3_diag", "trace", "det", {6363ULL});
        ds.begin_session(dc, fp, 6363ULL);
        ag.attach_diagnostics(&ds);
      }

      const Vector x = make_vec({1.0, 0.0, 0.0, 0.0});
      const Vector y1 = make_vec({1.5, 0.0, 0.0, 0.0});
      const Vector y2 = make_vec({-2.5, 0.0, 0.0, 0.0});
      // Generate + support + balanced ambiguity + conflict + falsification + revision + rejection
      ag.evaluate_hypothesis_outcome(x, y1, "s1", "g1", 0.95);
      ag.evaluate_hypothesis_outcome(make_vec({1.05, 0.0, 0.0, 0.0}),
                                     make_vec({1.54, 0.0, 0.0, 0.0}),
                                     "s1b", "g1b", 0.95);  // genuinely independent supporting obs
      ag.register_relation_checked("ent_a", "rel", "ent_b", 0.9, "verified");
      ag.register_relation_checked("ent_a", "rel", "ent_alt", 0.9, "verified");
      const auto r_amb = ag.reason_about(x, {}, "ent_a", "ent_b");  // emits hypothesis.ambiguous
      // Conflict + falsification + revision + rejection
      ag.evaluate_hypothesis_outcome(make_vec({1.02, 0.0, 0.0, 0.0}),
                                     make_vec({-2.5, 0.0, 0.0, 0.0}), "s3", "g3", 0.95, true);
      ag.evaluate_hypothesis_outcome(make_vec({1.06, 0.0, 0.0, 0.0}),
                                     make_vec({-2.6, 0.0, 0.0, 0.0}), "s4", "g4", 0.95, true);
      ag.evaluate_hypothesis_outcome(make_vec({1.10, 0.0, 0.0, 0.0}),
                                     make_vec({-2.7, 0.0, 0.0, 0.0}), "s5", "g5", 0.95, true);
      const auto r = ag.reason_about(x, {}, "ent_a", "ent_b");
      // Trigger abstention via OOD
      const auto r_ood = ag.reason_about(make_vec({20.0, -20.0, 20.0, -20.0}));
      (void)r_amb;

      if (with_trace) {
        const auto evs = ds.events_snapshot();
        for (const auto& e : evs) {
          seen_events.insert(e.event_type);
        }
        ds.end_session();
      }
      std::ostringstream sig;
      sig << r.winning_hypothesis_id << ":" << static_cast<int>(r.decision) << ":"
          << r.winning_confidence << ":" << static_cast<int>(r_ood.decision) << ":"
          << ag.hypothesis_engine().active_hypothesis_count() << ":"
          << ag.hypothesis_engine().rejected_hypothesis_count();
      return sig.str();
    };

    std::set<std::string> dummy, events;
    const std::string off_sig = run_agent(false, dummy);
    const std::string trc_sig = run_agent(true, events);
    const std::vector<std::string> required = {
        "hypothesis.generated", "hypothesis.updated", "hypothesis.rejected",
        "hypothesis.ambiguous", "hypothesis.conflict_detected",
        "evidence.supported", "evidence.contradicted",
        "reasoning.step_completed", "reasoning.abstained", "reasoning.revised"};
    std::size_t hit = 0;
    std::string missing;
    for (const auto& req : required) {
      if (events.count(req) > 0) ++hit;
      else missing += req + " ";
    }
    check(off_sig == trc_sig && hit == required.size(), "DIAG-1",
          "OFF == TRACE bit-exact parity & all 10 Stage 6.3 diag events emitted",
          "events=" + std::to_string(hit) + "/10" + (missing.empty() ? "" : " missing=" + missing));
  }

  // 10-way Causal Ablation Matrix
  std::cout << "\n=== Stage 6.3: 10-Way Causal Ablation Matrix ===\n";
  std::vector<AblationResult> ablations;
  auto add_abl = [&](const std::string& label, auto mutate) {
    HypothesisEngineConfig c = base_cfg;
    mutate(c);
    const auto r = run_ablation_profile(label, c, 63001ULL);
    std::cout << "  [" << std::setw(24) << r.name << "] clean=" << std::fixed
              << std::setprecision(2) << r.clean_acc
              << " noise_abs=" << r.correct_abstain_noise
              << " ood_abs=" << r.correct_abstain_ood
              << " ambig_abs=" << r.correct_abstain_ambig
              << " false_conf=" << r.false_confidence_rate
              << " brier=" << r.brier
              << " corr_n=" << r.corr_eff_support
              << " rej=" << r.rejected_on_falsify
              << " mem_gen=" << r.mem_hint_hyps << "\n";
    ablations.push_back(r);
  };

  add_abl("full_integration", [](HypothesisEngineConfig&) {});
  add_abl("hyp_gen_off", [](HypothesisEngineConfig& c) { c.enable_generation = false; });
  add_abl("evidence_eval_off", [](HypothesisEngineConfig& c) { c.enable_evidence_eval = false; });
  add_abl("conflict_handling_off", [](HypothesisEngineConfig& c) { c.enable_conflict_handling = false; });
  add_abl("abstention_off", [](HypothesisEngineConfig& c) { c.enable_abstention = false; });
  add_abl("memory_retrieval_off", [](HypothesisEngineConfig& c) { c.enable_memory_retrieval = false; });
  add_abl("correlation_disc_off", [](HypothesisEngineConfig& c) { c.enable_correlation_discount = false; });
  add_abl("null_model_off", [](HypothesisEngineConfig& c) { c.enable_null_model = false; });
  add_abl("revision_off", [](HypothesisEngineConfig& c) { c.enable_revision = false; });
  add_abl("gen_on_no_mem_no_null", [](HypothesisEngineConfig& c) {
    c.enable_memory_retrieval = false;
    c.enable_null_model = false;
  });

  // Verify key causal effects of ablations
  const auto& full = ablations[0];
  const auto& no_gen = ablations[1];
  const auto& no_ev = ablations[2];
  const auto& no_abs = ablations[4];
  const auto& no_mem = ablations[5];
  const auto& no_corr = ablations[6];
  check(full.generated > 0 && no_gen.generated == 0,
        "ABL-1", "Turning off hypothesis generation eliminates dynamic hypotheses");
  check(full.rejected_on_falsify >= 1 && no_ev.rejected_on_falsify == 0,
        "ABL-2", "Turning off evidence evaluation eliminates falsification/rejection");
  check(full.correct_abstain_ood == 1.0 && no_abs.correct_abstain_ood == 0.0 &&
            no_abs.correct_abstain_noise == 0.0,
        "ABL-3", "Turning off abstention drops OOD & noise abstention to 0%");
  check(full.mem_hint_hyps >= 1 && no_mem.mem_hint_hyps == 0,
        "ABL-4", "Turning off memory retrieval removes memory-hint hypothesis formation");
  check(full.corr_eff_support < no_corr.corr_eff_support * 0.35,
        "ABL-5", "Turning off correlation discount causes severe evidence inflation");

  // Save fingerprinted JSON report
  const auto fp = core::ExperimentFingerprint::capture(
      "stage6_3_reasoning", "hyp_engine_default", "deterministic", {63001ULL, 6363ULL});
  const std::string out_path = resolve_logs_path("stage6_3_reasoning_results.json");
  std::ofstream ofs(out_path);
  if (ofs.is_open()) {
    ofs << "{\n";
    ofs << "  " << fp.to_json() << ",\n";
    ofs << "  \"passed\": " << g_passed << ",\n";
    ofs << "  \"failed\": " << g_failed << ",\n";
    ofs << "  \"ablations\": [\n";
    for (std::size_t i = 0; i < ablations.size(); ++i) {
      const auto& a = ablations[i];
      ofs << "    {\"name\":\"" << a.name
          << "\",\"clean_acc\":" << std::fixed << std::setprecision(4) << a.clean_acc
          << ",\"correct_abstain_noise\":" << a.correct_abstain_noise
          << ",\"correct_abstain_ood\":" << a.correct_abstain_ood
          << ",\"correct_abstain_ambig\":" << a.correct_abstain_ambig
          << ",\"false_confidence_rate\":" << a.false_confidence_rate
          << ",\"brier\":" << a.brier
          << ",\"corr_eff_support\":" << a.corr_eff_support
          << ",\"rejected_on_falsify\":" << a.rejected_on_falsify
          << ",\"generated\":" << a.generated
          << ",\"mem_hint_hyps\":" << a.mem_hint_hyps << "}"
          << (i + 1 < ablations.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
  }

  std::cout << "\nStage 6.3 Summary: " << g_passed << "/" << (g_passed + g_failed)
            << " passed, " << g_failed << " failed.\n";
  return g_failed == 0 ? 0 : 1;
}
