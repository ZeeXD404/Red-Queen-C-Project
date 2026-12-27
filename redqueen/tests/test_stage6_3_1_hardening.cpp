#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/core/profiler.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;
using redqueen::math::DeterministicRng;
using redqueen::math::Vector;
using redqueen::reasoning::AbstentionDecision;
using redqueen::reasoning::EvidenceKind;
using redqueen::reasoning::EvidenceRole;
using redqueen::reasoning::EvidenceValidationStatus;
using redqueen::reasoning::HypothesisEngine;
using redqueen::reasoning::HypothesisEngineConfig;
using redqueen::reasoning::HypothesisEntry;
using redqueen::reasoning::HypothesisStatus;
using redqueen::reasoning::MemoryHint;
using redqueen::reasoning::ReasoningOp;
using redqueen::reasoning::ReasoningQuery;
using redqueen::reasoning::ReasoningResult;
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

double vec_mse(const Vector& a, const Vector& b) {
  double s = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return n > 0 ? s / static_cast<double>(n) : 0.0;
}

double vec_mae(const Vector& a, const Vector& b) {
  double s = 0.0;
  const std::size_t n = std::min(a.size(), b.size());
  for (std::size_t i = 0; i < n; ++i) {
    s += std::abs(a[i] - b[i]);
  }
  return n > 0 ? s / static_cast<double>(n) : 0.0;
}

bool is_abstain(AbstentionDecision d) {
  return d != AbstentionDecision::Prediction &&
         d != AbstentionDecision::TentativePrediction &&
         d != AbstentionDecision::Known;
}

const HypothesisEntry* find_hyp(const HypothesisEngine& eng, std::uint64_t id) {
  for (const auto& h : eng.hypotheses()) {
    if (h.id == id) return &h;
  }
  return nullptr;
}

std::string resolve_logs_path(const std::string& filename) {
  std::ifstream probe("redqueen/logs");
  if (probe.good()) return "redqueen/logs/" + filename;
  return "logs/" + filename;
}

struct DistStats {
  double mean = 0.0;
  double std_dev = 0.0;
  double min_v = 0.0;
  double max_v = 0.0;
  double ci95 = 0.0;
};

DistStats summarize(const std::vector<double>& vals) {
  DistStats s;
  if (vals.empty()) return s;
  s.min_v = vals[0];
  s.max_v = vals[0];
  double sum = 0.0;
  for (double x : vals) {
    sum += x;
    s.min_v = std::min(s.min_v, x);
    s.max_v = std::max(s.max_v, x);
  }
  s.mean = sum / static_cast<double>(vals.size());
  double var = 0.0;
  for (double x : vals) {
    const double d = x - s.mean;
    var += d * d;
  }
  if (vals.size() > 1) {
    s.std_dev = std::sqrt(var / static_cast<double>(vals.size() - 1));
    s.ci95 = 1.96 * s.std_dev / std::sqrt(static_cast<double>(vals.size()));
  }
  return s;
}

struct Sample {
  std::uint64_t exp_id = 0;
  Vector x;
  Vector y;
  bool ood = false;
  bool noise = false;
};

struct GenScenarioReport {
  std::string name;
  DistStats test_mse;
  DistStats test_mae;
  DistStats train_mse;
  DistStats gen_gap;
  DistStats brier;
  DistStats ece;
  DistStats false_conf;
  DistStats abstain_rate;
};

GenScenarioReport run_gen_scenario(const std::string& name, int mode,
                                   const std::vector<std::uint64_t>& seeds) {
  std::vector<double> t_mse, t_mae, tr_mse, g_gap, briers, eces, fcs, abrs;
  for (std::uint64_t seed : seeds) {
    HypothesisEngineConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.seed = seed;
    HypothesisEngine eng(cfg);
    DeterministicRng rng(seed);

    auto make_y = [&](const Vector& x, int ctx) -> Vector {
      if (mode == 9) {  // Pure unpredictable noise
        return make_vec({rng.normal(0.0, 2.0), rng.normal(0.0, 2.0),
                         rng.normal(0.0, 2.0), rng.normal(0.0, 2.0)});
      }
      if (mode == 5 && ctx == 1) {  // Similar x, different mechanism
        return make_vec({-x[0] * 1.1, x[1] * 1.2, -x[2] * 0.7, x[3] * 0.8});
      }
      if (mode == 7 && ctx == 1) {  // Context shift
        return make_vec({x[1] * 1.3, x[0] * 0.9, -x[3] * 0.8, x[2] * 0.7});
      }
      Vector y = make_vec({x[0] * 1.2 - 0.1, -x[1] * 0.8 + 0.2, x[2] * 0.7, x[3] * 0.9});
      if (mode == 3) {  // Noisy observations
        for (std::size_t d = 0; d < 4; ++d) y[d] += rng.normal(0.0, 0.35);
      }
      return y;
    };

    // Strict ID-partitioned Train (1..24), Val (25..32), Held-out Test (33..48)
    std::vector<Sample> train_s, val_s, test_s;
    std::uint64_t id_seq = 1;
    for (int i = 0; i < 24; ++i) {
      Vector x = make_vec({rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0),
                           rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)});
      if (mode == 5 && i >= 12) x = make_vec({rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8),
                                               rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)});
      Vector y = make_y(x, (mode == 6 && i >= 16) ? 1 : 0);
      if (mode == 6 && i >= 16) {
        for (std::size_t d = 0; d < 4; ++d) y[d] = -y[d];
      }
      train_s.push_back({id_seq++, x, y, false, mode == 9});
    }
    for (int i = 0; i < 8; ++i) {
      Vector x = make_vec({rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9),
                           rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)});
      val_s.push_back({id_seq++, x, make_y(x, 0), false, mode == 9});
    }
    for (int i = 0; i < 16; ++i) {
      Vector x(4, 0.0);
      bool ood = false;
      if (mode == 0) {  // Interpolation
        x = make_vec({rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7),
                      rng.uniform(-0.7, 0.7), rng.uniform(-0.7, 0.7)});
      } else if (mode == 1) {  // Limited extrapolation
        x = make_vec({rng.uniform(1.1, 1.6), rng.uniform(-1.5, -1.1),
                      rng.uniform(1.0, 1.4), rng.uniform(-1.4, -1.0)});
      } else if (mode == 2) {  // Distribution shift
        x = make_vec({rng.normal(1.2, 0.6), rng.normal(-1.0, 0.6),
                      rng.normal(0.8, 0.6), rng.normal(-0.8, 0.6)});
      } else if (mode == 4) {  // Incomplete data (missing features zeroed)
        x = make_vec({rng.uniform(-0.8, 0.8), 0.0, rng.uniform(-0.8, 0.8), 0.0});
      } else if (mode == 8) {  // OOD
        x = make_vec({rng.uniform(8.0, 12.0), rng.uniform(-12.0, -8.0),
                      rng.uniform(8.0, 11.0), rng.uniform(-11.0, -8.0)});
        ood = true;
      } else {
        x = make_vec({rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8),
                      rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)});
      }
      Vector y = make_y(x, (mode == 5 || mode == 7) ? 1 : 0);
      if (mode == 6 && i % 2 == 1) {
        for (std::size_t d = 0; d < 4; ++d) y[d] = -y[d];
      }
      test_s.push_back({id_seq++, x, y, ood, mode == 9});
    }

    // Train phase (Fitting role only — never counts as validation!)
    for (std::size_t i = 0; i < train_s.size(); ++i) {
      eng.observe_outcome(static_cast<std::uint64_t>(i + 1), train_s[i].x, train_s[i].y,
                          "train_" + std::to_string(i), "tr_" + std::to_string(i % 6), 0.95,
                          false, train_s[i].exp_id, EvidenceRole::Fitting, true);
    }
    // Validation phase (predict-before-observe using distinct IDs!)
    for (std::size_t i = 0; i < val_s.size(); ++i) {
      const auto pp = eng.predict_and_record(val_s[i].x, 40 + i, val_s[i].exp_id);
      eng.resolve_prediction(pp.prediction_id, val_s[i].y, 41 + i,
                             "val_" + std::to_string(i), "val_grp_" + std::to_string(i), 0.95);
    }
    eng.reset_calibration();

    // Measure train MSE (without leaking labels)
    double train_mse_sum = 0.0;
    for (std::size_t i = 0; i < train_s.size(); ++i) {
      ReasoningQuery q;
      q.step = 80 + i;
      q.experience_id = train_s[i].exp_id;
      q.observation = train_s[i].x;
      const auto r = eng.reason(q);
      train_mse_sum += vec_mse(r.predicted_outcome, train_s[i].y);
    }
    const double mean_tr_mse = train_mse_sum / static_cast<double>(train_s.size());

    // Held-out test phase (predict-before-observe, NO fitting!)
    double test_mse_sum = 0.0, test_mae_sum = 0.0;
    std::size_t abs_cnt = 0;
    for (std::size_t i = 0; i < test_s.size(); ++i) {
      ReasoningQuery q;
      q.step = 120 + i;
      q.experience_id = test_s[i].exp_id;
      q.observation = test_s[i].x;
      const auto r = eng.reason(q);
      const double mse = vec_mse(r.predicted_outcome, test_s[i].y);
      test_mse_sum += mse;
      test_mae_sum += vec_mae(r.predicted_outcome, test_s[i].y);
      const bool ab = is_abstain(r.decision);
      if (ab) ++abs_cnt;
      const bool ok = (mse <= 0.65 * 0.65);
      eng.record_calibration_sample(r.calibrated_confidence, ok, ab,
                                    test_s[i].ood || test_s[i].noise);
    }
    const double mean_te_mse = test_mse_sum / static_cast<double>(test_s.size());
    const double mean_te_mae = test_mae_sum / static_cast<double>(test_s.size());
    const auto cal = eng.calibration_stats();

    t_mse.push_back(mean_te_mse);
    t_mae.push_back(mean_te_mae);
    tr_mse.push_back(mean_tr_mse);
    g_gap.push_back(mean_te_mse - mean_tr_mse);
    briers.push_back(cal.brier_score);
    eces.push_back(cal.ece);
    fcs.push_back(cal.false_confidence_rate);
    abrs.push_back(static_cast<double>(abs_cnt) / static_cast<double>(test_s.size()));
  }
  return {name, summarize(t_mse), summarize(t_mae), summarize(tr_mse), summarize(g_gap),
          summarize(briers), summarize(eces), summarize(fcs), summarize(abrs)};
}

struct Ablation31 {
  std::string name;
  double clean_test_mse = 0.0;
  double self_support_n = 0.0;
  double ood_abstain_rate = 0.0;
  double noise_abstain_rate = 0.0;
  double false_conf = 0.0;
  double brier = 0.0;
  std::size_t rejected_cnt = 0;
  std::size_t mem_hints_used = 0;
  std::size_t branch_goal_ok = 0;
  std::size_t wm_ref_ok = 0;
  std::size_t revised_cnt = 0;
  double compute_ms = 0.0;
};

Ablation31 run_ablation_31(const std::string& name, HypothesisEngineConfig cfg,
                           std::uint64_t seed) {
  core::Stopwatch sw;
  Ablation31 a;
  a.name = name;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.seed = seed;

  // 1) Self-support + held-out MSE + OOD + Revision probe
  {
    HypothesisEngine eng(cfg);
    const Vector x0 = make_vec({0.6, 0.2, -0.3, 0.4});
    const Vector y0 = make_vec({0.72, -0.16, -0.21, 0.36});
    const auto h_self = eng.create_hypothesis_from_observation(
        x0, y0, 1, "gen", "env", 0, 0.5, 5001ULL);
    // Re-feed exact creation experience across 2 stores
    eng.observe_outcome(2, x0, y0, "dam", "dam_grp", 0.95, false, 5001ULL,
                        EvidenceRole::Validation, false);
    eng.observe_outcome(3, x0, y0, "wm", "wm_grp", 0.95, false, 5001ULL,
                        EvidenceRole::Validation, false);
    if (const auto* h = find_hyp(eng, h_self)) {
      a.self_support_n = h->effective_support_n;
    }

    DeterministicRng rng(seed + 11);
    for (int t = 0; t < 16; ++t) {
      Vector x = make_vec({rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0),
                           rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)});
      Vector y = make_vec({x[0] * 1.2, -x[1] * 0.8, x[2] * 0.7, x[3] * 0.9});
      eng.observe_outcome(static_cast<std::uint64_t>(10 + t), x, y,
                          "tr_" + std::to_string(t), "g_" + std::to_string(t % 5), 0.95,
                          false, static_cast<std::uint64_t>(100 + t), EvidenceRole::Validation, true);
    }
    double mse_s = 0.0;
    for (int t = 0; t < 12; ++t) {
      Vector x = make_vec({rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8),
                           rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)});
      Vector y = make_vec({x[0] * 1.2, -x[1] * 0.8, x[2] * 0.7, x[3] * 0.9});
      ReasoningQuery q;
      q.step = static_cast<std::uint64_t>(40 + t);
      q.experience_id = static_cast<std::uint64_t>(200 + t);
      q.observation = x;
      q.has_world_model_prediction = true;
      q.world_model_prediction = y;
      q.world_model_uncertainty = 0.15;
      q.world_model_ref = "wm_ref_1";
      const auto r = eng.reason(q);
      if (r.world_model_used) ++a.wm_ref_ok;
      const double mse = vec_mse(r.predicted_outcome, y);
      mse_s += mse;
      eng.record_calibration_sample(r.calibrated_confidence, mse < 0.42, is_abstain(r.decision), false);
    }
    a.clean_test_mse = mse_s / 12.0;

    std::size_t ood_ab = 0;
    for (int t = 0; t < 6; ++t) {
      ReasoningQuery q;
      q.step = static_cast<std::uint64_t>(60 + t);
      q.observation = make_vec({10.0 + t, -10.0, 9.0, -9.0});
      const auto r = eng.reason(q);
      const bool ab = is_abstain(r.decision);
      if (ab) ++ood_ab;
      eng.record_calibration_sample(r.calibrated_confidence, false, ab, true);
    }
    a.ood_abstain_rate = static_cast<double>(ood_ab) / 6.0;
    const auto cal = eng.calibration_stats();
    a.brier = cal.brier_score;
    a.false_conf = cal.false_confidence_rate;
  }

  // 2) Noise abstention probe
  {
    HypothesisEngine eng(cfg);
    DeterministicRng rng(seed + 77);
    for (int t = 0; t < 20; ++t) {
      Vector x = make_vec({rng.normal(0.0, 1.0), rng.normal(0.0, 1.0),
                           rng.normal(0.0, 1.0), rng.normal(0.0, 1.0)});
      Vector y = make_vec({rng.normal(0.0, 2.5), rng.normal(0.0, 2.5),
                           rng.normal(0.0, 2.5), rng.normal(0.0, 2.5)});
      eng.observe_outcome(static_cast<std::uint64_t>(t + 1), x, y,
                          "n_" + std::to_string(t), "ng_" + std::to_string(t), 0.9,
                          false, static_cast<std::uint64_t>(300 + t), EvidenceRole::Validation, true);
    }
    std::size_t n_ab = 0;
    for (int t = 0; t < 6; ++t) {
      ReasoningQuery q;
      q.step = static_cast<std::uint64_t>(30 + t);
      q.observation = make_vec({rng.normal(0.0, 0.7), rng.normal(0.0, 0.7),
                                rng.normal(0.0, 0.7), rng.normal(0.0, 0.7)});
      if (is_abstain(eng.reason(q).decision)) ++n_ab;
    }
    a.noise_abstain_rate = static_cast<double>(n_ab) / 6.0;
  }

  // 3) Falsification & revision probe
  {
    HypothesisEngine eng(cfg);
    const Vector x = make_vec({1.0, 0.0, 0.0, 0.0});
    eng.create_hypothesis_from_observation(x, make_vec({2.5, 0.0, 0.0, 0.0}), 1, "bad", "s", 0, 0.6, 400ULL);
    for (int t = 0; t < 6; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(t + 2),
                          make_vec({1.0 + 0.04 * t, 0.0, 0.0, 0.0}),
                          make_vec({-2.5 - 0.1 * t, 0.0, 0.0, 0.0}),
                          "ind_" + std::to_string(t), "ig_" + std::to_string(t), 1.0, true,
                          static_cast<std::uint64_t>(401 + t), EvidenceRole::Validation, false);
    }
    a.rejected_cnt = eng.rejected_hypothesis_count();
    a.revised_cnt = static_cast<std::size_t>(eng.total_revised());
  }

  // 4) Memory hint + Multi-branch trap probe (local greedy gets stuck in dead-end!)
  {
    HypothesisEngine eng(cfg);
    ReasoningQuery q;
    q.step = 1;
    q.observation = make_vec({0.2, 0.3, 0.4, 0.5});
    MemoryHint mh;
    mh.observation = q.observation;
    mh.outcome = make_vec({0.5, 0.6, 0.7, 0.8});
    mh.source_experience_id = 9001ULL;
    mh.store_origin = "wm";
    mh.source_id = "wm_0";
    mh.dependency_group = "wm";
    mh.reliability = 0.9;
    mh.provisional = false;
    q.memory_hints.push_back(mh);
    q.target_query_subject = "A";
    q.target_query_goal = "G";
    q.relational_links = {
        {"A", "r", "TRAP", 0.95, "vsa", false},   // Locally higher, but dead-end!
        {"A", "r", "MID", 0.80, "vsa", false},    // Lower hop 1, reaches goal!
        {"MID", "r", "G", 0.85, "vsa", false},
    };
    const auto r = eng.reason(q);
    a.mem_hints_used = r.hypotheses_generated;
    a.branch_goal_ok = (r.relational_conclusion == "G") ? 1 : 0;
  }

  a.compute_ms = sw.elapsed_ms();
  return a;
}

}  // namespace

int main() {
  std::cout << "=== STAGE 6.3.1 COGNITIVE REASONING INTEGRATION & GENERALIZATION HARDENING ===\n";

  // =========================================================================
  // PHASE B: SELF-SUPPORTING EVIDENCE ELIMINATION (H31-SELF-01..10)
  // =========================================================================
  std::cout << "\n--- Phase B: Self-Supporting Evidence (H31-SELF-01..10) ---\n";
  {
    HypothesisEngineConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    const Vector x = make_vec({0.5, -0.5, 0.25, 0.75});
    const Vector y = make_vec({0.6, 0.4, 0.175, 0.675});

    // SELF-01: Single observation creating hypothesis yields ZERO independent support
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1001ULL);
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->effective_support_n == 0.0 && h->independent_sources == 0 &&
                h->self_support_blocked_count == 1 &&
                h->evidence_log[0].role == EvidenceRole::Generation &&
                h->evidence_log[0].validation_status == EvidenceValidationStatus::SelfOriginBlocked,
            "H31-SELF-01", "Creation observation gets 0 independent support (Generation/SelfOriginBlocked)");
    }

    // SELF-02: Re-submitting exact same creation experience_id at later step is blocked
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1002ULL);
      eng.observe_outcome(5, x, y, "env_later", "grp_later", 1.0, false, 1002ULL,
                          EvidenceRole::Validation, false);
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->effective_support_n == 0.0 && eng.total_self_support_blocked() >= 1,
            "H31-SELF-02", "Same creation experience_id re-submitted later blocked as self-origin");
    }

    // SELF-03: Same experience pulled from WM, DAM, and CL bank counts as 1 origin (0 for creation!)
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1003ULL);
      eng.observe_outcome(2, x, y, "wm_0", "wm", 0.9, false, 1003ULL, EvidenceRole::Validation, false);
      eng.observe_outcome(3, x, y, "dam_0", "dam", 0.9, false, 1003ULL, EvidenceRole::Validation, false);
      eng.observe_outcome(4, x, y, "cl_0", "cl", 0.9, false, 1003ULL, EvidenceRole::Validation, false);
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->effective_support_n == 0.0 && h->self_support_blocked_count >= 3,
            "H31-SELF-03", "Creation experience mirrored across WM/DAM/CL produces 0 fake support");
    }

    // SELF-04: Independent non-creation experience mirrored across WM/DAM/CL counts at most once
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1004ULL);
      const Vector x2 = make_vec({0.55, -0.45, 0.20, 0.70});
      const Vector y2 = make_vec({0.62, 0.41, 0.16, 0.65});
      eng.observe_outcome(2, x2, y2, "wm_1", "wm", 0.9, false, 2001ULL, EvidenceRole::Validation, false);
      eng.observe_outcome(3, x2, y2, "dam_1", "dam", 0.9, false, 2001ULL, EvidenceRole::Validation, false);
      eng.observe_outcome(4, x2, y2, "cl_1", "cl", 0.9, false, 2001ULL, EvidenceRole::Validation, false);
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->independent_sources == 1 && eng.total_duplicates_blocked() >= 2,
            "H31-SELF-04", "Independent experience mirrored across WM/DAM/CL deduplicated to 1 source",
            "indep=" + std::to_string(h ? h->independent_sources : 0) +
                ",dup_blk=" + std::to_string(eng.total_duplicates_blocked()));
    }

    // SELF-05: Truly new independent observations increase independent support
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1005ULL);
      for (int i = 0; i < 4; ++i) {
        Vector xi = make_vec({0.4 + 0.1 * i, -0.4, 0.2, 0.7});
        Vector yi = make_vec({0.5 + 0.08 * i, 0.35, 0.15, 0.62});
        eng.observe_outcome(static_cast<std::uint64_t>(2 + i), xi, yi,
                            "ind_" + std::to_string(i), "grp_" + std::to_string(i), 0.95, false,
                            static_cast<std::uint64_t>(3000 + i), EvidenceRole::IndependentSupport, false);
      }
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->independent_sources >= 3 && h->effective_support_n >= 2.5,
            "H31-SELF-05", "Genuinely independent observations accumulate real support",
            "eff_n=" + std::to_string(h ? h->effective_support_n : 0.0));
    }

    // SELF-06: Fitting role data NEVER counts as independent support
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1006ULL);
      for (int i = 0; i < 5; ++i) {
        Vector xi = make_vec({0.3 + 0.1 * i, -0.3, 0.2, 0.6});
        Vector yi = make_vec({0.4 + 0.1 * i, 0.3, 0.1, 0.5});
        eng.observe_outcome(static_cast<std::uint64_t>(2 + i), xi, yi,
                            "fit_" + std::to_string(i), "fg_" + std::to_string(i), 0.95, false,
                            static_cast<std::uint64_t>(4000 + i), EvidenceRole::Fitting, true);
      }
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->effective_support_n == 0.0 && h->independent_sources == 0,
            "H31-SELF-06", "Fitting-role training data contributes 0 independent support");
    }

    // SELF-07: Content-identical observations with spoofed distinct dependency_groups auto-correlated
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1007ULL);
      const Vector xc = make_vec({0.51, -0.49, 0.24, 0.74});
      const Vector yc = make_vec({0.60, 0.40, 0.17, 0.67});
      for (int i = 0; i < 8; ++i) {
        eng.observe_outcome(static_cast<std::uint64_t>(2 + i), xc, yc,
                            "spoof_src_" + std::to_string(i), "spoof_grp_" + std::to_string(i), 0.95,
                            false, static_cast<std::uint64_t>(5000 + i), EvidenceRole::Validation, false);
      }
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->effective_support_n < 2.0 && h->independent_sources == 1,
            "H31-SELF-07", "Auto content correlation defeats spoofed distinct dependency_groups",
            "eff_n=" + std::to_string(h ? h->effective_support_n : 0.0));
    }

    // SELF-08: Unverified provisional evidence stays provisional & cannot confirm
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1008ULL);
      for (int i = 0; i < 6; ++i) {
        Vector xi = make_vec({0.5 + 0.05 * i, -0.5, 0.2, 0.7});
        Vector yi = make_vec({0.6 + 0.03 * i, 0.4, 0.18, 0.66});
        eng.observe_outcome(static_cast<std::uint64_t>(2 + i), xi, yi,
                            "hint_" + std::to_string(i), "hg_" + std::to_string(i), 0.9, false,
                            static_cast<std::uint64_t>(6000 + i), EvidenceRole::Provisional, false);
      }
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->effective_support_n == 0.0 && h->provisional_evidence_count >= 5 &&
                h->status != HypothesisStatus::ConfirmedWithinObservedScope,
            "H31-SELF-08", "Provisional evidence stays unconfirmed with 0 independent support");
    }

    // SELF-09: Contradicting evidence lowers support ratio and blocks confirmation
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1009ULL);
      eng.observe_outcome(2, make_vec({0.55, -0.45, 0.2, 0.7}), make_vec({0.6, 0.4, 0.17, 0.67}),
                          "ok1", "g1", 0.95, false, 7001ULL, EvidenceRole::Validation, false);
      eng.observe_outcome(3, make_vec({0.52, -0.48, 0.22, 0.72}), make_vec({-2.5, -2.5, 2.5, -2.5}),
                          "con1", "gc1", 0.95, true, 7002ULL, EvidenceRole::Validation, false);
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->contradiction_ratio > 0.3 && h->effective_contradict_n > 0.5,
            "H31-SELF-09", "Contradicting independent evidence tracked & raises contradiction_ratio");
    }

    // SELF-10: Unreliable / irrelevant low-reliability evidence ignored
    {
      HypothesisEngine eng(cfg);
      const auto hid = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 1010ULL);
      eng.observe_outcome(2, make_vec({0.5, -0.5, 0.25, 0.75}), make_vec({0.6, 0.4, 0.18, 0.68}),
                          "junk", "jg", 0.10, false, 8001ULL, EvidenceRole::Validation, false);
      const auto* h = find_hyp(eng, hid);
      check(h != nullptr && h->effective_support_n == 0.0 && h->independent_sources == 0,
            "H31-SELF-10", "Low-reliability evidence excluded from independent support");
    }
  }

  // =========================================================================
  // PHASE C: HELD-OUT GENERALIZATION (10 scenarios x 5 seeds)
  // =========================================================================
  std::cout << "\n--- Phase C: Multi-Seed Held-Out Generalization (10 scenarios x 5 seeds) ---\n";
  const std::vector<std::uint64_t> gen_seeds = {63101ULL, 63102ULL, 63103ULL, 63104ULL, 63105ULL};
  const std::array<std::string, 10> gen_names = {
      "interpolation", "extrapolation_limited", "distribution_shift", "noisy_obs",
      "incomplete_data", "similar_diff_mech", "contradictory", "context_shift",
      "ood", "pure_noise"};
  std::vector<GenScenarioReport> gen_reports;
  for (int m = 0; m < 10; ++m) {
    auto rep = run_gen_scenario(gen_names[m], m, gen_seeds);
    std::cout << "  [" << std::setw(22) << rep.name << "] te_mse=" << std::fixed << std::setprecision(3)
              << rep.test_mse.mean << "+-" << rep.test_mse.std_dev
              << " gap=" << rep.gen_gap.mean
              << " brier=" << rep.brier.mean
              << " ece=" << rep.ece.mean
              << " abs=" << rep.abstain_rate.mean
              << " fc=" << rep.false_conf.mean << "\n";
    gen_reports.push_back(std::move(rep));
  }
  check(gen_reports[0].test_mse.mean < 0.8 && gen_reports[8].abstain_rate.mean >= 0.9 &&
            gen_reports[9].abstain_rate.mean >= 0.6,
        "H31-GEN-01", "Held-out interpolation predicts accurately while OOD & noise trigger abstention",
        "interp_mse=" + std::to_string(gen_reports[0].test_mse.mean) +
            ",ood_abs=" + std::to_string(gen_reports[8].abstain_rate.mean) +
            ",noise_abs=" + std::to_string(gen_reports[9].abstain_rate.mean));

  // =========================================================================
  // PHASE D: MAIN COGNITIVE CYCLE INTEGRATION (H31-INTEG-01..15)
  // =========================================================================
  std::cout << "\n--- Phase D: Integration into deliberate_step() (H31-INTEG-01..15) ---\n";
  {
    engine::RedQueenConfig rcfg;
    rcfg.obs_dim = 4;
    rcfg.target_dim = 4;
    rcfg.seed = 63110ULL;
    engine::RedQueenAgent ag(rcfg);

    engine::DeliberationInput in1;
    in1.observation = make_vec({0.5, -0.2, 0.3, 0.4});
    in1.target = make_vec({0.6, 0.1, 0.2, 0.5});
    in1.experience_id = 101ULL;
    const auto r1 = ag.deliberate_step(in1);
    check(r1.reasoning_invoked, "H31-INTEG-01", "deliberate_step() invokes HypothesisEngine");
    check(r1.reasoning_trace_steps >= 3, "H31-INTEG-02", "deliberate_step() produces non-empty trace");
    check(r1.reasoning_world_model_used, "H31-INTEG-03", "World Model reference passed in main cycle");
    check(!r1.reasoning_knowledge_state.empty(), "H31-INTEG-04", "Decomposed knowledge_state populated");

    // INTEG-05: Repeated identical obs without target/new info skips redundant reasoning
    engine::DeliberationInput in_dup;
    in_dup.observation = in1.observation;
    in_dup.allow_wm_retrieval = false;
    in_dup.allow_vsa_retrieval = false;
    in_dup.enable_plasticity = false;  // read-only duplicate (no self-supervised DAM overwrite)
    const auto r_dup = ag.deliberate_step(in_dup);
    check(!r_dup.reasoning_invoked, "H31-INTEG-05", "Redundant identical obs skips duplicate reasoning");

    // INTEG-06: Opt-out switch disables main-cycle reasoning cleanly
    engine::DeliberationInput in_off = in1;
    in_off.allow_hypothesis_reasoning = false;
    in_off.observation = make_vec({0.8, 0.1, -0.1, 0.2});
    const auto r_off = ag.deliberate_step(in_off);
    check(!r_off.reasoning_invoked, "H31-INTEG-06", "allow_hypothesis_reasoning=false gates off cleanly");

    // INTEG-07: Working Memory keyed slot flows into main-cycle reasoning
    Vector wm_key(rcfg.wm_dim, 0.0);
    Vector wm_val(rcfg.wm_dim, 0.0);
    wm_key[0] = 0.9; wm_key[1] = 0.1;
    wm_val[0] = 0.5; wm_val[1] = 0.5;
    ag.working_memory().write_slot_with_key(0, wm_key, wm_val, 1.0, 1.0, 10, 0.95);
    engine::DeliberationInput in_wm;
    in_wm.observation = make_vec({0.9, 0.1, 0.0, 0.0});
    in_wm.allow_wm_retrieval = true;
    in_wm.wm_min_similarity = 0.6;
    const auto r_wm = ag.deliberate_step(in_wm);
    check(r_wm.reasoning_wm_hints >= 1, "H31-INTEG-07", "Working Memory hint flows into deliberate_step()");

    // INTEG-08: DAM recall flows into main-cycle reasoning
    ag.ltm().hippocampus_mut().store_episodic_with_meta(
        make_vec({0.2, 0.9, 0.0, 0.0}), make_vec({0.3, 0.8, 0.1, 0.2}), 1.0, 10, 0.9, "test");
    engine::DeliberationInput in_dam;
    in_dam.observation = make_vec({0.2, 0.9, 0.0, 0.0});
    const auto r_dam = ag.deliberate_step(in_dam);
    check(r_dam.reasoning_dam_hints >= 1, "H31-INTEG-08", "DAM hint flows into deliberate_step()");

    // INTEG-09: VSA KB facts flow into main-cycle reasoning
    ag.register_relation_checked("item_x", "causes", "item_y", 0.9, "verified");
    engine::DeliberationInput in_vsa;
    in_vsa.observation = make_vec({0.1, 0.2, 0.7, 0.1});
    in_vsa.reasoning_query_subject = "item_x";
    in_vsa.reasoning_query_goal = "item_y";
    const auto r_vsa = ag.deliberate_step(in_vsa);
    check(r_vsa.reasoning_vsa_links >= 1, "H31-INTEG-09", "VSA KB links flow into deliberate_step()");

    // INTEG-10: Hypothesis engine populated across deliberate_step calls
    check(ag.hypothesis_engine().total_generated() >= 1, "H31-INTEG-10",
          "deliberate_step() generates real hypotheses from runtime outcomes");

    // INTEG-11: Predict-before-observe yields abstention before sufficient validation
    check(r1.reasoning_abstained, "H31-INTEG-11",
          "Unvalidated first step abstains rather than claiming false certainty");

    // INTEG-12..13: OOD input in deliberate_step triggers OOD uncertainty & abstention
    for (int i = 0; i < 10; ++i) {
      engine::DeliberationInput it;
      it.observation = make_vec({0.2 * (i % 3), -0.2 * ((i + 1) % 3), 0.1, -0.1});
      it.target = it.observation;
      it.experience_id = static_cast<std::uint64_t>(200 + i);
      ag.deliberate_step(it);
    }
    engine::DeliberationInput in_ood;
    in_ood.observation = make_vec({15.0, -14.0, 12.0, -11.0});
    const auto r_ood = ag.deliberate_step(in_ood);
    check(r_ood.reasoning_decision == AbstentionDecision::OutOfDistribution,
          "H31-INTEG-12", "OOD observation triggers OutOfDistribution in deliberate_step()");
    check(r_ood.reasoning_ood_uncertainty > 0.5,
          "H31-INTEG-13", "OOD uncertainty rises sharply on OOD input in main cycle");

    // INTEG-14: reason_about() includes WM, DAM, VSA, and World Model
    const auto rr = ag.reason_about(make_vec({0.9, 0.1, 0.0, 0.0}), {}, "item_x", "item_y");
    check(rr.world_model_used && rr.relational_conclusion == "item_y",
          "H31-INTEG-14", "reason_about() integrates World Model + VSA multi-branch chain");

    // INTEG-15: OFF == TRACE bit-exact parity for integrated deliberate_step()
    auto run_det = [](bool trace) {
      engine::RedQueenConfig c;
      c.obs_dim = 4; c.target_dim = 4; c.seed = 63115ULL;
      engine::RedQueenAgent a(c);
      diag::DiagnosticSession ds;
      if (trace) {
        diag::DiagConfig dc; dc.global_level = diag::DiagLevel::TRACE;
        dc.sink = diag::OutputSink::MemoryRing;
        ds.begin_session(dc, core::ExperimentFingerprint::capture("s631", "t", "d", {63115ULL}), 63115ULL);
        a.attach_diagnostics(&ds);
      }
      engine::DeliberationInput in;
      in.observation = make_vec({0.3, -0.4, 0.5, 0.2});
      in.target = make_vec({0.6, 0.1, -0.2, 0.4});
      in.experience_id = 55ULL;
      const auto r = a.deliberate_step(in);
      if (trace) ds.end_session();
      std::ostringstream oss;
      oss << r.reasoning_invoked << ":" << static_cast<int>(r.reasoning_decision) << ":"
          << std::setprecision(12) << r.reasoning_confidence << ":" << r.reasoning_trace_steps;
      return oss.str();
    };
    check(run_det(false) == run_det(true), "H31-INTEG-15",
          "OFF == TRACE bit-exact parity for integrated deliberate_step()");
  }

  // =========================================================================
  // PHASE E: REASONING TRACE & AUDITABILITY (H31-TRACE-01..12)
  // =========================================================================
  std::cout << "\n--- Phase E: Audit-Grade Reasoning Trace (H31-TRACE-01..12) ---\n";
  {
    HypothesisEngineConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    HypothesisEngine eng(cfg);
    const Vector x = make_vec({0.4, 0.4, 0.1, 0.2});
    const Vector y = make_vec({0.8, 0.4, 0.2, 0.3});
    const auto h1 = eng.create_hypothesis_from_observation(x, y, 1, "gen", "env", 0, 0.5, 10ULL);
    eng.observe_outcome(2, make_vec({0.45, 0.38, 0.12, 0.22}), y, "s1", "g1", 0.95, false, 11ULL,
                        EvidenceRole::Validation, false);

    ReasoningQuery q;
    q.step = 5;
    q.experience_id = 12ULL;
    q.observation = x;
    MemoryHint mh;
    mh.observation = make_vec({0.35, 0.42, 0.11, 0.19});
    mh.outcome = y;
    mh.source_experience_id = 13ULL;
    mh.store_origin = "wm";
    mh.source_id = "wm_0";
    mh.dependency_group = "wm";
    mh.provisional = true;
    q.memory_hints.push_back(mh);
    q.has_world_model_prediction = true;
    q.world_model_prediction = y;
    q.world_model_uncertainty = 0.2;
    q.world_model_ref = "wm_model_5";
    q.target_query_subject = "n1";
    q.target_query_goal = "n3";
    q.relational_links = {
        {"n1", "r", "n2", 0.9, "vsa_1", false},
        {"n2", "r", "n3", 0.85, "vsa_2", false},
    };
    const auto r = eng.reason(q);
    std::string err;
    check(eng.validate_reasoning_trace(r, &err), "H31-TRACE-01",
          "validate_reasoning_trace passes valid DAG trace", err);
    check(r.trace.size() >= 6, "H31-TRACE-02", "Full inference pipeline recorded in trace");

    bool has_parent = false, has_hyp_id = false, has_ev_id = false, has_mem = false, has_vsa = false,
         has_wm = false, has_unc = false, has_rej = false;
    for (const auto& st : r.trace) {
      if (st.has_parent_step && st.parent_step_id < st.step_index) has_parent = true;
      if (!st.hypothesis_ids.empty()) has_hyp_id = true;
      if (!st.evidence_ids.empty()) has_ev_id = true;
      if (!st.memory_refs.empty()) has_mem = true;
      if (!st.vsa_refs.empty()) has_vsa = true;
      if (!st.world_model_refs.empty()) has_wm = true;
      if (st.uncertainty > 0.0) has_unc = true;
      if (!st.rejection_reason.empty()) has_rej = true;
    }
    check(has_parent, "H31-TRACE-03", "Parent step DAG links populated");
    check(has_hyp_id, "H31-TRACE-04", "Real hypothesis_ids populated in trace");
    check(has_ev_id, "H31-TRACE-05", "Real evidence_ids populated in trace");
    check(has_mem, "H31-TRACE-06", "Real memory_refs populated in trace");
    check(has_vsa, "H31-TRACE-07", "Real vsa_refs populated in trace");
    check(has_wm, "H31-TRACE-08", "Real world_model_refs populated in trace");
    check(has_unc, "H31-TRACE-09", "Uncertainty metadata recorded per step");
    check(has_rej || !is_abstain(r.decision), "H31-TRACE-10", "Rejection/abstention reason populated");

    // TRACE-11: Validator rejects fabricated hypothesis ID
    ReasoningResult bad = r;
    bad.trace.back().hypothesis_ids.push_back(999999ULL);
    check(!eng.validate_reasoning_trace(bad, &err), "H31-TRACE-11",
          "Trace validator rejects fabricated hypothesis_id");

    // TRACE-12: Validator rejects cyclic parent DAG
    ReasoningResult cyc = r;
    cyc.trace[1].has_parent_step = true;
    cyc.trace[1].parent_step_id = 1;
    check(!eng.validate_reasoning_trace(cyc, &err), "H31-TRACE-12",
          "Trace validator rejects cyclic parent step DAG");
    (void)h1;
  }

  // =========================================================================
  // PHASE F: MULTI-BRANCH REASONING (H31-BRANCH-01..12)
  // =========================================================================
  std::cout << "\n--- Phase F: Multi-Branch Reasoning vs Greedy (H31-BRANCH-01..12) ---\n";
  {
    HypothesisEngineConfig mb_cfg;
    mb_cfg.obs_dim = 4; mb_cfg.target_dim = 4;
    mb_cfg.enable_multi_branch_reasoning = true;
    HypothesisEngineConfig gr_cfg = mb_cfg;
    gr_cfg.enable_multi_branch_reasoning = false;
    HypothesisEngine mb(mb_cfg), gr(gr_cfg);

    auto run_q = [](HypothesisEngine& e, const std::vector<RelationalLink>& links,
                    const std::string& start, const std::string& goal) {
      ReasoningQuery q;
      q.step = 1;
      q.observation = make_vec({0.2, 0.2, 0.2, 0.2});
      q.target_query_subject = start;
      q.target_query_goal = goal;
      q.relational_links = links;
      return e.reason(q);
    };

    const auto r2 = run_q(mb, {{"A", "r", "B", 0.9, "s", false}, {"B", "r", "C", 0.85, "s", false}}, "A", "C");
    check(r2.relational_conclusion == "C" && r2.relational_hops_used == 2,
          "H31-BRANCH-01", "2-hop relational path resolved");

    const auto r3 = run_q(mb, {{"A", "r", "B", 0.9, "s", false}, {"B", "r", "C", 0.85, "s", false},
                               {"C", "r", "D", 0.8, "s", false}}, "A", "D");
    check(r3.relational_conclusion == "D" && r3.relational_hops_used == 3,
          "H31-BRANCH-02", "3-hop relational path resolved");

    // BRANCH-03..04: Trap where greedy fails but multi-branch succeeds!
    const std::vector<RelationalLink> trap = {
        {"A", "r", "DEAD", 0.96, "s", false},
        {"A", "r", "MID", 0.78, "s", false},
        {"MID", "r", "GOAL", 0.88, "s", false},
    };
    const auto r_gr = run_q(gr, trap, "A", "GOAL");
    const auto r_mb = run_q(mb, trap, "A", "GOAL");
    check(r_gr.relational_conclusion != "GOAL" && r_mb.relational_conclusion == "GOAL",
          "H31-BRANCH-03", "Multi-branch avoids greedy dead-end trap",
          "greedy=" + r_gr.relational_conclusion + ",multi=" + r_mb.relational_conclusion);
    check(r_mb.explored_branches.size() >= 2,
          "H31-BRANCH-04", "Alternative paths explicitly stored & compared");

    // BRANCH-05: Contradiction-aware scoring picks conflict-free branch
    const std::vector<RelationalLink> con_links = {
        {"A", "r", "X", 0.95, "s1", true},
        {"X", "r", "GOAL", 0.95, "s1", false},
        {"A", "r", "Y", 0.80, "s2", false},
        {"Y", "r", "GOAL", 0.80, "s2", false},
    };
    const auto r_con = run_q(mb, con_links, "A", "GOAL");
    check(r_con.relational_conclusion == "GOAL" && r_con.conflict_detected &&
              r_con.relational_chain_confidence < 0.70,
          "H31-BRANCH-05", "Contradiction-aware search prefers clean branch over conflicting high-conf path");

    // BRANCH-06: Cycle does not poison alternative goal branch
    const std::vector<RelationalLink> cyc_links = {
        {"A", "r", "LOOP", 0.95, "s", false},
        {"LOOP", "r", "A", 0.95, "s", false},
        {"A", "r", "GOAL", 0.75, "s", false},
    };
    const auto r_cyc = run_q(mb, cyc_links, "A", "GOAL");
    check(r_cyc.relational_conclusion == "GOAL" && r_cyc.cycle_detected,
          "H31-BRANCH-06", "Cycle detected without poisoning alternative valid path");

    // BRANCH-07: Incomplete chain stops cleanly
    const auto r_inc = run_q(mb, {{"A", "r", "B", 0.8, "s", false}}, "A", "UNREACHABLE");
    check(r_inc.relational_conclusion != "UNREACHABLE",
          "H31-BRANCH-07", "Incomplete path does not fabricate unreachable goal");

    // BRANCH-08: Distractors pruned/ignored cleanly
    const std::vector<RelationalLink> dist_links = {
        {"A", "r", "D1", 0.2, "d", false},
        {"D1", "r", "D2", 0.2, "d", false},
        {"A", "r", "G1", 0.9, "v", false},
        {"G1", "r", "GOAL", 0.9, "v", false},
    };
    const auto r_dist = run_q(mb, dist_links, "A", "GOAL");
    check(r_dist.relational_conclusion == "GOAL" && r_dist.branches_pruned >= 1,
          "H31-BRANCH-08", "Low-score distractor branch pruned cleanly");

    // BRANCH-09: Depth limit enforced
    HypothesisEngineConfig d_cfg = mb_cfg;
    d_cfg.branch_max_depth = 2;
    HypothesisEngine d_eng(d_cfg);
    const auto r_dep = run_q(d_eng, {{"A", "r", "B", 0.9, "s", false},
                                     {"B", "r", "C", 0.9, "s", false},
                                     {"C", "r", "D", 0.9, "s", false}}, "A", "D");
    check(r_dep.relational_hops_used <= 2, "H31-BRANCH-09", "Depth limit strictly enforced");

    // BRANCH-10: Expansion budget enforced
    HypothesisEngineConfig b_cfg = mb_cfg;
    b_cfg.branch_max_expansions = 2;
    HypothesisEngine b_eng(b_cfg);
    const auto r_bud = run_q(b_eng, dist_links, "A", "GOAL");
    check(r_bud.branches_expanded <= 2, "H31-BRANCH-10", "Computation expansion budget enforced");

    // BRANCH-11: Contradiction-off baseline degrades vs contradiction-aware
    HypothesisEngineConfig nc_cfg = mb_cfg;
    nc_cfg.enable_conflict_handling = false;
    HypothesisEngine nc_eng(nc_cfg);
    const auto r_nc = run_q(nc_eng, con_links, "A", "GOAL");
    check(r_nc.relational_chain_confidence > r_con.relational_chain_confidence,
          "H31-BRANCH-11", "Disabling contradiction handling lets conflicting high-conf path win");

    // BRANCH-12: Empty link list yields 0 hops safely
    const auto r_emp = run_q(mb, {}, "A", "GOAL");
    check(r_emp.relational_hops_used == 0 && r_emp.branches_expanded == 0,
          "H31-BRANCH-12", "Empty relational link set handled safely");
  }

  // =========================================================================
  // PHASE H: CONTINUAL HYPOTHESIS REVISION (H31-REV-01..12)
  // =========================================================================
  std::cout << "\n--- Phase H: Continual Hypothesis Revision (H31-REV-01..12) ---\n";
  {
    HypothesisEngineConfig cfg;
    cfg.obs_dim = 4; cfg.target_dim = 4;
    HypothesisEngine eng(cfg);
    const Vector x = make_vec({0.8, 0.0, 0.0, 0.0});
    const Vector y_good = make_vec({0.96, 0.0, 0.0, 0.0});
    const Vector y_bad = make_vec({-2.5, 0.0, 0.0, 0.0});

    const auto h1 = eng.create_hypothesis_from_observation(x, y_good, 1, "init", "env", 0, 0.5, 9001ULL);
    for (int t = 0; t < 4; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(2 + t),
                          make_vec({0.75 + 0.05 * t, 0.0, 0.0, 0.0}),
                          make_vec({0.90 + 0.06 * t, 0.0, 0.0, 0.0}),
                          "ok_" + std::to_string(t), "og_" + std::to_string(t), 0.95, false,
                          static_cast<std::uint64_t>(9100 + t), EvidenceRole::Validation, true);
    }
    const double sup_after_good = find_hyp(eng, h1)->effective_support_n;
    const std::size_t hist_before_rev = find_hyp(eng, h1)->revision_history.size();
    check(sup_after_good >= 2.0, "H31-REV-01", "Initially correct hypothesis gains real support");

    // Wrong prediction & contradicting evidence lowers confidence & triggers revision
    const auto pp = eng.predict_and_record(x, 10, 9200ULL);
    eng.resolve_prediction(pp.prediction_id, y_bad, 11, "rev_src_1", "rg1", 1.0);
    for (int t = 0; t < 8; ++t) {
      eng.observe_outcome(static_cast<std::uint64_t>(12 + t),
                          make_vec({0.75 + 0.04 * t, 0.0, 0.0, 0.0}),
                          make_vec({-2.5 - 0.1 * t, 0.0, 0.0, 0.0}),
                          "rev_src_" + std::to_string(t + 2), "rg_" + std::to_string(t + 2),
                          1.0, true, static_cast<std::uint64_t>(9201 + t), EvidenceRole::Validation, false);
    }
    const auto* h1_after = find_hyp(eng, h1);
    check(h1_after != nullptr && h1_after->validation_count >= 1, "H31-REV-02",
          "Pending prediction resolved & logged validation error");
    check(h1_after != nullptr && h1_after->revision_history.size() > hist_before_rev,
          "H31-REV-03", "Revision history strictly preserved (never erased)");
    check(h1_after != nullptr && h1_after->status == HypothesisStatus::Rejected,
          "H31-REV-04", "Repeated contradicting outcomes falsify/reject old hypothesis");
    check(eng.total_generated() >= 2 && eng.total_revised() >= 1,
          "H31-REV-05", "New revised hypothesis spawned from contradiction");
    check(h1_after != nullptr && !h1_after->evidence_log.empty() &&
              h1_after->evidence_log[0].role == EvidenceRole::Generation,
          "H31-REV-06", "Old generation evidence remains intact and immutable");

    // REV-07: Long-horizon stream stays strictly bounded in hypotheses & evidence
    for (int t = 0; t < 200; ++t) {
      Vector xt = make_vec({std::sin(0.3 * t), std::cos(0.3 * t), 0.1 * (t % 5), -0.2});
      Vector yt = make_vec({xt[0] * 1.1, xt[1] * 0.9, xt[2], -0.2});
      eng.observe_outcome(static_cast<std::uint64_t>(30 + t), xt, yt,
                          "lh_" + std::to_string(t), "lg_" + std::to_string(t % 8), 0.9, false,
                          static_cast<std::uint64_t>(10000 + t), EvidenceRole::Validation, true);
    }
    check(eng.hypotheses().size() <= cfg.max_hypotheses,
          "H31-REV-07", "Hypothesis count strictly bounded over 200-step stream");
    bool all_ev_bounded = true;
    for (const auto& h : eng.hypotheses()) {
      if (h.evidence_log.size() > cfg.max_evidence_per_hypothesis) all_ev_bounded = false;
      if (h.revision_history.size() > cfg.max_revision_history) all_ev_bounded = false;
    }
    check(all_ev_bounded, "H31-REV-08", "Evidence & revision logs strictly bounded");

    // REV-09..12: Context exception, irrelevant ignored, correlated damped, conflict tracked
    HypothesisEngine eng2(cfg);
    const auto ha = eng2.create_hypothesis_from_observation(
        make_vec({2.0, 0.0, 0.0, 0.0}), make_vec({2.0, 0.0, 0.0, 0.0}), 1, "ctx_a", "a", 0, 0.6, 1ULL);
    check(eng2.force_register_context_exception(ha, make_vec({-2.0, 0.0, 0.0, 0.0}), 2, "exc_b"),
          "H31-REV-09", "Context exception registered with revision record");
    eng2.observe_outcome(3, make_vec({2.0, 0.0, 0.0, 0.0}), make_vec({2.0, 0.0, 0.0, 0.0}),
                         "irr", "ig", 0.05, false, 2ULL, EvidenceRole::Validation, false);
    check(find_hyp(eng2, ha)->effective_support_n == 0.0,
          "H31-REV-10", "Irrelevant low-reliability evidence causes zero confidence inflation");
    const double sup_before = find_hyp(eng2, ha)->effective_support_n;
    for (int i = 0; i < 6; ++i) {
      eng2.observe_outcome(static_cast<std::uint64_t>(4 + i), make_vec({2.1, 0.0, 0.0, 0.0}),
                           make_vec({2.1, 0.0, 0.0, 0.0}), "c_src", "c_grp", 0.9, false,
                           static_cast<std::uint64_t>(10 + i), EvidenceRole::Validation, false);
    }
    check(find_hyp(eng2, ha)->effective_support_n < sup_before + 1.8,
          "H31-REV-11", "Correlated stream damped without inflation");
    check(find_hyp(eng2, ha)->revision_history.size() >= 2,
          "H31-REV-12", "Revision history tracks creation and context exception");
  }

  // =========================================================================
  // PHASE I: 10-WAY CAUSAL ABLATION (A..J)
  // =========================================================================
  std::cout << "\n--- Phase I: 10-Way Causal Ablation (A..J) ---\n";
  std::vector<Ablation31> abls;
  auto add_abl = [&](const std::string& label, auto mutate) {
    HypothesisEngineConfig c;
    mutate(c);
    auto a = run_ablation_31(label, c, 63199ULL);
    std::cout << "  [" << std::setw(26) << a.name << "] mse=" << std::fixed << std::setprecision(3)
              << a.clean_test_mse << " self_n=" << a.self_support_n
              << " ood=" << a.ood_abstain_rate << " noise=" << a.noise_abstain_rate
              << " fc=" << a.false_conf << " brier=" << a.brier
              << " rej=" << a.rejected_cnt << " br=" << a.branch_goal_ok
              << " wm=" << a.wm_ref_ok << " ms=" << a.compute_ms << "\n";
    abls.push_back(std::move(a));
  };
  add_abl("A_full_integration", [](HypothesisEngineConfig&) {});
  add_abl("B_no_indep_validation", [](HypothesisEngineConfig& c) { c.enable_independent_validation = false; });
  add_abl("C_no_hyp_competition", [](HypothesisEngineConfig& c) { c.enable_hypothesis_competition = false; });
  add_abl("D_no_contradiction", [](HypothesisEngineConfig& c) { c.enable_conflict_handling = false; });
  add_abl("E_no_uncertainty_assess", [](HypothesisEngineConfig& c) { c.enable_uncertainty_assessment = false; });
  add_abl("F_no_memory_retrieval", [](HypothesisEngineConfig& c) { c.enable_memory_retrieval = false; });
  add_abl("G_no_vsa_integration", [](HypothesisEngineConfig& c) { c.enable_vsa_integration = false; });
  add_abl("H_no_world_model", [](HypothesisEngineConfig& c) { c.enable_world_model_integration = false; });
  add_abl("I_no_revision", [](HypothesisEngineConfig& c) { c.enable_revision = false; });
  add_abl("J_no_multi_branch_greedy", [](HypothesisEngineConfig& c) { c.enable_multi_branch_reasoning = false; });

  check(abls[0].self_support_n == 0.0 && abls[1].self_support_n > 0.0,
        "H31-ABL-B", "Disabling independent validation restores self-supporting evidence inflation");
  check(abls[0].rejected_cnt >= 1 && abls[3].rejected_cnt == 0,
        "H31-ABL-D", "Disabling contradiction handling eliminates falsification/rejection");
  check(abls[0].ood_abstain_rate == 1.0 && abls[4].ood_abstain_rate == 0.0,
        "H31-ABL-E", "Disabling uncertainty assessment drops OOD abstention to 0%");
  check(abls[0].mem_hints_used >= 1 && abls[5].mem_hints_used == 0,
        "H31-ABL-F", "Disabling memory retrieval eliminates memory-hint hypothesis formation");
  check(abls[0].branch_goal_ok == 1 && abls[6].branch_goal_ok == 0,
        "H31-ABL-G", "Disabling VSA integration eliminates relational reasoning");
  check(abls[0].wm_ref_ok > 0 && abls[7].wm_ref_ok == 0,
        "H31-ABL-H", "Disabling World Model removes WM rollout reference");
  check(abls[0].branch_goal_ok == 1 && abls[9].branch_goal_ok == 0,
        "H31-ABL-J", "Multi-branch beats greedy baseline on dead-end trap");

  // Save fingerprinted JSON log
  const auto fp = core::ExperimentFingerprint::capture(
      "stage6_3_1_hardening", "hyp_engine_v2", "deterministic", gen_seeds);
  const auto mem = core::MemoryTracker::instance().snapshot();
  std::ofstream ofs(resolve_logs_path("stage6_3_1_results.json"));
  if (ofs.is_open()) {
    ofs << "{\n  " << fp.to_json() << ",\n";
    ofs << "  \"passed\": " << g_passed << ",\n";
    ofs << "  \"failed\": " << g_failed << ",\n";
    ofs << "  \"memory\": {\"tracking_scope\":\"aligned_buffer_only_excludes_stl_heap\""
        << ",\"tracked_live_bytes\":" << mem.tracked_live_bytes
        << ",\"tracked_peak_bytes\":" << mem.tracked_peak_bytes
        << ",\"os_vm_rss_kb\":" << mem.os_vm_rss_kb << "},\n";
    ofs << "  \"generalization\": [\n";
    for (std::size_t i = 0; i < gen_reports.size(); ++i) {
      const auto& g = gen_reports[i];
      ofs << "    {\"name\":\"" << g.name
          << "\",\"test_mse_mean\":" << std::fixed << std::setprecision(4) << g.test_mse.mean
          << ",\"test_mse_std\":" << g.test_mse.std_dev
          << ",\"test_mse_min\":" << g.test_mse.min_v
          << ",\"test_mse_max\":" << g.test_mse.max_v
          << ",\"test_mse_ci95\":" << g.test_mse.ci95
          << ",\"test_mae_mean\":" << g.test_mae.mean
          << ",\"train_mse_mean\":" << g.train_mse.mean
          << ",\"gen_gap_mean\":" << g.gen_gap.mean
          << ",\"brier_mean\":" << g.brier.mean
          << ",\"ece_mean\":" << g.ece.mean
          << ",\"false_conf_mean\":" << g.false_conf.mean
          << ",\"abstain_rate_mean\":" << g.abstain_rate.mean << "}"
          << (i + 1 < gen_reports.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n  \"ablations\": [\n";
    for (std::size_t i = 0; i < abls.size(); ++i) {
      const auto& a = abls[i];
      ofs << "    {\"name\":\"" << a.name
          << "\",\"clean_test_mse\":" << std::fixed << std::setprecision(4) << a.clean_test_mse
          << ",\"self_support_n\":" << a.self_support_n
          << ",\"ood_abstain_rate\":" << a.ood_abstain_rate
          << ",\"noise_abstain_rate\":" << a.noise_abstain_rate
          << ",\"false_conf\":" << a.false_conf
          << ",\"brier\":" << a.brier
          << ",\"rejected_cnt\":" << a.rejected_cnt
          << ",\"mem_hints_used\":" << a.mem_hints_used
          << ",\"branch_goal_ok\":" << a.branch_goal_ok
          << ",\"wm_ref_ok\":" << a.wm_ref_ok
          << ",\"revised_cnt\":" << a.revised_cnt
          << ",\"compute_ms\":" << a.compute_ms << "}"
          << (i + 1 < abls.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
  }

  std::cout << "\nStage 6.3.1 Summary: " << g_passed << "/" << (g_passed + g_failed)
            << " passed, " << g_failed << " failed.\n";
  return g_failed == 0 ? 0 : 1;
}
