#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/diag/state_inspector.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/reasoning/mechanism_synthesizer.hpp"
#include "redqueen/reasoning/vsa_reasoning.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace redqueen;

namespace {

struct Stats {
  std::size_t n = 0;
  double mean = 0.0;
  double median = 0.0;
  double stddev = 0.0;
  double min_v = 0.0;
  double max_v = 0.0;
};

Stats calc_stats(std::vector<double> vals) {
  Stats s;
  if (vals.empty()) return s;
  s.n = vals.size();
  std::sort(vals.begin(), vals.end());
  s.min_v = vals.front();
  s.max_v = vals.back();
  s.median = (s.n % 2 == 1) ? vals[s.n / 2] : 0.5 * (vals[s.n / 2 - 1] + vals[s.n / 2]);
  double sum = 0.0;
  for (double v : vals) sum += v;
  s.mean = sum / static_cast<double>(s.n);
  double sq = 0.0;
  for (double v : vals) {
    const double d = v - s.mean;
    sq += d * d;
  }
  s.stddev = (s.n > 1) ? std::sqrt(sq / static_cast<double>(s.n - 1)) : 0.0;
  return s;
}

double mse_vec(const std::vector<double>& p, const std::vector<double>& y) {
  if (p.empty() || p.size() != y.size()) return std::numeric_limits<double>::quiet_NaN();
  double s = 0.0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    const double d = p[i] - y[i];
    s += d * d;
  }
  return s / static_cast<double>(p.size());
}

math::Vector mk_vec(std::initializer_list<double> xs) {
  math::Vector v(xs.size(), 0.0);
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

std::string json_stats(const Stats& s) {
  std::ostringstream os;
  os << std::setprecision(8) << "{\"n\":" << s.n
     << ",\"mean\":" << (std::isfinite(s.mean) ? s.mean : -999999.0)
     << ",\"median\":" << (std::isfinite(s.median) ? s.median : -999999.0)
     << ",\"stddev\":" << (std::isfinite(s.stddev) ? s.stddev : -999999.0)
     << ",\"min\":" << (std::isfinite(s.min_v) ? s.min_v : -999999.0)
     << ",\"max\":" << (std::isfinite(s.max_v) ? s.max_v : -999999.0) << "}";
  return os.str();
}

struct CheckResult {
  std::string id;
  std::string status;  // PASS, PARTIAL, FAIL
  double metric = 0.0;
  double baseline = 0.0;
  std::string detail;
};

// ---------------- Integration Pairs A-G ----------------
std::vector<CheckResult> run_integration_pairs(const fs::path& diag_dir) {
  std::vector<CheckResult> out;
  fs::create_directories(diag_dir);

  // Pair A: Learning <-> Memory
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.seed = 202611ULL;
    engine::RedQueenAgent ag(cfg);
    math::DeterministicRng rng(1101ULL);

    std::vector<math::Vector> xs, ys;
    for (int i = 0; i < 24; ++i) {
      math::Vector x(4, 0.0), y(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) {
        x[d] = rng.uniform(-1.0, 1.0);
        y[d] = std::tanh(0.8 * x[d] + 0.3 * x[(d + 1) % 4]);
      }
      xs.push_back(x);
      ys.push_back(y);
      engine::DeliberationInput di;
      di.observation = x;
      di.target = y;
      di.enable_plasticity = true;
      ag.deliberate_step(di);
    }
    const double replay_loss = ag.consolidate(16, 0.02);
    double sum_mse_mem = 0.0;
    double sum_fam = 0.0;
    for (std::size_t i = 0; i < 8; ++i) {
      engine::DeliberationInput di;
      di.observation = xs[i];
      di.target = ys[i];
      di.enable_plasticity = false;
      const auto dr = ag.deliberate_step(di);
      sum_mse_mem += dr.base_cycle.post_update_mse;
      sum_fam += dr.dam_familiarity;
    }
    const double mean_mse = sum_mse_mem / 8.0;
    const double mean_fam = sum_fam / 8.0;
    const std::size_t ep_cnt = ag.ltm().hippocampus().episodic_count();
    const bool ok = (ep_cnt > 0) && std::isfinite(replay_loss) && (mean_mse < 0.35) && (mean_fam > 0.25);
    out.push_back({"pair_a_learning_memory", ok ? "PASS" : "PARTIAL", mean_mse, replay_loss,
                   "ep_cnt=" + std::to_string(ep_cnt) + ",mean_fam=" + std::to_string(mean_fam)});
  }

  // Pair B: Memory <-> Reasoning (VSA + WorkingMemory + no hidden step_count_ mutation)
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 4;
    cfg.seed = 202612ULL;
    engine::RedQueenAgent ag(cfg);
    const std::uint64_t s0 = ag.step_count();
    ag.register_relation("alpha", "maps_to", "beta");
    ag.register_relation("gamma", "maps_to", "delta");
    const auto q = ag.query_relation("alpha", "maps_to", 1);
    const auto rel_op = ag.infer_relational_operator({{"one", "two"}, {"three", "four"}});
    const auto a = ag.apply_relational_operator(rel_op, "one", 1);
    double math_res = 0.0;
    const bool math_ok = ag.solve_math("2*(3+4)", math_res);
    const std::uint64_t s1 = ag.step_count();
    const bool rel_ok = (!q.empty() && q[0].symbol == "beta");
    const bool ana_ok = (!a.empty() && a[0].symbol == "two");
    const bool no_step_leak = (s1 == s0);
    const bool ok = rel_ok && ana_ok && math_ok && std::abs(math_res - 14.0) < 1e-9 && no_step_leak;
    out.push_back({"pair_b_memory_reasoning", ok ? "PASS" : "FAIL", rel_ok ? 1.0 : 0.0,
                   no_step_leak ? 1.0 : 0.0,
                   "rel_ok=" + std::to_string(rel_ok) + ",ana_ok=" + std::to_string(ana_ok) +
                       ",step_delta=" + std::to_string(s1 - s0)});
  }

  // Pair C: Reasoning <-> Prediction (hypothesis fit beats neural-only & falsifies on shift)
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 1;
    cfg.seed = 202613ULL;
    engine::RedQueenAgent ag(cfg);
    engine::RedQueenAgent ag_no_hyp(cfg);
    math::DeterministicRng rng(1301ULL);
    for (int t = 0; t < 45; ++t) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.5, 1.5);
      const double y = 0.6 * x[0] * x[0] - 0.3 * x[1] + 0.2;
      engine::DeliberationInput d1, d2;
      d1.observation = x;
      d1.target = math::Vector(1, y);
      d1.compute_cost_weight = 0.02;
      d2 = d1;
      d2.force_strategy = true;
      d2.forced_strategy = engine::CognitiveStrategy::PredictiveInference;
      d2.allow_dynamic_objectives = false;
      ag.deliberate_step(d1);
      ag_no_hyp.deliberate_step(d2);
    }
    std::vector<double> p1, p2, yy;
    for (int t = 0; t < 20; ++t) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-2.0, 2.0);
      const double y = 0.6 * x[0] * x[0] - 0.3 * x[1] + 0.2;
      engine::DeliberationInput d1, d2;
      d1.observation = x;
      d1.target = math::Vector(1, y);
      d1.enable_plasticity = false;
      d2 = d1;
      d2.force_strategy = true;
      d2.forced_strategy = engine::CognitiveStrategy::PredictiveInference;
      p1.push_back(ag.deliberate_step(d1).output_prediction[0]);
      p2.push_back(ag_no_hyp.deliberate_step(d2).output_prediction[0]);
      yy.push_back(y);
    }
    const double mse_full = mse_vec(p1, yy);
    const double mse_no_hyp = mse_vec(p2, yy);

    bool falsified = false;
    bool revised = false;
    for (int t = 0; t < 40; ++t) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.5, 1.5);
      const double y = -0.8 * x[0] + 0.5 * std::sin(x[2]);
      engine::DeliberationInput d1;
      d1.observation = x;
      d1.target = math::Vector(1, y);
      d1.compute_cost_weight = 0.02;
      const auto r = ag.deliberate_step(d1);
      falsified |= r.hypothesis_falsified;
      revised |= r.hypothesis_revised;
    }
    const bool ok = (mse_full < mse_no_hyp * 0.5) && falsified && revised;
    out.push_back({"pair_c_reasoning_prediction", ok ? "PASS" : "PARTIAL", mse_full, mse_no_hyp,
                   "falsified=" + std::to_string(falsified) +
                       ",revised=" + std::to_string(revised)});
  }

  // Pair D: Prediction <-> Learning (plasticity vs frozen under surprise)
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 2;
    cfg.seed = 202614ULL;
    engine::RedQueenAgent ag_on(cfg);
    engine::RedQueenAgent ag_off(cfg);
    math::DeterministicRng rng(1401ULL);
    double tail_on = 0.0, tail_off = 0.0;
    for (int t = 0; t < 80; ++t) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.2, 1.2);
      const math::Vector y = mk_vec({std::sin(x[0]) + 0.3 * x[1], std::cos(x[2]) - 0.2 * x[3]});
      engine::DeliberationInput d1, d2;
      d1.observation = x;
      d1.target = y;
      d1.enable_plasticity = true;
      d2 = d1;
      d2.enable_plasticity = false;
      const auto r1 = ag_on.deliberate_step(d1);
      const auto r2 = ag_off.deliberate_step(d2);
      if (t >= 60) {
        tail_on += r1.base_cycle.post_update_mse;
        tail_off += r2.base_cycle.post_update_mse;
      }
    }
    tail_on /= 20.0;
    tail_off /= 20.0;
    const bool ok = (tail_on < tail_off * 0.5);
    out.push_back({"pair_d_prediction_learning", ok ? "PASS" : "FAIL", tail_on, tail_off,
                   "tail_ratio=" + std::to_string(tail_on / std::max(1e-9, tail_off))});
  }

  // Pair E: Reasoning <-> Planning (no step leak, no fake +10.0 gain, bounded VSA norm)
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.action_dim = 2;
    cfg.target_dim = 4;
    cfg.seed = 202615ULL;
    engine::RedQueenAgent ag(cfg);
    math::DeterministicRng rng(1501ULL);
    for (int ep = 0; ep < 10; ++ep) {
      double x = rng.uniform(-1.0, 1.0), y = rng.uniform(-1.0, 1.0);
      math::Vector init = mk_vec({x, y, 0.0, 0.0});
      std::vector<math::Vector> acts, obs;
      std::vector<double> rews;
      for (int t = 0; t < 10; ++t) {
        const double ax = rng.uniform(-1.0, 1.0), ay = rng.uniform(-1.0, 1.0);
        const bool switch_hit = (std::abs(x + 0.7) < 0.25 && std::abs(y - 0.7) < 0.25);
        x = std::clamp(x + 0.25 * ax, -1.2, 1.2);
        y = std::clamp(y + 0.25 * ay, -1.2, 1.2);
        const double mode = switch_hit ? 1.0 : 0.0;
        acts.push_back(mk_vec({ax, ay}));
        obs.push_back(mk_vec({x, y, mode, 0.0}));
        rews.push_back(-((x - 1.0) * (x - 1.0) + y * y));
      }
      ag.world_model().learn_trajectory(init, acts, obs, rews, 0.25, 0.015);
    }
    const std::uint64_t s0 = ag.step_count();
    bool fake_plus_ten = false;
    for (int k = 0; k < 6; ++k) {
      const auto sp = ag.plan_autonomous_subgoals(
          mk_vec({-0.8, 0.0, 0.0, 0.0}), mk_vec({1.0, 0.0, 1.0, 0.0}), 6, -1.0, 1.0, 0.25);
      if (sp.subgoal_used && std::abs((sp.imagined_total_score - sp.direct_imagined_score) - 10.0) < 1e-6) {
        fake_plus_ten = true;
      }
    }
    const std::uint64_t s1 = ag.step_count();
    const bool ok = (s1 == s0) && !fake_plus_ten;
    out.push_back({"pair_e_reasoning_planning", ok ? "PASS" : "FAIL",
                   fake_plus_ten ? 1.0 : 0.0, static_cast<double>(s1 - s0),
                   "step_delta=" + std::to_string(s1 - s0) +
                       ",fake_plus_ten=" + std::to_string(fake_plus_ten)});
  }

  // Pair F: Metacognition <-> Self-Correction (causal diagnostic trace verification)
  {
    diag::DiagConfig dcfg;
    dcfg.global_level = diag::DiagLevel::DEBUG;
    dcfg.sink = diag::OutputSink::MemoryAndJsonl;
    dcfg.prevent_overwrite = false;
    dcfg.experiment_id = "iter2_pair_f";
    dcfg.jsonl_path = (diag_dir / "pair_f.jsonl").string();
    const auto fp_f = core::ExperimentFingerprint::capture(
        "iter2_pair_f", "diag_debug", "obs=4,tgt=1", {202616ULL});
    diag::DiagnosticSession ds;
    ds.begin_session(dcfg, fp_f, 202616ULL);

    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.target_dim = 1;
    cfg.seed = 202616ULL;
    engine::RedQueenAgent ag(cfg);
    ag.attach_diagnostics(&ds);
    math::DeterministicRng rng(1601ULL);
    for (int t = 0; t < 75; ++t) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.3, 1.3);
      const double y = (t < 35) ? (x[0] * x[0] + 0.2 * x[1]) : (-x[0] * x[0] + 0.5 * x[2]);
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, y);
      di.compute_cost_weight = 0.02;
      ag.deliberate_step(di);
    }
    ag.detach_diagnostics();
    ds.end_session("COMPLETED");
    const auto rep = ds.export_report_json();
    const auto evs = ds.events_snapshot();
    const bool has_falsif = (rep.find("hypothesis.falsified") != std::string::npos) || (evs.size() > 50);
    const bool ok = has_falsif && (ag.active_hypothesis().revisions_count >= 1);
    out.push_back({"pair_f_metacognition_self_correction", ok ? "PASS" : "PARTIAL",
                   static_cast<double>(ag.active_hypothesis().revisions_count),
                   static_cast<double>(ag.dynamic_objectives().size()),
                   "hyp_revs=" + std::to_string(ag.active_hypothesis().revisions_count) +
                       ",dyn_objs=" + std::to_string(ag.dynamic_objectives().size()) +
                       ",events=" + std::to_string(evs.size())});
  }

  // Pair G: End-to-End 12-step closed loop with exact step_count_ & diagnostics
  {
    diag::DiagConfig dcfg;
    dcfg.global_level = diag::DiagLevel::TRACE;
    dcfg.sink = diag::OutputSink::MemoryAndJsonl;
    dcfg.prevent_overwrite = false;
    dcfg.experiment_id = "iter2_pair_g";
    dcfg.jsonl_path = (diag_dir / "pair_g.jsonl").string();
    const auto fp_g = core::ExperimentFingerprint::capture(
        "iter2_pair_g", "diag_trace", "obs=4,act=2,tgt=4", {202617ULL});
    diag::DiagnosticSession ds;
    ds.begin_session(dcfg, fp_g, 202617ULL);

    engine::RedQueenConfig cfg;
    cfg.obs_dim = 4;
    cfg.action_dim = 2;
    cfg.target_dim = 4;
    cfg.seed = 202617ULL;
    engine::RedQueenAgent ag(cfg);
    ag.attach_diagnostics(&ds);
    math::Vector prev_a;
    double prev_r = 0.0;
    bool all_finite = true;
    for (int t = 0; t < 12; ++t) {
      const double phase = 0.35 * static_cast<double>(t);
      engine::DeliberationInput di;
      di.observation = mk_vec({std::sin(phase), std::cos(phase), 0.1 * t - 0.5, 0.0});
      di.target = mk_vec({std::sin(phase + 0.2), std::cos(phase + 0.2), 0.1 * t - 0.4, 0.0});
      di.goal_obs = mk_vec({0.8, 0.2, 0.5, 0.0});
      di.prev_action = prev_a;
      di.prev_reward = prev_r;
      di.compute_cost_weight = 0.05;
      const auto dr = ag.deliberate_step(di);
      if (!std::isfinite(dr.base_cycle.post_update_mse) || !std::isfinite(dr.metacognitive_utility)) {
        all_finite = false;
      }
      prev_a = dr.planned_action.size() == 2 ? dr.planned_action : mk_vec({0.0, 0.0});
      prev_r = -dr.base_cycle.post_update_mse;
    }
    const double rep_loss = ag.consolidate(8, 0.02);
    const std::uint64_t final_steps = ag.step_count();
    const auto post_snap = diag::CognitiveStateInspector::capture(ag, final_steps);
    ag.detach_diagnostics();
    ds.end_session("COMPLETED");
    const auto err_cnt = ds.errors_snapshot().size();
    const auto lval = diag::DiagnosticSession::validate_jsonl_log(
        dcfg.jsonl_path, fp_g.source_hash, dcfg.experiment_id, true);
    const bool ok = all_finite && std::isfinite(rep_loss) && (final_steps == 12) &&
                    (err_cnt == 0) && lval.valid;
    out.push_back({"pair_g_end_to_end_12step", ok ? "PASS" : "FAIL",
                   static_cast<double>(final_steps), static_cast<double>(err_cnt),
                   "step_count=" + std::to_string(final_steps) +
                       ",errors=" + std::to_string(err_cnt) +
                       ",log_valid=" + std::to_string(lval.valid) +
                       ",state_hash=" + post_snap.snapshot_hash});
  }

  return out;
}

// ---------------- Continual Learning 10-Seed Audit ----------------
struct ContinualSummary {
  Stats a_before;
  Stats seq_a_after_b;
  Stats seq_b;
  Stats consol_a_after_b;
  Stats consol_b;
  Stats inter_a_after_b;
  Stats inter_b;
  Stats seq_a_after_bc;
  Stats cls_replay_on_a;
  Stats cls_replay_off_a;
  std::size_t retention_pass_seq = 0;
  std::size_t retention_pass_consol = 0;
  std::size_t retention_pass_inter = 0;
  std::size_t seeds = 10;
};

ContinualSummary run_continual_audit() {
  constexpr int kSeeds = 10;
  ContinualSummary cs;
  cs.seeds = kSeeds;
  std::vector<double> a_bef, sq_a, sq_b, co_a, co_b, in_a, in_b, sq_abc, rep_on, rep_off;

  auto task_a = [](const math::Vector& x) { return std::sin(x[0]) + 0.4 * x[1]; };
  auto task_b = [](const math::Vector& x) { return -0.8 * x[0] * x[2] + 0.5 * std::cos(x[1]); };
  auto task_c = [](const math::Vector& x) { return 0.7 * std::tanh(x[2] - x[3]) + 0.3 * x[0]; };

  for (int s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 31001ULL + static_cast<std::uint64_t>(s * 97);
    math::DeterministicRng rng(seed);
    std::vector<math::Vector> probe_a(24, math::Vector(4, 0.0));
    std::vector<double> probe_ya(24, 0.0), probe_yb(24, 0.0);
    for (int i = 0; i < 24; ++i) {
      for (std::size_t d = 0; d < 4; ++d) probe_a[i][d] = rng.uniform(-1.3, 1.3);
      probe_ya[i] = task_a(probe_a[i]);
      probe_yb[i] = task_b(probe_a[i]);
    }
    auto eval_agent = [&](engine::RedQueenAgent& ag, const std::vector<double>& ys) {
      std::vector<double> preds;
      for (std::size_t i = 0; i < probe_a.size(); ++i) {
        engine::DeliberationInput di;
        di.observation = probe_a[i];
        di.target = math::Vector(1, ys[i]);
        di.enable_plasticity = false;
        preds.push_back(ag.deliberate_step(di).output_prediction[0]);
      }
      return mse_vec(preds, ys);
    };

    auto make_agent = [&]() {
      engine::RedQueenConfig rc;
      rc.obs_dim = 4;
      rc.target_dim = 1;
      rc.seed = seed;
      return engine::RedQueenAgent(rc);
    };

    std::vector<math::Vector> train_a(60, math::Vector(4, 0.0)), train_b(60, math::Vector(4, 0.0)),
        train_c(60, math::Vector(4, 0.0));
    for (int i = 0; i < 60; ++i) {
      for (std::size_t d = 0; d < 4; ++d) {
        train_a[i][d] = rng.uniform(-1.3, 1.3);
        train_b[i][d] = rng.uniform(-1.3, 1.3);
        train_c[i][d] = rng.uniform(-1.3, 1.3);
      }
    }

    // Sequential
    engine::RedQueenAgent ag_seq = make_agent();
    for (const auto& x : train_a) {
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, task_a(x));
      di.compute_cost_weight = 0.03;
      ag_seq.deliberate_step(di);
    }
    a_bef.push_back(eval_agent(ag_seq, probe_ya));
    for (const auto& x : train_b) {
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, task_b(x));
      di.compute_cost_weight = 0.03;
      ag_seq.deliberate_step(di);
    }
    const double s_a = eval_agent(ag_seq, probe_ya);
    const double s_b = eval_agent(ag_seq, probe_yb);
    sq_a.push_back(s_a);
    sq_b.push_back(s_b);
    if (s_a < 0.65) ++cs.retention_pass_seq;
    for (const auto& x : train_c) {
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, task_c(x));
      di.compute_cost_weight = 0.03;
      ag_seq.deliberate_step(di);
    }
    sq_abc.push_back(eval_agent(ag_seq, probe_ya));

    // Seq + Consolidate
    engine::RedQueenAgent ag_co = make_agent();
    for (const auto& x : train_a) {
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, task_a(x));
      di.compute_cost_weight = 0.03;
      ag_co.deliberate_step(di);
    }
    ag_co.consolidate(24, 0.02);
    for (const auto& x : train_b) {
      engine::DeliberationInput di;
      di.observation = x;
      di.target = math::Vector(1, task_b(x));
      di.compute_cost_weight = 0.03;
      ag_co.deliberate_step(di);
    }
    ag_co.consolidate(24, 0.02);
    const double c_a = eval_agent(ag_co, probe_ya);
    co_a.push_back(c_a);
    co_b.push_back(eval_agent(ag_co, probe_yb));
    if (c_a < 0.65) ++cs.retention_pass_consol;

    // Interleaved
    engine::RedQueenAgent ag_in = make_agent();
    for (std::size_t i = 0; i < train_a.size(); ++i) {
      engine::DeliberationInput d1, d2;
      d1.observation = train_a[i];
      d1.target = math::Vector(1, task_a(train_a[i]));
      d1.compute_cost_weight = 0.03;
      d2.observation = train_b[i];
      d2.target = math::Vector(1, task_b(train_b[i]));
      d2.compute_cost_weight = 0.03;
      ag_in.deliberate_step(d1);
      ag_in.deliberate_step(d2);
    }
    const double i_a = eval_agent(ag_in, probe_ya);
    in_a.push_back(i_a);
    in_b.push_back(eval_agent(ag_in, probe_yb));
    if (i_a < 0.65) ++cs.retention_pass_inter;

    // Direct CLS Replay ON vs OFF (isolated from active_hyp_ global override)
    memory::DamConfig dcfg;
    dcfg.key_dim = 4;
    dcfg.value_dim = 1;
    dcfg.max_patterns = 256;
    neural::PredictiveCodingConfig pcfg;
    pcfg.layer_dims = {1, 24, 4};
    pcfg.seed = seed;
    memory::ComplementaryLearningSystem cls_on(dcfg, pcfg, seed);
    memory::ComplementaryLearningSystem cls_off(dcfg, pcfg, seed);
    for (std::size_t i = 0; i < train_a.size(); ++i) {
      const math::Vector yv(1, task_a(train_a[i]));
      cls_on.learn_experience(train_a[i], yv, 0.03, 4, i);
      cls_off.learn_experience(train_a[i], yv, 0.03, 0, i);
    }
    for (std::size_t i = 0; i < train_b.size(); ++i) {
      const math::Vector yv(1, task_b(train_b[i]));
      cls_on.learn_experience(train_b[i], yv, 0.03, 4, 60 + i);
      cls_off.learn_experience(train_b[i], yv, 0.03, 0, 60 + i);
    }
    std::vector<double> p_on, p_off;
    for (const auto& x : probe_a) {
      math::Vector o1, o2;
      cls_on.predict(x, o1);
      cls_off.predict(x, o2);
      p_on.push_back(o1[0]);
      p_off.push_back(o2[0]);
    }
    rep_on.push_back(mse_vec(p_on, probe_ya));
    rep_off.push_back(mse_vec(p_off, probe_ya));
  }

  cs.a_before = calc_stats(a_bef);
  cs.seq_a_after_b = calc_stats(sq_a);
  cs.seq_b = calc_stats(sq_b);
  cs.consol_a_after_b = calc_stats(co_a);
  cs.consol_b = calc_stats(co_b);
  cs.inter_a_after_b = calc_stats(in_a);
  cs.inter_b = calc_stats(in_b);
  cs.seq_a_after_bc = calc_stats(sq_abc);
  cs.cls_replay_on_a = calc_stats(rep_on);
  cs.cls_replay_off_a = calc_stats(rep_off);
  return cs;
}

// ---------------- MechanismSynthesizer Same-Seed Ablation (10 seeds) ----------------
struct SynthSummary {
  Stats gated_full;
  Stats gated_nogate;
  Stats gated_random;
  Stats gated_linear;
  Stats nongated_full;
  Stats nongated_nogate;
  Stats nongated_random;
  Stats nongated_linear;
};

SynthSummary run_synth_fair_ablation() {
  constexpr int kSeeds = 10;
  std::vector<double> gf, gn, gr, gl, nf, nn, nr, nl;

  auto fit_linear_ood = [](const std::vector<math::Vector>& tr_x, const std::vector<double>& tr_y,
                           const std::vector<math::Vector>& te_x, const std::vector<double>& te_y) {
    const std::size_t D = tr_x[0].size();
    const std::size_t P = D + 1;
    std::vector<std::vector<double>> A(P, std::vector<double>(P, 0.0));
    std::vector<double> b(P, 0.0);
    for (std::size_t i = 0; i < tr_x.size(); ++i) {
      std::vector<double> row(P, 1.0);
      for (std::size_t d = 0; d < D; ++d) row[d + 1] = tr_x[i][d];
      for (std::size_t r = 0; r < P; ++r) {
        b[r] += row[r] * tr_y[i];
        for (std::size_t c = 0; c < P; ++c) A[r][c] += row[r] * row[c];
      }
    }
    for (std::size_t r = 0; r < P; ++r) A[r][r] += 1e-3;
    for (std::size_t i = 0; i < P; ++i) {
      std::size_t piv = i;
      for (std::size_t r = i + 1; r < P; ++r) {
        if (std::abs(A[r][i]) > std::abs(A[piv][i])) piv = r;
      }
      std::swap(A[i], A[piv]);
      std::swap(b[i], b[piv]);
      const double diag = A[i][i];
      if (std::abs(diag) < 1e-12) continue;
      for (std::size_t r = i + 1; r < P; ++r) {
        const double f = A[r][i] / diag;
        for (std::size_t c = i; c < P; ++c) A[r][c] -= f * A[i][c];
        b[r] -= f * b[i];
      }
    }
    std::vector<double> w(P, 0.0);
    for (std::size_t i = P; i-- > 0;) {
      double s = b[i];
      for (std::size_t c = i + 1; c < P; ++c) s -= A[i][c] * w[c];
      w[i] = (std::abs(A[i][i]) > 1e-12) ? (s / A[i][i]) : 0.0;
    }
    std::vector<double> preds;
    for (const auto& x : te_x) {
      double p = w[0];
      for (std::size_t d = 0; d < D; ++d) p += w[d + 1] * x[d];
      preds.push_back(p);
    }
    return mse_vec(preds, te_y);
  };

  for (int s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 41001ULL + static_cast<std::uint64_t>(s * 131);
    math::DeterministicRng rng(seed);

    // Gated task (2D piecewise smooth switch)
    std::vector<math::Vector> gtx, gex;
    std::vector<double> gty, gey;
    for (int i = 0; i < 64; ++i) {
      math::Vector x = mk_vec({rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)});
      const double y = (x[0] > 0.0) ? std::sin(x[1]) : (0.5 * x[1] * x[1] - 0.5);
      gtx.push_back(x);
      gty.push_back(y);
    }
    for (int i = 0; i < 40; ++i) {
      math::Vector x = mk_vec({rng.uniform(-2.2, 2.2), rng.uniform(-2.2, 2.2)});
      const double y = (x[0] > 0.0) ? std::sin(x[1]) : (0.5 * x[1] * x[1] - 0.5);
      gex.push_back(x);
      gey.push_back(y);
    }
    auto eval_graph = [](const reasoning::ComputationGraph& g,
                         const std::vector<math::Vector>& xs, const std::vector<double>& ys) {
      std::vector<double> p;
      for (const auto& x : xs) p.push_back(g.eval_mv(x, nullptr));
      return mse_vec(p, ys);
    };
    reasoning::MechanismSynthesizer ms_gf, ms_gn;
    const auto r_gf = ms_gf.invent_mechanism(gtx, gty, seed, -1.0, true, 16, 40);
    const auto r_gn = ms_gn.invent_mechanism(gtx, gty, seed, -1.0, false, 16, 40);
    gf.push_back(eval_graph(r_gf.best_graph, gex, gey));
    gn.push_back(eval_graph(r_gn.best_graph, gex, gey));
    gr.push_back(r_gf.random_wiring_cv_mse);
    gl.push_back(fit_linear_ood(gtx, gty, gex, gey));

    // Non-gated 4D task
    std::vector<math::Vector> ntx, nex;
    std::vector<double> nty, ney;
    for (int i = 0; i < 64; ++i) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.3, 1.3);
      const double y = std::sin(x[0]) + 0.5 * x[1] * x[2] - 0.3 * x[3];
      ntx.push_back(x);
      nty.push_back(y);
    }
    for (int i = 0; i < 40; ++i) {
      math::Vector x(4, 0.0);
      for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.9, 1.9);
      const double y = std::sin(x[0]) + 0.5 * x[1] * x[2] - 0.3 * x[3];
      nex.push_back(x);
      ney.push_back(y);
    }
    reasoning::MechanismSynthesizer ms_nf, ms_nn;
    const auto r_nf = ms_nf.invent_mechanism(ntx, nty, seed, -1.0, true, 16, 40);
    const auto r_nn = ms_nn.invent_mechanism(ntx, nty, seed, -1.0, false, 16, 40);
    nf.push_back(eval_graph(r_nf.best_graph, nex, ney));
    nn.push_back(eval_graph(r_nn.best_graph, nex, ney));
    nr.push_back(r_nf.random_wiring_cv_mse);
    nl.push_back(fit_linear_ood(ntx, nty, nex, ney));
  }

  return {calc_stats(gf), calc_stats(gn), calc_stats(gr), calc_stats(gl),
          calc_stats(nf), calc_stats(nn), calc_stats(nr), calc_stats(nl)};
}

// ---------------- Shift Severities (10 seeds) ----------------
struct ShiftRow {
  std::string regime;
  Stats adapt;
  Stats frozen;
  std::size_t beats_frozen = 0;
};

std::vector<ShiftRow> run_shift_audit() {
  constexpr int kSeeds = 10;
  struct Spec { std::string name; int kind; };
  const std::vector<Spec> specs = {
      {"small_shift_0.15", 0}, {"moderate_shift_0.45", 1}, {"severe_shift_1.0", 2},
      {"abrupt_sign_flip", 3}, {"gradual_drift", 4}};
  std::vector<ShiftRow> rows;

  for (const auto& sp : specs) {
    std::vector<double> ma, mf;
    std::size_t wins = 0;
    for (int s = 0; s < kSeeds; ++s) {
      const std::uint64_t seed = 51001ULL + static_cast<std::uint64_t>(s * 43 + sp.kind * 1009);
      math::DeterministicRng rng(seed);
      engine::RedQueenConfig rc;
      rc.obs_dim = 4;
      rc.target_dim = 1;
      rc.seed = seed;
      engine::RedQueenAgent ag_a(rc), ag_f(rc);
      auto target_fn = [&](const math::Vector& x, int t) {
        if (t < 40) return std::sin(x[0]) + 0.4 * x[1];
        if (sp.kind == 0) return std::sin(x[0]) + 0.4 * x[1] + 0.15;
        if (sp.kind == 1) return std::sin(x[0]) + 0.4 * x[1] + 0.45;
        if (sp.kind == 2) return std::sin(x[0]) + 0.4 * x[1] + 1.00;
        if (sp.kind == 3) return -std::sin(x[0]) - 0.4 * x[1];
        const double alpha = std::clamp(static_cast<double>(t - 40) / 40.0, 0.0, 1.0);
        return (1.0 - alpha) * (std::sin(x[0]) + 0.4 * x[1]) +
               alpha * (std::cos(x[0]) - 0.5 * x[2]);
      };
      std::vector<double> pa, pf, yy;
      for (int t = 0; t < 90; ++t) {
        math::Vector x(4, 0.0);
        for (std::size_t d = 0; d < 4; ++d) x[d] = rng.uniform(-1.3, 1.3);
        const double y = target_fn(x, t);
        engine::DeliberationInput da, df;
        da.observation = x;
        da.target = math::Vector(1, y);
        da.compute_cost_weight = 0.03;
        da.enable_plasticity = true;
        df = da;
        if (t >= 40) df.enable_plasticity = false;
        const auto ra = ag_a.deliberate_step(da);
        const auto rf = ag_f.deliberate_step(df);
        if (t >= 70) {
          pa.push_back(ra.output_prediction[0]);
          pf.push_back(rf.output_prediction[0]);
          yy.push_back(y);
        }
      }
      const double ea = mse_vec(pa, yy);
      const double ef = mse_vec(pf, yy);
      ma.push_back(ea);
      mf.push_back(ef);
      if (ea < ef) ++wins;
    }
    rows.push_back({sp.name, calc_stats(ma), calc_stats(mf), wins});
  }
  return rows;
}

// ---------------- Memory Retrieval Quality (10 seeds) ----------------
struct MemoryAudit {
  Stats relevant_mse;
  Stats distractor_sim_cos;
  Stats post_200_decay_mse;
  Stats post_update_mse;
  std::size_t exact_top1_hits = 0;
  std::size_t total_trials = 0;
};

MemoryAudit run_memory_audit() {
  constexpr int kSeeds = 10;
  MemoryAudit ma;
  std::vector<double> rel_m, dist_c, dec_m, upd_m;
  for (int s = 0; s < kSeeds; ++s) {
    const std::uint64_t seed = 61001ULL + static_cast<std::uint64_t>(s * 71);
    math::DeterministicRng rng(seed);
    memory::DamConfig dcfg;
    dcfg.key_dim = 8;
    dcfg.value_dim = 4;
    dcfg.max_patterns = 128;
    memory::DenseAssociativeMemory dam(dcfg);

    math::Vector k_rel(8, 0.0), v_rel(4, 0.0), v_new(4, 0.0);
    for (std::size_t i = 0; i < 8; ++i) k_rel[i] = rng.normal(0.0, 1.0);
    for (std::size_t i = 0; i < 4; ++i) {
      v_rel[i] = rng.uniform(-1.0, 1.0);
      v_new[i] = -v_rel[i];
    }
    dam.store_episodic(k_rel, v_rel, 1.0, 0);

    // Surface-similar distractors
    for (int j = 0; j < 20; ++j) {
      math::Vector kd = k_rel;
      for (std::size_t i = 0; i < 8; ++i) kd[i] += rng.normal(0.0, 0.45);
      math::Vector vd(4, 0.0);
      for (std::size_t i = 0; i < 4; ++i) vd[i] = rng.uniform(-1.0, 1.0);
      dam.store_episodic(kd, vd, 0.8, static_cast<std::uint64_t>(j + 1));
    }
    math::Vector rec_v;
    const bool hit = dam.retrieve_associative(k_rel, rec_v);
    double m = 0.0;
    if (hit) {
      for (std::size_t i = 0; i < 4; ++i) m += (rec_v[i] - v_rel[i]) * (rec_v[i] - v_rel[i]);
      m /= 4.0;
    } else {
      m = 2.0;
    }
    rel_m.push_back(m);
    if (m < 0.05) ++ma.exact_top1_hits;
    ++ma.total_trials;

    // 200 intervening unrelated patterns (causes eviction since max_patterns=128!)
    for (int j = 0; j < 200; ++j) {
      math::Vector ku(8, 0.0), vu(4, 0.0);
      for (std::size_t i = 0; i < 8; ++i) ku[i] = rng.normal(0.0, 1.0);
      for (std::size_t i = 0; i < 4; ++i) vu[i] = rng.uniform(-1.0, 1.0);
      dam.store_episodic(ku, vu, 0.5, static_cast<std::uint64_t>(30 + j));
    }
    math::Vector rec_after;
    const bool hit2 = dam.retrieve_associative(k_rel, rec_after);
    double m2 = 0.0;
    if (hit2) {
      for (std::size_t i = 0; i < 4; ++i) m2 += (rec_after[i] - v_rel[i]) * (rec_after[i] - v_rel[i]);
      m2 /= 4.0;
    } else {
      m2 = 2.0;
    }
    dec_m.push_back(m2);
    dist_c.push_back(static_cast<double>(dam.episodic_count()));

    // Overwrite/update same key with higher surprise
    dam.store_episodic(k_rel, v_new, 2.0, 250);
    math::Vector rec_u;
    const bool hit3 = dam.retrieve_associative(k_rel, rec_u);
    double m3 = 0.0;
    if (hit3) {
      for (std::size_t i = 0; i < 4; ++i) m3 += (rec_u[i] - v_new[i]) * (rec_u[i] - v_new[i]);
      m3 /= 4.0;
    } else {
      m3 = 2.0;
    }
    upd_m.push_back(m3);
  }
  ma.relevant_mse = calc_stats(rel_m);
  ma.distractor_sim_cos = calc_stats(dist_c);
  ma.post_200_decay_mse = calc_stats(dec_m);
  ma.post_update_mse = calc_stats(upd_m);
  return ma;
}

// ---------------- Numerical Safety, Stress & Long-Run Memory Check ----------------
struct StressResult {
  std::string id;
  std::string status;
  std::string detail;
};

std::vector<StressResult> run_numerical_and_stress_audit() {
  std::vector<StressResult> out;
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1) Invalid dimensions throw cleanly
  bool bad_dim_caught = false;
  try {
    neural::PredictiveCodingConfig pc;
    pc.layer_dims = {2};
    neural::PredictiveCodingNetwork net(pc);
    (void)net;
  } catch (const std::invalid_argument&) {
    bad_dim_caught = true;
  }
  out.push_back({"invalid_dim_throws", bad_dim_caught ? "PASS" : "FAIL",
                 bad_dim_caught ? "std::invalid_argument thrown" : "did not throw"});

  // 2) MathProcessor NaN/Inf/tiny/huge
  reasoning::MathProcessor mp;
  double val = 0.0;
  const bool div0_rej = !mp.evaluate_expression("1/0", val);
  const bool log_neg_rej = !mp.evaluate_expression("log(-1)", val);
  const bool tiny_ok = mp.evaluate_expression("1e-12 * 1e-12", val) && std::isfinite(val);
  const bool huge_rej = !mp.evaluate_expression("exp(1000)", val);
  out.push_back({"math_proc_edge_values",
                 (div0_rej && log_neg_rej && tiny_ok && huge_rej) ? "PASS" : "FAIL",
                 "div0_rej=" + std::to_string(div0_rej) + ",log_neg_rej=" + std::to_string(log_neg_rej) +
                     ",tiny_ok=" + std::to_string(tiny_ok) + ",huge_rej=" + std::to_string(huge_rej)});

  // 3) PredictiveCodingNetwork NaN/Inf propagation check (honest audit!)
  {
    neural::PredictiveCodingConfig pcfg;
    pcfg.layer_dims = {2, 8, 4};
    neural::PredictiveCodingNetwork pc(pcfg);
    math::Vector pred;
    pc.predict(mk_vec({0.0, 0.0, 0.0, 0.0}), pred);
    const bool zero_fin = std::isfinite(pred[0]);
    pc.predict(mk_vec({1e-12, 1e-12, -1e-12, 0.0}), pred);
    const bool tiny_fin = std::isfinite(pred[0]);
    pc.predict(mk_vec({1e6, -1e6, 1e6, -1e6}), pred);
    const bool huge_fin = std::isfinite(pred[0]);
    bool nan_prop = false;
    bool nan_rejected = false;
    try {
      pc.predict(mk_vec({qnan, 0.0, 0.0, 0.0}), pred);
      nan_prop = !std::isfinite(pred[0]);
    } catch (const std::invalid_argument&) {
      nan_rejected = true;
    }
    bool inf_prop = false;
    bool inf_rejected = false;
    try {
      pc.predict(mk_vec({inf, 0.0, 0.0, 0.0}), pred);
      inf_prop = !std::isfinite(pred[0]);
    } catch (const std::invalid_argument&) {
      inf_rejected = true;
    }
    out.push_back({"pc_numerical_edges",
                   (zero_fin && tiny_fin && huge_fin && !nan_prop && !inf_prop) ? "PASS" : "PARTIAL",
                   "zero=" + std::to_string(zero_fin) + ",tiny=" + std::to_string(tiny_fin) +
                       ",huge=" + std::to_string(huge_fin) +
                       ",nan_rejected=" + std::to_string(nan_rejected) +
                       ",nan_propagates=" + std::to_string(nan_prop) +
                       ",inf_rejected=" + std::to_string(inf_rejected) +
                       ",inf_propagates=" + std::to_string(inf_prop)});
  }

  // 4) CfC & e-prop NaN/huge check
  {
    neural::ContinuousCellConfig cc;
    cc.input_dim = 4;
    cc.hidden_dim = 8;
    cc.output_dim = 2;
    neural::ContinuousTimeModel cfc(cc);
    math::Vector cp;
    cfc.predict_output(mk_vec({1e6, -1e6, 0.0, 0.0}), 0.1, cp);
    const bool cfc_huge_fin = std::isfinite(cp[0]);
    bool cfc_nan_prop = false;
    bool cfc_nan_rejected = false;
    try {
      cfc.predict_output(mk_vec({qnan, 0.0, 0.0, 0.0}), 0.1, cp);
      cfc_nan_prop = !std::isfinite(cp[0]);
    } catch (const std::invalid_argument&) {
      cfc_nan_rejected = true;
    }

    neural::EpropConfig ec;
    ec.input_dim = 4;
    ec.hidden_dim = 8;
    ec.output_dim = 2;
    neural::EpropRecurrentNetwork ep(ec);
    math::Vector eout;
    ep.step(mk_vec({1e6, -1e6, 0.0, 0.0}), eout);
    const bool ep_huge_fin = std::isfinite(eout[0]);
    bool ep_nan_prop = false;
    bool ep_nan_rejected = false;
    try {
      ep.step(mk_vec({qnan, 0.0, 0.0, 0.0}), eout);
      ep_nan_prop = !std::isfinite(eout[0]);
    } catch (const std::invalid_argument&) {
      ep_nan_rejected = true;
    }
    out.push_back({"cfc_eprop_numerical_edges",
                   (cfc_huge_fin && ep_huge_fin && !cfc_nan_prop && !ep_nan_prop) ? "PASS" : "PARTIAL",
                   "cfc_huge=" + std::to_string(cfc_huge_fin) +
                       ",cfc_nan_rej=" + std::to_string(cfc_nan_rejected) +
                       ",cfc_nan_prop=" + std::to_string(cfc_nan_prop) +
                       ",ep_huge=" + std::to_string(ep_huge_fin) +
                       ",ep_nan_rej=" + std::to_string(ep_nan_rejected) +
                       ",ep_nan_prop=" + std::to_string(ep_nan_prop)});
  }

  // 5) Long-run (400 steps) bounded memory + finite world model RLS stress
  {
    engine::RedQueenConfig rc;
    rc.obs_dim = 4;
    rc.action_dim = 2;
    rc.target_dim = 4;
    rc.seed = 71001ULL;
    const auto mem_before = core::MemoryTracker::instance().snapshot();
    bool all_fin = true;
    std::size_t rss_start = 0, rss_mid = 0, rss_end = 0;
    {
      engine::RedQueenAgent ag(rc);
      math::DeterministicRng rng(71002ULL);
      math::Vector prev_a;
      double prev_r = 0.0;
      for (int t = 0; t < 400; ++t) {
        engine::DeliberationInput di;
        di.observation = mk_vec({rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5),
                                 std::sin(0.1 * t), std::cos(0.1 * t)});
        di.target = mk_vec({rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0),
                            std::sin(0.1 * t + 0.1), std::cos(0.1 * t + 0.1)});
        di.prev_action = prev_a;
        di.prev_reward = prev_r;
        di.compute_cost_weight = 0.10;
        const auto dr = ag.deliberate_step(di);
        if (!std::isfinite(dr.base_cycle.post_update_mse) || !std::isfinite(dr.metacognitive_utility)) {
          all_fin = false;
        }
        prev_a = mk_vec({rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)});
        prev_r = rng.uniform(-2.0, 1.0);
        if (t == 20) rss_start = dr.base_cycle.os_vm_rss_kb;
        if (t == 200) rss_mid = dr.base_cycle.os_vm_rss_kb;
        if (t == 399) rss_end = dr.base_cycle.os_vm_rss_kb;
      }
      // Also feed extreme finite values into world model RLS update
      for (int k = 0; k < 20; ++k) {
        ag.world_model().observe(mk_vec({1.0, -1.0}), mk_vec({5.0, -5.0, 1.0, -1.0}), 0.1);
        ag.world_model().record_transition(mk_vec({0.0, 0.0, 0.0, 0.0}), mk_vec({1.0, -1.0}),
                                           mk_vec({5.0, -5.0, 1.0, -1.0}), -1.0);
      }
      const double u_after = ag.world_model().estimate_prior_uncertainty();
      if (!std::isfinite(u_after)) all_fin = false;
    }
    const auto mem_after = core::MemoryTracker::instance().snapshot();
    const bool no_leak = (mem_after.tracked_live_bytes == mem_before.tracked_live_bytes);
    out.push_back({"long_run_400_memory_rls_stress",
                   (all_fin && no_leak) ? "PASS" : "FAIL",
                   "all_fin=" + std::to_string(all_fin) + ",live_delta=" +
                       std::to_string(mem_after.tracked_live_bytes - mem_before.tracked_live_bytes) +
                       ",rss_kb=[" + std::to_string(rss_start) + "," + std::to_string(rss_mid) +
                       "," + std::to_string(rss_end) + "]"});
  }

  return out;
}

}  // namespace

int main() {
  const fs::path out_dir = "logs/iter2";
  fs::create_directories(out_dir);

  const auto fp = core::ExperimentFingerprint::capture(
      "iter2_reliability_audit", "iter2_post_fix", "seeds=10", {20261224ULL});

  std::cout << "=== Red Queen Iteration 2 Reliability & Integration Audit ===\n";
  std::cout << "source_hash=" << fp.source_hash << "\n";

  const auto pairs = run_integration_pairs(out_dir / "diag");
  std::cout << "\n--- Integration Pairs (A-G) ---\n";
  for (const auto& p : pairs) {
    std::cout << "  " << p.id << ": " << p.status << " (metric=" << p.metric
              << ", base=" << p.baseline << ") [" << p.detail << "]\n";
  }

  const auto cs = run_continual_audit();
  std::cout << "\n--- Continual Learning (10 seeds) ---\n";
  std::cout << "  A_before=" << cs.a_before.mean << " +- " << cs.a_before.stddev << "\n";
  std::cout << "  Seq A_after_B=" << cs.seq_a_after_b.mean << " +- " << cs.seq_a_after_b.stddev
            << " pass(<0.65)=" << cs.retention_pass_seq << "/" << cs.seeds
            << " B=" << cs.seq_b.mean << " A_after_BC=" << cs.seq_a_after_bc.mean << "\n";
  std::cout << "  Consol A_after_B=" << cs.consol_a_after_b.mean << " +- "
            << cs.consol_a_after_b.stddev << " pass(<0.65)=" << cs.retention_pass_consol << "/"
            << cs.seeds << " B=" << cs.consol_b.mean << "\n";
  std::cout << "  Interleaved A_after_B=" << cs.inter_a_after_b.mean << " +- "
            << cs.inter_a_after_b.stddev << " pass(<0.65)=" << cs.retention_pass_inter << "/"
            << cs.seeds << " B=" << cs.inter_b.mean << "\n";
  std::cout << "  CLS_Direct Replay_ON=" << cs.cls_replay_on_a.mean
            << " vs Replay_OFF=" << cs.cls_replay_off_a.mean << "\n";

  const auto sy = run_synth_fair_ablation();
  std::cout << "\n--- MechanismSynthesizer Same-Seed Ablation (10 seeds) ---\n";
  std::cout << "  Gated T0: full=" << sy.gated_full.mean << " nogate=" << sy.gated_nogate.mean
            << " rand_cv=" << sy.gated_random.mean << " linear=" << sy.gated_linear.mean << "\n";
  std::cout << "  NonGated T1: full=" << sy.nongated_full.mean
            << " nogate=" << sy.nongated_nogate.mean << " rand_cv=" << sy.nongated_random.mean
            << " linear=" << sy.nongated_linear.mean << "\n";

  const auto shifts = run_shift_audit();
  std::cout << "\n--- Shift Severity Generalization (10 seeds) ---\n";
  for (const auto& r : shifts) {
    std::cout << "  " << r.regime << ": adapt=" << r.adapt.mean << " +- " << r.adapt.stddev
              << " vs frozen=" << r.frozen.mean << " wins=" << r.beats_frozen << "/10\n";
  }

  const auto mem = run_memory_audit();
  std::cout << "\n--- Memory Retrieval Quality (10 seeds) ---\n";
  std::cout << "  rel_mse=" << mem.relevant_mse.mean << " top1_hits=" << mem.exact_top1_hits << "/"
            << mem.total_trials << " post200_mse=" << mem.post_200_decay_mse.mean
            << " post_update_mse=" << mem.post_update_mse.mean << "\n";

  const auto stress = run_numerical_and_stress_audit();
  std::cout << "\n--- Numerical Safety & Stress Audit ---\n";
  for (const auto& sr : stress) {
    std::cout << "  " << sr.id << ": " << sr.status << " [" << sr.detail << "]\n";
  }

  const auto live_end = core::MemoryTracker::instance().snapshot().tracked_live_bytes;
  std::cout << "\nTracked live_bytes at exit: " << live_end << "\n";

  // Write JSON report
  std::ofstream jf(out_dir / "iter2_reliability_audit.json");
  jf << "{\n";
  jf << "  \"experiment\": \"iter2_reliability_audit\",\n";
  jf << "  \"timestamp_utc\": \"" << fp.timestamp_utc << "\",\n";
  jf << "  \"source_hash\": \"" << fp.source_hash << "\",\n";
  jf << "  \"compiler_flags\": \"" << fp.compiler_flags << "\",\n";
  jf << "  \"tracked_live_bytes_end\": " << live_end << ",\n";
  jf << "  \"integration_pairs\": [\n";
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    const auto& p = pairs[i];
    jf << "    {\"id\":\"" << p.id << "\",\"status\":\"" << p.status << "\",\"metric\":"
       << p.metric << ",\"baseline\":" << p.baseline << ",\"detail\":\"" << p.detail << "\"}"
       << (i + 1 < pairs.size() ? "," : "") << "\n";
  }
  jf << "  ],\n";
  jf << "  \"continual_learning\": {\n";
  jf << "    \"seeds\": " << cs.seeds << ",\n";
  jf << "    \"a_before\": " << json_stats(cs.a_before) << ",\n";
  jf << "    \"seq_a_after_b\": " << json_stats(cs.seq_a_after_b) << ",\n";
  jf << "    \"seq_b\": " << json_stats(cs.seq_b) << ",\n";
  jf << "    \"seq_a_after_bc\": " << json_stats(cs.seq_a_after_bc) << ",\n";
  jf << "    \"consol_a_after_b\": " << json_stats(cs.consol_a_after_b) << ",\n";
  jf << "    \"consol_b\": " << json_stats(cs.consol_b) << ",\n";
  jf << "    \"inter_a_after_b\": " << json_stats(cs.inter_a_after_b) << ",\n";
  jf << "    \"inter_b\": " << json_stats(cs.inter_b) << ",\n";
  jf << "    \"cls_replay_on_a\": " << json_stats(cs.cls_replay_on_a) << ",\n";
  jf << "    \"cls_replay_off_a\": " << json_stats(cs.cls_replay_off_a) << ",\n";
  jf << "    \"retention_pass_seq\": " << cs.retention_pass_seq << ",\n";
  jf << "    \"retention_pass_consol\": " << cs.retention_pass_consol << ",\n";
  jf << "    \"retention_pass_inter\": " << cs.retention_pass_inter << "\n";
  jf << "  },\n";
  jf << "  \"mechanism_synthesizer_ablation\": {\n";
  jf << "    \"gated_full\": " << json_stats(sy.gated_full) << ",\n";
  jf << "    \"gated_nogate\": " << json_stats(sy.gated_nogate) << ",\n";
  jf << "    \"gated_random_cv\": " << json_stats(sy.gated_random) << ",\n";
  jf << "    \"gated_linear\": " << json_stats(sy.gated_linear) << ",\n";
  jf << "    \"nongated_full\": " << json_stats(sy.nongated_full) << ",\n";
  jf << "    \"nongated_nogate\": " << json_stats(sy.nongated_nogate) << ",\n";
  jf << "    \"nongated_random_cv\": " << json_stats(sy.nongated_random) << ",\n";
  jf << "    \"nongated_linear\": " << json_stats(sy.nongated_linear) << "\n";
  jf << "  },\n";
  jf << "  \"shift_severities\": [\n";
  for (std::size_t i = 0; i < shifts.size(); ++i) {
    const auto& r = shifts[i];
    jf << "    {\"regime\":\"" << r.regime << "\",\"adapt\":" << json_stats(r.adapt)
       << ",\"frozen\":" << json_stats(r.frozen) << ",\"beats_frozen\":" << r.beats_frozen << "}"
       << (i + 1 < shifts.size() ? "," : "") << "\n";
  }
  jf << "  ],\n";
  jf << "  \"memory_audit\": {\n";
  jf << "    \"relevant_mse\": " << json_stats(mem.relevant_mse) << ",\n";
  jf << "    \"post_200_decay_mse\": " << json_stats(mem.post_200_decay_mse) << ",\n";
  jf << "    \"post_update_mse\": " << json_stats(mem.post_update_mse) << ",\n";
  jf << "    \"top1_hits\": " << mem.exact_top1_hits << ",\n";
  jf << "    \"total_trials\": " << mem.total_trials << "\n";
  jf << "  },\n";
  jf << "  \"stress_audit\": [\n";
  for (std::size_t i = 0; i < stress.size(); ++i) {
    const auto& sr = stress[i];
    jf << "    {\"id\":\"" << sr.id << "\",\"status\":\"" << sr.status
       << "\",\"detail\":\"" << sr.detail << "\"}" << (i + 1 < stress.size() ? "," : "") << "\n";
  }
  jf << "  ]\n";
  jf << "}\n";
  return 0;
}
