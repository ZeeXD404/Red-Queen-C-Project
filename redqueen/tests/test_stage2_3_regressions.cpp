#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace redqueen;

namespace {

math::Vector make_vec(std::initializer_list<double> vals) {
  math::Vector v(vals.size());
  std::size_t i = 0;
  for (double x : vals) v[i++] = x;
  return v;
}

void test_f10_cfc_and_rk4_ltc() {
  neural::ContinuousCellConfig cfg;
  cfg.input_dim = 3;
  cfg.hidden_dim = 8;
  cfg.output_dim = 2;
  cfg.mode = neural::ContinuousCellMode::ClosedFormCfC;
  cfg.seed = 4201ULL;
  neural::ContinuousTimeModel cfc(cfg);

  const math::Vector in = make_vec({0.8, -0.5, 1.1});
  const math::Vector h_in = make_vec({0.3, -0.7, 0.2, 0.9, -0.4, 0.1, 0.6, -0.8});
  math::Vector h_zero(8, 0.0), h_tiny(8, 0.0), h_small(8, 0.0);

  // 1) Exact dt=0 identity & smooth continuous limit h(dt->0+) = h_in
  cfc.step_from_state(in, 0.0, h_in, h_zero);
  double inf0 = 0.0;
  for (std::size_t i = 0; i < 8; ++i) inf0 = std::max(inf0, std::abs(h_zero[i] - h_in[i]));
  assert(inf0 == 0.0);

  cfc.step_from_state(in, 1e-12, h_in, h_tiny);
  double inf_tiny = 0.0;
  for (std::size_t i = 0; i < 8; ++i) inf_tiny = std::max(inf_tiny, std::abs(h_tiny[i] - h_in[i]));
  assert(inf_tiny <= 1e-10);

  cfc.step_from_state(in, 1e-6, h_in, h_small);
  double inf_small = 0.0;
  for (std::size_t i = 0; i < 8; ++i) inf_small = std::max(inf_small, std::abs(h_small[i] - h_in[i]));
  assert(inf_small < 1e-4);

  // 2) Exact finite-difference parity for eval_cfc_cached / accum_cfc_grad (skip path + gate params)
  neural::ContinuousTimeModel::CfcStepCache cache;
  math::Vector h_out(8, 0.0);
  cfc.eval_cfc_cached(in, 0.15, h_in, h_out, cache);
  math::Vector dh_out = make_vec({0.5, -0.3, 0.7, -0.2, 0.4, -0.6, 0.8, -0.1});
  auto grads = cfc.make_zero_grads();
  math::Vector d_in(3, 0.0), d_hin(8, 0.0);
  cfc.accum_cfc_grad(cache, dh_out, grads, d_in, d_hin);

  const double eps = 1e-6;
  double max_grad_diff = 0.0;
  for (std::size_t j = 0; j < 8; ++j) {
    math::Vector h_p = h_in, h_m = h_in;
    h_p[j] += eps;
    h_m[j] -= eps;
    math::Vector op(8, 0.0), om(8, 0.0);
    cfc.step_from_state(in, 0.15, h_p, op);
    cfc.step_from_state(in, 0.15, h_m, om);
    double num = 0.0;
    for (std::size_t i = 0; i < 8; ++i) num += dh_out[i] * (op[i] - om[i]) / (2.0 * eps);
    max_grad_diff = std::max(max_grad_diff, std::abs(num - d_hin[j]));
  }
  for (std::size_t j = 0; j < 3; ++j) {
    math::Vector ip = in, im = in;
    ip[j] += eps;
    im[j] -= eps;
    math::Vector op(8, 0.0), om(8, 0.0);
    cfc.step_from_state(ip, 0.15, h_in, op);
    cfc.step_from_state(im, 0.15, h_in, om);
    double num = 0.0;
    for (std::size_t i = 0; i < 8; ++i) num += dh_out[i] * (op[i] - om[i]) / (2.0 * eps);
    max_grad_diff = std::max(max_grad_diff, std::abs(num - d_in[j]));
  }
  assert(max_grad_diff < 1e-6);

  // 3) RK4-LTC reverse-mode AD online sine learning
  neural::ContinuousCellConfig rk_cfg;
  rk_cfg.input_dim = 2;
  rk_cfg.hidden_dim = 12;
  rk_cfg.output_dim = 1;
  rk_cfg.mode = neural::ContinuousCellMode::ExactRK4LTC;
  rk_cfg.rk4_substeps = 4;
  rk_cfg.seed = 4202ULL;
  neural::ContinuousTimeModel rk4(rk_cfg);

  auto eval_sine_mse = [&](neural::ContinuousTimeModel& m) {
    m.reset_state();
    double mse = 0.0;
    math::Vector x(2), pred(1);
    for (int t = 0; t < 25; ++t) {
      const double phase = 0.25 * t;
      x[0] = std::sin(phase);
      x[1] = std::cos(phase);
      const double tgt = std::sin(phase + 0.25);
      m.predict_output(x, 0.25, pred);
      const double e = pred[0] - tgt;
      mse += e * e;
    }
    return mse / 25.0;
  };
  const double rk_init = eval_sine_mse(rk4);
  for (int ep = 0; ep < 35; ++ep) {
    rk4.reset_state();
    math::Vector x(2), tgt(1);
    for (int t = 0; t < 25; ++t) {
      const double phase = 0.25 * t;
      x[0] = std::sin(phase);
      x[1] = std::cos(phase);
      tgt[0] = std::sin(phase + 0.25);
      rk4.online_learn_step(x, 0.25, tgt, 0.04, 0.02);
    }
  }
  const double rk_final = eval_sine_mse(rk4);
  assert(rk_final < rk_init * 0.30);

  // 4) Non-finite rejection
  bool threw_nan = false;
  try {
    math::Vector bad = in;
    bad[0] = std::numeric_limits<double>::quiet_NaN();
    cfc.step_from_state(bad, 0.1, h_in, h_zero);
  } catch (const std::invalid_argument&) {
    threw_nan = true;
  }
  assert(threw_nan);

  std::cout << "[PASS] F-10 CfC continuity (inf0=" << inf0 << ", tiny=" << inf_tiny
            << "), AD parity (max_diff=" << max_grad_diff << "), RK4-LTC AD (" << rk_init
            << " -> " << rk_final << ")\n";
}

void test_f04_f05_world_model_safety() {
  simulation::WorldModelConfig wcfg;
  wcfg.obs_dim = 4;
  wcfg.action_dim = 2;
  wcfg.seed = 4301ULL;
  simulation::LatentWorldModel wm(wcfg);

  // Seed benign trajectories first so mode-dimension detector sees continuous (x,y) motion
  for (int k = 0; k < 20; ++k) {
    const double y0 = -1.0 + 0.1 * static_cast<double>(k);
    wm.record_transition(make_vec({-0.8, y0, 0.1, 0.05}), make_vec({0.5, 0.2}),
                         make_vec({-0.3, y0 + 0.1, 0.2, -0.05}), -0.2);
  }
  // Seed hazard wall along x=0, |y|<=0.40
  for (int k = -4; k <= 4; ++k) {
    const double y = 0.1 * static_cast<double>(k);
    wm.record_transition(make_vec({-0.1, y, 0.1, 0.0}), make_vec({0.5, 0.0}),
                         make_vec({0.0, y, 0.0, 0.0}), -8.5);
  }

  const math::Vector wp_a = make_vec({-0.8, 0.0, 0.0, 0.0});
  const math::Vector wp_b = make_vec({0.8, 0.0, 0.0, 0.0});
  const double r5 = wm.estimate_segment_risk(wp_a, wp_b, 5);
  const double r9 = wm.estimate_segment_risk(wp_a, wp_b, 9);
  const double r17 = wm.estimate_segment_risk(wp_a, wp_b, 17);
  const double r65 = wm.estimate_segment_risk(wp_a, wp_b, 65);
  assert(std::abs(r5 - r9) < 1e-12);
  assert(std::abs(r9 - r17) < 1e-12);
  assert(std::abs(r17 - r65) < 1e-12);

  const double r_graze = wm.estimate_segment_risk(make_vec({-0.8, 0.52, 0.0, 0.0}),
                                                  make_vec({0.8, 0.52, 0.0, 0.0}), 9);
  const double r_clear = wm.estimate_segment_risk(make_vec({-0.8, 1.1, 0.0, 0.0}),
                                                  make_vec({0.8, 1.1, 0.0, 0.0}), 9);
  assert(r9 > r_graze && r_graze > r_clear);

  const math::Vector mid = make_vec({0.0, 0.0, 0.0, 0.0});
  assert(std::abs(wm.estimate_segment_risk(mid, mid, 1) - wm.estimate_point_risk(mid)) < 1e-12);

  // F-05: Frozen-plasticity online empirical hazard recording via deliberate_step
  engine::RedQueenConfig rcfg;
  rcfg.obs_dim = 4;
  rcfg.target_dim = 4;
  rcfg.action_dim = 2;
  rcfg.seed = 4302ULL;
  engine::RedQueenAgent ag(rcfg);

  for (int k = 0; k < 4; ++k) {
    engine::DeliberationInput db;
    db.observation = make_vec({-0.8 + 0.15 * k, 0.0, 0.0, 0.0});
    db.goal_obs = make_vec({0.8, 0.0, 0.0, 0.0});
    db.prev_action = make_vec({0.2, 0.0});
    db.prev_reward = -0.2;
    db.enable_plasticity = false;
    db.allow_online_hazard_recording = true;
    db.force_strategy = true;
    db.forced_strategy = engine::CognitiveStrategy::FastAssociativeRecall;
    ag.deliberate_step(db);
  }

  engine::DeliberationInput d0;
  d0.observation = make_vec({-0.1, 0.0, 0.0, 0.0});
  d0.goal_obs = make_vec({0.8, 0.0, 0.0, 0.0});
  d0.prev_action = make_vec({0.2, 0.0});
  d0.prev_reward = -0.2;
  d0.enable_plasticity = false;
  d0.allow_online_hazard_recording = true;
  d0.force_strategy = true;
  d0.forced_strategy = engine::CognitiveStrategy::FastAssociativeRecall;
  ag.deliberate_step(d0);

  engine::DeliberationInput d1 = d0;
  d1.observation = make_vec({0.1, 0.0, 0.0, 0.0});
  d1.prev_action = make_vec({0.2, 0.0});
  d1.prev_reward = -9.0;  // Strong empirical hazard penalty while plasticity=false
  ag.deliberate_step(d1);

  assert(ag.world_model().has_hazard_samples());
  assert(ag.world_model().graph_node_count() >= 2);
  assert(ag.world_model().estimate_point_risk(make_vec({0.0, 0.0, 0.0, 0.0})) > 1.0);

  std::cout << "[PASS] F-04/F-05 segment risk invariant (" << r9 << " > " << r_graze
            << " > " << r_clear << ") & frozen hazard recording\n";
}

void test_f06_m03_dam_clustered_and_dedup() {
  for (std::size_t dim : {std::size_t{8}, std::size_t{32}, std::size_t{64}}) {
    auto run_eval = [&](std::size_t poly_p) {
      memory::DamConfig dcfg;
      dcfg.key_dim = dim;
      dcfg.value_dim = dim;
      dcfg.max_patterns = 128;
      dcfg.poly_power = poly_p;
      dcfg.recall_steps = 8;
      dcfg.recall_step_size = 0.8;
      memory::DenseAssociativeMemory dam(dcfg);
      math::DeterministicRng rng(4400ULL + dim + poly_p);

      std::vector<math::Vector> keys, vals;
      for (int c = 0; c < 5; ++c) {
        math::Vector center(dim);
        for (std::size_t i = 0; i < dim; ++i) center[i] = rng.rademacher();
        for (int m = 0; m < 8; ++m) {
          math::Vector k = center;
          math::Vector v(dim);
          for (std::size_t i = 0; i < dim; ++i) {
            k[i] += rng.normal(0.0, 0.22);
            v[i] = rng.rademacher();
          }
          dam.store_episodic(k, v, 1.0, static_cast<std::uint64_t>(c * 8 + m));
          keys.push_back(k);
          vals.push_back(v);
        }
      }
      std::size_t hits = 0;
      for (std::size_t idx = 0; idx < keys.size(); ++idx) {
        math::Vector q = keys[idx];
        for (std::size_t i = 0; i < dim; ++i) q[i] += rng.normal(0.0, 0.08);
        math::Vector rec(dim);
        if (dam.retrieve_associative(q, rec) && math::cosine_similarity(rec.span(), vals[idx].span()) > 0.90) {
          ++hits;
        }
      }
      return static_cast<double>(hits) / static_cast<double>(keys.size());
    };
    const double dam_acc = run_eval(8);
    const double hop_acc = run_eval(2);
    assert(dam_acc >= 0.95);
    assert(hop_acc <= 0.30);
  }

  // Exact-key deduplication
  memory::DamConfig dcfg;
  dcfg.key_dim = 4;
  dcfg.value_dim = 2;
  dcfg.poly_power = 6;
  memory::DenseAssociativeMemory dam(dcfg);
  const math::Vector key = make_vec({1.0, -1.0, 0.5, -0.5});
  dam.store_episodic(key, make_vec({2.0, 3.0}), 1.0, 1);
  dam.store_episodic(key, make_vec({20.0, -4.0}), 2.0, 2);
  assert(dam.episodic_count() == 1);
  math::Vector recalled(2, 0.0);
  assert(dam.retrieve_associative(key, recalled));
  assert(std::abs(recalled[0] - 20.0) < 1e-6);

  std::cout << "[PASS] F-06/M-03 LogSumExp DAM clustered recall (D=8,32,64 >=95%) & exact-key dedup\n";
}

void test_f01_live_agent_replay_consolidation() {
  // Disjoint continual tasks across Task A (dims 0,1) and Task B (dims 2,3)
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 2;
  cfg.action_dim = 2;
  cfg.seed = 4501ULL;

  engine::RedQueenAgent ag_consol(cfg);
  engine::RedQueenAgent ag_no_consol(cfg);
  math::DeterministicRng rng(4502ULL);

  auto eval_pc_task_a = [&](engine::RedQueenAgent& ag) {
    math::DeterministicRng erng(4599ULL);
    double mse = 0.0;
    math::Vector pred(2, 0.0);
    for (int i = 0; i < 24; ++i) {
      math::Vector x(4, 0.0);
      x[0] = erng.uniform(0.4, 1.0);
      x[1] = erng.uniform(-1.0, -0.4);
      const math::Vector y = make_vec({0.85 * x[0] - 0.35 * x[1], -0.60 * x[0] + 0.50 * x[1]});
      ag.predictive_net().predict(x, pred);
      mse += math::mse_loss(pred.span(), y.span());
    }
    return mse / 24.0;
  };

  // Phase 1: Learn Task A (feed directly through cognitive_step / CLS)
  for (int t = 0; t < 160; ++t) {
    math::Vector x(4, 0.0);
    x[0] = rng.uniform(0.4, 1.0);
    x[1] = rng.uniform(-1.0, -0.4);
    const math::Vector y = make_vec({0.85 * x[0] - 0.35 * x[1], -0.60 * x[0] + 0.50 * x[1]});
    ag_consol.cognitive_step(x, y, 0.1, 0.05, true);
    ag_no_consol.cognitive_step(x, y, 0.1, 0.05, true);
  }
  const double a_before = eval_pc_task_a(ag_consol);
  assert(a_before < 0.05);

  // Phase 2: Sequential interfering Task B directly in pc_net + cognitive_step
  for (int t = 0; t < 160; ++t) {
    math::Vector x(4, 0.0);
    x[2] = rng.uniform(0.4, 1.0);
    x[3] = rng.uniform(-1.0, -0.4);
    const math::Vector y = make_vec({-0.80 * x[2] + 0.40 * x[3], 0.70 * x[2] + 0.30 * x[3]});
    // Train Task B using cognitive_step without consolidation call yet
    ag_consol.cognitive_step(x, y, 0.1, 0.05, true);
    ag_no_consol.cognitive_step(x, y, 0.1, 0.05, true);
  }
  const double pre_consol_loss = eval_pc_task_a(ag_consol);
  const double consol_ret_loss = ag_consol.consolidate(48, 0.03);
  const double post_consol_loss = eval_pc_task_a(ag_consol);
  const double no_consol_loss = eval_pc_task_a(ag_no_consol);

  assert(std::isfinite(consol_ret_loss));
  assert(post_consol_loss < no_consol_loss * 0.65);
  assert(post_consol_loss <= pre_consol_loss * 0.65);

  std::cout << "[PASS] F-01 live pc_net_ consolidation: pre=" << pre_consol_loss
            << " -> post=" << post_consol_loss << " vs no_consol=" << no_consol_loss << "\n";
}

void test_f02_context_scoped_hypotheses_and_frozen_guard() {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 1;
  cfg.seed = 4601ULL;
  engine::RedQueenAgent ag(cfg);
  math::DeterministicRng rng(4602ULL);

  auto law_a = [](double x) { return 1.4 * x - 0.5; };
  auto law_b = [](double x) { return -1.1 * x + 0.8; };

  // Context A: positive domain x in [1.8, 3.2]
  for (int t = 0; t < 45; ++t) {
    engine::DeliberationInput in;
    const double x = rng.uniform(1.8, 3.2);
    in.observation = make_vec({x, 0.0, 0.0, 0.0});
    in.target = make_vec({law_a(x)});
    in.scalar_probe = x;
    in.has_scalar_probe = true;
    in.enable_plasticity = true;
    in.compute_cost_weight = 0.02;
    in.force_strategy = true;
    in.forced_strategy = engine::CognitiveStrategy::HypothesisRevision;
    ag.deliberate_step(in);
  }
  const std::size_t scope_a_idx = ag.active_hypothesis_scope_index();
  assert(ag.active_hypothesis().kind != engine::HypothesisKind::NeuralPredictive);

  // Verify frozen probe with adversarial wrong target does NOT falsify Law A or mutate hyp_obs_
  for (int t = 0; t < 8; ++t) {
    engine::DeliberationInput adv;
    const double x = 2.4 + 0.05 * t;
    adv.observation = make_vec({x, 0.0, 0.0, 0.0});
    adv.target = make_vec({-50.0});
    adv.scalar_probe = x;
    adv.has_scalar_probe = true;
    adv.enable_plasticity = false;
    const auto r = ag.deliberate_step(adv);
    assert(!r.hypothesis_falsified);
    assert(r.active_hypothesis_kind != engine::HypothesisKind::NeuralPredictive);
  }

  // Context B: separated domain x in [-3.2, -1.8]
  for (int t = 0; t < 45; ++t) {
    engine::DeliberationInput in;
    const double x = rng.uniform(-3.2, -1.8);
    in.observation = make_vec({x, 0.0, 0.0, 0.0});
    in.target = make_vec({law_b(x)});
    in.scalar_probe = x;
    in.has_scalar_probe = true;
    in.enable_plasticity = true;
    in.compute_cost_weight = 0.02;
    in.force_strategy = true;
    in.forced_strategy = engine::CognitiveStrategy::HypothesisRevision;
    ag.deliberate_step(in);
  }
  assert(ag.hypothesis_scope_count() >= 2);
  assert(ag.active_hypothesis_scope_index() != scope_a_idx);

  // Return to Context A with frozen plasticity: FIRST step must recall Law A immediately!
  engine::DeliberationInput ret_a;
  const double probe_x = 2.6;
  ret_a.observation = make_vec({probe_x, 0.0, 0.0, 0.0});
  ret_a.target = make_vec({law_a(probe_x)});
  ret_a.scalar_probe = probe_x;
  ret_a.has_scalar_probe = true;
  ret_a.enable_plasticity = false;
  const auto ret_res = ag.deliberate_step(ret_a);
  const double sq_err = ret_res.scalar_error * ret_res.scalar_error;
  assert(ag.active_hypothesis_scope_index() == scope_a_idx);
  assert(sq_err < 0.05);

  std::cout << "[PASS] F-02 context-scoped hyp_bank_ (scopes=" << ag.hypothesis_scope_count()
            << ", first-step return err=" << std::sqrt(sq_err) << ", frozen probe safe)\n";
}

void test_f12_diagnostic_observer_parity() {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 1;
  cfg.seed = 4701ULL;

  engine::RedQueenAgent ag_detached(cfg);
  engine::RedQueenAgent ag_diag(cfg);

  diag::DiagConfig dcfg;
  dcfg.global_level = diag::DiagLevel::INFO;
  dcfg.max_ring_events = 256;
  dcfg.sink = diag::OutputSink::MemoryRing;
  diag::DiagnosticSession session;
  const auto fp = core::ExperimentFingerprint::capture("regression_f12", "INFO", "", {4701ULL});
  const bool started = session.begin_session(dcfg, fp, 4701ULL);
  assert(started);
  ag_diag.attach_diagnostics(&session);

  math::DeterministicRng rng(4702ULL);
  for (int t = 0; t < 20; ++t) {
    engine::DeliberationInput in;
    in.observation = make_vec({rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0),
                               rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)});
    in.target = make_vec({0.5 * in.observation[0] - 0.3 * in.observation[1]});
    in.enable_plasticity = true;
    const auto r0 = ag_detached.deliberate_step(in);
    const auto r1 = ag_diag.deliberate_step(in);
    assert(r0.output_prediction[0] == r1.output_prediction[0]);
    assert(r0.active_concept_id == r1.active_concept_id);
  }
  ag_diag.detach_diagnostics();
  session.end_session();
  const auto events = session.events_snapshot();
  assert(events.size() >= 20);

  std::cout << "[PASS] F-12 acyclic DiagnosticSession observer parity (events="
            << events.size() << ")\n";
}

}  // namespace

int main() {
  std::cout << "=== RED QUEEN STAGE 2 & 3 REGRESSION TESTS ===\n";
  test_f10_cfc_and_rk4_ltc();
  test_f04_f05_world_model_safety();
  test_f06_m03_dam_clustered_and_dedup();
  test_f01_live_agent_replay_consolidation();
  test_f02_context_scoped_hypotheses_and_frozen_guard();
  test_f12_diagnostic_observer_parity();

  const auto mem = core::MemoryTracker::instance().snapshot();
  assert(mem.tracked_live_bytes == 0);
  std::cout << "=== ALL 6 STAGE 2 & 3 REGRESSION CHECKS PASSED (live_bytes=0) ===\n";
  return 0;
}
