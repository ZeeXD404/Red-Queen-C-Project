#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

using namespace redqueen;

namespace {

void test_adaptive_representation_growth_and_pruning() {
  control::AdaptiveRepConfig cfg;
  cfg.raw_dim = 8;
  cfg.init_dim = 2;
  cfg.min_dim = 2;
  cfg.max_dim = 10;
  cfg.growth_residual_thresh = 0.20;
  cfg.prune_var_thresh = 1e-3;
  cfg.seed = 4242;

  control::AdaptiveRepresentation rep(cfg);
  assert(rep.active_dim() == 2);

  math::DeterministicRng rng(9911);
  // Phase 1: Full-rank 8D structured telemetry should trigger dimension growth beyond 2
  for (int t = 0; t < 90; ++t) {
    math::Vector x(8, 0.0);
    for (std::size_t i = 0; i < 8; ++i) {
      x[i] = std::sin(0.25 * t + 0.7 * static_cast<double>(i)) + rng.normal(0.0, 0.35);
    }
    const auto out = rep.adapt(x, (t % 5 == 0) ? 1.2 : 0.1, 0.06);
    assert(out.latent_rep.size() == cfg.max_dim);
    assert(out.active_dim >= cfg.min_dim && out.active_dim <= cfg.max_dim);
  }
  assert(rep.growth_events() >= 1);
  assert(rep.active_dim() > 2);

  // Verify latent dims beyond active_dim remain cleanly zero-padded
  const math::Vector probe = rep.encode(math::Vector(8, 0.25));
  for (std::size_t k = rep.active_dim(); k < cfg.max_dim; ++k) {
    assert(std::abs(probe[k]) < 1e-12);
  }

  std::cout << "[PASS] AdaptiveRepresentation growth (" << cfg.init_dim << " -> " << rep.active_dim()
            << ", events=" << rep.growth_events() << ")\n";
}

void test_true_temporal_credit_and_strategy_discovery() {
  control::ControllerConfig cfg;
  cfg.state_feature_dim = 4;
  cfg.hidden_dim = 20;
  cfg.continuous_gain_dim = control::kNumCognitiveGains;
  cfg.gamma = 0.90;
  cfg.trace_lambda = 0.75;
  cfg.lr_actor = 0.18;
  cfg.lr_critic = 0.18;
  cfg.seed = 12345;

  control::PbwmController ctrl_temporal(cfg);

  control::ControllerConfig bandit_cfg = cfg;
  bandit_cfg.gamma = 0.0;
  bandit_cfg.trace_lambda = 0.0;
  control::PbwmController ctrl_bandit(bandit_cfg);

  // 2-step delayed-credit Markov Chain:
  // State s0: choosing high gain[0] (>0.55) pays immediate cost -0.15 at t=0,
  // transitions to rewarding state s1 where delayed reward +1.20 arrives at t=1!
  // Choosing low gain[0] (<=0.55) gives immediate reward +0.05 at t=0, transitions to s2 (r=0.0).
  math::Vector s0(4, 0.0);
  s0[0] = 1.0;
  math::Vector s1(4, 0.0);
  s1[1] = 1.0;
  math::Vector s2(4, 0.0);
  s2[2] = 1.0;

  auto train_agent = [&](control::PbwmController& ctrl, bool use_bandit_bug) {
    for (int ep = 0; ep < 180; ++ep) {
      ctrl.reset_traces();
      const double eps = (ep < 120) ? 0.30 : 0.05;
      const auto d0 = ctrl.select_continuous_strategy(s0, eps, static_cast<std::uint64_t>(ep * 2));
      const bool took_setup = (d0.gains[0] > 0.55);
      const double r0 = took_setup ? -0.15 : 0.05;
      const math::Vector& s_next = took_setup ? s1 : s2;

      if (use_bandit_bug) {
        ctrl.learn_temporal_continuous(s0, d0.gains, d0.matched_strategy_id, r0, s0, true, true,
                                       static_cast<std::uint64_t>(ep * 2), nullptr);
      } else {
        ctrl.learn_temporal_continuous(s0, d0.gains, d0.matched_strategy_id, r0, s_next, false, true,
                                       static_cast<std::uint64_t>(ep * 2), nullptr);
      }

      const auto d1 =
          ctrl.select_continuous_strategy(s_next, eps, static_cast<std::uint64_t>(ep * 2 + 1));
      const double r1 = took_setup ? 1.20 : 0.0;
      ctrl.learn_temporal_continuous(s_next, d1.gains, d1.matched_strategy_id, r1, s_next, true, true,
                                     static_cast<std::uint64_t>(ep * 2 + 1), nullptr);
    }
    double sum_g0 = 0.0;
    for (int k = 0; k < 20; ++k) {
      sum_g0 += ctrl.select_continuous_strategy(s0, 0.0, 9999).gains[0];
    }
    return sum_g0 / 20.0;
  };

  const double temporal_g0 = train_agent(ctrl_temporal, false);
  const double bandit_g0 = train_agent(ctrl_bandit, true);
  assert(temporal_g0 > 0.55);
  assert(temporal_g0 > bandit_g0 + 0.15);
  assert(ctrl_temporal.strategy_crystallizations() >= 1);
  assert(ctrl_temporal.strategy_library().size() >= 2);

  std::cout << "[PASS] Temporal TD(lambda) delayed-credit (g0=" << temporal_g0
            << " vs bandit_bug=" << bandit_g0
            << ", crystallizations=" << ctrl_temporal.strategy_crystallizations() << ")\n";
}

void test_multivariate_hypothesis_and_macros() {
  reasoning::MathProcessor mp;
  math::DeterministicRng rng(777);
  std::vector<math::Vector> xs;
  std::vector<double> ys;
  for (int i = 0; i < 64; ++i) {
    math::Vector x(3, 0.0);
    x[0] = rng.uniform(-1.5, 1.5);
    x[1] = rng.uniform(-1.5, 1.5);
    x[2] = rng.uniform(-1.5, 1.5);
    xs.push_back(x);
    ys.push_back(1.3 * std::sin(x[0] * x[1]) + 0.5 * x[2]);
  }

  const auto hyp = mp.discover_multivariate_law(xs, ys, 777, 3, 0.05);
  assert(hyp.mse < 0.08);
  assert(hyp.inadequacy_detected || !hyp.terms.empty());
  assert(!mp.macro_library().empty());

  std::cout << "[PASS] Multivariate MathProcessor (MSE=" << hyp.mse
            << ", macros=" << mp.macro_library().size() << ", law=" << hyp.to_string() << ")\n";
}

void test_structural_plasticity_and_memory_eviction() {
  // 1) e-prop synaptic pruning & homeostatic regulation
  neural::EpropConfig ec;
  ec.input_dim = 4;
  ec.hidden_dim = 16;
  ec.output_dim = 2;
  ec.seed = 313;
  neural::EpropRecurrentNetwork rnn(ec);
  const std::size_t init_syn = rnn.active_rec_synapses();
  math::Vector in(4, 0.5), tgt(2, 0.3), out(2, 0.0);
  for (int t = 0; t < 40; ++t) {
    rnn.step(in, out);
    rnn.learn_after_step(tgt, 0.01, 0.02);
  }
  const auto st = rnn.structural_plasticity_step(0.15, 0.05, 0.02);
  assert(st.active_rec_synapses <= init_syn);
  assert(rnn.total_pruned() >= 1);

  // 2) Predictive Coding neurogenesis under persistent elevated free-energy
  neural::PredictiveCodingConfig pc_cfg;
  pc_cfg.layer_dims = {2, 4, 4};
  pc_cfg.seed = 515;
  neural::PredictiveCodingNetwork pc(pc_cfg);
  const std::size_t h0 = pc.layer_dim(1);
  math::Vector px(4, 1.0), py(2, 2.0);
  for (int t = 0; t < 24; ++t) {
    pc.learn_step(px, py, 0.001);
  }
  const bool grew = pc.structural_reorganize(0.01, 24, 4);
  assert(grew);
  assert(pc.layer_dim(1) == h0 + 4);
  assert(pc.neurogenesis_events() >= 1);

  // 3) DAM store_episodic eviction ID correctness
  memory::DamConfig dc;
  dc.key_dim = 4;
  dc.value_dim = 2;
  dc.max_patterns = 3;
  memory::DenseAssociativeMemory dam(dc);
  for (std::size_t i = 0; i < 5; ++i) {
    const std::size_t id = dam.store_episodic(math::Vector(4, static_cast<double>(i + 1)),
                                              math::Vector(2, static_cast<double>(i)), 1.0, i);
    assert(id == i + 1);
  }

  // 4) Agent concept list exceeds legacy < 64 cap
  engine::RedQueenConfig rc;
  rc.obs_dim = 4;
  rc.target_dim = 2;
  rc.budget.max_concept_prototypes = 128;
  engine::RedQueenAgent ag(rc);
  math::DeterministicRng rng(9090);
  for (int i = 0; i < 80; ++i) {
    engine::DeliberationInput di;
    di.observation = math::Vector(4, 0.0);
    for (std::size_t d = 0; d < 4; ++d) di.observation[d] = rng.normal(0.0, 2.0);
    di.allow_concept_minting = true;
    di.concept_resonance_threshold = 0.99;
    di.enable_plasticity = false;
    ag.deliberate_step(di);
  }
  assert(ag.discovered_concepts().size() > 64);

  std::cout << "[PASS] Structural plasticity (rec_syn=" << st.active_rec_synapses << "/" << init_syn
            << ", pc_hid=" << h0 << "->" << pc.layer_dim(1)
            << ", concepts=" << ag.discovered_concepts().size() << ")\n";
}

void test_open_ended_operators_and_topology() {
  // 1) AdaptiveRepresentation dynamic input channel expansion
  control::AdaptiveRepConfig rcfg;
  rcfg.raw_dim = 6;
  rcfg.init_dim = 3;
  rcfg.max_dim = 10;
  control::AdaptiveRepresentation rep(rcfg);
  const auto o1 = rep.adapt(math::Vector(6, 0.5), 0.2, 0.05);
  assert(o1.latent_rep.size() == 10);
  rep.expand_input_channel(4);
  assert(rep.raw_dim() == 10);
  assert(rep.input_expansion_events() == 1);
  const auto o2 = rep.adapt(math::Vector(10, 0.3), 0.1, 0.05);
  assert(o2.latent_rep.size() == 10);

  // 2) DynamicCognitiveGraph operator spawning, plasticity & pruning
  control::DynamicTopologyConfig tcfg;
  tcfg.num_hubs = 6;
  tcfg.init_operators = 2;
  tcfg.max_operators = 8;
  tcfg.min_operators = 1;
  control::DynamicCognitiveGraph graph(tcfg);
  assert(graph.operator_count() == 2);
  math::Vector hubs(6, 0.4);
  const auto mod0 = graph.forward(hubs);
  assert(mod0.size() == 6);
  assert(graph.spawn_operator(hubs, "plateau_test"));
  assert(graph.operator_count() == 3);
  assert(graph.spawn_events() == 1);
  graph.adapt(hubs, 0.8, 0.5, 0.05);
  const auto mod1 = graph.forward(hubs);
  assert(mod1.size() == 6);
  assert(graph.active_edge_count() > 0);

  // 3) MathProcessor data-learned continuous operator primitive synthesis
  reasoning::MathProcessor mp;
  std::vector<double> us, res;
  for (int i = 0; i < 40; ++i) {
    const double u = -2.0 + 4.0 * static_cast<double>(i) / 39.0;
    us.push_back(u);
    res.push_back(0.9 * std::tanh(2.5 * u - 0.7) - 0.6 * std::tanh(3.0 * u + 1.1));
  }
  const int op_idx = mp.synthesize_learned_operator(us, res, 7777ULL, 5, 8);
  assert(op_idx >= 0);
  assert(!mp.learned_operators().empty());
  const double sample_err =
      std::abs(mp.learned_operators()[static_cast<std::size_t>(op_idx)].eval(us[10]) - res[10]);
  assert(sample_err < 0.35);

  // 4) RedQueenAgent dynamic channel expansion + objective formulation
  engine::RedQueenConfig rc;
  rc.obs_dim = 4;
  rc.target_dim = 2;
  rc.seed = 3344;
  engine::RedQueenAgent ag(rc);
  const std::size_t orig_raw = ag.representation().raw_dim();
  assert(orig_raw == 2 * 4 + 2 + 10);
  ag.expand_representation_channels(2);
  assert(ag.representation().raw_dim() == orig_raw + 2);
  for (int t = 0; t < 25; ++t) {
    engine::DeliberationInput di;
    di.observation = math::Vector(4, std::sin(0.3 * t));
    di.target = math::Vector(2, std::cos(0.3 * t));
    const auto dr = ag.deliberate_step(di);
    assert(dr.topology_operators >= 1);
    assert(dr.topology_edges >= 1);
  }

  std::cout << "[PASS] Open-ended operators & topology (raw_dim=" << orig_raw << "->"
            << ag.representation().raw_dim() << ", graph_ops=" << graph.operator_count()
            << ", learned_op_err=" << sample_err << ")\n";
}

void test_causal_vs_iid_td_separation() {
  control::ControllerConfig cfg;
  cfg.state_feature_dim = 4;
  cfg.hidden_dim = 16;
  cfg.continuous_gain_dim = control::kNumCognitiveGains;
  cfg.gamma = 0.90;
  cfg.trace_lambda = 0.75;
  cfg.lr_actor = 0.16;
  cfg.lr_critic = 0.16;
  cfg.seed = 24680;

  control::PbwmController ctrl_causal(cfg);
  control::PbwmController ctrl_iid(cfg);

  math::Vector s0(4, 0.0), s1(4, 0.0), s2(4, 0.0);
  s0[0] = 1.0;
  s1[1] = 1.0;
  s2[2] = 1.0;
  const math::Vector states[3] = {s0, s1, s2};

  // Causal chain: high gain[0] pays immediate -0.10 to reach s1 (+1.0 delayed reward).
  for (int ep = 0; ep < 160; ++ep) {
    ctrl_causal.reset_traces();
    const double eps = (ep < 100) ? 0.30 : 0.05;
    const auto d0 = ctrl_causal.select_continuous_strategy(s0, eps, static_cast<std::uint64_t>(ep * 2));
    const bool take_high = (d0.gains[0] > 0.50);
    const math::Vector& s_next = take_high ? s1 : s2;
    ctrl_causal.learn_temporal_continuous(s0, d0.gains, d0.matched_strategy_id,
                                          take_high ? -0.10 : 0.04, s_next, false, true,
                                          static_cast<std::uint64_t>(ep * 2), nullptr);
    const auto d1 =
        ctrl_causal.select_continuous_strategy(s_next, eps, static_cast<std::uint64_t>(ep * 2 + 1));
    ctrl_causal.learn_temporal_continuous(s_next, d1.gains, d1.matched_strategy_id,
                                          take_high ? 1.0 : 0.0, s_next, true, true,
                                          static_cast<std::uint64_t>(ep * 2 + 1), nullptr);
  }

  // Scrambled i.i.d. transitions: future state is unpredictable from (s, g); only immediate reward is real.
  math::DeterministicRng rng(13579);
  for (int t = 0; t < 240; ++t) {
    ctrl_iid.reset_traces();
    const auto& s_cur = states[static_cast<std::size_t>(rng.next_u64() % 3)];
    const auto& s_nxt = states[static_cast<std::size_t>(rng.next_u64() % 3)];
    const auto d = ctrl_iid.select_continuous_strategy(s_cur, (t < 150) ? 0.30 : 0.05,
                                                       static_cast<std::uint64_t>(t));
    const double r = (d.gains[0] < 0.50) ? (0.35 + rng.normal(0.0, 0.05))
                                         : (-0.25 + rng.normal(0.0, 0.05));
    ctrl_iid.learn_temporal_continuous(s_cur, d.gains, d.matched_strategy_id, r, s_nxt, false, true,
                                       static_cast<std::uint64_t>(t), nullptr);
  }

  double causal_g0 = 0.0, iid_g0 = 0.0;
  for (int k = 0; k < 20; ++k) {
    causal_g0 += ctrl_causal.select_continuous_strategy(s0, 0.0, 9999).gains[0];
    iid_g0 += ctrl_iid.select_continuous_strategy(s0, 0.0, 9999).gains[0];
  }
  causal_g0 /= 20.0;
  iid_g0 /= 20.0;
  assert(causal_g0 > 0.55);
  assert(iid_g0 < 0.45);
  std::cout << "[PASS] Causal vs i.i.d. TD separation (causal_g0=" << causal_g0
            << ", iid_g0=" << iid_g0 << ")\n";
}

void test_cv_inadequacy_and_index_immutability() {
  reasoning::MathProcessor mp;
  math::DeterministicRng rng(8881);

  std::vector<math::Vector> xs0;
  std::vector<double> ys0;
  for (int i = 0; i < 48; ++i) {
    math::Vector x(2, 0.0);
    x[0] = rng.uniform(-1.5, 1.5);
    x[1] = rng.uniform(-1.5, 1.5);
    xs0.push_back(x);
    ys0.push_back(1.2 * std::sin(x[0] * x[1]) + 0.4 * std::cos(x[1]));
  }
  const auto hyp0 = mp.discover_multivariate_law(xs0, ys0, 1001, 2, 0.05);
  assert(std::isfinite(hyp0.cv_mse) && hyp0.cv_mse >= 0.0);
  assert(std::isfinite(hyp0.residual_structure_score) && hyp0.residual_structure_score >= 0.0);
  assert(hyp0.inadequacy_detected || !hyp0.terms.empty());

  const std::string macro0_before = mp.macro_library().empty() ? "" : mp.macro_library()[0].to_string();
  math::Vector probe(2, 0.0);
  probe[0] = 0.7;
  probe[1] = -0.9;
  const double eval_before = hyp0.eval_mv(probe, &mp.macro_library(), &mp.learned_operators());

  // Repeatedly push new laws past macro/operator library capacities to verify indices never shift.
  for (int round = 0; round < 16; ++round) {
    std::vector<math::Vector> xr;
    std::vector<double> yr;
    const double f = 0.8 + 0.17 * static_cast<double>(round);
    for (int i = 0; i < 36; ++i) {
      math::Vector x(2, 0.0);
      x[0] = rng.uniform(-1.4, 1.4);
      x[1] = rng.uniform(-1.4, 1.4);
      xr.push_back(x);
      yr.push_back(std::sin(f * x[0]) + 0.6 * std::tanh(x[0] * x[1] * 1.5 - 0.3 * round));
    }
    const auto hr = mp.discover_multivariate_law(xr, yr, 2000 + static_cast<std::uint64_t>(round), 3, 0.05);
    assert(std::isfinite(hr.cv_mse));
  }

  const std::string macro0_after = mp.macro_library().empty() ? "" : mp.macro_library()[0].to_string();
  const double eval_after = hyp0.eval_mv(probe, &mp.macro_library(), &mp.learned_operators());
  assert(macro0_before == macro0_after);
  assert(std::abs(eval_before - eval_after) < 1e-12);
  std::cout << "[PASS] CV inadequacy & macro/op index immutability (cv_mse=" << hyp0.cv_mse
            << ", macros=" << mp.macro_library().size()
            << ", ops=" << mp.learned_operators().size() << ")\n";
}

void test_episodic_graph_mode_switch_and_detour() {
  simulation::WorldModelConfig cfg;
  cfg.obs_dim = 3;  // [x, y, binary_mode] — generic discontinuous transition benchmark
  cfg.action_dim = 2;
  cfg.seed = 5150;
  simulation::LatentWorldModel wm(cfg);

  auto mk = [](double x, double y, double m) {
    math::Vector v(3, 0.0);
    v[0] = x;
    v[1] = y;
    v[2] = m;
    return v;
  };
  math::Vector a(2, 0.0);
  // Safe detour route in mode 0 through (-1.0, 0.8) -> mode flip at (-1.0, 1.2) -> goal (1.5, 1.0, mode=1)
  std::vector<math::Vector> path0 = {
      mk(0.0, 0.0, 0.0),   mk(-0.3, 0.3, 0.0),  mk(-0.6, 0.6, 0.0),
      mk(-0.9, 0.9, 0.0),  mk(-1.0, 1.2, 0.0),  mk(-1.0, 1.2, 1.0),
      mk(-0.5, 1.1, 1.0),  mk(0.0, 1.0, 1.0),   mk(0.5, 1.0, 1.0),
      mk(1.0, 1.0, 1.0),   mk(1.5, 1.0, 1.0),
  };
  for (int rep = 0; rep < 3; ++rep) {
    for (std::size_t i = 0; i + 1 < path0.size(); ++i) {
      wm.record_transition(path0[i], a, path0[i + 1], -0.1);
    }
    // Add direct high-penalty barrier region between start (0,0) and (1.0, 0.5) in mode 0
    for (int k = 0; k < 4; ++k) {
      wm.record_transition(mk(0.2 + 0.1 * k, 0.2, 0.0), a, mk(0.5 + 0.1 * k, 0.4, 0.0), -12.0);
    }
    // Add stationary steps so dimension 2 exhibits >85% zero-step fraction + rare jump
    for (int s = 0; s < 12; ++s) {
      wm.record_transition(mk(0.0, 0.0, 0.0), a, mk(0.0 + 0.02 * s, 0.0, 0.0), -0.1);
    }
  }

  assert(!wm.is_mode_dimension(0));
  assert(!wm.is_mode_dimension(1));
  assert(wm.is_mode_dimension(2));
  assert(wm.has_mode_transition_between(mk(0.0, 0.0, 0.0), mk(1.5, 1.0, 1.0)));

  const double risk_blocked = wm.estimate_segment_risk(mk(0.0, 0.0, 0.0), mk(1.0, 0.5, 0.0), 9);
  const double risk_clear = wm.estimate_segment_risk(mk(-1.0, 1.2, 1.0), mk(1.5, 1.0, 1.0), 9);
  assert(risk_blocked > risk_clear);

  const auto gp = wm.plan_graph_waypoints(mk(0.0, 0.0, 0.0), mk(1.5, 1.0, 1.0));
  assert(gp.found);
  assert(gp.contains_mode_switch);
  assert(!gp.waypoints.empty());

  std::cout << "[PASS] Episodic graph planner (nodes=" << wm.graph_node_count()
            << ", edges=" << wm.graph_edge_count()
            << ", risk_blocked=" << risk_blocked << " > clear=" << risk_clear
            << ", wps=" << gp.waypoints.size() << ")\n";
}

void test_autonomous_runtime_channel_expansion() {
  engine::RedQueenConfig rc;
  rc.obs_dim = 4;
  rc.target_dim = 1;
  rc.meta_init_rep_dim = 3;
  rc.meta_max_rep_dim = 6;
  rc.seed = 6061;
  engine::RedQueenAgent ag(rc);
  const std::size_t base_raw = ag.representation().raw_dim();
  assert(base_raw == 10 + 2 * 4 + 1);

  math::DeterministicRng rng(6061);
  // Drive discontinuous quadrant-XOR signal so symbolic/neural error stays > 0.08,
  // latent capacity saturates, and autonomous residual-correlation channel discovery
  // invokes expand_input_channel() on pair (0, 1).
  for (int t = 0; t < 260; ++t) {
    engine::DeliberationInput di;
    di.observation = math::Vector(4, 0.0);
    for (std::size_t d = 0; d < 4; ++d) di.observation[d] = rng.uniform(-2.0, 2.0);
    const double y = (di.observation[0] * di.observation[1] >= 0.0) ? 2.5 : -2.5;
    di.target = math::Vector(1, y);
    di.allow_adaptive_rep = true;
    di.enable_plasticity = true;
    di.compute_cost_weight = 0.05;
    ag.deliberate_step(di);
  }
  assert(ag.representation().raw_dim() > base_raw);
  assert(ag.representation().input_expansion_events() >= 1);
  std::cout << "[PASS] Autonomous runtime channel expansion (raw_dim=" << base_raw << "->"
            << ag.representation().raw_dim()
            << ", expansions=" << ag.representation().input_expansion_events()
            << ", active_rep=" << ag.representation().active_dim() << ")\n";
}

void test_point_risk_and_reward_calibration() {
  simulation::WorldModelConfig cfg;
  cfg.obs_dim = 4;  // [x, y, vx, vy]
  cfg.action_dim = 2;
  cfg.seed = 7711;
  simulation::LatentWorldModel wm(cfg);

  auto mk = [](double x, double y, double vx, double vy) {
    math::Vector v(4, 0.0);
    v[0] = x; v[1] = y; v[2] = vx; v[3] = vy;
    return v;
  };
  math::Vector a(2, 0.0);
  // Record normal transitions and localized hazard transitions
  for (int i = 0; i < 12; ++i) {
    const double t = 0.1 * i;
    wm.record_transition(mk(-1.0 + t, -1.0, 0.2, 0.0), a, mk(-0.9 + t, -1.0, 0.2, 0.0), -0.5);
  }
  wm.record_transition(mk(0.0, 0.0, 0.0, 0.0), a, mk(0.0, 0.0, 0.0, 0.0), -10.0);
  assert(wm.has_hazard_samples());
  const double r_haz = wm.estimate_point_risk(mk(0.0, 0.0, 0.0, 0.0));
  const double r_far = wm.estimate_point_risk(mk(-2.0, -2.0, 0.0, 0.0));
  assert(r_haz > r_far);
  assert(std::isfinite(wm.reward_model_mse()));
  std::cout << "[PASS] Point risk & reward calibration (r_haz=" << r_haz << " > r_far=" << r_far
            << ", ema_rew_mse=" << wm.reward_model_mse() << ")\n";
}

void test_multifamily_radial_operator_and_lifecycle() {
  reasoning::MathProcessor mp;
  math::DeterministicRng rng(9001);
  std::vector<math::Vector> xs, xs_ood;
  std::vector<double> ys, ys_ood;
  for (int i = 0; i < 72; ++i) {
    math::Vector x(3, 0.0);
    x[0] = rng.uniform(-1.5, 1.5);
    x[1] = rng.uniform(-1.5, 1.5);
    x[2] = rng.uniform(-1.5, 1.5);
    xs.push_back(x);
    ys.push_back(0.6 * x[0] + 1.8 * std::exp(-2.5 * (x[2] - 0.4) * (x[2] - 0.4)));
  }
  for (int i = 0; i < 40; ++i) {
    math::Vector x(3, 0.0);
    x[0] = rng.uniform(-1.8, 1.8);
    x[1] = rng.uniform(-1.8, 1.8);
    x[2] = rng.uniform(-1.8, 1.8);
    xs_ood.push_back(x);
    ys_ood.push_back(0.6 * x[0] + 1.8 * std::exp(-2.5 * (x[2] - 0.4) * (x[2] - 0.4)));
  }
  const auto hyp = mp.discover_multivariate_law(xs, ys, 9001, 3, 0.05);
  double ood_mse = 0.0;
  for (std::size_t i = 0; i < xs_ood.size(); ++i) {
    const double p = hyp.eval_mv(xs_ood[i], &mp.macro_library(), &mp.learned_operators());
    ood_mse += (p - ys_ood[i]) * (p - ys_ood[i]);
  }
  ood_mse /= static_cast<double>(xs_ood.size());
  assert(ood_mse < 0.25);
  assert(!mp.discovery_records().empty());
  bool has_provenance = false;
  for (const auto& rec : mp.discovery_records()) {
    if (rec.accepted && !rec.construction_history.empty() && rec.complexity_cost > 0) {
      has_provenance = true;
      break;
    }
  }
  assert(has_provenance);
  std::cout << "[PASS] Multi-family radial operator & lifecycle (ood_mse=" << ood_mse
            << ", lops=" << mp.learned_operators().size()
            << ", recs=" << mp.discovery_records().size() << ")\n";
}

void test_dynamic_control_channel_and_hub_expansion() {
  control::ControllerConfig ccfg;
  ccfg.state_feature_dim = 6;
  ccfg.hidden_dim = 12;
  ccfg.continuous_gain_dim = control::kNumCognitiveGains;
  ccfg.seed = 31415;
  control::PbwmController ctrl(ccfg);
  assert(ctrl.channel_dim() == 6);

  const int c6 = ctrl.expand_control_channel("DYN_CH_6", "stagnation_test", -0.2, 0.5);
  const int c7 = ctrl.expand_control_channel("DYN_CH_7", "residual_test", -0.1, 0.45);
  assert(c6 == 6 && c7 == 7);
  assert(ctrl.channel_dim() == 8);
  assert(ctrl.expanded_channel_count() == 2);

  math::Vector s0(6, 0.2), s1(6, -0.1);
  const auto dec = ctrl.select_continuous_strategy(s0, 0.1, 1);
  assert(dec.gains.size() == 8);
  for (double g : dec.gains.span()) assert(g >= 0.0 && g <= 1.0 && std::isfinite(g));

  // Verify padding safety if an older 6-element gain vector arrives after expansion
  math::Vector old_g(6, 0.5);
  const double td = ctrl.learn_temporal_continuous(s0, old_g, dec.matched_strategy_id, 0.3, s1, false,
                                                   true, 2, nullptr);
  assert(std::isfinite(td));
  ctrl.record_channel_utility(7, -0.2, 0.6);
  assert(ctrl.prune_control_channel(7));
  assert(ctrl.channel_dim() == 7);
  assert(ctrl.channel_prunes() == 1);

  control::DynamicTopologyConfig tcfg;
  tcfg.num_hubs = 6;
  tcfg.seed = 31416;
  control::DynamicCognitiveGraph graph(tcfg);
  assert(graph.expand_hub("channel_6_coupled"));
  assert(graph.hub_count() == 7);
  const auto mod = graph.forward(math::Vector(7, 0.3));
  assert(mod.size() == 7);
  for (double v : mod.span()) assert(std::isfinite(v));
  assert(graph.prune_last_expanded_hub());
  assert(graph.hub_count() == 6);

  std::cout << "[PASS] Dynamic control channel & hub expansion (channels=6->8->7, hubs=6->7->6)\n";
}

void test_composable_dynamic_objectives() {
  engine::RedQueenConfig rc;
  rc.obs_dim = 4;
  rc.target_dim = 1;
  rc.seed = 27182;
  engine::RedQueenAgent ag(rc);
  math::DeterministicRng rng(27182);
  for (int t = 0; t < 80; ++t) {
    engine::DeliberationInput di;
    di.observation = math::Vector(4, 0.0);
    for (std::size_t d = 0; d < 4; ++d) di.observation[d] = rng.uniform(-1.5, 1.5);
    const double y = (t < 40) ? std::sin(di.observation[0])
                              : (1.5 * std::cos(di.observation[1] * di.observation[2]));
    di.target = math::Vector(1, y);
    di.enable_plasticity = true;
    di.allow_dynamic_objectives = true;
    di.allow_dynamic_channels = true;
    di.compute_cost_weight = 0.05;
    ag.deliberate_step(di);
  }
  assert(!ag.dynamic_objectives().empty());
  std::size_t impacted = 0;
  for (const auto& o : ag.dynamic_objectives()) {
    const double wsum = o.w_residual + o.w_info_gain + o.w_causal_unc + o.w_stagnation +
                        o.w_rep_failure + o.w_contradiction;
    if (wsum > 0.0 && o.action_impact_count > 0) ++impacted;
  }
  assert(impacted >= 1);
  std::cout << "[PASS] Composable dynamic objectives (objs=" << ag.dynamic_objectives().size()
            << ", impacted=" << impacted
            << ", channels=" << ag.controller().channel_dim() << ")\n";
}

}  // namespace

int main() {
  test_adaptive_representation_growth_and_pruning();
  test_true_temporal_credit_and_strategy_discovery();
  test_multivariate_hypothesis_and_macros();
  test_structural_plasticity_and_memory_eviction();
  test_open_ended_operators_and_topology();
  test_causal_vs_iid_td_separation();
  test_cv_inadequacy_and_index_immutability();
  test_episodic_graph_mode_switch_and_detour();
  test_autonomous_runtime_channel_expansion();
  test_point_risk_and_reward_calibration();
  test_multifamily_radial_operator_and_lifecycle();
  test_dynamic_control_channel_and_hub_expansion();
  test_composable_dynamic_objectives();
  const auto mem = core::MemoryTracker::instance().snapshot();
  assert(mem.tracked_live_bytes == 0);
  std::cout << "[PASS] All v2 adaptive unit tests passed; live_bytes=" << mem.tracked_live_bytes
            << "\n";
  return 0;
}
