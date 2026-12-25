#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/reasoning/math_processor.hpp"
#include "redqueen/reasoning/mechanism_synthesizer.hpp"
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

void test_computation_graph_fanout_gate_and_submech() {
  using reasoning::CompNode;
  using reasoning::CompOp;
  using reasoning::ComputationGraph;
  using reasoning::SubMechanism;

  // Build a reusable 2-arity SubMechanism: s(u, v) = sin(u * v)
  SubMechanism sm;
  sm.id = 0;
  sm.arity = 2;
  sm.name = "SM_0";
  CompNode u; u.op = CompOp::Input; u.input_idx = 0;
  CompNode v; v.op = CompOp::Input; v.input_idx = 1;
  CompNode uv; uv.op = CompOp::Mul; uv.num_inputs = 2; uv.inputs = {0, 1, -1, -1};
  CompNode suv; suv.op = CompOp::Sin; suv.num_inputs = 1; suv.inputs = {2, -1, -1, -1};
  sm.nodes = {u, v, uv, suv};
  sm.output_nodes = {3};
  sm.output_weights = {1.0};
  sm.bias = 0.0;
  std::vector<SubMechanism> lib = {sm};

  // Build a DAG with fan-out reuse (uv used by BOTH SubMechCall and Sq), a Gate switch, and SubMechCall
  ComputationGraph g;
  g.arity = 2;
  CompNode n0; n0.op = CompOp::Input; n0.input_idx = 0;  // x0
  CompNode n1; n1.op = CompOp::Input; n1.input_idx = 1;  // x1
  CompNode n2; n2.op = CompOp::Mul; n2.num_inputs = 2; n2.inputs = {0, 1, -1, -1};  // x0*x1 (fan-out!)
  CompNode n3; n3.op = CompOp::Sq; n3.num_inputs = 1; n3.inputs = {2, -1, -1, -1};   // (x0*x1)^2
  CompNode n4; n4.op = CompOp::SubMechCall; n4.input_idx = 0; n4.num_inputs = 2; n4.inputs = {0, 1, -1, -1};  // sin(x0*x1)
  CompNode n5; n5.op = CompOp::Gate; n5.num_inputs = 3; n5.inputs = {0, 3, 4, -1};   // gate(x0; (x0*x1)^2, sin(x0*x1))
  n5.param_a = 8.0;
  n5.param_b = 0.0;
  g.nodes = {n0, n1, n2, n3, n4, n5};
  g.output_nodes = {5, 2};
  g.output_weights = {1.0, 0.25};
  g.bias = -0.1;

  assert(g.fanout_reuse_count() >= 1);
  assert(g.gate_count() == 1);
  assert(g.submech_call_count() == 1);
  assert(!g.to_string(&lib).empty());

  const double pos_x[2] = {1.2, 0.5};
  const double neg_x[2] = {-1.2, 0.5};
  const double sig_p = 1.0 / (1.0 + std::exp(-8.0 * (1.2 - 0.0)));
  const double sig_n = 1.0 / (1.0 + std::exp(-8.0 * (-1.2 - 0.0)));
  const double uv_p = 0.6, uv_n = -0.6;
  const double exp_p = -0.1 + 1.0 * (sig_p * uv_p * uv_p + (1.0 - sig_p) * std::sin(uv_p)) + 0.25 * uv_p;
  const double exp_n = -0.1 + 1.0 * (sig_n * uv_n * uv_n + (1.0 - sig_n) * std::sin(uv_n)) + 0.25 * uv_n;
  assert(std::abs(g.eval(pos_x, 2, &lib) - exp_p) < 1e-10);
  assert(std::abs(g.eval(neg_x, 2, &lib) - exp_n) < 1e-10);

  // Finite-difference consistency check on Gate evaluation via dual CV
  std::vector<math::Vector> xs;
  std::vector<double> ys;
  for (int i = -12; i <= 12; ++i) {
    math::Vector v(2, 0.0);
    v[0] = 0.1 * i;
    v[1] = 0.5;
    xs.push_back(v);
    ys.push_back(g.eval_mv(v, &lib));
  }
  double kf = 0.0, sh = 0.0, tr = 0.0;
  reasoning::MechanismSynthesizer::compute_dual_cv(g, xs, ys, &lib, kf, sh, tr);
  assert(std::isfinite(kf) && std::isfinite(sh) && std::isfinite(tr));
  assert(tr < 1e-4 && kf < 1e-3);

  std::cout << "[PASS] ComputationGraph fan-out/gate/submech (fanout=" << g.fanout_reuse_count()
            << ", gates=" << g.gate_count() << ", sm_calls=" << g.submech_call_count()
            << ", tr=" << tr << ", cv=" << kf << ")\n";
}

void test_mechanism_synthesizer_causal_and_snapshot_immutability() {
  reasoning::MechanismSynthesizer synth;
  math::DeterministicRng rng(424242ULL);

  // Conditional regime-switching target: requires Gate + nonlinear composition
  std::vector<math::Vector> xs, xs_ood;
  std::vector<double> ys, ys_ood;
  auto f_true = [](double x0, double x1) {
    const double g = 1.0 / (1.0 + std::exp(-6.0 * x0));
    return g * std::sin(x0 + x1) + (1.0 - g) * (0.6 * x1 * x1 - 0.3 * x0);
  };
  for (int i = 0; i < 64; ++i) {
    math::Vector x(2, 0.0);
    x[0] = rng.uniform(-1.5, 1.5);
    x[1] = rng.uniform(-1.5, 1.5);
    xs.push_back(x);
    ys.push_back(f_true(x[0], x[1]));
  }
  for (int i = 0; i < 32; ++i) {
    math::Vector x(2, 0.0);
    x[0] = rng.uniform(-1.8, 1.8);
    x[1] = rng.uniform(-1.8, 1.8);
    xs_ood.push_back(x);
    ys_ood.push_back(f_true(x[0], x[1]));
  }
  const auto rep = synth.invent_mechanism(xs, ys, 424242ULL, -1.0, true, 16, 44);
  assert(rep.invented);
  assert(std::isfinite(rep.invented_cv_mse) && std::isfinite(rep.invented_shell_mse));
  assert(std::isfinite(rep.random_wiring_cv_mse) && std::isfinite(rep.ablated_cv_mse));
  assert(!synth.records().empty());
  const double rep_cv = rep.invented_cv_mse;
  assert(rep_cv < rep.baseline_cv_mse);

  // Verify MathProcessor sub_mech_snapshot immutability across repeated discoveries
  reasoning::MathProcessor mp;
  const auto h0 = mp.discover_multivariate_law(xs, ys, 9911ULL, 3, 0.05);
  math::Vector probe(2, 0.0);
  probe[0] = 0.85;
  probe[1] = -0.75;
  const double v_before = h0.eval_mv(probe, &mp.macro_library(), &mp.learned_operators());
  for (int round = 0; round < 12; ++round) {
    std::vector<math::Vector> xr;
    std::vector<double> yr;
    for (int i = 0; i < 40; ++i) {
      math::Vector x(2, 0.0);
      x[0] = rng.uniform(-1.6, 1.6);
      x[1] = rng.uniform(-1.6, 1.6);
      xr.push_back(x);
      const double g = 1.0 / (1.0 + std::exp(-5.0 * (x[0] - 0.1 * round)));
      yr.push_back(g * std::cos(x[0] * x[1]) + (1.0 - g) * std::tanh(x[1] - 0.2 * round));
    }
    const auto hr = mp.discover_multivariate_law(xr, yr, 9920ULL + round, 3, 0.05);
    assert(std::isfinite(hr.cv_mse));
  }
  const double v_after = h0.eval_mv(probe, &mp.macro_library(), &mp.learned_operators());
  assert(std::abs(v_before - v_after) < 1e-12);
  std::cout << "[PASS] MechanismSynthesizer causal & snapshot immutability (cv=" << rep_cv
            << " < base=" << rep.baseline_cv_mse << ", rand=" << rep.random_wiring_cv_mse
            << ", abl=" << rep.ablated_cv_mse << ")\n";
}

void test_world_model_rls_nonstationary_drift() {
  simulation::WorldModelConfig cfg;
  cfg.obs_dim = 4;
  cfg.action_dim = 2;
  cfg.det_dim = 16;
  cfg.stoch_dim = 6;
  cfg.seed = 6161ULL;
  simulation::LatentWorldModel wm(cfg);

  math::DeterministicRng rng(6161ULL);
  constexpr double dt = 0.25;
  // Phase 1: Train nominal dynamics (no drift)
  for (int ep = 0; ep < 500; ++ep) {
    double x = rng.uniform(-1.0, 1.0), y = rng.uniform(-1.0, 1.0);
    double vx = rng.uniform(-0.3, 0.3), vy = rng.uniform(-0.3, 0.3);
    math::Vector init_obs(4, 0.0);
    init_obs[0] = x; init_obs[1] = y; init_obs[2] = vx; init_obs[3] = vy;
    std::vector<math::Vector> acts, obs_seq;
    std::vector<double> rews;
    for (int t = 0; t < 10; ++t) {
      const double ax = rng.uniform(-1.5, 1.5), ay = rng.uniform(-1.5, 1.5);
      vx = 0.85 * vx + ax * dt;
      vy = 0.85 * vy + ay * dt;
      x = std::clamp(x + vx * dt, -2.0, 2.0);
      y = std::clamp(y + vy * dt, -2.0, 2.0);
      math::Vector a(2, 0.0); a[0] = ax; a[1] = ay;
      math::Vector o(4, 0.0); o[0] = x; o[1] = y; o[2] = vx; o[3] = vy;
      acts.push_back(a); obs_seq.push_back(o); rews.push_back(-std::sqrt(x * x + y * y));
    }
    const double lr = 0.01 * (1.0 - 0.8 * (static_cast<double>(ep) / 500.0));
    wm.learn_trajectory(init_obs, acts, obs_seq, rews, dt, lr);
  }

  // Phase 2: Evaluate planning under strong non-stationary lateral drift using ONLY observe() (no BPTT)
  auto run_eval = [&](bool use_observe_rls) -> double {
    double x = -0.8, y = -0.8, vx = 0.0, vy = 0.0;
    math::Vector goal(4, 0.0);
    goal[0] = 0.8; goal[1] = 0.8;
    math::Vector init(4, 0.0);
    init[0] = x; init[1] = y;
    wm.observe_initial(init);
    for (int t = 0; t < 24; ++t) {
      const auto plan = wm.plan_cem_toward_goal(goal, 5.0, 5, 40, 8, 3, -1.5, 1.5, dt);
      const double ax = plan.empty() ? 0.0 : plan[0][0];
      const double ay = plan.empty() ? 0.0 : plan[0][1];
      vx = 0.85 * vx + (ax + 0.55) * dt;
      vy = 0.85 * vy + (ay - 0.55) * dt;
      x = std::clamp(x + vx * dt, -2.0, 2.0);
      y = std::clamp(y + vy * dt, -2.0, 2.0);
      math::Vector a(2, 0.0); a[0] = ax; a[1] = ay;
      math::Vector o(4, 0.0); o[0] = x; o[1] = y; o[2] = vx; o[3] = vy;
      if (use_observe_rls) {
        wm.observe(a, o, dt);
      } else {
        wm.observe_initial(o);  // Resets RLS every step (ablation!)
      }
    }
    return std::sqrt((x - 0.8) * (x - 0.8) + (y - 0.8) * (y - 0.8));
  };

  const double d_no_rls = run_eval(false);
  const double d_rls = run_eval(true);
  assert(std::isfinite(d_no_rls) && std::isfinite(d_rls));
  assert(d_rls < 0.85);
  std::cout << "[PASS] WorldModel RLS non-stationary drift (d_rls=" << d_rls
            << ", d_no_rls=" << d_no_rls << ")\n";
}

void test_dynamic_objective_attribution_and_counterfactual() {
  engine::RedQueenConfig rc;
  rc.obs_dim = 4;
  rc.target_dim = 1;
  rc.seed = 551122ULL;
  engine::RedQueenAgent ag(rc);
  math::DeterministicRng rng(551122ULL);

  for (int t = 0; t < 110; ++t) {
    engine::DeliberationInput di;
    di.observation = math::Vector(4, 0.0);
    for (std::size_t d = 0; d < 4; ++d) di.observation[d] = rng.uniform(-1.5, 1.5);
    double y = 0.0;
    if (t < 35) {
      y = 0.8 * di.observation[0] - 0.4 * di.observation[1];
    } else if (t < 75) {
      y = 1.6 * std::sin(di.observation[0] * di.observation[2]);
    } else {
      y = 1.4 * std::tanh(2.0 * di.observation[1]) - 0.9 * di.observation[3] * di.observation[3];
    }
    di.target = math::Vector(1, y);
    di.enable_plasticity = true;
    di.allow_dynamic_objectives = true;
    di.compute_cost_weight = 0.05;
    ag.deliberate_step(di);
  }

  std::size_t resolved_cnt = 0;
  std::size_t cf_valid_cnt = 0;
  bool has_attr_label = false;
  for (const auto& o : ag.dynamic_objectives()) {
    if (o.label.rfind("AttrObj(", 0) == 0) has_attr_label = true;
    if (o.resolved) {
      ++resolved_cnt;
      if (std::isfinite(o.mse_before_window) && std::isfinite(o.mse_after_window)) {
        ++cf_valid_cnt;
      }
    }
  }
  assert(has_attr_label);
  assert(resolved_cnt >= 2);
  assert(cf_valid_cnt == resolved_cnt);
  std::cout << "[PASS] DynamicObjective attribution & counterfactual (total="
            << ag.dynamic_objectives().size() << ", resolved=" << resolved_cnt
            << ", cf_valid=" << cf_valid_cnt << ")\n";
}

void test_submechanism_dedup_and_multihead_tostring() {
  reasoning::MechanismSynthesizer synth;

  // Build multi-head graph: 0.25 + 1.5*sin(x0) + (-0.5)*(x0*x1)
  reasoning::ComputationGraph g0;
  g0.arity = 2;
  g0.bias = 0.25;
  reasoning::CompNode n_x0;
  n_x0.op = reasoning::CompOp::Input;
  n_x0.input_idx = 0;
  reasoning::CompNode n_x1;
  n_x1.op = reasoning::CompOp::Input;
  n_x1.input_idx = 1;
  reasoning::CompNode n_sin;
  n_sin.op = reasoning::CompOp::Sin;
  n_sin.inputs = {{0, -1, -1, -1}};
  n_sin.num_inputs = 1;
  reasoning::CompNode n_mul;
  n_mul.op = reasoning::CompOp::Mul;
  n_mul.inputs = {{0, 1, -1, -1}};
  n_mul.num_inputs = 2;
  g0.nodes = {n_x0, n_x1, n_sin, n_mul};
  g0.output_nodes = {2, 3};
  g0.output_weights = {1.5, -0.5};

  const int id0 = synth.extract_submechanism(g0, 0.01, "unit_g0");
  assert(id0 == 0);
  assert(synth.sub_mechanisms().size() == 1);
  const std::string desc0 = synth.sub_mechanisms()[0].to_string(&synth.sub_mechanisms());
  assert(desc0.find("sin(") != std::string::npos);
  assert(desc0.find('*') != std::string::npos);
  assert(desc0.find("0.25") != std::string::npos);

  // Exact structural duplicate must be rejected even though it would get name "SM1"
  const int id0_dup = synth.extract_submechanism(g0, 0.01, "unit_g0_dup");
  assert(id0_dup == -1);
  assert(synth.sub_mechanisms().size() == 1);

  // Structurally distinct graph must be accepted as id 1
  reasoning::ComputationGraph g1 = g0;
  g1.nodes[2].op = reasoning::CompOp::Cos;
  const int id1 = synth.extract_submechanism(g1, 0.02, "unit_g1");
  assert(id1 == 1);
  assert(synth.sub_mechanisms().size() == 2);

  std::cout << "[PASS] SubMechanism dedup & multi-head to_string (" << desc0 << ")\n";
}

void test_world_model_anchoring_dyn_and_goal_mode() {
  simulation::WorldModelConfig cfg;
  cfg.obs_dim = 5;  // [x, y, vx, vy, mode]
  cfg.action_dim = 2;
  cfg.det_dim = 16;
  cfg.stoch_dim = 8;
  cfg.seed = 202699ULL;
  simulation::LatentWorldModel wm(cfg);

  math::DeterministicRng rng(202699ULL);
  constexpr double dt = 0.1;

  for (int ep = 0; ep < 180; ++ep) {
    math::Vector s(5, 0.0);
    s[0] = rng.uniform(-1.0, 1.0);
    s[1] = rng.uniform(-1.0, 1.0);
    s[4] = (ep % 3 == 0) ? 1.0 : 0.0;
    const math::Vector init_obs = s;

    std::vector<math::Vector> actions;
    std::vector<math::Vector> obs_seq;
    std::vector<double> rew_seq;
    for (int t = 0; t < 12; ++t) {
      math::Vector a(2, 0.0);
      a[0] = rng.uniform(-1.0, 1.0);
      a[1] = rng.uniform(-1.0, 1.0);
      math::Vector next(5, 0.0);
      next[2] = 0.65 * s[2] + 0.35 * a[0];
      next[3] = 0.65 * s[3] + 0.35 * a[1];
      next[0] = std::clamp(s[0] + 0.25 * next[2], -1.6, 1.6);
      next[1] = std::clamp(s[1] + 0.25 * next[3], -1.6, 1.6);
      next[4] = (t == 6 && ep % 4 == 0) ? (1.0 - s[4]) : s[4];
      double r = -std::sqrt(next[0] * next[0] + next[1] * next[1]);
      if (t == 5 && ep < 10) r = -4.5;  // Inject rare hazard sample
      actions.push_back(a);
      obs_seq.push_back(next);
      rew_seq.push_back(r);
      s = next;
    }
    wm.learn_trajectory(init_obs, actions, obs_seq, rew_seq, dt, 0.008);
  }

  assert(wm.is_mode_dimension(4));
  assert(wm.has_hazard_samples());

  math::Vector cur_obs(5, 0.0);
  cur_obs[0] = -0.3;
  cur_obs[1] = -0.2;
  cur_obs[4] = 0.0;
  math::Vector goal_ambig(5, 0.0);
  goal_ambig[0] = 0.4;
  goal_ambig[1] = 0.4;
  goal_ambig[4] = 0.5;
  math::Vector goal_strict = goal_ambig;
  goal_strict[4] = 1.0;
  assert(wm.goal_mode_satisfied(cur_obs, goal_ambig));
  assert(!wm.goal_mode_satisfied(cur_obs, goal_strict));
  cur_obs[4] = 1.0;
  assert(wm.goal_mode_satisfied(cur_obs, goal_strict));

  // Validate t=0 anchoring + open-loop RSSM imagination and dyn_W_-assisted CEM planning
  wm.reset_state();
  math::Vector start_obs(5, 0.0);
  start_obs[0] = -0.2;
  start_obs[1] = 0.1;
  start_obs[4] = 0.0;
  wm.observe_initial(start_obs);
  std::vector<math::Vector> test_actions;
  math::Vector true_s = start_obs;
  for (int t = 0; t < 4; ++t) {
    math::Vector a(2, 0.0);
    a[0] = 0.6;
    a[1] = -0.4;
    test_actions.push_back(a);
    true_s[2] = 0.65 * true_s[2] + 0.35 * a[0];
    true_s[3] = 0.65 * true_s[3] + 0.35 * a[1];
    true_s[0] = std::clamp(true_s[0] + 0.25 * true_s[2], -1.6, 1.6);
    true_s[1] = std::clamp(true_s[1] + 0.25 * true_s[3], -1.6, 1.6);
  }
  const math::Vector img = wm.imagine_observation(test_actions, dt);
  const double rssm_err = std::hypot(img[0] - true_s[0], img[1] - true_s[1]);
  assert(rssm_err < 0.60);

  math::Vector plan_fin;
  math::Vector target_goal(5, 0.0);
  target_goal[0] = 0.3;
  target_goal[1] = -0.1;
  target_goal[4] = 0.5;
  const auto plan = wm.plan_cem_toward_goal(target_goal, 6.0, 6, 48, 8, 4, -1.0, 1.0, dt,
                                            nullptr, &plan_fin, 0.1, false);
  assert(plan.size() == 6);
  const double dyn_plan_err = std::hypot(plan_fin[0] - target_goal[0], plan_fin[1] - target_goal[1]);
  assert(dyn_plan_err < 0.25);

  std::cout << "[PASS] WorldModel anchoring/dyn_W_/goal_mode (rssm_err=" << rssm_err
            << ", dyn_plan_err=" << dyn_plan_err << ")\n";
}

void test_working_memory_salience_and_rep_gating() {
  memory::WorkingMemory wm_low(2, 4, 0.96);
  memory::WorkingMemory wm_high(2, 4, 0.96);
  math::Vector v(4, 1.0);
  wm_low.write_slot(0, v, 1.0, 1.0, 0);
  wm_high.write_slot(0, v, 1.0, 1.0, 0);
  for (int t = 0; t < 20; ++t) {
    wm_low.decay_step(0.005);
    wm_high.decay_step(0.010);
  }
  const double sal_low = wm_low.read_slot(0).salience;
  const double sal_high = wm_high.read_slot(0).salience;
  assert(sal_high > sal_low);

  control::AdaptiveRepConfig rcfg;
  rcfg.raw_dim = 8;
  rcfg.init_dim = 2;
  rcfg.min_dim = 2;
  rcfg.max_dim = 16;
  rcfg.growth_residual_thresh = 0.18;
  rcfg.seed = 202655ULL;
  control::AdaptiveRepresentation rep(rcfg);
  math::DeterministicRng rng(202655ULL);
  for (int t = 0; t < 240; ++t) {
    math::Vector noise(8, 0.0);
    for (std::size_t d = 0; d < 8; ++d) {
      noise[d] = rng.uniform(-1.0, 1.0);
    }
    rep.adapt(noise, 0.0, 0.04);
  }
  assert(rep.active_dim() < rcfg.max_dim);
  std::cout << "[PASS] WorkingMemory salience & AdaptiveRep gating (sal_low=" << sal_low
            << ", sal_high=" << sal_high << ", noise_active_dim=" << rep.active_dim() << "/"
            << rcfg.max_dim << ")\n";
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
  test_computation_graph_fanout_gate_and_submech();
  test_mechanism_synthesizer_causal_and_snapshot_immutability();
  test_world_model_rls_nonstationary_drift();
  test_dynamic_objective_attribution_and_counterfactual();
  test_submechanism_dedup_and_multihead_tostring();
  test_world_model_anchoring_dyn_and_goal_mode();
  test_working_memory_salience_and_rep_gating();
  const auto mem = core::MemoryTracker::instance().snapshot();
  assert(mem.tracked_live_bytes == 0);
  std::cout << "[PASS] All v2 adaptive unit tests passed; tracked_aligned_live_bytes="
            << mem.tracked_live_bytes << " (" << core::MemoryTracker::tracking_scope() << ")\n";
  return 0;
}
