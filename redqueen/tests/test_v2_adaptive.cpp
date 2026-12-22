#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/rng.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/reasoning/math_processor.hpp"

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

}  // namespace

int main() {
  test_adaptive_representation_growth_and_pruning();
  test_true_temporal_credit_and_strategy_discovery();
  test_multivariate_hypothesis_and_macros();
  test_structural_plasticity_and_memory_eviction();
  test_open_ended_operators_and_topology();
  const auto mem = core::MemoryTracker::instance().snapshot();
  assert(mem.tracked_live_bytes == 0);
  std::cout << "[PASS] All v2 adaptive unit tests passed; live_bytes=" << mem.tracked_live_bytes
            << "\n";
  return 0;
}
