#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/mkb/mkb_cognitive_engine.hpp"
#include "redqueen/mkb/mkb_concept_store.hpp"
#include "redqueen/mkb/mkb_rule_discovery.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <malloc.h>
#include <sstream>
#include <string>
#include <vector>

using namespace redqueen;
using namespace redqueen::engine;

namespace {

std::uint64_t double_bits(double x) noexcept {
  std::uint64_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

std::string hex64(std::uint64_t v) {
  std::ostringstream os;
  os << "0x" << std::hex << std::setfill('0') << std::setw(16) << v;
  return os.str();
}

std::uint64_t fnv_mix(std::uint64_t h, std::uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) {
    h ^= (v >> (b * 8)) & 0xFFULL;
    h *= 1099511628211ULL;
  }
  return h;
}

math::Vector make_det_vec(std::size_t n, std::uint64_t seed) {
  math::Vector v(n, 0.0);
  std::uint64_t s = seed ^ 0x9E3779B97F4A7C15ULL;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    const double u = static_cast<double>(static_cast<std::int64_t>(s >> 11) - (1LL << 52)) /
                     static_cast<double>(1LL << 52);
    v[i] = u * 1.37;
  }
  return v;
}

std::uint64_t compute_linalg_digest(std::vector<std::uint64_t>* out_vals = nullptr) {
  std::uint64_t h = 14695981039346656037ULL;
  const std::vector<std::size_t> dims = {3, 4, 15, 64, 257};
  for (std::size_t n : dims) {
    const auto a = make_det_vec(n, 100 + n);
    const auto b = make_det_vec(n, 200 + n);
    const double d = math::dot(a.span(), b.span());
    const double na = math::l2_norm(a.span());
    const double cs = math::cosine_similarity(a.span(), b.span());
    for (double x : {d, na, cs}) {
      const std::uint64_t bits = double_bits(x);
      h = fnv_mix(h, bits);
      if (out_vals) out_vals->push_back(bits);
    }
  }
  return h;
}

std::uint64_t compute_agent_digest(bool enable_mkb, std::size_t steps) {
  RedQueenConfig cfg;
  cfg.seed = 424242;
  cfg.obs_dim = 8;
  cfg.latent_dim = 12;
  cfg.action_dim = 4;
  cfg.target_dim = 4;
  cfg.enable_mkb_cognitive_coupling = enable_mkb;

  RedQueenAgent agent(cfg);
  std::uint64_t h = 14695981039346656037ULL;
  for (std::size_t t = 0; t < steps; ++t) {
    math::Vector obs(cfg.obs_dim, 0.0);
    math::Vector tgt(cfg.target_dim, 0.0);
    for (std::size_t i = 0; i < cfg.obs_dim; ++i) {
      obs[i] = std::sin(0.17 * static_cast<double>(t + 1) + 0.51 * static_cast<double>(i));
    }
    for (std::size_t i = 0; i < cfg.target_dim; ++i) {
      tgt[i] = std::cos(0.13 * static_cast<double>(t + 1) + 0.43 * static_cast<double>(i));
    }
    DeliberationInput inp;
    inp.observation = obs;
    inp.target = tgt;
    inp.enable_plasticity = true;
    auto res = agent.deliberate_step(inp);
    for (std::size_t i = 0; i < res.output_prediction.size(); ++i) {
      h = fnv_mix(h, double_bits(res.output_prediction[i]));
    }
    h = fnv_mix(h, double_bits(res.reasoning_confidence));
    h = fnv_mix(h, static_cast<std::uint64_t>(res.mkb_contradiction_status));
  }
  return h;
}

std::uint64_t compute_discovery_digest() {
  mkb::MkbConceptStore store;
  mkb::MkbRuleDiscoveryEngine eng;
  auto r1 = store.register_relation_type({}).value;
  auto r2 = store.register_relation_type({}).value;
  auto rt = store.register_relation_type({}).value;
  std::uint64_t step = 10;
  for (int i = 0; i < 6; ++i) {
    auto a = store.create_concept(step, 1).value;
    auto b = store.create_concept(step, 1).value;
    auto c = store.create_concept(step, 1).value;
    store.assert_relation(a, r1, b, 0.9, step, 1, mkb::Polarity::Affirmed);
    store.assert_relation(b, r2, c, 0.9, step + 1, 1, mkb::Polarity::Affirmed);
    store.assert_relation(a, rt, c, 0.9, step + 2, 1, mkb::Polarity::Affirmed);
    eng.observe_triple(a, r1, b, mkb::Polarity::Affirmed, step, 1);
    eng.observe_triple(b, r2, c, mkb::Polarity::Affirmed, step + 1, 1);
    eng.observe_triple(a, rt, c, mkb::Polarity::Affirmed, step + 2, 1);
    step += 5;
  }
  auto sum = eng.run_discovery_cycle(store, step + 1, true);
  std::uint64_t h = 14695981039346656037ULL;
  h = fnv_mix(h, static_cast<std::uint64_t>(sum.active_rules_total));
  for (const auto& r : eng.rules()) {
    h = fnv_mix(h, r.rule_id);
    h = fnv_mix(h, double_bits(r.confidence));
    h = fnv_mix(h, double_bits(r.conditional_precision));
    h = fnv_mix(h, double_bits(r.lift_over_base));
  }
  return h;
}

struct MemoryWorkloadResult {
  std::string name;
  std::size_t uord_mid = 0;
  std::size_t uord_end = 0;
  std::int64_t delta_mid_to_end = 0;
};

MemoryWorkloadResult run_mem_workload(const std::string& name, int mode) {
  MemoryWorkloadResult res;
  res.name = name;
  if (mode == 0 || mode == 1) {
    // Short / repeated update workload on MkbConceptStore + Discovery
    mkb::MkbConceptStore store;
    auto aid = store.register_attribute_schema(mkb::AttributeValueKind::Boolean).value;
    auto rtid = store.register_relation_type({}).value;
    auto c0 = store.create_concept(1, 1).value;
    auto c1 = store.create_concept(1, 1).value;
    const int n = (mode == 0) ? 200 : 1200;
    for (int i = 0; i < n; ++i) {
      mkb::AttributeValue v;
      v.kind = mkb::AttributeValueKind::Boolean;
      v.bool_val = (mode == 1) ? ((i % 2) == 0) : true;
      store.assert_attribute(c0, aid, v, (mode == 1 && (i % 3 == 0)) ? mkb::Polarity::Negated : mkb::Polarity::Affirmed, 0.8, static_cast<std::uint64_t>(i + 2));
      store.assert_relation(c0, rtid, c1, 0.8, static_cast<std::uint64_t>(i + 2), 1);
      if (i == n / 2) res.uord_mid = static_cast<std::size_t>(mallinfo2().uordblks);
    }
    res.uord_end = static_cast<std::size_t>(mallinfo2().uordblks);
  } else {
    // Repeated RedQueenAgent deliberation workload (short vs conflict/hyp)
    RedQueenConfig cfg;
    cfg.seed = 999;
    cfg.obs_dim = 8;
    cfg.latent_dim = 12;
    cfg.action_dim = 4;
    cfg.target_dim = 4;
    cfg.enable_mkb_cognitive_coupling = true;
    RedQueenAgent agent(cfg);
    const int n = (mode == 2) ? 600 : 1200;
    for (int t = 0; t < n; ++t) {
      math::Vector obs(cfg.obs_dim, 0.0);
      math::Vector tgt(cfg.target_dim, 0.0);
      for (std::size_t i = 0; i < cfg.obs_dim; ++i) {
        obs[i] = std::sin(0.21 * static_cast<double>(t + 1) + 0.37 * static_cast<double>(i));
      }
      for (std::size_t i = 0; i < cfg.target_dim; ++i) {
        tgt[i] = (mode == 3) ? ((t % 2 == 0) ? 1.0 : -1.0) * std::cos(0.11 * static_cast<double>(t))
                             : std::cos(0.11 * static_cast<double>(t + 1) + 0.29 * static_cast<double>(i));
      }
      DeliberationInput inp;
      inp.observation = obs;
      inp.target = tgt;
      inp.enable_plasticity = true;
      (void)agent.deliberate_step(inp);
      if (t == n / 2) res.uord_mid = static_cast<std::size_t>(mallinfo2().uordblks);
    }
    res.uord_end = static_cast<std::size_t>(mallinfo2().uordblks);
  }
  res.delta_mid_to_end = static_cast<std::int64_t>(res.uord_end) - static_cast<std::int64_t>(res.uord_mid);
  return res;
}

}  // namespace

int main(int argc, char** argv) {
  std::string tag = "avx2";
  if (argc >= 2) tag = argv[1];

  const std::uint64_t linalg_h = compute_linalg_digest();
  const std::uint64_t agent_off_h = compute_agent_digest(false, 200);
  const std::uint64_t agent_on_h = compute_agent_digest(true, 200);
  const std::uint64_t disc_h = compute_discovery_digest();

  std::vector<MemoryWorkloadResult> mws = {
      run_mem_workload("mkb_repeated_update_200", 0),
      run_mem_workload("mkb_conflict_update_1200", 1),
      run_mem_workload("agent_mkb_on_600", 2),
      run_mem_workload("agent_high_hyp_conflict_1200", 3),
  };

  std::filesystem::create_directories("logs/phase1_1_5");
  std::ofstream jf("logs/phase1_1_5/parity_" + tag + ".json");
  jf << "{\n";
  jf << "  \"backend_tag\": \"" << tag << "\",\n";
  jf << "  \"linalg_digest\": \"" << hex64(linalg_h) << "\",\n";
  jf << "  \"agent_mkb_off_digest\": \"" << hex64(agent_off_h) << "\",\n";
  jf << "  \"agent_mkb_on_digest\": \"" << hex64(agent_on_h) << "\",\n";
  jf << "  \"discovery_digest\": \"" << hex64(disc_h) << "\",\n";
  jf << "  \"memory_workloads\": [\n";
  for (std::size_t i = 0; i < mws.size(); ++i) {
    const auto& m = mws[i];
    jf << "    {\"name\": \"" << m.name << "\", \"uord_mid\": " << m.uord_mid
       << ", \"uord_end\": " << m.uord_end << ", \"delta_mid_to_end\": " << m.delta_mid_to_end
       << "}" << (i + 1 < mws.size() ? "," : "") << "\n";
  }
  jf << "  ]\n";
  jf << "}\n";

  std::cout << "[PARITY " << tag << "]"
            << " linalg=" << hex64(linalg_h)
            << " agent_off=" << hex64(agent_off_h)
            << " agent_on=" << hex64(agent_on_h)
            << " disc=" << hex64(disc_h) << "\n";
  for (const auto& m : mws) {
    std::cout << "  mem[" << m.name << "] mid=" << m.uord_mid
              << " end=" << m.uord_end << " delta=" << m.delta_mid_to_end << "\n";
  }
  return 0;
}
