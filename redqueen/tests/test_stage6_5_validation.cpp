#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace redqueen;

namespace {

int g_pass = 0;
int g_fail = 0;
std::vector<std::string> g_records;

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

void check(bool cond, const std::string& id, const std::string& detail = "") {
  if (cond) {
    ++g_pass;
    std::cout << "[PASS] " << id << (detail.empty() ? "" : " — " + detail) << "\n";
  } else {
    ++g_fail;
    std::cout << "[FAIL] " << id << (detail.empty() ? "" : " — " + detail) << "\n";
  }
  g_records.push_back("{\"id\":\"" + json_escape(id) + "\",\"status\":\"" +
                      (cond ? "PASS" : "FAIL") + "\",\"detail\":\"" + json_escape(detail) + "\"}");
}

math::Vector mk_vec(std::initializer_list<double> xs) {
  math::Vector v(xs.size());
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

double vec_l2_diff(const math::Vector& a, const math::Vector& b) {
  if (a.size() != b.size()) return std::numeric_limits<double>::infinity();
  double s = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    s += d * d;
  }
  return std::sqrt(s);
}

engine::RedQueenAgent make_agent(std::uint64_t seed) {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.action_dim = 2;
  cfg.seed = seed;
  return engine::RedQueenAgent(cfg);
}

struct WmSnapshot {
  std::vector<std::uint64_t> ts;
  std::vector<math::Vector> content;
};

WmSnapshot snap_wm(const memory::WorkingMemory& wm) {
  WmSnapshot s;
  for (std::size_t i = 0; i < wm.capacity(); ++i) {
    const auto& sl = wm.read_slot(i);
    s.ts.push_back(sl.last_updated_step);
    s.content.push_back(sl.content);
  }
  return s;
}

bool wm_content_identical(const WmSnapshot& a, const WmSnapshot& b) {
  if (a.ts.size() != b.ts.size() || a.content.size() != b.content.size()) return false;
  for (std::size_t i = 0; i < a.content.size(); ++i) {
    if (a.content[i].size() != b.content[i].size()) return false;
    if (vec_l2_diff(a.content[i], b.content[i]) > 1e-12) return false;
  }
  return true;
}

reasoning::StructureGraph make_chain3(const std::string& id, const std::string& dom,
                                      bool permute_roles) {
  reasoning::StructureGraph g;
  g.schema_id = id;
  g.domain_id = dom;
  g.provenance = "experienced";
  const std::vector<std::string> roles = permute_roles
                                             ? std::vector<std::string>{"r_d", "r_b", "r_a", "r_c"}
                                             : std::vector<std::string>{"r_a", "r_b", "r_c", "r_d"};
  g.nodes.resize(4);
  for (std::size_t i = 0; i < 4; ++i) {
    g.nodes[i].name = dom + "_n" + std::to_string(i);
    g.nodes[i].role = roles[i];
    g.nodes[i].semantic_type = (i == 3) ? "goal" : "state";
    g.nodes[i].is_goal_role = (i == 3);
  }
  if (!permute_roles) {
    g.edges.push_back({0, 1, "enables", 1.0, 1.0, true, "", ""});
    g.edges.push_back({1, 2, "enables", 1.0, 1.0, true, "", ""});
    g.edges.push_back({2, 3, "achieves", 1.0, 1.0, true, "", ""});
    g.transform_delta = mk_vec({0.10, 0.20, 0.30, 0.80});
    g.subgoal_rel_delta = mk_vec({0.00, 0.35, 0.55, 0.10});
  } else {
    g.nodes[0].is_goal_role = true;
    g.nodes[0].semantic_type = "goal";
    g.nodes[3].is_goal_role = false;
    g.nodes[3].semantic_type = "state";
    g.edges.push_back({2, 1, "enables", 1.0, 1.0, true, "", ""});
    g.edges.push_back({1, 3, "enables", 1.0, 1.0, true, "", ""});
    g.edges.push_back({3, 0, "achieves", 1.0, 1.0, true, "", ""});
    g.transform_delta = mk_vec({0.80, 0.20, 0.10, 0.30});
    g.subgoal_rel_delta = mk_vec({0.10, 0.35, 0.00, 0.55});
  }
  g.coordinate_roles = roles;
  return g;
}

reasoning::StructureGraph make_unmappable_hub(const std::string& id, const std::string& dom) {
  reasoning::StructureGraph g;
  g.schema_id = id;
  g.domain_id = dom;
  g.provenance = "observed";
  g.nodes.resize(7);
  for (std::size_t i = 0; i < 7; ++i) {
    g.nodes[i].name = dom + "_h" + std::to_string(i);
    g.nodes[i].role = "hub_role_" + std::to_string(i);
    g.nodes[i].semantic_type = (i == 6) ? "goal" : "obstacle";
    g.nodes[i].is_hazard_role = (i == 1 || i == 2 || i == 3);
    g.nodes[i].is_goal_role = (i == 6);
  }
  g.edges.push_back({0, 1, "blocks", 1.0, -1.0, true, "", ""});
  g.edges.push_back({1, 2, "blocks", 1.0, -1.0, true, "", ""});
  g.edges.push_back({2, 3, "blocks", 1.0, -1.0, true, "", ""});
  g.edges.push_back({0, 4, "routes_to", 1.0, 1.0, true, "", ""});
  g.edges.push_back({4, 5, "routes_to", 1.0, 1.0, true, "", ""});
  g.edges.push_back({5, 6, "achieves", 1.0, 1.0, true, "", ""});
  g.edges.push_back({3, 6, "inhibits", 1.0, -1.0, true, "", ""});
  g.edges.push_back({2, 5, "inhibits", 1.0, -1.0, true, "", ""});
  g.transform_delta = math::Vector(7, 0.25);
  g.subgoal_rel_delta = math::Vector(7, 0.15);
  return g;
}

struct StrictStrategySwitchTracker {
  bool initialized = false;
  engine::CognitiveStrategy prev_strat = engine::CognitiveStrategy::PredictiveInference;
  std::size_t prev_id = 0;
  math::Vector prev_gains;
  math::Vector prev_act;
  std::size_t chosen_strategy_switches = 0;
  std::size_t matched_strategy_id_switches = 0;
  std::size_t gain_profile_shifts = 0;
  std::size_t planned_action_changes = 0;

  void observe(engine::CognitiveStrategy s, std::size_t sid, const math::Vector& gains,
               const math::Vector& act) {
    if (!initialized) {
      prev_strat = s;
      prev_id = sid;
      prev_gains = gains;
      prev_act = act;
      initialized = true;
      return;
    }
    if (s != prev_strat) ++chosen_strategy_switches;
    if (sid != prev_id) ++matched_strategy_id_switches;
    if (!gains.empty() && gains.size() == prev_gains.size() &&
        vec_l2_diff(gains, prev_gains) > 0.08) {
      ++gain_profile_shifts;
    }
    if (!act.empty() && act.size() == prev_act.size() && vec_l2_diff(act, prev_act) > 0.08) {
      ++planned_action_changes;
    }
    prev_strat = s;
    prev_id = sid;
    prev_gains = gains;
    prev_act = act;
  }
};

}  // namespace

int main(int argc, char** argv) {
  std::string out_dir = (argc > 1 && argv[1] && argv[1][0] != '\0')
                            ? argv[1]
                            : (std::filesystem::exists("redqueen/logs")
                                   ? "redqueen/logs/stage6_5"
                                   : "logs/stage6_5");
  std::filesystem::create_directories(out_dir);

  // T1: Exact DAM write isolation (allow_dam_write=false while retrieval stays ON)
  {
    auto ag = make_agent(650101ULL);
    const auto k0 = mk_vec({0.5, -0.3, 0.2, 0.4});
    const auto v0 = mk_vec({0.8, -0.6, 0.5, 0.1});
    ag.ltm().hippocampus_mut().store_episodic_with_meta(k0, v0, 0.9, 1, 0.95, "seed_rec");
    const std::size_t n_before = ag.ltm().hippocampus().episodic_count();
    const std::size_t ver_before = ag.ltm().hippocampus().total_version_count();

    bool retrieved_once = false;
    // Supervised step with DAM writes disabled
    {
      engine::DeliberationInput inp;
      inp.observation = mk_vec({-0.4, 0.7, -0.2, 0.6});
      inp.target = mk_vec({0.2, 0.9, -0.5, 0.3});
      inp.allow_dam_write = false;
      inp.allow_dam_retrieval = true;
      ag.deliberate_step(inp);
    }
    // Retrieval step on k0 with DAM writes disabled (also checks self-sup path doesn't write)
    {
      engine::DeliberationInput inp;
      inp.observation = k0;
      inp.allow_dam_write = false;
      inp.allow_dam_retrieval = true;
      const auto r = ag.deliberate_step(inp);
      retrieved_once = r.used_fast_recall || (r.dam_familiarity > 0.5);
    }
    // Novel targetless step (self-sup path) with DAM writes disabled
    {
      engine::DeliberationInput inp;
      inp.observation = mk_vec({0.9, 0.9, -0.8, -0.7});
      inp.allow_dam_write = false;
      inp.allow_dam_retrieval = true;
      ag.deliberate_step(inp);
    }
    const std::size_t n_after = ag.ltm().hippocampus().episodic_count();
    const std::size_t ver_after = ag.ltm().hippocampus().total_version_count();
    check(n_after == n_before && ver_after == ver_before && retrieved_once,
          "T1_dam_write_isolation_keeps_retrieval_active",
          "n=" + std::to_string(n_before) + "->" + std::to_string(n_after) +
              " ver=" + std::to_string(ver_before) + "->" + std::to_string(ver_after) +
              " retrieved=" + std::to_string(retrieved_once ? 1 : 0));
  }

  // T2: Exact WM write isolation (allow_wm_write=false blocks concept-mint, anomaly & subgoal WM writes)
  {
    auto ag = make_agent(650102ULL);
    const auto k0 = mk_vec({0.25, 0.55, -0.15, 0.35});
    const auto v0 = mk_vec({0.7, -0.2, 0.4, 0.6});
    ag.store_working_memory_context(k0, v0, 1.0, 1.5, 0.95);
    const auto wm_before = snap_wm(ag.working_memory());

    engine::DeliberationInput inp1;
    inp1.observation = k0;
    inp1.allow_wm_write = false;
    inp1.allow_wm_retrieval = true;
    inp1.allow_concept_minting = true;
    inp1.goal_obs = mk_vec({0.9, 0.9, 0.9, 0.9});
    inp1.allow_autonomous_subgoals = true;
    const auto r1 = ag.deliberate_step(inp1);

    engine::DeliberationInput inp2;
    inp2.observation = mk_vec({-0.8, 0.8, 0.8, -0.8});
    inp2.target = mk_vec({0.9, -0.9, 0.9, -0.9});
    inp2.allow_wm_write = false;
    inp2.allow_wm_retrieval = true;
    inp2.allow_concept_minting = true;
    ag.deliberate_step(inp2);

    const auto wm_after = snap_wm(ag.working_memory());
    const bool ok = wm_content_identical(wm_before, wm_after) && r1.wm_retrieval_hit;
    check(ok, "T2_wm_write_isolation_keeps_retrieval_active",
          "wm_unchanged=" + std::to_string(wm_content_identical(wm_before, wm_after) ? 1 : 0) +
              " wm_hit=" + std::to_string(r1.wm_retrieval_hit ? 1 : 0));
  }

  // T3: Exact CL-bank write isolation (allow_cl_bank_write=false)
  {
    auto ag = make_agent(650103ULL);
    engine::DeliberationInput inp;
    inp.observation = mk_vec({0.2, -0.4, 0.6, 0.1});
    inp.target = mk_vec({0.5, 0.3, -0.2, 0.8});
    inp.allow_cl_bank_write = false;
    inp.allow_dam_write = true;
    ag.deliberate_step(inp);
    const bool ok = ag.continual_bank().records().empty() &&
                    ag.continual_stats().total_seen == 0 &&
                    ag.ltm().hippocampus().episodic_count() >= 1;
    check(ok, "T3_cl_bank_write_isolation_independent_of_dam",
          "cl_recs=" + std::to_string(ag.continual_bank().records().size()) +
              " cl_seen=" + std::to_string(ag.continual_stats().total_seen) +
              " dam_recs=" + std::to_string(ag.ltm().hippocampus().episodic_count()));
  }

  // T4: Retrieval-disabled arm still writes memory when allow_*_write=true (inverse of T1)
  {
    auto ag = make_agent(650104ULL);
    engine::DeliberationInput inp;
    inp.observation = mk_vec({0.3, 0.1, -0.5, 0.7});
    inp.target = mk_vec({-0.4, 0.8, 0.2, -0.1});
    inp.allow_dam_retrieval = false;
    inp.allow_wm_retrieval = false;
    inp.allow_dam_write = true;
    inp.allow_wm_write = true;
    inp.allow_cl_bank_write = true;
    const auto r = ag.deliberate_step(inp);
    const bool ok = !r.used_fast_recall && !r.wm_retrieval_hit &&
                    ag.ltm().hippocampus().episodic_count() >= 1 &&
                    ag.continual_bank().records().size() >= 1;
    check(ok, "T4_retrieval_disabled_does_not_block_writes",
          "dam_recs=" + std::to_string(ag.ltm().hippocampus().episodic_count()) +
              " cl_recs=" + std::to_string(ag.continual_bank().records().size()) +
              " fast_recall=" + std::to_string(r.used_fast_recall ? 1 : 0));
  }

  // T5: Exact DAM -> ConsolidationBank provenance link on in-place update (Bug B regression)
  {
    auto ag = make_agent(650105ULL);
    const auto obs_a = mk_vec({0.90, 0.10, 0.05, -0.05});
    const auto obs_b = mk_vec({-0.05, 0.90, -0.10, 0.10});
    const auto tgt_a1 = mk_vec({0.20, 0.10, 0.00, 0.00});
    const auto tgt_b1 = mk_vec({0.00, 0.50, 0.50, 0.00});
    const auto tgt_a2 = mk_vec({-0.90, -0.80, 0.70, 0.60});

    auto step_sup = [&](const math::Vector& o, const math::Vector& t) {
      engine::DeliberationInput inp;
      inp.observation = o;
      inp.target = t;
      inp.allow_autonomous_subgoals = false;
      inp.enable_plasticity = true;
      ag.deliberate_step(inp);
    };

    step_sup(obs_a, tgt_a1);
    const auto hit_a1 = ag.ltm().hippocampus().recall_detailed(obs_a);
    const std::uint64_t rec_a_id = hit_a1.matched_id;

    step_sup(obs_b, tgt_b1);
    const auto hit_b1 = ag.ltm().hippocampus().recall_detailed(obs_b);
    const std::uint64_t rec_b_id = hit_b1.matched_id;

    // Now revisit obs_a with contradictory target -> updates rec_a IN-PLACE while records().back() is rec_b!
    step_sup(obs_a, tgt_a2);
    const std::uint64_t last_vec_id = ag.ltm().hippocampus().records().back().id;
    const std::uint64_t rec_a_ver_after = ag.ltm().hippocampus().current_version(rec_a_id);
    const auto& cl_recs = ag.continual_bank().records();
    const bool have_three = cl_recs.size() >= 3;
    std::uint64_t newest_cl_dam_id = 0;
    std::uint64_t newest_cl_dam_ver = 0;
    std::uint64_t newest_step = 0;
    for (const auto& cr : cl_recs) {
      if (cr.step_created >= newest_step) {
        newest_step = cr.step_created;
        newest_cl_dam_id = cr.dam_record_id;
        newest_cl_dam_ver = cr.dam_version_id;
      }
    }
    const bool ok = have_three && rec_a_id != 0 && rec_b_id != rec_a_id &&
                    last_vec_id == rec_b_id && newest_cl_dam_id == rec_a_id &&
                    newest_cl_dam_ver == rec_a_ver_after;
    check(ok, "T5_exact_dam_to_cl_provenance_on_inplace_update",
          "rec_a=" + std::to_string(rec_a_id) + " rec_b=" + std::to_string(rec_b_id) +
              " back=" + std::to_string(last_vec_id) +
              " cl_dam_id=" + std::to_string(newest_cl_dam_id) +
              " cl_ver=" + std::to_string(newest_cl_dam_ver) +
              " dam_ver=" + std::to_string(rec_a_ver_after));
  }

  // T6: Strict strategy-switch separation (planned_action delta alone is NOT a strategy switch)
  {
    StrictStrategySwitchTracker tr;
    const auto g_const = mk_vec({0.5, 0.5, 0.2, 0.1, 0.2, 0.1});
    tr.observe(engine::CognitiveStrategy::PredictiveInference, 1, g_const, mk_vec({0.0, 0.0}));
    tr.observe(engine::CognitiveStrategy::PredictiveInference, 1, g_const, mk_vec({0.5, 0.5}));
    tr.observe(engine::CognitiveStrategy::PredictiveInference, 1, g_const, mk_vec({-0.5, 0.2}));
    const bool no_false_switch = (tr.chosen_strategy_switches == 0) &&
                                 (tr.matched_strategy_id_switches == 0) &&
                                 (tr.gain_profile_shifts == 0) &&
                                 (tr.planned_action_changes == 2);
    // Now change strategy and gain profile
    const auto g_shift = mk_vec({0.1, 0.2, 0.9, 0.1, 0.2, 0.1});
    tr.observe(engine::CognitiveStrategy::DeliberateSimulation, 2, g_shift, mk_vec({-0.5, 0.2}));
    const bool real_switch = (tr.chosen_strategy_switches == 1) &&
                             (tr.matched_strategy_id_switches == 1) &&
                             (tr.gain_profile_shifts == 1) &&
                             (tr.planned_action_changes == 2);
    check(no_false_switch && real_switch, "T6_strict_strategy_switch_separation",
          "strat_sw=" + std::to_string(tr.chosen_strategy_switches) +
              " id_sw=" + std::to_string(tr.matched_strategy_id_switches) +
              " gain_sh=" + std::to_string(tr.gain_profile_shifts) +
              " act_ch=" + std::to_string(tr.planned_action_changes));
  }

  // T7: Opt-in reward utility wiring (Finding D): default invariant, opt-in responsive
  {
    auto eval_util = [&](bool enable_rew, double rew) {
      auto ag = make_agent(650107ULL);
      engine::DeliberationInput inp;
      inp.observation = mk_vec({0.2, 0.3, -0.1, 0.4});
      inp.prev_action = mk_vec({0.1, -0.1});
      inp.prev_reward = rew;
      inp.goal_obs = mk_vec({0.8, 0.8, 0.8, 0.8});
      inp.enable_reward_in_meta_utility = enable_rew;
      return ag.deliberate_step(inp).metacognitive_utility;
    };
    const double u_def_neg = eval_util(false, -2.0);
    const double u_def_pos = eval_util(false, +2.0);
    const double u_rew_neg = eval_util(true, -2.0);
    const double u_rew_pos = eval_util(true, +2.0);
    const bool def_invariant = std::abs(u_def_pos - u_def_neg) < 1e-12;
    const bool optin_responsive = (u_rew_pos - u_rew_neg) > 0.3;
    check(def_invariant && optin_responsive, "T7_reward_utility_default_invariant_optin_responsive",
          "def_diff=" + std::to_string(u_def_pos - u_def_neg) +
              " optin_diff=" + std::to_string(u_rew_pos - u_rew_neg));
  }

  // T8: StructuralTransfer safe abstention on genuinely unmappable non-isomorphic graph
  {
    reasoning::StructuralAdapter adapter;
    adapter.register_schema(make_chain3("chain3", "src_dom", false));
    const auto iso_tgt = make_chain3("iso_tgt", "tgt_iso", true);
    const auto unmap_tgt = make_unmappable_hub("unmap_hub", "tgt_hub");
    const auto c_iso = adapter.find_best_transfer(iso_tgt, {}, true, true);
    const auto c_unmap = adapter.find_best_transfer(unmap_tgt, {}, true, true);
    const bool iso_ok = c_iso.validation_passed && c_iso.role_mapping_applied &&
                        (c_iso.decision == reasoning::TransferDecision::Apply ||
                         c_iso.decision == reasoning::TransferDecision::Adapt);
    const bool unmap_abstained =
        !c_unmap.validation_passed &&
        (c_unmap.decision == reasoning::TransferDecision::DeferInsufficientStructuralMatch ||
         c_unmap.decision == reasoning::TransferDecision::RejectNegativeTransfer);
    check(iso_ok && unmap_abstained, "T8_structural_transfer_iso_and_unmappable_abstention",
          "iso_dec=" + std::to_string(static_cast<int>(c_iso.decision)) +
              " iso_val=" + std::to_string(c_iso.validation_passed ? 1 : 0) +
              " unmap_dec=" + std::to_string(static_cast<int>(c_unmap.decision)) +
              " unmap_val=" + std::to_string(c_unmap.validation_passed ? 1 : 0));
  }

  // T9: Determinism (paired identical seeds produce exact zero diff)
  {
    auto run_seq = [](std::uint64_t seed) {
      auto ag = make_agent(seed);
      std::vector<double> vals;
      for (int t = 0; t < 12; ++t) {
        engine::DeliberationInput inp;
        inp.observation = mk_vec({0.1 * t - 0.5, std::sin(0.4 * t), std::cos(0.3 * t), 0.2});
        if (t % 2 == 0) {
          inp.target = mk_vec({0.5 * inp.observation[0], 0.3 * inp.observation[1], -0.2, 0.4});
        }
        inp.goal_obs = mk_vec({0.6, 0.2, -0.1, 0.3});
        inp.enable_reward_in_meta_utility = true;
        inp.prev_reward = (t % 3 == 0) ? 0.5 : -0.2;
        const auto r = ag.deliberate_step(inp);
        for (std::size_t i = 0; i < r.output_prediction.size(); ++i) {
          vals.push_back(r.output_prediction[i]);
        }
        for (std::size_t i = 0; i < r.planned_action.size(); ++i) {
          vals.push_back(r.planned_action[i]);
        }
        vals.push_back(r.metacognitive_utility);
      }
      return vals;
    };
    const auto a = run_seq(650109ULL);
    const auto b = run_seq(650109ULL);
    double max_diff = 0.0;
    bool same_sz = (a.size() == b.size());
    if (same_sz) {
      for (std::size_t i = 0; i < a.size(); ++i) {
        max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
      }
    }
    check(same_sz && max_diff == 0.0, "T9_exact_determinism_stage6_5",
          "max_diff=" + std::to_string(max_diff) + " n=" + std::to_string(a.size()));
  }

  // T10: NaN / boundary observation guard (does not poison DAM or prediction state)
  {
    auto ag = make_agent(650110ULL);
    engine::DeliberationInput good;
    good.observation = mk_vec({0.2, -0.1, 0.4, 0.3});
    good.target = mk_vec({0.5, 0.1, -0.2, 0.6});
    ag.deliberate_step(good);
    const std::size_t dam_before = ag.ltm().hippocampus().episodic_count();

    bool rejected_or_finite = false;
    try {
      engine::DeliberationInput bad;
      bad.observation = mk_vec({std::numeric_limits<double>::quiet_NaN(), 0.1, 0.2, 0.3});
      bad.target = mk_vec({0.1, 0.2, 0.3, 0.4});
      const auto r = ag.deliberate_step(bad);
      rejected_or_finite = r.output_prediction.is_finite() &&
                           ag.ltm().hippocampus().episodic_count() == dam_before;
    } catch (const std::exception&) {
      rejected_or_finite = true;
    }
    const auto chk = ag.deliberate_step(good);
    check(rejected_or_finite && chk.output_prediction.is_finite(),
          "T10_nan_input_guard_no_state_poisoning",
          "guarded=" + std::to_string(rejected_or_finite ? 1 : 0) +
              " recovery_finite=" + std::to_string(chk.output_prediction.is_finite() ? 1 : 0));
  }

  // Write JSON report
  const std::string out_path = out_dir + "/unit_validation.json";
  std::ofstream ofs(out_path);
  ofs << "{\n  \"suite\": \"test_stage6_5_validation\",\n";
  ofs << "  \"passed\": " << g_pass << ",\n  \"failed\": " << g_fail << ",\n";
  ofs << "  \"checks\": [\n";
  for (std::size_t i = 0; i < g_records.size(); ++i) {
    ofs << "    " << g_records[i] << (i + 1 < g_records.size() ? "," : "") << "\n";
  }
  ofs << "  ]\n}\n";

  std::cout << "\nSummary: " << g_pass << " PASS, " << g_fail << " FAIL (wrote " << out_path
            << ")\n";
  return (g_fail == 0) ? 0 : 1;
}
