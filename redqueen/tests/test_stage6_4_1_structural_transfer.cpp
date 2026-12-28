#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/reasoning/structural_transfer.hpp"
#include "redqueen/simulation/novel_env_generator.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace redqueen;

namespace {

int g_pass = 0;
int g_fail = 0;
std::vector<std::string> g_records;

void check(bool cond, const std::string& id, const std::string& detail = "") {
  if (cond) {
    ++g_pass;
    std::cout << "[PASS] " << id << (detail.empty() ? "" : (" — " + detail)) << "\n";
    g_records.push_back("{\"id\":\"" + id + "\",\"status\":\"PASS\",\"detail\":\"" + detail + "\"}");
  } else {
    ++g_fail;
    std::cout << "[FAIL] " << id << (detail.empty() ? "" : (" — " + detail)) << "\n";
    g_records.push_back("{\"id\":\"" + id + "\",\"status\":\"FAIL\",\"detail\":\"" + detail + "\"}");
  }
}

math::Vector mk_vec(std::initializer_list<double> xs) {
  math::Vector v(xs.size());
  std::size_t i = 0;
  for (double x : xs) v[i++] = x;
  return v;
}

bool near(double a, double b, double eps = 1e-9) {
  return std::abs(a - b) <= eps;
}

double vec_l2_diff(const math::Vector& a, const math::Vector& b) {
  const std::size_t n = std::max(a.size(), b.size());
  double sq = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double va = (i < a.size()) ? a[i] : 0.0;
    const double vb = (i < b.size()) ? b[i] : 0.0;
    const double d = va - vb;
    sq += d * d;
  }
  return std::sqrt(sq);
}

reasoning::StructureNode mk_node(std::string name, std::string role,
                                 std::string type = "state",
                                 bool is_goal = false,
                                 std::vector<std::string> constraints = {}) {
  reasoning::StructureNode n;
  n.name = std::move(name);
  n.role = std::move(role);
  n.semantic_type = std::move(type);
  n.is_goal_role = is_goal;
  n.constraint_tags = std::move(constraints);
  return n;
}

}  // namespace

int main(int argc, char** argv) {
  std::string log_dir = (argc > 1 && argv[1] && argv[1][0] != '\0')
                            ? argv[1]
                            : (std::filesystem::exists("redqueen/logs")
                                   ? "redqueen/logs/stage6_4_1"
                                   : "logs/stage6_4_1");
  std::filesystem::create_directories(log_dir);

  reasoning::StructuralAdapter adapter;

  // TEST ST-1: Role permutation [input, output] -> [output, input], vector [0.2, 0.8] -> [0.8, 0.2]
  {
    reasoning::StructureGraph src;
    src.schema_id = "st1_src";
    src.domain_id = "dom_src";
    src.nodes = {mk_node("src_in", "input", "signal"), mk_node("src_out", "output", "signal")};
    src.edges = {{0, 1, "causes", 0.95, 1.0, true, "", ""}};
    src.transform_delta = mk_vec({0.2, 0.8});
    src.subgoal_rel_delta = mk_vec({0.2, 0.8});

    reasoning::StructureGraph tgt;
    tgt.schema_id = "st1_tgt";
    tgt.domain_id = "dom_tgt";
    tgt.nodes = {mk_node("tgt_out", "output", "signal"), mk_node("tgt_in", "input", "signal")};
    tgt.edges = {{1, 0, "causes", 0.95, 1.0, true, "", ""}};
    tgt.transform_delta = mk_vec({0.8, 0.2});

    const auto res = adapter.align_and_evaluate(src, tgt, {}, true, true);
    const bool ok = (res.adapted_transform_delta.size() == 2) &&
                    near(res.adapted_transform_delta[0], 0.8) &&
                    near(res.adapted_transform_delta[1], 0.2) &&
                    !res.was_scalar_rescaled &&
                    res.role_mapping_applied &&
                    res.transform_mapping.provenance.size() == 2 &&
                    res.validation_passed;
    check(ok, "ST-1_role_permutation",
          "mapped=[" + std::to_string(res.adapted_transform_delta[0]) + "," +
              std::to_string(res.adapted_transform_delta[1]) + "]");
  }

  // TEST ST-2: 4-role reordering [sensor, gate, actuator, goal] -> [actuator, goal, sensor, gate]
  {
    reasoning::StructureGraph src;
    src.schema_id = "st2_src";
    src.nodes = {
        mk_node("a", "sensor", "node"),
        mk_node("b", "gate", "node"),
        mk_node("c", "actuator", "node"),
        mk_node("d", "goal", "node", true),
    };
    src.edges = {{0, 1, "enables", 0.9, 1.0, true, "", ""},
                 {1, 2, "causes", 0.9, 1.0, true, "", ""},
                 {2, 3, "leads_to", 0.9, 1.0, true, "", ""}};
    src.transform_delta = mk_vec({0.1, 0.3, 0.6, 0.9});

    reasoning::StructureGraph tgt;
    tgt.schema_id = "st2_tgt";
    tgt.domain_id = "dom_reord";
    tgt.nodes = {
        mk_node("p", "actuator", "node"),
        mk_node("q", "goal", "node", true),
        mk_node("r", "sensor", "node"),
        mk_node("s", "gate", "node"),
    };
    tgt.edges = {{2, 3, "enables", 0.9, 1.0, true, "", ""},
                 {3, 0, "causes", 0.9, 1.0, true, "", ""},
                 {0, 1, "leads_to", 0.9, 1.0, true, "", ""}};
    tgt.transform_delta = mk_vec({0.6, 0.9, 0.1, 0.3});

    const auto res = adapter.align_and_evaluate(src, tgt, {}, true, true);
    const bool ok = (res.adapted_transform_delta.size() == 4) &&
                    near(res.adapted_transform_delta[0], 0.6) &&
                    near(res.adapted_transform_delta[1], 0.9) &&
                    near(res.adapted_transform_delta[2], 0.1) &&
                    near(res.adapted_transform_delta[3], 0.3) &&
                    res.validation_passed && !res.was_scalar_rescaled;
    check(ok, "ST-2_role_reordering", "4-role bijection preserved coordinates exactly");
  }

  // TEST ST-3: Different source/target dimensions (2 -> 3 with aux target role + unsupported overflow check)
  {
    reasoning::StructureGraph src;
    src.schema_id = "st3_src";
    src.nodes = {mk_node("s0", "input", "sig"), mk_node("s1", "output", "sig")};
    src.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""}};
    src.transform_delta = mk_vec({0.2, 0.8});

    reasoning::StructureGraph tgt;
    tgt.schema_id = "st3_tgt";
    tgt.domain_id = "dom_3d";
    tgt.nodes = {mk_node("t0", "output", "sig"),
                 mk_node("t1", "aux", "sig"),
                 mk_node("t2", "input", "sig")};
    tgt.edges = {{2, 0, "causes", 0.9, 1.0, true, "", ""}};

    const auto res = adapter.align_and_evaluate(src, tgt, {}, true, true);
    const bool ok_expand = (res.adapted_transform_delta.size() == 3) &&
                           near(res.adapted_transform_delta[0], 0.8) &&
                           near(res.adapted_transform_delta[1], 0.0) &&
                           near(res.adapted_transform_delta[2], 0.2) &&
                           res.dimension_mismatch &&
                           res.additional_target_roles.size() == 1 &&
                           res.additional_target_roles[0] == "aux";

    // Also verify unsupported source vector overflow (dim 4 on 2-role graph) is refused safely!
    reasoning::StructureGraph src_over = src;
    src_over.transform_delta = mk_vec({0.2, 0.8, 0.4, 0.7});
    const auto res_over = adapter.align_and_evaluate(src_over, tgt, {}, true, true);
    const bool ok_over = !res_over.validation_passed &&
                         res_over.requires_more_info &&
                         res_over.unsupported_dimensions.size() == 2 &&
                         res_over.decision == reasoning::TransferDecision::DeferInsufficientStructuralMatch;

    check(ok_expand && ok_over, "ST-3_different_dimensions",
          "2->3 mapped=[0.8,0.0,0.2] aux zero-filled; 4->3 overflow safely deferred");
  }

  // TEST ST-4: Missing source role with nonzero mass -> safely deferred + requires_more_info
  {
    reasoning::StructureGraph src;
    src.schema_id = "st4_src";
    src.nodes = {mk_node("s0", "input", "sig"),
                 mk_node("s1", "filter", "sig"),
                 mk_node("s2", "output", "sig")};
    src.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""},
                 {1, 2, "causes", 0.9, 1.0, true, "", ""}};
    src.transform_delta = mk_vec({0.2, 0.5, 0.8});

    reasoning::StructureGraph tgt;
    tgt.schema_id = "st4_tgt";
    tgt.domain_id = "dom_missing";
    tgt.nodes = {mk_node("t0", "input", "sig"), mk_node("t1", "output", "sig")};
    tgt.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""}};

    const auto res = adapter.align_and_evaluate(src, tgt, {}, true, true);
    const bool ok = !res.validation_passed &&
                    res.requires_more_info &&
                    res.decision == reasoning::TransferDecision::DeferInsufficientStructuralMatch &&
                    res.missing_source_roles.size() == 1 &&
                    res.missing_source_roles[0] == "filter" &&
                    res.adapted_transform_delta.size() == 2 &&
                    near(res.adapted_transform_delta[0], 0.2) &&
                    near(res.adapted_transform_delta[1], 0.8);
    check(ok, "ST-4_missing_source_role",
          "missing 'filter' with mass=0.5 explicitly flagged and deferred");
  }

  // TEST ST-5: Additional target role explicitly zero-filled and logged in provenance
  {
    reasoning::StructureGraph src;
    src.schema_id = "st5_src";
    src.nodes = {mk_node("s0", "input", "sig"), mk_node("s1", "output", "sig")};
    src.edges = {{0, 1, "enables", 0.9, 1.0, true, "", ""}};
    src.transform_delta = mk_vec({0.35, 0.75});

    reasoning::StructureGraph tgt;
    tgt.schema_id = "st5_tgt";
    tgt.domain_id = "dom_extra";
    tgt.nodes = {mk_node("t0", "input", "sig"),
                 mk_node("t1", "output", "sig"),
                 mk_node("t2", "safety_bias", "sig")};
    tgt.edges = {{0, 1, "enables", 0.9, 1.0, true, "", ""}};

    const auto res = adapter.align_and_evaluate(src, tgt, {}, true, true);
    bool found_extra_prov = false;
    for (const auto& p : res.transform_mapping.provenance) {
      if (p.tgt_role == "safety_bias" && p.status == "additional_target_zero_filled" &&
          near(p.value_out, 0.0)) {
        found_extra_prov = true;
      }
    }
    const bool ok = (res.adapted_transform_delta.size() == 3) &&
                    near(res.adapted_transform_delta[0], 0.35) &&
                    near(res.adapted_transform_delta[1], 0.75) &&
                    near(res.adapted_transform_delta[2], 0.0) &&
                    found_extra_prov;
    check(ok, "ST-5_additional_target_role",
          "safety_bias zero-filled with explicit provenance");
  }

  // TEST ST-6: Incompatible constraints (node-level AND graph-level) rejected as Negative Transfer
  {
    reasoning::StructureGraph src;
    src.schema_id = "st6_src";
    src.nodes = {mk_node("s0", "input", "sig", false, {"requires:shielded"}),
                 mk_node("s1", "output", "sig")};
    src.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""}};
    src.transform_delta = mk_vec({0.2, 0.8});

    reasoning::StructureGraph tgt;
    tgt.schema_id = "st6_tgt";
    tgt.domain_id = "dom_incompat";
    tgt.nodes = {mk_node("t0", "input", "sig", false, {"forbid:shielded"}),
                 mk_node("t1", "output", "sig")};
    tgt.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""}};

    const auto res = adapter.align_and_evaluate(src, tgt, {}, true, true);
    const bool ok = (res.decision == reasoning::TransferDecision::RejectNegativeTransfer) &&
                    !res.validation_passed &&
                    !res.negative_transfer_reasons.empty();
    check(ok, "ST-6_incompatible_constraints",
          "node constraint requires:shielded vs forbid:shielded rejected");
  }

  // TEST ST-7: Non-identical transformation vectors must permute, NOT scalar-rescale!
  {
    reasoning::StructureGraph src;
    src.schema_id = "st7_src";
    src.nodes = {mk_node("s0", "input", "sig"), mk_node("s1", "output", "sig")};
    src.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""}};
    src.transform_delta = mk_vec({0.2, 0.8});

    reasoning::StructureGraph tgt;
    tgt.schema_id = "st7_tgt";
    tgt.domain_id = "dom_scale";
    tgt.nodes = {mk_node("t0", "output", "sig"), mk_node("t1", "input", "sig")};
    tgt.edges = {{1, 0, "causes", 0.9, 1.0, true, "", ""}};
    tgt.transform_delta = mk_vec({3.0, 1.0});  // Very different norm!

    const auto res = adapter.align_and_evaluate(src, tgt, {}, true, true);
    const bool ok = near(res.adapted_transform_delta[0], 0.8) &&
                    near(res.adapted_transform_delta[1], 0.2) &&
                    !res.was_scalar_rescaled &&
                    near(math::l2_norm(res.adapted_transform_delta.span()),
                         math::l2_norm(src.transform_delta.span()));
    check(ok, "ST-7_non_identical_transform_no_scalar_rescale",
          "permuted [0.2,0.8]->[0.8,0.2] preserving exact norm despite target [3.0,1.0]");
  }

  // TEST ST-8: Mapping ablation (active vs ignored must differ measurably on permutation!)
  {
    reasoning::StructureGraph src;
    src.schema_id = "st8_src";
    src.nodes = {mk_node("s0", "input", "sig"), mk_node("s1", "output", "sig")};
    src.edges = {{0, 1, "causes", 0.9, 1.0, true, "", ""}};
    src.transform_delta = mk_vec({0.2, 0.8});

    reasoning::StructureGraph tgt;
    tgt.schema_id = "st8_tgt";
    tgt.domain_id = "dom_abl";
    tgt.nodes = {mk_node("t0", "output", "sig"), mk_node("t1", "input", "sig")};
    tgt.edges = {{1, 0, "causes", 0.9, 1.0, true, "", ""}};

    const auto r_on = adapter.align_and_evaluate(src, tgt, {}, true, true);
    const auto r_off = adapter.align_and_evaluate(src, tgt, {}, true, false);
    const double diff = vec_l2_diff(r_on.adapted_transform_delta, r_off.adapted_transform_delta);
    const bool ok = r_on.role_mapping_applied && !r_off.role_mapping_applied &&
                    near(r_on.adapted_transform_delta[0], 0.8) &&
                    near(r_off.adapted_transform_delta[0], 0.2) &&
                    diff > 0.80;
    check(ok, "ST-8_mapping_ablation_observable_diff",
          "l2_diff=" + std::to_string(diff));
  }

  // TEST NEG-1: NovelEnvironmentGenerator distinct structural signatures across train vs heldout
  {
    simulation::NovelEnvironmentGenerator gen(64100ULL);
    const auto train = gen.generate_train_suite(1001ULL);
    const auto heldout = gen.generate_heldout_suite(2002ULL);
    std::set<std::string> train_sigs;
    for (const auto& s : train) train_sigs.insert(s.topology_signature);
    std::size_t distinct_heldout = 0;
    for (const auto& h : heldout) {
      if (train_sigs.count(h.topology_signature) == 0) ++distinct_heldout;
    }
    check(distinct_heldout >= 5, "NEG-1_novel_env_distinct_topologies",
          "distinct_heldout_topologies=" + std::to_string(distinct_heldout) + "/" +
              std::to_string(heldout.size()));
  }

  // TEST CL-641: Closed-loop RedQueenAgent traces role-mapping provenance & component chain
  {
    engine::RedQueenConfig cfg;
    cfg.obs_dim = 2;
    cfg.target_dim = 2;
    cfg.action_dim = 2;
    engine::RedQueenAgent ag(cfg);

    reasoning::StructureGraph sch;
    sch.schema_id = "cl_perm_schema";
    sch.domain_id = "src_d";
    sch.nodes = {mk_node("s_in", "input", "sig"), mk_node("s_out", "output", "sig")};
    sch.edges = {{0, 1, "causes", 0.92, 1.0, true, "", ""}};
    sch.transform_delta = mk_vec({0.2, 0.8});
    sch.subgoal_rel_delta = mk_vec({0.2, 0.8});
    ag.register_structure_schema(sch);

    engine::DeliberationInput inp;
    inp.observation = mk_vec({0.0, 0.0});
    inp.goal_obs = mk_vec({1.0, 1.0});
    inp.target = mk_vec({0.1, 0.1});
    inp.domain_id = "tgt_d";
    inp.has_target_structure = true;
    inp.target_structure.schema_id = "cl_tgt_perm";
    inp.target_structure.domain_id = "tgt_d";
    inp.target_structure.nodes = {mk_node("t_out", "output", "sig"), mk_node("t_in", "input", "sig")};
    inp.target_structure.edges = {{1, 0, "causes", 0.92, 1.0, true, "", ""}};
    inp.target_structure.transform_delta = mk_vec({0.8, 0.2});
    inp.allow_transfer_role_mapping = true;

    const auto r = ag.deliberate_step(inp);
    const bool ok = r.structural_transfer_invoked && r.transfer_role_mapping_applied &&
                    !r.transfer_scalar_rescaled && r.transfer_vector_provenance_count >= 4 &&
                    !r.decision_trace.active_components_chain.empty() &&
                    !r.decision_trace.component_influence_notes.empty();
    check(ok, "CL-641_closed_loop_role_mapping_trace",
          "prov_count=" + std::to_string(r.transfer_vector_provenance_count) +
              " chain_len=" + std::to_string(r.decision_trace.active_components_chain.size()));
  }

  // Save raw JSON results
  std::ofstream out(log_dir + "/structural_transfer_tests.json");
  out << "{\n  \"suite\": \"test_stage6_4_1_structural_transfer\",\n"
      << "  \"passed\": " << g_pass << ",\n  \"failed\": " << g_fail << ",\n"
      << "  \"checks\": [\n";
  for (std::size_t i = 0; i < g_records.size(); ++i) {
    out << "    " << g_records[i] << (i + 1 < g_records.size() ? ",\n" : "\n");
  }
  out << "  ]\n}\n";

  std::cout << "\nStage 6.4.1 Structural Transfer Summary: passed=" << g_pass
            << " failed=" << g_fail << "\n";
  return (g_fail == 0) ? 0 : 1;
}
