#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/engine/red_queen_agent.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/reasoning/hypothesis_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace redqueen;
using redqueen::engine::DecisionTrace;
using redqueen::engine::DeliberationInput;
using redqueen::engine::DeliberationResult;
using redqueen::engine::RedQueenAgent;
using redqueen::engine::RedQueenConfig;
using redqueen::math::Vector;

namespace {

Vector make_vec(std::initializer_list<double> vals) {
  Vector v(vals.size(), 0.0);
  std::size_t i = 0;
  for (double x : vals) v[i++] = x;
  return v;
}

bool vec_bit_exact(const Vector& a, const Vector& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    std::uint64_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], sizeof(double));
    std::memcpy(&ub, &b[i], sizeof(double));
    if (ua != ub) return false;
  }
  return true;
}

bool double_bit_exact(double a, double b) {
  std::uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

RedQueenConfig make_cfg(std::uint64_t seed) {
  RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.latent_dim = 12;
  cfg.action_dim = 2;
  cfg.vsa_dim = 1024;
  cfg.wm_slots = 8;
  cfg.wm_dim = 8;
  cfg.spike_hidden_dim = 24;
  cfg.pc_hidden_dim = 16;
  cfg.wm_det_dim = 16;
  cfg.wm_stoch_dim = 6;
  cfg.meta_init_rep_dim = 4;
  cfg.meta_max_rep_dim = 16;
  cfg.seed = seed;
  return cfg;
}

Vector rule_A(const Vector& x) {
  return make_vec({
      0.85 * x[0] - 0.35 * x[1] + 0.20,
      0.50 * x[1] + 0.45 * x[2] - 0.15,
      -0.40 * x[2] + 0.70 * x[3] + 0.10,
      0.65 * x[0] + 0.30 * x[3] - 0.05,
  });
}

Vector rule_B(const Vector& x) {
  return make_vec({
      -0.90 * x[0] + 0.40 * x[1] - 0.50,
      -0.60 * x[1] - 0.45 * x[2] + 0.40,
      0.55 * x[2] - 0.75 * x[3] - 0.30,
      -0.70 * x[0] - 0.35 * x[3] + 0.45,
  });
}

std::string resolve_logs_dir() {
  std::ifstream probe("Makefile");
  if (probe.good()) return "logs/stage6_3_2_hardening/";
  return "redqueen/logs/stage6_3_2_hardening/";
}

}  // namespace

int main(int argc, char** argv) {
  // Part A: Verify all 15 required DecisionTrace links on a populated closed-loop cycle
  bool all_15_valid = false;
  int links_present = 0;
  std::string link_report;
  std::string trace_val_err;
  bool trace_passes_validator = false;
  std::string trace_snapshot_json;

  {
    RedQueenAgent ag(make_cfg(632401ULL));
    ag.register_relation_with_meta("alpha", "implies", "beta", 0.95, "exp");
    ag.bind_symbol_effect("beta", make_vec({0.5, -0.3, 0.2, 0.4}));

    auto scale_vec = [](const Vector& v, double s) {
      Vector out = v;
      for (double& x : out.span()) x *= s;
      return out;
    };

    for (int i = 0; i < 22; ++i) {
      const double t = 0.25 * static_cast<double>(i);
      Vector obs = make_vec({std::sin(t), std::cos(0.7 * t), 0.6 * std::sin(1.3 * t + 0.4),
                             0.5 * std::cos(0.5 * t - 0.3)});
      Vector tgt = scale_vec(rule_A(obs), 3.0);
      DeliberationInput in;
      in.observation = obs;
      in.target = tgt;
      in.goal_obs = make_vec({0.8, 0.2, -0.2, 0.4});
      in.query_subject = "alpha";
      in.query_relation = "implies";
      in.reasoning_query_subject = "alpha";
      in.reasoning_query_goal = "beta";
      ag.store_working_memory_context(obs, tgt, 1.0, 1.2, 0.9);
      ag.deliberate_step(in);
    }

    // Trigger shift step (records genuine contradiction against established Rule A hypothesis)
    Vector probe1 = make_vec({0.45, -0.35, 0.55, -0.25});
    DeliberationInput q1;
    q1.observation = probe1;
    q1.target = scale_vec(rule_B(probe1), 3.0);
    q1.goal_obs = make_vec({0.9, 0.1, -0.3, 0.5});
    q1.query_subject = "alpha";
    q1.query_relation = "implies";
    q1.reasoning_query_subject = "alpha";
    q1.reasoning_query_goal = "beta";
    ag.deliberate_step(q1);

    Vector probe2 = make_vec({0.42, -0.32, 0.52, -0.22});
    DeliberationInput q2 = q1;
    q2.observation = probe2;
    q2.target = scale_vec(rule_B(probe2), 3.0);
    DeliberationResult r = ag.deliberate_step(q2);
    const DecisionTrace& tr = r.decision_trace;

    trace_passes_validator = RedQueenAgent::validate_decision_trace(
        tr, &ag.hypothesis_engine(), &trace_val_err);

    const bool has_contradiction_step = std::any_of(
        tr.reasoning_steps.begin(), tr.reasoning_steps.end(),
        [](const reasoning::ReasoningStep& s) {
          return s.op == reasoning::ReasoningOp::DetectConflict &&
                 !s.conflict_classification.empty() &&
                 !s.conflict_resolution_outcome.empty() &&
                 (!s.hypothesis_ids.empty() || !s.evidence_ids.empty() ||
                  !s.memory_refs.empty() || !s.vsa_refs.empty());
        });

    struct LinkCheck { const char* name; bool ok; };
    const std::vector<LinkCheck> checks = {
        {"01_cycle_id", tr.cycle_id > 0},
        {"02_observation", tr.observation_id > 0},
        {"03_memory_retrieval", !tr.memory_refs.empty() || !tr.vsa_refs.empty()},
        {"04_hypotheses", tr.winning_hypothesis_id != 0 || !tr.retrieved_hypothesis_ids.empty()},
        {"05_evidence", !tr.evidence_refs.empty() || !tr.outcome_evidence_refs.empty()},
        {"06_contradictions_evaluated", has_contradiction_step},
        {"07_prediction", tr.final_prediction.size() == 4 && tr.final_prediction.is_finite()},
        {"08_uncertainty", std::isfinite(tr.epistemic_uncertainty) && !tr.knowledge_state.empty()},
        {"09_baseline_decision", !tr.baseline_decision.empty() && !tr.baseline_strategy_gains.empty()},
        {"10_final_decision", !tr.final_decision.empty() && !tr.final_strategy_gains.empty()},
        {"11_decision_change_reason", !tr.decision_change_reason.empty()},
        {"12_selected_action", tr.selected_action.size() == 2 && tr.selected_action.is_finite()},
        {"13_actual_outcome", tr.has_outcome && !tr.outcome_ref.empty()},
        {"14_prediction_error", std::isfinite(tr.prediction_error) && tr.prediction_error >= 0.0},
        {"15_hypothesis_revision_field", tr.temporal_order_valid && tr.pending_prediction_id > 0},
    };
    for (const auto& c : checks) {
      if (c.ok) ++links_present;
      link_report += std::string(c.ok ? "        \"" : "        \"MISSING_") + c.name + "\": " +
                     (c.ok ? "true" : "false") + ",\n";
    }
    all_15_valid = (links_present == 15) && trace_passes_validator;

    std::ostringstream js;
    js << std::fixed << std::setprecision(6)
       << "{\n"
       << "        \"cycle_id\": " << tr.cycle_id << ",\n"
       << "        \"observation_id\": " << tr.observation_id << ",\n"
       << "        \"winning_hypothesis_id\": " << tr.winning_hypothesis_id << ",\n"
       << "        \"pending_prediction_id\": " << tr.pending_prediction_id << ",\n"
       << "        \"memory_refs_count\": " << tr.memory_refs.size() << ",\n"
       << "        \"vsa_refs_count\": " << tr.vsa_refs.size() << ",\n"
       << "        \"evidence_refs_count\": " << tr.evidence_refs.size() << ",\n"
       << "        \"outcome_evidence_refs_count\": " << tr.outcome_evidence_refs.size() << ",\n"
       << "        \"reasoning_steps_count\": " << tr.reasoning_steps.size() << ",\n"
       << "        \"knowledge_state\": \"" << tr.knowledge_state << "\",\n"
       << "        \"baseline_decision\": \"" << tr.baseline_decision << "\",\n"
       << "        \"final_decision\": \"" << tr.final_decision << "\",\n"
       << "        \"decision_changed\": " << (tr.decision_changed ? "true" : "false") << ",\n"
       << "        \"decision_change_reason\": \"" << tr.decision_change_reason << "\",\n"
       << "        \"outcome_ref\": \"" << tr.outcome_ref << "\",\n"
       << "        \"pre_outcome_prediction_error\": " << tr.pre_outcome_prediction_error << ",\n"
       << "        \"prediction_error\": " << tr.prediction_error << ",\n"
       << "        \"hypothesis_revisions_after\": " << tr.hypothesis_revisions_after << ",\n"
       << "        \"target_leakage_detected\": " << (tr.target_leakage_detected ? "true" : "false") << "\n"
       << "      }";
    trace_snapshot_json = js.str();
  }

  // Part B: Long-horizon resource growth audit (400 cycles)
  struct HorizonSample {
    int step = 0;
    std::size_t tracked_bytes = 0;
    std::size_t rss_kb = 0;
    std::size_t hyp_count = 0;
    std::size_t ev_total = 0;
    std::size_t pending_count = 0;
    std::size_t dyn_obj_count = 0;
    std::size_t cl_records = 0;
    double step_ms = 0.0;
  };
  std::vector<HorizonSample> horizon;
  {
    RedQueenAgent ag(make_cfg(632402ULL));
    for (int i = 1; i <= 400; ++i) {
      const double t = 0.19 * static_cast<double>(i);
      Vector obs = make_vec({std::sin(t), std::cos(0.7 * t), 0.6 * std::sin(1.3 * t), 0.5 * std::cos(0.4 * t)});
      DeliberationInput in;
      in.observation = obs;
      in.target = (i < 200) ? rule_A(obs) : rule_B(obs);
      in.goal_obs = make_vec({0.5, -0.5, 0.2, 0.2});
      const auto t0 = std::chrono::steady_clock::now();
      DeliberationResult r = ag.deliberate_step(in);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (i == 50 || i == 100 || i == 200 || i == 300 || i == 400) {
        horizon.push_back({
            i,
            r.base_cycle.tracked_live_bytes,
            r.base_cycle.os_vm_rss_kb,
            ag.hypothesis_engine().hypotheses().size(),
            ag.hypothesis_engine().evidence_count_total(),
            ag.hypothesis_engine().pending_predictions().size(),
            ag.dynamic_objectives().size(),
            ag.continual_bank().records().size(),
            ms,
        });
      }
    }
  }

  // Check boundedness invariants
  const auto& h_last = horizon.back();
  const bool hyp_bounded = h_last.hyp_count <= 16;
  const bool pending_bounded = h_last.pending_count <= 64;
  const bool dyn_obj_bounded = h_last.dyn_obj_count <= 64;

  // Part C: Diagnostic OFF vs TRACE overhead & bitwise side-effect audit (60 steps)
  bool diag_bitwise_equal = true;
  double time_off_ms = 0.0;
  double time_trace_ms = 0.0;
  std::size_t trace_events_emitted = 0;
  {
    RedQueenAgent ag_off(make_cfg(632403ULL));
    RedQueenAgent ag_tr(make_cfg(632403ULL));
    diag::DiagConfig dcfg;
    dcfg.global_level = diag::DiagLevel::TRACE;
    dcfg.sink = diag::OutputSink::MemoryRing;
    dcfg.record_state_deltas = true;
    diag::DiagnosticSession sess(dcfg);
    ag_tr.attach_diagnostics(&sess);

    std::vector<DeliberationResult> offs, trs;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 60; ++i) {
      const double t = 0.21 * static_cast<double>(i);
      Vector obs = make_vec({std::sin(t), std::cos(t), 0.5 * std::sin(2.0 * t), -0.4 * std::cos(t)});
      DeliberationInput in;
      in.observation = obs;
      in.target = (i % 5 == 4) ? Vector{} : rule_A(obs);
      in.goal_obs = make_vec({0.8, 0.2, -0.3, 0.4});
      offs.push_back(ag_off.deliberate_step(in));
    }
    time_off_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 60; ++i) {
      const double t = 0.21 * static_cast<double>(i);
      Vector obs = make_vec({std::sin(t), std::cos(t), 0.5 * std::sin(2.0 * t), -0.4 * std::cos(t)});
      DeliberationInput in;
      in.observation = obs;
      in.target = (i % 5 == 4) ? Vector{} : rule_A(obs);
      in.goal_obs = make_vec({0.8, 0.2, -0.3, 0.4});
      trs.push_back(ag_tr.deliberate_step(in));
    }
    time_trace_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    trace_events_emitted = sess.events_snapshot().size();
    ag_tr.detach_diagnostics();

    for (std::size_t i = 0; i < offs.size(); ++i) {
      if (!vec_bit_exact(offs[i].output_prediction, trs[i].output_prediction) ||
          !vec_bit_exact(offs[i].baseline_prediction, trs[i].baseline_prediction) ||
          !vec_bit_exact(offs[i].strategy_gains, trs[i].strategy_gains) ||
          !vec_bit_exact(offs[i].planned_action, trs[i].planned_action) ||
          !double_bit_exact(offs[i].reasoning_confidence, trs[i].reasoning_confidence) ||
          offs[i].reasoning_pending_pred_id != trs[i].reasoning_pending_pred_id ||
          offs[i].decision_trace.winning_hypothesis_id != trs[i].decision_trace.winning_hypothesis_id) {
        diag_bitwise_equal = false;
        break;
      }
    }
  }

  // Part D: Reasoning trace overhead (record_decision_trace = false vs true, 60 steps)
  double trace_flag_off_ms = 0.0;
  double trace_flag_on_ms = 0.0;
  bool trace_flag_bitwise_equal = true;
  {
    RedQueenAgent ag_a(make_cfg(632404ULL));
    RedQueenAgent ag_b(make_cfg(632404ULL));
    std::vector<DeliberationResult> ra, rb;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 60; ++i) {
      const double t = 0.21 * static_cast<double>(i);
      Vector obs = make_vec({std::sin(t), std::cos(t), 0.5 * std::sin(2.0 * t), -0.4 * std::cos(t)});
      DeliberationInput in;
      in.observation = obs;
      in.target = rule_A(obs);
      in.record_decision_trace = false;
      ra.push_back(ag_a.deliberate_step(in));
    }
    trace_flag_off_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 60; ++i) {
      const double t = 0.21 * static_cast<double>(i);
      Vector obs = make_vec({std::sin(t), std::cos(t), 0.5 * std::sin(2.0 * t), -0.4 * std::cos(t)});
      DeliberationInput in;
      in.observation = obs;
      in.target = rule_A(obs);
      in.record_decision_trace = true;
      rb.push_back(ag_b.deliberate_step(in));
    }
    trace_flag_on_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    for (std::size_t i = 0; i < ra.size(); ++i) {
      if (!vec_bit_exact(ra[i].output_prediction, rb[i].output_prediction) ||
          !vec_bit_exact(ra[i].strategy_gains, rb[i].strategy_gains) ||
          !vec_bit_exact(ra[i].planned_action, rb[i].planned_action)) {
        trace_flag_bitwise_equal = false;
        break;
      }
    }
  }

  const std::string out_path =
      (argc >= 2 && argv[1] != nullptr && argv[1][0] != '\0')
          ? std::string(argv[1])
          : (resolve_logs_dir() + "trace_resource_audit.json");
  std::ofstream out(out_path);
  out << std::fixed << std::setprecision(4)
      << "{\n"
      << "  \"audit\": \"stage6_3_2_4_trace_and_resource_audit\",\n"
      << "  \"trace_15_links\": {\n"
      << "    \"links_present\": " << links_present << ",\n"
      << "    \"total_links\": 15,\n"
      << "    \"validator_passed\": " << (trace_passes_validator ? "true" : "false") << ",\n"
      << "    \"validator_error\": \"" << trace_val_err << "\",\n"
      << "    \"checks\": {\n"
      << link_report
      << "      \"all_15_valid\": " << (all_15_valid ? "true" : "false") << "\n"
      << "    },\n"
      << "    \"snapshot\": " << trace_snapshot_json << "\n"
      << "  },\n"
      << "  \"resource_horizon_400_steps\": [\n";
  for (std::size_t i = 0; i < horizon.size(); ++i) {
    const auto& h = horizon[i];
    out << "    {\"step\":" << h.step
        << ",\"tracked_bytes\":" << h.tracked_bytes
        << ",\"os_rss_kb\":" << h.rss_kb
        << ",\"hyp_count\":" << h.hyp_count
        << ",\"ev_total\":" << h.ev_total
        << ",\"pending_count\":" << h.pending_count
        << ",\"dyn_obj_count\":" << h.dyn_obj_count
        << ",\"cl_records\":" << h.cl_records
        << ",\"step_ms\":" << h.step_ms
        << "}" << (i + 1 < horizon.size() ? "," : "") << "\n";
  }
  out << "  ],\n"
      << "  \"container_bounds\": {\n"
      << "    \"hyp_bounded_le_16\": " << (hyp_bounded ? "true" : "false") << ",\n"
      << "    \"pending_bounded_le_64\": " << (pending_bounded ? "true" : "false") << ",\n"
      << "    \"dyn_obj_bounded_le_64\": " << (dyn_obj_bounded ? "true" : "false") << "\n"
      << "  },\n"
      << "  \"diagnostic_side_effects\": {\n"
      << "    \"off_vs_trace_bitwise_equal\": " << (diag_bitwise_equal ? "true" : "false") << ",\n"
      << "    \"time_off_60steps_ms\": " << time_off_ms << ",\n"
      << "    \"time_trace_60steps_ms\": " << time_trace_ms << ",\n"
      << "    \"overhead_pct\": " << ((time_off_ms > 1e-6) ? 100.0 * (time_trace_ms - time_off_ms) / time_off_ms : 0.0) << ",\n"
      << "    \"events_emitted\": " << trace_events_emitted << "\n"
      << "  },\n"
      << "  \"decision_trace_flag_overhead\": {\n"
      << "    \"off_vs_on_bitwise_equal\": " << (trace_flag_bitwise_equal ? "true" : "false") << ",\n"
      << "    \"time_flag_off_60steps_ms\": " << trace_flag_off_ms << ",\n"
      << "    \"time_flag_on_60steps_ms\": " << trace_flag_on_ms << ",\n"
      << "    \"overhead_pct\": " << ((trace_flag_off_ms > 1e-6) ? 100.0 * (trace_flag_on_ms - trace_flag_off_ms) / trace_flag_off_ms : 0.0) << "\n"
      << "  }\n"
      << "}\n";

  std::cout << "Trace 15-link check: " << links_present << "/15 (validator="
            << (trace_passes_validator ? "PASS" : "FAIL") << ")\n";
  std::cout << "Container bounds (400 steps): hyp=" << h_last.hyp_count
            << "/16 pending=" << h_last.pending_count
            << "/64 dyn_obj=" << h_last.dyn_obj_count
            << "/64 cl_rec=" << h_last.cl_records
            << " rss=" << h_last.rss_kb << "KB\n";
  std::cout << "Diag OFF==TRACE bitwise: " << (diag_bitwise_equal ? "PASS" : "FAIL")
            << " (off=" << time_off_ms << "ms trace=" << time_trace_ms << "ms)\n";
  std::cout << "TraceFlag OFF==ON bitwise: " << (trace_flag_bitwise_equal ? "PASS" : "FAIL")
            << " (off=" << trace_flag_off_ms << "ms on=" << trace_flag_on_ms << "ms)\n";
  std::cout << "Saved: " << out_path << "\n";
  return (all_15_valid && hyp_bounded && pending_bounded && dyn_obj_bounded &&
          diag_bitwise_equal && trace_flag_bitwise_equal)
             ? 0
             : 1;
}
