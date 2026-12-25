#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/diag/diagnostics.hpp"
#include "redqueen/diag/replay.hpp"
#include "redqueen/diag/state_inspector.hpp"
#include "redqueen/engine/red_queen_agent.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace redqueen;
using namespace redqueen::diag;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name, const std::string& detail = "") {
  if (cond) {
    ++g_passed;
    std::cout << "[PASS] " << name << '\n';
  } else {
    ++g_failed;
    std::cout << "[FAIL] " << name << (detail.empty() ? "" : (" :: " + detail)) << '\n';
  }
}

std::string temp_path(const std::string& filename) {
  return "/tmp/rq_diag_test_" + filename;
}

void remove_if_exists(const std::string& p) {
  std::error_code ec;
  std::filesystem::remove(p, ec);
}

engine::RedQueenConfig make_test_cfg(std::uint64_t seed = 202642ULL) {
  engine::RedQueenConfig cfg;
  cfg.obs_dim = 4;
  cfg.target_dim = 4;
  cfg.latent_dim = 12;
  cfg.action_dim = 2;
  cfg.vsa_dim = 512;
  cfg.wm_slots = 6;
  cfg.wm_dim = 12;
  cfg.spike_hidden_dim = 24;
  cfg.pc_hidden_dim = 16;
  cfg.wm_det_dim = 16;
  cfg.wm_stoch_dim = 6;
  cfg.meta_init_rep_dim = 4;
  cfg.meta_max_rep_dim = 16;
  cfg.seed = seed;
  return cfg;
}

engine::DeliberationInput make_step_input(std::size_t t, bool with_goal = false) {
  engine::DeliberationInput in;
  const double x = static_cast<double>(t) * 0.15;
  in.observation = math::Vector(4, 0.0);
  in.observation[0] = std::sin(x);
  in.observation[1] = std::cos(x);
  in.observation[2] = std::sin(0.5 * x);
  in.observation[3] = 0.25 * std::cos(1.3 * x);
  in.target = math::Vector(4, 0.0);
  in.target[0] = std::sin(x + 0.15);
  in.target[1] = std::cos(x + 0.15);
  in.target[2] = 0.5 * (in.observation[0] + in.observation[2]);
  in.target[3] = 0.3 * in.observation[1] * in.observation[2];
  in.dt = 0.1;
  in.base_lr = 0.04;
  in.enable_plasticity = true;
  if (with_goal) {
    in.goal_obs = math::Vector(4, 0.0);
    in.goal_obs[0] = 0.8;
    in.goal_obs[1] = -0.5;
  }
  return in;
}

void test_levels_filtering_and_reconfig() {
  DiagnosticSession ds;
  DiagConfig cfg;
  cfg.global_level = DiagLevel::WARN;
  cfg.experiment_id = "test_filter";
  cfg.sink = OutputSink::MemoryRing;
  cfg.set_subsystem_level(Subsystem::Planning, DiagLevel::TRACE);
  cfg.set_category_enabled(EventCategory::MemoryOp, false);
  auto fp = core::ExperimentFingerprint::capture("diag_test", "cfg", "", {1});
  check(ds.begin_session(cfg, fp, 1), "levels: session started");

  const auto e1 = ds.emit_event(DiagLevel::INFO, Subsystem::Core, EventCategory::Execution, "core.info");
  const auto e2 = ds.emit_event(DiagLevel::WARN, Subsystem::Core, EventCategory::Execution, "core.warn");
  const auto e3 = ds.emit_event(DiagLevel::TRACE, Subsystem::Planning, EventCategory::Execution, "plan.trace");
  const auto e4 = ds.emit_event(DiagLevel::ERROR, Subsystem::Memory, EventCategory::MemoryOp, "mem.blocked");
  check(e1 == 0 && e2 != 0 && e3 != 0 && e4 == 0,
        "levels: global, per-subsystem override, and category mask filtering");

  // Runtime reconfiguration
  ds.set_global_level(DiagLevel::TRACE);
  ds.set_category_enabled(EventCategory::MemoryOp, true);
  ds.set_verbosity(0);
  const auto e5 = ds.emit_event(DiagLevel::TRACE, Subsystem::Memory, EventCategory::MemoryOp,
                                "mem.allowed", "OK", "k", "v", std::string(300, 'a'), "{\"d\":1}");
  auto evs = ds.events_snapshot();
  check(e5 != 0 && evs.size() == 3 && evs.back().state_delta_json.empty() &&
            evs.back().payload_json.size() < 200,
        "levels: runtime reconfig and compact verbosity truncation");
  ds.end_session();
}

void test_trace_tree_reconstruction() {
  DiagnosticSession ds;
  DiagConfig cfg;
  cfg.global_level = DiagLevel::TRACE;
  cfg.experiment_id = "test_tree";
  cfg.sink = OutputSink::MemoryRing;
  auto fp = core::ExperimentFingerprint::capture("diag_test", "cfg", "", {2});
  ds.begin_session(cfg, fp, 2);

  std::uint64_t root_id = 0;
  std::uint64_t child_id = 0;
  {
    ScopedTrace root(&ds, Subsystem::Core, DiagLevel::INFO, EventCategory::Execution, "root_op");
    root_id = root.trace_id();
    {
      ScopedTrace child(&ds, Subsystem::Planning, DiagLevel::DEBUG, EventCategory::Execution, "child_op");
      child_id = child.trace_id();
      ds.emit_event(DiagLevel::TRACE, Subsystem::Planning, EventCategory::Decision, "leaf_ev");
    }
  }
  // Unrelated span
  {
    ScopedTrace other(&ds, Subsystem::Memory, DiagLevel::INFO, EventCategory::MemoryOp, "other_op");
    (void)other;
  }

  const auto tree = ds.reconstruct_trace_tree(root_id);
  bool saw_root = false, saw_child = false, saw_leaf = false, saw_other = false;
  for (const auto& ev : tree) {
    if (ev.trace_id == root_id) saw_root = true;
    if (ev.trace_id == child_id && ev.parent_trace_id == root_id) saw_child = true;
    if (ev.event_type == "leaf_ev" && ev.parent_trace_id == child_id) saw_leaf = true;
    if (ev.event_type == "other_op.begin") saw_other = true;
  }
  check(saw_root && saw_child && saw_leaf && !saw_other,
        "tracing: hierarchical trace_id/parent_trace_id reconstruction");
  ds.end_session();
}

void test_state_inspector_readonly_and_diff() {
  engine::RedQueenAgent agent(make_test_cfg(99));
  const auto snap0 = CognitiveStateInspector::capture(agent, 0);
  const auto snap0_repeat = CognitiveStateInspector::capture(agent, 0);
  check(snap0.snapshot_hash == snap0_repeat.snapshot_hash &&
            CognitiveStateInspector::diff(snap0, snap0_repeat).identical(),
        "inspector: read-only snapshot is deterministic and does not mutate state");

  StateHistoryBuffer hist(3);
  hist.push(snap0);
  for (std::size_t t = 0; t < 4; ++t) {
    agent.deliberate_step(make_step_input(t, false));
    hist.push(CognitiveStateInspector::capture(agent, t + 1));
  }
  const auto snap_end = hist.latest();
  const auto diff = CognitiveStateInspector::diff(snap0, snap_end);
  check(hist.size() == 3 && !diff.identical() && diff.changed_count() >= 5,
        "inspector: bounded history ring and meaningful before/after state diff");
}

void test_subsystem_integration_and_decision_trace() {
  const std::string log_path = temp_path("integration.jsonl");
  remove_if_exists(log_path);

  DiagnosticSession ds;
  DiagConfig cfg;
  cfg.global_level = DiagLevel::TRACE;
  cfg.experiment_id = "test_integration";
  cfg.sink = OutputSink::MemoryAndJsonl;
  cfg.jsonl_path = log_path;
  cfg.prevent_overwrite = true;
  auto fp = core::ExperimentFingerprint::capture("diag_test", "cfg", "", {202642});
  check(ds.begin_session(cfg, fp, 202642), "integration: JSONL session opened");

  engine::RedQueenAgent agent(make_test_cfg(202642));
  agent.attach_diagnostics(&ds);
  for (std::size_t t = 0; t < 6; ++t) {
    agent.deliberate_step(make_step_input(t, t == 5));
  }
  double math_val = 0.0;
  agent.solve_math("3 + 4 * 2", math_val);
  agent.register_relation("A", "LINKS", "B");
  agent.consolidate(2, 0.02);
  agent.plan_autonomous_subgoals(make_step_input(0).observation,
                                 make_step_input(5, true).goal_obs, 4, -1.0, 1.0, 0.1);
  agent.detach_diagnostics();
  ds.end_session("COMPLETED");

  const auto evs = ds.events_snapshot();
  bool has_input = false, has_pred = false, has_mem = false, has_learn = false;
  bool has_dec_meta = false, has_dec_plan = false, has_goal = false, has_delta = false;
  for (const auto& e : evs) {
    if (e.event_type == "input.received") has_input = true;
    if (e.event_type == "prediction.fused" && e.evidence_origin == EvidenceOrigin::Computed) has_pred = true;
    if (e.category == EventCategory::MemoryOp) has_mem = true;
    if (e.category == EventCategory::LearningUpdate) has_learn = true;
    if (e.category == EventCategory::Decision && e.subsystem == Subsystem::Metacognition) has_dec_meta = true;
    if (e.category == EventCategory::Decision && e.subsystem == Subsystem::Planning) has_dec_plan = true;
    if (e.subsystem == Subsystem::GoalManagement) has_goal = true;
    if (e.event_type == "span.end" && !e.state_delta_json.empty()) has_delta = true;
  }
  check(has_input && has_pred && has_mem && has_learn && has_dec_meta && has_dec_plan &&
            has_goal && has_delta && std::abs(math_val - 11.0) < 1e-9,
        "integration: all cognitive subsystems, decision traces, and state deltas recorded");

  const auto val = DiagnosticSession::validate_jsonl_log(log_path, fp.source_hash, "test_integration", true);
  check(val.valid && val.total_records > 20, "jsonl: valid chain-checksummed integration log");

  // Save a clean representative sample trace for documentation inspection
  std::error_code ec;
  std::filesystem::copy_file(log_path, "/tmp/rq_sample_diag_trace.jsonl",
                             std::filesystem::copy_options::overwrite_existing, ec);
  remove_if_exists(log_path);
}

void test_error_tracking_and_epistemic_guard() {
  DiagnosticSession ds;
  DiagConfig cfg;
  cfg.global_level = DiagLevel::ERROR;
  cfg.experiment_id = "test_errors";
  cfg.sink = OutputSink::MemoryRing;
  auto fp = core::ExperimentFingerprint::capture("diag_test", "cfg", "", {7});
  ds.begin_session(cfg, fp, 7);

  engine::RedQueenAgent agent(make_test_cfg(7));
  agent.attach_diagnostics(&ds);
  bool threw = false;
  try {
    engine::DeliberationInput bad;
    bad.observation = math::Vector(2, 0.0);  // wrong dim (expected 4)
    agent.deliberate_step(bad);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  agent.detach_diagnostics();

  const auto errs = ds.errors_snapshot();
  check(threw && errs.size() == 1 && errs[0].category == ErrorCategory::DimensionMismatch &&
            errs[0].status == ErrorStatus::ObservedFailure,
        "errors: captured before rethrow without swallowing exception");

  const bool blocked = ds.update_error_status(errs[0].error_id, ErrorStatus::ConfirmedRootCause, "");
  const bool allowed = ds.update_error_status(errs[0].error_id, ErrorStatus::ConfirmedRootCause,
                                              "Unit test passed bad.observation.size()==2 vs cfg.obs_dim==4");
  ErrorRecord updated;
  ds.get_error(errs[0].error_id, updated);
  check(!blocked && allowed && updated.status == ErrorStatus::ConfirmedRootCause,
        "errors: ConfirmedRootCause requires non-empty supporting evidence");

  const auto eid2 = ds.record_error(ErrorCategory::InvariantViolation, Subsystem::Core, __FILE__,
                                    __LINE__, __func__, "ok", "bad", "{}", {"unknown"},
                                    ErrorStatus::ConfirmedRootCause, "");
  ErrorRecord downgraded;
  ds.get_error(eid2, downgraded);
  check(downgraded.status == ErrorStatus::SuspectedCause,
        "errors: empty-evidence ConfirmedRootCause on creation downgraded to SuspectedCause");
  ds.end_session();
}

void test_jsonl_integrity_and_tamper_detection() {
  const std::string p = temp_path("integrity.jsonl");
  remove_if_exists(p);

  auto fp = core::ExperimentFingerprint::capture("diag_test", "cfg", "", {11});
  {
    DiagnosticSession ds;
    DiagConfig cfg;
    cfg.global_level = DiagLevel::INFO;
    cfg.experiment_id = "integrity_exp";
    cfg.sink = OutputSink::JsonlFile;
    cfg.jsonl_path = p;
    cfg.prevent_overwrite = true;
    check(ds.begin_session(cfg, fp, 11), "integrity: initial file created");
    ds.emit_event(DiagLevel::INFO, Subsystem::Core, EventCategory::Execution, "ev1", "OK", "a", "b");
    ds.emit_event(DiagLevel::INFO, Subsystem::Core, EventCategory::Execution, "ev2", "OK", "c", "d");
    ds.end_session("COMPLETED");
  }

  // Overwrite protection check
  {
    DiagnosticSession ds2;
    DiagConfig cfg2;
    cfg2.global_level = DiagLevel::INFO;
    cfg2.experiment_id = "integrity_exp";
    cfg2.sink = OutputSink::JsonlFile;
    cfg2.jsonl_path = p;
    cfg2.prevent_overwrite = true;
    std::string err;
    check(!ds2.begin_session(cfg2, fp, 11, &err), "integrity: prevent_overwrite refused clobbering");
  }

  // Wrong source_hash & experiment_id detection
  const auto bad_sh = DiagnosticSession::validate_jsonl_log(p, "deadbeef00000000", "integrity_exp", true);
  const auto bad_exp = DiagnosticSession::validate_jsonl_log(p, fp.source_hash, "other_exp", true);
  check(!bad_sh.valid && bad_sh.mixed_source_hash && !bad_exp.valid && bad_exp.mixed_experiment_id,
        "integrity: detects mismatched source_hash and experiment_id");

  // Tamper content & confirm checksum mismatch
  std::ifstream ifs(p);
  std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  ifs.close();

  const std::string p_tamper = temp_path("tampered.jsonl");
  std::string tampered = content;
  const auto pos = tampered.find("\"ev1\"");
  if (pos != std::string::npos) tampered[pos + 3] = '9';
  {
    std::ofstream ofs(p_tamper, std::ios::binary | std::ios::trunc);
    ofs << tampered;
  }
  const auto vt = DiagnosticSession::validate_jsonl_log(p_tamper, fp.source_hash, "integrity_exp", true);
  check(!vt.valid && vt.bad_checksum_line > 0, "integrity: detects bit-flip/content tampering");

  // Truncate footer & confirm detection
  const std::string p_trunc = temp_path("truncated.jsonl");
  const auto last_nl = content.rfind('\n', content.size() - 2);
  {
    std::ofstream ofs(p_trunc, std::ios::binary | std::ios::trunc);
    ofs << content.substr(0, last_nl + 1);
  }
  const auto vr = DiagnosticSession::validate_jsonl_log(p_trunc, fp.source_hash, "integrity_exp", true);
  check(!vr.valid && vr.missing_footer && vr.truncated, "integrity: detects missing footer / truncation");

  remove_if_exists(p);
  remove_if_exists(p_tamper);
  remove_if_exists(p_trunc);
}

void test_resource_limits_and_capped_chain_validity() {
  const std::string p = temp_path("capped.jsonl");
  remove_if_exists(p);

  DiagnosticSession ds;
  DiagConfig cfg;
  cfg.global_level = DiagLevel::TRACE;
  cfg.experiment_id = "cap_exp";
  cfg.sink = OutputSink::MemoryAndJsonl;
  cfg.jsonl_path = p;
  cfg.max_ring_events = 10;
  cfg.max_file_bytes = 2048;
  cfg.max_payload_bytes = 64;
  auto fp = core::ExperimentFingerprint::capture("diag_test", "cfg", "", {13});
  ds.begin_session(cfg, fp, 13);

  for (int i = 0; i < 40; ++i) {
    ds.emit_event(DiagLevel::INFO, Subsystem::Core, EventCategory::Execution,
                  "spam_" + std::to_string(i), "OK", "in", "out", std::string(200, 'x'));
  }
  ds.end_session("COMPLETED");

  const auto evs = ds.events_snapshot();
  const auto val = DiagnosticSession::validate_jsonl_log(p, fp.source_hash, "cap_exp", true);
  check(evs.size() == 10 && ds.dropped_ring_events() == 30 && ds.dropped_file_events() > 0 &&
            evs.back().payload_json.find("[truncated]") != std::string::npos && val.valid,
        "limits: bounded ring, file cap, payload truncation, and unbroken chain checksum");
  remove_if_exists(p);
}

void test_concurrent_thread_safety() {
  const std::string p = temp_path("concurrent.jsonl");
  remove_if_exists(p);

  DiagnosticSession ds;
  DiagConfig cfg;
  cfg.global_level = DiagLevel::TRACE;
  cfg.experiment_id = "conc_exp";
  cfg.sink = OutputSink::MemoryAndJsonl;
  cfg.jsonl_path = p;
  cfg.max_ring_events = 4096;
  auto fp = core::ExperimentFingerprint::capture("diag_test", "cfg", "", {17});
  ds.begin_session(cfg, fp, 17);

  constexpr int kThreads = 6;
  constexpr int kPerThread = 40;
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      for (int i = 0; i < kPerThread; ++i) {
        ScopedTrace sp(&ds, Subsystem::Core, DiagLevel::INFO, EventCategory::Execution,
                       "worker_step", "t=" + std::to_string(t));
        ds.emit_event(DiagLevel::DEBUG, Subsystem::Prediction, EventCategory::Execution,
                      "worker_ev", "OK", "i=" + std::to_string(i));
      }
    });
  }
  for (auto& th : threads) th.join();
  ds.end_session("COMPLETED");

  const auto val = DiagnosticSession::validate_jsonl_log(p, fp.source_hash, "conc_exp", true);
  const std::size_t expected_events = static_cast<std::size_t>(kThreads * kPerThread * 3);
  check(val.valid && ds.events_snapshot().size() == expected_events,
        "concurrency: 6 threads, zero lost events, valid JSONL checksum chain");
  remove_if_exists(p);
}

void test_deterministic_replay_and_divergence() {
  const std::string rp = temp_path("replay.jsonl");
  remove_if_exists(rp);

  auto fp = core::ExperimentFingerprint::capture("diag_test", "cfg", "", {202699});
  engine::RedQueenAgent agent(make_test_cfg(202699));
  ReplayRecorder rec;
  rec.begin("replay_exp", fp, agent);
  for (std::size_t t = 0; t < 12; ++t) {
    const auto in = make_step_input(t, t == 6);
    const auto res = agent.deliberate_step(in);
    rec.record_step(in, res, agent);
  }
  std::string err;
  check(rec.save_jsonl(rp, true, &err), "replay: saved deterministic trace JSONL", err);

  ReplayTrace loaded;
  check(ReplayRecorder::load_jsonl(rp, loaded, &err) && loaded.checksum_verified,
        "replay: loaded trace and verified checksum chain", err);

  const auto rep_ok = ReplayRunner::replay(loaded, &fp, 0.0, nullptr);
  check(rep_ok.reproduced && rep_ok.environment_matched && rep_ok.initial_state_matched &&
            rep_ok.max_prediction_diff == 0.0 && rep_ok.max_action_diff == 0.0,
        "replay: bit-exact reproduction of state hashes, predictions, and actions",
        rep_ok.divergence_detail);

  // Deliberately perturb one recorded input -> must detect exact divergence step
  ReplayTrace mutated = loaded;
  mutated.steps[5].input.observation[0] += 0.1;
  DiagnosticSession ddiv;
  DiagConfig dcfg;
  dcfg.global_level = DiagLevel::ERROR;
  ddiv.begin_session(dcfg, fp, 202699);
  const auto rep_bad = ReplayRunner::replay(mutated, &fp, 0.0, &ddiv);
  check(!rep_bad.reproduced && rep_bad.first_divergent_step == 5 &&
            !ddiv.errors_snapshot().empty() &&
            ddiv.errors_snapshot()[0].category == ErrorCategory::ReplayDivergence,
        "replay: detects exact first divergent step and logs ReplayDivergence error");
  ddiv.end_session();

  // Deliberately alter seed -> must detect initial_state_hash or step divergence
  ReplayTrace bad_seed = loaded;
  bad_seed.manifest.agent_config.seed += 1;
  const auto rep_seed = ReplayRunner::replay(bad_seed, &fp, 0.0, nullptr);
  check(!rep_seed.reproduced, "replay: detects altered seed divergence");

  remove_if_exists(rp);
}

void test_performance_and_determinism_benchmark() {
  struct ModeSpec {
    const char* name;
    bool attach;
    DiagLevel level;
  };
  const std::vector<ModeSpec> modes = {
      {"OFF_DETACHED", false, DiagLevel::OFF},
      {"OFF", true, DiagLevel::OFF},
      {"ERROR", true, DiagLevel::ERROR},
      {"INFO", true, DiagLevel::INFO},
      {"DEBUG", true, DiagLevel::DEBUG},
      {"TRACE", true, DiagLevel::TRACE},
  };

  constexpr std::size_t kSteps = 60;
  auto fp = core::ExperimentFingerprint::capture("diag_bench", "cfg", "", {202677});
  double base_ms = 0.0;
  std::string ref_hash;
  math::Vector ref_pred;
  math::Vector ref_act;
  bool all_exact = true;

  std::cout << "\n=== DIAGNOSTIC OVERHEAD & DETERMINISM BENCHMARK (" << kSteps << " deliberate_steps) ===\n";
  std::cout << std::fixed << std::setprecision(3);

  for (const auto& m : modes) {
    const std::string bp = temp_path(std::string("bench_") + m.name + ".jsonl");
    remove_if_exists(bp);

    DiagnosticSession ds;
    if (m.attach) {
      DiagConfig cfg;
      cfg.global_level = m.level;
      cfg.experiment_id = std::string("bench_") + m.name;
      cfg.sink = (m.level == DiagLevel::OFF) ? OutputSink::None : OutputSink::MemoryAndJsonl;
      cfg.jsonl_path = bp;
      cfg.max_ring_events = 16384;
      cfg.max_file_bytes = 32u * 1024u * 1024u;
      ds.begin_session(cfg, fp, 202677);
    }

    engine::RedQueenAgent agent(make_test_cfg(202677));
    if (m.attach) agent.attach_diagnostics(&ds);

    const auto t0 = std::chrono::steady_clock::now();
    engine::DeliberationResult last_res;
    for (std::size_t t = 0; t < kSteps; ++t) {
      last_res = agent.deliberate_step(make_step_input(t, t % 15 == 10));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const auto snap = CognitiveStateInspector::capture(agent, kSteps);
    if (m.attach) {
      agent.detach_diagnostics();
      ds.end_session("COMPLETED");
    }

    if (ref_hash.empty()) {
      base_ms = ms;
      ref_hash = snap.snapshot_hash;
      ref_pred = last_res.output_prediction;
      ref_act = last_res.planned_action;
    } else {
      bool match = (snap.snapshot_hash == ref_hash) &&
                   (last_res.output_prediction.size() == ref_pred.size()) &&
                   (last_res.planned_action.size() == ref_act.size());
      if (match) {
        for (std::size_t i = 0; i < ref_pred.size(); ++i) {
          if (last_res.output_prediction[i] != ref_pred[i]) match = false;
        }
        for (std::size_t i = 0; i < ref_act.size(); ++i) {
          if (last_res.planned_action[i] != ref_act[i]) match = false;
        }
      }
      if (!match) all_exact = false;
    }

    const double overhead_pct = (base_ms > 1e-6) ? ((ms - base_ms) / base_ms) * 100.0 : 0.0;
    std::cout << "BENCH level=" << m.name
              << " wall_ms=" << ms
              << " overhead_pct=" << overhead_pct
              << " events=" << (m.attach ? ds.events_snapshot().size() : 0)
              << " ring_bytes=" << (m.attach ? ds.approx_ring_memory_bytes() : 0)
              << " file_bytes=" << (m.attach ? ds.bytes_written_to_file() : 0)
              << " state_hash=" << snap.snapshot_hash
              << " exact_parity=" << (snap.snapshot_hash == ref_hash ? "true" : "false")
              << '\n';
    remove_if_exists(bp);
  }
  std::cout << "=== END BENCHMARK ===\n\n";
  check(all_exact, "determinism: bit-exact identical state hash, predictions, and actions across ALL diag levels");
}

}  // namespace

int main() {
  std::cout << "=== RED QUEEN DIAGNOSTIC INFRASTRUCTURE TEST SUITE ===\n";
  test_levels_filtering_and_reconfig();
  test_trace_tree_reconstruction();
  test_state_inspector_readonly_and_diff();
  test_subsystem_integration_and_decision_trace();
  test_error_tracking_and_epistemic_guard();
  test_jsonl_integrity_and_tamper_detection();
  test_resource_limits_and_capped_chain_validity();
  test_concurrent_thread_safety();
  test_deterministic_replay_and_divergence();
  test_performance_and_determinism_benchmark();

  const auto mem = core::MemoryTracker::instance().snapshot();
  std::cout << "Memory check (" << core::MemoryTracker::tracking_scope()
            << "): tracked_live_bytes=" << mem.tracked_live_bytes
            << " tracked_peak_bytes=" << mem.tracked_peak_bytes << '\n';
  check(mem.tracked_live_bytes == 0,
        "memory: zero tracked AlignedBuffer leaks (excludes STL heap)");

  std::cout << "Summary: " << g_passed << " passed, " << g_failed << " failed\n";
  return (g_failed == 0) ? 0 : 1;
}
