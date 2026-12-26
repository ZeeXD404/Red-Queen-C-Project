#include "redqueen/arch/cognitive_contracts.hpp"
#include "redqueen/control/cognitive_controller.hpp"
#include "redqueen/core/fingerprint.hpp"
#include "redqueen/core/memory_arena.hpp"
#include "redqueen/math/linalg.hpp"
#include "redqueen/math/tensor.hpp"
#include "redqueen/memory/associative_memory.hpp"
#include "redqueen/memory/working_memory.hpp"
#include "redqueen/neural/cfc_cell.hpp"
#include "redqueen/neural/eprop_rnn.hpp"
#include "redqueen/neural/predictive_coding.hpp"
#include "redqueen/simulation/world_model.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace redqueen;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& label, const std::string& detail = "") {
  if (cond) {
    ++g_pass;
    std::cout << "[PASS] " << label;
  } else {
    ++g_fail;
    std::cout << "[FAIL] " << label;
  }
  if (!detail.empty()) {
    std::cout << " :: " << detail;
  }
  std::cout << "\n";
}

bool throws_invalid(const auto& fn) {
  try {
    fn();
    return false;
  } catch (const std::invalid_argument&) {
    return true;
  }
}

void test_self_evaluator_invalid_state() {
  control::SelfEvaluator eval(0.1, 2.5);
  arch::CognitiveState valid;
  valid.latent = math::Vector(4, 0.2);
  valid.prediction = math::Vector(2, 0.1);
  valid.error = math::Vector(2, 0.1);
  valid.free_energy = 0.01;

  // Warm up with normal samples
  for (int i = 0; i < 6; ++i) {
    (void)eval.evaluate(valid);
  }
  // Valid surprise spike should STILL allow learning and increase LR
  arch::CognitiveState spike = valid;
  spike.error = math::Vector(2, 1.5);
  spike.free_energy = 2.25;
  const auto rep_spike = eval.evaluate(spike);
  const auto sig_spike = eval.suggest_plasticity(rep_spike, 0.05);
  check(rep_spike.state_valid && rep_spike.anomaly_detected && sig_spike.learning_rate > 0.05,
        "F07_selfeval_valid_surprise_increases_lr",
        "state_valid=" + std::to_string(rep_spike.state_valid) +
            " lr=" + std::to_string(sig_spike.learning_rate));

  // Invalid NaN state MUST NOT increase LR and MUST disable consolidation
  arch::CognitiveState bad = valid;
  bad.error[0] = std::numeric_limits<double>::quiet_NaN();
  bad.free_energy = std::numeric_limits<double>::quiet_NaN();
  const auto rep_bad = eval.evaluate(bad);
  const auto sig_bad = eval.suggest_plasticity(rep_bad, 0.05);
  check(!rep_bad.state_valid && !rep_bad.anomaly_detected &&
            sig_bad.learning_rate == 0.0 && !sig_bad.consolidate_enabled && sig_bad.is_valid(),
        "F07_selfeval_nan_state_rejects_learning",
        "state_valid=" + std::to_string(rep_bad.state_valid) +
            " lr=" + std::to_string(sig_bad.learning_rate) +
            " consolidate=" + std::to_string(sig_bad.consolidate_enabled));

  // Ensure invalid state did NOT poison running EMA stats for subsequent valid states
  const auto rep_after = eval.evaluate(valid);
  check(std::isfinite(rep_after.mean_prediction_error) &&
            std::isfinite(rep_after.calibration_error) &&
            std::isfinite(rep_after.surprise_spike),
        "F07_selfeval_state_uncorrupted_after_nan",
        "mean_err=" + std::to_string(rep_after.mean_prediction_error));

  // Invalid +Inf free_energy
  arch::CognitiveState inf_state = valid;
  inf_state.free_energy = std::numeric_limits<double>::infinity();
  const auto rep_inf = eval.evaluate(inf_state);
  const auto sig_inf = eval.suggest_plasticity(rep_inf, 0.05);
  check(sig_inf.learning_rate == 0.0 && !sig_inf.consolidate_enabled,
        "F07_selfeval_inf_state_rejects_learning",
        "lr=" + std::to_string(sig_inf.learning_rate));
}

void test_linalg_numerical_stability() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();
  const double ninf = -std::numeric_limits<double>::infinity();

  math::Vector big(2);
  big[0] = 1e200;
  big[1] = 1e200;
  const double n_big = math::l2_norm(big.span());
  check(std::isfinite(n_big) && std::abs(n_big / (1e200 * std::sqrt(2.0)) - 1.0) < 1e-12,
        "F14_l2_norm_1e200_no_overflow", "norm=" + std::to_string(n_big));

  math::Vector tiny(2);
  tiny[0] = 1e-200;
  tiny[1] = 1e-200;
  const double n_tiny = math::l2_norm(tiny.span());
  check(std::isfinite(n_tiny) && n_tiny > 0.0 &&
            std::abs(n_tiny / (1e-200 * std::sqrt(2.0)) - 1.0) < 1e-12,
        "F14_l2_norm_1e-200_no_underflow", "norm=" + std::to_string(n_tiny));

  const double c_big = math::cosine_similarity(big.span(), big.span());
  check(std::isfinite(c_big) && std::abs(c_big - 1.0) < 1e-12,
        "F14_cosine_1e200_stable", "cos=" + std::to_string(c_big));

  const double c_tiny = math::cosine_similarity(tiny.span(), tiny.span());
  check(std::isfinite(c_tiny) && std::abs(c_tiny - 1.0) < 1e-12,
        "F14_cosine_1e-200_stable", "cos=" + std::to_string(c_tiny));

  math::Vector v_nan(2, 1.0);
  v_nan[0] = nan;
  check(std::isnan(math::l2_norm(v_nan.span())), "F14_l2_norm_nan_propagates_nan");
  check(std::isnan(math::cosine_similarity(v_nan.span(), big.span())),
        "F14_cosine_nan_propagates_nan");

  math::Vector v_pinf(2, 0.0);
  v_pinf[0] = pinf;
  check(std::isinf(math::l2_norm(v_pinf.span())) && math::l2_norm(v_pinf.span()) > 0.0,
        "F14_l2_norm_pinf_is_inf");

  math::Vector v_ninf(2, 0.0);
  v_ninf[0] = ninf;
  check(std::isinf(math::l2_norm(v_ninf.span())) && math::l2_norm(v_ninf.span()) > 0.0,
        "F14_l2_norm_ninf_is_inf");

  check(throws_invalid([&]() { (void)math::clip_norm(v_nan.span(), 1.0); }),
        "F14_clip_norm_rejects_nan");
  check(throws_invalid([&]() { (void)math::clip_norm(v_pinf.span(), 1.0); }),
        "F14_clip_norm_rejects_pinf");
  check(throws_invalid([&]() { (void)math::clip_norm(v_ninf.span(), 1.0); }),
        "F14_clip_norm_rejects_ninf");

  // Finite large clip_norm must rescale cleanly without overflow
  math::Vector big_clip = big;
  const double orig_n = math::clip_norm(big_clip.span(), 5.0);
  const double clipped_n = math::l2_norm(big_clip.span());
  check(std::isfinite(orig_n) && big_clip.is_finite() && std::abs(clipped_n - 5.0) < 1e-10,
        "F14_clip_norm_1e200_rescales_cleanly", "clipped_n=" + std::to_string(clipped_n));
}

void test_subsystems_reject_nonfinite() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double pinf = std::numeric_limits<double>::infinity();
  const double ninf = -std::numeric_limits<double>::infinity();

  // 1. PredictiveCodingNetwork
  {
    neural::PredictiveCodingConfig cfg;
    cfg.layer_dims = {2, 6, 4};
    neural::PredictiveCodingNetwork pc(cfg);
    math::Vector ok_in(4, 0.5), ok_tgt(2, 0.3), pred(2, 0.0), top(4, 0.0);
    const double fe_before = pc.learn_step(ok_in, ok_tgt, 0.05);
    math::Vector bad_in = ok_in;
    bad_in[0] = nan;
    math::Vector bad_tgt = ok_tgt;
    bad_tgt[0] = pinf;
    check(throws_invalid([&]() { pc.predict(bad_in, pred); }), "F07_pc_predict_rejects_nan");
    check(throws_invalid([&]() { (void)pc.infer(bad_tgt, top); }), "F07_pc_infer_rejects_inf");
    check(throws_invalid([&]() { (void)pc.learn_step(bad_in, ok_tgt, 0.05); }),
          "F07_pc_learn_rejects_nan_in");
    check(throws_invalid([&]() { (void)pc.learn_step(ok_in, ok_tgt, nan); }),
          "F07_pc_learn_rejects_nan_lr");
    pc.predict(ok_in, pred);
    check(pred.is_finite() && std::isfinite(fe_before) && std::isfinite(pc.last_free_energy()),
          "F07_pc_state_uncorrupted");
  }

  // 2. ContinuousTimeModel
  {
    neural::ContinuousCellConfig cfg;
    cfg.input_dim = 4;
    cfg.hidden_dim = 8;
    cfg.output_dim = 2;
    neural::ContinuousTimeModel cfc(cfg);
    math::Vector ok_in(4, 0.2), ok_tgt(2, 0.1), out_s, out_p;
    cfc.step(ok_in, 0.1, out_s);
    math::Vector bad_in = ok_in;
    bad_in[1] = nan;
    check(throws_invalid([&]() { cfc.step(bad_in, 0.1, out_s); }), "F07_cfc_step_rejects_nan");
    check(throws_invalid([&]() { cfc.step(ok_in, ninf, out_s); }), "F07_cfc_step_rejects_ninf_dt");
    check(throws_invalid([&]() { (void)cfc.online_learn_step(bad_in, 0.1, ok_tgt, 0.01, 0.01); }),
          "F07_cfc_learn_rejects_nan");
    check(throws_invalid([&]() { (void)cfc.online_learn_step(ok_in, 0.1, ok_tgt, pinf, 0.0); }),
          "F07_cfc_learn_rejects_inf_lr");
    cfc.predict_output(ok_in, 0.1, out_p);
    check(out_p.is_finite() && cfc.hidden_state().is_finite(), "F07_cfc_state_uncorrupted");
  }

  // 3. EpropRecurrentNetwork
  {
    neural::EpropConfig cfg;
    cfg.input_dim = 4;
    cfg.hidden_dim = 8;
    cfg.output_dim = 2;
    neural::EpropRecurrentNetwork ep(cfg);
    math::Vector ok_in(4, 0.5), ok_tgt(2, 0.3), out_p;
    ep.step(ok_in, out_p);
    const double fr_ok = ep.last_firing_rate();
    math::Vector bad_in = ok_in;
    bad_in[2] = nan;
    math::Vector bad_tgt = ok_tgt;
    bad_tgt[0] = ninf;
    check(throws_invalid([&]() { ep.step(bad_in, out_p); }), "F07_eprop_step_rejects_nan");
    check(throws_invalid([&]() { (void)ep.learn_after_step(bad_tgt, 0.01, 0.01); }),
          "F07_eprop_learn_rejects_ninf_tgt");
    check(throws_invalid([&]() { (void)ep.step_and_learn(bad_in, ok_tgt, true, 0.01, 0.01); }),
          "F07_eprop_step_and_learn_rejects_nan");
    ep.step(ok_in, out_p);
    check(out_p.is_finite() && std::isfinite(fr_ok) && std::isfinite(ep.firing_rate_ema()),
          "F07_eprop_state_uncorrupted");
  }

  // 4. DenseAssociativeMemory + F-14 timestamp underflow
  {
    memory::DamConfig cfg;
    cfg.key_dim = 4;
    cfg.value_dim = 2;
    cfg.max_patterns = 2;
    memory::DenseAssociativeMemory dam(cfg);
    math::Vector k1(4, 0.0), k2(4, 0.0), k3(4, 0.0), v1(2, 1.0), v2(2, 2.0), v3(2, 3.0);
    k1[0] = 1.0;
    k2[1] = 1.0;
    k3[2] = 1.0;
    math::Vector bad_k = k1;
    bad_k[0] = nan;
    check(throws_invalid([&]() { (void)dam.store_episodic(bad_k, v1, 1.0, 1); }),
          "F07_dam_store_rejects_nan_key");
    check(throws_invalid([&]() { (void)dam.store_episodic(k1, v1, pinf, 1); }),
          "F07_dam_store_rejects_inf_surprise");

    // Populate with step=100 (high surprise) and step=90 (low surprise), then evict at step=50
    (void)dam.store_episodic(k1, v1, 5.0, 100);
    (void)dam.store_episodic(k2, v2, 0.1, 90);
    (void)dam.store_episodic(k3, v3, 2.0, 50);  // step < both timestamps!
    // Without wraparound, k2 (surprise=0.1, age=0) MUST be evicted, keeping k1 (surprise=5.0)
    // With unsigned underflow, (50-100) wraps to 1.84e19 > (50-90), evicting k1 instead!
    bool kept_k1 = false;
    for (const auto& rec : dam.records()) {
      if (rec.surprise_score == 5.0) kept_k1 = true;
    }
    check(kept_k1, "F14_dam_unsigned_timestamp_no_underflow",
          kept_k1 ? "kept_high_surprise_k1" : "evicted_k1_due_to_wraparound");

    math::Vector rk, rv;
    double e = 0.0, cos_s = 0.0;
    check(throws_invalid([&]() { (void)dam.recall_full(bad_k, rk, rv, e, cos_s); }),
          "F07_dam_recall_rejects_nan_query");
  }

  // 5. WorkingMemory
  {
    memory::WorkingMemory wm(2, 4, 0.95);
    math::Vector ok(4, 0.5), bad(4, 0.5);
    bad[0] = nan;
    wm.write_slot(0, ok, 1.0, 1.0, 1);
    check(throws_invalid([&]() { wm.write_slot(0, bad, 1.0, 1.0, 2); }),
          "F07_wm_write_rejects_nan_vec");
    check(throws_invalid([&]() { wm.write_slot(0, ok, nan, 1.0, 2); }),
          "F07_wm_write_rejects_nan_gate");
    std::size_t best = 0;
    double sim = 0.0;
    check(throws_invalid([&]() { (void)wm.find_most_similar(bad, best, sim); }),
          "F07_wm_query_rejects_nan");
    check(wm.read_slot(0).content.is_finite() && std::abs(wm.read_slot(0).content[0] - 0.5) < 1e-12,
          "F07_wm_state_uncorrupted");
  }

  // 6. AdaptiveRepresentation
  {
    control::AdaptiveRepConfig cfg;
    cfg.raw_dim = 4;
    cfg.init_dim = 2;
    cfg.min_dim = 2;
    cfg.max_dim = 4;
    control::AdaptiveRepresentation rep(cfg);
    math::Vector ok(4, 0.4), bad(4, 0.4);
    bad[3] = pinf;
    const auto out0 = rep.adapt(ok, 0.1, 0.05);
    check(throws_invalid([&]() { (void)rep.encode(bad); }), "F07_adrep_encode_rejects_inf");
    check(throws_invalid([&]() { (void)rep.adapt(bad, 0.1, 0.05); }),
          "F07_adrep_adapt_rejects_inf_in");
    check(throws_invalid([&]() { (void)rep.adapt(ok, nan, 0.05); }),
          "F07_adrep_adapt_rejects_nan_td");
    const auto z_after = rep.encode(ok);
    check(out0.latent_rep.is_finite() && z_after.is_finite() &&
              std::isfinite(rep.recon_error_ema()),
          "F07_adrep_state_uncorrupted");
  }

  // 7. LatentWorldModel
  {
    simulation::WorldModelConfig cfg;
    cfg.obs_dim = 4;
    cfg.action_dim = 2;
    cfg.det_dim = 8;
    cfg.stoch_dim = 4;
    simulation::LatentWorldModel wm(cfg);
    math::Vector ok_obs(4, 0.1), ok_act(2, 0.1), bad_obs(4, 0.1), bad_act(2, 0.1);
    bad_obs[0] = nan;
    bad_act[1] = pinf;
    wm.observe_initial(ok_obs);
    check(throws_invalid([&]() { wm.observe_initial(bad_obs); }),
          "F07_wm_model_observe_init_rejects_nan");
    check(throws_invalid([&]() { wm.observe(bad_act, ok_obs, 0.1); }),
          "F07_wm_model_observe_rejects_inf_act");
    check(throws_invalid([&]() { (void)wm.observe_and_learn(ok_act, bad_obs, 0.0, 0.1, 0.01); }),
          "F07_wm_model_observe_learn_rejects_nan_obs");
    check(throws_invalid([&]() { (void)wm.observe_and_learn(ok_act, ok_obs, nan, 0.1, 0.01); }),
          "F07_wm_model_observe_learn_rejects_nan_rew");
    check(throws_invalid([&]() { (void)wm.epistemic_novelty(bad_obs); }),
          "F07_wm_model_novelty_rejects_nan");
    std::vector<math::Vector> acts{ok_act};
    math::Vector bad_lat(cfg.det_dim + cfg.stoch_dim, 0.0);
    bad_lat[0] = ninf;
    check(throws_invalid([&]() { (void)wm.rollout(bad_lat, acts); }),
          "F07_wm_model_rollout_rejects_ninf");
    check(wm.current_latent().is_finite(), "F07_wm_model_state_uncorrupted");
  }
}

void test_memory_tracker_scope_truthfulness() {
  const auto before = core::MemoryTracker::instance().snapshot();
  {
    std::vector<double> untracked_vec(256 * 1024, 1.0);
    const auto mid_vec = core::MemoryTracker::instance().snapshot();
    check(mid_vec.tracked_live_bytes == before.tracked_live_bytes && untracked_vec[0] == 1.0,
          "F08_std_vector_not_auto_tracked",
          "delta=" + std::to_string(mid_vec.tracked_live_bytes - before.tracked_live_bytes));
  }
  {
    core::AlignedBuffer<double, 64> tracked(1024);
    const auto mid_buf = core::MemoryTracker::instance().snapshot();
    check(mid_buf.tracked_live_bytes == before.tracked_live_bytes + 1024 * sizeof(double) &&
              tracked.size() == 1024,
          "F08_aligned_buffer_is_tracked",
          "delta=" + std::to_string(mid_buf.tracked_live_bytes - before.tracked_live_bytes));
  }
  const auto after = core::MemoryTracker::instance().snapshot();
  check(after.tracked_live_bytes == before.tracked_live_bytes,
        "F08_aligned_buffer_freed_cleanly");
}

void test_fingerprint_cwd_independence() {
  const auto orig = std::filesystem::current_path();
  const std::string h_rq = core::ExperimentFingerprint::hash_source_tree();
  std::string h_parent;
  if (orig.filename() == "redqueen" && std::filesystem::exists(orig.parent_path() / "redqueen")) {
    std::filesystem::current_path(orig.parent_path());
    h_parent = core::ExperimentFingerprint::hash_source_tree();
    std::filesystem::current_path(orig);
  } else {
    h_parent = h_rq;
  }
  check(h_rq == h_parent && h_rq != "unavailable",
        "F18_fingerprint_cwd_independent",
        "from_redqueen=" + h_rq + " from_parent=" + h_parent);

  // Synthetic extension filter & delimiter boundary test
  namespace fs = std::filesystem;
  const fs::path tmp_base = fs::temp_directory_path() / "rq_fp_test_stage1";
  std::error_code ec;
  fs::remove_all(tmp_base, ec);
  fs::create_directories(tmp_base / "src", ec);
  {
    std::ofstream(tmp_base / "Makefile") << "all:\n";
    std::ofstream(tmp_base / "src" / "a.cpp") << "bc";
  }
  const std::string h_clean = core::ExperimentFingerprint::hash_directory_tree(tmp_base);
  // Adding ignored files (.log, .json, .csv, .tmp, backup~) must NOT alter hash
  {
    std::ofstream(tmp_base / "src" / "noise.log") << "log";
    std::ofstream(tmp_base / "src" / "noise.json") << "{}";
    std::ofstream(tmp_base / "src" / "noise.csv") << "1,2";
    std::ofstream(tmp_base / "src" / "noise.tmp") << "tmp";
    std::ofstream(tmp_base / "src" / "a.cpp~") << "bak";
  }
  const std::string h_with_noise = core::ExperimentFingerprint::hash_directory_tree(tmp_base);
  check(h_clean == h_with_noise,
        "F18_fingerprint_ignores_logs_and_backups",
        "clean=" + h_clean + " noisy=" + h_with_noise);

  // Concatenation ambiguity test: ("src/a.cpp", "bc") vs ("src/a.cp", "pbc") via length-prefix
  fs::remove_all(tmp_base, ec);
  fs::create_directories(tmp_base / "src", ec);
  {
    std::ofstream(tmp_base / "Makefile") << "all:\n";
    std::ofstream(tmp_base / "src" / "ab.cpp") << "c";
  }
  const std::string h_1 = core::ExperimentFingerprint::hash_directory_tree(tmp_base);
  fs::remove(tmp_base / "src" / "ab.cpp", ec);
  {
    std::ofstream(tmp_base / "src" / "a.cpp") << "bc";
  }
  const std::string h_2 = core::ExperimentFingerprint::hash_directory_tree(tmp_base);
  fs::remove_all(tmp_base, ec);
  check(h_1 != h_2, "F18_fingerprint_delimiter_prevents_boundary_collision",
        "h1=" + h_1 + " h2=" + h_2);
  // Out-of-repo CWD (/tmp) must return "unavailable" instead of hashing unrelated files
  {
    struct CwdGuard {
      fs::path saved;
      explicit CwdGuard(fs::path p) : saved(std::move(p)) {}
      ~CwdGuard() {
        std::error_code ignored;
        fs::current_path(saved, ignored);
      }
    } guard(orig);
    fs::current_path(fs::temp_directory_path(), ec);
    const std::string h_outside = core::ExperimentFingerprint::hash_source_tree();
    check(h_outside == "unavailable",
          "F18_fingerprint_outside_repo_returns_unavailable",
          "from_tmp=" + h_outside);
  }
}

void test_memory_arena_overflow_guards() {
  const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
  bool threw_buf_mul = false;
  try {
    core::AlignedBuffer<double, 64> huge((max_sz / sizeof(double)) + 1);
    (void)huge;
  } catch (const std::bad_alloc&) {
    threw_buf_mul = true;
  }
  check(threw_buf_mul, "S1_1_aligned_buffer_mul_overflow_throws_bad_alloc");

  bool threw_buf_pad = false;
  try {
    core::AlignedBuffer<std::uint8_t, 64> huge_pad(max_sz - 8);
    (void)huge_pad;
  } catch (const std::bad_alloc&) {
    threw_buf_pad = true;
  }
  check(threw_buf_pad, "S1_1_aligned_buffer_pad_overflow_throws_bad_alloc");

  core::BumpArena arena(128);
  check(throws_invalid([&]() { (void)arena.allocate(16, 0); }),
        "S1_1_bump_arena_zero_alignment_throws_invalid_arg");
  check(throws_invalid([&]() { (void)arena.allocate(16, 12); }),
        "S1_1_bump_arena_non_pow2_alignment_throws_invalid_arg");

  bool threw_arena_overflow = false;
  try {
    (void)arena.allocate(64, 64);
    (void)arena.allocate(max_sz - 16, 64);
  } catch (const std::bad_alloc&) {
    threw_arena_overflow = true;
  }
  check(threw_arena_overflow, "S1_1_bump_arena_size_overflow_throws_bad_alloc");
}

}  // namespace

int main() {
  std::cout << "=== STAGE 1 & 1.1 RELIABILITY REGRESSION SUITE (F-07, F-08, F-14, F-18, Arena, CWD) ===\n";
  test_self_evaluator_invalid_state();
  test_linalg_numerical_stability();
  test_subsystems_reject_nonfinite();
  test_memory_tracker_scope_truthfulness();
  test_fingerprint_cwd_independence();
  test_memory_arena_overflow_guards();
  std::cout << "=== SUMMARY: pass=" << g_pass << " fail=" << g_fail << " ===\n";
  return (g_fail == 0) ? 0 : 1;
}
