# ITERATION 4 — STAGE 1: IMPLEMENTATION REPORT
**Fundamental Reliability & Evaluation Integrity Reengineering**

- **Tanggal:** 2026-12-25
- **Direktori Kerja Utama:** `/redqueen/` (tanpa duplikasi folder proyek)
- **Standar & Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`
- **Flags:** `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`
- **Fingerprint Baseline (Pre-Change):**
  - Dari `redqueen/`: `aecf5cfabb09a656 (58 files)`
  - Dari repo root `.`: `f71e36c88efbda1c (61 files)` (membuktikan bug ketergantungan CWD `F-18`)
- **Fingerprint Final (Post-Change):**
  - Dari `redqueen/`: `3f8cf20869cbc42c (59 files)`
  - Dari repo root `.`: `3f8cf20869cbc42c (59 files)` (CWD-independent)
  - Verifikasi Python (`scripts/run_full_audit.sh`): `3f8cf20869cbc42c (59 files)` (paritas bit-exact)
- **Status `README.md`:** Tidak dimodifikasi.
- **Status `F-01` & `F-02`:** Tidak diimplementasikan sesuai batasan ruang lingkup Stage 1; errata metodologis ditulis terpisah di `docs/ITERATION_3_ERRATA_F02.md`.

---

## 1. Ringkasan Eksekutif & Status 6 Temuan

| ID | Prioritas | Masalah | Status Stage 1 | Ringkasan Bukti |
|---|---|---|---|---|
| **F-03** | P0 | Structural PASS gates menyembunyikan ablasi lebih buruk | **RESOLVED** | `exp1`, `test_c`, `test_d`, `exp_a`, `exp_b` kini berstatus `PARTIAL` (`passed=false`, `structural_passed=true`, `functional_passed=false`). `exp4` & `test_e` tetap `FAIL`. |
| **F-07** | P1 | NaN/Inf meningkatkan learning rate & merusak state internal | **RESOLVED** | `EvaluationReport::state_valid` dipisahkan dari `anomaly_detected`. `suggest_plasticity()` mengembalikan `lr=0.0, consolidate_enabled=false` untuk state/input non-finite. Guard finite dipasang pada 7 subsistem (`PredictiveCodingNetwork`, `ContinuousTimeModel`, `EpropRecurrentNetwork`, `DenseAssociativeMemory`, `WorkingMemory`, `AdaptiveRepresentation`, `LatentWorldModel`) serta gating di `RedQueenAgent`. |
| **F-08** | P1 | `MemoryTracker` tidak mencatat alokasi heap STL | **RESOLVED** (Scope Clarification) | Field `tracked_live_bytes` dipertahankan untuk kompatibilitas mundur, namun ruang lingkup diperjelas secara eksplisit: `tracking_scope="aligned_buffer_only_excludes_stl_heap"` dan `excludes_stl_heap=true` pada header, test, JSON laporan, dan `verify_lab_logs.py`. Tidak dilakukan override global `operator new`. |
| **F-09** | P1 | Ketidakkonsistenan provenance & fingerprint | **RESOLVED** | `red_queen_lab.cpp` kini menyertakan `ExperimentFingerprint::capture()` dan blok JSON `fingerprint`. `run_full_audit.sh` menghitung `source_hash` live dengan algoritma identik C++, menetapkan `canonical_log_root="redqueen/logs"`, dan memasukkan `stage1_reliability`, `diag_tests`, `iter2_audit`. Audit root `/logs/` vs `redqueen/logs/` terdokumentasi. |
| **F-14** | P2 | Ketidakstabilan numerik `linalg` & underflow timestamp DAM | **RESOLVED** | `l2_norm` & `cosine_similarity` memakai scaling `max_abs` (pembagian langsung `x / max_abs`, aman untuk `1e200`, `1e-200`, dan subnormal; NaN/Inf tetap dipropagasi). `clip_norm` menolak non-finite & `max_norm < 0` sebelum mutasi. DAM memperbaiki pengurangan unsigned timestamp: `age = (step >= ts) ? (step - ts) : 0ULL`. |
| **F-18** | P2 | Fingerprint tanpa extension allowlist, delimiter aman, & CWD-independence | **RESOLVED** | `ExperimentFingerprint::hash_source_tree()` kini menggunakan `find_project_root()`, allowlist ekstensi eksplisit (`.hpp,.h,.cpp,.cc,.c,.sh,.py,.cmake`), filter file/dir sampah (`build`, `logs`, `.o,.d,.tmp,.bak,.swp,.log,.json,.csv`, `~`, hidden), path relatif kanonis, dan length-prefixed framing (`0x00` / `0xFF`). |

---

## 2. Alur TDD (RED → GREEN → REFACTOR/VERIFY)

1. **RED (Baseline `aecf5cfabb09a656`, belum dimodifikasi):**
   - Test suite regresi baru: `redqueen/tests/test_stage1_reliability.cpp`.
   - Hasil eksekusi pada kode baseline: **`SUMMARY: pass=8 fail=45` (`exit=1`)**.
   - Reproduksi mencakup NaN/Inf boosting LR ke `0.100000`, korupsi `mean_err=nan`, overflow `l2_norm(1e200)=inf`, underflow `l2_norm(1e-200)=0`, `cosine_similarity(1e200)=-nan`, `cosine_similarity(1e-200)=0`, kegagalan penolakan NaN/±Inf di `clip_norm` dan 7 subsistem, underflow timestamp DAM, serta perbedaan hash antar-CWD.
2. **GREEN (Setelah implementasi perbaikan minimal):**
   - Build pertama: semua 18 target kompilasi bersih tanpa warning dengan `-Wall -Wextra -Wpedantic -Werror`.
   - Run pertama `test_stage1_reliability`: **`pass=54 fail=1`** — menangkap bug nyata pada `cosine_similarity(1e-200)` akibat cutoff `eps` buatan (`if (max_a < eps && max_b < eps) return 0.0`).
   - Perbaikan presisi di `redqueen/src/math/linalg.cpp`: hapus cutoff `eps` yang salah dan ganti `x * (1.0 / max_abs)` menjadi `x / max_abs` untuk keamanan subnormal.
   - Run ulang `test_stage1_reliability`: **`pass=55 fail=0` (`exit=0`)** dari **kedua** CWD (`redqueen/` dan repo root `.`), menghasilkan hash identik `3f8cf20869cbc42c (59 files)`.
3. **Verifikasi Konsistensi Output & Audit Lab:**
   - Menemukan dan memperbaiki bug pelaporan `status` default `"FAIL"` pada `exp2`/`exp3` (`invention_and_emergence_lab.cpp`) dan `test_a`/`test_b` (`open_ended_discovery_suite.cpp`), serta baris stdout `reengineering_lab.cpp` agar selalu mencetak status jujur (`PASS`/`PARTIAL`/`FAIL`) selaras dengan JSON.
   - Seluruh laporan eksperimen lama dicadangkan terlebih dahulu ke `redqueen/logs/pre_iter4_stage1/` sebelum re-run.

---

## 3. Daftar Lengkap File yang Dimodifikasi / Dibuat

### Kode Inti & Header (`redqueen/include/`, `redqueen/src/`)
1. `redqueen/include/redqueen/arch/cognitive_contracts.hpp` — menambahkan `bool state_valid = true;` pada `EvaluationReport`.
2. `redqueen/include/redqueen/core/memory_arena.hpp` — menambahkan komentar scope, `excludes_stl_heap = true`, dan `tracking_scope()`.
3. `redqueen/include/redqueen/core/fingerprint.hpp` — `find_project_root()`, `hash_directory_tree()`, extension allowlist, canonical relative paths, length-prefixed `0x00`/`0xFF` framing.
4. `redqueen/src/math/linalg.cpp` — scaling `max_abs` dengan pembagian langsung pada `l2_norm` dan `cosine_similarity`; validasi finite & `max_norm >= 0` sebelum mutasi pada `clip_norm`.
5. `redqueen/src/control/cognitive_controller.cpp` — pemisahan `state_valid` dari `anomaly_detected`, penolakan non-finite pada `SelfEvaluator::evaluate()`, `suggest_plasticity()`, dan `AdaptiveRepresentation::encode()/adapt()`.
6. `redqueen/src/neural/predictive_coding.cpp` — finite guards pada `forward_init_from_top`, `infer`, `relax_supervised`, `learn_step`.
7. `redqueen/src/neural/cfc_cell.cpp` — finite guards (`dt >= 0`, `lr >= 0`) pada `step_from_state`, `step`, `learn_from_state_grad`, `online_learn_step`, `eval_cfc_cached`.
8. `redqueen/src/neural/eprop_rnn.cpp` — finite guards (`lr >= 0`) pada `step`, `learn_after_step`, `step_and_learn`.
9. `redqueen/src/memory/associative_memory.cpp` — finite guards pada `store_episodic`/`recall_full`; perbaikan unsigned underflow timestamp DAM.
10. `redqueen/src/memory/working_memory.cpp` — finite guards pada `write_slot`/`find_most_similar`.
11. `redqueen/src/simulation/world_model.cpp` — finite guards pada `observe_initial`, `observe`, `observe_and_learn`, `learn_trajectory` (validasi seluruh lintasan sebelum mutasi), `rollout`, `epistemic_novelty`.
12. `redqueen/src/engine/red_queen_agent.cpp` — gating penulisan Working Memory dan plasticity/consolidation pada `res.eval.state_valid`.

### Test, Eksperimen, Script, & Build (`redqueen/`)
13. `redqueen/tests/test_stage1_reliability.cpp` — **BARU**, 55 assertions regresi `F-07`, `F-08`, `F-14`, `F-18`.
14. `redqueen/tests/test_stage1_math.cpp` — klarifikasi pesan tracking scope `AlignedBuffer`.
15. `redqueen/tests/test_stage3_neural.cpp` — klarifikasi pesan tracking scope `AlignedBuffer`.
16. `redqueen/tests/test_stage4_memory.cpp` — klarifikasi pesan tracking scope `AlignedBuffer`.
17. `redqueen/tests/test_stage5_reasoning.cpp` — klarifikasi pesan tracking scope `AlignedBuffer`.
18. `redqueen/tests/test_stage6_simulation.cpp` — klarifikasi pesan tracking scope `AlignedBuffer`.
19. `redqueen/tests/test_stage8_integration.cpp` — klarifikasi pesan tracking scope `AlignedBuffer`.
20. `redqueen/tests/test_v2_adaptive.cpp` — klarifikasi pesan tracking scope `AlignedBuffer`.
21. `redqueen/tests/test_diagnostics.cpp` — klarifikasi pesan tracking scope `AlignedBuffer`.
22. `redqueen/experiments/red_queen_lab.cpp` — menambahkan `ExperimentFingerprint::capture()`, JSON `fingerprint`, `tracking_scope`, dan output `[FINGERPRINT]`.
23. `redqueen/experiments/stage11_cognitive_audit.cpp` — menambahkan `tracking_scope` dan `excludes_stl_heap` pada `memory_summary`.
24. `redqueen/experiments/invention_and_emergence_lab.cpp` — `structural_passed`, `functional_passed`, `status` (`PASS`/`PARTIAL`/`FAIL`), gate `st_full.mean < st_abl.mean` pada `exp1`, dan `tracking_scope` di `summary`.
25. `redqueen/experiments/open_ended_discovery_suite.cpp` — `structural_passed`, `functional_passed`, `status`, gate `dyn_mse < static6_mse` (`test_c`) & `on_mse < off_mse` (`test_d`), dan `tracking_scope`.
26. `redqueen/experiments/reengineering_lab.cpp` — `structural_passed`, `functional_passed`, `status`, gate `st_v2.mean > st_nodisc.mean` (`exp_a`) & `st_u_ad.mean > st_u_fx.mean` (`exp_b`), `tracking_scope`, dan output stdout tag status jujur.
27. `redqueen/scripts/verify_lab_logs.py` — pesan `tracked_aligned_live_bytes=0 (excludes STL heap)` dan pencetakan `source_hash`.
28. `redqueen/scripts/run_full_audit.sh` — perhitungan `source_hash` identik C++, `canonical_log_root`, dan cakupan target lengkap.
29. `redqueen/Makefile` — menambahkan target build/run `stage1_reliability` dan memasukkannya ke target `test`.

### Backup Log Pre-Iter-4
- `redqueen/logs/pre_iter4_stage1/` (salinan seluruh `.json`/`.csv` sebelum re-run Stage 1).

---

## 4. Ringkasan Hasil Pengujian & Sanitizers

### Unit & Regression Tests (Release `-O2 -mavx2`)
| Test | Exit Code | Ringkasan |
|---|---:|---|
| `test_stage1_math` | `0` | PASS (SIMD/scalar `max_diff=2.13163e-14`, RK4 `err=3.09129e-11`, `tracked_aligned_live_bytes=0`) |
| `test_stage1_math` (`-mno-avx2` scalar) | `0` | PASS (`max_diff=0`, `tracked_aligned_live_bytes=0`) |
| `test_stage1_reliability` (from `redqueen/`) | `0` | **`pass=55 fail=0`**, hash `3f8cf20869cbc42c (59 files)` |
| `test_stage1_reliability` (from repo root) | `0` | **`pass=55 fail=0`**, hash `3f8cf20869cbc42c (59 files)` |
| `test_stage2_contracts` | `0` | PASS |
| `test_stage3_neural` | `0` | PASS (`tracked_aligned_live_bytes=0`) |
| `test_stage4_memory` | `0` | PASS (`tracked_aligned_live_bytes=0`) |
| `test_stage5_reasoning` | `0` | PASS (`tracked_aligned_live_bytes=0`) |
| `test_stage6_simulation` | `0` | PASS (`tracked_aligned_live_bytes=0`) |
| `test_stage8_integration` | `0` | PASS (`tracked_aligned_live_bytes=0`) |
| `test_v2_adaptive` | `0` | PASS (`tracked_aligned_live_bytes=0`) |
| `test_diagnostics` | `0` | PASS (`26 passed, 0 failed`, `tracked_aligned_live_bytes=0`) |

### ASan + UBSan + LSan (`ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)
| Target | Exit Code | Hasil |
|---|---:|---|
| `test_stage1_math` | `0` | CLEAN (0 ASan, 0 UBSan, 0 LSan leak) |
| `test_stage1_reliability` | `0` | CLEAN (`pass=55 fail=0`, 0 ASan, 0 UBSan, 0 LSan leak) |
| `test_stage4_memory` | `0` | CLEAN (0 ASan, 0 UBSan, 0 LSan leak) |
| `test_stage8_integration` | `0` | CLEAN (0 ASan, 0 UBSan, 0 LSan leak) |
| `test_v2_adaptive` | `0` | CLEAN (0 ASan, 0 UBSan, 0 LSan leak) |

Catatan: `exp_stage3_lab` dan `iter2_reliability_audit` berhasil dikompilasi bersih, namun tidak dijalankan ulang dalam sesi verifikasi final Stage 1 ini (tercatat jujur di manifest). Target `make sanitize` bawaan masih memakai `ASAN_OPTIONS=detect_leaks=0`; pengujian LSan aktif (`detect_leaks=1`) dijalankan secara eksplisit terpisah dengan hasil bersih pada 5 target di atas.

---

## 5. Kesimpulan Jujur & Batasan Tersisa

Stage 1 berhasil menutup seluruh 6 temuan target keandalan fondasi dan integritas evaluasi (`F-03`, `F-07`, `F-08`, `F-09`, `F-14`, `F-18`) tanpa menambah fitur kognitif baru dan tanpa menyembunyikan hasil negatif. Temuan kognitif/arsitektural di luar cakupan Stage 1 (`F-01` orphaned CLS replay, `F-02` global `active_hyp_` & Bayes conflict di `exp4`, serta `test_e` composite planning failure) **tetap gagal secara jujur** dan siap ditangani di Stage 2/3.
