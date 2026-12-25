# ITERATION 4 — STAGE 1: NUMERICAL SAFETY REPORT
**Perbaikan `F-07` (NaN/Inf Plasticity & State Corruption) dan `F-14` (`linalg` Stability & DAM Underflow)**

- **Fingerprint Final:** `3f8cf20869cbc42c (59 files)`
- **Regression Suite:** `redqueen/tests/test_stage1_reliability.cpp` (`pass=55 fail=0`, exit `0`)
- **Sanitizers:** ASan + UBSan + LSan (`detect_leaks=1`) — CLEAN pada 5 target teruji

---

## 1. Perbaikan `F-07`: Pemisahan `state_valid` dari `anomaly_detected`

### Akar Masalah (Terbukti di Baseline `aecf5cfabb09a656`)
Pada baseline, `EvaluationReport` menyatukan kondisi state rusak (`!state.is_valid()`) dengan sinyal kejutan valid (`z > thr`) ke dalam satu flag `anomaly_detected`. Akibatnya:
- Saat menerima `NaN`: `F07_selfeval_nan_state_rejects_learning :: lr=0.100000 consolidate=0` (**FAIL** — LR justru digandakan!).
- Saat menerima `Inf`: `F07_selfeval_inf_state_rejects_learning :: lr=0.100000` (**FAIL**).
- `SelfEvaluator` ikut memperbarui EMA dengan nilai `NaN`: `F07_selfeval_state_uncorrupted_after_nan :: mean_err=nan` (**FAIL**).

### Solusi Minimal
1. **`EvaluationReport` (`redqueen/include/redqueen/arch/cognitive_contracts.hpp`):** Menambahkan `bool state_valid = true;`.
2. **`SelfEvaluator` (`redqueen/src/control/cognitive_controller.cpp`):**
   - `evaluate()` menetapkan `state_valid=false, anomaly_detected=false` bila `!state.is_valid()` tanpa memperbarui EMA atau hitungan sampel.
   - `suggest_plasticity()` mengembalikan `lr=0.0, consolidate_enabled=false` bila state tidak valid atau input non-finite. Boost LR akibat surprise **valid** tetap dipertahankan (`F07_selfeval_valid_surprise_increases_lr :: state_valid=1 lr=0.100000`).
3. **`RedQueenAgent` (`redqueen/src/engine/red_queen_agent.cpp`):** Men-gate penulisan Working Memory serta plasticity/consolidation pada `res.eval.state_valid`.
4. **Finite Input Guards pada 7 Subsistem:**
   Setiap titik masuk menolak input non-finite (`NaN`, `+Inf`, `-Inf`) atau parameter domain tidak valid (`dt < 0`, `lr < 0`, `max_norm < 0`) **sebelum** memutasi state internal:
   - `PredictiveCodingNetwork` (`src/neural/predictive_coding.cpp`): `forward_init_from_top`, `infer`, `relax_supervised`, `learn_step`.
   - `ContinuousTimeModel` (`src/neural/cfc_cell.cpp`): `step_from_state`, `step`, `learn_from_state_grad`, `online_learn_step`, `eval_cfc_cached`.
   - `EpropRecurrentNetwork` (`src/neural/eprop_rnn.cpp`): `step`, `learn_after_step`, `step_and_learn`.
   - `DenseAssociativeMemory` (`src/memory/associative_memory.cpp`): `store_episodic`, `recall_full`.
   - `WorkingMemory` (`src/memory/working_memory.cpp`): `write_slot`, `find_most_similar`.
   - `AdaptiveRepresentation` (`src/control/cognitive_controller.cpp`): `encode`, `adapt`.
   - `LatentWorldModel` (`src/simulation/world_model.cpp`): `observe_initial`, `observe`, `observe_and_learn`, `learn_trajectory` (validasi seluruh urutan sebelum mencatat transisi), `rollout`, `epistemic_novelty`.

### Bukti Before vs After (`test_stage1_reliability`)
| Assertion | Baseline (`aecf5cfabb09a656`) | Stage 1 (`3f8cf20869cbc42c`) |
|---|---|---|
| `F07_selfeval_valid_surprise_increases_lr` | PASS | **PASS** (`state_valid=1 lr=0.100000`) |
| `F07_selfeval_nan_state_rejects_learning` | FAIL (`lr=0.100000`) | **PASS** (`state_valid=0 lr=0.000000 consolidate=0`) |
| `F07_selfeval_state_uncorrupted_after_nan` | FAIL (`mean_err=nan`) | **PASS** (`mean_err=0.319612`) |
| `F07_selfeval_inf_state_rejects_learning` | FAIL (`lr=0.100000`) | **PASS** (`lr=0.000000`) |
| Guard & state integrity di 7 subsistem | FAIL (seluruh subsistem rentan) | **PASS** (seluruh assertion lulus) |

---

## 2. Perbaikan `F-14`: Stabilitas Linear Algebra & Underflow Timestamp DAM

### Akar Masalah (Terbukti di Baseline)
- `l2_norm({1e200, 1e200})` overflow ke `inf`; `l2_norm({1e-200, 1e-200})` underflow ke `0.0`.
- `cosine_similarity({1e200, 1e200}, ...)` menghasilkan `-nan`; `cosine_similarity({1e-200, 1e-200}, ...)` menghasilkan `0.0`.
- `clip_norm` tidak menolak `NaN`/`+Inf`/`-Inf` dan gagal merescale vektor `1e200` (`clipped_n=0.000000`).
- Pada `DenseAssociativeMemory`, pengurangan `step - timestamp_step` pada tipe unsigned mengalami wraparound saat `step < timestamp_step`, menyebabkan entri ber-surprise tinggi salah dieviksi.

### Solusi Minimal (`redqueen/src/math/linalg.cpp` & `associative_memory.cpp`)
1. **`l2_norm`:**
   - Memindai `max_abs`, mendeteksi `has_nan` dan `has_inf` (NaN dipropagasi sebagai `quiet_NaN`, ±Inf sebagai `+infinity`).
   - Untuk vektor finite non-nol, membagi langsung `s = x / max_abs` (menghindari overflow `1.0 / max_abs` pada nilai subnormal `< 1e-308`) dan mengembalikan `max_abs * std::sqrt(sum_sq)`.
2. **`cosine_similarity`:**
   - Mengembalikan `quiet_NaN` bila ada elemen non-finite; `0.0` bila salah satu vektor nol persis (`max_a == 0.0 || max_b == 0.0`).
   - Menggunakan scaling `sa = a[i] / max_a`, `sb = b[i] / max_b` tanpa cutoff `eps` buatan. (Selama verifikasi GREEN pertama, cutoff `if (max_a < eps && max_b < eps) return 0.0;` sempat menyebabkan `F14_cosine_1e-200_stable` gagal dengan `cos=0.000000`; setelah dihapus, hasil menjadi `cos=1.000000`.)
3. **`clip_norm`:**
   - Memvalidasi seluruh elemen finite dan `max_norm >= 0` sebelum mutasi; melempar `std::invalid_argument` bila melanggar.
   - Menggunakan `l2_norm` yang telah diskalakan sehingga `1e200` direscale dengan bersih ke `max_norm=5.000000`.
4. **`DenseAssociativeMemory`:**
   - Mengganti `step - ts` menjadi `const std::uint64_t age = (step >= ts) ? (step - ts) : 0ULL;`.

### Bukti Before vs After (`test_stage1_reliability`)
| Assertion | Baseline (`aecf5cfabb09a656`) | Stage 1 (`3f8cf20869cbc42c`) |
|---|---|---|
| `F14_l2_norm_1e200_no_overflow` | FAIL (`norm=inf`) | **PASS** (finite `1.41421356e+200`) |
| `F14_l2_norm_1e-200_no_underflow` | FAIL (`norm=0.0`) | **PASS** (`> 0` & finite; `std::to_string` memotong 6 desimal di label cetak) |
| `F14_cosine_1e200_stable` | FAIL (`cos=-nan`) | **PASS** (`cos=1.000000`) |
| `F14_cosine_1e-200_stable` | FAIL (`cos=0.000000`) | **PASS** (`cos=1.000000`) |
| `F14_clip_norm_rejects_{nan,pinf,ninf}` | FAIL (semua 3 gagal) | **PASS** (semua 3 melempar exception sebelum mutasi) |
| `F14_clip_norm_1e200_rescales_cleanly` | FAIL (`clipped_n=0.000000`) | **PASS** (`clipped_n=5.000000`) |
| `F14_dam_unsigned_timestamp_no_underflow` | FAIL (`evicted_k1_due_to_wraparound`) | **PASS** (`kept_high_surprise_k1`) |

### Parity Numerik & Regresi Valid
- `test_stage1_math` AVX2 (`-mavx2`): SIMD/scalar `max_diff=2.13163e-14`, RK4 `err=3.09129e-11`.
- `test_stage1_math` Scalar (`-mno-avx2`): `max_diff=0`.
- `red_queen_lab` reproducibility probe: `cat08_seed_202611=0.0038004939`, `cat08_seed_202612=0.0044231579`, `cat08_seed_202613=0.0039602376` (identik hingga digit terakhir terhadap baseline pre-Iter-4!).

---

## 3. Batasan Tersisa
- Tidak dilakukan audit overflow/underflow penuh di semua operasi `exp`/`pow` dalam `MechanismSynthesizer` atau `MathProcessor` (hanya `linalg` dan timestamp DAM sesuai cakupan `F-14`).
- `std::to_string(double)` pada pesan info `F14_l2_norm_1e-200_no_underflow` memformat `1.414e-200` sebagai `"0.000000"` meski asersi numerik memverifikasi nilai `> 0` dan finite; kosmetik saja.
