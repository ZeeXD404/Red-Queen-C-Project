# Laporan Eksperimen & Evaluasi Jujur Red Queen (`/redqueen/`)

Semua angka di bawah ini diambil langsung dari eksekusi aktual pada lingkungan verifikasi (`g++` C++20 `-O2 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`, plus ASan + UBSan). Tidak ada ambang uji yang diturunkan dan tidak ada *task hint* yang ditambahkan.

---

## 1. Status Build, Regression Suite & Sanitizer

| Suite | Hasil | Catatan Terukur |
|---|---|---|
| `stage1..stage6`, `stage8` | **ALL PASS** | `live_bytes = 0` di seluruh tahap |
| `v2_tests` (`test_v2_adaptive`) | **ALL PASS** | `raw_dim=20->22`, `graph_ops=3`, `learned_op_err=0.0087629`, `TD(lambda)` `g0=0.973937` vs bandit `0.0594269`, `live_bytes=0` |
| `stage7` (`red_queen_lab` + `verify_lab_logs.py`) | **10 / 10 PASS** | `compute = 6149.80 ms`, `peak_tracked = 565.6 KB`, `VmRSS = 7040 KB`, `exact_repro = True`, `live_bytes = 0` |
| `sanitize` (`test_v2_adaptive_san`, ASan + UBSan) | **PASS** | `0` error ASan/UBSan, `live_bytes = 0` |

---

## 2. Hasil `stage11_cognitive_audit` (Seed Utama `202611` & Multi-Seed `202612`)

Eksekusi terakhir: `TotalCompute = 9143.35 ms`, `ExactBitIdentical = true`, `MultiSeed = false`, `PeakTrackedKB = 5075.31`, `VmRSS_KB = 12628`, `live_bytes = 0`, **exit code `2` (FAIL jujur karena 3 gagal multi-seed & `exp_11_5`)**.

| Eksperimen | Seed `202611` | Seed `202612` | Keterangan Jujur |
|---|---|---|---|
| `exp_11_1_concept_formation` | **PASS** | **PASS** | `purity=1`, `minted_concepts=4`, `unseen_mse=0.00742144` |
| `exp_11_2_autonomous_reasoning` | **PASS** | **PASS** | **Diperbaiki penuh di kedua seed!** `falsif=2, rev=3, auto_mse=0.000416176` vs `poly_only=0.0207581` vs `nn=0.0347816` |
| `exp_11_3_goal_directed_planning` | **PASS** | **FAIL** | `202611`: `hits=0, dist=0.407, ret=-16.26` vs `greedy=-41.43`. `202612`: menemukan celah hampir tepat `(-0.104, 1.068)` vs `true_gap=(-0.036, 1.209)`, tetapi menyenggol penghalang (`hits=4, ret=-43.39` vs `greedy=-41.86`). |
| `exp_11_4_cross_domain_generalization` | **PASS** | **PASS** | `vsa=1`, `ode_transfer_mse=0.0064895`, `gain_ratio=55.8034` |
| `exp_11_5_metacognition` | **FAIL** | **FAIL** | Bug unit-norm `dam_familiarity` telah diperbaiki (`FAM≈0.98` vs `NOV≈0.02`) dan celah *free-lunch* `g_mem` dihapus. Dengan komitmen `g_mem` jujur & 160 langkah latih: `202611: meta_util=0.514 vs fast=0.544 (fast_on_fam=0, fast_on_nov=0)`; `202612: meta_util=0.448 vs fast=0.547 (fast_on_fam=0.346, fast_on_nov=0.468)`. *Sebelumnya saat `dam_familiarity` masih bertindak sebagai gate fallback, `202611` sempat `0.552 > 0.541` tetapi `fast_on_nov=1`.* |
| `exp_11_6_spiking_integration` | **PASS** | **PASS** | `spiking_acc=1`, `abl_acc=0.479`, `w_spike=0.995` |
| `exp_11_7_targetless_learning` | **PASS** | **PASS** | `ss_unseen_next_mse=0.00720751` vs `frozen=0.526046` |
| `exp_11_8_unforeseen_strategy` | **PASS** | **FAIL** | `202611`: `latch=1, dist=0.542, ret=-16.72` vs `greedy=-351.31`. `202612`: `latch=0, dist=1.676, ret=-262.12` (menunjukkan sensitivitas tinggi rollout CEM terhadap seed acak pada transisi diskrit `latch`). |

---

## 3. Hasil `reengineering_lab` (Mode Cepat Default `--quick`)

Eksekusi terakhir: **`Passed = 5/7`**, `ExactBitIdentical = true`, **`TotalComputeMs = 41,510.2 ms`** (turun dari ~91–241 s), `PeakTrackedKB = 4,634.31 KB`, `MaxVmRSS_KB = 12,852 KB`, `live_bytes = 0`. *(Untuk sweep penuh 10/20 seed, jalankan `make -C redqueen reengineering_lab_full`.)*

| Exp | N Seed | Pass Rate | Mean ± Std | Baseline | Ablasi | Status |
|---|---|---|---|---|---|---|
| `exp_a_strategy_emergence` | 5 | **100%** (5/5) | `0.6903 ± 0.0408` | `0.3018` | `0.6681` | **PASS** |
| `exp_b_rep_growth` | 5 | **100%** (5/5) | `dim: 2 -> 12.0` (`10` growth) | `2` | `fixed2D_util=0.3873` vs `adapt=0.3706` | **PASS** |
| `exp_c_hypothesis_discovery` | 5 | **40%** (2/5) | `0.1169 ± 0.0991` | `poly1D=0.6349` | `no_macro=0.1986` (`inadeq=0`) | **FAIL** |
| `exp_d_autonomous_subgoals` | 4 | **75%** (3/4) | **`-26.84 ± 10.65`** (`dist=0.369`) | `greedy=-41.37` | `no_sub=-67.69` | **PASS** *(naik dari 0/4!)* |
| `exp_e_temporal_metacognition` | 10 | **100%** (10/10) | `2.03 ± 0.00` | `0.925` | `bandit=-0.18` | **PASS** |
| `exp_f_honest_transfer` | 10 | **100%** (10/10) | `0.0223 ± 0.0174` | `scratch=1.0951` | `scratch=1.0951` | **PASS** |
| `exp_g_20seeds_unseen` | 6 | **33.3%** (2/6) | `-83.11 ± 44.99` (`dist=1.058`) | `greedy=-323.19` | `no_sub=-99.91` | **FAIL** *(naik dari 1/6!)* |

---

## 4. Kesimpulan Jujur

1. **Yang Berhasil Kuat**: `stage1..8`, `v2_tests`, `stage7` (10/10), `sanitize` (ASan/UBSan bersih, `live_bytes=0`), `exp_11_2` kini lulus di **kedua seed (`202611` & `202612`)**, `exp_d` membaik drastis (`0/4 -> 3/4 PASS`, `-26.84` vs greedy `-41.37`), `exp_g` membaik (`1/6 -> 2/6`, `-83.11` vs greedy `-323.19`), dan runtime default `reengineering_lab` turun menjadi `41.5 s`.
2. **Yang Masih Gagal / Belum Terpecahkan**:
   - `exp_11_5_metacognition` gagal di kedua seed setelah celah fallback gratis `g_mem` ditutup — aktor-kritik kontinu online 2-lapis membutuhkan pengurangan varians kebijakan/estimasi nilai yang lebih kuat untuk stabil dalam ~160 langkah latih.
   - `exp_11_3` (`202612`), `exp_11_8` (`202612`), dan `exp_g` (4/6 gagal) masih sensitif terhadap derau rollout CEM pada penghalang sempit dan transisi diskrit `latch`.
   - `exp_c` masih gagal pada 3/5 seed karena deteksi ketidakcukupan Pass 1 (`inadequacy_trigger_rate = 0`) tidak menangkap galat ekstrapolasi OOD.
