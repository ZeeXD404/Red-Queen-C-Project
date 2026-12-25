# ITERATION 4 — STAGE 1: BENCHMARK INTEGRITY REPORT
**Perbaikan `F-03` (Structural PASS Gates yang Menyembunyikan Ablasi Lebih Buruk)**

- **Fingerprint Final:** `3f8cf20869cbc42c (59 files)`
- **Backup Baseline Pre-Change:** `redqueen/logs/pre_iter4_stage1/` (source `aecf5cfabb09a656`)
- **Prinsip:** Tidak ada ambang yang diturunkan, tidak ada eksperimen gagal yang dihapus, tidak ada hasil negatif yang disembunyikan.

---

## 1. Masalah (`F-03`)

Pada baseline Iteration 3, lima eksperimen menampilkan status `[PASS]` hanya karena memenuhi metrik **struktural** (mis. jumlah gate/channel/dimensi tumbuh atau `pass_rate` terhadap baseline lemah tercapai), padahal secara **fungsional** kinerja sistem penuh **lebih buruk daripada ablasi yang cocok** (`full < ablation` atau `error_full > error_ablation`).

Stage 1 memisahkan evaluasi menjadi:
- `structural_passed`: apakah mekanisme/struktur terbentuk dan memenuhi syarat dasar.
- `functional_passed`: apakah varian penuh secara numerik finite **dan** benar-benar mengungguli ablasinya (`full` lebih baik dari `ablation`).
- `status`:
  - `PASS` jika `structural_passed && functional_passed` (`passed = true`)
  - `PARTIAL` jika `structural_passed && !functional_passed` (`passed = false`)
  - `FAIL` jika `!structural_passed` (`passed = false`)

---

## 2. Perbandingan Before vs After pada 5 Eksperimen `F-03` + 2 Eksperimen `FAIL` Asli

| Lab / Eksperimen | Status Baseline (`aecf5cfabb09a656`) | Status Stage 1 (`3f8cf20869cbc42c`) | `structural` | `functional` | Metrik Sistem Penuh | Metrik Baseline | Metrik Ablasi | Keterangan Jujur |
|---|---|---|---|---|---|---|---|---|
| `invention_lab` / `exp1_genuine_mechanism_invention` | `PASS` (`true`) | **`PARTIAL`** (`false`) | `true` | `false` | `0.349266` (OOD MSE, lebih rendah lebih baik) | `0.736008` (lin) | `0.299693` (`no_gate`) | Sistem penuh **kalah** dari ablasi `no_gate` (`0.349266 > 0.299693`). |
| `invention_lab` / `exp4_three_level_emergence_suite` | `FAIL` (`false`) | **`FAIL`** (`false`) | `false` | `false` | `0.6` (`pass_rate=0`) | `0.0538798` (`L1`) | `1.55564` (`L3`) | Tetap `FAIL` (`F-01`/`F-02` belum diubah di Stage 1). |
| `discovery_suite` / `test_c_novel_control_mechanism_discovery` | `PASS` (`true`) | **`PARTIAL`** (`false`) | `true` | `false` | `0.237601` (`tail_mse_dyn`, ch `7.6`) | `6` (base ch) | `0.233934` (`static6`) | Kanal tumbuh (`7.6 > 6`), namun `tail_mse_dyn` **lebih buruk** dari `static6`. |
| `discovery_suite` / `test_d_novel_objective_discovery` | `PASS` (`true`) | **`PARTIAL`** (`false`) | `true` | `false` | `0.419117` (`post_shift_mse_on`) | `0.418426` (`off`) | `0.418426` (`off_abl`) | Objektif dinamis muncul (`12.8`), namun MSE **sedikit lebih buruk** dari `off_abl`. |
| `discovery_suite` / `test_e_composite_unseen_problem` | `FAIL` (`false`) | **`FAIL`** (`false`) | `false` | `false` | `-168.408` (`pass_rate=0.4`) | `-296.054` (greedy) | `-148.326` (`no_sub`) | Tetap `FAIL` (3/5 seed gagal: `9554`, `9660`, `9713`). |
| `reengineering_lab` / `exp_a_strategy_emergence` | `PASS` (`true`) | **`PARTIAL`** (`false`) | `true` | `false` | `0.767263` (`v2_util`, lebih tinggi lebih baik) | `0.313441` (untrained) | `0.784582` (`no_disc`) | Mengungguli untrained baseline, namun **kalah** dari `no_disc_abl` (`0.767263 < 0.784582`). |
| `reengineering_lab` / `exp_b_rep_growth` | `PASS` (`true`) | **`PARTIAL`** (`false`) | `true` | `false` | `0.332847` (`adapt_util`, dim `4`) | `2` (init dim) | `0.36296` (`fixed2D`) | Dimensi tumbuh (`2 -> 4`), namun utility **kalah** dari `fixed2D_abl` (`0.332847 < 0.362960`). |

---

## 3. Ringkasan Seluruh Lab Setelah Re-Run Stage 1 (`3f8cf20869cbc42c`)

| Binary / Lab | Exit Code | Ringkasan Hasil | Waktu Komputasi | Determinisme |
|---|---:|---|---:|---|
| `red_queen_lab` + `verify_lab_logs.py` | `0` / `0` | **10/10 kategori PASS** | `7302.91 ms` | `ExactBitIdentical=true`, `MultiSeedOK=true` |
| `stage11_cognitive_audit` + `verify_lab_logs.py --stage11` | `0` / `0` | **8/8 pilar PASS** | `21823.19 ms` | `ExactBitIdentical=true`, `MultiSeed=true` |
| `invention_and_emergence_lab` | **`1`** | **2/4 PASS** (`exp1=PARTIAL`, `exp2=PASS`, `exp3=PASS`, `exp4=FAIL`) | `8013.44 ms` | Single deterministic sweep |
| `open_ended_discovery_suite` | **`1`** | **2/5 PASS** (`test_a=PASS`, `test_b=PASS`, `test_c=PARTIAL`, `test_d=PARTIAL`, `test_e=FAIL`) | `34920.7 ms` | Multi-seed (`5` seeds/test) |
| `reengineering_lab --full` | `0`\* | **5/7 PASS** (`exp_a=PARTIAL`, `exp_b=PARTIAL`, `exp_c..exp_g=PASS`; `exp_g` `19/20`, gagal `seed=114`) | `123938 ms` | `ExactBitIdentical=true` |
| `open_ended_eval` | `0` | **4/4 PASS** | `22881.6 ms` | Multi-seed (`5` seeds/test) |

*\*Catatan jujur:* Exit code `0` pada `reengineering_lab` saat ini hanya memeriksa `(exact_repro && tracked_live_bytes == 0)` (`reengineering_lab.cpp:1430`), **bukan** `passed_exps == total_experiments`. Meskipun `exp_a` dan `exp_b` kini tercatat `PARTIAL` (`passed=false`) baik di stdout maupun JSON (`Passed=5/7`), kontrak exit code tersebut perlu diselaraskan bila kelak diinginkan gating CI yang ketat.

---

## 4. Bug Pelaporan Tambahan yang Ditemukan & Diperbaiki Saat Verifikasi

Saat memverifikasi stdout pasca-perubahan, ditemukan bug inisialisasi field `status = "FAIL"` di mana `exp2`, `exp3`, `exp4` (`invention_and_emergence_lab.cpp`) dan `test_a`, `test_b`, `test_e` (`open_ended_discovery_suite.cpp`) belum mengisi ulang `res.status`, `res.structural_passed`, dan `res.functional_passed` sehingga mencetak `[FAIL]` walau `passed=true`. Selain itu `reengineering_lab.cpp` stdout masih mencetak `[PASS]`/`[FAIL]` bukan tag `PARTIAL`. Ketiganya telah diperbaiki sebelum re-run final `3f8cf20869cbc42c`.
