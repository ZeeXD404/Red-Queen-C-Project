# LAPORAN ILMIAH TAHAP 11 — PENYATUAN SIKLUS KOGNITIF, PERBAIKAN AUDIT KRITIS (A–E), & PEMECAHAN MASALAH TAK TERDUGA

**Proyek**: PROYEK RED QUEEN (Arsitektur Kognitif Buatan Non-Transformer Berbasis C++20)  
**Cakupan**: Penutupan penuh 5 temuan audit kritis (A–E) tanpa penambahan jumlah neuron (`latent_dim=16`, `spike_hidden_dim=32`, `pc_hidden_dim=24`, `wm_det_dim=24`, `wm_stoch_dim=8`, `PBWM hidden_dim=24`), integrasi fungsional seluruh 10 subsistem dalam `RedQueenAgent::deliberate_step`, pembelajaran *targetless* tanpa target eksternal, pemecahan masalah tak terprogram (*Latch+Wall*), serta verifikasi penuh `-fsanitize=address,undefined` (< 2.5 menit).

---

## 1. Perbaikan Tuntas atas 5 Temuan Kritis (A–E)

Audit sebelumnya menemukan lima batasan nyata pada implementasi awal Tahap 11. Seluruhnya telah diselesaikan dari akar arsitekturnya tanpa jalan pintas maupun penambahan ukuran jaringan:

1. **Temuan A — Ruang Hipotesis Terbuka (`MathProcessor::discover_symbolic_law`)**:
   - **Sebelum**: `revise_hypothesis_bic()` membandingkan polinomial derajat 0–3 dengan daftar frekuensi harmonik tetap (`HarmonicLaw`).
   - **Perbaikan**: `HarmonicLaw` dihapus dan diganti dengan sintesis pohon ekspresi simbolik terbuka (`SymNode`: `VarX, Const, Add, Sub, Mul, Div, Sin, Cos, Exp, Tanh, Square, SqrtAbs, Log1pSq`, rekombinasi genetik AST, *coordinate tuning* konstanta, *additive residual boosting* hingga 3 suku, serta seleksi parsimoni BIC).
   - **Bukti (`exp_11_2`)**: Diuji pada transisi hukum yang **tidak pernah ditulis sebagai templat**: *Cubic* → *Gaussian-damped wave* $a_0 + a_1 e^{-b x^2}\cos(\omega x)$ → *Rational + Tanh* $\frac{k_1 x}{1 + k_2 x^2} + k_3 \tanh(1.5x)$. Red Queen menemukan ekspresi simbolik baru dengan `auto_mse = 0.000453` — **45.8x lebih rendah** daripada ablasi polinomial tetap (`poly_only_mse = 0.020758`) dan **82.0x lebih rendah** daripada *neural-only* (`0.037129`).

2. **Temuan B — Pembentukan Sub-Tujuan Otonom (`RedQueenAgent::plan_autonomous_subgoals`)**:
   - **Sebelum**: `exp_11_3` memasok `candidate_waypoints` eksplisit (+1.05, -1.05, 0.0).
   - **Perbaikan**: `candidate_waypoints` dihapus sepenuhnya dari `exp_11_3`. Celah penghalang diacak kontinu per *seed* (`x_wall = rng(-0.18, 0.18)`, `y_gap = ±rng(0.92, 1.22)`). `plan_autonomous_subgoals` membangkitkan sub-tujuan kontinu langsung di ruang observasi melalui CEM hierarkis 3 iterasi (`kSubPop=18`) di dalam `LatentWorldModel` dengan inisialisasi campuran 50% konsep emergen (`concepts_`) dan 50% eksplorasi global seragam.
   - **Bukti (`exp_11_3`)**: Tanpa satu pun kandidat titik dari pemrogram, agen menemukan `invented_sub = (-0.1236, -0.9082)` dekat celah acak `true_gap = (0.0994, -1.1577)` dan mencapai `subgoal_ret = -36.1307` (`dist = 0.2691`) mengungguli *greedy* (`-41.4324`) dan *no-subgoal* (`-42.9733`).

3. **Temuan C — Penalaran Otonom Tanpa Pemaksaan Strategi (`force_strategy = false`)**:
   - **Sebelum**: `exp_11_2` menyetel `in.force_strategy = true` (`HypothesisRevision`) di setiap langkah.
   - **Perbaikan**: `exp_11_2` kini berjalan dengan `in.force_strategy = false` pada **100% langkah**. Controller PBWM menerima fitur kejutan/falsifikasi dan bonus utilitas penemuan, lalu memutuskan sendiri kapan memanggil `HypothesisRevision` dan kapan kembali ke inferensi lebih murah.
   - **Bukti (`exp_11_2`)**: PBWM memicu `falsif = 2`, `rev = 3` secara otonom hanya pada **`11.56%` total langkah** (`rev_frac = 0.115556`).

4. **Temuan D — Kontribusi Kausal Jaringan Spiking (`eprop_core_`) dalam `deliberate_step()`**:
   - **Sebelum**: `spike_pred` dihitung namun tidak memengaruhi prediksi akhir maupun keputusan; ditemukan pula *double-stepping* tersembunyi karena `step()` diikuti `step_and_learn()` pada langkah yang sama.
   - **Perbaikan**: Menambahkan `EpropRecurrentNetwork::learn_after_step()` agar dinamika *spiking* ALIF maju tepat **1 langkah per siklus**, mengintegrasikan `spike_pred` dengan `pc_pred` lewat pembobotan presisi adaptif berbasis invers galat EMA (`w_spike = inv_sp / (inv_pc + inv_sp)`), menyuplai laju tembakan ke vektor fitur metakognitif PBWM (`meta_feat[2]`), serta menyediakan sakelar ablasi `use_spiking_pathway`.
   - **Bukti (`exp_11_6`)**: Pada tugas *Non-Markovian 6-step Distractor Delayed Cue* di dalam `deliberate_step()`, jalur *spiking* aktif mencapai akurasi **`100.0%`** (`w_spike = 0.9796`, `full_mse = 0.02097`), sedangkan ablasi `use_spiking_pathway = false` jatuh ke **`47.92%`** (tebakan acak, `abl_mse = 1.06462`).

5. **Temuan E — Optimasi Kecepatan Sanitizer & Paritas Dokumentasi**:
   - **Akar Masalah Lambatnya Sanitizer (>5 menit)**: Di dalam loop dalam CEM (`world_model.cpp`), setiap kandidat membuat salinan dalam `ContinuousTimeModel sim_core = det_core_` beserta 9 matriks bobot/Adam dan alokasi berulang.
   - **Perbaikan**: Penambahan fungsi *stateless const* `ContinuousTimeModel::step_from_state(...) const` serta pra-alokasi *buffer* kandidat pada `rollout`, `plan_cem`, `imagine_observation`, dan `plan_cem_toward_goal`.
   - **Paritas Kode-Dokumen**: Memperbaiki string kondisi `exp_11_5` dari `cost_weight=0.35` menjadi **`cost_weight=0.45`** sesuai konstanta kode `COST_WEIGHT = 0.45`, serta menyinkronkan seluruh angka tabel laporan dengan keluaran terbaru.

---

## 2. Pengujian Prioritas Lanjutan: Targetless Learning & Masalah Tak Terduga

### 2.1 Pembelajaran Tanpa Target Eksternal (`exp_11_7_targetless_learning`)
Ketika `input.target` dikosongkan (`{}`) pada **100% langkah** aliran osilator non-linear terkopel 4D, `deliberate_step()` mengaktifkan pembelajaran *self-supervised* kausal dari observasi sebelumnya (`prev_obs_ -> input.observation`) pada `PredictiveCodingNetwork`, `EpropRecurrentNetwork` (via `learn_after_step`), `ComplementaryLearningSystem`, serta eksplorasi intrinsik `LatentWorldModel`:
- Galat prediksi langkah berikutnya pada lintasan *unseen*: **`0.007131`** vs baseline beku **`0.848371`** (**perbaikan 119x** tanpa satu pun label/target eksternal).
- Terbentuk `35` prototipe konsep secara tak terawasi (`ss_steps = 413`).

### 2.2 Pertanyaan Besar: Masalah Tak Terprogram di dalam Kode (`exp_11_8_unforeseen_strategy`)
> *"Bisakah Red Queen menemukan cara menyelesaikan masalah yang bahkan tidak disiapkan sebagai kemampuan spesifik di dalam kodenya?"*

Untuk menjawab secara jujur dan empiris, dirancang lingkungan **Coupled Latch-and-Barrier (`obs_dim=5`)** dengan dinding gaya tak tertembus sepanjang $x > -0.22$ untuk seluruh $y$ selama sinyal *latch* bernilai $0$, serta sebuah pad aktivasi tersembunyi di lokasi acak $(x_{\text{pad}}, y_{\text{pad}})$ pada sisi kiri. **Kondisi ketat**:
- Di dalam `RedQueenAgent` **tidak ada** penyelesai kunci/pintu, perencana pra-kondisi (*precondition planner*), maupun heuristik *detour*.
- Fungsi hadiah lingkungan **memiliki nol bentuk hadiah (*zero shaping*) ke arah pad** (hanya jarak ke tujuan + penalti dinding), dan `final_goal[4] = 0.5` bersifat simetris antara `latch=0` dan `latch=1` (tanpa petunjuk target).

**Mekanisme Umum yang Berkomposisi Menjadi Strategi Baru**:
1. Kejutan transisi sensoris & *epistemic novelty* memicu pencetakan konsep emergen (`concepts_`) serta *surprise-prioritized trajectory replay* (`replay_k=4`).
2. `LatentWorldModel` menginternalisasi hubungan kausal bahwa mengunjungi area tertentu mengubah saluran sensoris ke-5 (`0 -> 1`) dan menghilangkan drag dinding.
3. `plan_autonomous_subgoals` (yang menyemai prototipe konsep ke dalam pencarian CEM kontinu) menemukan sub-tujuan *detour* dekat pad (`invented_sub = (-0.9395, -1.1547)` dekat `pad = (-0.7076, -1.0513)`), membuka *latch*, lalu melintasi penghalang menuju tujuan `(1.2, 0)`.

**Hasil Terukur (`seed = 202611` & *multi-seed* `202612`)**:
- **Red Queen penuh**: `rq_ret = -18.7925`, `latch = 1.0`, `dist = 0.5899` (**PASS** pada kedua *seed*).
- **Greedy direct controller**: `greedy_ret = -351.309`, `latch = 0.0` (terjebak di dinding).
- **World Model tanpa sub-tujuan (horizon pendek `H=9`)**: `no_sub_ret = -41.3362` (pada *seed* utama tidak menyelesaikan dalam horizon pendek sebaik sub-tujuan dua tahap).

---

## 3. Tabel Hasil Validasi Terukur Tahap 11 (`make -C redqueen stage11`)

Seluruh eksperimen dijalankan deterministik pada `seed = 202611` + verifikasi *multi-seed* `202612` (`VmRSS = 8184 KB`, `tracked_peak = 1705.69 KB`, **`tracked_live_bytes = 0`**, `ExactBitIdentical = true`, `MultiSeed = true`):

| ID | Pilar Kognitif | Metrik Utama (`Unseen` / Evaluasi) | Baseline | Ablasi | Waktu `-O2` (ms) | Status |
|---|---|---|---|---|---|---|
| `exp_11_1` | **Concept Formation** | Purity `1.000` (`4` konsep, `5` VSA, MSE `0.007842`) | Random `0.250` | No-minting `0` | `55.33` | **PASS** |
| `exp_11_2` | **Autonomous Reasoning** | `auto_mse = 0.000453` (`falsif=2`, `rev=3`, `rev_frac=11.56%`, `force_strategy=false`) | Neural only `0.037129` | Poly(0..3)-only `0.020758` | `130.21` | **PASS** |
| `exp_11_3` | **Goal-Directed Cognition** | `subgoal_ret = -36.1307` (`invented_sub=(-0.124,-0.908)`, `dist=0.2691`) | Greedy `-41.4324` (`hits=4`) | No-subgoal `-42.9733` | `3284.06` | **PASS** |
| `exp_11_4` | **Cross-Domain Generalization** | VSA `1.000`; ODE transfer `0.006490` (`gain 55.80x`) | ODE scratch `0.362136` | VSA invariance `1.000` | `14.56` | **PASS** |
| `exp_11_5` | **Metacognition** | Utility `0.641646` (`cost_weight=0.45`, `fast_on_fam=96.1%`, `fast_on_nov=35.7%`) | Random `0.358953` | Fast `0.5445` / Heavy `0.2563` | `661.60` | **PASS** |
| `exp_11_6` | **Spiking-Decision Fusion** | Acc `1.000` (`w_spike=0.9796`, `full_mse=0.02097`) | No-spike abl `0.4792` | `abl_mse = 1.0646` | `208.21` | **PASS** |
| `exp_11_7` | **Targetless Self-Supervision** | Next-obs MSE `0.007131` (`413` langkah kosong, `35` konsep) | Frozen `0.848371` | `35` konsep tak terawasi | `99.92` | **PASS** |
| `exp_11_8` | **Unforeseen Problem Solving** | `rq_ret = -18.7925` (`latch=1`, `dist=0.5899`, `sub=(-0.94,-1.15)`) | Greedy `-351.309` (`latch=0`) | No-subgoal `-41.3362` | `6271.66` | **PASS** |

**Total waktu komputasi `-O2`**: `10725.55 ms` (`~10.7 s`), audit `python3 scripts/verify_lab_logs.py --stage11`: **`[STAGE 11 AUDIT PASS]`** (`54` titik kurva valid).

---

## 4. Verifikasi Sanitizer (`ASan + UBSan + LSan`) dengan Pengukuran Waktu Nyata

Seluruh biner dikompilasi dan dijalankan dengan `-O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma` (dengan *LeakSanitizer* aktif secara bawaan):

- **`stage11_cognitive_audit` (3x eksekusi penuh `seed 202611` rerun + `seed 202612`)**:
  - Waktu dinding aktual (*wall-clock*): **`147.92 detik`** (**2 menit 28 detik**, jauh di bawah batas 5 menit; `TotalCompute` internal satu lintasan `46654 ms`).
  - Hasil: **`rc = 0`**, seluruh **8/8 eksperimen PASS**, `ExactBitIdentical = true`, `MultiSeed = true`, **`live_bytes = 0`**, 0 kesalahan memori, 0 *undefined behavior*.
- **`test_stage1_math`, `test_stage5_reasoning`, `test_stage6_simulation`, `test_stage8_integration`**: Lolos penuh (`rc = 0`, 0 error ASan/UBSan/LSan).
- **`test_stage2_contracts`, `test_stage3_neural`, `test_stage4_memory`, `red_queen_lab` (10 kategori)**: Lolos penuh (`rc = 0`) dalam waktu gabungan **`42.89 detik`**, `ExactBitIdentical = true`, `MultiSeedOK = true`, `TrackedLiveBytes = 0`.
- **Rangkaian standar bersih (`make -C redqueen clean && make -C redqueen test`)**: Lolos 100% (`exit 0`).

---

## 5. Jawaban Jujur terhadap "Pertanyaan Besar" & Batasan Ilmiah Tersisa

1. **Apa yang benar-benar terbukti pada `exp_11_8`?**  
   Red Queen memang mampu menyusun mekanisme umumnya (*epistemic surprise -> concept minting -> world-model dynamics learning -> autonomous subgoal CEM*) untuk memecahkan masalah rintangan bersyarat (*latch + wall*) yang tidak pernah diprogram sebagai fitur spesifik di dalam `RedQueenAgent`. Namun kemampuan itu tetap bergantung pada kualitas eksplorasi awal yang cukup sering menjangkau wilayah kritis (`2000` episode eksplorasi) dan ruang observasi kontinu berdimensi rendah (`5D`). Jika pra-kondisi membutuhkan urutan 5+ tombol berantai yang probabilitas tersentuh secara acaknya nyaris nol tanpa kebijakan eksplorasi terarah jangka panjang (*deep hierarchical exploration*), `WorldModel` saat ini tidak akan mengalaminya cukup sering untuk mempelajarinya.
2. **Batasan Sintesis Simbolik (`MathProcessor`)**:  
   Meskipun kini bebas dari templat polinomial/harmonik tetap, pencarian genetik AST tetap beroperasi di atas himpunan primitif aljabar yang ditentukan oleh arsitektur (`+, -, *, /, sin, cos, exp, tanh, sq, sqrt, log1p`) serta menerima masukan *scalar probe* 1 dimensi ($x \mapsto y$), bukan persamaan diferensial parsial atau aljabar multivariabel berdimensi tinggi.
3. **Belum Ada Pemahaman Bahasa Manusia Terbuka**:  
   `RedQueenAgent` tetap berkomunikasi lewat vektor numerik, skalar, dan simbol VSA internal — tidak memproses teks bahasa manusia bebas (dan tetap 100% bebas dari Transformer/LLM).
4. **Mekanisme Belajar `LatentWorldModel`**:  
   `learn_trajectory` tetap menggunakan **BPTT analitis + Adam** (non-Transformer, tetapi non-lokal secara biologis dibandingkan *Predictive Coding* dan *causal e-prop*).
5. **Ruang Lingkup Auditor Python (`verify_lab_logs.py`)**:  
   Skrip audit memverifikasi kelengkapan skema JSON/CSV, batas numerik terhingga, ketiadaan kebocoran terlacak, dan determinisme eksekusi — bukan pengganti peninjauan ilmiah manusia.
