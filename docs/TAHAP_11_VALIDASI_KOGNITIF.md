# LAPORAN ILMIAH TAHAP 11 — PENYATUAN SIKLUS KOGNITIF & VALIDASI KOGNISI TINGKAT LANJUT

**Proyek**: PROYEK RED QUEEN (Arsitektur Kognitif Buatan Non-Transformer Berbasis C++20)  
**Cakupan**: Integrasi tertutup 10 subsistem (`RedQueenAgent::deliberate_step`), validasi 5 pilar kognitif tingkat lanjut pada tugas teracak yang belum dilihat sebelumnya (*unseen*), audit sanitizer (`ASan + UBSan`), serta pengakuan batasan ilmiah secara jujur.

---

## 1. Latar Belakang & Audit Kritis Sebelum Tahap 11

Sebelum memperbesar jaringan saraf atau menambah lapisan baru, audit kritis mengidentifikasi empat celah ilmiah utama:

1. **Integrasi Modul Belum Sepenuhnya Menyatu (*Silo*)**: `VsaReasoningEngine`, `MathProcessor`, dan `LatentWorldModel` sebelumnya dipanggil melalui metode pembantu terpisah, bukan berada di dalam satu siklus berpikir otonom tertutup.
2. **Lingkungan Pengujian Terlalu Sederhana**: Uji polinomial tetap, analogi VSA statis, dan *point-mass* 2D polos belum memvalidasi pembentukan konsep tak berlabel, revisi hipotesis otonom saat terjadi falsifikasi, dekomposisi sub-tujuan (*subgoal*), transfer lintas domain, maupun perutean metakognitif.
3. **Klaim Ilmiah & Mekanisme Pembelajaran**: `scripts/verify_lab_logs.py` memvalidasi kelengkapan log, kebenaran numerik (*finiteness*), reproduksibilitas deterministik, dan bebas kebocoran memori — bukan pembuktian epistemologis otomatis atas interpretasi ilmiah eksperimen. Selain itu, pelatihan trajektori `LatentWorldModel` memakai **BPTT analitis eksak + Adam**, yang sah dan non-Transformer, tetapi **tidak sepenuhnya lokal secara biologis** seperti *Predictive Coding* maupun *causal e-prop*.
4. **Celah Bahasa Manusia (*Gap A*)**: Antarmuka utama bekerja pada vektor numerik, skalar *probe*, dan simbol VSA internal. Sistem **belum memiliki** pemrosesan bahasa alami (*NLP*) terbuka untuk memahami instruksi bahasa manusia bebas, dan tidak menggunakan LLM maupun templat chatbot statis untuk menirunya.

---

## 2. Penyatuan Siklus Kognitif 10 Subsistem (`deliberate_step`)

Seluruh 10 subsistem kini beroperasi bersama dalam satu siklus kognitif tertutup pada `redqueen/src/engine/red_queen_agent.cpp`:

1. **Memori Kerja & Evaluasi Awal**: `WorkingMemory` dan `SelfEvaluator` membaca konteks terkini serta kondisi *surprise* sebelum keputusan diambil.
2. **Pembentukan Konsep Tak Terawasi (`match_or_form_concept`)**: Resonansi gabungan RBF ($L_2$) dan kemiripan kosinus memetakan pengalaman baru ke prototipe konsep laten; jika di bawah ambang resonansi dan pencetakan konsep aktif, prototipe baru dibentuk otomatis beserta simbol VSA (`CONCEPT_k`), proyeksi sensoris ke vektor hiperdimensional $D=2048$, dan pengikatan transisi konseptual (`TRANSITION`) pada basis pengetahuan `vsa_kb_`.
3. **Estimasi Ketidakpastian Epistemik (`LatentWorldModel`)**: `epistemic_novelty` (divergensi KL posterior-prior) dan `estimate_prior_uncertainty` memberi sinyal familiaritas vs kebaruan tugas ke kendali metakognitif.
4. **Perutean Metakognitif (`PbwmController`)**: Jaringan *Basal Ganglia* PBWM memilih di antara 4 strategi (`FastAssociativeRecall`, `PredictiveInference`, `DeliberateSimulation`, `HypothesisRevision`) menggunakan `select_epsilon_greedy_subset` yang dilatih melalui Q-TD(0) kontekstual (`terminal=true`) terhadap utilitas akurasi dikurangi biaya komputasi.
5. **Eksekusi Terarah & Pengujian Hipotesis Otonom**:
   - Mode cepat memakai pengingatan asosiatif `DenseAssociativeMemory` (DAM) tanpa memperbarui bobot berat.
   - Mode prediktif menjalankan `ContinuousTimeModel` (CfC), `EpropRecurrentNetwork` (ALIF), `PredictiveCodingNetwork`, dan `ComplementaryLearningSystem` (CLS).
   - Mode simulasi memakai `LatentWorldModel` (rollout imajinasi/CEM serta `plan_with_subgoals`).
   - Mode revisi hipotesis mengevaluasi hukum aktif (*NeuralPredictive*, *PolynomialLaw* derajat 0–3 via `MathProcessor`, atau *HarmonicLaw* $\omega=1.5$), mendeteksi **falsifikasi otonom** berdasarkan galat prediksi bergulir ($> 0.08$ berturut-turut), mengumpulkan sampel pasca-falsifikasi, lalu memilih model baru menggunakan **Bayesian Information Criterion (BIC)**.
6. **Pembaruan Kausal Pasca-Prediksi**: Target konsep (`expected_target`) hanya diperbarui **setelah** prediksi dan galat evaluasi dicatat agar tidak ada kebocoran label masa depan ke langkah inferensi.

---

## 3. Desain & Hasil Eksperimen 5 Pilar Kognitif (`stage11_cognitive_audit`)

Seluruh eksperimen dijalankan dengan *seed* deterministik (`202611` untuk laporan utama serta verifikasi *multi-seed* `202612`) terhadap data acak prosedural yang **belum dilihat sebelumnya** (*unseen*):

| ID | Pilar Kognitif | Desain Uji Tanpa Jawaban Statis | Metrik Utama | Baseline | Ablasi | Waktu (ms) | Status |
|---|---|---|---|---|---|---|---|
| `exp_11_1` | **Concept Formation** | 4 klaster 4D acak tanpa label ($N_{\text{train}}=120$, $N_{\text{unseen}}=80$) | Cluster purity **`1.000`** (`4` konsep, `5` VSA, unseen MSE `0.007336`) | Random assignment `0.250` | No-minting `0` konsep | `110.42` | **PASS** |
| `exp_11_2` | **Autonomous Reasoning** | 3 rezim berurutan tanpa sinyal perubahan (*Quadratic → Harmonic → Cubic*) | Auto post-shift MSE **`0.000515`** (`2` falsifikasi, `3` revisi, p2 harmonik & p3 kubik ditemukan) | Neural predictive only `0.053377` (`>100x` lebih tinggi) | No-revision ablation `0.426287` | `205.16` | **PASS** |
| `exp_11_3` | **Goal-Directed Cognition** | Rintangan acak (+Y / -Y aman) dipelajari via eksplorasi `WorldModel`, perencanaan sub-tujuan $H+H$ vs $2H$ langsung | Subgoal return **`-24.3124`** (`0` tabrakan, `chosen_sub_y=-1.05`, `dist=0.5142`) | Greedy PD **`-33.2837`** (`4` tabrakan) | No-subgoal CEM **`-44.9163`** | `3149.68` | **PASS** |
| `exp_11_4` | **Cross-Domain Generalization** | Transfer struktural VSA lintas domain ortogonal (`DOM_A → DOM_B`) + transfer isomorfisme ODE ke domain terotasi & diskalakan (16 langkah) | VSA zero-shot **`1.000`**; ODE transfer MSE **`0.006490`** (`gain 55.80x`) | ODE belajar dari nol **`0.362136`** | VSA structural invariance `1.000` | `16.27` | **PASS** |
| `exp_11_5` | **Metacognition** | Aliran campuran tugas familiar DAM vs tugas novel dengan bobot biaya komputasi (`0.35`), evaluasi pasca-pemanasan $N=160$ | Meta utility **`0.742745`** (`fast_on_fam=96.1%`, `fast_on_nov=11.9%`, acc `0.8415`) | Kebijakan acak **`0.434659`** | Selalu cepat `0.544512`; selalu berat `0.401557` | `939.05` | **PASS** |

**Ringkasan Keseluruhan Tahap 11 (`make -C redqueen stage11`)**:
- Total waktu komputasi: `4420.59 ms`
- Reproduksibilitas *bit-identical*: `true`
- Reproduksibilitas *multi-seed* (termasuk pembalikan sisi aman penghalang `+Y` vs `-Y` pada `exp_11_3`): `true`
- Penggunaan memori: `tracked_peak = 1179.75 KB` (`1,208,064` byte), `VmRSS = 8284 KB`, **`tracked_live_bytes = 0`**
- Audit skrip `python3 scripts/verify_lab_logs.py --stage11`: **`[STAGE 11 AUDIT PASS]`** (34 titik kurva valid & terbatas).

---

## 4. Temuan Nyata & Perbaikan Selama Pengujian Tahap 11

Dalam riset ini ditemukan beberapa kelemahan implementasi nyata yang langsung diperbaiki dari akar penyebabnya tanpa melonggarkan ambang uji:

1. **Kebocoran Kausalitas Prototipe Konsep (`exp_11_1` & `exp_11_5`)**: Pembaruan `expected_target` yang awalnya dilakukan sebelum prediksi dievaluasi dipindahkan ketat ke fase plastisitas pasca-prediksi.
2. **Kontaminasi Bootstrapping Q-TD Lintas Sampel Acak (`exp_11_5`)**: Pembaruan PBWM antar-langkah berurutan dengan $\gamma = 0.85$ pada konteks tugas acak sebelumnya mengaburkan nilai strategi; mengubahnya menjadi penguatan kontekstual episodik (`terminal=true`) menghasilkan pemisahan `96.1%` recall cepat pada pola familiar vs `11.9%` pada aliran baru.
3. **Kontinuitas Keadaan Laten pada Perencanaan Sub-Tujuan (`exp_11_3`)**: `RedQueenAgent::plan_with_subgoals` semula memanggil `observe_initial(leg1_end)` untuk tahap ke-2, yang mereset keadaan deterministik CfC $h=0$ dan membuang memori rekuren dari tahap ke-1; selain itu, `wm_stage2` menyalin RNG sebelum konsumsi tahap 1. Penambahan `LatentWorldModel::imagine_and_advance` dan penyalinan `wm_stage2` dari status pasca-CEM tahap 1 menstabilkan perencanaan menghindari rintangan di bawah build standar `-O2` maupun build sanitizer `-fsanitize=address,undefined` serta pengurangan FMA (`-ffp-contract=off`).

---

## 5. Verifikasi Komprehensif & Audit Sanitizer (`ASan + UBSan`)

Lingkungan eksekusi kontainer (`g++ 12.2.0`, Debian 12) berhasil menjalankan kompilasi dan eksekusi penuh dengan `-fsanitize=address,undefined -fno-omit-frame-pointer` secara langsung:

- **`test_stage1_math` (`ASan + UBSan`)**: Lolos (`exit 0`, `live_bytes=0`)
- **`test_stage2_contracts` (`ASan + UBSan`)**: Lolos (`exit 0`, `live_bytes=0`)
- **`test_stage3_neural` (`ASan + UBSan`)**: Lolos (`exit 0`, `live_bytes=0`)
- **`test_stage4_memory` (`ASan + UBSan`)**: Lolos (`exit 0`, `live_bytes=0`)
- **`test_stage5_reasoning` (`ASan + UBSan`)**: Lolos (`exit 0`, `live_bytes=0`)
- **`test_stage6_simulation` (`ASan + UBSan`)**: Lolos (`exit 0`, `ObsMSE 0.3156 -> 0.0294`, CEM `-10.00` vs `-21.05`, `live_bytes=0`)
- **`test_stage8_integration` (`ASan + UBSan`)**: Lolos (`exit 0`, Regime1 adaptive `0.003009`, `live_bytes=0`)
- **`stage11_cognitive_audit` (`ASan + UBSan`)**: Lolos penuh (`exit 0`, semua 5 pilar `[PASS]`, `exp_11_3`: `subgoal_ret=-16.7553, hits=0, dist=0.49532`, `ExactBitIdentical=true`, `MultiSeed=true`, `live_bytes=0`)

Seluruh rangkaian standar `make -C redqueen clean && make -C redqueen test` (dengan `-Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`) juga lolos 100% (`exit 0`).

---

## 6. Batasan Ilmiah yang Dinyatakan Secara Eksplisit

Untuk menjaga integritas riset sesuai aturan Proyek Red Queen:

1. **Bukan Kecerdasan Buatan Umum (AGI)**: Lolosnya lima pilar eksperimen pada ruang observasi berdimensi rendah hingga menengah membuktikan bahwa ke-10 subsistem dapat bekerja sama dalam satu siklus kognitif terukur — bukan berarti sistem telah mencapai penalaran umum manusia.
2. **Belum Ada Pemahaman Bahasa Manusia Terbuka (*Gap A*)**: `RedQueenAgent` belum memproses teks bahasa manusia bebas menjadi representasi semantik internal. Penambahan kemampuan bahasa di masa depan harus dilakukan lewat pembumian representasi terdistribusi/dinamis yang asli, bukan melalui LLM/Transformer atau templat statis.
3. **Aspek Biologis vs Optimasi Gradien**: `PredictiveCodingNetwork` dan `EpropRecurrentNetwork` menggunakan aturan belajar lokal/biologis, sedangkan `LatentWorldModel::learn_trajectory` menggunakan **BPTT + Adam** untuk melatih dinamika RSSM/CfC secara stabil.
4. **Peran `verify_lab_logs.py`**: Auditor Python hanya memeriksa integritas skema JSON/CSV, keterbatasan numerik, tidak adanya kebocoran memori, dan reproduksibilitas lintas eksekusi; penafsiran ilmiah atas desain eksperimen tetap menjadi tanggung jawab peneliti.
