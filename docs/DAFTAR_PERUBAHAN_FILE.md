# Daftar Perubahan File (`/redqueen/` & `/docs/`)

Seluruh hasil rekayasa ulang arsitektur kognitif, pengujian adaptif, laboratorium eksperimen, dokumentasi, dan laporan evaluasi kini diterapkan langsung di dalam **`/redqueen/`** dan **`/docs/`**.

## 1. File Header & Arsitektur Inti yang Dimodifikasi di `/redqueen/include/`

1. **`/redqueen/include/redqueen/arch/cognitive_contracts.hpp`**
   - Menambahkan parameter batas sumber daya keras pada `CognitiveBudget`: `max_concept_prototypes = 256`, `max_meta_rep_dim = 24`, dan `max_strategies = 24` sebagai infrastruktur keamanan memori (menggantikan konstanta kognitif arbitrer).
2. **`/redqueen/include/redqueen/control/cognitive_controller.hpp`**
   - Menambahkan kelas `AdaptiveRepresentation` (`AdaptiveRepConfig`, `AdaptOutcome`, Z-norm online, encoder/decoder adaptif, pertumbuhan/pemangkasan dimensi).
   - Menambahkan `kNumCognitiveGains = 6`, `LearnedStrategy`, `ContinuousPolicyDecision`, `select_continuous_strategy()`, `learn_temporal_continuous()`, `on_representation_dim_grown()`, serta kepala jaringan kontinu & jejak kelayakan $\text{TD}(\lambda)$ (`W_cont_actor_`, `e_cont_actor_`, `e_bcont_actor_`) di `PbwmController`.
3. **`/redqueen/include/redqueen/reasoning/math_processor.hpp`**
   - Memperluas `SymNode::Op` dengan `MacroCall` dan bidang `var_idx` pada `VarX` untuk mendukung variabel multivariat ($x_0, x_1, \dots, x_{D-1}$).
   - Menambahkan `SymbolicTerm::eval_mv()`, `macro_count()`, `SymbolicHypothesis::eval_mv()`, `inadequacy_detected`, `expanded_search_used`, `macro_library_size`, serta metode `discover_multivariate_law()`, `extract_macros_from_hypothesis()`, dan pustaka `macro_library_`.
4. **`/redqueen/include/redqueen/neural/eprop_rnn.hpp`**
   - Menambahkan deklarasi `structural_plasticity_step()` dan metrik topologi `active_recurrent_synapses()`, `total_recurrent_capacity()` untuk plastisitas struktural sinaptik (pruning + rewiring berbasis korelasi).
5. **`/redqueen/include/redqueen/neural/predictive_coding.hpp`**
   - Menambahkan deklarasi `structural_reorganize()` dan `hidden_layer_dim()` untuk neurogenesis adaptif pada lapisan tersembunyi `PredictiveCodingNetwork`.
6. **`/redqueen/include/redqueen/engine/red_queen_agent.hpp`**
   - Memperluas `RedQueenConfig` (`meta_init_rep_dim`, `meta_max_rep_dim`), `ConceptPrototype` (bidang `transition_novelty`), dan `DeliberationInput` / `DeliberationResult` (telemetry kontinu 6D, `episode_done`, sakelar ablasi adaptif, dimensi representasi, status hipotesis & subgoal otonom).
   - Menambahkan manajemen keadaan metakognitif temporal `s_{t-1}, g_{t-1}, r_{t-1}`, statistik manifold Welford online (`obs_min_`, `obs_max_`, `obs_mean_`, `obs_m2_`), serta pelacakan progres subgoal terpisah.

## 2. File Implementasi Sumber yang Dimodifikasi di `/redqueen/src/`

1. **`/redqueen/src/control/cognitive_controller.cpp`**
   - Mengimplementasikan `AdaptiveRepresentation`: normalisasi statistik Welford online, pembelajaran Hebbian Sanger terdekorrelasi + rekonstruksi termodulasi sinyal TD, pertumbuhan dimensi berbasis varians residual/aliasing, dan pemangkasan dimensi dorman.
   - Mengimplementasikan `PbwmController`: inisialisasi aktor kontinu ber-RNG terisolasi (menjaga determinisme gating diskrit 1-2-AX), evaluasi afinitas konteks RBF + skor rekomendasi strategi hibrida, pembaruan $\text{TD}(\lambda)$ sekuensial sejati (`learn_temporal_continuous`), kristalisasi otomatis, dan pemindahan bobot pasca-pertumbuhan dimensi (`on_representation_dim_grown`).
2. **`/redqueen/src/reasoning/math_processor.cpp`**
   - Mengimplementasikan evaluator & mutator AST multivariat (`eval_sym_node_mv`), regularisasi penalti ketidakstabilan struktural (`structural_instability_penalty` pada `Div`, `Exp`, dan `Square`/`Mul` tersarang), conditioning ridge pada `fit_affine_mv` dan `fit_joint_hypothesis_mv`, penemuan 2-tahap berbasis ketidakcukupan (`discover_multivariate_law`), dan ekstraksi makro univariat/multivariat ke `macro_library_`.
3. **`/redqueen/src/neural/eprop_rnn.cpp`**
   - Mengimplementasikan `structural_plasticity_step()` menggunakan pruning sinapsis bermagnitudo lemah dan rewiring Hebbian dari jejak kelayakan aktif serta menjaga masker topologi rekuren saat pembelajaran e-prop berlangsung.
4. **`/redqueen/src/neural/predictive_coding.cpp`**
   - Mengimplementasikan `structural_reorganize()` untuk menyisipkan neuron tersembunyi baru berbasis kesalahan prediksi residu rata-rata dan inisialisasi ortogonal kecil.
5. **`/redqueen/src/memory/associative_memory.cpp`**
   - Meningkatkan kualitas pemanggilan & pembaharuan pola pada `ComplementaryLearningSystem` dan DAM agar selaras dengan konsolidasi terpandu gain `g_replay`.
6. **`/redqueen/src/engine/red_queen_agent.cpp`**
   - Mengorkestrasi fusi berpresisi inversi-varians 3 jalur (`PC + e-prop ALIF + CfC`), menambal urutan pembaruan `active_hyp_` vs recall episodis DAM, menyinkronkan `world_model_.observe_initial` di awal episode, mengaktifkan siklus temporal $\text{TD}(\lambda)$ sejati memakai `prev_utility_`, memperbarui `has_scalar_probe` agar tidak overfitting dimensi lain, serta menjalankan penggabungan/eviksi konsep berprioritas novelitas + perencanaan subgoal otonom closed-loop murni.

## 3. File Build, Pengujian, Eksperimen, dan Laporan Baru di `/redqueen/`

1. **`/redqueen/Makefile`** *(dimodifikasi)* — Menambahkan target `v2_tests`, `reengineering_lab`, dan `sanitize` (AddressSanitizer + UndefinedBehaviorSanitizer).
2. **`/redqueen/tests/test_v2_adaptive.cpp`** *(baru)* — Unit test khusus memverifikasi pertumbuhan `AdaptiveRepresentation`, kredit tertunda $\text{TD}(\lambda)$ vs bug bandit, sintesis simbolik multivariat + makro, dan plastisitas struktural neural + >64 konsep.
3. **`/redqueen/experiments/reengineering_lab.cpp`** *(baru)* — Laboratorium eksperimen terstruktur **A sampai G** dengan multi-seed, baseline, ablasi, pelacakan memori, deteksi kasus gagal jujur, dan pemeriksaan determinisme bit-identik.
4. **`/redqueen/logs/reengineering_report.json`** & **`/redqueen/logs/reengineering_curves.csv`** *(dihasilkan otomatis)* — Artefak hasil terukur dari eksekusi terbaru `reengineering_lab`.
5. **`/docs/AUDIT_HEURISTIK_BEFORE_AFTER.md`** *(baru)* — Audit lengkap heuristik vs mekanisme kognitif.
6. **`/docs/ARSITEKTUR_RED_QUEEN_V2.md`** *(baru)* — Spesifikasi arsitektur v2 lengkap dengan diagram alir dan sintesis multidisipliner.
7. **`/docs/DAFTAR_PERUBAHAN_FILE.md`** *(baru)* — Dokumen ini.
8. **`/docs/HASIL_EKSPERIMEN_DAN_EVALUASI.md`** *(baru)* — Laporan eksperimental kuantitatif lengkap, analisis kegagalan jujur, audit anti-kecurangan, dan rekomendasi Tahap 5.
