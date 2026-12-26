# STAGE 6 — BASELINE ARCHITECTURE AUDIT (PHASE 0)

**Project:** Red Queen C Project (C++20 Non-Transformer Cognitive Architecture)  
**Source Fingerprint:** `090727a979903395` (`61 files`, 38 core headers/sources = `19,125` lines)  
**Compiler Flags (Active Build):** `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`  
**Audit Scope:** Read-only forensic inspection of actual source code + isolated `/tmp/` probes (zero edits inside `/redqueen/` or `README.md`).  
**Date:** 2026-12-26

---

## Ringkasan Eksekutif Arsitektur Aktual

Red Queen adalah arsitektur kognitif C++20 deterministik non-Transformer yang memadukan tiga inti prediksi neural lokal (`PredictiveCodingNetwork`, `ContinuousTimeModel` CfC/LTC-RK4, `EpropRecurrentNetwork` ALIF), memori kerja berbasis slot (`WorkingMemory`), sistem memori komplementer (`DenseAssociativeMemory` + `ComplementaryLearningSystem`), penalaran simbolik/vektor (`VsaReasoningEngine`, `MathProcessor`, `MechanismSynthesizer`), model dunia laten dengan perencanaan grafik + CEM (`LatentWorldModel`), dan pengontrol metakognitif kontinu (`AdaptiveRepresentation`, `DynamicCognitiveGraph`, `PbwmController`, `SelfEvaluator`).

Audit langsung terhadap source code membuktikan bahwa **inti komputasional tingkat subsistem bekerja dan dapat dieksekusi**, tetapi terdapat **pemutusan aliran informasi antar-subsistem** (terutama `WorkingMemory` isi slot, `vsa_kb_`, cakupan konsolidasi replay, dan absennya ensemble hipotesis bersaing) yang membatasi kemampuan kognitif tingkat lanjut yang ditargetkan Stage 6.

---

## A. Continual Learning & Plasticity

| Aspek | Bukti Source Code |
|---|---|
| **Modul / File** | `src/neural/predictive_coding.cpp` (277 baris), `src/neural/cfc_cell.cpp` (558 baris), `src/neural/eprop_rnn.cpp` (314 baris), `src/memory/associative_memory.cpp` (347 baris), `src/engine/red_queen_agent.cpp` (3268 baris) |
| **Kelas / Fungsi Utama** | `PredictiveCodingNetwork`, `ContinuousTimeModel`, `EpropRecurrentNetwork`, `ComplementaryLearningSystem::consolidate_replay_into`, `RedQueenAgent::consolidate`, `RedQueenAgent::select_or_create_hyp_scope` |
| **Algoritma & Persamaan** | • **CfC (`cfc_cell.cpp:58-66`):** `rate = softplus(f_raw) / tau`, `alpha = -expm1(-rate * dt)`, `h' = (1 - alpha) * h + alpha * 0.5 * (tanh(g) + tanh(hh))`. Mode `ExactRK4LTC` memakai RK4 adaptif dengan `substeps = clamp(ceil(dt * max_stiff * 2.5), 1, 4096)` dan VJP adjoint hingga 128 substep.<br>• **ALIF e-prop (`eprop_rnn.cpp:89-215`):** `a_j(t) = rho*a_j(t-1) + z_j(t-1)`, `v_th_eff = v_th_j + beta*a_j`, pseudo-derivative triangular `psi_j`, eligibility traces kausal `e_in`, `e_rec`, plus structural pruning/Hebbian rewiring (`structural_plasticity_step`, baris 249-312).<br>• **Wake-replay (`red_queen_agent.cpp:893,1014,1531,1542,2708`):** Memanggil `cls_.consolidate_replay_into(pc_net_, k, lr)`.<br>• **Context-scoped hypothesis (`red_queen_agent.cpp:655-752`):** `hyp_bank_` (maks 12 scope) mengelompokkan berdasarkan jarak Welford koordinat mentah `z_sq <= 6.5` dengan eviksi LRU. |
| **Aliran Data & Interaksi** | Input -> `AdaptiveRepresentation` -> paralel ke `pc_net_`, `cfc_core_`, `eprop_core_` -> fusi berbobot presisi (`pc_weight`, `spiking_weight`, `cfc_weight`). Replay episodik hanya masuk kembali ke `pc_net_` (dan shadow `pc_` di dalam `cls_`). |
| **Bukti Pengujian** | `iter2_reliability_audit.json`: `CLS_Direct Replay_ON=0.219169` vs `OFF=0.444913`, namun `Seq A_after_B=0.911571 (1/10)` dan `Consol A_after_B=0.925038 (1/10)`. Probe Fase 0 (`Exp A1-A3`): `A_after_B=0.44287` (dengan `consolidate(20)`) vs `0.45045` (tanpa); `C3_consolidate_delta`: `PC_W0=0.057620`, `CfC_h=0.000000`, `WorldModel_obs=0.000000`. Pada `A3` domain disjoint (`shift=0,8,16`), `hyp_scopes_mean=3.0` tetapi `B_after_C=127.39956`. |
| **Keterbatasan Utama** | 1. **Partial consolidation scope (P0):** Replay tidak memperbarui `cfc_core_`, `eprop_core_`, `world_model_`, atau `hyp_bank_`.<br>2. **Tidak ada regularisasi parameter protektif** (seperti EWC/SI/orthogonal projection) pada ketiga inti neural.<br>3. **Raw-coordinate context scoping (P0):** `hyp_bank_` gagal memisahkan tugas pada domain input bertumpuk dan hanya mengisolasi `target[0]` simbolik, bukan bobot neural 4D.<br>4. **LRU eviction permanen:** Jika scope > 12, hukum lama terhapus tanpa konsolidasi.<br>5. **Tidak ada replay gate saat shift tinggi:** Di `deliberate_step`, wake-replay dimatikan saat `pre_mse >= 0.08 || err_fast_ema_ >= 0.12`. |

---

## B. Memory Architecture

| Aspek | Bukti Source Code |
|---|---|
| **Modul / File** | `include/redqueen/memory/working_memory.hpp` (41 baris), `src/memory/working_memory.cpp` (126 baris), `include/redqueen/memory/associative_memory.hpp` (85 baris), `src/memory/associative_memory.cpp` (347 baris) |
| **Kelas / Fungsi Utama** | `WorkingMemory` (`write_slot`, `read_slot`, `decay_step`, `select_eviction_slot`, `find_most_similar`), `DenseAssociativeMemory` (`store_episodic`, `recall_full`, `energy`), `ComplementaryLearningSystem` (`consolidate_replay`, `consolidate_replay_into`) |
| **Algoritma & Persamaan** | • **DAM recall (`associative_memory.cpp`):** LogSumExp adaptif margin dengan derajat polinomial `poly_power` (default 6, diuji p=8 vs Hopfield p=2).<br>• **DAM energy (`associative_memory.cpp:111-118`):** Masih memakai `fast_pos_pow(overlap, cfg_.poly_power)` langsung (bukan log-space).<br>• **DAM exact-key dedup (`associative_memory.cpp:63-79`):** Mengganti `existing.value_pattern = value;` secara langsung ketika key sama.<br>• **WorkingMemory:** Kapasitas default `8` slot × `16` dim dengan peluruhan salience eksponensial `salience_decay = 0.98`. |
| **Aliran Data & Interaksi** | `deliberate_step` **menulis** ke `working_memory_` di 8 lokasi (`red_queen_agent.cpp:481,876,2722,2784,2882,2884,3028,3030,3224,3226`). Namun grep seluruh `redqueen/src/` membuktikan `working_memory_.read_slot` **hanya dipanggil sekali** pada baris `1237` untuk menghitung `wm_occ` (fraksi slot terisi)! Fungsi `WorkingMemory::find_most_similar()` **tidak pernah dipanggil** di seluruh `src/`. Demikian pula `vsa_kb_` hanya ditulis di `red_queen_agent.cpp:473,492,2065,2747,3237` dan **hanya dibaca** di `query_relation()` (baris `2764`, API eksternal). |
| **Bukti Pengujian** | Probe Fase 0 `C4`: mengkorupsi seluruh isi vektor slot `WorkingMemory` menjadi `99.0` menghasilkan `max_pred_diff = 0.000000`, `strategy_same = 1`. Probe `C5`: menambahkan 10 fakta ke `vsa_kb_` menghasilkan `max_pred_diff = 0.000000`, `strategy_same = 1`. Probe `C2`: `store_episodic(k, [1,1])` lalu `store_episodic(k, [-1,-1])` menghasilkan `episodic_count = 1` dan `recalled = [-1,-1]` (silent overwrite). Probe `C2b`: `energy(tiny_overlap) = -1.250e-81` (underflow dalam). |
| **Keterbatasan Utama** | 1. **WorkingMemory write-only secara fungsional (P0):** Isi slot tidak pernah memengaruhi penalaran, hipotesis, prediksi, atau perencanaan.<br>2. **vsa_kb_ terisolasi dari siklus kognitif (P0):** Tidak ada retrieval internal saat `deliberate_step`.<br>3. **Conflict blindness DAM (P0):** Key identik dengan nilai kontradiktif menimpa tanpa riwayat/konflik/kepercayaan.<br>4. **VSA norm-capping tidak konsisten (P2):** Decay/cap `vsa_kb_` hanya berjalan di `plan_autonomous_subgoals` (baris 3231-3235), bukan di `register_relation` atau `match_or_form_concept`.<br>5. **DAM `energy()` masih raw power (P2):** Underflow ke `1e-81` pada overlap kecil (`p=8`). |

---

## C. Reasoning, Hypothesis Formation & Mechanism Synthesis

| Aspek | Bukti Source Code |
|---|---|
| **Modul / File** | `src/reasoning/vsa_reasoning.cpp` (138 baris), `include/redqueen/reasoning/math_processor.hpp` (208 baris), `src/reasoning/math_processor.cpp` (2293 baris), `include/redqueen/reasoning/mechanism_synthesizer.hpp` (169 baris), `src/reasoning/mechanism_synthesizer.cpp` (1583 baris) |
| **Kelas / Fungsi Utama** | `VsaReasoningEngine` (`bind`, `unbind`, `cleanup`, `solve_analogy`), `MathProcessor` (`discover_polynomial_law`, `discover_symbolic_law`, `discover_multivariate_law`, `extract_macros_from_hypothesis`, `synthesize_best_residual_operator`), `MechanismSynthesizer` (`invent_mechanism`, `compute_dual_cv`, `extract_submechanism`) |
| **Algoritma & Persamaan** | • **VSA:** Circular convolution/correlation bipolar/real HDV (default `2048` dim). `solve_analogy` (`vsa_reasoning.cpp:128-136`) = 1-hop `bind + cleanup(top_k=3)`.<br>• **MathProcessor:** Parser ekspresi, bisection root-finder, turunan numerik, regresi polinomial BIC (`ridge_lambda = 1e-8`), pencarian AST simbolik multivariat dengan macro library dan operator residual kontinu (`TanhBasis`, `RadialGaussian`, `RationalCauchy`) diseleksi oleh 4-fold CV.<br>• **MechanismSynthesizer:** Evolusi topologi DAG (`CompNode`, termasuk `Gate` kondisional & `SubMechCall` multi-arity), Adam reverse-mode pada DAG + readout ridge closed-form, Dual CV (4-fold interior + Leave-Extreme-Out boundary shell), uji kausal vs random wiring & ablasi. |
| **Aliran Data & Interaksi** | `RedQueenAgent::revise_hypothesis_open_ended()` (`red_queen_agent.cpp:2000-2093`) memanggil `math_proc_` pada buffer `hyp_obs_` / `hyp_ys_` (hanya `target[0]`). `ActiveHypothesis` menyimpan **tepat satu** pemenang aktif per scope. |
| **Bukti Pengujian** | `stage11_cognitive_report.json` (`exp_11_2`): `falsif=2, rev=6, auto_mse=0.00095621`. `open_ended_discovery_suite.json` (`test_a`): `PASS (4/5)` `ood_mse=0.113141 vs poly1D=0.633163`. `invention_and_emergence_lab.json`: `exp1=PARTIAL` (`full_ood=0.351477 vs no_gate_ood=0.299693`), `exp2=FAIL` (`t3_continual=0.10577 vs t3_fresh_abl=0.09802`). `iter2_reliability_audit.json` (10 seed): `gated_full=0.2193` vs `gated_nogate=0.2679` vs `gated_random_cv=0.2579` vs `gated_linear=0.5312`. Probe Fase 0 `B3`: data kolinear ambigu `x0==x1` langsung memilih `poly_deg_2` tunggal (`pred(1.5,0.3)=2.25000`, tanpa alternatif). Probe `C1`: VSA 1-hop `0.575`, 2-hop langsung `0.050` (noise). |
| **Keterbatasan Utama** | 1. **Single-hypothesis winner (P0):** Tidak mempertahankan ensemble/posterior hipotesis bersaing maupun prediksi diskriminatif antar-hipotesis.<br>2. **Tidak ada epistemic abstention (P0):** Pada data tidak teridentifikasi (`B3`) atau noise murni (`B4`), sistem tidak memiliki flag `InsufficientEvidence`.<br>3. **Hanya target skalar `target[0]` (P1):** Penemuan hukum simbolik tidak mencakup target vektor/dinamika sistem berpasangan.<br>4. **VSA 1-hop tanpa penalaran multi-hop / deteksi kontradiksi (P1).**<br>5. **Ablasi `Gate` dan transfer sub-mekanisme belum konsisten menang** pada `invention_and_emergence_lab` (`exp1=PARTIAL`, `exp2=FAIL`). |

---

## D. Planning, World Model & Metacognitive Control

| Aspek | Bukti Source Code |
|---|---|
| **Modul / File** | `include/redqueen/simulation/world_model.hpp` (276 baris), `src/simulation/world_model.cpp` (2173 baris), `include/redqueen/control/cognitive_controller.hpp` (374 baris), `src/control/cognitive_controller.cpp` (1550 baris) |
| **Kelas / Fungsi Utama** | `LatentWorldModel` (`observe_and_learn`, `learn_trajectory`, `rollout`, `plan_cem`, `plan_cem_toward_goal`, `plan_graph_waypoints`), `AdaptiveRepresentation`, `DynamicCognitiveGraph`, `PbwmController` (`select_continuous_strategy`, `learn_temporal_continuous`), `SelfEvaluator` |
| **Algoritma & Persamaan** | • **LatentWorldModel:** RSSM berbasis `ContinuousTimeModel` (det_dim=24, stoch_dim=8) + graph transisi empiris dengan pencarian jalur **Dijkstra** berpenalti bahaya (`haz_thresh = rew_mean_ - 1.5*r_std`, `world_model.cpp:1925-1960`).<br>• **PbwmController:** Vektor alokasi strategi kontinu 6D (dapat berkembang >6 channel lewat `DynamicCognitiveGraph`), TD(lambda) kausal dengan atenuasi `gamma_eff` berbasis `causal_continuity_ema_` (`cognitive_controller.cpp:1159-1210`).<br>• **SelfEvaluator:** EMA error + z-score anomaly detection, boost LR 2x saat anomali dan mematikan konsolidasi (`cognitive_controller.cpp:84-88`).<br>• **Procedural Skills (`red_queen_agent.cpp:581-626,3144-3149`):** Maks 16 delta subgoal 1-langkah, digabung dengan `sq_dist < 0.25`. |
| **Bukti Pengujian** | `generalization_12cat_report.json`: `cat10_multistep_planning_hazards PASS` (`-14.87` vs `-41.42`), `cat11_delayed_feedback PASS` (`2.25` vs `-0.15`). `reengineering_report.json`: `exp_g_20seeds_unseen PASS (20/20, latch=100%)`, namun `exp_a_strategy_emergence PARTIAL` (`v2_util=0.7980 vs no_disc_abl=0.8282`). `open_ended_discovery_suite.json`: `test_c PARTIAL` (`dyn=0.4396 vs static6=0.4369`), `test_d PARTIAL` (`on=0.4028 vs off=0.3935`). |
| **Keterbatasan Utama** | 1. **Klaim keuntungan ekspansi channel/objektif dinamis belum terbukti fungsional** (`test_c`, `test_d`, `exp_a` semua `PARTIAL` karena kalah tipis terhadap ablasi statis).<br>2. **Procedural skills tanpa context/obstacle gating (P2):** Disuntikkan mentah ke iterasi 0 `plan_autonomous_subgoals`.<br>3. **Surrogate gradient campuran hardcoded (P2):** `chan_grad` di `red_queen_agent.cpp:2539-2617` mencampur gradien analitik dengan bonus heuristik (`+0.35`, `+0.38*tanh(...)`, `+0.14*(1-dam_fam)*tanh(ep_kl)`).<br>4. **Pemetaan label strategi diskrit tetap 4 enum** (`gains_to_dominant_summary`). |

---

## E. Reliability, Observability & Reproducibility

| Aspek | Bukti Source Code & Verifikasi |
|---|---|
| **Modul / File** | `include/redqueen/core/fingerprint.hpp` (286 baris), `include/redqueen/core/memory_arena.hpp` (229 baris), `include/redqueen/diag/diagnostics.hpp` (497 baris), `src/diag/diagnostics.cpp` (1132 baris), `src/diag/replay.cpp` (550 baris), `src/diag/state_inspector.cpp` (444 baris) |
| **Status Aktual** | • 7 JSON eksperimen aktif berbagi `source_hash = 090727a979903395 (61 files)`.<br>• `audit_manifest.json` di `redqueen/logs/` masih usang (`790cb9b488fc550e`, 50 files — sisa pre-Iteration 4).<br>• Build bersih 0 warning (`-Wall -Wextra -Wpedantic -Werror`), 11/11 unit test PASS, `-mno-avx2` scalar parity PASS, ASan/UBSan/LSan PASS (bukti milestone Stage 5 sebelumnya).<br>• `verify_lab_logs.py`: exit `0`, `--gen12`: exit `0`, `--stage11`: exit `1` (karena `exp_11_6` ambang diskrit `1.0 vs 1.0`, walau `full_mse=0.02124 vs abl_mse=0.15346`).<br>• **Celah instrumentasi (P2):** Dalam `DiagnosticSession TRACE`, subsistem `Controller`, `WorldModel`, dan `Replay` belum memiliki satu pun pemanggilan `diag::Subsystem::*` di seluruh `redqueen/src/`. |
| **Memory Accounting** | `tracked_live_bytes=0` pada semua laporan aktif, tetapi secara eksplisit diberi catatan `excludes_stl_heap` (`tracking_scope: aligned_buffer_only_excludes_stl_heap`). Kebocoran heap STL tetap diverifikasi via LSan pada unit test. |

---

## F. Cross-Mechanism Information Flow Audit

Tabel berikut memetakan aliran data aktual pada siklus `deliberate_step` (berdasarkan pembacaan kode dan verifikasi probe `C3`, `C4`, `C5`, serta `DiagnosticSession TRACE`):

| Edge / Jalur | Status Aktual | Bukti |
|---|---|---|
| `Input -> AdaptiveRepresentation` | **AKTIF** | Encoded latent `z` mengalir ke neural cores & concept matcher (`Representation: 1` event pada inisialisasi/perubahan). |
| `Rep -> Predictive/CfC/e-prop` | **AKTIF** | Prediksi 3-jalur dihitung setiap step, digabung dengan precision weighting (`Prediction: 20`). |
| `Memory (DAM) -> Prediction` | **AKTIF** | `dam_familiarity` & recall key-value memengaruhi uncertainty & blend output (`Memory: 20`). |
| `Memory (WorkingMemory) -> Reasoning/Planning` | **PUTUS (WRITE-ONLY)** | Hanya `occupied` bit yang dibaca (`red_queen_agent.cpp:1237`); probe `C4` `max_pred_diff = 0.000000`. |
| `Reasoning (vsa_kb_) -> deliberate_step` | **PUTUS (API-ONLY)** | Hanya dibaca lewat panggilan eksternal `query_relation()` (`baris 2764`); probe `C5` `max_pred_diff = 0.000000`. |
| `Hypothesis -> Prediction (scalar target[0])` | **AKTIF (PARSIAL)** | `active_hyp_` dievaluasi saat `has_scalar_probe=true`; hanya `target[0]`, pemenang tunggal. |
| `Feedback -> Consolidation -> PC` | **AKTIF** | Probe `C3`: `PC_W0 delta = 0.057620`. |
| `Feedback -> Consolidation -> CfC / e-prop / WorldModel` | **PUTUS (TIDAK ADA HOOK)** | Probe `C3`: `CfC_h delta = 0.000000`, `WorldModel_obs delta = 0.000000`; `consolidate_replay_into` hanya menerima `PredictiveCodingNetwork`. |
| `WorldModel -> Planning -> Decision` | **AKTIF SAAT `plan_autonomous_subgoals`** | Terbukti pada `cat10`, `exp_d`, `exp_g` (20/20); belum terinstrumentasi `diag::Subsystem::WorldModel` maupun `Controller`. |
| `Metacognition -> Learning/Strategy` | **AKTIF (PARSIAL)** | `Metacognition: 20` events, namun `exp_a`, `test_c`, `test_d` kalah tipis dari ablasi statis. |
