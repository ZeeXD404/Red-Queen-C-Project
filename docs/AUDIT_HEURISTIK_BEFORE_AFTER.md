# Audit Heuristik & Batasan Kognitif (Before vs After di `/redqueen/`)

Dokumen ini memisahkan secara jujur apa yang merupakan **infrastruktur komputasional**, apa yang **benar-benar sudah menjadi mekanisme adaptif**, dan apa yang **masih berupa batas arsitektural** setelah iterasi rekayasa ulang terbaru langsung di **`/redqueen/`**.

---

## 1. Perbandingan Before vs After

| Area | Kondisi Sebelumnya | Perubahan yang Diimplementasikan di `/redqueen/` | Status Jujur |
|---|---|---|---|
| **Operator Matematika (`MathProcessor`)** | AST terbatas pada grammar operasi diskrit tetap + `MacroCall`. | Ditambahkan `LearnedOperatorPrimitive` (`SymNode::Op::LearnedOp`) + Pass 3 sintesis operator kontinu residual (Adam + basis `tanh`) di `discover_multivariate_law()`. | **Maju nyata**, namun keluarga basis (`tanh`) & optimizer Adam masih dirancang programmer. |
| **Topologi Kognitif Kontrol (`DynamicCognitiveGraph`)** | Hanya 6 kanal gain `kNumCognitiveGains = 6` tanpa node perantara dinamis. | Ditambahkan `DynamicCognitiveGraph` (6 hub + operator node runtime spawn/adapt/prune) yang menyuplai 6 slot aferen non-overlapping di atas `meta_feat`. | **Maju nyata** pada topologi internal; **6 kanal aktuasi** utama tetap berjumlah 6. |
| **Representasi Masukan (`AdaptiveRepresentation`)** | `raw_dim = 12` variabel telemetri tetap. | `raw_dim` dinamis `2*obs_dim + target_dim + 10` (`obs`, `obs_delta`, `err`, + 10 sinyal hub) + `expand_input_channel()` saat runtime. | **Maju nyata**; agen belum bisa menciptakan sensor fisik baru di luar aliran input yang diberikan lingkungan. |
| **Pemicu Plastisitas Struktural** | Jadwal kaku `step_count_ % 25`. | Diganti `formulate_learning_objective()` (`LearningObjectiveKind`: berbasis turunan *learning progress* & plateau error/aliasing) dengan cooldown minimum. | **Maju nyata** (event-driven belajar); angka cooldown refrakter masih ada sebagai pagar stabilitas. |
| **Perencanaan Subgoal (`plan_autonomous_subgoals`)** | `kSubPop`, `kElites`, `kIters` tetap dan tanpa memori keterampilan prosedural. | Menambahkan `ProceduralSkillLibrary` (seeding skill relatif) + skala anggaran adaptif terhadap ketidakpastian epistemik world model (`kSubPop = 24/28`). | **Maju terbatas**; algoritma pencarian tetap CEM 2-tahap. |
| **Familiaritas DAM (`red_queen_agent.cpp`)** | **Bug**: `sq_dist(obs, dam_key)` membandingkan observasi mentah (`||obs||≈2`) dengan `dam_key` ternormalisasi (`||dam_key||=1`). | Membandingkan arah observasi ternormalisasi vs `dam_key` + ketajaman sudut (`pow(dam_cos, 8)`). Separation `FAM≈0.98` vs `NOV≈0.02`. | **Bug diperbaiki total** (tanpa task hints). |
| **Komitmen `g_mem` vs Neural** | **Celah**: `g_mem * dam_familiarity` memberi fallback gratis ke `neural_pred` pada stimulus baru. | `mem_blend = clamp(g_mem, 0, 1)` sehingga menaikkan `g_mem` benar-benar berkomitmen pada recall memori. | **Bug diperbaiki**, namun metakognisi `exp_11_5` masih belum konsisten mengalahkan baseline `fast` dalam 160 langkah latih. |
| **EMA Hipotesis & Masa Refrakter (`exp_11_2`)** | EMA error teracuni setelah perubahan rezim menyebabkan `falsif=0` di seed `202612`. | `ref_err = clamp(hyp_err_ema_, 1e-4, 0.08)`, pemangkasan prefiks anomali `cur_sq > max(0.18, 8*ref_err)`, refrakter `steps_since_hyp_rev_ >= 6`. | **Selesai & PASS di kedua seed (`202611` & `202612`)**. |
| **Quality Gate (`Makefile`)** | `make test` tidak menjalankan `stage11`; `reengineering_lab` terlalu lambat (~91s–241s). | `stage11` dimasukkan ke target `test`; `reengineering_lab` default mode `--quick` (~41.5s) dan target baru `reengineering_lab_full` (`--full`). | **Selesai** (kini kegagalan `stage11` tidak bisa tersembunyi). |
| **Bug Slot Aferen & Bias Kontroler** | Saat `active_rep_dim` tumbuh (`18..21`), slot aferen hub tertimpa; bias `b_cont_actor_` mengunci kebijakan. | Reservasi 6 slot hub non-overlapping (`max(meta_max_rep_dim, 8) + 6`), `lr` bias `0.25 * lr_actor`, normalisasi dimensi jarak konteks `StrategyLibrary`, `trace_lambda = 0.30` untuk meta-controller, *metabolic resting bias*. | **Memperbaiki `exp_d` (`0/4 -> 3/4 PASS`)** dan **`exp_g` (`1/6 -> 2/6`)**, tetapi `exp_11_5` masih sensitif terhadap seed. |

---

## 2. Pemisahan Infrastruktur vs Batasan Kognitif Terbuka

- **Infrastruktur yang Sah Tetap Ada**: `MemoryTracker` (`live_bytes = 0`), `CognitiveBudget` (`max_ram_bytes = 128 MB`, `max_strategies = 24`, `max_operators = 16`, `max_concept_prototypes = 256`), penjagaan numerik (`clamp`, `isfinite`, epsilon), serta masa refrakter/cooldown anti-osilasi.
- **Batasan Kognitif yang Belum Sepenuhnya Terpecahkan**:
  1. `kNumCognitiveGains = 6` masih tetap sebagai ruang aktuasi primer.
  2. World model Gaussian masih meratakan diskontinuitas biner (mis. `latch` di `exp_g`/`exp_11_8`).
  3. Actor-Critic kontinu online 2-lapis pada jendela pendek (`160` langkah `FAM/NOV`) masih memiliki varians antar-seed yang cukup besar (`exp_11_5`).
