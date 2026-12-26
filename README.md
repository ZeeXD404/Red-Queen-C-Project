<div align="center">

# PROYEK RED QUEEN

<img width="1254" height="1254" alt="1000245844" src="https://github.com/user-attachments/assets/94f81e98-7d5d-472f-85f7-2921d2b11661" />

**Arsitektur Kognitif Buatan Non-Transformer Berbasis C++20 yang Terinspirasi Prinsip Komputasi Otak Manusia**

<p>
  <img src="https://img.shields.io/badge/C%2B%2B-20%20Native-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++20 Native" />
  <img src="https://img.shields.io/badge/Architecture-Non--Transformer-8A2BE2?style=for-the-badge" alt="Non-Transformer" />
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%2F%20no--FMA--contract-008080?style=for-the-badge" alt="SIMD AVX2" />
  <img src="https://img.shields.io/badge/Sanitizer-ASan%20%2B%20UBSan%20%2B%20LSan-2E8B57?style=for-the-badge" alt="ASan UBSan LSan" />
  <img src="https://img.shields.io/badge/AlignedBuffer-live__bytes%20%3D%200-success?style=for-the-badge" alt="Zero Tracked AlignedBuffer Leaks" />
  <img src="https://img.shields.io/badge/Milestone-Stage%206.2%20Complete-1f6feb?style=for-the-badge" alt="Stage 6.2 Complete" />
  <img src="https://img.shields.io/badge/License-Pending%20Review-lightgrey?style=for-the-badge" alt="License Pending" />
</p>

<p>
  <a href="#ikhtisar-arsitektur">Arsitektur</a> &nbsp;•&nbsp;
  <a href="#subsistem-modular-saat-ini">Subsistem</a> &nbsp;•&nbsp;
  <a href="#milestone-stage-61--stage-62">Stage 6.1–6.2</a> &nbsp;•&nbsp;
  <a href="#membangun--menjalankan-pengujian">Build & Uji</a> &nbsp;•&nbsp;
  <a href="#status-pengujian--tolok-ukur-terbaru">Hasil Uji</a> &nbsp;•&nbsp;
  <a href="#cakupan--batasan-ilmiah">Batasan Ilmiah</a> &nbsp;•&nbsp;
  <a href="#struktur-direktori">Direktori</a>
</p>

</div>

---

**PROYEK RED QUEEN** adalah arsitektur kecerdasan komputasional mandiri berbasis **C++20 native** (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`) tanpa menggunakan LLM, tanpa arsitektur Transformer (*scaled dot-product self-attention*), tanpa tabel pencarian statis (*lookup table*), dan tanpa templat respons.

> [!IMPORTANT]
> Seluruh angka metrik, status kelulusan maupun kegagalan, *source fingerprint*, dan ruang lingkup memori di dokumen ini mencerminkan keluaran pengujian aktual pada **Stage 6.2** (`source_hash = e826b4d0a6a56e4e`, `66` berkas). Catatan memori `tracked_aligned_live_bytes = 0` secara eksplisit hanya mencakup alokasi `AlignedBuffer` (tidak mencakup alokasi heap STL); kebocoran heap STL diuji terpisah melalui *LeakSanitizer* dan metrik `uordblks` / `VmRSS`.

---

## Ikhtisar Arsitektur

Seluruh subsistem kognitif, memori aktif, pembelajaran berkelanjutan, kontrol adaptif, dan diagnostik diorkestrasi oleh `RedQueenAgent` (`deliberate_step` untuk siklus kognitif penuh dan `cognitive_step` untuk siklus reaktif cepat/CLS).

```mermaid
flowchart TB
    subgraph INFRA["Fondasi Numerik, Memori & Provenance"]
        Linalg["math/linalg<br/>(AVX2 + paritas skalar, no-FMA-contract)"]
        Mem["MemoryTracker & AlignedBuffer<br/>(cakupan: AlignedBuffer saja)"]
        FP["ExperimentFingerprint<br/>(source_hash + binary_hash)"]
        Diag["diag/DiagnosticSession<br/>(TRACE JSONL, checksum, Replay, OFF == TRACE)"]
    end

    Input(["Observasi / Target Opsional / Goal / Aksi / dt"])

    subgraph PERCEPT["Pemrosesan Prediktif & Waktu-Kontinu (+ EWC)"]
        PC["PredictiveCodingNetwork<br/>(Variational Free Energy + Fisher/EWC)"]
        CfC["ContinuousTimeModel<br/>(CfC & RK4-LTC + Fisher/EWC)"]
        Eprop["EpropRecurrentNetwork<br/>(ALIF + causal e-prop + proteksi pruning)"]
    end

    subgraph MEMORY["Memori Aktif & Berversi (Stage 6.1 + Hardening)"]
        WM["WorkingMemory<br/>(Go/NoGo, retrieval aktif, deteksi konflik)"]
        DAM["DenseAssociativeMemory<br/>(Log-sum-exp, versi, resolusi konflik, disambiguasi radial)"]
        CLS["ComplementaryLearningSystem<br/>(Interleaved Replay hipokampus-neokorteks)"]
    end

    subgraph CL["Pembelajaran Berkelanjutan (Stage 6.2)"]
        Bank["ConsolidationBank<br/>(validasi skema, dedup, prioritas selektif, penundaan konflik)"]
    end

    subgraph REASON["Penalaran Simbolik, Matematis & Sintesis Mekanisme"]
        VSA["VsaReasoningEngine<br/>(HDC D=2048, KB O(D) inkremental, kapasitas & konflik)"]
        MathP["MathProcessor<br/>(AST, Kalkulus, Bisection, BIC, hipotesis ter-scope)"]
        Synth["MechanismSynthesizer<br/>(komposisi operator & validasi kausal)"]
    end

    subgraph SIM_CTRL["Simulasi Internal, Kontrol Adaptif & Evaluasi"]
        WModel["LatentWorldModel<br/>(CfC-RSSM + RLS + graf transisi + CEM + EWC)"]
        Ctrl["AdaptiveRepresentation, DynamicCognitiveGraph & PbwmController<br/>(TD(lambda), kanal dinamis, objektif dinamis)"]
        Eval["SelfEvaluator<br/>(Surprise z-score, guard NaN/Inf, modulasi plastisitas)"]
    end

    Output(["Prediksi, Hipotesis, Sub-Tujuan, Aksi & Keputusan Routing"])

    Input --> PC
    Input --> CfC
    Input --> Eprop
    PC --> Eval
    CfC --> Eval
    Eprop --> Eval

    PC --> DAM
    DAM --> CLS
    DAM --> WM
    CLS -.->|"interleaved replay"| PC

    Input --> Bank
    DAM --> Bank
    Bank -->|"replay selektif (cl_rng_ terisolasi)"| PC
    Bank -->|"preserve_live_state=true"| CfC
    Bank -->|"preserve_live_state=true"| Eprop
    Bank -->|"transisi terisolasi"| WModel
    Bank -.->|"promosi konsep stabil"| VSA

    WM --> VSA
    VSA --> MathP
    MathP --> Synth
    Eval -->|"surprise / regime shift"| MathP
    Eval -->|"modulasi plastisitas"| PC
    Eval -->|"status & kejutan"| Ctrl

    DAM --> Ctrl
    WM --> Ctrl
    Eprop --> Ctrl
    PC --> WModel
    CfC --> WModel
    Ctrl --> WModel
    Ctrl --> MathP
    Ctrl --> DAM

    WModel --> Output
    MathP --> Output
    PC --> Output
    Eprop --> Output

    INFRA -.->|"kernel, alokasi & jejak read-only"| PERCEPT
    INFRA -.->|"kernel, alokasi & jejak read-only"| MEMORY
    INFRA -.->|"kernel, alokasi & jejak read-only"| CL
    INFRA -.->|"kernel, alokasi & jejak read-only"| REASON
    INFRA -.->|"kernel, alokasi & jejak read-only"| SIM_CTRL
```

---

## Subsistem Modular Saat Ini

| Domain | Berkas / Kelas Utama | Mekanisme Inti |
| :--- | :--- | :--- |
| **Neural & Waktu-Kontinu** | `neural/cfc_cell.{hpp,cpp}` (`ContinuousTimeModel`)<br/>`neural/eprop_rnn.{hpp,cpp}` (`EpropRecurrentNetwork`) | Dinamika *CfC* & *RK4-LTC* untuk `dt` tidak beraturan (*Hasani et al., 2021, 2022*); jaringan *spiking ALIF + causal e-prop* dengan *eligibility traces* lokal tanpa BPTT (*Bellec et al., 2020*); ditambah stabilisasi diagonal Fisher/EWC, proteksi *pruning* sinaps penting (`omega_W_rec > 0.02`), dan *replay* yang menjaga *live state* (`preserve_live_state = true`). |
| **Pemrosesan Prediktif** | `neural/predictive_coding.{hpp,cpp}` (`PredictiveCodingNetwork`) | Pengodean prediktif hierarkis berbasis *Variational Free Energy* (*Rao & Ballard, 1999; Whittington & Bogacz, 2017*), *structural reorganization*, redaman langkah tepi atas (`x^2 > 1.0`), serta buffer EWC/anchor yang selaras saat ukuran layer berubah. |
| **Memori Kerja** | `memory/working_memory.{hpp,cpp}` (`WorkingMemory`) | Slot aktif dengan gerbang *Go/NoGo* kontinu (*O'Reilly & Frank, 2006*), *keyed retrieval* berbasis kemiripan & kedaluwarsa, peluruhan *salience*, deteksi konflik payload, dan eviksi slot bernilai rendah. |
| **Memori Asosiatif & CLS** | `memory/associative_memory.{hpp,cpp}` (`DenseAssociativeMemory`, `ComplementaryLearningSystem`) | Energi polinomial non-atensi (*Krotov & Hopfield, 2016*) dengan *log-sum-exp* aman-*overflow*/*underflow* (`energy()`, `log_abs_energy()`), manajemen versi & resolusi konflik eksplisit, kebijakan retensi/overflow (`RejectWhenProtectedFull` / `CompactLowestPriorityCandidate`), **disambiguasi kulit radial Euclidean** untuk kunci kolinear, dan *interleaved replay* (*McClelland et al., 1995*). |
| **Pembelajaran Berkelanjutan** | `learning/continual_learning.{hpp,cpp}` (`ConsolidationBank`) | Skema `ExperienceRecord` terpadu (memisahkan observasi-target dan transisi `(prev_obs, action -> next_obs, reward, dt)`), validasi `NaN`/`Inf`/dimensi, kompresi duplikat dekat, *signature* konteks otonom tanpa label tugas, penundaan konflik hingga diselesaikan, skoring prioritas multi-faktor, batas kapasitas (`max_experiences`, `max_memory_bytes`), dan 5 mode seleksi replay untuk ablasi. |
| **Penalaran Simbolik (VSA/HDC)** | `reasoning/vsa_reasoning.{hpp,cpp}` (`VsaReasoningEngine`) | *Vector Symbolic Architecture* ($D=2048$, *Kanerva, 2009*) dengan pembaruan KB $O(D)$ inkremental, batas `max_facts` & memori byte, proteksi fakta kritis/konflik belum selesai, deteksi status query (`Clear`, `Ambiguous`, `UnresolvedConflict`, `NoMatch`), serta kalibrasi SNR. |
| **Matematis & Hipotesis** | `reasoning/math_processor.{hpp,cpp}` (`MathProcessor`) | Parser AST *recursive-descent*, kalkulus numerik, *bisection*, penemuan hukum multivariat berbasis BIC, perpustakaan makro/operator terpelajari, dan *context-scoped hypothesis bank* (`hyp_bank_`). |
| **Sintesis Mekanisme** | `reasoning/mechanism_synthesizer.{hpp,cpp}` (`MechanismSynthesizer`) | Sintesis & validasi kausal *sub-mechanism* dan *computation graph* (fan-out, *gating*, deduplikasi) dengan imutabilitas snapshot saat evaluasi silang. |
| **Simulasi & World Model** | `simulation/world_model.{hpp,cpp}` (`LatentWorldModel`) | *CfC-RSSM* (*Hafner et al., 2019*) + estimasi *non-stationary drift* RLS + graf topologi transisi episodik & sampel bahaya (*hazard*) + perencana *CEM* + `consolidate_transition_replay()` terisolasi dari *live latent state* dan graf. |
| **Kontrol Adaptif & Evaluasi** | `control/cognitive_controller.{hpp,cpp}` (`AdaptiveRepresentation`, `DynamicCognitiveGraph`, `PbwmController`, `SelfEvaluator`) | Pertumbuhan dimensi representasi adaptif, kanal kontrol & objektif dinamis, *TD(lambda)* temporal untuk kredit tertunda, gerbang *Basal Ganglia* (*1-2-AX*), dan deteksi anomali *surprise* dengan proteksi ketat terhadap `NaN`/`Inf`. |
| **Orkestrator Agen** | `engine/red_queen_agent.{hpp,cpp}` (`RedQueenAgent`) | Integrasi seluruh subsistem pada `deliberate_step()` (termasuk replay selektif berkelanjutan & routing lintas subsistem `PC/CfC/Eprop/WM/VSA`) dan `cognitive_step()` (jalur reaktif cepat + ingesti `cl_bank_` + stabilisasi anchor tanpa mengganggu koreksi mandiri *regime shift*). |
| **Diagnostik, Replay & Provenance** | `diag/{diagnostics,state_inspector,replay}.{hpp,cpp}`, `core/{fingerprint,memory_arena,profiler}.hpp` | Pencatatan terstruktur JSONL ber-*checksum* berantai, *state snapshot/diff* read-only, reproduksi replay bit-exact, `cl.*` / `vsa.*` events, `ExperimentFingerprint` tahan perubahan CWD, serta jaminan **determinisme bit-identik `OFF == TRACE`** (`cl_rng_` terisolasi). |

---

## Milestone Stage 6.1 → Stage 6.2

- **Stage 6.1 (Active Memory & Conflict Resolution)** — Integrasi aktif `WorkingMemory`, `VsaReasoningEngine`, dan `DenseAssociativeMemory` dengan deteksi konflik/ambiguitas, stabilitas `log_abs_energy()`, dan verifikasi kausal (`C2`, `C4`, `C5`, `C6`, `C7`).
- **Stage 6.1 Hardening (Hard Gate A)** — Retensi versi DAM berbatas konservasi (`DAM-R1..DAM-R10`), kapasitas VSA & pembaruan inkremental $O(D)$ (`VSA-C1..VSA-C10`), serta stabilitas jangka panjang 1k/5k/10k langkah (`LRS-1..LRS-4`).
- **Stage 6.2 (Continual Learning & Memory Consolidation)** — `ConsolidationBank` terpadu, stabilisasi Fisher/EWC lintas 4 inti neural (`PC`, `CfC`, `ALIF e-prop`, `WorldModel`), disambiguasi radial DAM untuk kunci kolinear (`Exp A3`), penundaan & resolusi konflik (`Exp A2`), penjadwalan berbatas (`consolidate_budgeted()`), routing lintas subsistem termasuk promosi semantik VSA, dan ablasi 5×2 mode replay × EWC (`CL-1..CL-10`).
- **Batas Tahap Saat Ini:** Stage **6.3, 6.4, dan 6.5 belum dimulai**.

---

## Membangun & Menjalankan Pengujian

Lingkungan build membutuhkan kompiler C++20 dengan dukungan AVX2 (`g++ 12.2.0` digunakan pada verifikasi terakhir) dan Python 3 stdlib untuk auditor log.

```bash
# 1. Uji inti Stage 6.2 (Continual Learning & Ablasi CL-1..CL-10)
make -C redqueen -j3 stage6_2_tests

# 2. Regresi reliabilitas, diagnostik, memori aktif, hardening, dan integrasi
make -C redqueen -j3 stage1 stage1_reliability stage2 stage3 stage4 stage5 stage6 stage8 v2_tests diag_tests stage2_3_regressions stage6_1_tests stage6_1_hardening

# 3. Suite eksperimen & audit eksternal
make -C redqueen stage7
make -C redqueen gen12
make -C redqueen iter2_audit
make -C redqueen reengineering_lab
make -C redqueen stage11

# 4. Sanitizer (ASan + UBSan + LSan): bangun paralel lalu jalankan per biner agar bebas timeout
make -C redqueen -j3 sanitize-build
make -C redqueen sanitize-stage1
make -C redqueen sanitize-stage6_1
make -C redqueen sanitize-hardening
make -C redqueen sanitize-stage6_2
make -C redqueen sanitize-v2

# 5. Verifikasi paritas skalar (-mno-avx2) di direktori build terpisah
make -C redqueen -j3 BUILD_DIR=build_scalar BASE_CXXFLAGS='-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude' stage6_2_tests
```

---

## Status Pengujian & Tolok Ukur Terbaru

*Fingerprint* sumber terakhir: **`e826b4d0a6a56e4e` (`66` berkas)** — log runtime `stage7`, `gen12`, dan `stage11` direkam pada kode runtime identik **`eeacc50065fb4cc1`** (perubahan sesudahnya hanya perbaikan sintaks kunci JSON duplikat pada `tests/test_stage6_2_continual_learning.cpp`).

### Ringkasan Suite Utama

| Target | Status | Bukti Kunci |
| :--- | :---: | :--- |
| `stage6_2_tests` | **PASS (16/16)** | `redqueen/logs/stage6_2_continual_results.json` valid, `OFF == TRACE` exact, paritas skalar `-mno-avx2` 16/16 |
| `stage1_reliability` | **PASS (61/61)** | F-07 (`NaN`/`Inf`), F-08 (scope `MemoryTracker`), F-14 (stabilitas numerik), F-18 (fingerprint), S1.1 (arena) |
| `stage2_3_regressions` | **PASS (6/6)** | `F-01` (`pre=0.149096 -> post=0.0297008 vs no_consol=0.149096`), `F-02`, `F-04/05`, `F-06`, `F-10`, `F-12` |
| `stage3` + `exp_stage3_lab` | **PASS** | PC energy monotonic, CfC vs RK4-LTC, ALIF e-prop 100% vs LIF 68.33% |
| `stage4` / `stage5` / `stage6` | **PASS** | DAM `p=8` 100%, CLS replay, VSA/BIC/PBWM 1-2-AX 100%, RSSM + CEM planning |
| `stage7` (`red_queen_lab`) | **PASS (10/10)** | `[AUDIT PASS]`, `cat_08` `0.306817 -> 0.003907`, `cat_09` `0.000378 vs 0.152901`, `ExactBitIdentical=true`, `MultiSeedOK=true` |
| `stage8` | **PASS** | `Regime1 AdaptiveMSE=0.003067 vs FrozenMSE=0.227611`, `avg_step_ms=0.2015 ms` |
| `v2_tests` | **PASS** | Representasi adaptif, TD(lambda), `MechanismSynthesizer`, RLS drift, saluran & objektif dinamis |
| `diag_tests` | **PASS (26/26)** | `OFF_DETACHED..TRACE` bit-exact, konkurensi 6 thread, deteksi *tampering* & divergensi replay |
| `stage6_1_tests` | **PASS (30/30)** | WM 9 skenario, VSA 9 skenario, DAM `energy`/`log_abs_energy`, kausal C2/C4/C5/C6/C7 |
| `stage6_1_hardening` | **PASS (24/24)** | DAM-R1..R10, VSA-C1..C10, stabilitas 1k/5k/10k langkah & replay bit-identik |
| `gen12` (`generalization_suite_12cat`) | **PASS (12/12)** | `[GEN12 AUDIT PASS]`, 120 seed run, `cat08` `2.68e-13 vs 27.436`, `cat12` `0.011033 vs 0.060597` |
| `iter2_audit` | **PASS** | Pair A–G lulus, *shift wins* 10/10, `Interleaved` **10/10** (`0.450766`), uji numerik & stres lulus |
| `reengineering_lab` (quick) | **5/7 PASS, 2 PARTIAL** | `exp_a_strategy_emergence` & `exp_b_rep_growth`: struktural PASS, fungsional vs ablasi FAIL *(pra-eksisting)* |
| `stage11` (`stage11_cognitive_audit`) | **7/8 PASS, 1 FAIL** | `exp_11_5_metacognition` **PASS** (`meta_util=0.7099`). `exp_11_6_spiking_integration` **FAIL / MULTI-SEED FAIL** *(pra-eksisting: `spiking_acc=1`, `no_spike_abl_acc=1`, namun `full_mse=0.01588 < abl_mse=0.59560`)* |

### Hasil Kunci Stage 6.2 (`CL-1..CL-10`, 3 seed: `202610, 202620, 202630`)

| Uji | Ringkasan Hasil Aktual |
| :--- | :--- |
| **CL-1 (Overlapping A→B)** | Stabilized (`SelectivePriority + EWC`): `A=0.0201 -> 0.7329`, `B=0.1614`, `forg=0.7128` vs `NoReplay+NoEWC`: `A=0.0239 -> 0.9810`, `B=0.0595`, `forg=0.9571` |
| **CL-2 (Collinear Shifts 0, +8, +16)** | DAM radial MSE `0.000000, 0.000000, 0.000636`; agen rata-rata MSE **`0.1042`** (vs ledakan baseline historis `127.4`) |
| **CL-3 (Disjoint 4-Task A→B→C→D)** | Stabilized: `forg=0.0847`, `final_mse=0.1227` vs `NoReplay+NoEWC`: `forg=0.1137`, `final_mse=0.1431` |
| **CL-4 (Conflict A→−A)** | Konflik ditunda (`deferred=1`, `unresolved=2`, tidak masuk replay) lalu diselesaikan eksplisit (`unresolved_after=0`) |
| **CL-5 (Ablasi 5×2)** | Mean MSE terbaik: `SelectivePriority + EWC=ON` (**`0.447136`**) vs `UniformRandom` (`0.472006`), `FifoRecency` (`0.448467`), `RecentOnly` (`0.527394`), `NoReplay` (`0.519328`) |
| **CL-6 (Hook 4 Subsistem)** | PC EWC + `structural_reorganize()` aman (`imp=0.1502`), CfC `drift=0.000000`, e-prop `imp=4.9967`/`active_syn=232`, WorldModel `drift=0.000000`/`nodes=1` |
| **CL-7 (Routing Lintas Subsistem)** | `pc=2,cfc=2,eprop=2,wm=1,vsa=2,deferred=0` (`symbolic_promotions=2`) |
| **CL-8 (Validasi & Dedup)** | Menolak `5` input invalid (`NaN`/`Inf`/kosong/`dt < 0`/dimensi transisi tidak cocok) dan mengompresi `1` duplikat dekat |
| **CL-9 (5.000 Langkah Terbatas)** | `max_bank=128/128`, `max_bytes=108768/524288`, `total_evicted=4872` |
| **CL-10 (Determinisme & Event)** | `exact_predictions=true`, `exact_stats=true`, `unique_cl_events=5`, `total_cl_events=52` |

### Verifikasi Sanitizer (`ASan + UBSan + LSan`)

Seluruh 5 biner sanitizer (`test_stage1_reliability_san`, `test_stage6_1_active_memory_san`, `test_stage6_1_hardening_san`, `test_stage6_2_continual_learning_san`, `test_v2_adaptive_san`) **lulus dengan 0 error ASan, 0 error UBSan, dan 0 kebocoran LSan**.

---

## Cakupan & Batasan Ilmiah

> [!WARNING]
> Dokumentasi ini melaporkan kemampuan dan batasan yang benar-benar terukur tanpa menyembunyikan kegagalan atau *trade-off*.

- **Bukan Pemahaman Bahasa Alami Terbuka:** Seluruh siklus kognitif memproses vektor numerik, ekspresi matematika/AST, dan simbol VSA internal — bukan NLP percakapan bebas.
- **Trade-Off Stabilitas–Plastisitas pada Tugas Tumpang Tindih:** Pada `CL-1` dan `CL-5`, dua fungsi non-linear berlawanan di domain input yang sama pada satu ruang parameter bersama tetap tidak mungkin mencapai error nol sekaligus tanpa *task conditioning* atau *head* terpisah.
- **Temuan Pra-Eksisting yang Tetap Terbuka:** `exp_11_6_spiking_integration` pada `stage11` masih gagal pada gerbang akurasi relatif (karena ablasi tanpa *spiking* juga mencapai akurasi `1.0`), `reengineering_lab` memiliki 2 hasil `PARTIAL` (`exp_a`, `exp_b`), dan jalur `Seq A_after_B` pada `iter2_audit` yang langsung memanggil `pc_net` tanpa `ConsolidationBank` masih `0.907129 (1/10)`.
- **Cakupan `MemoryTracker`:** `tracked_aligned_live_bytes` hanya melacak alokasi `AlignedBuffer` dan **tidak** otomatis menghitung heap STL (`std::vector`, `std::string`, dll.).
- **Pelatihan World Model:** `LatentWorldModel::learn_trajectory` memakai BPTT analitis + Adam untuk dinamika RSSM/CfC (bukan Transformer, namun tidak sepenuhnya lokal secara biologis seperti *Predictive Coding* dan *e-prop*).

---

## Struktur Direktori

```text
.
├── redqueen/
│   ├── include/redqueen/              # Header modular: arch, control, core, diag, engine, learning, math, memory, neural, reasoning, simulation
│   ├── src/                           # Implementasi C++20 native (16 unit sumber inti)
│   ├── tests/                         # Uji unit, integrasi, regresi, memori aktif, hardening & continual learning (14 berkas)
│   ├── experiments/                   # Lab 10 kategori, gen12, iter2_audit, reengineering_lab, stage11 & suite penemuan (9 berkas)
│   ├── scripts/
│   │   ├── run_full_audit.sh          # Skrip orkestrasi audit
│   │   └── verify_lab_logs.py         # Auditor log independen berbasis Python stdlib
│   ├── logs/                          # Artefak JSON/CSV eksperimen & hasil audit Stage 6.1–6.2
│   └── Makefile                       # Target build rilis AVX2, paritas skalar, & sanitizer ASan+UBSan+LSan
├── docs/                              # 68 dokumen riset, audit Iterasi 2–4, Stage 1.1–5, Diagnostik, Stage 6.1, Hardening & Stage 6.2
├── LICENSE_PROPOSAL.md                # Usulan lisensi menunggu persetujuan pemilik
└── README.md                          # Ringkasan arsitektur aktual & indeks bukti eksperimen
```

### Indeks Dokumen Terbaru
- **Stage 6.2:** `docs/STAGE_6_2_ARCHITECTURE.md`, `docs/STAGE_6_2_IMPLEMENTATION_REPORT.md`, `docs/STAGE_6_2_CONTINUAL_LEARNING_EXPERIMENTS.md`, `docs/STAGE_6_2_ABLATION_REPORT.md`, `docs/STAGE_6_2_REGRESSION_REPORT.md`, `docs/STAGE_6_2_FINAL_STATUS.md`
- **Stage 6.1 & Hardening:** `docs/STAGE_6_1_FINAL_STATUS.md`, `docs/STAGE_6_1_HARDENING_FINAL_STATUS.md`, `docs/STAGE_6_1_MEMORY_CAPACITY_AUDIT.md`, `docs/STAGE_6_1_REGRESSION_REPORT.md`
- **Diagnostik & Reproduksibilitas:** `docs/DIAGNOSTIC_ARCHITECTURE.md`, `docs/DIAGNOSTIC_VALIDATION_REPORT.md`, `docs/COGNITIVE_TRACING_GUIDE.md`

<details>
<summary><b>Daftar Rujukan Ilmiah yang Diacu</b></summary>

- *Bellec et al., 2020* — *Spiking Adaptive LIF (ALIF) + causal e-prop* dengan *eligibility traces* lokal tanpa BPTT.
- *Hafner et al., 2019* — *Recurrent State-Space Model (RSSM)* untuk simulasi laten & perencanaan internal.
- *Hasani et al., 2021, 2022* — *Closed-Form Continuous-time (CfC)* & *RK4-LTC* ODE untuk dinamika waktu-kontinu.
- *Kanerva, 2009* — *Vector Symbolic Architecture / Hyperdimensional Computing* ($D=2048$).
- *Krotov & Hopfield, 2016* — Memori Asosiatif Padat polinomial non-atensi (*Dense Associative Memory*).
- *McClelland et al., 1995* — *Complementary Learning Systems* & *interleaved replay* hipokampus–neokorteks.
- *O'Reilly & Frank, 2006* — Mekanisme gerbang *Go/NoGo* prefrontal dan *Basal Ganglia* pada *Working Memory*.
- *Rao & Ballard, 1999* — Pengodean prediktif hierarkis (*Predictive Coding*).
- *Whittington & Bogacz, 2017* — Relaksasi inferensi prediktif & pembaruan sinaptik Hebbian lokal.

</details>

---

## Status Publikasi & Lisensi

Repositori ini disiapkan secara lokal untuk peninjauan pemilik proyek. Berkas `LICENSE` menunggu persetujuan pemilik (lihat [`LICENSE_PROPOSAL.md`](LICENSE_PROPOSAL.md)).
