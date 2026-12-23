<div align="center">

# PROYEK RED QUEEN



<img width="1254" height="1254" alt="1000245844" src="https://github.com/user-attachments/assets/94f81e98-7d5d-472f-85f7-2921d2b11661" />





**Sistem Kognitif Buatan Non-Transformer Berbasis C++20 yang Terinspirasi Prinsip Komputasi Otak Manusia**

<p>
  <img src="https://img.shields.io/badge/C%2B%2B-20%20Native-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++20 Native" />
  <img src="https://img.shields.io/badge/Architecture-Non--Transformer-8A2BE2?style=for-the-badge" alt="Non-Transformer" />
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%2F%20FMA-008080?style=for-the-badge" alt="SIMD AVX2/FMA" />
  <img src="https://img.shields.io/badge/Sanitizer-ASan%20%2B%20UBSan%20%2B%20LSan-2E8B57?style=for-the-badge" alt="ASan UBSan LSan" />
  <img src="https://img.shields.io/badge/Memory%20Leaks-live__bytes%20%3D%200-success?style=for-the-badge" alt="Zero Tracked Memory Leaks" />
  <img src="https://img.shields.io/badge/Audit-Python%203.11%20Stdlib-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.11 Stdlib Audit" />
  <img src="https://img.shields.io/badge/License-Pending%20Review-lightgrey?style=for-the-badge" alt="License Pending" />
</p>

<p>
  <a href="#ikhtisar-arsitektur">Arsitektur</a> &nbsp;•&nbsp;
  <a href="#10-subsistem-modular">10 Subsistem</a> &nbsp;•&nbsp;
  <a href="#membangun--menjalankan-pengujian">Build & Uji</a> &nbsp;•&nbsp;
  <a href="#laboratorium-10-kategori">Lab 10 Kategori</a> &nbsp;•&nbsp;
  <a href="#validasi-kognisi-terpadu-tahap-11">Validasi Tahap 11</a> &nbsp;•&nbsp;
  <a href="#cakupan--batasan-ilmiah">Batasan Ilmiah</a> &nbsp;•&nbsp;
  <a href="#struktur-direktori">Direktori</a>
</p>

</div>

---

**PROYEK RED QUEEN** adalah arsitektur kecerdasan komputasional mandiri yang dibangun sepenuhnya dari awal dalam **C++20 native** (`-Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`) tanpa menggunakan model bahasa besar (LLM), tanpa arsitektur Transformer (*scaled dot-product self-attention*), dan tanpa templat respons statis.

> [!IMPORTANT]
> Seluruh angka tolok ukur, akurasi, MSE, waktu eksekusi, konsumsi memori (`VmRSS`, `tracked_peak`, `tracked_live_bytes`), seed deterministik, serta klaim ilmiah pada dokumen ini mencerminkan keluaran pengujian aktual yang terverifikasi secara lokal dan bebas dari rekayasa maupun pembulatan tambahan.

---

## Ikhtisar Arsitektur

Seluruh 10 subsistem terhubung dan berinteraksi dalam satu siklus berpikir otonom terpadu di dalam `RedQueenAgent::deliberate_step`. Diagram berikut memetakan aliran persepsi, pemrosesan temporal, memori, penalaran simbolik/matematis, simulasi internal, hingga evaluasi dan koreksi mandiri.

```mermaid
flowchart TB
    subgraph INFRA["10. Fondasi Matematis & Alokasi Deterministik"]
        Linalg["linalg<br/>(AVX2/FMA SIMD & RK4)"]
        Mem["MemoryTracker & AlignedBuffer<br/>(live_bytes = 0)"]
    end

    Input(["Observasi Sensoris / Target Opsional / dt"])

    subgraph PERCEPT["Pemrosesan Prediktif & Waktu-Kontinu"]
        PC["2. PredictiveCodingNetwork<br/>(Variational Free Energy)"]
        CfC["1a. ContinuousTimeModel<br/>(CfC & RK4-LTC ODE)"]
        Eprop["1b. EpropRecurrentNetwork<br/>(Spiking ALIF + causal e-prop)"]
    end

    subgraph MEMORY["Sistem Memori Berlapis"]
        WM["3. WorkingMemory<br/>(Go/NoGo, salience & eviksi)"]
        DAM["4a. DenseAssociativeMemory<br/>(Polinomial non-atensi p)"]
        CLS["4b. ComplementaryLearningSystem<br/>(Interleaved Replay)"]
    end

    subgraph REASON["Penalaran Simbolik & Matematis"]
        VSA["5. VsaReasoningEngine<br/>(HDC D=2048, Hadamard, Permutasi)"]
        MathP["6. MathProcessor<br/>(AST, Kalkulus, Bisection, BIC)"]
    end

    subgraph SIM_CTRL["Simulasi Internal, Kontrol & Koreksi Mandiri"]
        WModel["7. LatentWorldModel<br/>(CfC-RSSM + BPTT + CEM)"]
        PBWM["8. PbwmController<br/>(Basal Ganglia TD / Q-TD(0))"]
        Eval["9. SelfEvaluator<br/>(Surprise z-score & Modulasi Plastisitas)"]
    end

    Output(["Prediksi, Hipotesis, Sub-Tujuan & Aksi"])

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

    WM --> VSA
    VSA --> MathP
    Eval -->|"surprise / regime shift"| MathP
    Eval -->|"modulasi plastisitas"| PC
    Eval -->|"kejutan & status"| PBWM

    DAM --> PBWM
    WM --> PBWM
    Eprop --> PBWM
    PC --> WModel
    CfC --> WModel
    PBWM -->|"pemilihan strategi"| WModel
    PBWM -->|"pemilihan strategi"| MathP
    PBWM -->|"pemilihan strategi"| DAM

    WModel --> Output
    MathP --> Output
    PC --> Output
    Eprop --> Output

    INFRA -.->|"kernel numerik & alokasi terkelola"| PERCEPT
    INFRA -.->|"kernel numerik & alokasi terkelola"| MEMORY
    INFRA -.->|"kernel numerik & alokasi terkelola"| REASON
    INFRA -.->|"kernel numerik & alokasi terkelola"| SIM_CTRL
```

> [!NOTE]
> Seluruh subsistem berbagi fondasi numerik yang sama (`linalg`, `MemoryTracker`, `AlignedBuffer`) untuk menjaga determinisme *bit-identical* dan memastikan `tracked_live_bytes = 0` di akhir setiap siklus maupun suite pengujian.

---

## 10 Subsistem Modular

Seluruh komponen diorkestrasi oleh `RedQueenAgent` dengan pemisahan tanggung jawab yang jelas dan terukur:

| # | Domain Kognitif | Kelas / Modul Utama | Mekanisme Inti & Landasan Ilmiah |
| :---: | :--- | :--- | :--- |
| **1** | **Neural & Waktu-Kontinu** | `ContinuousTimeModel`<br/>`EpropRecurrentNetwork` | *Closed-Form Continuous-time (CfC)* & *RK4-LTC* ODE untuk $\Delta t$ tidak beraturan (*Hasani et al., 2021, 2022*); *Spiking Adaptive LIF (ALIF) + causal e-prop* dengan *eligibility traces* lokal tanpa BPTT (*Bellec et al., 2020*). |
| **2** | **Pemrosesan Prediktif** | `PredictiveCodingNetwork` | Pengodean prediktif hierarkis yang meminimalkan *Variational Free Energy* melalui relaksasi inferensi berulang dan pembaruan sinaptik Hebbian lokal (*Rao & Ballard, 1999; Whittington & Bogacz, 2017*). |
| **3** | **Memori Kerja** | `WorkingMemory` | Slot aktif prefrontal dengan kontrol gerbang *Go/NoGo* kontinu, peluruhan *salience*, dan eviksi terkelola (*O'Reilly & Frank, 2006*). |
| **4** | **Memori Asosiatif & Konsolidasi** | `DenseAssociativeMemory`<br/>`ComplementaryLearningSystem` | Memori Asosiatif Padat polinomial non-atensi (*Krotov & Hopfield, 2016*) yang dipasangkan dengan *interleaved replay* hipokampus–neokorteks (*McClelland et al., 1995*). |
| **5** | **Penalaran Simbolik Terdistribusi** | `VsaReasoningEngine` | *Vector Symbolic Architecture / Hyperdimensional Computing* ($D=2048$) menggunakan pengikatan Hadamard, superposisi, dan permutasi siklik (*Kanerva, 2009*). |
| **6** | **Pemrosesan Matematis** | `MathProcessor` | Parser ekspresi aljabar *recursive-descent*, turunan numerik beda hingga pusat, pencari akar *bisection*, dan penemuan hukum empiris berbasis *Bayesian Information Criterion (BIC)*. |
| **7** | **Imajinasi & Simulasi Internal** | `LatentWorldModel` | *Recurrent State-Space Model (RSSM)* berbasis CfC (*Hafner et al., 2019*) dengan pelatihan BPTT, *open-loop latent overshooting*, serta perencana mental *Cross-Entropy Method (CEM)*. |
| **8** | **Pengendalian Kognitif** | `PbwmController` | Arsitektur *Basal Ganglia* dua-lapis non-linear dengan pembelajaran TD/Q-TD(0) untuk gerbang konjungtif (diuji pada *1-2-AX*). |
| **9** | **Evaluasi & Koreksi Mandiri** | `SelfEvaluator` | Detektor anomali *surprise* berbasis $z$-score galat prediksi untuk memodulasi plastisitas secara *real-time* saat terjadi pergeseran distribusi (*regime shift*). |
| **10** | **Fondasi Matematis & Memori** | `linalg`, `MemoryTracker`, `AlignedBuffer` | Kernel SIMD AVX2/FMA terverifikasi paritas skalar (`max_diff <= 2.49e-14`), integrator RK4 (`err = 3.09e-11`), serta pelacakan alokasi deterministik (`live_bytes = 0`). |

### Formulasi Energi Memori Asosiatif Padat (DAM)

Pada subsistem `DenseAssociativeMemory`, pemanggilan memori asosiatif non-atensi diatur oleh fungsi energi polinomial berorde $p$:

$$
E(s) = -\frac{1}{p}\sum_{\mu} \left(\max\!\left(0,\; \hat{\xi}^{\mu} \cdot \hat{s}\right)\right)^{p}
$$

---

## Membangun & Menjalankan Pengujian

Pastikan *toolchain* C++20 yang mendukung instruksi AVX2/FMA (`-Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`) serta Python 3.11 tersedia pada lingkungan Anda.

```bash
# 1. Bangun bersih dan jalankan seluruh uji unit, integrasi, laboratorium 10 kategori, serta audit eksternal
make -C redqueen clean && make -C redqueen test

# 2. Jalankan laboratorium 10 kategori saja + audit log Python (stdlib-only)
make -C redqueen stage7

# 3. Jalankan validasi kognitif Tahap 11 (siklus terpadu 10 subsistem & 5 pilar) + audit log
make -C redqueen stage11
```

> [!TIP]
> Seluruh biner tolok ukur telah diverifikasi dengan flag kompiler ketat `-Wall -Wextra -Wpedantic -Werror -mavx2 -mfma` dan *sanitizer* `-fsanitize=address,undefined` (dengan *LeakSanitizer* aktif).

---

## Laboratorium 10 Kategori

Hasil eksekusi `redqueen/build/bin/red_queen_lab` dan verifikasi eksternal `redqueen/scripts/verify_lab_logs.py`:

- **Seed utama**: `202611`
- **Memori**: `VmRSS = 7760 KB` &nbsp;|&nbsp; `tracked_peak = 439.2 KB` &nbsp;|&nbsp; `tracked_live_bytes = 0`
- **Reproduksibilitas**: *rerun bit-identical* terverifikasi (`true`)
- **Multi-seed (`202611`, `202612`, `202613`)**: seluruhnya lolos (`0.00387`, `0.00438`, `0.00397`)

| Kategori | Subsistem | Metrik Awal / Baseline | Hasil Akhir / Unseen | Perbandingan Ablasi | Waktu (ms) | Status |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **1. Penalaran Matematis** | `MathProcessor` | MSE `51.103` | Unseen MSE `0.000251` (BIC deg=`2`) | Constant mean `51.103` | `0.12` | PASS |
| **2. Pembelajaran Pola** | `PredictiveCodingNetwork` | MSE `0.7362` | Unseen MSE `0.01896` | `T_inf=0`: `0.05814` | `186.97` | PASS |
| **3. Memori Asosiatif** | `DenseAssociativeMemory` | Hopfield `p=2`: `0%` | DAM `p=8` ($K=80$): `100%` | Hopfield `p=2`: `0%` | `12.12` | PASS |
| **4. Prediksi Irregular-dt** | `ContinuousTimeModel` | MSE `0.1079` | Unseen Duffing `0.002969` | `9.34x` lebih cepat vs RK4-LTC | `692.42` | PASS |
| **5. Masalah Abstrak** | `VsaReasoning + PbwmController` | Acc `50%` | VSA `Peso` + `1-2-AX`: `100%` | Random `50%` | `3.87` | PASS |
| **6. Simulasi Internal** | `LatentWorldModel` (CEM) | Random ret `-21.46` | CEM ret `-7.47` (`dist=0.195`) | Random `dist=1.510` | `3568.65` | PASS |
| **7. Data Belum Dikenal** | `EpropRecurrentNetwork` (ALIF) | Acc `45%` | Unseen noisy cue `96.67%` | LIF `beta=0`: `60.0%` | `844.55` | PASS |
| **8. Deteksi & Koreksi Mandiri** | `RedQueenAgent` | Shift MSE `0.7337` | Adaptive MSE `0.003872` | Frozen abl `0.7280` | `292.98` | PASS |
| **9. Pembelajaran Berkelanjutan** | `ComplementaryLearningSystem` | Task A `0.00454` | Replay Task A `0.003284` / B `0.003127` | No-Replay `0.1475` | `116.26` | PASS |
| **10. Generalisasi OOD Baru** | `LatentWorldModel` (OOD `v0!=0, dt=0.30`) | Random ret `-26.60` | CEM ret `-7.68` (`dist=0.255`) | Random `dist=1.817` | `4209.53` | PASS |

---

## Validasi Kognisi Terpadu (Tahap 11)

Seluruh 10 subsistem disatukan dalam siklus berpikir otonom `RedQueenAgent::deliberate_step` (`redqueen/experiments/stage11_cognitive_audit.cpp`, diverifikasi `verify_lab_logs.py --stage11` dan `-fsanitize=address,undefined`).

- **Integritas & Memori**: `ExactBitIdentical=true` &nbsp;|&nbsp; `MultiSeed=true` &nbsp;|&nbsp; `PeakTracked=1705.69 KB` &nbsp;|&nbsp; `VmRSS=8184 KB` &nbsp;|&nbsp; `tracked_live_bytes=0`
- **Waktu Sanitizer (`-fsanitize=address,undefined`, *LeakSanitizer* aktif)**: `stage11_cognitive_audit` (**`147.92s`**, < 2.5 menit); `test_stage1..6` + `test_stage8` + `red_queen_lab` (**`42.89s`**)

| Pilar Kognitif | Hasil Utama (Unseen) | Baseline | Ablasi | Waktu (ms) | Status |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **1. Concept Formation** | Purity `1.000` (`4` konsep, `5` VSA, MSE `0.007842`) | Random `0.250` | No-minting `0` | `55.33` | PASS |
| **2. Autonomous Reasoning** | Open-ended AST `0.000453` (`falsif=2`, `rev=3`, `rev_frac=11.56%`, `force_strategy=false`) | Neural only `0.037129` | Poly(0..3)-only `0.020758` | `130.21` | PASS |
| **3. Goal-Directed Cognition** | Autonomous CEM subgoal `-36.1307` (tanpa kandidat; `sub=(-0.124,-0.908)`, `dist=0.2691`) | Greedy PD `-41.4324` (`hits=4`) | No-subgoal `-42.9733` | `3284.06` | PASS |
| **4. Cross-Domain Generalization** | VSA transfer `1.000`; ODE transfer `0.006490` (`55.80x`) | ODE scratch `0.362136` | VSA invariance `1.000` | `14.56` | PASS |
| **5. Metacognition** | PBWM Meta utility `0.6416` (`cost_weight=0.45`, `96.1%` cepat di familiar, `35.7%` di novel) | Random `0.3590` | Fast `0.5445` / Heavy `0.2563` | `661.60` | PASS |
| **6. Spiking-Decision Fusion** | Integrasi kausal `e-prop` ALIF `100.0%` (`w_spike=0.9796`, MSE `0.02097`) | No-spike abl `47.92%` | `abl_mse=1.0646` | `208.21` | PASS |
| **7. Targetless Self-Supervision** | Prediksi next-obs `0.007131` (100% target kosong, `413` langkah, `35` konsep) | Frozen `0.848371` | Tak terawasi `35` konsep | `99.92` | PASS |
| **8. Unforeseen Problem Solving** | Lingkungan *Latch+Wall* tak terprogram `rq_ret=-18.79` (`latch=1`, `dist=0.5899`, `sub=(-0.94,-1.15)`) | Greedy `-351.31` (`latch=0`) | No-subgoal `-41.34` | `6271.66` | PASS |

---

## Cakupan & Batasan Ilmiah

> [!WARNING]
> Dokumentasi ini melaporkan kemampuan terukur dan batasan yang benar-benar ada secara jujur. Tidak ada klaim pemahaman bahasa alami terbuka maupun generalisasi di luar kondisi yang diuji.

- **Belum Ada Pemahaman Bahasa Manusia Terbuka**: Siklus kognitif beroperasi pada observasi numerik, skalar *probe*, dan simbol VSA internal — bukan *Natural Language Processing* manusia bebas.
- **Ruang Sintesis Simbolik & Dimensi**: Pencarian AST berjalan atas primitif aljabar dasar dan *scalar probe* 1D, sedangkan eksplorasi dunia tak terprogram memerlukan paparan awal ke area kritis dalam ruang berdimensi rendah hingga menengah.
- **Pelatihan World Model**: `LatentWorldModel::learn_trajectory` memakai BPTT analitis + Adam untuk dinamika RSSM/CfC (bukan Transformer, namun tidak sepenuhnya lokal secara biologis seperti *Predictive Coding* dan *e-prop*).
- **Peran Auditor Log**: `verify_lab_logs.py` memverifikasi integritas numerik, struktur laporan, kebebasan kebocoran memori, dan determinisme eksekusi — bukan pengganti peninjauan epistemologis oleh peneliti.

---

## Struktur Direktori

```text
.
├── redqueen/
│   ├── include/redqueen/              # Antarmuka modular & header seluruh 10 subsistem
│   ├── src/                           # Implementasi inti kognitif C++20 native
│   ├── tests/                         # Uji unit & uji integrasi per tahap (Tahap 1–6 & 8)
│   ├── experiments/                   # Tolok ukur & laboratorium 10 kategori (Tahap 3 & 7) + audit Tahap 11
│   ├── scripts/
│   │   └── verify_lab_logs.py         # Auditor eksternal independen berbasis Python 3.11 stdlib
│   └── logs/                          # Keluaran CSV/JSON kurva pembelajaran & laporan eksperimen
├── docs/                              # Dokumen riset, arsitektur, dependensi, milestone & laporan (Tahap 0–11)
├── LICENSE_PROPOSAL.md                # Usulan lisensi menunggu persetujuan pemilik
└── README.md                          # Ringkasan teknis & indeks bukti eksperimen
```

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

Repositori ini disiapkan secara lokal untuk peninjauan pemilik proyek. Belum dilakukan `git push` jarak jauh dan berkas `LICENSE` menunggu persetujuan pemilik (lihat [`LICENSE_PROPOSAL.md`](LICENSE_PROPOSAL.md)).
