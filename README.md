# PROYEK RED QUEEN

**Sistem Kognitif Buatan Non-Transformer Berbasis C++20 yang Terinspirasi Prinsip Komputasi Otak Manusia**

PROYEK RED QUEEN adalah arsitektur kecerdasan komputasional mandiri yang dibangun sepenuhnya dari awal dalam **C++20 native** (`-Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`) tanpa menggunakan model bahasa besar (LLM), tanpa arsitektur Transformer (*scaled dot-product self-attention*), dan tanpa templat respons statis.

---

## Arsitektur 10 Subsistem Modular (`RedQueenAgent`)

1. **Inti Pemrosesan Neural & Waktu-Kontinu (`ContinuousTimeModel`, `EpropRecurrentNetwork`)**:
   - *Closed-Form Continuous-time (CfC)* & *RK4-LTC* ODE untuk dinamika waktu-kontinu dengan $\Delta t$ tidak beraturan (*Hasani et al., 2021, 2022*).
   - *Spiking Adaptive LIF (ALIF) + causal e-prop* dengan *eligibility traces* lokal tanpa BPTT (*Bellec et al., 2020*).
2. **Sistem Pemrosesan Prediktif (`PredictiveCodingNetwork`)**:
   - Pengodean prediktif hierarkis meminimalkan *Variational Free Energy* melalui relaksasi inferensi berulang dan pembaruan sinaptik Hebbian lokal (*Rao & Ballard, 1999; Whittington & Bogacz, 2017*).
3. **Memori Kerja (`WorkingMemory`)**:
   - Slot aktif prefrontal dengan kontrol gerbang *Go/NoGo* kontinu, peluruhan *salience*, dan eviksi terkelola (*O'Reilly & Frank, 2006*).
4. **Memori Asosiatif Jangka Panjang & Konsolidasi (`DenseAssociativeMemory`, `ComplementaryLearningSystem`)**:
   - Memori Asosiatif Padat polinomial non-atensi $E(s) = -\frac{1}{p}\sum_\mu (\max(0, \hat{\xi}^\mu \cdot \hat{s}))^p$ (*Krotov & Hopfield, 2016*) yang dipasangkan dengan *interleaved replay* hipokampus-neokorteks (*McClelland et al., 1995*).
5. **Mesin Penalaran Simbolik Terdistribusi (`VsaReasoningEngine`)**:
   - *Vector Symbolic Architecture / Hyperdimensional Computing* ($D=2048$) menggunakan pengikatan Hadamard, superposisi, dan permutasi siklik (*Kanerva, 2009*).
6. **Sistem Pemrosesan Matematis (`MathProcessor`)**:
   - Parser ekspresi aljabar *recursive-descent*, turunan numerik beda hingga pusat, pencari akar bisection, dan penemuan hukum empiris berbasis *Bayesian Information Criterion (BIC)*.
7. **Mesin Imajinasi & Simulasi Internal (`LatentWorldModel`)**:
   - *Recurrent State-Space Model (RSSM)* berbasis CfC (*Hafner et al., 2019*) dengan pelatihan BPTT + *open-loop latent overshooting* + perencana mental *Cross-Entropy Method (CEM)*.
8. **Sistem Pengendalian Kognitif (`PbwmController`)**:
   - Arsitektur *Basal Ganglia* dua-lapis non-linear dengan pembelajaran TD/Q-TD(0) untuk gerbang konjungtif (diuji pada *1-2-AX*).
9. **Mekanisme Evaluasi & Koreksi Mandiri (`SelfEvaluator`)**:
   - Detektor anomali *surprise* berbasis $z$-score galat prediksi untuk memodulasi plastisitas secara real-time saat terjadi pergeseran distribusi (*regime shift*).
10. **Fondasi Matematis & Alokasi Memori (`linalg`, `MemoryTracker`, `AlignedBuffer`)**:
    - Kernel SIMD AVX2/FMA terverifikasi paritas skalar (`max_diff <= 2.49e-14`), integrator RK4 (`err = 3.09e-11`), serta pelacakan alokasi deterministik (`live_bytes = 0`).

---

## Cara Membangun dan Menjalankan Pengujian

```bash
# Bangun bersih dan jalankan seluruh uji unit, integrasi, laboratorium 10 kategori, serta audit eksternal
make -C redqueen clean && make -C redqueen test

# Jalankan laboratorium 10 kategori saja + audit log Python (stdlib-only)
make -C redqueen stage7

# Jalankan validasi kognitif Tahap 11 (siklus terpadu 10 subsistem & 5 pilar) + audit log
make -C redqueen stage11
```

---

## Ringkasan Bukti Eksperimen Terukur (Laboratorium 10 Kategori)

Hasil eksekusi `redqueen/build/bin/red_queen_lab` dan verifikasi `redqueen/scripts/verify_lab_logs.py` (`seed = 202611`, `VmRSS = 7760 KB`, `tracked_peak = 439.2 KB`, `tracked_live_bytes = 0`):

| Kategori | Subsistem | Metrik Awal / Baseline | Hasil Akhir / Unseen | Perbandingan Ablasi | Waktu (ms) | Status |
|---|---|---|---|---|---|---|
| 1. Penalaran Matematis | `MathProcessor` | MSE `51.103` | Unseen MSE `0.000251` (BIC deg=`2`) | Constant mean `51.103` | `0.12` | PASS |
| 2. Pembelajaran Pola | `PredictiveCodingNetwork` | MSE `0.7362` | Unseen MSE `0.01896` | `T_inf=0`: `0.05814` | `186.97` | PASS |
| 3. Memori Asosiatif | `DenseAssociativeMemory` | Hopfield `p=2`: `0%` | DAM `p=8` ($K=80$): `100%` | Hopfield `p=2`: `0%` | `12.12` | PASS |
| 4. Prediksi Irregular-dt | `ContinuousTimeModel` | MSE `0.1079` | Unseen Duffing `0.002969` | `9.34x` lebih cepat vs RK4-LTC | `692.42` | PASS |
| 5. Masalah Abstrak | `VsaReasoning + PbwmController` | Acc `50%` | VSA `Peso` + `1-2-AX`: `100%` | Random `50%` | `3.87` | PASS |
| 6. Simulasi Internal | `LatentWorldModel` (CEM) | Random ret `-21.46` | CEM ret `-7.47` (`dist=0.195`) | Random `dist=1.510` | `3568.65` | PASS |
| 7. Data Belum Dikenal | `EpropRecurrentNetwork` (ALIF) | Acc `45%` | Unseen noisy cue `96.67%` | LIF `beta=0`: `60.0%` | `844.55` | PASS |
| 8. Deteksi & Koreksi Mandiri | `RedQueenAgent` | Shift MSE `0.7337` | Adaptive MSE `0.003872` | Frozen abl `0.7280` | `292.98` | PASS |
| 9. Pembelajaran Berkelanjutan | `ComplementaryLearningSystem` | Task A `0.00454` | Replay Task A `0.003284` / B `0.003127` | No-Replay `0.1475` | `116.26` | PASS |
| 10. Generalisasi OOD Baru | `LatentWorldModel` (OOD `v0!=0, dt=0.30`) | Random ret `-26.60` | CEM ret `-7.68` (`dist=0.255`) | Random `dist=1.817` | `4209.53` | PASS |

Reproduksibilitas: *rerun bit-identical* terverifikasi (`true`), lintas 3 seed (`202611`, `202612`, `202613`) seluruhnya lolos (`0.00387`, `0.00438`, `0.00397`).

---

## Ringkasan Validasi Kognisi Terpadu (Tahap 11 — `deliberate_step`)

Seluruh 10 subsistem disatukan dalam siklus berpikir otonom `RedQueenAgent::deliberate_step` (`redqueen/experiments/stage11_cognitive_audit.cpp`, diverifikasi `verify_lab_logs.py --stage11` dan `-fsanitize=address,undefined`):

| Pilar Kognitif | Hasil Utama (Unseen) | Baseline | Ablasi | Waktu (ms) | Status |
|---|---|---|---|---|---|
| 1. **Concept Formation** | Purity `1.000` (`4` konsep, `5` VSA, MSE `0.007336`) | Random `0.250` | No-minting `0` | `110.42` | PASS |
| 2. **Autonomous Reasoning** | Auto post-shift MSE `0.000515` (`2` falsifikasi, `3` revisi BIC) | Neural only `0.053377` | No-revision `0.426287` | `205.16` | PASS |
| 3. **Goal-Directed Cognition** | Subgoal ret `-24.3124` (`0` hits, `sub_y=-1.05`, `dist=0.5142`) | Greedy PD `-33.2837` (`4` hits) | No-subgoal `-44.9163` | `3149.68` | PASS |
| 4. **Cross-Domain Generalization** | VSA transfer `1.000`; ODE transfer `0.006490` (`55.80x`) | ODE scratch `0.362136` | VSA invariance `1.000` | `16.27` | PASS |
| 5. **Metacognition** | PBWM Meta utility `0.7427` (`96.1%` cepat di familiar, `11.9%` di novel) | Random `0.4347` | Selalu cepat `0.5445` / berat `0.4016` | `939.05` | PASS |

Reproduksibilitas & Sanitizer: `ExactBitIdentical=true`, `MultiSeed=true`, `PeakTracked=1179.75 KB`, `VmRSS=8284 KB`, `tracked_live_bytes=0`, serta lolos pemeriksaan `-fsanitize=address,undefined` pada `test_stage1..6`, `test_stage8`, dan `stage11_cognitive_audit`.

---

## Cakupan & Batasan Ilmiah Saat Ini

- **Belum Ada Pemahaman Bahasa Manusia Terbuka**: Siklus kognitif beroperasi pada observasi numerik, skalar *probe*, dan simbol VSA internal — bukan *Natural Language Processing* manusia bebas.
- **Pelatihan World Model**: `LatentWorldModel::learn_trajectory` memakai BPTT analitis + Adam untuk dinamika RSSM/CfC (bukan Transformer, namun tidak sepenuhnya lokal secara biologis seperti *Predictive Coding* dan *e-prop*).
- **Peran Auditor Log**: `verify_lab_logs.py` memverifikasi integritas numerik, struktur laporan, kebebasan kebocoran memori, dan determinisme eksekusi — bukan pengganti peninjauan epistemologis oleh peneliti.

---

## Struktur Direktori

- `/redqueen/include/redqueen/` — Antarmuka modular & header seluruh 10 subsistem
- `/redqueen/src/` — Implementasi inti kognitif C++20 native
- `/redqueen/tests/` — Uji unit & uji integrasi per tahap (Tahap 1–6 & 8)
- `/redqueen/experiments/` — Tolok ukur & laboratorium eksperimen 10 kategori (Tahap 3 & 7) + audit Tahap 11
- `/redqueen/scripts/verify_lab_logs.py` — Auditor eksternal independen berbasis Python 3.11 stdlib
- `/redqueen/logs/` — Keluaran CSV/JSON kurva pembelajaran & laporan eksperimen
- `/docs/` — Dokumen riset, arsitektur, dependensi, milestone, serta laporan ilmiah lengkap (Tahap 0–11)

---

## Status Publikasi & Lisensi

Repositori ini disiapkan secara lokal untuk peninjauan pemilik proyek. Belum dilakukan `git push` jarak jauh dan berkas `LICENSE` menunggu persetujuan pemilik (lihat `LICENSE_PROPOSAL.md`).
