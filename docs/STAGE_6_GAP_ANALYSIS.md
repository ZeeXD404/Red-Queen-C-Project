# STAGE 6 — GAP ANALYSIS (PHASE 0)

**Basis Bukti:** Perbandingan kondisi aktual Red Queen (`source_hash = 090727a979903395`) terhadap 5 tujuan Stage 6: (1) Continual Learning, (2) Hypothesis Formation, (3) Memory Consolidation & Retrieval, (4) Transfer Learning & Generalization, (5) Cognitive Emergence & Invention.

**Skala Prioritas:**
- **P0 (Bloker Fundamental):** Memutus siklus kognitif atau memalsukan kemampuan yang menjadi prasyarat seluruh eksperimen Stage 6.
- **P1 (Keterbatasan Kognitif Inti):** Membatasi secara serius performa pada tugas Stage 6 walau subsistem individu berjalan.
- **P2 (Utang Rekayasa & Stabilitas):** Memengaruhi reliabilitas jangka panjang, kualitas evaluasi, atau skalabilitas.
- **P3 (Peningkatan & Pembersihan):** Non-bloker; baik untuk kebersihan ilmiah dan observabilitas.

---

## Ringkasan Gap Per Prioritas

### P0 — Bloker Fundamental

| ID | Gap | Domain Stage 6 | Bukti Aktual | Dampak |
|---|---|---|---|---|
| **G-01** | **WorkingMemory bersifat *write-only* secara fungsional** | Memory, Reasoning, Planning | `red_queen_agent.cpp:1237` hanya membaca bit `occupied`; `find_most_similar()` tidak pernah dipanggil; Probe `C4` korupsi seluruh slot -> `max_pred_diff = 0.000000`. | Tidak ada integrasi konteks jangka pendek ke dalam penalaran, hipotesis, maupun perencanaan multi-langkah. |
| **G-02** | **`vsa_kb_` terisolasi dari `deliberate_step`** | Memory, Reasoning | `vsa_kb_` hanya dibaca pada API eksternal `query_relation()` (`baris 2764`); Probe `C5` -> `max_pred_diff = 0.000000`. | Pengetahuan relasional yang dipelajari tidak pernah dipakai untuk inferensi atau pengambilan keputusan otonom. |
| **G-03** | **Cakupan konsolidasi parsial (hanya PC)** | Continual Learning, Memory | `consolidate_replay_into` hanya memperbarui `pc_net_`; Probe `C3` -> `CfC_h=0.0`, `WorldModel_obs=0.0`; `eprop_core_` tanpa antarmuka replay. | Retensi jangka panjang tidak melindungi memori temporal, spiking, maupun model dunia (`Exp A1b`: `A_after_B=0.4429`). |
| **G-04** | **Tidak ada pemisahan tugas berbasis dinamika / proteksi bobot neural** | Continual Learning, Transfer | `hyp_bank_` mengelompokkan berdasarkan koordinat mentah (`z_sq<=6.5`) dan hanya mengisolasi `target[0]` simbolik. `iter2 Seq A_after_B=0.9116 (1/10)`. `Exp A3` disjoint 4D: `B_after_C=127.4`! | Catastrophic forgetting di domain bertumpuk dan instabilitas parah di domain disjoint. |
| **G-05** | **Single-hypothesis winner tanpa epistemic abstention** | Hypothesis Formation | `ActiveHypothesis` hanya menyimpan 1 pemenang per scope. Probe `B3` langsung memilih `x0^2` pada data kolinear tak teridentifikasi; `B4` revisi 3x pada noise murni tanpa status `InsufficientEvidence`. | Agen mengalami *overconfidence* sistemik dan tidak mampu merancang uji diskriminatif untuk membedakan hipotesis. |
| **G-06** | **Conflict blindness pada DAM & VSA** | Memory Consolidation | Probe `C2`: `store_episodic(k, -v1)` menimpa `v1` diam-diam (`sz=1->1`). Probe `C1`: `Alpha CAUSES Omega` bertumpuk dengan `Beta` (`0.516 vs 0.504`) tanpa deteksi kontradiksi. | Agen tidak dapat mempertahankan sejarah bukti, menimbang kepercayaan, atau menyelesaikan konflik pengetahuan. |

### P1 — Keterbatasan Kognitif Inti

| ID | Gap | Domain Stage 6 | Bukti Aktual | Dampak |
|---|---|---|---|---|
| **G-07** | **Penalaran relasional VSA terbatas 1-hop** | Reasoning, Memory | Probe `C1`: 1-hop `0.575`, 2-hop `0.050` (noise); string relasi baru mencemari vocab. | Tidak mendukung rantai kausal/deduktif multi-langkah. |
| **G-08** | **Penemuan hukum simbolik terbatas pada skalar `target[0]`** | Hypothesis Formation | `hyp_obs_` / `hyp_ys_` di `red_queen_agent.cpp:2000-2093` hanya memodelkan `target[0]`. | Gagal memodelkan sistem dinamis berpasangan (vektor) atau hukum multivariat keluaran ganda. |
| **G-09** | **Tidak ada transfer struktural / representasi tugas lintas-lingkungan** | Transfer Learning | Probe `D1` 8-shot rotated A: `0.2468 vs 0.2580` (tidak signifikan). `obs_dim` / `action_dim` kaku saat konstruksi. | Tidak mampu memetakan struktur relasional/komposisional dari lingkungan A ke B yang berbeda orientasi atau dimensi. |
| **G-10** | **Manfaat fungsional `Gate`, SubMechanism transfer, `DynamicObjectives`, `DynamicChannels` belum terbukti** | Emergence & Invention | `exp1=PARTIAL` (`no_gate` lebih baik), `exp2=FAIL` (`t3_continual=0.1058 > t3_fresh=0.0980`), `exp_a=PARTIAL`, `test_c=PARTIAL`, `test_d=PARTIAL`, `exp4=FAIL (0/5)`. | Penambahan kompleksitas mekanisme saat ini belum menghasilkan keuntungan bersih terhadap ablasi statis yang lebih sederhana. |

### P2 — Utang Rekayasa & Stabilitas

| ID | Gap | Bukti Aktual | Dampak |
|---|---|---|---|
| **G-11** | **Skala/normalisasi neural lintas-domain tidak stabil (`Exp A3`)** | `B_after_C=127.4` saat `shift=8,16` walau `max|y|` hanya `3.7–6.6`. | Kegagalan ekstrapolasi dan potensi meledaknya error pada tugas multi-domain skala besar. |
| **G-12** | **Procedural skills tanpa context/obstacle gating** | `red_queen_agent.cpp:581-626,3144-3149`: penggabungan `sq_dist < 0.25`, injeksi langsung ke `iter==0`. | Berpotensi menyuntikkan subgoal usang/berbahaya pada tata letak halangan baru. |
| **G-13** | **DAM `energy()` masih memakai raw `fast_pos_pow`** | `associative_memory.cpp:115`; Probe `C2b` `E(tiny) = -1.250e-81`. | Inkonsistensi numerik terhadap `recall_full()` (LogSumExp) dan risiko underflow pada `p` tinggi. |
| **G-14** | **VSA norm-capping hanya berjalan di `plan_autonomous_subgoals`** | `red_queen_agent.cpp:3231-3235` vs `473, 492, 2065, 2747`. | Norm `vsa_kb_` bisa membengkak tanpa batas pada skenario non-planning. |
| **G-15** | **Surrogate bonus hardcoded di `chan_grad` & pemetaan 4 enum strategi** | `red_queen_agent.cpp:131-151, 2539-2617`. | Bias heuristik lokal mempersulit pembelajaran strategi murni berbasis hasil. |
| **G-16** | **Instrumentasi diagnostik belum mencakup `Controller`, `WorldModel`, `Replay`** | `grep diag::Subsystem::` mengembalikan 0 pemanggilan untuk ketiga subsistem tersebut. | Sulit melacak akar masalah lintas-subsistem secara kuantitatif saat eksperimen Stage 6 berjalan. |

### P3 — Kebersihan Ilmiah & Dokumentasi

| ID | Gap | Bukti Aktual | Dampak |
|---|---|---|---|
| **G-17** | **`redqueen/logs/audit_manifest.json` usang (`790cb9b488fc550e`, 50 files)** | 7 JSON aktif lainnya sudah `090727a979903395` (61 files). | Berisiko membingungkan audit otomatis lintas-versi. |
| **G-18** | **Ambang diskrit `exp_11_6` (`stage11_cognitive_report.json`) gagal meski MSE ALIF jauh lebih baik** | `spiking_acc=1.0 vs no_spike_abl_acc=1.0`, `full_mse=0.0212 vs abl_mse=0.1535`, `verify_lab_logs.py --stage11` exit `1`. | Benchmark tidak membedakan saturasi akurasi diskrit dari kualitas kalibrasi kontinu. |
| **G-19** | **Bloat istilah simbolik kecil berpotensi singular** | Probe `B2`: `0.001054*(exp(M1(x)) / (x - tanh(x)))`. | Penalti kompleksitas / pemangkasan kontribusi marginal pasca-BIC belum cukup agresif pada term residual kecil. |
