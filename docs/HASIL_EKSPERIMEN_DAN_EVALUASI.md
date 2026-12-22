# Laporan Eksperimen, Ablasi, Uji Teknis & Evaluasi Kejujuran (Red Queen v2)

Seluruh pengukuran pada laporan ini berasal langsung dari eksekusi binari terkompilasi pada lingkungan verifikasi:
- **Kompiler & Arsitektur**: `g++ 12.2.0`, GNU Make `4.3`, Python `3.11.2`, target `-std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`, plus uji sanitizer `-fsanitize=address,undefined`.
- **Sumber Log Terverifikasi**: `/redqueen/logs/reengineering_report.json`, `/redqueen/logs/reengineering_curves.csv`, dan `/redqueen/logs/red_queen_lab_report.json`.
- **Integritas & Memori**: Determinisme bit-identik (`exact_reproducibility = true`), kebocoran memori `tracked_live_bytes = 0` di seluruh suite, 0 kesalahan AddressSanitizer/UBSan, dan seluruh kode serta laporan terintegrasi langsung di `/redqueen/` dan `/docs/`.

---

## 1. Status Regresi Suite Asli & Unit Test Baru v2

| Suite Uji | Cakupan Verifikasi | Hasil | Catatan Memori & Stabilitas |
|---|---|---|---|
| `stage1..stage6`, `stage8` | Aljabar linier AVX2, kontrak kognitif, PC/CfC/e-prop, DAM p=8 & CLS replay, VSA + 1-2-AX (`100%`), RSSM + CEM, integrasi adaptif | **ALL PASS** | `live_bytes = 0` di setiap tahap; `cat_05` gating `1-2-AX = 1.0000` tetap terjaga |
| `stage7` (`red_queen_lab` + `verify_lab_logs.py`) | 10 kategori audit v1 (matematika s.d. generalisasi OOD kontrol) | **10 / 10 PASS** | `compute = 5050.08 ms`, `peak = 546.8 KB`, `VmRSS = 8264 KB`, `exact_repro = True` |
| `v2_tests` (`test_v2_adaptive`) | Pertumbuhan representasi `2->7`, TD($\lambda$) vs bug bandit (`0.981` vs `0.069`), AST multivariat (`MSE=0.030`, `macros=2`), plastisitas struktural (`rec_syn=188/240`, `pc_hid=4->8`, `concepts=80`) | **ALL PASS** | `live_bytes = 0` |
| `sanitize` (`ASan + UBSan`) | Eksekusi `test_v2_adaptive_san` dengan `-fsanitize=address,undefined` | **PASS** | `0` memory error, `0` undefined behavior, `live_bytes = 0` |

---

## 2. Hasil Laboratorium Reengineering (Eksperimen A–G)

Ringkasan eksekusi penuh `make -C redqueen reengineering_lab` (`TotalComputeMs = 91,574.7 ms`, `PeakTrackedKB = 4,769.62 KB`, `MaxVmRSS_KB = 13,812 KB`, `ExactBitIdentical = true`, `live_bytes = 0`):

| Exp | Pertanyaan Riset (Prioritas) | N Seed | Metrik Utama v2 (`mean +- std [min, max]`) | Baseline Pembanding | Ablasi Pembanding | Pass Rate | Status |
|---|---|---|---|---|---|---|---|
| **A** | Sintesis strategi kontinu & jarak ke 4 pola lama (P1) | 5 | Util **`0.6078 +- 0.0745`** `[0.489, 0.717]` (L2 ke v1 = `1.1296`) | Untrained: `0.2295` | No-discovery: `0.5615` | **100%** (5/5) | **PASS** |
| **B** | Pertumbuhan dimensi adaptif saat kapasitas awal terkekang (P2) | 5 | Dimensi **`2 -> 8.20 +- 0.40`** `[8, 9]` (`6.2` pertumbuhan) | Frozen 2D dim: `2.0` | Util adaptif `0.2855` vs Fixed-2D `0.3353` | **100%** (5/5) | **PASS** |
| **C** | Penemuan hukum multivariat OOD & makro (P3) | 5 | OOD MSE **`0.1169 +- 0.0991`** `[1.57e-9, 0.2451]` | Poly-1D: `0.6349` | No-macro: `0.1986` (`inadeq_rate=0.0`) | **40%** (2/5) | **FAIL** |
| **D** | Subgoal otonom closed-loop tanpa `sub_min`/`sub_max` (P5) | 10 | Return **`-51.16 +- 19.29`** (`dist=0.470`) | Greedy PD: **`-41.31`** | No-subgoal CEM: `-57.21` | **30%** (3/10) | **FAIL** |
| **E** | Kredit temporal $\text{TD}(\lambda)$ vs bug bandit `terminal=true` (P4) | 10 | Return **`+2.03 +- 0.00`** (`setup=100%`) | Random: `+0.925` | Bug bandit v1: **`-0.180`** | **100%** (10/10) | **PASS** |
| **F** | Transfer lintas domain *blind* tanpa oracle `inv_rot_b`/`wB` | 10 | Transfer MSE **`0.0223 +- 0.0174`** (VSA `1.00`) | Scratch CfC: `1.0951` | Scratch CfC: `1.0951` | **100%** (10/10) | **PASS** |
| **G** | 20-seed closed-loop dunia terkopel Latch+Wall tanpa hint (P5) | 20 | Return **`-108.93 +- 76.44`** (`latch=20%`, `dist=1.389`) | Greedy PD: `-325.06` | No-subgoal CEM: `-119.47` | **20%** (4/20) | **FAIL** |

---

## 3. Analisis Mendalam, Perbandingan v1 vs v2, dan Pelaporan Kegagalan Jujur

### Keberhasilan Struktural Nyata (v2 vs v1 & Ablasi)
1. **Bukti Kausal Kredit Temporal (`exp_e`, 10/10 PASS)**: Bug bandit 1-langkah di v1 menghasilkan return `-0.18` (agen menghindari tindakan persiapan berbiaya sesaat `-0.22` meskipun menghasilkan imbalan `+0.75 x 3`). Di v2, $\text{TD}(\lambda)$ temporal sejati mencapai puncak return teoretis **`+2.03` (100% setup rate di semua 10 seed)**.
2. **Transfer Lintas Domain Tanpa Oracle (`exp_f`, 10/10 PASS)**: Pada `stage11` v1 (`exp_11_4`), evaluator membocorkan matriks rotasi invers dan frekuensi Domain B (`inv_rot_b`, `wB`). Ketika seluruh oracle dihapus di `exp_f`, pra-pelatihan pada manifold osilator teracak plus standardisasi empiris murni dari aliran observasi tetap menghasilkan MSE **`0.0223`** vs **`1.0951`** pada pelatihan dari nol (~**49× lebih akurat**), dengan transfer relasional zero-shot VSA `100%`.
3. **Kemunculan Strategi Kontinu (`exp_a`, 5/5 PASS)**: Kebijakan kontinu ber archives kristalisasi mengalahkan baseline tak terlatih (`0.608` vs `0.230`) dan ablasi tanpa kristalisasi (`0.608` vs `0.561`) sambil menjaga jarak strategi `1.130` dari keempat arketipe statis v1.
4. **Pertumbuhan Representasi (`exp_b`, 5/5 PASS)**: Dari inisialisasi sempit `2D`, residu rekonstruksi mendorong pertumbuhan mandiri ke rata-rata **`8.2D`**. Namun secara jujur dilaporkan: pada horizon sangat pendek (`220` langkah), utilitas akhir `adapt_util = 0.2855` sedikit di bawah `fixed2D_abl = 0.3353` karena non-stasioneritas transien dan gangguan eksplorasi saat dimensi aktor-kritik baru beradaptasi (trade-off kapasitas vs kecepatan konvergensi jangka pendek).

### Kasus Kegagalan Terbuka (Dilaporkan Secara Jujur Tanpa Penyembunyian)

1. **`exp_c` (Pass Rate 40% [2/5], Mean OOD MSE `0.1169` vs target keras `< 0.05`)**:
   - *Temuan*: Penambahan penalti ketidakstabilan struktural (`Div`, `Exp`, dan komposisi `Square`/`Mul` tersarang) serta conditioning ridge **berhasil mengeliminasi ledakan ekstrapolasi OOD** (sebelumnya `seed=4084` sempat meledak ke `32.2741`, kini turun menjadi `0.2042`, dan 2/5 seed memulihkan hukum persis hingga **`1.57e-9`**; rata-rata `0.1169` tetap **5.4× lebih baik** dari regresi polinomial 1D `0.6349` dan unggul atas ablasi tanpa makro `0.1986`).
   - *Akar Kegagalan pada 3 Seed (`4026: 0.245`, `4084: 0.204`, `4113: 0.125`)*:
     - Parameter `inadequacy_var_ratio = 0.06` pada Task 2 membuat `inadequacy_trigger_rate = 0.0` (Pass 1 sudah mencapai MSE in-sample `< 0.025`, sehingga Pass 2 tidak terpicu meski masih terdapat error ekstrapolasi OOD di rentang `[-2.0, 2.0]` untuk suku perkalian `0.4*x0*x2`).
     - Pohon kedalaman-3 berbasis GP acak tetap rentan berhenti pada aproksimasi `tanh`/`cos` lokal di rentang sempit `[-1.4, 1.4]` dalam anggaran 26 generasi.

2. **`exp_d` (Pass Rate 30% [3/10], `dist = 0.470`, Return `-51.16` vs Greedy `-41.31`)**:
   - *Temuan*: Meski jauh lebih baik daripada ablasi tanpa subgoal (`-57.21`) dan mampu membawa agen rata-rata mendekati goal (`dist = 0.470`, termasuk `seed=5026` mencapai `dist=0.136`), return kalah dari kontroler PD `greedy` (`-41.31`).
   - *Akar Kegagalan*: Pada lingkungan `BarrierEnv` dengan penghalang Gaussian lunak sempit (`exp(-dx^2/0.22)`), kontroler PD agresif menerobos lurus melintasi puncak Gaussian hanya dalam ~2–3 langkah (`~ -21` penalti bahaya + `-20` jarak = `-41`). Sebaliknya, dalam mode closed-loop murni **tanpa `sub_min`/`sub_max`**, subgoal yang diusulkan dari konsep/sampling seragam sering masih menggesek ekor bahaya `-8.5*h` selama 3–5 langkah lebih lama saat membelok, atau pada `seed=5305` tidak memilih subgoal detour sama sekali (`sub=0`).

3. **`exp_g` (20-Seed Closed-Loop Coupled Latch+Wall: Pass Rate 20% [4/20], Latch Rate `20%`)**:
   - *Temuan*: Agen closed-loop v2 melampaui kontroler `greedy` sebesar **`+216.13` poin return** (`-108.93` vs `-325.06`) dan melampaui ablasi tanpa subgoal (`-119.47`). **Di setiap seed di mana agen berhasil mengaktifkan latch (`4/20`), seluruhnya (`4/4`) berhasil menyelesaikan lintasan ke tujuan (best return `-11.19`).**
   - *Akar Kegagalan pada 16 Seed (`latch = 0`, `dist ~ 1.33..2.39`)*:
     - **Pengaburan Diskontinuitas di RSSM Kontinu**: Tanpa label oracle atau oversampling khusus pada variabel `latch`, lonjakan diskrit `0 -> 1` pada radius sempit `0.42` di ruang 5D hanya tersentuh pada sebagian kecil langkah eksplorasi acak. Decoder observasi linier + laten Gaussian RSSM cenderung menghaluskan lompatan diskrit `latch`, sehingga imajinasi multi-langkah sering meremehkan nilai menyentuh pad di kuadran tepi.
     - **Keterbatasan Optimisasi CEM 2-Tahap Tanpa Nilai Eksplorasi Intrinsik**: Dalam `eval_subgoal`, dua optimisasi CEM berurutan (`leg1` 36 kandidat, `leg2` 36 kandidat) harus secara kebetulan menyentuh pad kecil lalu berbalik ke `(1.2, 0)` sementara bobot `final_goal` memiliki komponen netral `latch = 0.5`. Tanpa mekanisme *intrinsic curiosity* aktif saat eksplorasi untuk mencari transisi diskrit ber-novelitas tinggi (bukan sekadar jalan acak seragam), peluang penemuan latch di 20 seed acak masih terbatas di ~20%–45%.

---

## 4. Audit Kepatuhan Anti-Kecurangan (Anti-Cheating Verification Checklist)

- [x] **Tidak ada `plan_autonomous_subgoals()` / `subgoal_reached` loop di harness `exp_d` & `exp_g`**: Evaluasi hanya memanggil `agent.deliberate_step(din)`.
- [x] **Tidak ada batas manual `sub_min`/`sub_max`**: Batas ruang keadaan dipelajari online via `obs_min_`, `obs_max_`, `obs_mean_`, `obs_m2_`.
- [x] **Tidak ada inspeksi variabel lingkungan rahasia (`latch`) saat eksplorasi `exp_g`**: `reengineering_lab.cpp` menjalankan pengumpulan data murni secara periodik tanpa membaca status latch untuk mengarahkan pembelajaran.
- [x] **Tidak ada matriks oracle pada `exp_f`**: Dihapus total (`inv_rot_b` dan `wB` tidak pernah diketahui agen).
- [x] **Reward utilitas metakognitif netral (`exp_a`, `exp_e`)**: Tidak ada bonus buatan per jenis strategi.
- [x] **Determinisme & Kebersihan Memori Terverifikasi**: Double-probe bit-identik (`exact_reproducibility = true`), `tracked_live_bytes = 0`, ASan + UBSan bersih.

---

## 5. Rekomendasi Lanjutan (Tahap 5 Roadmap)

1. **Intrinsic Motivation & Transition-Driven Exploration**: Mengintegrasikan bonus eksplorasi epistemik (`ep_kl`) ke dalam kebijakan pengambilan data eksplorasi agar agen secara aktif mengunjungi region langka bertransisi diskrit (seperti tuas/latch) tanpa memerlukan arahan programmer.
2. **Latent RSSM Hybrid (Kontinu + Kategorikal/Jump State)**: Menambahkan komponen variabel laten diskrit (*Gumbel-Softmax* / *Straight-Through*) pada `LatentWorldModel` agar transisi biner/hibrida seperti `latch` tidak terhaluskan oleh dekoder Gaussian.
3. **OOD-Aware Active Querying / Verification pada `MathProcessor`**: Menggunakan *cross-validation leave-block-out* (tepi vs tengah domain latih teramati) sebagai sinyal ketidakcukupan tambahan untuk memicu Pass 2 pada `exp_c` saat terjadi kesalahan ekstrapolasi batas.
4. **Adaptive Subgoal Horizon & Direct-Policy Amortization**: Melatih kebijakan pencadangan subgoal amortisasi di atas `WorkingMemory` dan `ConceptPrototype` untuk menggantikan dua loop CEM acak ketika ruang dimensi meningkat di atas 5D.
