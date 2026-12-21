# PROYEK RED QUEEN — TAHAP 2: PERANCANGAN ARSITEKTUR KOGNITIF

## 1. Prinsip Arsitektur

Arsitektur **Red Queen** dirancang sebagai **sistem kognitif dinamis modular non-Transformer** dengan batas antarmuka yang ketat. Tidak ada *self-attention* Transformer ($QK^\top / \sqrt{d}$), tidak ada LLM eksternal, dan tidak ada pohon templat respons statis. Seluruh pertukaran informasi antar-subsistem menggunakan vektor kontinu, hipervektor VSA, dan paket error/modulasi yang terdifinisi secara matematis.

---

## 2. Topologi 10 Subsistem Kognitif Terpisah namun Terkopel

```
                   +-------------------------------------------+
                   |   [9] CognitiveController (PBWM + RL)     |
                   |   Go/NoGo Gate, Mode: Perceive/Sim/Learn  |
                   +-----+---------------+---------------+-----+
                         |               |               |
                         v               v               v
[Sensory Input] --> [6] PredictiveSystem <---> [2] WorkingMemory
                         |     ^                 (Fixed Slots)
                         v     |                       ^
                 [1] NeuralCore (CfC/PC/e-prop)        |
                         |                             v
        +----------------+----------------+    [5] ReasoningEngine (VSA/HDC)
        |                                 |            ^
        v                                 v            |
[4] PlasticityEngine             [7] SimulationEngine  +---> [8] MathProcessor
(Hebbian PC + e-prop)            (Latent RSSM Rollout)        (Formal AST+Num)
        |                                 |
        v                                 v
[3] LongTermMemory (CLS: DAM Episodic + Slow Semantic) <---> [10] SelfEvaluator
```

### Kontrak Fungsional Tiap Subsistem

1. **`NeuralCore` (Inti Pemrosesan Neural):**
   - Menampung dinamika kontinu (*Closed-form Continuous-time* / CfC & RK4-LTC) serta unit rekuren dengan memori keadaan internal $h_t \in \mathbb{R}^{D_h}$ dan interval waktu eksplisit $\Delta t > 0$.
   - Bertanggung jawab atas representasi terdistribusi real-time dan ekstraksi fitur temporal kausal.
2. **`WorkingMemory` (Memori Kerja):**
   - Penyangga aktif berkapasitas tetap ($M$ slot $\times D_w$ dimensi, misal $M=8, D_w=128$) terinspirasi korteks prefrontal (PFC).
   - Setiap slot menyimpan vektor keadaan, nilai *salience*, dan gerbang retensi $g_m \in [0, 1]$. Pembaruan hanya terjadi bila gerbang `Go` terbuka oleh `CognitiveController`.
3. **`LongTermMemory` (Memori Asosiatif Jangka Panjang — CLS):**
   - Terdiri dari dua kompartemen:
     - **Hippocampal Episodic Store:** Memori cepat *one-shot* berbasis **Dense Associative Memory (DAM)** polinomial non-attention $E(s) = -\sum_\mu (\max(0, \xi^\mu \cdot s))^p$ dengan kapasitas terikat anggaran RAM dan *eviction* berbasis kepentingan.
     - **Neocortical Semantic Store:** Jaringan representasi terstruktur lambat yang dikonsolidasi melalui *interleaved replay* (Tahap 4).
4. **`PlasticityEngine` (Mekanisme Pembelajaran & Plastisitas):**
   - Mengelola pembaruan sinaptik lokal: (a) plastisitas Hebbian terpandu error prediksi $\Delta W \propto \varepsilon_{\text{post}} f(x_{\text{pre}})^\top$, dan (b) jejak eligibilitas tiga-faktor `e-prop` $\Delta W_{ji} = \eta L_j^t e_{ji}^t$ dengan pembatasan norma gradien dan *weight decay* untuk mencegah divergensi.
5. **`ReasoningEngine` (Mesin Penalaran):**
   - Bekerja di atas ruang VSA/HDC berdimensi $D_{\text{vsa}}$ (misal 2048–4096) menggunakan operasi *bundling* ($\oplus$), *binding* ($\otimes$), *unbinding* ($\oslash$), permutasi siklik ($\Pi$), dan *cleanup memory* atraktor untuk menyusun proposisi, relasi, dan hipotesis.
6. **`PredictiveSystem` (Sistem Pemrosesan Prediktif):**
   - Hierarki generasi *top-down* $\hat{x}_l = f(W_{l+1} f(x_{l+1}))$ dan propagasi error *bottom-up* $\varepsilon_l = \pi_l \odot (x_l - \hat{x}_l)$ untuk meminimalkan Variational Free Energy $F = \frac{1}{2} \sum_l \|\varepsilon_l\|^2_{\pi_l}$.
7. **`SimulationEngine` (Mesin Imajinasi & Simulasi Internal):**
   - Memodelkan dinamika laten (RSSM non-Transformer: keadaan deterministik $h_t$ + laten stokastik $z_t$) untuk mengeksekusi *rollout* mental $H$ langkah ke depan tanpa mengubah lingkungan nyata.
8. **`MathProcessor` (Sistem Pemrosesan Matematis):**
   - Menggabungkan representasi ekspresi terstruktur (AST/VSA) dengan evaluator numerik presisi tinggi (`double`) sehingga penalaran kuantitatif memiliki verifikasi aritmetika & aljabar nyata, bukan tebakan probabilistik.
9. **`CognitiveController` (Sistem Pengendalian Kognitif):**
   - Pengendali gerbang bergaya PBWM (Basal Ganglia Go/NoGo + Actor-Critic TD-error $\delta_t$) yang memilih aksi internal (`PERCEIVE`, `ENCODE_WM`, `MAINTAIN_WM`, `RETRIEVE_LTM`, `SIMULATE`, `REVISE_HYPOTHESIS`, `CONSOLIDATE`).
10. **`SelfEvaluator` (Mekanisme Evaluasi & Koreksi Mandiri):**
    - Memantau kesalahan prediksi berjalan (*running prediction error*), ketidakpastian kalibrasi, lonjakan energi bebas (*surprise*), serta memicu sinyal modulasi laju pembelajaran atau penolakan hipotesis bila prediksi melenceng dari observasi.

---

## 3. Anggaran Memori & Batasan Kompleksitas (Target Hardware: 2 vCPU / 4 GiB RAM)

Untuk menjaga jejak memori inti kognitif tetap jauh di bawah batas 4 GiB RAM (target < 128 MiB saat eksperimen penuh):
- `PredictiveSystem` (misal 4 lapisan $[128, 256, 256, 128]$): ~1.3 MiB untuk bobot `double` & gradien.
- `NeuralCore` CfC/e-prop ($D_h = 256$): ~2.5 MiB termasuk *eligibility traces* $e_{ji}$.
- `WorkingMemory` ($M = 16$ slot $\times 256$): 32 KiB.
- `LongTermMemory` DAM Episodic (kapasitas maks $K = 4096$ pola $\times 256$): 8 MiB.
- `ReasoningEngine` VSA ($D_{\text{vsa}} = 2048$, kamus hingga 2048 konsep): 32 MiB.
- Total anggaran inti + arena sementara: **< 64 MiB** (< 2% dari RAM tersedia), menyisakan ruang luas untuk pencatatan metrik eksperimen dan pengujian skalabilitas.

---

## 4. Kontrak Data & Invarian Antar-Subsistem

Semua subsistem berkomunikasi melalui struktur data eksplisit dalam `redqueen/include/redqueen/arch/cognitive_contracts.hpp`:
- Setiap vektor keadaan wajib lolos uji `is_finite()` sebelum dan sesudah pembaruan.
- Pembaruan bobot tidak diizinkan tanpa sinyal error atau sinyal modulasi yang terdefinisi secara eksplisit (`PlasticitySignal`).
- Tidak ada kode produksi yang boleh memodifikasi berkas sumbernya sendiri; seluruh adaptasi terjadi pada parameter keadaan, bobot sinaptik, dan isi memori.
