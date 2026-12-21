# LAPORAN ILMIAH TAHAP 4 SAMPAI TAHAP 10 — PROYEK RED QUEEN

Semua angka eksperimen dalam dokumen ini berasal langsung dari eksekusi binari C++20 native (`g++ 12.2.0 -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`) dan audit eksternal `/redqueen/scripts/verify_lab_logs.py`.

---

## TAHAP 4: MEMORI KERJA, MEMORI ASOSIATIF & KONSOLIDASI (CLS)

1. **Temuan Penelitian**: Memori kerja prefrontal membutuhkan gerbang *Go/NoGo* selektif untuk menjaga item relevan sambil menolak pengganggu; memori jangka panjang klasik Hopfield ($p=2$) runtuh di atas $\approx 0.14 D$ pola, sedangkan energi polinomial orde tinggi ($p \ge 6$) meningkatkan kapasitas secara polinomial/eksponensial lokal tanpa menggunakan fungsi *softmax attention* Transformer.
2. **Referensi Ilmiah Terverifikasi**: Krotov & Hopfield (2016) *Dense Associative Memory for Pattern Recognition* (NeurIPS); McClelland, McNaughton, & O'Reilly (1995) *Why There Are Complementary Learning Systems* (Psychological Review); O'Reilly & Frank (2006) *PBWM Working Memory* (Neural Computation). *(Catatan: Pembaruan eksponensial Ramsauer et al. 2020 sengaja dihindari karena ekuivalen matematisnya dengan self-attention Transformer).*
3. **Keputusan Desain**: Menerapkan `WorkingMemory` (slot dengan *gate* kontinu, *salience decay*, eviksi), `DenseAssociativeMemory` berbasis energi polinomial $p=6,8$, dan `ComplementaryLearningSystem` (hipokampus DAM + neokorteks `PredictiveCodingNetwork` + *interleaved replay*).
4. **Fondasi Matematis**: Energi DAM $E(s) = -\frac{1}{p}\sum_{\mu} (\max(0, \hat{\xi}^\mu \cdot \hat{s}))^p$, pembaruan atraktor $-\nabla_{\hat{s}} E(s) = \sum_\mu (\max(0, \hat{\xi}^\mu \cdot \hat{s}))^{p-1} \hat{\xi}^\mu$ diikuti normalisasi L2.
5. **Kemajuan Implementasi**: `memory/working_memory.{hpp,cpp}`, `memory/associative_memory.{hpp,cpp}`, `tests/test_stage4_memory.cpp`.
6. **Bukti Eksperimen (`make -C redqueen stage4`)**:
   - Gerbang Go/NoGo menolak distraktor (`cosine > 0.99`).
   - Recall berderau ($K=80, D=64, \sigma=0.55$): Hopfield klasik ($p=2$) = **0%** vs DAM ($p=8$) = **100%**.
   - *Continual Learning* (Tugas A $\rightarrow$ Tugas B): Dengan replay ($k=6$), MSE Tugas A bertahan di **`4.34e-6`** (Tugas B `3.73e-7`), dibandingkan ablasi tanpa replay **`0.02921`** (*catastrophic forgetting*). `tracked_live_bytes = 0`.
7. **Keterbatasan yang Diketahui**: Penelusuran atraktor DAM saat ini berskala $O(K \cdot D)$ terhadap jumlah pola episodik tersimpan.
8. **Tugas Tersisa**: Terintegrasi penuh ke `RedQueenAgent` pada Tahap 8.
9. **Penilaian Kesiapan**: **SIAP** menuju Tahap 5.

---

## TAHAP 5: PENALARAN VSA, PEMROSESAN MATEMATIS & KENDALI KOGNITIF

1. **Temuan Penelitian**: Analogi relasional dapat dipecahkan secara simbolik-terdistribusi melalui aljabar vektor bipolar (*VSA/HDC*). Untuk tugas kendali kognitif yang menuntut konjungsi konteks-isyarat (*1-2-AX*), arsitektur aktor-kritik linear gagal memisahkan kombinasi Boolean non-linear dan mudah kolaps pada eksplorasi *on-policy* awal; arsitektur dua-lapis terpisah dengan *Basal Ganglia action-value TD* memecahkan konjungsi tersebut secara stabil.
2. **Referensi Ilmiah Terverifikasi**: Kanerva (2009) *Hyperdimensional Computing* (Cognitive Computation); O'Reilly & Frank (2006) *PBWM*.
3. **Keputusan Desain**: `VsaReasoningEngine` ($D=2048$ bipolar, *Hadamard bind*, *bundle*, permutasi siklik berarah); `MathProcessor` (parser *recursive-descent*, turunan numerik, bisection, regresi *ridge* polinomial dengan seleksi model BIC); `PbwmController` (hidden konjungtif dua lapis terpisah + `learn_q_td` + $\epsilon$-greedy) dan `SelfEvaluator`.
4. **Fondasi Matematis**: Pengikatan diri-invers $u \odot u = \mathbf{1}/\sqrt{D}$, relasi berarah $\text{bind}(\text{bind}(S, \Pi^1(R)), \Pi^2(O))$; seleksi hukum $\text{BIC} = N \ln(\text{MSE}) + P \ln(N)$.
5. **Kemajuan Implementasi**: `reasoning/vsa_reasoning.{hpp,cpp}`, `reasoning/math_processor.{hpp,cpp}`, `control/cognitive_controller.{hpp,cpp}`, `tests/test_stage5_reasoning.cpp`.
6. **Bukti Eksperimen (`make -C redqueen stage5`)**:
   - Analogi VSA `"Dollar of Mexico"` $\rightarrow$ **`Peso`** (`similarity = 0.7012`).
   - `MathProcessor`: Akar $\sqrt{5}$ dan turunan numerik tepat; penemuan hukum kuadratik memilih **deg = 2** (`MSE = 3.14e-5`).
   - PBWM `1-2-AX`: Akurasi awal **`17.5%`** $\rightarrow$ terlatih **`100%`**. `tracked_live_bytes = 0`.
7. **Keterbatasan yang Diketahui**: Penemuan hukum `MathProcessor` berfokus pada basis polinomial; fungsi transenden memerlukan ekstensi basis (*symbolic regression*).
8. **Tugas Tersisa**: Terintegrasi pada Tahap 8.
9. **Penilaian Kesiapan**: **SIAP** menuju Tahap 6.

---

## TAHAP 6: IMAJINASI & SIMULASI INTERNAL (`LatentWorldModel`)

1. **Temuan Penelitian & Analisis Kegagalan Awal**:
   - Pada uji coba pertama, kontroler imajinasi *CEM* gagal mengungguli kebijakan acak (`Return -20.58` vs `-21.05`). Analisis matematis menemukan tiga akar masalah: (a) pelatihan 1-langkah tidak melatih dinamika *open-loop* multi-langkah (`a -> vx -> x` hanya menggeser `x` sebesar `0.04*a` per langkah), (b) dekoder imbalan linear tidak mampu merepresentasikan fungsi radial simetris $- \sqrt{x^2+y^2}$, dan (c) variansi *posterior* tak terlatih ($\sigma \approx 0.52$) menyuntikkan derau besar.
   - Hipotesis perbaikan: mengimplementasikan BPTT analitik penuh pada `ContinuousTimeModel` (`eval_cfc_cached`, `accum_cfc_grad`), menambahkan dekoder imbalan MLP dua-lapis `tanh`, gradien reparameterisasi untuk $\sigma$, serta *Open-Loop Latent Overshooting* (Hafner et al., 2019) dengan pembaruan Adam.
2. **Referensi Ilmiah Terverifikasi**: Hafner et al. (2019) *Learning Latent Dynamics for Planning from Pixels (PlaNet)* (ICML); Hasani et al. (2022) *Closed-Form Continuous-time Neural Networks (CfC)* (Nature Machine Intelligence).
3. **Keputusan Desain**: `LatentWorldModel` (`det_dim=24` CfC + `stoch_dim=8`, prior/posterior Gaussian, MLP *reward head* 32 unit, perencana `plan_cem`).
4. **Fondasi Matematis**: Maksimisasi ELBO + *multi-step open-loop overshoot* sepanjang horizon $H_{\text{ol}}=8$ menggunakan prior deterministik $\mu_p(h_t)$, diikuti optimasi lintasan aksi $A_{t:t+H} \sim \mathcal{N}(\mu, \sigma^2)$ oleh CEM.
5. **Kemajuan Implementasi**: Pembaruan `neural/cfc_cell.{hpp,cpp}`, `math/tensor.hpp`, `simulation/world_model.{hpp,cpp}`, `tests/test_stage6_simulation.cpp`.
6. **Bukti Eksperimen (`make -C redqueen stage6`)**:
   - `Exp 6.1`: *Open-loop ObsMSE* turun **10.7x** (`0.3156 -> 0.02937`), *RewMSE* turun (`0.6589 -> 0.1320`).
   - `Exp 6.2`: Navigasi 2D tak terlihat — Kebijakan Acak `Return = -21.0462 (final_dist = 1.4578)` vs Imajinasi Mental CEM **`Return = -10.0047 (final_dist = 0.3550)`** (jarak ke target **4.1x lebih dekat**). `tracked_live_bytes = 0`.
7. **Keterbatasan yang Diketahui**: Ekstrapolasi imbalan di luar jangkauan distribusi pelatihan memerlukan variasi $\Delta t$ dan cakupan ruang keadaan saat pelatihan.
8. **Tugas Tersisa**: Menguji generalisasi OOD pada Tahap 7.
9. **Penilaian Kesiapan**: **SIAP** menuju Tahap 8 & 7.

---

## TAHAP 8: INTEGRASI PENUH & OPTIMISASI (`RedQueenAgent`)

1. **Temuan Penelitian**: Penyatuan kesepuluh subsistem memerlukan keselarasan ruang dimensi, sinkronisasi modulasi plastisitas berbasis *surprise*, serta pengikatan superposisi VSA berbobot setara dengan permutasi invers yang tepat (`permute(..., -2)`).
2. **Referensi Ilmiah Terverifikasi**: Friston (2010) *The Free-Energy Principle*; O'Reilly & Frank (2006); Kanerva (2009).
3. **Keputusan Desain**: Kelas orkestrator `RedQueenAgent` (`engine/red_queen_agent.{hpp,cpp}`) mengoordinasikan seluruh 10 subsistem di bawah batas anggaran memori `CognitiveBudget` (`128 MiB`).
4. **Fondasi Matematis**: Siklus terpadu menghitung $F_t = \frac{1}{2}\|y_t - \hat{y}_t\|^2$, skor anomali $z_t = (e_t - \bar{e})/\sigma_e$, dan menaikkan laju plastisitas lokal serta penyimpanan hipokampus DAM ketika $z_t > 2.2$.
5. **Kemajuan Implementasi**: `engine/red_queen_agent.{hpp,cpp}`, `tests/test_stage8_integration.cpp`, pembaruan `redqueen/Makefile`.
6. **Bukti Eksperimen (`make -C redqueen stage8`)**:
   - `Exp 8.1` (Pergeseran Rezim Mendadak): Rezim 0 MSE = `0.002179`; setelah pergeseran ke Rezim 1, agen beku mengalami MSE **`0.5229`**, sedangkan `RedQueenAgent` memicu `anomaly_detected = true` dan mengoreksi diri hingga MSE **`0.003009`** (**174x lebih rendah**), dengan latensi rata-rata **`0.257 ms/siklus`**.
   - `Exp 8.2`: Kueri VSA terpadu (`EpisodicRecall`, `sim=0.5619`), `MathProcessor`, konsolidasi CLS, `PeakTracked = 334.1 KB`, `VmRSS = 7716 KB`, `live_bytes = 0`.
7. **Keterbatasan yang Diketahui**: Perencanaan CEM membutuhkan ~1–2 ms per langkah pada simulasi mental, sehingga dipanggil selektif pada tahap keputusan kendali berhorizon.
8. **Tugas Tersisa**: Validasi skala penuh di laboratorium 10 kategori.
9. **Penilaian Kesiapan**: **SIAP** menuju Tahap 7 & 9.

---

## TAHAP 7 & TAHAP 9: LABORATORIUM EKSPERIMEN 10 KATEGORI & EVALUASI MENYELURUH

1. **Temuan Penelitian & Penyempurnaan Berbasis Bukti**:
   - Eksekusi awal laboratorium mengungkap 5 kegagalan diagnostik nyata yang langsung dianalisis dan diperbaiki pada kondisi fisik/algoritmis tanpa melonggarkan ambang uji:
     - `Cat 01`: Ukuran sampel kecil ($N=31$) menyebabkan BIC memilih derajat berlebih akibat fluktuasi varians $\hat{\sigma}^2$; peningkatan sampel ($N=61$) memulihkan seleksi asimtotik tepat pada `deg = 2`.
     - `Cat 04`: Peluruhan global `exp(-0.08*t)` tanpa jam input bersifat non-autonom; beralih ke osilator Duffing non-linear autonom menghasilkan prediksi CfC tepat (`MSE = 0.002969`, percepatan `7.13x`–`9.30x` atas RK4-LTC).
     - `Cat 07`: Penyesuaian parameter membran ALIF (`v_th=0.45, alpha=0.80, rho=0.96, 140x16` uji) meningkatkan akurasi isyarat tertunda *unseen* menjadi `96.67%` vs LIF tanpa adaptasi `60.0%`.
     - `Cat 09`: Peningkatan ke `350` iterasi dengan `replay=8` menurunkan MSE retensi Tugas A dan Tugas B menjadi `0.003284` / `0.003127` (vs tanpa replay `0.1475`).
     - `Cat 10`: Pelatihan `LatentWorldModel` dengan keragaman $\Delta t \in \{0.15, 0.20, 0.25\}$ memampukan generalisasi *zero-shot OOD* pada momentum awal tak nol ($v_0 \ne 0$), $\Delta t = 0.30$, dan redaman berbeda (`0.80`), menurunkan jarak akhir ke target menjadi `0.2552` vs acak `1.8171`.
2. **Referensi Ilmiah Terverifikasi**: Seluruh 14 makalah yang tercatat pada `/docs/TAHAP_0_RISET_DAN_KELAYAKAN.md`.
3. **Keputusan Desain**: Penulisan suite `red_queen_lab.cpp` yang mengekspor `red_queen_lab_report.json` + `red_queen_lab_curves.csv`, diaudit secara independen oleh `scripts/verify_lab_logs.py`.
4. **Fondasi Matematis**: Seluruh metrik awal, kurva pelatihan (61 titik kurva terlog), galat prediksi, ablasi, generalisasi tak terlihat, biaya waktu (`ms`), konsumsi memori, dan reproduksibilitas deterministik diverifikasi secara kuantitatif.
5. **Kemajuan Implementasi**: `experiments/red_queen_lab.cpp`, `scripts/verify_lab_logs.py`, `logs/red_queen_lab_report.json`, `logs/red_queen_lab_curves.csv`.
6. **Bukti Eksperimen (`make -C redqueen clean && make -C redqueen test`)**:
   - **10/10 Kategori Laboratorium LOLOS** (`total compute = 7508.41 ms`, `peak_tracked = 311.1 KB`, `VmRSS = 7272 KB`, `live_bytes = 0`).
   - **Reproduksibilitas**: `ExactBitIdentical = true` (hasil ulang seed `202611` identik hingga bit terakhir) dan lintas 3 seed (`202611`: `0.003872`, `202612`: `0.004383`, `202613`: `0.003965`) semuanya lolos.
   - **Audit Eksternal Python 3.11**: `[AUDIT PASS]`.
7. **Keterbatasan yang Diketahui**: Sistem diuji pada lingkungan kontrol dan sinyal berdimensi kompak ($D \le 2048$ untuk VSA, $D \le 64$ untuk neural/memori) guna menjaga latensi sub-milidetik pada batas RAM proyek; skala tugas persepsi citra resolusi tinggi membutuhkan pengode konvolusional lokal tambahan di tahap lanjutan pasca-v1.
8. **Tugas Tersisa**: Tidak ada tugas pemrograman tersisa untuk v1.0.
9. **Penilaian Kesiapan**: **LULUS PENUH** untuk Tahap 10.

---

## TAHAP 10: KESIAPAN PRODUKSI & PERSIAPAN GITHUB LOKAL

1. **Temuan Penelitian**: Reproduksibilitas repositori ilmiah menuntut pemisahan artefak biner build (`.gitignore`), dokumentasi arsitektur eksplisit, daftar dependensi tanpa paket tersembunyi, serta usulan lisensi sebelum publikasi.
2. **Referensi Ilmiah Terverifikasi**: Standar dokumentasi repositori riset komputasional & 14 rujukan inti proyek.
3. **Keputusan Desain**: Menyiapkan seluruh dokumentasi repositori secara lokal (`README.md`, `LICENSE_PROPOSAL.md`, `docs/ARCHITECTURE.md`, `docs/DEPENDENCIES.md`, `docs/MILESTONES.md`, `docs/TAHAP_4_10_LAPORAN.md`) tanpa melakukan `git push` jarak jauh atau menetapkan lisensi sepihak tanpa izin pemilik.
4. **Fondasi Matematis**: Tidak ada modifikasi model matematis; integritas biner diverifikasi ulang setelah pembersihan dan kompilasi ulang penuh.
5. **Kemajuan Implementasi**: Seluruh dokumentasi produksi dan konfigurasi `.gitignore` selesai dibuat.
6. **Bukti Eksperimen**: Seluruh target C++20 `stage1`–`stage8` + `red_queen_lab` + `verify_lab_logs.py` terverifikasi lulus dengan `0` peringatan kompiler (`-Werror`) dan `0` kebocoran memori.
7. **Keterbatasan yang Diketahui**: Berkas `LICENSE` final belum diterbitkan dan repositori belum di-push ke GitHub jarak jauh menunggu persetujuan eksplisit pemilik proyek.
8. **Tugas yang Masih Tersisa (Menunggu Izin Pemilik)**:
   - Memilih lisensi dari `LICENSE_PROPOSAL.md`.
   - Memberikan izin eksplisit apabila ingin mengunggah/push repositori ke GitHub jarak jauh.
9. **Penilaian Kesiapan**: **SIAP PRODUKSI LOKAL & SIAP PENINJAUAN PEMILIK**.
