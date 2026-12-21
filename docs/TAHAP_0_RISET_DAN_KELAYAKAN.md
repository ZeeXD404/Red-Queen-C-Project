# PROYEK RED QUEEN — TAHAP 0: PENELITIAN DAN PENILAIAN KELAYAKAN

## 1. Audit Lingkungan Komputasi & Kelayakan Infrastruktur (Terverifikasi)

Hasil inspeksi langsung terhadap lingkungan eksekusi saat ini:
- **OS & Kernel:** Debian GNU/Linux 12 (bookworm), `x86_64` (gVisor sandbox).
- **CPU & SIMD:** 2 vCPU dengan dukungan instruksi `sse4_1`, `sse4_2`, `avx`, `avx2`, `fma`, `bmi1`, `bmi2`, `avx512f`, `avx512_vnni`.
- **Memori:** 4.0 GiB RAM total (~3.5 GiB tersedia), 0 B Swap.
- **Toolchain C++:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`, `GNU Make`, standar C++20 terverifikasi (`__cplusplus=202002`) dengan flag `-O2 -mavx2 -mfma`.
- **Alat Bantu Lain:** `git`, `curl`, `wget`, `tar`, `unzip`, `python3 3.11.2` (library standar; modul `ensurepip`/`pip` tidak tersedia secara global), serta lingkungan Node.js/Vite/TypeScript.
- **Hak Akses:** Berjalan sebagai `appuser` (`uid=1000`) tanpa `sudo`/`root`, sehingga instalasi paket OS via `apt-get` tidak tersedia. Pustaka C++ tambahan (bila diperlukan secara ilmiah dan teknis pada tahap lanjut) harus berupa pustaka *header-only* atau dikompilasi di ruang pengguna lokal (`third_party/`).

**Implikasi Kelayakan Komputasi:**
Kapasitas RAM 4.0 GiB dan 2 vCPU mengharuskan arsitektur Red Queen bersifat **padat memori (*memory-compact*), deterministik, sadar-cache (*cache-aware*), dan memanfaatkan vektorisasi SIMD (`AVX2`/`FMA`)**, bukan jaringan raksasa puluhan juta parameter. Ini selaras dengan prinsip komputasi otak yang mengandalkan representasi terdistribusi/jarang (*sparse*), dinamika kontinu berparameter hemat, dan pembelajaran lokal/online.

---

## 2. Temuan Penelitian & Analisis Komparatif Arsitektur Non-Transformer

Berikut evaluasi objektif terhadap enam paradigma komputasi non-Transformer berdasarkan 9 kriteria proyek:

| Paradigma / Kandidat | Inspirasi Biologis | Fondasi Matematis | Kelayakan Komputasi (2 vCPU / 4 GB) | Kemampuan Pembelajaran & Adaptasi | Potensi Penalaran & Abstraksi | Keterbatasan Kritis |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Predictive Coding (PC)** *(Rao & Ballard 1999; Friston 2010; Whittington & Bogacz 2017)* | Tinggi: umpan balik kortikal top-down & error residual bottom-up. | Kuat: minimisasi Variational Free Energy ($F$), inferensi MAP/Bayesian lokal, plastisitas Hebbian lokal. | Sedang-Tinggi: memerlukan iterasi relaksasi/inferensi ($T$ langkah) per input; biaya sebanding ukuran lapisan. | Tinggi untuk persepsi, prediksi, dan adaptasi online lokal tanpa *weight transport* BPTT. | Sedang: kuat untuk inferensi kausal hierarkis & deteksi anomali; lemah pada manipulasi simbolik diskrit/aritmetika eksak sendirian. | Konvergensi relaksasi bisa lambat pada hierarki dalam; rentan terhadap *catastrophic forgetting* tanpa sistem memori komplementer. |
| **2. Spiking Neural Networks (SNN) + e-prop** *(Maass 2002 LSM; Bellec et al. 2020)* | Sangat Tinggi: neuron LIF/ALIF, potensial aksi diskrit, *eligibility traces* + sinyal neuromodulator. | Kuat: ODE membran + gradien pengganti (*surrogate gradients*) & faktorisasi temporal lokal (`e-prop`). | Sedang: simulasi langkah waktu halus ($\Delta t \approx 1\text{ ms}$) pada CPU konvensional mahal jika jumlah neuron besar tanpa perangkat keras neuromorfik. | Baik untuk kredit temporal kausal online (mendekati BPTT pada TIMIT tanpa penyimpanan sejarah penuh). | Rendah-Sedang secara terisolasi: kuat pada pola temporal/sensorimotor, lemah pada abstraksi matematis/logika komposisional tanpa struktur tambahan. | Pelatihan sensitif terhadap hiperparameter ambang & *firing rate*; implementasi pada x86 CPU tanpa akselerator SNN memiliki *overhead* simulasi waktu. |
| **3. Continuous-Time / Liquid Networks (LTC / CfC)** *(Hasani et al. 2021, 2022)* | Tinggi: terinspirasi sistem saraf *C. elegans* dengan konstanta waktu sinaptik adaptif. | Kuat: sistem dinamik ODE non-otonom terikat (*bounded*) & aproksimasi bentuk tertutup (*Closed-form Continuous-time / CfC*). | Sangat Tinggi (khususnya CfC): 1–5 orde besaran lebih cepat dari solver ODE numerik dengan ekspresivitas tinggi pada parameter sedikit. | Tinggi pada data deret waktu kontinu, kontrol adaptif, dan pemodelan dinamika dunia. | Sedang: unggul pada pemodelan sistem dinamis & prediksi trajektori; tidak dirancang untuk pengikatan variabel simbolik (*variable binding*). | Membutuhkan BPTT atau pembelajaran berbasis gradien/evolusi untuk pelatihan mendalam; memori jangka panjang tetap terbatas oleh kapasitas *hidden state*. |
| **4. Structured State Space Models (S4 / HiPPO)** *(Gu et al. 2021/2022)* | Rendah-Sedang: proyeksi polinomial ortogonal historis (*HiPPO*), bukan sirkuit kortikal biologis. | Sangat Kuat: sistem LTI kontinu $(A,B,C,D)$, struktur Normal-Plus-Low-Rank (NPLR), kernel konvolusi / rekurensi $O(1)$ per langkah inferensi. | Tinggi pada inferensi rekuren ($O(N)$ per langkah), cocok untuk CPU pada dimensi moderat. | Baik untuk dependensi jangka sangat panjang (LRA), namun umumnya dilatih offline secara terawasi dengan BPTT/FFT. | Rendah-Sedang: pemodelan sekuens panjang sangat baik, tetapi representasi tetap linier-LTI (diselipkan non-linearitas antar lapisan), bukan mesin penalaran hipotesis. | Kurang plastis secara online tanpa modifikasi; kurang mencerminkan kontrol kognitif dinamis (*gating* selektif berbasis tujuan). |
| **5. Dense Associative Memory (DAM) & Complementary Learning Systems (CLS)** *(McClelland et al. 1995; Krotov & Hopfield 2016)* | Tinggi: pemisahan fungsi hipokampus (cepat, jarang) dan neokorteks (lambat, terstruktur), serta jaringan atraktor. | Kuat: minimisasi fungsi energi non-kuadratik $E = -\sum_\mu F(\xi^\mu \cdot s)$ dengan kapasitas penyimpanan eksponensial (tanpa harus memakai *softmax attention* Transformer). | Tinggi: operasi dot-product/polinomial vektor sangat ramah SIMD (`AVX2`/`FMA`) pada CPU. | Kuat untuk penyimpanan *one-shot* (hipokampal) & konsolidasi bertahap (*interleaved replay*) mencegah *catastrophic forgetting*. | Sedang: mendukung penyelesaian pola (*pattern completion*) & asosiasi lintas-modal, bukan manipulasi aljabar atau perencanaan multi-langkah sendirian. | Memerlukan mekanisme pengindeksan & pembersihan (*consolidation/pruning*) agar memori episodik tidak tumbuh tak terbatas di RAM 4 GB. |
| **6. Vector Symbolic Architectures (VSA) / Hyperdimensional Computing (HDC) + PBWM** *(Kanerva 2009; O'Reilly & Frank 2006; Eliasmith 2012 Spaun)* | Tinggi: representasi terdistribusi berdimensi tinggi di korteks + *gating* Basal Ganglia–PFC (Go/NoGo) berbasis RL dopaminergik. | Kuat: aljabar ruang vektor berdimensi tinggi (quasi-ortogonalitas, *bundling* $\oplus$, *binding* $\otimes$, permutasi $\Pi$) + Actor-Critic RL. | Sangat Tinggi: vektor biner/bipolar/real berdimensi $D \in [1024, 10000]$ sangat cepat di CPU (`AVX2`/bitwise `popcount`). | Kuat pada pembelajaran asosiatif instan, pengikatan peran-pengisi (*role-filler*), & pembelajaran kebijakan *gating* memori kerja (1-2-AX). | Tinggi: mampu melakukan analogi struktural, representasi pohon/graf/ekspresi matematis terikat, dan penalaran berbasis aturan tanpa Transformer. | Operasi *binding* menimbulkan *cross-talk noise* yang memerlukan memori pembersih (*cleanup memory* / DAM) untuk mengembalikan simbol bersih. |

---

## 3. Pemisahan Ketat: Bukti Empiris vs. Hipotesis Teoretis vs. Asumsi Rekayasa

### A. Temuan yang Didukung Eksperimen (dari Literatur Terverifikasi)
1. **Predictive Coding lokal mendekati gradien backpropagation:** Whittington & Bogacz (2017) membuktikan secara matematis dan eksperimental bahwa jaringan *predictive coding* dengan plastisitas Hebbian lokal konvergen mendekati pembaruan bobot *backpropagation* pada kondisi kesetimbangan tertentu.
2. **Pembelajaran rekuren kausal pada neuron impuls:** Bellec et al. (2020) menunjukkan `e-prop` dapat melatih Recurrent Spiking Neural Networks secara online dan kausal mendekati performa BPTT pada pengenalan ucapan TIMIT dan tugas memori tunda.
3. **Efisiensi Closed-form Continuous-time (CfC):** Hasani et al. (2022) memvalidasi bahwa aproksimasi analitis bentuk tertutup terhadap ODE Liquid Time-Constant (Hasani et al. 2021) mempercepat komputasi 1–5 orde besaran dibanding solver ODE numerik dengan mempertahankan kestabilan dan ekspresivitas trajektori.
4. **Kapasitas Memori Asosiatif Padat (DAM):** Krotov & Hopfield (2016) menunjukkan bahwa fungsi energi polinomial berderajat tinggi mengatasi batas kapasitas $0.14N$ jaringan Hopfield klasik dan menyimpan pola secara super-linier/eksponensial.
5. **Pengikatan & Gating Memori Kerja:** O'Reilly & Frank (2006) membuktikan model PBWM menyelesaikan tugas memori kerja temporal bersyarat (seperti 1-2-AX) melalui mekanisme *gating* Go/NoGo berbasis Actor-Critic tanpa "homunculus" eksternal; Eliasmith et al. (2012, Spaun) mendemonstrasikan 2,5 juta neuron terstruktur dengan Semantic Pointers dapat menjalankan 8 tugas kognitif terpadu.
6. **Simulasi Latent World Model Non-Transformer:** Hafner et al. (2019, PlaNet) menunjukkan Recurrent State-Space Model (RSSM, berbasis komponen deterministik rekuren + stokastik laten) mampu merencanakan aksi multi-langkah di ruang laten menggunakan *Cross-Entropy Method* (CEM) dengan efisiensi sampel tinggi.

### B. Hipotesis Teoretis (Belum Menjadi Hukum Universal Tunggal)
1. **Free Energy Principle sebagai teori penyatu otak (Friston 2010):** Menawarkan kerangka normatif elegan yang menyatukan persepsi, aksi, dan inferensi Bayesian, tetapi masih diperdebatkan dalam komunitas neurosains mengenai tingkat falsifiabilitas empiris dan bagaimana mekanisme abstraksi simbolik tingkat tinggi muncul murni dari minimisasi energi bebas.
2. **Integrasi hipokampus–neokorteks melalui *systems consolidation* (McClelland et al. 1995):** Didukung kuat oleh data amnesia retrograd dan menginspirasi *experience replay*, namun detail algoritma *replay* selektif yang optimal untuk penalaran komposisional belum sepenuhnya mapan.
3. **Hipotesis bahwa VSA/HDC adalah dasar komputasi simbolik di korteks (Kanerva 2009):** Memberikan model matematis yang sangat bersih untuk *variable binding* tanpa struktur simbolik diskrit, namun belum ada bukti mikro-anatomi definitif bahwa korteks mengimplementasikan operasi *circular convolution* atau XOR eksak.

### C. Asumsi Rekayasa (Untuk Proyek Red Queen)
1. Tidak ada arsitektur tunggal (PC saja, SNN saja, CfC saja, atau VSA saja) yang secara mandiri mampu memenuhi seluruh 10 Tujuan Fundamental secara efektif pada perangkat keras 2 vCPU / 4 GB RAM.
2. **Integrasi modular terkopel-erat (*coupled multi-subsystem cognitive architecture*)** jauh lebih layak secara ilmiah dan rekayasa: menggabungkan kekuatan masing-masing paradigma di tempat yang paling kuat secara matematis.
3. Untuk menghindari ketergantungan pada *backpropagation* global non-biologis maupun Transformer, pembelajaran dalam inti Red Queen sebaiknya mengutamakan kombinasi: **(i) pembelajaran lokal berbasis error prediksi & Hebbian/three-factor eligibility**, **(ii) pembelajaran penguatan (Actor-Critic) untuk pengendalian gerbang kognitif**, dan **(iii) konsolidasi memori cepat-lambat (hipokampal-neokortikal)**.

---

## 4. Arah Arsitektur yang Diusulkan (Hipotesis Desain Awal untuk Ditinjau)

Berdasarkan sintesis multidisiplin di atas, arah pengembangan yang paling dapat dipertanggungjawabkan secara ilmiah untuk **PROYEK RED QUEEN** adalah **Arsitektur Kognitif Hibrida Non-Transformer Berbasis Dinamika Prediktif, VSA, dan Memori Komplementer** dengan pemetaan subsistem awal sebagai berikut:

1. **Inti Pemrosesan Neural & Sistem Pemrosesan Prediktif:**
   - Hierarki **Predictive Coding** (Rao & Ballard 1999; Whittington & Bogacz 2017) berpasangan dengan unit dinamika temporal **Closed-form Continuous-time (CfC)** (Hasani et al. 2022) untuk memproses aliran keadaan berurutan dan meminimalkan error prediksi secara kontinu tanpa Transformer maupun solver ODE berat.
2. **Memori Kerja & Pengendalian Kognitif:**
   - Slot memori kerja berbasis representasi terdistribusi yang dikendalikan oleh mekanisme **Gating PFC–Basal Ganglia (PBWM)** (O'Reilly & Frank 2006) menggunakan pembelajaran penguatan Actor-Critic dan *eligibility traces*.
3. **Memori Asosiatif Jangka Panjang & Konsolidasi:**
   - Arsitektur **Complementary Learning Systems (CLS)** (McClelland et al. 1995): penyangga episodik cepat berbasis **Dense Associative Memory (DAM)** polinomial non-attention (Krotov & Hopfield 2016) + memori semantik terstruktur yang diperbarui perlahan melalui *interleaved replay*.
4. **Penalaran Logis, Asosiatif, & Pemrosesan Matematis:**
   - Lapisan **Vector Symbolic Architecture / Hyperdimensional Computing (VSA/HDC)** (Kanerva 2009) yang dipasangkan dengan modul pembersihan atraktor DAM dan mesin evaluasi numerik/simbolik terstruktur, memungkinkan pengikatan peran-pengisi, penalaran analogi, komposisi hipotesis, dan perhitungan matematis tanpa templat teks statis.
5. **Mesin Imajinasi, Simulasi Internal, & Evaluasi Mandiri:**
   - **Latent Recurrent State-Space Model (RSSM)** non-Transformer (Hafner et al. 2019) yang melakukan simulasi *rollout* ke depan (*mental simulation*), mengevaluasi prediksi vs realitas melalui metrik *Free Energy / Prediction Error*, dan memperbaiki model dunia serta kebijakan pengendalian kognitifnya.
6. **Plastisitas & Pembelajaran Berkelanjutan:**
   - Aturan pembaruan lokal (Hebbian + error prediksi + modulasi tiga-faktor ala `e-prop` Bellec et al. 2020) dengan perlindungan terhadap *catastrophic forgetting* melalui konsolidasi episodik-semantik.

> **Catatan Kritis:** Seluruh pemetaan di atas adalah **hipotesis arsitektur awal** dari Tahap 0. Setiap subsistem wajib diformulasikan secara matematis (Tahap 1), dirancang antarmukanya secara ketat (Tahap 2), diimplementasikan dalam C++20 native, dan diuji secara terisolasi di laboratorium sebelum diintegrasikan.

---

## 5. Referensi Ilmiah Terverifikasi

1. Rao, R. P. N., & Ballard, D. H. (1999). *Predictive coding in the visual cortex: a functional interpretation of some extra-classical receptive-field effects*. Nature Neuroscience, 2(1), 79–87.
2. Friston, K. (2010). *The free-energy principle: a unified brain theory?* Nature Reviews Neuroscience, 11(2), 127–138.
3. Whittington, J. C. R., & Bogacz, R. (2017). *An Approximation of the Error Backpropagation Algorithm in a Predictive Coding Network with Local Hebbian Synaptic Plasticity*. Neural Computation, 29(5), 1229–1262.
4. Maass, W., Natschläger, T., & Markram, H. (2002). *Real-time computing without stable states: A new framework for neural computation based on perturbations*. Neural Computation, 14(11), 2531–2560.
5. Bellec, G., Scherr, F., Subramoney, A., Hajek, E., Salaj, D., Legenstein, R., & Maass, W. (2020). *A solution to the learning dilemma for recurrent networks of spiking neurons*. Nature Communications, 11, 3625.
6. Hasani, R., Lechner, M., Amini, A., Rus, D., & Grosu, R. (2021). *Liquid Time-Constant Networks*. Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-21), 35(9), 7657–7666.
7. Hasani, R., Lechner, M., Amini, A., Liebenwein, L., Ray, A., Tschaikowski, M., Teschl, G., & Rus, D. (2022). *Closed-form continuous-time neural networks*. Nature Machine Intelligence, 4, 992–1003.
8. Gu, A., Goel, K., & Ré, C. (2022). *Efficiently Modeling Long Sequences with Structured State Spaces*. International Conference on Learning Representations (ICLR 2022).
9. McClelland, J. L., McNaughton, B. L., & O'Reilly, R. C. (1995). *Why there are complementary learning systems in the hippocampus and neocortex: Insights from the successes and failures of connectionist models of learning and memory*. Psychological Review, 102(3), 419–457.
10. Krotov, D., & Hopfield, J. J. (2016). *Dense Associative Memory for Pattern Recognition*. Advances in Neural Information Processing Systems (NeurIPS 2016).
11. Kanerva, P. (2009). *Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors*. Cognitive Computation, 1(2), 139–159.
12. O'Reilly, R. C., & Frank, M. J. (2006). *Making Working Memory Work: A Computational Model of Learning in the Prefrontal Cortex and Basal Ganglia*. Neural Computation, 18(2), 283–328.
13. Eliasmith, C., Stewart, T. C., Choo, X., Bekolay, T., DeWolf, T., Tang, Y., & Rasmussen, D. (2012). *A Large-Scale Model of the Functioning Brain*. Science, 338(6111), 1202–1205.
14. Hafner, D., Lillicrap, T., Fischer, I., Villegas, R., Ha, D., Lee, H., & Davidson, J. (2019). *Learning Latent Dynamics for Planning from Pixels*. International Conference on Machine Learning (ICML 2019).
