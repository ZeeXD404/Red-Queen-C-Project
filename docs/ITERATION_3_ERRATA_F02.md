# ITERATION 3 — ERRATA METODOLOGIS UNTUK TEMUAN `F-02`
**Klarifikasi Asumsi Teoretis Bayes Conflict Floor (`0.6587`) vs Sistem Stateful `RedQueenAgent`**

- **Status Kode `F-01` dan `F-02`:** Tidak diubah pada Iteration 4 Stage 1 sesuai batasan cakupan.
- **Tujuan Errata:** Memperjelas ruang lingkup matematis angka batas bawah `0.6587` yang dikutip di laporan Iteration 3 agar tidak disalahartikan sebagai bukti ketidakmungkinan universal bagi seluruh kelas prediktor.

---

## 1. Apa yang Benar-Benar Dibuktikan oleh `0.6587`

Dalam eksperimen `exp4` L3 (`invention_and_emergence_lab.cpp`), Task A dan Task B memakai distribusi input yang sama (`x ~ U[-1.4, 1.4]^4`) tanpa sinyal identitas tugas (task ID/context cue):
- Task A: $f_A(x) = \sin(x_0) + 0.4 x_1$
- Task B: $f_B(x) = 1.5 \cos(x_0 x_2) - 0.7 \tanh(x_1 - x_3)$
- Dari probe oracle Iteration 3 (`logs/iteration_3_audit_manifest.json`):
  $$\mathbb{E}[(f_A(x) - f_B(x))^2] = 2.63486$$

**Batas bawah Bayes-optimal sebesar:**
$$\text{MSE}^*_{\text{memoryless}} = \frac{1}{4}\mathbb{E}[(f_A(x) - f_B(x))^2] = \frac{2.63486}{4} = \mathbf{0.658714}$$
hanya berlaku **secara ketat** di bawah tiga asumsi eksplisit:
1. Prediktor **memoryless** ($\hat{y} = g(x)$ saja, tanpa state internal, riwayat urutan, atau konteks tugas).
2. Evaluasi gabungan dengan **prior seimbang** $P(\text{Task A}) = P(\text{Task B}) = 0.5$ pada distribusi input identik.
3. Tidak ada petunjuk kontekstual maupun informasi temporal antar-langkah yang membedakan Task A dari Task B.

---

## 2. Rekonsiliasi dengan Hasil `RedQueenAgent` Stateful (`interleaved`)

Di Iteration 3 (`docs/ITERATION_3_MEMORY_LEARNING_AUDIT.md`), uji *interleaved (same dist)* pada `RedQueenAgent` menghasilkan:
- Task A MSE: **`0.5632 ± 0.2324`**
- Task B MSE: **`0.6529 ± 0.1357`**
- Rata-rata gabungan (Task A & Task B dengan bobot sama):
  $$\frac{0.5632 + 0.6529}{2} = \mathbf{0.60805} < 0.658714$$

Angka `0.60805` berada **di bawah** `0.658714`, dan itu **bukan kontradiksi** terhadap teorema Bayes. Penyebab yang secara teoretis memungkinkan rata-rata empiris di bawah `0.658714`:
1. **Agen bersifat stateful** — `RedQueenAgent` memelihara state internal (memori kerja, EMA kesalahan, `active_hyp_`, representasi adaptif, dan parameter yang terus berubah seiring urutan sampel), sehingga prediksinya merupakan fungsi $g(x_t, s_t)$, **bukan** $g(x_t)$ memoryless.
2. **Evaluasi *sequential/interleaved* mengandung sinyal waktu/riwayat** — jika sampel Task A dan Task B muncul dalam pola atau urutan lokal tertentu, sistem stateful dapat mengeksploitasi informasi temporal/state $s_t$ yang tidak tersedia bagi prediktor memoryless.
3. **Variansi sampel empiris & kemungkinan bias prior** — dengan deviasi standar besar (`±0.2324` dan `±0.1357`), rata-rata sampel terbatas juga dapat berfluktuasi di sekitar lantai Bayes ketika bobot aktual evaluasi atau sampel uji tidak identik sempurna dengan ekspektasi populasi.

---

## 3. Koreksi Pernyataan Metodologis

Kalimat yang menyebut benchmark `exp4` L3 sebagai *"mathematically impossible"* terlalu luas tanpa mencantumkan asumsi prediktor. Pernyataan yang tepat dan akurat secara ilmiah adalah:

> **Koreksi `F-02`:** Di bawah skema evaluasi *zero-context, equal-prior, same-input-distribution*, **prediktor memoryless** $g(x)$ dibatasi secara fundamental oleh lantai MSE Bayes $\mathbf{0.658714} > 0.65$. Untuk **agen stateful** $g(x_t, s_t)$, batas `0.658714` **tidak** berlaku sebagai ketidakmungkinan mutlak jika urutan/konteks implisit dapat diinferensi dari state internal; oleh karena itu hasil *interleaved* (`Task A = 0.5632`, `Task B = 0.6529`, rata-rata `0.60805`) tidak melanggar teori. Namun, ketika diuji secara *sequential* `A -> B -> probe A` tanpa context cue dan dengan `active_hyp_` tunggal yang menimpa prediksi global, benchmark tetap cacat rancangan karena mencampur konflik distribusi tak teramati dengan masalah retensi memori (`F-01` orphaned CLS replay dan `F-02` global `active_hyp_` override).

---

## 4. Rekomendasi untuk Stage Berikutnya (Belum Diterapkan di Stage 1)

1. Redesign `exp4` L3 dengan **explicit task/context cue** atau **disjoint input support** agar retensi memori dapat diukur terpisah dari ambiguitas distribusi.
2. Tetap tangani dua bug nyata secara independen: `F-01` (sambungkan `cls_.pc_` replay ke jalur prediksi/pembelajaran aktual) dan `F-02` (ganti `active_hyp_` tunggal global dengan bank hipotesis ber-konteks).
3. Laporkan selalu asumsi kelas prediktor (memoryless vs stateful), prior tugas, dan jumlah sampel bersama setiap klaim batas bawah teoretis.
