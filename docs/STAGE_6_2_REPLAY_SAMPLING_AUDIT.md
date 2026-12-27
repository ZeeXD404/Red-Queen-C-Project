# Stage 6.2.3 — Audit Integritas Replay Sampling

- **Status Sub-fase**: PASS (`RS-1..RS-10`: **10/10**)
- **Maturity Label**: `Implemented`, `Unit tested`, `Experimentally validated`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **Diverifikasi dengan**: AVX2, ASan+UBSan+LSan, Scalar (`-mno-avx2`)

---

## Perubahan Arsitektural (`continual_learning.cpp`)

1. Mode `ReplaySelectionMode::UniformRandom` kini menggunakan **partial Fisher-Yates shuffle tanpa pengembalian** (*without replacement*) di atas himpunan kandidat yang *eligible*.
2. `is_excluded_from_replay()` mengecualikan baik konflik `Unresolved` maupun versi `ResolvedRejected` di semua mode (`SelectivePriority`, `UniformRandom`, `FifoRecency`, `RecentOnly`, `NoReplay`).
3. Jika `batch_size` melebihi jumlah kandidat eligible, ukuran batch dibatasi secara aman ke jumlah eligible tanpa duplikasi indeks.
4. Bank kosong dan `batch_size == 0` ditangani bersih tanpa error.

---

## Hasil Pengujian (`RS-1..RS-10`)

| ID | Skenario | Hasil Aktual (AVX2 / ASan / Scalar) | Status |
|---|---|---|---|
| `RS-1` | `UniformRandom`: 0 duplikasi indeks across 500 batch | `dup_batches=0` | PASS |
| `RS-2` | Batch terlalu besar dibatasi ke eligible tanpa duplikat | Terverifikasi | PASS |
| `RS-3` | `SelectivePriority` menghasilkan 10 indeks unik | Terverifikasi | PASS |
| `RS-4` | `FifoRecency` memilih 6 item tertua secara berurutan & unik | Terverifikasi | PASS |
| `RS-5` | `RecentOnly` memilih 6 item terbaru secara unik | Terverifikasi | PASS |
| `RS-6` | `NoReplay` mengembalikan batch kosong | Terverifikasi | PASS |
| `RS-7` | `UniformRandom` mengecualikan `Unresolved` (2) dan `ResolvedRejected` (1) | `picked=7` | PASS |
| `RS-8` | `UniformRandom` deterministik bit-per-bit per seed | Terverifikasi | PASS |
| `RS-9` | Uji keseragaman chi-squared (`20 seeds × 200 draws`, `df=9`) | `chi2=10.23`, `exp=1600.00` (identik di AVX2, ASan, & Scalar) | PASS |
| `RS-10` | Bank kosong dan `batch_size == 0` ditangani bersih | Terverifikasi | PASS |

---

## Catatan Statistik & Batasan Jujur

- Nilai $\chi^2 = 10.23$ pada $\text{df}=9$ ($p \approx 0.33$) konsisten dengan distribusi seragam tanpa bias posisi; tidak ada duplikasi indeks pada seluruh 500 batch uji (`RS-1`).
- Uji keseragaman dilakukan pada bank statis berukuran 10 kandidat eligible (`df=9`); perubahan dinamis akibat eviksi pada aliran panjang tetap diuji secara terintegrasi di `CL-9` (`test_stage6_2_continual_learning`: `max_bank=128/128`, `max_bytes=145400`, `evicted=4872`).
- Pengaruh kualitas belajar tetap menunjukkan bahwa `FifoRecency` dan `SelectivePriority` bersaing dekat pada tugas overlapping (`CL-5`: `FifoRecency EWC=ON mean=0.4485`, `SelectivePriority EWC=ON mean=0.4571`, `NoReplay EWC=ON mean=0.5193`). Hal ini dilaporkan apa adanya tanpa melebih-lebihkan keunggulan `SelectivePriority`.
