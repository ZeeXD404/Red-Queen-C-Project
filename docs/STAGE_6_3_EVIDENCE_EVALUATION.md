# Stage 6.3 — Evaluasi Bukti, Korelasi & Anti-Duplikasi

- **Maturity Label**: `Implemented`, `Unit tested`, `Integration tested`, `Experimentally validated`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **Pengujian Terkait**: `HYP-1`, `HYP-2`, `HYP-8`, `CORR-1`, `DUP-1`, `ABL-2`, `ABL-5`

---

## Model Bukti (`HypothesisEvidence`)

Setiap bukti yang diterima membawa metadata asal dan dependensi:
- `evidence_id`, `step`, `source_id`, `dependency_group`
- `kind` (`EvidenceKind`: `Supporting`, `Contradicting`, `Neutral`, `Missing`, `Unreliable`, `Correlated`, `Independent`)
- `reliability`, `residual`, `log_likelihood_ratio`, `independent`, `is_duplicate_blocked`, `provenance`

---

## Mekanisme Anti-Inflasi Bukti

1. **Diskonto Korelasi per `dependency_group` (`CORR-1`, `ABL-5`)**:
   - Laporan yang berbagi `dependency_group` yang sama diberi bobot efektif menurun alih-alih dijumlahkan secara naif sebagai bukti independen.
   - Hasil terukur (`CORR-1`, 10 laporan berkorelasi):
     - Dengan diskonto aktif (`enable_correlation_discount = true`): **`effective_support_n = 1.2730`** (`1.27`)
     - Tanpa diskonto (`correlation_disc_off`): **`effective_support_n = 9.0000`** (`9.00`)
     - Identik bit-per-bit pada AVX2, ASan, dan Scalar.
2. **Pemblokiran Bukti Duplikat (`DUP-1`)**:
   - Pengiriman bukti yang identik dicegah agar tidak dihitung dua kali (`is_duplicate_blocked = true`, `total_duplicates_blocked_` bertambah).
   - Hasil terukur (`DUP-1`): **`blocked = 1`**.
3. **Evaluasi Bukti & Log-Likelihood (`HYP-1`, `ABL-2`)**:
   - `HYP-1`: Pesaing ganda diselesaikan berdasarkan bukti empiris dengan pemenang `winner = 3`, `conf = 0.962430`.
   - `ABL-2` (`evidence_eval_off`): `clean_acc` turun dari `1.0000` ke `0.9000`, `brier` memburuk dari `0.4286` ke `0.5922`, `rejected_on_falsify` turun dari `3` ke `0`.
4. **Rantai Relasional Multi-Hop dengan Cycle Guard (`HYP-8`)**:
   - Query 3-hop diselesaikan dengan **`hops = 3`**, **`chain_conf = 0.612000`**, sementara siklus melingkar dihentikan aman oleh `cycle_guarded`.

---

## Batasan Jujur

- Pelabelan `dependency_group` saat ini bergantung pada metadata yang diberikan caller/subsistem (`"obs"`, `"memory"`, `"env"`, dsb.); deteksi korelasi statistik laten antar sumber yang *mengklaim* independen belum diimplementasikan.
- `effective_support_n` pada `CORR-1` (`1.2730`) adalah hasil fungsi peluruhan terkontrol pada 10 laporan dalam 1 grup; kalibrasi eksponen peluruhan terhadap model statistik korelasi empiris tertentu masih berstatus `Partially validated`.
