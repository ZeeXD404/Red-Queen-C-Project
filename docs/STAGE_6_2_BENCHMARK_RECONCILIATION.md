# Stage 6.2.4 — Rekonsiliasi Benchmark & Audit Memori

- **Status Sub-fase**: PASS (`BA-1..BA-10`: **10/10**)
- **Maturity Label**: `Experimentally validated`
- **Source Fingerprint Baru**: `b6c93cef4924d2e7 (70 files)`
- **Binary Hash (`stage6_2_repair_memory_audit`)**: `1b3b273aebf17ebf`
- **Artefak**:
  - Backup historis (tidak diubah): `redqueen/logs/stage6_1_hardening_results.historical_stage6_2.json`
  - Snapshot historis aktif (identik byte-per-byte dengan backup): `redqueen/logs/stage6_1_hardening_results.json`
  - Pengukuran baru ter-fingerprint: `redqueen/logs/stage6_2_repair_memory_audit.json`

---

## Temuan Rekonsiliasi

1. Laporan pra-Stage-6.2 (`docs/STAGE_6_1_MEMORY_CAPACITY_AUDIT.md`) mencatat angka sebelum penambahan `ConsolidationBank` dan lazy EWC buffers (`10k` seed `1001`: `AlignedBuffer = 3,479,232`, `uordblks_end = 3,905,120`, `vmrss_kb_end = 13,192 KB`).
2. File `redqueen/logs/stage6_1_hardening_results.json` pada era Stage 6.2 sempat tertimpa oleh test runner dengan placeholder `"source_hash": "hardened_stage6_1"`, dan menunjukkan angka `uordblks_10k = 4,368,848`, `aligned_10k = 3,703,360`, `vmrss_kb_end = 15,336 KB`.
3. Perbedaan tersebut **bukan** pemalsuan maupun regresi tak terjelaskan, melainkan konsekuensi langsung dari:
   - Penambahan `ConsolidationBank` + lazy EWC buffers di Stage 6.2,
   - Perbedaan placeholder fingerprint pada JSON era Stage 6.2.
4. Sebagai tindakan korektif, snapshot era Stage 6.2 diarsipkan di `stage6_1_hardening_results.historical_stage6_2.json` dan pengukuran ulang yang memisahkan **kapasitas logis**, **estimasi byte struktur**, **`AlignedBuffer` tracked**, **glibc `mallinfo2` (`uordblks`/`fordblks`)**, dan **OS `VmRSS`** ditulis ke `stage6_2_repair_memory_audit.json`.

---

## Pengukuran Memori Terpisah (`redqueen/logs/stage6_2_repair_memory_audit.json`, Seed `1001`)

| Horizon | Kapasitas Logis (`VSA / DAM / CL`) | Estimasi Byte (`VSA / CL`) | `AlignedBuffer` (Q1 / Mid / Q3 / End) | `mallinfo2 uordblks` (Q1 / Mid / Q3 / End) | `fordblks` End | `VmRSS` (Mid / End) | `vsa_kb_norm` |
|---|---|---|---|---|---|---|---|
| `1,000` | `64 / 64 / 384` | `2,572,704 / 314,760` | `3,961,344 / 3,467,200 / 2,995,008 / 3,046,144` | `4,388,528 / 3,795,424 / 3,340,672 / 3,402,848` | `3,642,272` | `14,480 / 14,400 KB` | `6.505804135` |
| `5,000` | `64 / 64 / 384` | `2,638,624 / 317,608` | `3,049,088 / 3,093,888 / 3,122,560 / 3,150,528` | `3,659,248 / 3,743,024 / 3,839,136 / 3,898,128` | `3,319,024` | `14,328 / 14,328 KB` | `6.495944056` |
| `10,000` | `64 / 64 / 384` | `2,753,984 / 320,727` | `3,093,888 / 3,151,168 / 3,228,608 / 3,277,888` | `3,747,680 / 3,901,776 / 3,998,864 / 4,054,768` | `3,326,224` | `14,488 / 14,488 KB` | `6.541685137` |

- Pertumbuhan `5,000 -> 10,000`:
  - `aligned_bytes`: `+127,360` bytes (`< 512 KiB` ceiling)
  - `uordblks_bytes`: `+156,640` bytes (`< 512 KiB` ceiling)
- `all_finite = true` pada ketiga horizon.

---

## Perbandingan Lintas Sumber

| Metrik (`10k`, Seed `1001`) | Dok Pra-Stage-6.2 | Backup Historis (`hardened_stage6_1`) | Audit Baru (`b6c93cef4924d2e7`) |
|---|---:|---:|---:|
| `vsa_facts` / `dam_patterns` | `64 / 64` | `64 / 64` | `64 / 64` |
| `dam_versions` | `874` | `874` | `874` |
| `AlignedBuffer` end | `3,479,232` | `3,703,360` | `3,277,888` |
| `mallinfo2 uordblks` end | `3,905,120` | `4,368,848` | `4,054,768` |
| `aligned_delta_5k_10k` | `+131,200` | `+126,272` | `+127,360` |
| `uordblks_delta_5k_10k` | `+162,416` | `+145,632` | `+156,640` |
| `VmRSS` end | `13,192 KB` | `15,336 KB` | `14,488 KB` |

*(Catatan: di bawah ASan, `mallinfo2()` mengembalikan `0` dan `VmRSS` membengkak ke `773,844 KB` akibat shadow memory ASan — hanya pengukuran non-ASan di atas yang dipakai untuk angka kapasitas produksi.)*

---

## Hasil Pengujian (`BA-1..BA-10`)

Seluruh `BA-1..BA-10` lulus (`10/10`) pada AVX2, ASan+UBSan+LSan, dan Scalar (`-mno-avx2`). File `redqueen/logs/stage6_1_hardening_results.json` telah diverifikasi identik byte-per-byte (`cmp`) dengan `stage6_1_hardening_results.historical_stage6_2.json`.
