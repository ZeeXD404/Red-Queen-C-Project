# Stage 6.3 — Hasil Benchmark Penalaran Multi-Hipotesis

- **Tanggal Verifikasi (UTC)**: `2026-12-27`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **Binary Hash (`stage6_3_reasoning`, AVX2)**: `198e58b79999ac1e`
- **Artefak JSON**: `redqueen/logs/stage6_3_reasoning_results.json` (`"asan": false`)
- **Seeds**: `[63001, 6363]`
- **Hasil Keseluruhan**: **18/18 PASS** pada AVX2, ASan+UBSan+LSan, dan Scalar (`-mno-avx2`)
- **Maturity Label**: `Unit tested`, `Integration tested`, `Experimentally validated`

---

## Tabel Hasil Lengkap (`test_stage6_3_reasoning`)

| ID | Kemampuan yang Diuji | Hasil Terukur (Identik AVX2 / ASan / Scalar) | Status |
|---|---|---|---|
| `HYP-1` | Resolusi beberapa penjelasan bersaing dengan bukti empiris | `winner=3, conf=0.962430` | PASS |
| `HYP-2` | Bukti kontradiktif memblokir konfirmasi buta & menandai konflik | `dec=InsufficientEvidence` | PASS |
| `HYP-3` | Hipotesis berlawanan berimbang memicu abstention | `margin=0.480900, dec=NoiseSuspected` | PASS |
| `HYP-4` | Aliran noise murni memicu abstention via model null | `abstained=8/8` | PASS |
| `HYP-5` | Kondisi 0/1 sampel menghasilkan abstention `InsufficientEvidence` | Terverifikasi | PASS |
| `HYP-6` | Bukti kontradiktif melahirkan revisi baru & menyimpan riwayat | `hist=3, rev=1` | PASS |
| `HYP-7` | Hukum bergantung konteks & pengecualian terpisah bersih | `ha=2, hb=3` | PASS |
| `HYP-8` | Rantai relasional 3-hop & penghentian siklus melingkar | `hops=3, chain_conf=0.612000` | PASS |
| `HYP-9` | Deteksi observasi OOD lintas 5 seed | `hits=5/5` | PASS |
| `HYP-10` | Self-falsification menolak hipotesis yang berulang kali dibantah | Terverifikasi | PASS |
| `CORR-1` | 10 laporan berkorelasi didiskonto vs penjumlahan naif | `discounted=1.27, undiscounted=9.00` | PASS |
| `DUP-1` | Pengiriman bukti identik diblokir dari double-counting | `blocked=1` | PASS |
| `DIAG-1` | Paritas bit-exact `OFF == TRACE` & seluruh 10 event Stage 6.3 | `events=10/10` | PASS |
| `ABL-1` | Mematikan generasi hipotesis meniadakan hipotesis dinamis | `generated=0` | PASS |
| `ABL-2` | Mematikan evaluasi bukti meniadakan falsifikasi/penolakan | `rejected_on_falsify=0` | PASS |
| `ABL-3` | Mematikan abstention menjatuhkan abstention OOD/noise ke 0% | `noise_abs=0.00, ood_abs=0.00` | PASS |
| `ABL-4` | Mematikan retrieval memori menghapus hipotesis *memory-hint* | `mem_hint_hyps=0` | PASS |
| `ABL-5` | Mematikan diskonto korelasi menyebabkan inflasi bukti | `corr_eff_support=9.00` | PASS |

---

## Catatan Paritas & Reproduksibilitas

- Seluruh metrik `HYP-1..10`, `CORR-1`, `DUP-1`, `DIAG-1`, dan `ABL-1..5` identik antara build AVX2 (`-mavx2`), Sanitizer (`-fsanitize=address,undefined`, `detect_leaks=1`), dan Scalar (`-mno-avx2`).
- Tidak ada kebocoran memori maupun *undefined behavior*.
- Batasan jujur terkait skor Brier pada `full_integration` (`0.4286`) dan klasifikasi `NoiseSuspected` pada `HYP-3` dijelaskan lengkap pada `docs/STAGE_6_3_UNCERTAINTY_AND_ABSTENTION.md`.
