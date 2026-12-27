# Stage 6.2.1 — Audit Integritas Resolusi Konflik

- **Status Sub-fase**: PASS (`CR-1..CR-10`: **10/10**)
- **Maturity Label**: `Implemented`, `Unit tested`, `Integration tested`, `Experimentally validated`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **Diverifikasi dengan**: AVX2 (`-O2 -ffp-contract=off`), ASan+UBSan+LSan, Scalar (`-mno-avx2`)

---

## Akar Masalah Sebelumnya

Pada implementasi Stage 6.2 awal:
1. `mark_conflict_resolved()` dapat menandai semua pengalaman dengan kemiripan kosinus observasi tinggi (`cosine_tol`) sebagai *resolved*, tanpa keterikatan identitas versi dengan `DenseAssociativeMemory`.
2. `selected_version` di DAM dan status konflik di `ConsolidationBank` tidak terhubung oleh ID eksplisit. Akibatnya, versi yang kalah/ditolak dapat kembali masuk ke batch replay atau dua key DAM yang mirip (`cos > 0.9999`) ikut terselesaikan secara keliru.

---

## Perubahan Arsitektural

### `DenseAssociativeMemory` (`associative_memory.{hpp,cpp}`)
- Menambahkan field eksplisit pada `DamVersionEntry`: `rejected`, `conflict_group_id`, `resolution_note`.
- Menambahkan `current_version` pada `DamRetrievalResult` serta metode `current_version(record_id)`.
- Memperbarui `recall_detailed()` dan `resolve_conflict()` agar versi yang dipilih dan ditolak tercatat eksplisit beserta `resolution_note`.

### `ConsolidationBank` (`continual_learning.{hpp,cpp}`)
- Menambahkan `ConflictStatus` (`None`, `Unresolved`, `ResolvedSelected`, `ResolvedRejected`).
- Menambahkan tautan identitas lintas subsistem pada `ExperienceRecord`:
  - `dam_record_id`
  - `dam_version_id`
  - `conflict_group_id`
  - `selected_version_id`
  - `rejected_version_id`
  - `conflict_status`
  - `resolution_reason`
  - `provenance_history`
- Menambahkan API resolusi eksplisit berbasis identitas (tidak pernah memakai kemiripan kosinus untuk menyapu konflik):
  - `resolve_conflict_by_version(dam_record_id, selected_version_id, reason, conflict_group_id)`
  - `resolve_conflict_by_group(conflict_group_id, selected_experience_id, reason)`
  - `conflict_history_for_dam(dam_record_id)`
  - `conflict_history_for_group(conflict_group_id)`
- Mempertahankan `mark_conflict_resolved()` sebagai *safe legacy compatibility wrapper* yang memilih tepat satu pemenang per grup konflik, menandai pesaing sebagai `ResolvedRejected`, dan bersifat idempoten.
- `is_excluded_from_replay()` mengecualikan baik `Unresolved` maupun `ResolvedRejected` pada seluruh mode replay (`SelectivePriority`, `UniformRandom`, `FifoRecency`, `RecentOnly`, `NoReplay`).

### `RedQueenAgent` (`red_queen_agent.cpp`)
- `cognitive_step()` dan `deliberate_step()` mengisi `ExperienceType`, `dam_record_id`, `dam_version_id`, dan `conflict_status`.
- `resolve_dam_conflict()` memanggil `cl_bank_.resolve_conflict_by_version()` alih-alih pencocokan kosinus.

---

## Hasil Pengujian (`CR-1..CR-10`)

| ID | Skenario | Hasil Aktual (AVX2 / ASan / Scalar) | Status |
|---|---|---|---|
| `CR-1` | Target bersaing dikelompokkan & dikecualikan sebelum resolusi | `gid=1` | PASS |
| `CR-2` | Konflik 3 versi memilih tepat 1 dan menolak 2 | `sel=1, rej=2` | PASS |
| `CR-3` | Versi ditolak dikecualikan pada seluruh 4 mode replay | Terverifikasi | PASS |
| `CR-4` | Wrapper legacy `mark_conflict_resolved` memilih 1 pemenang & idempoten | `sel=1, rej=1` | PASS |
| `CR-5` | `resolve_conflict_by_group` memilih anggota tepat & menolak peers | Terverifikasi | PASS |
| `CR-6` | Dua key DAM berbeda dengan `cos > 0.9999` tetap terisolasi | Terverifikasi | PASS |
| `CR-7` | End-to-end DAM + `ConsolidationBank` memperbarui selected & rejected | Terverifikasi | PASS |
| `CR-8` | `provenance_history` & `resolution_reason` dipertahankan di kedua versi | Terverifikasi | PASS |
| `CR-9` | Resolusi ulang membalik `selected`/`rejected` secara konsisten | Terverifikasi | PASS |
| `CR-10` | Resolusi ke versi fiktif membiarkan konflik tetap `Unresolved` | Terverifikasi | PASS |

---

## Batasan Jujur

- Penanganan konflik pada `ConsolidationBank` mengasumsikan caller/kebijakan bukti menyediakan `selected_version_id` atau `selected_experience_id` yang sah. Jika `resolve_conflict_by_version` dipanggil dengan ID yang tidak ada, sistem menolak secara aman (`CR-10`) dan tidak pernah memilih otomatis.
- Kemampuan resolusi konflik ini berstatus **Experimentally validated** dalam lingkup uji deterministik lokal (`test_stage6_2_integrity_repair` + `test_stage6_2_continual_learning`), belum diuji pada aliran data multi-agen eksternal.
