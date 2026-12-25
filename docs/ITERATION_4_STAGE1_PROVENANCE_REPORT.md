# ITERATION 4 — STAGE 1: PROVENANCE & FINGERPRINT REPORT
**Perbaikan `F-09` (Konsistensi Provenance) dan `F-18` (Integritas Algoritma Fingerprint)**

- **Baseline Pre-Change:**
  - Dari `redqueen/`: `aecf5cfabb09a656 (58 files)`
  - Dari repo root `.`: `f71e36c88efbda1c (61 files)` (**berbeda karena CWD!**)
- **Final Post-Change:**
  - C++ dari `redqueen/`: **`3f8cf20869cbc42c (59 files)`**
  - C++ dari repo root `.`: **`3f8cf20869cbc42c (59 files)`** (**identik!**)
  - Python `scripts/run_full_audit.sh`: **`3f8cf20869cbc42c (59 files)`** (**bit-exact parity!**)

---

## 1. Perbaikan `F-18`: `ExperimentFingerprint::hash_source_tree()`

### Kelemahan Sebelumnya
- Bergantung pada `current_path()` relatif: menghasilkan hash dan jumlah file berbeda antara `cd redqueen && ./bin` vs `./redqueen/bin`.
- Tidak memiliki extension allowlist eksplisit atau pengecualian file sementara/log/backup/objek.
- Menggabungkan nama file dan isi tanpa length-prefix/delimiter aman, berpotensi collision batas antar-entri.

### Implementasi Baru (`redqueen/include/redqueen/core/fingerprint.hpp`)
1. **`find_project_root()`:** Mencari direktori akar yang berisi `Makefile` dan `include/redqueen` hingga 8 tingkat parent (mendukung pemanggilan dari `redqueen/` maupun dari root repo).
2. **Allowlist & Ignore Rules Eksplisit:**
   - Diizinkan: `Makefile` dan ekstensi `.hpp`, `.h`, `.cpp`, `.cc`, `.c`, `.sh`, `.py`, `.cmake` di dalam `include`, `src`, `experiments`, `tests`, `scripts`.
   - Diabaikan: direktori `.git`/hidden/`build`/`logs`, file diawali `.` atau diakhiri `~`, serta ekstensi `.o`, `.d`, `.tmp`, `.bak`, `.swp`, `.log`, `.json`, `.csv`.
3. **Canonical Relative Paths & Pengurutan Deterministik:** Menggunakan `relative(p, canon_base).generic_string()`, diurutkan dan dideduplikasi.
4. **Unambiguous Length-Prefixed Framing (FNV-1a-64):**
   `u64(count) || 0x00 || Σ [ u64(len(rel)) || 0x00 || rel || 0x00 || u64(len(bytes)) || 0x00 || bytes || 0xFF ]`.

### Bukti Pengujian (`test_stage1_reliability`)
- `F18_fingerprint_cwd_independent`: `from_redqueen=3f8cf20869cbc42c (59 files)` == `from_parent=3f8cf20869cbc42c (59 files)`.
- `F18_fingerprint_ignores_logs_and_backups`: `clean=458fac393407258a (2 files)` == `noisy=458fac393407258a (2 files)`.
- `F18_fingerprint_delimiter_prevents_boundary_collision`: `h1=e1c50417e1baafa8 (2 files)` != `h2=458fac393407258a (2 files)`.

---

## 2. Perbaikan `F-09`: Konsistensi Provenance Lintas Binary & Script

### Akar Masalah
- `red_queen_lab.cpp` sebelumnya satu-satunya eksperimen tanpa `ExperimentFingerprint::capture()` / JSON `fingerprint`.
- `redqueen/logs/audit_manifest.json` stale (`790cb9b488fc550e (50 files)`) dan `scripts/run_full_audit.sh` tidak menghitung `source_hash` live serta melewatkan beberapa target audit.
- Terdapat duplikasi folder log historis antara `/logs/` (root repo) dan `redqueen/logs/`.

### Solusi & Bukti Keseragaman Hash
Seluruh 6 laporan JSON di direktori kanonis `redqueen/logs/` telah dijalankan ulang dari binary yang dikompilasi dari source final yang sama (snapshot lama disimpan utuh di `redqueen/logs/pre_iter4_stage1/`):

| Laporan JSON (`redqueen/logs/`) | `source_hash` | `binary_hash` | `tracking_scope` |
|---|---|---|---|
| `red_queen_lab_report.json` | `3f8cf20869cbc42c (59 files)` | `25d9a1c79e9a6c15` | `memory_summary.tracking_scope` |
| `stage11_cognitive_report.json` | `3f8cf20869cbc42c (59 files)` | `7d7ef134dc4a2705` | `memory_summary.tracking_scope` |
| `invention_and_emergence_lab.json` | `3f8cf20869cbc42c (59 files)` | `c4eef1cb5d62bb61` | `summary.tracking_scope` |
| `open_ended_discovery_suite.json` | `3f8cf20869cbc42c (59 files)` | `7b3fe38eaa0e361b` | top-level `tracking_scope` |
| `reengineering_report.json` | `3f8cf20869cbc42c (59 files)` | `710ff254882df06b` | top-level `tracking_scope` |
| `open_ended_eval.json` | `3f8cf20869cbc42c (59 files)` | `b44f9d2086b5f18e` | *(belum ditambahkan; dicatat)* |

Verifikasi script:
- `python3 scripts/verify_lab_logs.py` → `[AUDIT PASS] ... source_hash=3f8cf20869cbc42c (59 files)` (`exit=0`)
- `python3 scripts/verify_lab_logs.py --stage11` → `[STAGE 11 AUDIT PASS] ... source_hash=3f8cf20869cbc42c (59 files)` (`exit=0`)
- `scripts/run_full_audit.sh` → mencakup `source_hash` Python yang identik bit-exact (`3f8cf20869cbc42c (59 files)`), `canonical_log_root: "redqueen/logs"`, dan target `stage1_reliability`, `diag_tests`, `iter2_audit`. (Script ini **tidak** dieksekusi penuh end-to-end dalam sesi ini untuk menghindari overwrite `audit_manifest.json` sebelum review dan karena `iter2_reliability_audit` tidak dijalankan ulang; hash Python-nya dieksekusi dan diverifikasi secara langsung.)

---

## 3. Audit Direktori Log: `redqueen/logs/` vs Root `/logs/`

| Direktori | Peran | Isi | Keputusan |
|---|---|---|---|
| `redqueen/logs/` | **Root log kanonis** untuk seluruh binary eksperimen, `verify_lab_logs.py`, dan `run_full_audit.sh` | 6 laporan JSON segar (`3f8cf20869cbc42c`) + CSV + backup `pre_iter4_stage1/` | Dipertahankan & didokumentasikan sebagai `canonical_log_root`. |
| `/logs/` (root repo) | Snapshot historis audit | Laporan lama stale + `iteration_3_audit_manifest.json` + `iteration_4_stage1_manifest.json` (baru) | **Tidak dihapus** sesuai aturan preservasi riwayat audit. |
| `redqueen/logs/audit_manifest.json` | Manifest lama dari `run_full_audit.sh` | Stale (`790cb9b488fc550e`, 50 files) — salinan tersedia di `pre_iter4_stage1/` | Tidak diperbarui otomatis karena `run_full_audit.sh` penuh belum dijalankan; manifest resmi Stage 1 ada di `/logs/iteration_4_stage1_manifest.json`. |
