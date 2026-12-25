# ITERATION 4 — STAGE 1: MEMORY ACCOUNTING REPORT
**Perbaikan `F-08` (Klarifikasi Ruang Lingkup `MemoryTracker`) & Verifikasi LeakSanitizer**

- **Fingerprint Final:** `3f8cf20869cbc42c (59 files)`
- **Cakupan `MemoryTracker` yang Jujur:** `aligned_buffer_only_excludes_stl_heap` (`excludes_stl_heap = true`)

---

## 1. Masalah (`F-08`)

`core::MemoryTracker` hanya diinstrumentasi di dalam `AlignedBuffer` (alokasi aligned SIMD). Alokasi heap STL biasa seperti `std::vector`, `std::string`, `std::unordered_map`, atau `new` langsung **tidak** tercatat. Sebelumnya, berbagai pesan test, output eksperimen, dan `verify_lab_logs.py` mencetak `"Memory leak detected"` atau `"live_bytes=0"` seolah-olah membuktikan bebas kebocoran heap total.

Bukti eksplisit di `test_stage1_reliability.cpp`:
- `F08_std_vector_not_auto_tracked :: delta=0` (**terbukti** alokasi `std::vector` tidak tercatat di `MemoryTracker`).
- `F08_aligned_buffer_is_tracked :: delta=8192` (**terbukti** alokasi `AlignedBuffer` 1024 `double` tercatat persis).
- `F08_aligned_buffer_freed_cleanly` (**terbukti** kembali ke baseline saat destruksi).

---

## 2. Keputusan Desain & Perubahan Minimal

Alih-alih mengganti global `operator new` / `operator delete` (yang berisiko mengubah perilaku runtime, overhead, dan interaksi dengan ASan/LSan), Stage 1 memilih **pelaporan ruang lingkup yang presisi dan jujur**:

1. **`redqueen/include/redqueen/core/memory_arena.hpp`:**
   - Mempertahankan nama field `tracked_live_bytes` dan `tracked_peak_bytes` untuk kompatibilitas mundur.
   - Menambahkan konstanta/metadata `excludes_stl_heap = true` dan helper `MemoryTracker::tracking_scope()` yang mengembalikan `"aligned_buffer_only_excludes_stl_heap"`.
2. **Test Suite (8 file):** Memperbarui pesan assertion & stdout di `test_stage1_math`, `test_stage3_neural`, `test_stage4_memory`, `test_stage5_reasoning`, `test_stage6_simulation`, `test_stage8_integration`, `test_v2_adaptive`, dan `test_diagnostics` agar secara eksplisit menyatakan `tracked_aligned_live_bytes=0 (aligned_buffer_only_excludes_stl_heap)`.
3. **Eksperimen & Validator:**
   - Menambahkan `tracking_scope` dan `excludes_stl_heap: true` pada `red_queen_lab_report.json` (`memory_summary`), `stage11_cognitive_report.json` (`memory_summary`), `invention_and_emergence_lab.json` (`summary`), `open_ended_discovery_suite.json` (top-level), dan `reengineering_report.json` (top-level).
   - Memperbarui `scripts/verify_lab_logs.py` agar mencetak `tracked_aligned_live_bytes=0 (excludes STL heap)`.

**Catatan Residual Minor:** `redqueen/experiments/open_ended_eval.cpp` tidak dimodifikasi pada Stage 1 sehingga `redqueen/logs/open_ended_eval.json` masih hanya memuat `tracked_live_bytes` tanpa field `tracking_scope` (tercatat sebagai batasan minor).

---

## 3. Verifikasi Total Heap Leak via LeakSanitizer (LSan)

Untuk benar-benar memeriksa kebocoran heap **termasuk seluruh alokasi STL**, 5 binary test dikompilasi dan dijalankan dengan AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer aktif:

```
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
Flags: -std=c++20 -O1 -g -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -fsanitize=address,undefined -fno-omit-frame-pointer
```

| Target | `detect_leaks` | Exit Code | Temuan ASan/UBSan/LSan |
|---|---:|---:|---|
| `test_stage1_math` | `1` | `0` | 0 error, 0 leak (`PeakTracked=2056 KB`, `OS_VmRSS=96340 KB`) |
| `test_stage1_reliability` | `1` | `0` | 0 error, 0 leak (`pass=55 fail=0`) |
| `test_stage4_memory` | `1` | `0` | 0 error, 0 leak |
| `test_stage8_integration` | `1` | `0` | 0 error, 0 leak (`VmRSS_KB=275676`) |
| `test_v2_adaptive` | `1` | `0` | 0 error, 0 leak |

**Catatan Penting:** Target `make sanitize` di `Makefile` masih mempertahankan `ASAN_OPTIONS=detect_leaks=0` sebagai default historis. Bukti bebas kebocoran STL di atas berasal dari eksekusi eksplisit terpisah dengan `detect_leaks=1` (exit `0`). Target eksperimen berat (`red_queen_lab`, `stage11_cognitive_audit`, `reengineering_lab`, `invention_and_emergence_lab`, `open_ended_discovery_suite`, `iter2_reliability_audit`) belum dijalankan dengan LSan aktif dalam Stage 1 ini.
