# DEPENDENSI & LINGKUNGAN KOMPILASI — PROYEK RED QUEEN

## 1. Inti Kognitif (C++20 Native — Nol Dependensi Eksternal)
- **Kompiler Terverifikasi**: `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`
- **Standar Bahasa**: C++20 (`-std=c++20`)
- **Flag Optimasi & Keamanan**: `-O2 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`
- **Build System**: `GNU Make` (`/redqueen/Makefile`)
- **Pustaka Pihak Ketiga C++**: **Tidak ada (0 dependensi eksternal)**. Seluruh aljabar linear SIMD (`AVX2`/`FMA`), parser AST matematika, RNG deterministik (`SplitMix64` + `xoshiro256**`), jaringan saraf, memori asosiatif, serta dunia laten RSSM diimplementasikan dari nol di atas STL C++20 dan intrinsik `<immintrin.h>`.

## 2. Alat Bantu Verifikasi Eksternal
- **Python**: `Python 3.11.2` (hanya pustaka standar: `csv`, `json`, `math`, `pathlib`, `sys`).
- **Peran**: Digunakan secara eksklusif oleh `/redqueen/scripts/verify_lab_logs.py` untuk mengaudit integritas skema, keterbatasan numerik (`isfinite`), reproduksibilitas, dan kebocoran memori (`tracked_live_bytes == 0`) pada log keluaran C++. Python tidak terlibat dalam proses kognitif maupun komputasi model.

## 3. Lingkungan Perangkat Keras Referensi
- **CPU**: `x86_64` (2 vCPU dengan dukungan `avx2`, `fma`, `avx512f`, `avx512_vnni`).
- **Memori**: 4.0 GiB RAM (0 swap); anggaran kognitif sistem ditetapkan `max_ram_bytes = 128 MiB`, sementara jejak memori aktual seluruh laboratorium hanya `~7.27 MiB` OS `VmRSS` (`311.1 KB` peak alokasi tensor terlacak).
