# Stage 6.3 — Laporan Regresi Penuh, Sanitizer & Paritas Scalar

- **Tanggal Verifikasi (UTC)**: `2026-12-27`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **README.md SHA-256**: `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (tidak diubah)
- **Compiler Flags (Normal)**: `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`

---

## 1. Suite Regresi Normal (AVX2)

| Suite / Eksperimen | Hasil | Catatan Utama |
|---|---|---|
| `test_stage1_math` | PASS | Paritas SIMD/scalar `2.13163e-14`, RK4 err `3.09129e-11`, `live_bytes=0` |
| `test_stage2_contracts` | PASS | Kontrak antarmuka utuh |
| `test_stage3_neural` | PASS | `live_bytes=0` |
| `exp_stage3_lab` | PASS | ALIF `100%` (MSE=`0.0214988`) vs LIF `68.3333%`, `live_bytes=0` |
| `test_stage4_memory` | PASS | DAM p=8 `100%` vs Hopfield p=2 `2.5%`, CLS replay `2.47544e-06` vs NoReplay `0.0292132` |
| `test_stage5_reasoning` | PASS | VSA `Peso` sim=`0.701213`, BIC deg=2 MSE=`3.14412e-05`, PBWM `100%` |
| `test_stage6_simulation` | PASS | CEM `-6.17796` (dist=`0.0857307`) vs Random `-21.0462` |
| `test_stage8_integration` | PASS | Regime1 Frozen `0.227611` -> Adaptive `0.00306677`, `avg_step_ms=0.186406`, `VmRSS=9536 KB` |
| `test_v2_adaptive` | PASS | `live_bytes=0` |
| `test_diagnostics` | **26/26 PASS** | Paritas bit-exact lintas seluruh level diag |
| `test_stage2_3_regressions` | **6/6 PASS** | `F-01` `0.149096 -> 0.0428363`, `F-02` `1.41798e-07`, `F-12` events=`41` |
| `test_stage1_reliability` | **61/61 PASS** | Seluruh guard numerik, overflow, dan fingerprint lolos |
| `test_stage6_1_active_memory` | **30/30 PASS** | C4 `rel_delta=2.483292`, C5 `delta=1.508451`, C2 `prec=rec=1.0`, C6 `1.617131` vs `3.579127` |
| `test_stage6_1_hardening` | **24/24 PASS** | `LRS-3` `aligned_delta_5k_10k=126720`, `LRS-4` `64:64:874:3214:580:6.36748` |
| `test_stage6_2_continual_learning` | **16/16 PASS** | `CL-9` `max_bank=128/128`, `max_bytes=145400`, `evicted=4872`; `CL-10` `5/5` event `cl.*` |
| `test_stage6_2_integrity_repair` | **40/40 PASS** | `CR-1..10`, `EI-1..10`, `RS-1..10`, `BA-1..10` |
| `test_stage6_3_reasoning` | **18/18 PASS** | `HYP-1..10`, `CORR-1`, `DUP-1`, `DIAG-1`, `ABL-1..5` |
| `red_queen_lab` (Stage 7) | **10/10 PASS** | `verify_lab_logs.py` **AUDIT PASS**, `7870.30 ms`, `exact_repro=True`, `live_bytes=0` |
| `generalization_suite_12cat` | **12/12 PASS** | 120 seed runs, `verify_lab_logs.py --gen12` **AUDIT PASS**, `ExactBitIdentical=true` |
| `iter2_reliability_audit` | PASS | `top1_hits=10/10`, `all_fin=1`, `rss_kb=[15072,15072,15072]`, `live_bytes=0` |
| `reengineering_lab` (quick) | **6/7 PASS** | **1 pra-eksisting PARTIAL** (rincian di Bagian 4) |
| `stage11_cognitive_audit` | **6/8 PASS** | **2 pra-eksisting FAIL** (rincian di Bagian 4) |

---

## 2. Verifikasi Sanitizer (`ASan + UBSan + LSan`, `detect_leaks=1`)

Seluruh 7 binary `_san` dikompilasi bersih (`make -C redqueen -j3 sanitize-build`, exit `0`) dan **dieksekusi satu per satu dengan exit `0`**, nol memory leak, nol out-of-bounds, nol undefined behavior:

| Binary | Hasil |
|---|---|
| `test_stage1_reliability_san` | **61/61 PASS** |
| `test_stage6_1_active_memory_san` | **30/30 PASS** |
| `test_stage6_1_hardening_san` | **24/24 PASS** (`stage6_1_hardening_results.json` dipulihkan dari backup historis setelah selesai) |
| `test_stage6_2_continual_learning_san` | **16/16 PASS** |
| `test_stage6_2_integrity_repair_san` | **40/40 PASS** |
| `test_stage6_3_reasoning_san` | **18/18 PASS** |
| `test_v2_adaptive_san` | **PASS** (`tracked_aligned_live_bytes=0`) |

---

## 3. Verifikasi Paritas Scalar (`-mno-avx2`)

Dikompilasi dan dijalankan di direktori sementara `redqueen/build_scalar` (dihapus setelah selesai) dengan `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2 -Iinclude`:
- `test_stage6_2_integrity_repair`: **40/40 PASS** — angka kunci identik dengan AVX2 (`RS-9 chi2=10.23`, `exp=1600.00`, `BA-3 est=2753984`, `BA-4 est=320727`, `BA-6 aligned_d=127360, uord_d=156640`, `BA-8 aligned=3277888, uord=4054768`).
- `test_stage6_3_reasoning`: **18/18 PASS** — seluruh hasil `HYP-1..10`, `CORR-1` (`1.27` vs `9.00`), `DUP-1`, `DIAG-1`, dan matriks ablasi 10 arah identik dengan AVX2.

---

## 4. Kegagalan Pra-Eksisting yang Dipertahankan Secara Jujur (`Failed` / `PARTIAL`)

Threshold benchmark lama **tidak** diturunkan dan eksperimen yang gagal **tidak** disembunyikan:

1. **`reengineering_lab` (quick): 6/7 PASS** (`redqueen/logs/reengineering_report.json`, `ExactBitIdentical=true`, `live_bytes=0`):
   - `exp_a_strategy_emergence` (`status: "PARTIAL"`, `structural_passed: true`, `functional_passed: false`): `v2_util = 0.699363` vs `no_disc_abl = 0.745624` vs `untrained_base = 0.299890` (`legacy_L2_dist = 1.089711`). Artinya mekanisme sintesis strategi bekerja secara struktural dan mengalahkan baseline tak terlatih, namun **belum mengalahkan** ablasi `no_disc_abl`.
2. **`stage11_cognitive_audit`: 6/8 PASS** (`redqueen/logs/stage11_cognitive_report.json`, `exact_bit_identical_rerun: true`, `live_bytes=0`):
   - `exp_11_5_metacognition` (`passed: false`): `meta_util = 0.481287 < fast_util = 0.599734` (multi-seed `0.607739 < 0.640879`, meskipun tetap di atas `rand_util = 0.411867` dan `heavy_util = 0.184317`).
   - `exp_11_6_spiking_integration` (`passed: false`): `spiking_acc = 1.0 == no_spike_abl_acc = 1.0` sehingga keunggulan akurasi diskret tidak terlihat (meskipun `full_mse = 0.022238 < abl_mse = 0.170598`, multi-seed `0.0217627 < 0.621111`).

Kedua artefak JSON (`reengineering_report.json` dan `stage11_cognitive_report.json`) serta artefak `stage6_2_repair_memory_audit.json` dan `stage6_3_reasoning_results.json` telah diverifikasi memiliki `"asan": false` dan `"source_hash": "b6c93cef4924d2e7 (70 files)"`.
