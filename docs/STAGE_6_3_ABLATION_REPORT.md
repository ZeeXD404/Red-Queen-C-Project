# Stage 6.3 — Laporan Ablasi Kausal (10-Way Matrix)

- **Tanggal Verifikasi (UTC)**: `2026-12-27`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **Sumber Data**: `redqueen/logs/stage6_3_reasoning_results.json`
- **Maturity Label**: `Experimentally validated` (komponen yang diuji `ABL-1..ABL-5`); `Partially validated` (kontribusi `null_model_off` & `revision_off` pada suite singkat ini)

---

## Matriks Ablasi 10 Konfigurasi (Identik pada AVX2, ASan & Scalar)

| Konfigurasi | `clean_acc` | `noise_abs` | `ood_abs` | `ambig_abs` | `false_conf` | `brier` | `corr_eff_support` | `rejected_on_falsify` | `generated` | `mem_hint_hyps` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_integration` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4286` | `1.2730` | `3` | `3` | `1` |
| `hyp_gen_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.3333` | `0.0000` | `0` | `0` | `0` |
| `evidence_eval_off` | `0.9000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.5922` | `0.0000` | `0` | `3` | `1` |
| `conflict_handling_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4401` | `1.2730` | `0` | `3` | `1` |
| `abstention_off` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.3333` | `0.4286` | `1.2730` | `3` | `3` | `1` |
| `memory_retrieval_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4286` | `1.2730` | `3` | `3` | `0` |
| `correlation_disc_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.3908` | `9.0000` | `3` | `3` | `1` |
| `null_model_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4222` | `1.2730` | `3` | `3` | `1` |
| `revision_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4286` | `1.2730` | `3` | `3` | `1` |
| `gen_on_no_mem_no_null` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4222` | `1.2730` | `3` | `3` | `0` |

---

## Interpretasi Kausal Jujur

1. **Dampak kausal kuat & langsung terbukti (`ABL-1..ABL-5`)**:
   - `hyp_gen_off`: menghilangkan generasi dinamis (`generated: 3 -> 0`), `mem_hint_hyps: 1 -> 0`, `rejected_on_falsify: 3 -> 0`.
   - `evidence_eval_off`: menurunkan `clean_acc` (`1.00 -> 0.90`), memperburuk `brier` (`0.4286 -> 0.5922`), mematikan penolakan falsifikasi (`3 -> 0`).
   - `conflict_handling_off`: mematikan penolakan falsifikasi (`3 -> 0`) dan menaikkan `brier` (`0.4286 -> 0.4401`).
   - `abstention_off`: menjatuhkan seluruh abstention (`noise_abs`, `ood_abs`, `ambig_abs` dari `1.00 -> 0.00`) dan menaikkan `false_confidence_rate` (`0.00 -> 0.3333`).
   - `memory_retrieval_off`: menghilangkan pembentukan hipotesis berbasis memori (`mem_hint_hyps: 1 -> 0`).
   - `correlation_disc_off`: menyebabkan inflasi bukti drastis (`corr_eff_support: 1.2730 -> 9.0000`).
2. **Dampak kecil/netral pada suite ablasi singkat (dilaporkan jujur)**:
   - `null_model_off` dan `revision_off` masih mempertahankan `clean_acc = 1.00` dan `noise_abs = 1.00` pada set ablasi ini karena pemicu OOD, ambiguitas, dan `min_effective_evidence` tetap bekerja. Efek fungsional `revision` dan `null_model` tetap diuji langsung di `HYP-6` (`hist=3, rev=1`) dan `HYP-4` (`abstained=8/8`), namun pemisahan kontribusi marginalnya pada benchmark stres lebih besar masih berstatus **`Partially validated`**.
   - `brier` pada `full_integration` (`0.4286`) lebih tinggi dari `hyp_gen_off` (`0.3333`) dan `correlation_disc_off` (`0.3908`) karena posterior hipotesis saat OOD belum ditekan ke distribusi uninformative dalam perhitungan Brier; hal ini dicatat sebagai area peningkatan kalibrasi yang jujur.
