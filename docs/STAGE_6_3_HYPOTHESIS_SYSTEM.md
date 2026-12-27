# Stage 6.3 — Sistem Hipotesis & Siklus Hidup Revisi

- **Maturity Label**: `Implemented`, `Unit tested`, `Integration tested`, `Experimentally validated`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **File Sumber**: `hypothesis_engine.{hpp,cpp}`

---

## Struktur Data Inti (`HypothesisEntry`)

Setiap hipotesis direpresentasikan sebagai struktur eksplisit dengan riwayat revisi dan batas kapasitas (`max_hypotheses = 16`, `max_evidence_per_hypothesis = 48`, `max_revision_history = 24`):

- **Identitas & silsilah**: `id`, `parent_id`, `created_step`, `last_updated_step`, `origin`, `provenance`, `is_null_model`.
- **Status (`HypothesisStatus`)**: `Candidate`, `Supported`, `WeaklySupported`, `Contradicted`, `Ambiguous`, `Rejected`, `Unresolved`, `ConfirmedWithinObservedScope`.
- **Ruang lingkup konteks**: `representation`, `context_centroid`, `context_m2` (Welford), `scope_samples`, `context_radius`, `exception_contexts`.
- **Model prediktif belajar-online**: `weights` (`target_dim * (obs_dim + 1)`), `residual_var_ema`, `cumulative_log_lik`, `recent_mse_ema` — **bukan** formula hardcoded.
- **Kepercayaan & bukti**: `prior`, `confidence`, `epistemic_uncertainty`, `effective_support_n`, `effective_contradict_n`, `contradiction_ratio`, `independent_sources`, `consecutive_contradictions`, `conflict_detected`.
- **Jejak audit**: `evidence_log` (`HypothesisEvidence`) dan `revision_history` (`HypothesisRevisionRecord` dengan `RevisionAction`: `Created`, `ConfidenceUpdated`, `Revised`, `Replaced`, `Rejected`, `ContextExceptionAdded`, `Reopened`).

---

## Pembentukan, Pemisahan Konteks, Revisi & Falsifikasi

1. **Pembentukan dinamis (`create_hypothesis_from_observation`)**:
   - Dipicu oleh galat prediksi observasi baru atau oleh `MemoryHint` saat `enable_generation = true`.
   - Saat `enable_generation = false` (`hyp_gen_off`), `generated = 0`, `rejected_on_falsify = 0`, `mem_hint_hyps = 0` (`ABL-1`: PASS).
2. **Pemisahan hukum bergantung konteks & pengecualian (`HYP-7`)**:
   - Penalti jarak ruang lingkup (`scope_pen = 1.8`) dan penalti konteks pengecualian (`exc_pen = 4.0`) menjaga hipotesis berbeda tidak saling menimpa.
   - Di dalam konteks pengecualian eksplisit, pembaruan bobot dan falsifikasi dilewati agar hukum dasar di luar pengecualian tetap utuh.
   - Hasil uji `HYP-7`: **`ha=2, hb=3`** (terpisah bersih pada AVX2, ASan, dan Scalar).
3. **Revisi dengan riwayat tak terhapus (`HYP-6`)**:
   - Bukti yang bertentangan melahirkan hipotesis revisi anak (`parent_id`) sambil mempertahankan entri lama beserta `revision_history`.
   - Hasil uji `HYP-6`: **`hist=3, rev=1`**.
4. **Falsifikasi mandiri (`HYP-10`)**:
   - Kontradiksi berulang melampaui `falsification_residual_thresh = 0.65` dan `contradiction_reject_ratio = 0.62` memindahkan status ke `Rejected` dan mengemisikan `hypothesis.rejected`.
   - Pada `conflict_handling_off`, `rejected_on_falsify` turun dari `3` ke `0`.

---

## Batasan Jujur

- Batas kapasitas `max_hypotheses = 16` berarti pada domain dengan >16 hukum kontekstual aktif serentak, sistem akan memangkas hipotesis terlemah/terlama melalui `enforce_capacity()`.
- Penalti `scope_pen = 1.8` dan `exc_pen = 4.0` disetel melalui pengujian kontrol; perilaku pada ruang fitur berdimensi sangat tinggi atau sangat berkorelasi masih perlu dievaluasi pada eksperimen skala lebih besar.
