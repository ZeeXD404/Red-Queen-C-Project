# Stage 6.3 — Arsitektur Multi-Hypothesis Reasoning (Non-Transformer)

- **Tanggal Verifikasi (UTC)**: `2026-12-27`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **Komponen Baru**:
  - `redqueen/include/redqueen/reasoning/hypothesis_engine.hpp`
  - `redqueen/src/reasoning/hypothesis_engine.cpp`
  - `redqueen/tests/test_stage6_3_reasoning.cpp`
- **Integrasi Engine**: `RedQueenAgent` (`reason_about()`, `evaluate_hypothesis_outcome()`, `hypothesis_engine()`)
- **Maturity Label**: `Implemented`, `Unit tested`, `Integration tested`, `Experimentally validated`

---

## Posisi dalam Arsitektur Red Queen

Stage 6.3 menambahkan lapisan penalaran multi-hipotesis non-Transformer (`redqueen::reasoning::HypothesisEngine`) tanpa mengubah maupun menghapus mekanisme sebelumnya (Predictive Coding, CfC/LTC-RK4, ALIF e-prop, DAM, Working Memory, VSA KB, World Model, dan `ConsolidationBank`). Tidak ada mekanisme *self-attention*, template jawaban, maupun *lookup table* hipotesis pra-tentu.

### Alur Penalaran (`ReasoningOp`)
Setiap pemanggilan `HypothesisEngine::reason(const ReasoningQuery&)` mengeksekusi pipeline terinspeksi yang menghasilkan `ReasoningStep` trace:
1. `ObserveInput` — normalisasi observasi & pembaruan statistik Welford global.
2. `RetrieveMemory` — mengonsumsi `MemoryHint` (bila `enable_memory_retrieval = true`) sebagai kandidat hipotesis ber-provenance.
3. `RetrieveVsaRelation` — menelusuri `RelationalLink` multi-hop dengan penjaga siklus (*cycle guard*).
4. `WorldModelRollout` — kait ruang lingkup/prediksi ke state konteks bila tersedia.
5. `GenerateHypothesis` — membangkitkan hipotesis dinamis dari data observasi & *memory hint* (bila `enable_generation = true`), tanpa formula jawaban terprogram.
6. `EvaluateEvidence` — menghitung residual, log-likelihood ratio, reliabilitas, diskonto korelasi, dan pemblokiran duplikat (bila `enable_evidence_eval = true`).
7. `DetectConflict` — menandai kontradiksi antar bukti & hipotesis (bila `enable_conflict_handling = true`).
8. `CompareCompetitors` — membandingkan posterior seluruh hipotesis aktif + model null/noise.
9. `CheckFalsification` — menguji ambang falsifikasi, penolakan (`Rejected`), revisi hipotesis baru, dan *exception context*.
10. `EstimateUncertainty` — menggabungkan margin non-null, ketidakpastian epistemik, jarak OOD Welford, dan posterior model null.
11. `AbstainOrCommit` — menghasilkan keputusan eksplisit (`Prediction`, `TentativePrediction`, `Ambiguous`, `InsufficientEvidence`, `OutOfDistribution`, `NoiseSuspected`, atau `Abstain`).

---

## Instrumentasi Diagnostik (`diag::EventCategory::Decision`)

Seluruh 10 event Stage 6.3 diemisikan ke `diag_` bila aktif, dan tidak mengubah RNG maupun state ketika `diag_` nonaktif (`OFF == TRACE` terverifikasi bit-per-bit di `DIAG-1`):
- `hypothesis.generated`
- `hypothesis.updated`
- `hypothesis.rejected`
- `hypothesis.ambiguous`
- `hypothesis.conflict_detected`
- `evidence.supported`
- `evidence.contradicted`
- `reasoning.abstained`
- `reasoning.revised`
- `reasoning.step_completed`

---

## Batasan Ruang Lingkup

- Cakupan berhenti tepat di **Stage 6.3**; Stage 6.4 dan 6.5 **tidak** dimulai.
- Hipotesis prediktif internal memakai model linear/affine online (`target[d] = bias[d] + sum_j W[d,j] * obs[j]`) dengan penalti ruang lingkup konteks & pengecualian; pemodelan simbolik AST kompleks tetap berada pada `MathProcessor` terpisah.
- Kemampuan ini bersifat eksperimental dalam domain vektor/relasional terstruktur dan tidak mencakup pemahaman bahasa alami terbuka.
