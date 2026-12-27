# Stage 6.3.1 — Baseline Audit & Root Cause Analysis

- **Tanggal Audit (UTC)**: `2026-12-27`
- **Source Fingerprint Baseline**: `b6c93cef4924d2e7 (70 files)`
- **README.md SHA-256**: `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (tidak diubah)
- **Cakupan Audit**: `RedQueenAgent`, `deliberate_step()`, `reason_about()`, `HypothesisEngine`, `WorkingMemory`, `ConsolidationBank`, `DenseAssociativeMemory`, `VSA KB`, `LatentWorldModel`, Predictive Coding, Uncertainty/Calibration, dan Diagnostic Events.

---

## Jawaban Berbasis Bukti Source Code (Pertanyaan A–I)

### A. Apakah reasoning (`HypothesisEngine`) dipanggil oleh siklus kognitif utama?
**Tidak.**
- `deliberate_step()` (`red_queen_agent.cpp:1019–3117`) sama sekali tidak memanggil `hyp_engine_.reason()`, `reason_about()`, maupun `evaluate_hypothesis_outcome()`.
- Pencarian simbol menunjukkan `hyp_engine_` hanya diakses pada konstruktor (`red_queen_agent.cpp:298`), `reason_about()` (`4459–4536`), dan `evaluate_hypothesis_outcome()` (`4538–4557`).
- Mekanisme hipotesis yang aktif di `deliberate_step()` selama ini hanyalah `active_hyp_` (polinomial/simbolik skalar), bukan `HypothesisEngine`.

### B. Apakah hipotesis yang dibentuk `HypothesisEngine` dapat memengaruhi prediksi dan keputusan berikutnya?
**Tidak pada siklus kognitif utama.** Hanya pada pemanggilan manual `reason_about()`, dan belum ada kontrak *predict-before-observe* terstruktur yang menyimpan prediksi hipotesis sebelum outcome diterima untuk dipakai mengevaluasi prediction error secara kausal.

### C. Apakah bukti berasal dari pengalaman yang benar-benar independen?
**Tidak (TEMUAN KRITIS — Self-Supporting Evidence).**
1. `hypothesis_engine.cpp:757–780`: Saat `create_hypothesis_from_observation(observation, actual_outcome, ...)` membuat hipotesis baru (yang menginisialisasi bobot `h.weights` langsung dari `(observation, actual_outcome)` pada baris `451–458`), baris `764–780` langsung menyuntikkan pasangan `(observation, actual_outcome)` yang sama persis sebagai `EvidenceKind::Supporting` dengan `residual = 0.0`, `log_likelihood_ratio = 0.85`, dan `independent = true`.
2. `hypothesis_engine.cpp:304–317`: `is_duplicate_evidence()` hanya memeriksa `prev.source_id == ev.source_id && prev.step == ev.step`. Jika pengalaman yang sama datang dari `DAM` (`dam_rec_*`), `ConsolidationBank` (`cl_bank_*`), dan `WorkingMemory` (atau dari step berbeda), pengalaman tersebut dihitung berulang sebagai bukti independen berbeda.
3. `hypothesis_engine.cpp:727–731`: Pembaruan model `update_hypothesis_model()` langsung menggunakan observasi yang dievaluasi tanpa pemisahan eksplisit antara peran `Generation`, `Fitting`, `Validation`, dan `IndependentSupport`.
4. `hypothesis_engine.cpp:860–868`: `reason()` memproses `query.memory_hints` melalui `observe_outcome()` tanpa memeriksa apakah hint tersebut identik dengan pengalaman observasi saat ini atau lintas store.

### D. Apakah Working Memory dan DAM menyediakan informasi yang relevan ke `HypothesisEngine`?
**Sebagian (Working Memory hilang).**
- `reason_about()` (`red_queen_agent.cpp:4471–4508`) mengambil maksimal 6 catatan terakhir dari `ConsolidationBank` dan hasil `recall_detailed()` dari `DAM`, namun **tidak mengambil Working Memory sama sekali**.
- Selain itu, tidak ada mekanisme deduplikasi lintas `DAM`, `WorkingMemory`, dan `ConsolidationBank` berbasis `source_experience_id` / tanda tangan konten.

### E. Apakah VSA dan World Model ikut berkontribusi terhadap pembentukan dan evaluasi hipotesis?
**Sebagian (World Model hilang di `reason_about()`).**
- `reason_about()` (`red_queen_agent.cpp:4511–4520`) menyalurkan `vsa_facts_` ke `q.relational_links`, tetapi **tidak** menyertakan prediksi atau ketidakpastian `LatentWorldModel` ke dalam `ReasoningQuery`.
- Penelusuran relasi multi-hop pada `hypothesis_engine.cpp:876–927` masih **greedy selection**: pada setiap hop hanya memilih 1 link dengan `lnk.confidence` lokal tertinggi (`894–896`), sehingga dapat terjebak cabang buntu, siklus, atau jalur dengan kontradiksi di hop berikutnya.

### F. Apakah sistem dapat membedakan korelasi, dukungan, dan hubungan kausal?
**Belum memadai.**
- `recompute_hypothesis_evidence_stats()` (`hypothesis_engine.cpp:355–407`) hanya mendiskonto korelasi berdasarkan string `ev.dependency_group` yang dikirim caller. Jika caller mengirim `source_id`/`dependency_group` berbeda untuk observasi yang sangat mirip/identik, tidak ada deteksi korelasi konten otomatis (*content-based duplicate / similarity correlation*).
- Belum ada pemisahan peran bukti (`Generation`, `Fitting`, `Validation`, `IndependentSupport`, `Contradiction`, `Provisional`) yang mengunci kausalitas evaluasi.

### G. Apakah reasoning trace merekam operasi yang benar-benar dieksekusi?
**Belum lengkap.**
- `ReasoningStep` memiliki field `evidence_ids` dan `hypothesis_ids` (`hypothesis_engine.hpp:166–167`), namun `add_step()` (`hypothesis_engine.cpp:833–849`) **tidak pernah mengisinya**.
- Tidak ada `parent_step_id`, `memory_refs`, `vsa_refs`, `world_model_refs`, `uncertainty`, `prediction_error`, `execution_status`, maupun `rejection_reason` yang menjamin keterlacakan penuh dan bebas ID palsu.

### H. Apakah confidence memiliki dasar empiris atau hanya skor internal?
**Skor internal parsial (belum terkalibrasi penuh).**
- `hypothesis_engine.cpp:550`: `h.confidence` adalah posterior softmax berbasis `prior`, `cumulative_log_lik`, penalti scope, dan penalti konflik — bukan estimasi terkalibrasi yang memisahkan *predictive uncertainty*, *epistemic uncertainty*, *evidence reliability*, *hypothesis confidence*, dan *OOD uncertainty*.
- Pada benchmark Stage 6.3, `full_integration` mencatat `brier = 0.4286` karena posterior non-nol tetap dihitung pada sampel OOD.
- Belum ada mekanisme evaluasi generalisasi dengan pemisahan ketat *training / validation / held-out test set*.

### I. Apakah ada mekanisme yang menghasilkan PASS tanpa membuktikan perilaku yang dimaksud?
**Ya — risiko ditemukan pada Stage 6.3:**
- Di `HYP-1`/`HYP-6` dan ablasi singkat Stage 6.3, sebuah hipotesis baru langsung memperoleh `effective_support_n` dari pasangan pembentuknya sendiri (`hypothesis_engine.cpp:764–780`), sehingga `HYP-6` atau pengujian lain bisa tampak "terdukung" oleh satu observasi tunggal yang sama.
- `HYP-3` lulus karena menghasilkan `NoiseSuspected` (`margin=0.480900`), bukan `Ambiguous`, sementara `null_model_off` dan `revision_off` memberi efek netral di matriks ablasi lama.

---

## Ringkasan Root Cause Kegagalan Pra-Eksisting (Dipertahankan Tanpa Mengubah Threshold)

1. **`stage11_cognitive_audit` — `exp_11_5_metacognition`** (`stage11_cognitive_audit.cpp:770–891`):
   - `meta_util = 0.481287 < fast_util = 0.599734` (multi-seed `0.607739 < 0.640879`).
   - Root cause dari source: `COST_WEIGHT = 0.45` membuat penalti komputasi `DeliberateSimulation` sangat berat. Agen meta berhasil mengenali familiar vs novel (`fast_on_fam = 1.0`, `fast_on_nov = 0.238` / `0.089`), tetapi karena biaya eksplorasi dan overhead strategi berat saat memproses sampel novel dengan `COST_WEIGHT = 0.45`, rata-rata utilitasnya kalah dari baseline konstan `FastAssociativeRecall`.
2. **`stage11_cognitive_audit` — `exp_11_6_spiking_integration`** (`stage11_cognitive_audit.cpp:896–1000`):
   - `spiking_acc = 1.0 == no_spike_abl_acc = 1.0` sehingga syarat `full_acc >= abl_acc + 0.25` gagal.
   - Root cause dari source: di dalam `deliberate_step()`, agen ablasi (`use_spiking_pathway = false`) masih memiliki jalur **CfC continuous recurrent hidden state** (`use_cfc_pathway = true` default pada `DeliberationInput` baris `199`). Memori rekuren CfC sudah cukup mempertahankan tanda biner cue selama 6 langkah distractor sehingga akurasi klasifikasi biner sama-sama `1.0`, walaupun MSE regresi spiking jauh lebih unggul (`0.022238` vs `0.170598`, multi-seed `0.0217627` vs `0.621111`).
3. **`reengineering_lab` — `exp_a_strategy_emergence`** (`reengineering_lab.cpp:125–274`):
   - `status = "PARTIAL"` (`structural_passed = true`, `functional_passed = false`): `v2_util = 0.699363 < no_disc_abl = 0.745624`, meskipun jauh di atas `untrained_base = 0.299890` (`legacy_L2_dist = 1.089711`).
   - Root cause dari source: kristalisasi strategi baru memperlebar pustaka dan menambahkan overhead eksplorasi/seleksi di awal horizon `t >= 200` sehingga utilitas rata-rata jangka pendek tertinggal `-0.046` dari kebijakan tanpa kristalisasi baru (`allow_strategy_discovery = false`).

---

## Target Perbaikan Stage 6.3.1

1. **Phase B**: Hapus *self-supporting evidence*, tambahkan `EvidenceRole` (`Generation`, `Fitting`, `Validation`, `IndependentSupport`, `Contradiction`, `Provisional`), `source_experience_id`, deduplikasi lintas memori (WM/DAM/CL), dan deteksi korelasi otomatis berbasis konten.
2. **Phase C**: Evaluator generalisasi ketat (*train / validation / held-out test split* berbasis identitas pengalaman, *predict-before-observe*, multi-seed + distribusi & CI).
3. **Phase D**: Integrasi terkontrol `HypothesisEngine` ke `deliberate_step()` (dengan WM, DAM, VSA, World Model, gerbang relevansi & anti-rekursi).
4. **Phase E**: Perbaikan `ReasoningStep` agar menyimpan ID/referensi aktual (`parent_step_id`, `evidence_ids`, `hypothesis_ids`, `memory_refs`, `vsa_refs`, `world_model_refs`, `uncertainty`, `prediction_error`, `execution_status`, `rejection_reason`) dan validator DAG/temporal trace.
5. **Phase F**: Pencarian relasional **multi-branch** (beam/bounded search dengan *candidate path scoring*, *evidence-aware pruning*, *contradiction-aware evaluation*, *cycle detection*, *depth limit*, *computation budget*) dibandingkan terhadap baseline greedy.
6. **Phase G**: Dekomposisi ketidakpastian (`predictive_uncertainty`, `epistemic_uncertainty`, `evidence_reliability`, `hypothesis_confidence`, `ood_uncertainty`), kelas keputusan eksplisit (`Known`, `Tentative`, `Ambiguous`, `InsufficientEvidence`, `ContradictoryEvidence`, `OutOfDistribution`, `NoiseSuspected`, `Abstain`), kalibrasi *reliability diagram bins*, Brier, ECE, coverage, selective risk, false confidence.
7. **Phase H**: Siklus revisi hipotesis berkelanjutan dengan *prediction registry*, falsifikasi berbasis outcome independen, dan riwayat revisi tak terhapus.
8. **Phase I–K**: Ablasi 10 konfigurasi (A–J), regresi penuh + ASan/UBSan/LSan + paritas scalar, audit memori terpisah, dan 8 laporan final di `docs/`.
