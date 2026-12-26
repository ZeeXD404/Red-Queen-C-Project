# STAGE 6 — DEVELOPMENT PROPOSAL & ROADMAP (PHASE 0)

> **PERINGATAN (STOP CONDITION):** Dokumen ini adalah **proposal berbasis bukti** dari Phase 0. **Tidak ada implementasi Stage 6 yang telah dilakukan.** Pengembangan Stage 6.1 hanya boleh dimulai setelah persetujuan eksplisit pengguna.

**Prinsip Utama:** Jangan menambahkan fitur kognitif baru di atas jalur data yang masih terputus. Perbaiki terlebih dahulu integrasi memori/konsolidasi dan ketidakpastian hipotesis (**P0**), baru bangun transfer dan komposisi mekanisme dengan evaluasi ablasi ketat.

---

## Urutan Pengembangan Berbasis Dependensi

```text
Stage 6.1 (Memory Read-Back & Conflict Integrity)   [G-01, G-02, G-06, G-13, G-14, G-16]
     │
     ▼
Stage 6.2 (Unified Continual Learning & Stability)   [G-03, G-04, G-11]
     │
     ▼
Stage 6.3 (Competing Hypotheses & Active Evidence)   [G-05, G-08, G-19]
     │
     ▼
Stage 6.4 (Multi-Hop Reasoning & Structural Transfer)[G-07, G-09, G-12]
     │
     ▼
Stage 6.5 (Ablation-Validated Emergence & Invention) [G-10, G-15, G-17, G-18]
```

---

### Stage 6.1 — Integrasi Memori Aktif & Resolusi Konflik (`P0`)
- **Masalah yang Diselesaikan:** `G-01`, `G-02`, `G-06`, `G-13`, `G-14`, `G-16`.
- **Rancangan Teknis:**
  1. Hubungkan `WorkingMemory` read-back (`find_most_similar` + attention terboboti salience) ke `deliberate_step` (umpan konteks ke fusi prediksi, pemilihan scope hipotesis, dan planning).
  2. Hubungkan retrieval `vsa_kb_` ke siklus inferensi internal (dengan peluruhan/norm-cap konsisten di semua jalur tulis).
  3. Tambahkan metadata versi/timestamp/kepercayaan & catatan konflik pada `DenseAssociativeMemory` (berhenti melakukan silent overwrite pada `store_episodic`) dan deteksi kontradiksi saat query VSA.
  4. Pindahkan `DAM::energy()` ke log-space agar konsisten dengan `recall_full()`.
  5. Tambahkan hook `diag::Subsystem::Controller`, `WorldModel`, dan `Replay`.
- **Target Terukur (DoD):**
  - Uji kausal `C4` & `C5`: korupsi slot WM atau fakta VSA **harus** menghasilkan `max_pred_diff > 0` terukur pada tugas yang bergantung konteks/relasi (dan tetap stabil pada tugas non-relevan).
  - Uji konflik `C2`: `store_episodic(k, -v1)` terdeteksi sebagai konflik eksplisit (jumlah versi = 2 atau flag `conflict_count >= 1`).
  - `DAM::energy()` bebas underflow ke `1e-81` pada uji batas `p=8`.

### Stage 6.2 — Continual Learning Terpadu & Stabilitas Lintas-Domain (`P0`)
- **Masalah yang Diselesaikan:** `G-03`, `G-04`, `G-11`.
- **Rancangan Teknis:**
  1. Perluas `consolidate_replay_into` / mekanisme replay episodik-generatif agar mencakup `cfc_core_`, `eprop_core_` (buffer lintasan pendek), dan `world_model_`, bukan hanya `pc_net_`.
  2. Tambahkan proteksi parameter berbasis kepentingan (mis. estimasi Fisher diagonal / Synaptic Intelligence ringan online) untuk `pc_net_` dan `cfc_core_` saat berpindah konteks tanpa menghentikan plastisitas penuh.
  3. Ganti scoping koordinat mentah `hyp_bank_` menjadi scoping berbasis **residual/dinamika laten** (menggunakan sinyal `AdaptiveRepresentation` + prediction error signature), plus normalisasi input adaptif per-konteks agar domain `shift=8,16` tidak meledak.
  4. Hilangkan LRU eviction permanen untuk scope penting: lakukan penggabungan/konsolidasi sebelum eviksi.
- **Target Terukur (DoD):**
  - `Exp A1b` (3 tugas bertumpuk `A->B->C`, 10 seed): `A_after_B <= 0.15` (turun dari `0.443`), `A_after_C <= 0.20` (turun dari `0.362`), tanpa merusak pembelajaran `C` (`<= 0.10`).
  - `iter2 Seq A_after_B` (tanpa cue eksplisit): meningkat dari `1/10` (`0.912`) menjadi `>= 7/10` (`<= 0.15`).
  - `Exp A3` (disjoint `shift=0,8,16`): `B_after_C <= 0.25` (turun dari `127.4`), `A_after_C <= 0.25` (turun dari `10.12`).
  - `C3_consolidate_delta`: `PC > 0`, `CfC > 0`, `WorldModel > 0`.

### Stage 6.3 — Ensemble Hipotesis Bersaing & Epistemic Abstention (`P0/P1`)
- **Masalah yang Diselesaikan:** `G-05`, `G-08`, `G-19`.
- **Rancangan Teknis:**
  1. Pertahankan **top-K hipotesis bersaing** (mis. `K=4`) per scope dengan posterior/bobot bukti berbasis log-likelihood terkalibrasi + penalti MDL/BIC.
  2. Tambahkan deteksi **non-identifiabilitas** (disagreement tinggi di titik uji/off-diagonal saat error training rendah pada semua kandidat) dan flag eksplisit `EpistemicStatus = Sufficient | Ambiguous | PureNoise | InsufficientData`.
  3. Tambahkan pemangkasan kontribusi marginal (*backward term pruning*) agar term kecil berpotensi singular seperti `0.001*(exp(M1(x))/(x-tanh(x)))` otomatis dibuang bila tidak memperbaiki CV-MSE secara signifikan.
  4. Perluas penemuan hukum simbolik dari `target[0]` menjadi per-dimensi target atau vektor terkopel.
- **Target Terukur (DoD):**
  - `Exp B3` (kolinear `x0==x1`): menghasilkan `>= 2` kandidat hipotesis bersaing (`x0^2`, `x0*x1`, dll.) dengan `EpistemicStatus == Ambiguous` dan mengusulkan titik uji diskriminatif (off-diagonal `x0 != x1`).
  - `Exp B4` (noise murni): menghasilkan `EpistemicStatus == PureNoise` (tidak melakukan revisi hukum palsu berulang).
  - `Exp B2`: formula bebas term singular/bloat tidak signifikan; `unseen_mse <= 0.002`.

### Stage 6.4 — Penalaran Multi-Hop & Transfer Struktural (`P1`)
- **Masalah yang Diselesaikan:** `G-07`, `G-09`, `G-12`.
- **Rancangan Teknis:**
  1. Implementasikan penelusuran relasi multi-hop iteratif (unbinding bertahap + beam search top-K di atas `vsa_kb_` dengan pencegahan siklus dan skor keyakinan gabungan) tanpa mencemari vocab dengan string komposit seperti `CAUSES_CAUSES`.
  2. Tambahkan adapter pemetaan input/output rendah-parameter (*feature/action alignment*) dan mekanisme retrieval skill prosedural berbasis kesamaan konteks & validasi obstacle (bukan hanya `sq_dist < 0.25`).
- **Target Terukur (DoD):**
  - `Exp C1` 2-hop & 3-hop (`Alpha -> Beta -> Gamma -> Delta`): top-1 recall `>= 90%` dengan akurasi kepercayaan terdegradasi monoton per hop.
  - `Exp D1` (8-shot rotated A): `pretrained` mengalahkan `scratch` secara signifikan secara statistik (`p < 0.05` pada `>= 10` seed).

### Stage 6.5 — Validasi Ablasi Emergence & Invention (`P1/P2/P3`)
- **Masalah yang Diselesaikan:** `G-10`, `G-15`, `G-17`, `G-18`.
- **Rancangan Teknis:**
  1. Hapus/sederhanakan surrogate bonus hardcoded pada `chan_grad` agar pemilihan strategi berbasis sinyal gradien/utility terkalibrasi.
  2. Lakukan audit eksperimen ulang pada `MechanismSynthesizer` (`Gate` & `SubMechanism` library), `DynamicChannels`, dan `DynamicObjectives`: pertahankan hanya mekanisme yang **secara konsisten mengalahkan ablasi** pada `>= 10` seed; perbaiki atau cabut yang kalah.
  3. Regenerasi `redqueen/logs/audit_manifest.json` untuk hash saat ini dan perbaiki kriteria kontinu pada `exp_11_6` (tanpa menurunkan ambang historis — tambahkan metrik MSE/Brier paralel).
- **Target Terukur (DoD):**
  - `exp1` (`full_ood < no_gate_ood`), `exp2` (`t3_continual < t3_fresh`), `exp_a` (`v2_util > no_disc_abl`), `test_c` & `test_d` (`on < off` signifikan).
  - `exp4` (3-level emergence): `L3_taskA_retention_mse <= 0.10` (`>= 4/5` seed).

---

## Risiko Utama & Mitigasi

| Risiko | Mitigasi |
|---|---|
| **Peningkatan kompleksitas mengaburkan sebab-akibat** | Wajibkan ablasi ON vs OFF `>= 10` seed sebelum menerima perubahan tiap sub-stage. |
| **Biaya komputasi naik (replay + K hipotesis + multi-hop)** | Tetapkan anggaran latency/memory di `CognitiveBudget` dan verifikasi dengan `DiagnosticSession` + LSan. |
| **Overfitting saat menambah normalisasi & proteksi bobot** | Selalu uji pada OOD shell & domain shift, serta verifikasi `-mno-avx2` scalar parity. |
| **Regresi pada 12 kategori generalisasi yang sudah PASS** | Jadikan `generalization_suite_12cat` (`>= 116/120` runs) dan 11/11 unit test sebagai gerbang regresi wajib di setiap akhir sub-stage. |

---

## Kriteria Keputusan untuk Memulai Stage 6.1
Stage 6.1 baru dimulai jika pengguna menyetujui urutan prioritas di atas (terutama menyelesaikan **`P0`: Memory Read-Back, Conflict Detection, Unified Consolidation, dan Competing Hypotheses** sebelum eksperimen transfer/emergence lanjutan).
