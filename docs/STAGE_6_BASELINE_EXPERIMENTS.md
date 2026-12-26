# STAGE 6 — BASELINE EXPERIMENTS (PHASE 0)

**Source Fingerprint:** `090727a979903395` (`61 files`)  
**Reproducibility Policy:** Semua probe eksperimen baru dikompilasi sementara ke `/tmp/rq_s6_probe` dan ditautkan langsung ke `/redqueen/build/obj/*/*.o` tanpa mengubah satu byte pun di dalam `/redqueen/` atau `README.md`. File `/tmp/` telah dibersihkan setelah pencatatan hasil mentah.  
**Prinsip Pelaporan:** Hasil teramati (*Raw Observed Results*) dipisahkan tegas dari interpretasi (*Interpretation*). Tidak ada ambang yang diturunkan dan tidak ada hasil gagal yang disembunyikan.

---

## Ringkasan Sumber Bukti

1. **Log Terverifikasi Aktif (`source_hash = 090727a979903395`):**
   - `redqueen/logs/red_queen_lab_report.json` (`verify_lab_logs.py` exit `0`)
   - `redqueen/logs/generalization_12cat_report.json` (`verify_lab_logs.py --gen12` exit `0`)
   - `redqueen/logs/open_ended_eval.json`
   - `redqueen/logs/reengineering_report.json`
   - `redqueen/logs/open_ended_discovery_suite.json`
   - `redqueen/logs/invention_and_emergence_lab.json`
   - `redqueen/logs/stage11_cognitive_report.json` (`verify_lab_logs.py --stage11` exit `1`)
   - `redqueen/logs/iter2/iter2_reliability_audit.json`
2. **Probe Terisolasi Baru Phase 0 (`/tmp/rq_s6_probe`):**
   - Menjalankan **Exp A** (3-task continual learning + conflict + disjoint shift), **Exp B** (pembentukan hipotesis, falsifikasi, ambiguitas kolinear, noise murni), **Exp C** (VSA 1-hop vs 2-hop, konflik DAM, cakupan konsolidasi, kausalitas WM/VSA), **Exp D** (transfer struktural rotasi 8-shot vs unrelated), dan **Cross-Mechanism Trace**.

---

## Experiment A — Continual Learning

### Metodologi Probe Phase 0 (`Exp A`)
- **Tugas:** 3 tugas regresi nonlinear 4D->4D berbeda (`A`, `B`, `C`), plus tugas konflik `A' = -A` pada input identik dengan `A`.
- **Sampel:** 24 sampel per tugas, 4 epoch per tugas, `lr = 0.06`, `dt = 0.1`, `meta_exploration = 0.0`.
- **Seeds:** 5 seed deterministik `{101, 202, 303, 404, 505}`.
- **Sub-uji:**
  - `A1`: Domain bertumpuk (`x ∈ [-1, 1]^4`), tanpa panggilan `consolidate()` eksplisit.
  - `A1b`: Sama dengan `A1`, ditambah `consolidate(20, 0.03)` setelah tiap tugas, diikuti 200 `working_memory().decay_step(0.0)` dan relearning 1 epoch pada `A`.
  - `A2`: Konflik langsung `A -> -A` pada domain identik.
  - `A3`: Domain disjoint (`x_shift = 0, +8, +16`) untuk menguji `hyp_bank_` + inti neural.

### Hasil Mentah Teramati (`Exp A`)
```text
A1_overlap_no_explicit_consol:
  A_after_A: 0.00339 +- 0.00257
  A_after_B: 0.45045 +- 0.03963
  B_after_B: 0.06364 +- 0.01334
  A_after_C: 0.36577 +- 0.04486
  B_after_C: 0.32042 +- 0.06050
  C_after_C: 0.05940 +- 0.01354

A1b_overlap_with_consolidate_20:
  A_after_A: 0.00282 +- 0.00237
  A_after_B: 0.44287 +- 0.04445
  A_after_C: 0.36187 +- 0.04391
  B_after_C: 0.32053 +- 0.05992
  C_after_C: 0.07752 +- 0.01981
  A_delayed_200_wm_decay: 0.36075 +- 0.04321
  A_relearn_1ep: 0.06634 +- 0.01694

A2_conflict_A_to_negA:
  A_before: 0.00339 +- 0.00257
  old_A_after_negA: 0.60132 +- 0.10156
  new_negA_after_negA: 0.05934 +- 0.01261

A3_disjoint_domains_shift_0_8_16:
  A_after_A: 0.00339 | A_after_B: 0.49582 | A_after_C: 10.11625
  B_after_C: 127.39956 | C_after_C: 1.89832 | hyp_scopes_mean=3.00000
```
**Konteks Tambahan dari `iter2_reliability_audit.json` (10 seed, 1D zero-context):**
- `a_before`: mean `2.51e-5`
- `seq_a_after_b`: mean `0.91157` (`1/10` pass)
- `consol_a_after_b`: mean `0.92504` (`1/10` pass)
- `inter_a_after_b` (interleaved): mean `0.47825` (`8/10` pass)
- `cls_replay_on_a`: mean `0.21917` vs `cls_replay_off_a`: mean `0.44491` (replay **langsung** di level CLS/PC memang membantu, namun tidak menyelamatkan siklus penuh agen).

**Verifikasi Skala Input `A3`:**
- `shift=0`: `max|x|=0.982411`, `max|y|=1.34162`
- `shift=8`: `max|x|=8.98241`, `max|y|=3.69409`
- `shift=16`: `max|x|=16.9824`, `max|y|=6.61544`

### Interpretasi
- **Forgetting parah pada domain bertumpuk:** MSE tugas `A` melonjak `~133x` (`0.00339 -> 0.45045`) setelah belajar `B`; `consolidate(20, 0.03)` hanya menurunkannya tipis ke `0.44287` (`-1.7%`).
- **Delayed WM decay tidak memperburuk `A`** (`0.36187 -> 0.36075`) karena bobot prediktif tidak bergantung pada isi `WorkingMemory`.
- **Re-learning cepat** (`0.36187 -> 0.06634` dalam 1 epoch `A`).
- **Divergensi lintas-domain pada `A3`:** Meskipun `hyp_bank_` berhasil membuat 3 scope (`hyp_scopes_mean=3.0`), `B_after_C` meledak ke `127.4` dan `A_after_C` ke `10.12` meskipun `max|y|` hanya `3.69–6.62`, membuktikan bahwa inti neural 4D bersama mengalami instabilitas ekstrapolasi ketika bergeser melintasi rentang input disjoint tanpa task-gated routing atau normalisasi adaptif stabil.

---

## Experiment B — Hypothesis Formation, Falsification & Ambiguity

### Metodologi Probe Phase 0 (`Exp B`)
- Seed `777`, data RNG `888`.
- `B1`: 40 sampel `y = 0.8*x^2 - 0.5*x + 0.2`, lalu evaluasi 20 titik unseen `x ∈ [-2, 2]`.
- `B2`: 60 sampel kontradiktif `y = -0.9*x + 0.5*sin(2*x)` pada domain sama.
- `B3`: 40 sampel **kolinear ambigu** `x0 == x1 = u ∈ [0.2, 1.8]`, `y = u^2` (tidak dapat membedakan `x0*x1`, `x0^2`, `x1^2`). Uji off-diagonal di `(1.5, 0.3)`.
- `B4`: 50 sampel **noise murni** `y ~ N(0, 1)`.

### Hasil Mentah Teramati (`Exp B`)
```text
B1_law1: falsif=0 rev=1 kind=1 unseen_mse=0.00000 formula=poly_deg_2
B2_contradict_law2: falsif=1 rev=2 kind=2 unseen_mse=0.00159
  formula=0.007352 + 2.868*tanh((sin(x) - x)) + 0.001054*(exp(M1(x)) / (x - tanh(x)))
B3_ambiguous_collinear: scopes=1 formula=poly_deg_2 pred(1.5,0.3)=2.25000
  (x0*x1=0.45, x0^2=2.25, x1^2=0.09) last_ep_unc=0.37693 max_ep_unc=0.37693
B4_pure_noise: rev=3 kind=0 formula=neural
```
**Konteks Log Aktif (`stage11_cognitive_report.json`, `exp_11_2`):** `falsif=2, rev=6, auto_mse=0.00095621 vs poly_only=0.0207581 vs nn=0.051336`.

### Interpretasi
- **Kuat pada penemuan & falsifikasi hukum 1D deterministik:** `B1` menemukan polinomial derajat 2 eksak (`unseen_mse=0.00000`), `B2` mendeteksi falsifikasi (`falsif=1`), merevisi ke ekspresi simbolik (`unseen_mse=0.00159`). Namun muncul sedikit bloat istilah kecil `0.001054*(exp(M1(x)) / (x - tanh(x)))` dengan potensi singularitas di `x=0`.
- **Gagal epistemic abstention & tidak mempertahankan hipotesis bersaing:** Pada `B3`, agen memilih **satu** hipotesis (`poly_deg_2` pada `x0^2`, memprediksi `2.25000`) tanpa menyimpan `x0*x1` atau `x1^2` sebagai kandidat bersaing dan tanpa menandai ketidakidentifikasian. Pada `B4`, noise murni memicu 3 revisi lalu jatuh ke fallback neural tanpa status "tidak ada hukum deterministik".

---

## Experiment C — Memory Consolidation, Conflict, Multi-Hop & WM/VSA Causality

### Hasil Mentah Teramati (`Exp C`)
```text
C1_vsa_1hop: Beta sim=0.574525
C1_vsa_2hop_direct: Gamma sim=0.049909
C1_vsa_conflict_after_Omega: Omega(0.516) Beta(0.504) CAUSES_CAUSES(0.006)
C2_dam_conflict: sz_after_v1=1 sz_after_neg_v1=1 recalled_v[0]=-1.000 recalled_v[1]=-1.000 (v1=[1,1], v2=[-1,-1])
C2b_dam_energy: E(k)=-1.250e-01 E(tiny_overlap)=-1.250e-81 finite_same=1 finite_tiny=1
C3_consolidate_delta: PC_W0=0.057620 CfC_h=0.000000 WorldModel_obs=0.000000
  (eprop_note: API has no Replay hook in consolidate_replay_into)
C4_wm_content_causality: max_pred_diff_after_slot_corrupt=0.000000 strategy_same=1
C5_vsa_kb_causality: max_pred_diff_after_10_facts=0.000000 strategy_same=1
```
**Konteks Log Aktif (`iter2_reliability_audit.json`, `memory_audit`, 10 seed):**
- `relevant_mse=0.001289`, `post_200_decay_mse=0.001289`, `post_update_mse=0.002381`, `top1_hits=10/10`.

### Interpretasi
- **1-hop VSA Retrieval berhasil** (`Beta sim=0.575`), **2-hop langsung gagal** (`Gamma sim=0.050`, di tingkat noise, dan query `CAUSES_CAUSES` menambah simbol polusi ke vocab!).
- **Konflik VSA dan DAM tidak terkelola:** Di VSA, dua fakta kontradiktif `Alpha CAUSES Beta` dan `Alpha CAUSES Omega` bertumpuk (`0.504` vs `0.516`) tanpa deteksi kontradiksi atau revisi kepercayaan. Di DAM, `store_episodic` menimpa `v1=[1,1]` dengan `v2=[-1,-1]` secara diam-diam (`sz=1 -> 1`).
- **Konsolidasi terbukti hanya menyentuh PC:** `PC_W0` berubah `0.057620`, sedangkan `CfC_h` dan `WorldModel_obs` tetap `0.000000`.
- **WM slot contents dan `vsa_kb_` terbukti 0% berpengaruh pada `deliberate_step`:** Korupsi penuh seluruh vektor slot WM ke `99.0` maupun injeksi 10 fakta VSA menghasilkan `max_pred_diff = 0.000000`.

---

## Experiment D — Transfer Learning & Generalization

### Hasil Mentah Teramati — Probe Phase 0 (`Exp D`, 5 seeds `{11,22,33,44,55}`)
```text
D1_rotated_A_8shot: scratch=0.25804 +- 0.06565 | pretrained_on_A=0.24678 +- 0.02584
D2_unrelated_C_8shot: scratch=0.27649 +- 0.03289 | pretrained_on_A=0.28553 +- 0.02195
```
### Ringkasan Log Aktif `generalization_12cat_report.json` (`12/12 PASS`, `116/120` runs)
| Kategori | Status (Pass Rate) | Metrik Utama |
|---|---|---|
| `cat01_familiar_patterns` | PASS (1.0) | `unseen_mse=0.0218 vs abl=0.3373` |
| `cat02_unseen_feature_combinations` | PASS (1.0) | `cross_quad_mse=0.0041 vs poly1d=1.0725` |
| `cat03_ood_distribution_shift` | PASS (0.8) | `ood_mse=0.0963 vs nn_only=2.8789` |
| `cat04_sensor_noise` | PASS (0.9) | `noisy_mse=0.0503 vs T0=0.1533` |
| `cat05_missing_channels` | PASS (1.0) | `masked_mse=0.0072 vs baseline=0.4174` |
| `cat06_conflicting_cues` | PASS (1.0) | `full_acc=1.0 vs stateless_decoy=0.4625` |
| `cat07_long_sequence_dependency` | PASS (0.9) | `alif_acc=0.94 vs lif_beta0=0.65` |
| `cat08_context_switching` | PASS (1.0) | `return_A_mse=0.0 vs unscoped=27.436` |
| `cat09_distractor_interference` | PASS (1.0) | `dam_p8=1.0 vs hopfield_p2=0.0` |
| `cat10_multistep_planning_hazards` | PASS (1.0) | `subgoal_ret=-14.87 vs no_sub=-41.42` |
| `cat11_delayed_feedback` | PASS (1.0) | `td_lambda_ret=2.25 vs bandit=-0.15` |
| `cat12_cross_task_continual_transfer` | PASS (1.0) | `A_after_B=0.0065 vs no_consol=0.0568` |

### Interpretasi
- Red Queen **terbukti kuat** pada generalisasi 12 skenario terkontrol (terutama ketika ada cue konteks jelas / `cat08` atau interpolasi-ekstrapolasi simbolik / `cat02`, `cat03`, `cat12`).
- Namun pada **transfer struktural lintas-orientasi 8-shot tanpa cue eksplisit (`D1`)**, pra-pelatihan pada `A` hanya menurunkan MSE `0.011` (`0.258 -> 0.247`, dalam 1 stddev), dan pada tugas tak terkait (`D2`) memicu sedikit transfer negatif (`+0.009`).

---

## Experiment E — Cognitive Emergence & Invention (Sintesis Bukti Log Aktif)

| Eksperimen (Log Aktif `090727a979903395`) | Status | Hasil Mentah | Klasifikasi Kejujuran |
|---|---|---|---|
| `reengineering_report`: `exp_a_strategy_emergence` | **PARTIAL** | `v2_util=0.7980 vs no_disc_abl=0.8282` | **Kombinasi mekanisme terprogram**; manfaat diskoveri belum terbukti |
| `open_ended_discovery_suite`: `test_a` (novel operator) | **PASS (4/5)** | `ood_mse=0.1131 vs poly1D=0.6332` | **Mekanisme sintesis residual terverifikasi** |
| `open_ended_discovery_suite`: `test_b` (rep growth) | **PASS (5/5)** | `recon=0.2180 vs fixed2D=0.6296` | **Mekanisme pertumbuhan representasi terverifikasi** |
| `open_ended_discovery_suite`: `test_c` (channel expansion) | **PARTIAL** | `dyn=0.4396 vs static6=0.4369` | **Struktural PASS, fungsional vs ablasi FAIL** |
| `open_ended_discovery_suite`: `test_d` (dynamic objectives) | **PARTIAL** | `on=0.4028 vs off=0.3935` | **Struktural PASS, fungsional vs ablasi FAIL** |
| `open_ended_discovery_suite`: `test_e` (composite barrier) | **PASS (3/5)** | `rq=-116.50 vs no_sub=-133.69 vs greedy=-296.05` | **Kombinasi graph + subgoal + CEM efektif** |
| `invention_and_emergence_lab`: `exp1` (DAG+Gate) | **PARTIAL (4/5)** | `full_ood=0.3515 vs no_gate=0.2997, rand_cv=0.5690` | **DAG mengalahkan random/linear, tetapi `Gate` kalah dari ablasi** |
| `invention_and_emergence_lab`: `exp2` (continual submech) | **FAIL (3/5)** | `t3_continual=0.1058 vs t3_fresh=0.0980` | **Transfer sub-mekanisme belum terbukti** (`submech_reuses=7` namun tidak mengungguli fresh) |
| `invention_and_emergence_lab`: `exp3` (conflicting obj) | **PASS (5/5)** | `on=0.1788 vs off=0.1802` | **Sangat marginal** (`Δ = 0.0014`) |
| `invention_and_emergence_lab`: `exp4` (3-level emergence) | **FAIL (0/5)** | `L3_taskA_retention_mse=2.6426` | **Gagal retensi L3 tanpa replay** |
| `iter2_reliability_audit` (10 seed `MechanismSynthesizer`) | **MIXED** | `gated_full=0.2193` vs `nogate=0.2679` vs `rand_cv=0.2579` vs `linear=0.5312` | **Komposisi DAG terverifikasi mengalahkan linear & random**; keunggulan margin atas `nogate` bervariasi antar dataset/seed |

**Catatan Kritis:** Tidak ada klaim *open-ended cognitive emergence* sejati yang terbukti pada baseline saat ini. Semua capaian kuat berasal dari kombinasi mekanisme matematika/algoritmik eksplisit (BIC + AST + DAG + Dijkstra + CEM + DAM + replay PC).

---

## Cross-Mechanism Integration Trace (`DiagnosticSession TRACE`, 20 steps)

```text
total_events=162 dropped=0 errors=0
  Core: 40
  Input: 20
  Representation: 1
  Learning: 20
  Memory: 20
  Hypothesis: 1
  Prediction: 20
  GoalManagement: 20
  Metacognition: 20
```
**Subsistem dengan 0 event pada trace ini:** `Reasoning`, `Planning`, `SelfCorrection`, `MechanismSynthesis`, `Controller`, `WorldModel`, `Replay` (tiga subsistem terakhir memang belum memiliki hook `diag::Subsystem::*` di source code; `Reasoning` hanya terpicu pada API eksternal `solve_math`/`register_relation`/`query_relation`; `Planning` hanya terpicu ketika `plan_autonomous_subgoals`/`plan_with_subgoals` dipanggil).

---

## Item `NOT RUN` (Dengan Alasan Teknis)
- **Long-horizon 1000+ step continual curriculum across 10 tasks:** Tidak dijalankan pada Phase 0 karena probe baseline sudah mengonfirmasi catastrophic forgetting parah pada hanya 3 tugas (`A->B->C`). Tidak relevan membuang siklus komputasi sebelum mekanisme proteksi/routing Stage 6 disetujui.
- **Cross-environment transfer pada environment fisika 2D berbeda (beda DOF/observasi):** `NOT RUN` karena `RedQueenConfig::obs_dim` dan `action_dim` terikat statis saat konstruksi `RedQueenAgent` — tidak ada adapter skema observasi/aksi dinamis.
