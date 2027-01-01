# RED QUEEN C PROJECT — PHASE 1.1.7
## FINAL REPRODUCIBILITY AUDIT & COGNITIVE INTEGRATION GATE

- **Tanggal Audit:** 2026-12-31
- **Target Sistem:** Red Queen Unified Cognitive Architecture (RQ-UCA) — C++20 Non-Transformer
- **Status Akhir Gate (Definition of Done):** **`PARTIAL`** *(bukan `COMPLETE` — lihat rincian blocker eksternal & timeout debug `-O0` di bawah)*
- **Source Fingerprint (SHA-256, 127 file):** `46dd459f11aea8dbea1bc84e19ce39d78e0cc5ff5ee022580987a40f90a7887c`
- **Jumlah Modul Inti (`.cpp` di `redqueen/src/`):** `30`
- **Integritas `README.md` (SHA-256):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (**UTUH / TIDAK DIUBAH**)
- **Compiler & Lingkungan Host:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`, `Linux-x86_64`, 4 CPU cores, 4.0 GiB RAM, 0 swap (tanpa toolchain cross-compile ARM64/NEON).
- **Manifest Integritas:** `redqueen/logs/phase1_1_7/audit_1_1_7_manifest.json`

---

## Ringkasan Eksekutif & Status `PARTIAL`

Seluruh pengujian fungsional, kausalitas MKB native (tanpa `override_mkb_target`), penemuan/revisi/penarikan aturan observasional, penalaran multi-hop (9 skenario), pembelajaran berkelanjutan & stabilitas memori 10.000 langkah, paritas lintas-backend `AVX2` vs `Scalar (-mno-avx2)`, serta pengujian gabungan **ASan + UBSan + LSan** pada host `x86_64` **LULUS 100%** dengan **0 kegagalan assertion** dan **0 error sanitizer**.

Namun, sesuai standar kejujuran ilmiah dan aturan mutlak Phase 1.1.7, status akhir ditetapkan **`PARTIAL`** karena tiga keterbatasan nyata yang tidak ditutupi:

1. **Referensi arsip Phase 0 tidak tersedia di repository (`BLOCKED` untuk paritas biner arsip):** Biner/source arsip Phase 0 historis tidak ada di workspace, sehingga paritas live terhadap biner arsip tidak dapat dijalankan. Invarian Phase 0 tetap diverifikasi melalui `test_phase0_p0_closure` (30/30 PASS pada Release AVX2, Scalar, Debug, dan Sanitizer).
2. **Validasi ARM64/NEON belum dapat dijalankan:** Host adalah `x86_64` tanpa perangkat keras maupun cross-compiler ARM64/NEON. Kompatibilitas ARM64/NEON tetap berstatus terbuka.
3. **`debug_phase1_1_7_audit` (`-O0 -g3`) melebihi timeout 300 detik:** Berhenti karena `TIMEOUT` pada `302.2446s` akibat eksekusi loop 10.000 langkah tanpa optimisasi compiler. Sementara itu `test_phase1_1_7_audit` lulus 29/29 pada Release AVX2 (`45.0689s`), Release Scalar (`-mno-avx2`), dan ASan+UBSan+LSan.

> **Distingsi bukti dalam laporan ini:**
> - **Aktual (dieksekusi):** seluruh output JSON, log sanitizer, dan shard `verify_runner.py` di `redqueen/logs/phase1_1_7/`.
> - **Statis (inspeksi kode):** hasil pencarian `override_mkb_target`/`override_mkb_contradiction`, inventaris 30 modul `src/`, dan penelusuran alur integrasi.
> - **Historis (laporan sebelumnya):** perbandingan dengan `logs/phase1_1_5/parity_avx2.json` dan `logs/phase1_1_6/parity_populated_avx2.json` (tidak ditimpa).
> - **Terblokir / Belum terverifikasi:** arsip biner Phase 0 dan perangkat/toolchain ARM64/NEON.

---

## Ringkasan Perbaikan yang Dilakukan pada Phase 1.1.7

Seluruh perbaikan dikompilasi dengan flag ketat `-std=c++20 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off`.

| File | Root Cause yang Diperbaiki | Perubahan & Dampak |
|---|---|---|
| `redqueen/include/redqueen/mkb/mkb_cognitive_engine.hpp` & `redqueen/src/mkb/mkb_cognitive_engine.cpp` | Penalaran multi-hop belum secara eksplisit menandai bukti ambigu, menjaga target relasi OOD, serta memangkas rantai relasi non-transitif/tidak terdaftar ketika `target_rel_type != kInvalidMkbId`. | Menambahkan flag `ambiguity_detected`, pencatatan `competing_target_concept`, guard untuk `target_rel_type` out-of-distribution, dan pruning rantai intermediate tidak valid/tidak terdaftar. |
| `redqueen/src/engine/red_queen_agent.cpp` | (1) Jalur rekonstruksi semantik & `SkillGate` agen perlu menahan eksekusi ketika MKB melaporkan ambiguitas. (2) `match_or_form_concept` sebelumnya membuat konsep MKB kosong duplikat yang membayangi konsep MKB existing tanpa pemilik pada centroid yang sama. | (1) Menambahkan gating propagasi ambiguitas pada blend rekonstruksi semantik (`~baris 2747–2796`), abstensi fallback `!rres_valid` (`~baris 3035`, `decision_change_reason = "mkb_ambiguity_abstention"`), dan konteks `SkillGate` (`~baris 3516`, `mkb_ambiguous_evidence`). (2) Menambahkan lambda `has_unowned_mkb_match` (`baris 537`, dipanggil di `589` & `625`, ambang `cos >= 0.92`, `l2 <= 0.35 * sqrt(dim)`). Default `RedQueenConfig::enable_mkb_cognitive_coupling = false` tetap dipertahankan. |
| `redqueen/Makefile` & `redqueen/scripts/verify_runner.py` | Suite audit 1.1.7 (serta registrasi `phase1_1_2_safety` dan `phase1_1_6_closure`) perlu dijalankan lintas profil Release AVX2, Scalar, Debug, dan Sanitizer. | Mendaftarkan `test_phase1_1_7_audit` dan katalog suite lintas-backend. |
| `redqueen/tests/test_phase1_1_7_audit.cpp` | Dibutuhkan test suite audit mandiri untuk Audit B–F tanpa `override_mkb_target`. | Menambahkan 29 check mencakup 5 intervensi MKB native, closed-loop rule withdrawal/revision + negative controls, 9 skenario multi-hop + abstensi agen, 10 skenario CL+MKB + stabilitas memori 10k langkah, determinisme, dan mode `--parity-tag`. |

---

## AUDIT A — Source and Implementation Integrity

- **Source Fingerprint (`verify_runner.compute_source_fingerprint()`):** `46dd459f11aea8dbea1bc84e19ce39d78e0cc5ff5ee022580987a40f90a7887c` (**127 file sumber**, konsisten penuh antara `verification_manifest_1_1_7.json` dan `audit_1_1_7_manifest.json`).
- **Jumlah File Inti `.cpp`:** 30 file di bawah `redqueen/src/` (lihat inventaris lengkap pada Audit H).
- **Integritas `README.md`:** SHA-256 `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (`readme_intact: true`).
- **Histori Laporan & Log:** Seluruh dokumen dan log Phase 0, Stage 6.x, Phase 1, dan Phase 1.1.1–1.1.6 dipertahankan. Catatan transparan: `redqueen/logs/stage6_2_repair_memory_audit.json` diperbarui otomatis oleh uji portabilitas CWD `/tmp` saat menjalankan `test_stage6_2_integrity_repair` (40/40 PASS).
- **Audit Statis `override_mkb_target` dan `override_mkb_contradiction`:**
  - `redqueen/include/redqueen/engine/red_queen_agent.hpp:322,324` — deklarasi hook ablasi opsional (default `false`).
  - `redqueen/src/engine/red_queen_agent.cpp:1857,2762` — konsumsi hook hanya bila diaktifkan secara eksplisit.
  - `redqueen/experiments/phase1_1_3_integration_lab.cpp:247,262` — hanya digunakan pada lab historis Phase 1.1.3.
  - `redqueen/experiments/phase1_1_6_scientific_closure_lab.cpp:391` — secara eksplisit mencatat `"override_mkb_target_used": false`.
  - `redqueen/tests/test_phase1_1_7_audit.cpp:128` — seluruh 5 intervensi Audit B berjalan **tanpa** `override_mkb_target`.
- **Pengungkapan Ketidaksempurnaan Minor pada Nama Kunci / Log Raw (tanpa memodifikasi sumber agar fingerprint tetap utuh):**
  1. Di `audit_1_1_7_results.json`, field `audit_e` masih memakai nama kunci lama `plateau_2k_6k_uord_delta`, `plateau_2k_6k_aligned_delta`, `concepts_6k`, `experiences_6k`, `cl_bank_6k`, dan `dam_patterns_6k`, padahal nilai yang disimpan berasal dari pengukuran horizon **5k → 10k** dan checkpoint **10k** (sesuai nama check `e9_bounded_container_growth_10k_steps` dan `e10_long_horizon_heap_and_aligned_plateau_5k_10k`).
  2. Di `redqueen/logs/phase1_1_7/sanitizers_1_1_7.txt` (166 baris), terjadi sedikit tumpang-tindih baris awal (baris 1–60 merupakan output parsial sesi sebelumnya sebelum proses lama dibersihkan; baris 61–165 berisi eksekusi lengkap kelima biner sanitizer). Tidak ada satu pun error ASan/UBSan/LSan dan kelima suite mencetak PASS/SUMMARY `failed=0`.

---

## AUDIT B — Native MKB Causal Contribution

### B.1 — 5 Intervensi Terisolasi (`test_phase1_1_7_audit`, `audit_1_1_7_results.json`, tanpa `override_mkb_target`)

| Check | Hasil | Metrik Aktual |
|---|---|---|
| `b1_mkb_off_does_not_decode_or_defer` | PASS | `mse_off = 0.585526` |
| `b2_mkb_irrelevant_does_not_hallucinate_multihop` | PASS | `mse_irrelevant = 0.585526` *(identik dengan MKB OFF — tidak berhalusinasi)* |
| `b3_mkb_relevant_improves_2hop_without_override` | PASS | `mse_relevant = 0.028508` *(penurunan MSE ~20.5x melalui jalur retrieval + multi-hop native)* |
| `b4_mkb_contradictory_triggers_abstention_and_skill_block` | PASS | `conflict_deferred = true`, `conflict_abstained = true` |
| `b5_mkb_online_update_propagates_to_multihop_query` | PASS | `mse_before_update = 1.955795` → `mse_updated = 0.181843` |

### B.2 — Ablasi 4-Lengan Multi-Seed (`phase1_1_6_scientific_closure_lab --mode all`, `b1_native_mkb_causal.json`)

- **Seeds:** `[101, 202, 303, 404, 505]` (5 run per lengan)
- **`override_mkb_target_used`:** `false`

| Lengan | `mse_1hop` | `acc_1hop` | `mse_2hop` | `acc_2hop` | `mse_ep2_online` | `acc_ep2_online` | `abstention_acc` | `consistency_mse` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_MKB_OFF` | `1.161396` | `0.000000` | `0.414802` | `0.400000` | `0.210448` | `0.800000` | `0.000000` | `0.007122` |
| `B_Retrieval_No_Multihop` | `0.040180` | `1.000000` | `0.414802` | `0.400000` | `0.208008` | `0.800000` | `0.000000` | `0.007122` |
| `C_Retrieval_Plus_Multihop_Static` | `0.030045` | `1.000000` | `0.020196` | `1.000000` | `1.545262` | `0.000000` | `1.000000` | `0.000347` |
| `D_Full_Native_MKB` | `0.030045` | `1.000000` | `0.020196` | `1.000000` | `0.164586` | `1.000000` | `1.000000` | `0.000347` |

**Trace kausal sampel (seed 101):**
- Pada `A_MKB_OFF`, `origin_cid = 0`, `recon_source = ""`, `path_len = 0`, `skill_gate = "Approve"` (bahkan pada probe kontradiksi).
- Pada `B_Retrieval_No_Multihop`, probe 1-hop memakai `recon_source = "mkb_1hop_relation_decode"` (`mse = 0.058598`), sedangkan 2-hop tetap kosong (`mse = 0.672597`).
- Pada `C_Retrieval_Plus_Multihop_Static`, 2-hop membaik (`path_len = 2`, `chain_conf = 0.731880`, `mse = 0.032747`), kontradiksi memicu `MultiSource` / `ContradictoryEvidence` / `deferred = true` / `RequestMoreInformation`, namun setelah pembaruan online ia tertahan di target lama (`mse = 1.475751`).
- Pada `D_Full_Native_MKB`, pembaruan online terpropagasi ke query 2-hop (`mse = 0.159807`), sekaligus mempertahankan `1hop`, `2hop`, dan abstensi kontradiksi.

---

## AUDIT C — Rule Discovery, Revision, Withdrawal & Generalization

> **Catatan epistemologis wajib:** `MkbRuleDiscoveryEngine` diimplementasikan sebagai **penemuan komposisi observasional** (`"rule_type": "observational_composition_discovery_not_full_causality"`), bukan identifikasi kausal intervensional penuh dan bukan bukti *general intelligence*.

### C.1 — Closed-Loop Rule Withdrawal & Replacement (`audit_1_1_7_results.json`)

| Metrik / Check | Nilai Aktual | Status |
|---|---|---|
| `active_before_shift` | `1` | PASS |
| `active_after_shift` | `1` | PASS |
| `rejected_after_shift` | `1` | PASS |
| `uninstalled_count` | `1` | PASS |
| `post_withdrawal_old_rule_blocked` | `true` | PASS |
| `post_shift_new_rule_works` | `true` | PASS |
| `spurious_control_rejected` | `true` | PASS |
| `temporal_control_rejected` | `true` | PASS |
| `c3_revision_history_logged` | `true` | PASS |

### C.2 — Multi-Seed Discovery vs Baselines (`phase1_1_4_repaired_discovery.json`)

Bit-for-bit identik dengan baseline tersimpan `redqueen/logs/phase1_1_6/phase1_1_4_repaired_discovery.json` (SHA-256 `29b7009ea5b0e0c3c46c63bb56ceaef924c73988d92d0c5810843bfba9c531c7`).

| Metode | `seen_acc` / `recomb` | `heldout_pair_acc` | `heldout_rel_acc` | `cross_domain_acc` | `abstention_acc` | `precision` | `recall` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DirectMemorization` | `1.000000` | `0.000000` | `0.000000` | `0.000000` | — | — | `0.000000` |
| `FixedRule` | `1.000000` | `1.000000` | `0.000000` | — | — | — | — |
| `MkbNoDiscovery` | `0.000000` | `0.000000` | `0.000000` | — | — | — | — |
| `MkbObservationalDiscovery` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` | `1.000000` |

**Keanekaragaman dataset antar seed (5 dataset unik, fingerprint berbeda):**

| Seed | `dataset_fp` | `train_triples` | `bg_edges` | `recomb_tests` | `rel_disc_tests` | `TP / FP / FN / TN` | `mem_TP / mem_FN` | `depth 1–4 acc` | `shift_adapted` |
|---:|---|---:|---:|---:|---:|---|---|---|:-:|
| `101` | `e3c32b02128235f6` | `78` | `12` | `7` | `8` | `15 / 0 / 0 / 15` | `0 / 15` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |
| `202` | `3b74c162a12f4d3c` | `70` | `20` | `6` | `8` | `14 / 0 / 0 / 14` | `0 / 14` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |
| `303` | `e805522ba1323335` | `78` | `16` | `6` | `8` | `14 / 0 / 0 / 14` | `0 / 14` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |
| `404` | `33638bdd1c6b9d4c` | `83` | `20` | `7` | `8` | `15 / 0 / 0 / 15` | `0 / 15` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |
| `505` | `40989ecfa7e8e0fe` | `86` | `14` | `6` | `6` | `12 / 0 / 0 / 12` | `0 / 12` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |

**Negative controls (denominator eksplisit, total `383` kandidat):**

| Distribusi Negatif | `MKB promoted / candidates` | `MKB rejected` | `MKB FDR` | `Simple Assoc promoted / candidates` | `Simple Assoc FDR` |
|---|---:|---:|---:|---:|---:|
| `contradictory_evidence` | `0 / 5` | `5` | `0.000000` | `5 / 5` | `1.000000` |
| `insufficient_sample_diversity` | `0 / 5` | `5` | `0.000000` | `0 / 5` | `0.000000` |
| `misleading_temporal` | `0 / 5` | `5` | `0.000000` | `5 / 5` | `1.000000` |
| `random_noise` | `0 / 358` | `147` | `0.000000` | `153 / 358` | `0.427374` |
| `spurious_correlation` | `0 / 10` | `10` | `0.000000` | `10 / 10` | `1.000000` |
| **TOTAL** | **`0 / 383`** | **`172`** | **`0.000000`** | **`173 / 383`** | **`0.451697`** |

---

## AUDIT D — Multi-Hop Reasoning (9/9 PASS)

Seluruh skenario dieksekusi langsung melalui `test_phase1_1_7_audit` (Release AVX2, Scalar, dan Sanitizer):

| # | Check | Skenario | Status |
|---:|---|---|:-:|
| 1 | `s1_1hop` | Retrieval satu hop | PASS |
| 2 | `s2_2hop_composition` | Komposisi dua hop | PASS |
| 3 | `s3_3hop_transitive` | Inferensi transitif tiga hop | PASS |
| 4 | `s4_4hop_bounded` | Inferensi empat hop terbatas (bounded) | PASS |
| 5 | `s5_missing_intermediate` | Konsep perantara hilang (harus berhenti) | PASS |
| 6 | `s6_contradictory_relation` | Relasi bertentangan (deteksi konflik) | PASS |
| 7 | `s7_ambiguous_relation_and_agent_abstention` | Relasi ambigu + abstensi agen (`mkb_ambiguity_abstention`) | PASS |
| 8 | `s8_incorrect_intermediate_pruned_and_blocked` | Intermediate salah / non-transitif dipangkas & diblokir | PASS |
| 9 | `s9_ood_relation_unknown` | Relasi out-of-distribution (`target_rel_type` guard) | PASS |

---

## AUDIT E — Continual Learning & Long-Horizon Memory Stability

### E.1 — 10 Skenario CL + MKB (`test_phase1_1_7_audit`, `audit_1_1_7_results.json`)

- Seluruh 10/10 check PASS: `e1_new_learning_converges`, `e2_retention_after_task2`, `e3_repeated_learning_no_concept_explosion`, `e8_catastrophic_forgetting_controlled_after_3_tasks` (`forgetting_mse_t1_after_t3 = 0.061657`), `e4_conflict_detected_and_deferred`, `e5_wrong_concept_correction_restores_accuracy`, `e6_agent_rule_revision_and_discovery_active`, `e7_post_update_retrieval_uses_updated_target`, `e9_bounded_container_growth_10k_steps`, `e10_long_horizon_heap_and_aligned_plateau_5k_10k`.
- Nilai 5k→10k pada `audit_e`: `plateau_uord_delta = -58432`, `plateau_aligned_delta = -7680`, `concepts = 9`, `experiences = 303`, `cl_bank = 384`, `dam_patterns = 4096`. *(Lihat pengungkapan nama kunci legacy `*_2k_6k`/`*_6k` di Audit A.)*

### E.2 — Stabilitas Memori 10.000 Langkah (`c2_memory_stability.json`)

Pengukuran memisahkan init (`t=0`), warm-up (`0→1k`), post-warmup (`1k→2.5k`, `2.5k→5k`), dan plateau panjang (`5k→10k`) pada `MemoryTracker AlignedBuffer`, `glibc mallinfo2 uordblks/fordblks`, `VmRSS KiB`, serta ukuran container logis.

| Workload | `warmup_0_1k_uord` | `post_1k_2.5k_uord` | `post_2.5k_5k_uord` | `plateau_5k_10k_uord` | `plateau_5k_10k_aligned` | `vmrss_kb` @10k | `concepts` / `exp` / `rels` / `cl_bank` / `dam` @10k | `plateau_bounded` |
|---|---:|---:|---:|---:|---:|---:|---|:-:|
| `mkb_conflict_churn_10k` | `2160` | `0` | `0` | `0` | `0` | `10552` | `2 / 0 / 1 / 0 / 0` (`mkb_ram = 4280 B`) | `true` |
| `agent_mkb_on_10k` | `1756160` | `1290928` | `1195664` | `-27216` | `-128` | `18080` | `8 / 299 / 8 / 384 / 4096` (`mkb_ram = 108016 B`) | `true` |
| `agent_high_hyp_conflict_10k` | `1874464` | `1757008` | `1227328` | `-18320` | `0` | `17588` | `8 / 323 / 8 / 384 / 4096` (`mkb_ram = 115888 B`) | `true` |

### E.3 — Efek Perbaikan `has_unowned_mkb_match`

Pada uji `parity_populated_*`, jumlah konsep dan relasi MKB turun dari **`28` konsep / `26` relasi / `34` pengalaman** (baseline historis `logs/phase1_1_6/parity_populated_avx2.json`) menjadi **`19` konsep / `17` relasi / `33` pengalaman** (9 konsep/relasi bayangan duplikat tereliminasi), dengan `input_digest`, `init_digest`, `similarity_digest`, `multihop_digest`, dan `discovery_digest` tetap **100% identik**.

> **Batasan cakupan memori:** Counter `uordblks`, `AlignedBuffer`, dan `VmRSS` hanya mencakup alokasi heap dalam proses dan horizon 10k langkah. Zero leak secara formal hanya diuji pada jalur yang dieksekusi oleh **LeakSanitizer (LSan)** di 5 biner sanitizer (0 error), bukan pembuktian matematis bebas leak untuk seluruh kombinasi input tak terbatas.

---

## AUDIT F — Cross-Backend Determinism & Parity (`AVX2` vs `Scalar -mno-avx2`)

### F.1 — `audit_1_1_7_parity_avx2.json` vs `audit_1_1_7_parity_scalar.json` (**100% Bit-Identical**)

| Digest | AVX2 | Scalar (`-mno-avx2`) | Match |
|---|---|---|:-:|
| `all_finite` | `true` | `true` | YES |
| `linalg_digest` | `0x0805851663f9529a` | `0x0805851663f9529a` | YES |
| `mkb_store_digest` | `0x4ebf7296f365b738` | `0x4ebf7296f365b738` | YES |
| `rule_discovery_digest` | `0x7de9ba1435c16fab` | `0x7de9ba1435c16fab` | YES |
| `multihop_digest` | `0x7ae7e5153d42a242` | `0x7ae7e5153d42a242` | YES |
| `agent_pred_digest` | `0x1ce3314f7dad9a01` | `0x1ce3314f7dad9a01` | YES |
| `agent_dec_digest` | `0x1143013d8447df21` | `0x1143013d8447df21` | YES |

### F.2 — `parity_populated_avx2.json` vs `parity_populated_scalar.json` (**100% Bit-Identical**)

MKB terisi penuh: `concepts = 19`, `relations = 17`, `experiences = 33`, `active_discovered_rules = 1`.

| Digest | AVX2 | Scalar (`-mno-avx2`) | Match |
|---|---|---|:-:|
| `input_digest` | `0x107b36086cd3b350` | `0x107b36086cd3b350` | YES |
| `init_digest` | `0xb014eacc32fa8b3a` | `0xb014eacc32fa8b3a` | YES |
| `linalg_digest` | `0x71dbb2ce69acc86a` | `0x71dbb2ce69acc86a` | YES |
| `similarity_digest` | `0x45667ad34c137860` | `0x45667ad34c137860` | YES |
| `multihop_digest` | `0xf59eee035011f8e4` | `0xf59eee035011f8e4` | YES |
| `discovery_digest` | `0xbd3149003ddecdfa` | `0xbd3149003ddecdfa` | YES |
| `agent_prediction_digest` | `0xd26ff8d04cbda904` | `0xd26ff8d04cbda904` | YES |
| `agent_decision_digest` | `0x2663714b1a8b66e7` | `0x2663714b1a8b66e7` | YES |

*Catatan dibanding baseline historis `logs/phase1_1_6/parity_populated_avx2.json`:* `agent_prediction_digest` dan `agent_decision_digest` berubah dari `0xe6db0307ae934e6b` / `0x11b31ad2da2908a2` (saat `concepts=28, rels=26, exp=34`) menjadi `0xd26ff8d04cbda904` / `0x2663714b1a8b66e7` (saat `concepts=19, rels=17, exp=33`) karena perbaikan `has_unowned_mkb_match`.

### F.3 — Regression Parity Phase 1.1.4 & 1.1.5

- `phase1_1_4_repaired_discovery.json`: bit-for-bit identik dengan `logs/phase1_1_6/phase1_1_4_repaired_discovery.json`.
- `phase1_1_5_backend_parity_lab` (dijalankan di scratch terisolasi): digest bit-for-bit identik dengan baseline historis `logs/phase1_1_5/parity_avx2.json` (`linalg=0x787aebc6dd9f5b12`, `agent_mkb_off=0x36b6219fb8f1be67`, `agent_mkb_on=0x36b6219fb8f1be67`, `discovery=0x214c3e4b746547c4`).
- **Platform Terbuka:** ARM64/NEON **belum divalidasi** karena keterbatasan lingkungan `x86_64`.

---

## AUDIT G — Global Regression & Sanitizer Matrix

### G.1 — `verify_runner.py` (`verification_manifest_1_1_7.json`, total 61 shards)

Build Release AVX2 menggunakan `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2 -Iinclude`.

| Suite | PASS | FAIL | TIMEOUT | OTHER | Keterangan |
|---|---:|---:|---:|---:|---|
| `unit` | 12 | 0 | 0 | 0 | `stage1_math`, `stage1_reliability`, `stage2_contracts`, `stage3_neural`, `exp_stage3_lab`, `stage4_memory`, `stage5_reasoning`, `stage6_simulation`, `stage8_integration`, `v2_adaptive`, `diagnostics`, `stage2_3_regressions` |
| `stage6` | 4 | 0 | 0 | 0 | `6_1_active_memory`, `6_1_hardening`, `6_2_continual_learning`, `6_2_integrity_repair` |
| `stage6_3` | 2 | 0 | 0 | 0 | `6_3_reasoning`, `6_3_1_hardening` |
| `stage6_3_2` | 1 | 0 | 0 | 0 | `6_3_2_closed_loop` |
| `stage6_4` | 4 | 0 | 0 | 0 | `6_4_multihop_transfer`, `6_4_1_structural_transfer`, `6_4_2_causal_validation`, `6_4_2_1_validity` |
| `stage6_5` | 1 | 0 | 0 | 0 | `6_5_validation` |
| `phase0` | 1 | 0 | 0 | 0 | `phase0_p0_closure` (30/30 check) |
| `phase1` | 4 | 0 | 0 | 0 | `phase1_mkb`, `phase1_1_2_safety`, `phase1_1_6_closure`, `phase1_1_7_audit` (`45.0689s`) |
| `scalar` (`-mno-avx2`) | 20 | 0 | 0 | 0 | Seluruh 20 shard termasuk `scalar_phase1_1_7_audit` |
| `debug` (`-O0 -g3`) | 11 | 0 | **1** | 0 | `debug_phase1_1_7_audit` **TIMEOUT** pada `302.2446s` (loop 10k langkah tanpa optimisasi) |
| **TOTAL** | **60** | **0** | **1** | **0** | 0 assertion failure di seluruh 61 shard |

### G.2 — ASan + UBSan + LSan (`sanitizers_1_1_7.txt`)

Dijalankan dengan `ASAN_OPTIONS=detect_leaks=1:symbolize=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`:

| Biner Sanitizer | Hasil | ASan/UBSan/LSan Errors |
|---|---|---:|
| `test_phase1_1_7_audit` | `passed=29 failed=0` | `0` |
| `test_phase1_1_6_closure` | `passed=23 failed=0` | `0` |
| `test_phase1_1_2_safety` | `passed=55 failed=0` (`off_sym_promos=1`, `off_mkb_concepts=0`) | `0` |
| `test_phase1_mkb` | `ALL PHASE 1 / 1.1 MKB TESTS PASSED.` | `0` |
| `test_phase0_p0_closure` | `30 passed, 0 failed` | `0` |

### G.3 — Portabilitas CWD

- `test_stage6_2_integrity_repair` dijalankan dari CWD terisolasi (`/tmp/rq_s62_cwd`): **40/40 PASS** (`source_fp_16 = 838171fd797c8e27`).

---

## AUDIT H — Architectural Integration & Inventaris 30 Modul `redqueen/src/`

Alur kognitif utama terverifikasi di `red_queen_agent.cpp` dan subsistem terkait:

`Experience → Memory (Working Memory / DAM / MKB) → Concept Representation → Retrieval → Multi-Hop & Hypothesis Reasoning → Prediction → SkillGate / Decision → Outcome → Feedback → Continual Learning & Rule Revision`

| Subdirektori | Modul `.cpp` (30 total) | Peran & Status Integrasi |
|---|---|---|
| `control/` (1) | `cognitive_controller.cpp` | Terintegrasi dalam loop orkestrasi agen & kontrol kebijakan kognitif. |
| `diag/` (3) | `diagnostics.cpp`, `replay.cpp`, `state_inspector.cpp` | Terintegrasi untuk replay, inspeksi state, dan verifikasi regresi. |
| `engine/` (2) | `procedural_gating.cpp`, `red_queen_agent.cpp` | Jalur kognitif utama; mengoordinasikan MKB coupling (opt-in default `false`), gating ambiguitas, dan `SkillGate`. |
| `learning/` (1) | `continual_learning.cpp` | Terintegrasi dengan bank memori terbatas (`cl_bank = 384` @10k) dan kontrol catastrophic forgetting. |
| `math/` (1) | `linalg.cpp` | Kernel aljabar linier AVX2/Scalar dengan paritas bit-identik. |
| `memory/` (2) | `associative_memory.cpp`, `working_memory.cpp` | DAM (`4096` pola terikat @10k) dan Working Memory terintegrasi dalam pipeline agen. |
| `mkb/` (9) | `mkb_bitstream.cpp`, `mkb_bridge.cpp`, `mkb_char_codec.cpp`, `mkb_cognitive_engine.cpp`, `mkb_concept_store.cpp`, `mkb_decoders.cpp`, `mkb_efficiency.cpp`, `mkb_number.cpp`, `mkb_rule_discovery.cpp` | Subsistem MKB lengkap: codec/bitstream/CRC/SHA-256, angka biner dual-rep, concept store, decoder bebas-teks, engine multi-hop/konflik/ambiguitas, discovery/withdrawal aturan observasional, bridge agen, dan benchmark efisiensi. |
| `neural/` (3) | `cfc_cell.cpp`, `eprop_rnn.cpp`, `predictive_coding.cpp` | Subsistem neural non-Transformer aktif pada prediksi & pembaruan online. |
| `reasoning/` (6) | `hypothesis_engine.cpp`, `math_processor.cpp`, `mechanism_synthesizer.cpp`, `multi_hop_reasoner.cpp`, `structural_transfer.cpp`, `vsa_reasoning.cpp` | Terintegrasi dalam penalaran hipotesis, transfer struktural, VSA (sinkron konflik dua arah dengan MKB), dan multi-hop. |
| `simulation/` (2) | `novel_env_generator.cpp`, `world_model.cpp` | Generator lingkungan sintetis & model dunia untuk evaluasi closed-loop dan perencanaan. |

---

## Jawaban Eksplisit atas 6 Pertanyaan Penutup

1. **Apakah hasil Phase 1.1.2–1.1.6 dapat direproduksi?**
   Ya pada platform `x86_64` — seluruh shard Release AVX2, Scalar (`-mno-avx2`), dan Sanitizer berjalan ulang dan cocok dengan manifest, serta output `phase1_1_4_repaired_discovery.json` dan `phase1_1_5_backend_parity_lab` bit-for-bit identik terhadap baseline historis. Pengecualian: arsip biner Phase 0 tidak ada di repo, ARM64/NEON tidak tersedia, dan `debug_phase1_1_7_audit` (`-O0`) timeout di 300s.
2. **Apakah implementasi sesuai klaim laporan?**
   Ya dengan catatan koreksi batas klaim yang tegas: `MkbRuleDiscoveryEngine` adalah penemuan komposisi observasional (bukan kausalitas intervensional penuh); `audit_e` menyimpan nilai 5k→10k dalam nama kunci JSON lama `*_2k_6k`/`*_6k`; dan `sanitizers_1_1_7.txt` memuat 60 baris awal yang tumpang-tindih sebelum eksekusi penuh baris 61–165.
3. **Apakah integrasi kognitif bebas regresi?**
   Ya pada seluruh suite yang selesai dieksekusi: 60/60 shard selesai = PASS (0 FAIL), 5/5 biner sanitizer = PASS (0 error ASan/UBSan/LSan), dan `test_stage6_2_integrity_repair` dari `/tmp` = 40/40 PASS.
4. **Apa keterbatasan dan blocker yang masih terbuka?**
   (a) Tidak ada arsip biner/source Phase 0 untuk perbandingan paritas live.
   (b) Tidak ada perangkat/toolchain ARM64/NEON.
   (c) `debug_phase1_1_7_audit` melebihi timeout 300s pada build `-O0 -g3`.
   (d) Pengujian memori baru mencakup horizon 10k langkah pada workload sintetis; generalisasi belum diuji di luar graf/lingkungan terstruktur.
5. **Apakah ditemukan kecerdasan palsu, jawaban hardcode, atau jalan pintas?**
   Tidak pada jalur validasi utama. `override_mkb_target` dan `override_mkb_contradiction` terbukti hanya ada sebagai hook ablasi opsional (default `false`) yang **tidak** digunakan pada validasi 1.1.6 maupun 1.1.7; baseline memorisasi benar-benar dihitung (menghasilkan `heldout_pair_acc = 0.0`, `mem_TP = 0`); 5 seed menghasilkan 5 `dataset_fp` berbeda; dan negative controls menghasilkan `0/383` false promotion dibanding `173/383` oleh asosiasi sederhana.
6. **Rekomendasi kesiapan fase berikutnya (tanpa memulai Phase 1.2 atau Phase 2):**
   Secara teknis untuk target `x86_64`, fondasi RQ-UCA Phase 1.1.x telah lolos audit reprodusibilitas dan integrasi dengan dua blocker lingkungan/arsip dan satu timeout debug `-O0`. Sebelum menandai gerbang sebagai `COMPLETE` penuh, disarankan: (1) menambahkan profil parameter horizon lebih ringan khusus build `-O0` atau menaikkan timeout shard debug, (2) mengarsipkan referensi Phase 0 ter-pin bila ingin paritas biner historis, dan (3) menjalankan verifikasi lintas-arsitektur ARM64/NEON pada runner yang mendukungnya.

---

## Indeks Artefak & Checksum SHA-256 (`redqueen/logs/phase1_1_7/`)

| File | SHA-256 |
|---|---|
| `audit_1_1_7_parity_avx2.json` | `7e2c5c6bc9a348f8b6b28c3541713a099c9b6f875fce945a39e8a0f1aa90e604` |
| `audit_1_1_7_parity_scalar.json` | `0180e14781cb16dd6045c011e1eb7043d254b87f66c5a43d33c4b6c8950e85b0` |
| `audit_1_1_7_results.json` | `c12a721f029d14d4955eff3a2ce67f570675ad3287bb5e8eead635db538ecba5` |
| `b1_native_mkb_causal.json` | `213a7551c94f35d2e67a140d41c7fead11f6eea54e73667986c5f6234e88c85b` |
| `c2_memory_stability.json` | `fe2da46dc4b9225ac9f282b1e6b549ef5d21476721b73fb30c4b7e1065ea091d` |
| `parity_populated_avx2.json` | `6e92641bdddc2a3e40346df0d6ac4ab17277458082131d953c89657e59772a24` |
| `parity_populated_scalar.json` | `89d36896c73a64e05a3f89282ad1e92906c87a08bc36ffd19234cf50e8897174` |
| `phase1_1_4_repaired_discovery.json` | `29b7009ea5b0e0c3c46c63bb56ceaef924c73988d92d0c5810843bfba9c531c7` |
| `sanitizers_1_1_7.txt` | `b2d8ed8ae606bb803669d24d09219f65a15c9331943b2806c531e24324cbb856` |
| `verification_manifest_1_1_7.json` | `5b5b93e25d606fc601cc968a06649bf6f913aebd1df4783d241e6f50d899950c` |
