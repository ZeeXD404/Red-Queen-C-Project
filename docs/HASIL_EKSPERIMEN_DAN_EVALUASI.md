# Laporan Rekayasa & Evaluasi Jujur Red Queen — Open-Ended Cognitive Evolution & Reliability Engineering

Semua metrik di bawah berasal langsung dari eksekusi aktual pada lingkungan verifikasi (`g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`, plus `ASan + UBSan -O1 -g -fsanitize=address,undefined`). Tidak ada ambang uji yang diturunkan, tidak ada *task hint* domain, dan pemeriksaan `grep -rnIE '\b(pad|latch|wall)\b' redqueen/src redqueen/include` bersih (`CLEAN_DOMAIN_CHECK`).

---

## 1. Phase 0 — Source Audit & Baseline Sebelum Perubahan

### Komponen Adaptif vs Statis vs Batas Sumber Daya
- **Sudah adaptif**: `AdaptiveRepresentation` (pertumbuhan/pemangkasan dimensi laten + `expand_input_channel()` otonom berbasis korelasi residual), `PbwmController` (6 gain kontinu + `W_direct_cont_` + `W_trans_pred_` kausal TD(λ)), `DynamicCognitiveGraph` (spawning/pruning operator & modulasi aktif), `MathProcessor` (AST multivariat, makro, `LearnedOp`, 4-fold CV & GCV), `LatentWorldModel` (CfC-RSSM + CEM + graf topologi transisi episodik + `is_mode_dimension()`), `PredictiveCodingNetwork` (neurogenesis), `EpropRecurrentNetwork` (pruning/rewiring).
- **Batas sumber daya (dipertahankan sebagai konfigurasi, bukan batas kognitif permanen)**: `max_ram_bytes = 128 MB`, `max_wm_slots = 16`, `max_episodic_patterns = 4096`, `max_concept_prototypes = 256`, `max_meta_rep_dim = 24`, `max_strategies = 24`, `meta_max_operators = 16` (**kini configurable di `RedQueenConfig`**), `meta_max_auto_raw_expansions = 4` (**kini configurable di `RedQueenConfig`**), `kMaxGraphNodes = 260`, `kMaxHazardSamples = 200`, `max_macros = 12`, `max_ops = 8`.
- **Batas kognitif nyata yang masih statis**: `kNumCognitiveGains = 6`, `num_hubs = 6`, enum `SymNode::Op` untuk keluarga primitif dasar AST, serta enum `LearningObjectiveKind` 6 kasus (kini dilengkapi generator `DynamicObjective` terbuka di luar enum!).

### Baseline Sebelum Perubahan (Terekam Terpisah)
| Suite | Exit Code | Hasil Baseline |
|---|---|---|
| `stage1..6`, `stage8`, `v2_tests` (9/9), `stage7` (10/10) | `0` | **ALL PASS**, `7389.48 ms`, `live_bytes=0`, `exact_repro=True` |
| `stage11_cognitive_audit 202611` | `1` | `202611`: **8/8 PASS**; `202612`: **6/8** (`exp_11_5`, `exp_11_8`) |
| `reengineering_lab --quick` | `0` | **6/7 PASS**: `exp_c` **3/5 FAIL** (`mean=0.038289`), `exp_d` **3/4 PASS** (`mean=-35.1446 ± 16.6213`, `seed=5026 ret=-61.3774`), `exp_g` **5/6 PASS** (`mean=-18.3913`, `seed=103 dist=2.20186`) |

---

## 2. Ringkasan Implementasi Incremental

1. **Phase 1 — Autonomous Planning Reliability (`world_model.cpp`, `red_queen_agent.cpp`)**
   - `LatentWorldModel::plan_graph_waypoints()`: menambahkan risiko segmen `estimate_segment_risk()` langsung ke bobot sisi graf dan **perbandingan multi-rencana (2-route diverse Dijkstra)** dengan mempenalti sisi paling berisiko pada rute pertama lalu memilih rute dengan skor risiko empiris terendah.
   - `RedQueenAgent::deliberate_step()`: menghentikan sub-tujuan kontinu segera saat `sharp_neg_reward` terjadi (`subgoal_active_steps_ >= 1`), mencatat lokasi observasi berbahaya ke `stalled_subgoals_` (batas ditingkatkan `8 -> 12`), serta menambahkan penjaga `near_clear_goal` (`goal_dist < 0.72 && risk < 0.5`) dengan horizon pendek (`h=4`) agar drift RSSM tidak melempar agen menjauh setelah mencapai tujuan.
2. **Phase 3 — Autonomous Objective Generation (`red_queen_agent.hpp`, `red_queen_agent.cpp`)**
   - Menambahkan `DynamicObjective` (di luar enum 6 kasus `LearningObjectiveKind`) yang dibangkitkan dari bukti aktual (`ExplainInteraction(x_i,x_j)`, `BypassFailureRegion(n)`, `ValidateRevisedLaw(rev)`, `ExpandLatentSubspace(dim)`, `ReduceTransitionEntropy(nodes)`), diprioritaskan berdasarkan nilai informasi, dan **dievaluasi efektivitasnya** (`uncertainty_after < 0.92 * uncertainty_before`).
3. **Phase 4 — Open-Ended Mechanism Discovery Lifecycle & Configurable Limits (`math_processor.hpp/.cpp`, `red_queen_agent.hpp/.cpp`)**
   - Menambahkan `MechanismRecord` (`MathProcessor`) dan `AgentMechanismRecord` (`RedQueenAgent`) berisi `structural_desc`, `rationale`, `trigger_condition`, `baseline_score`, `validated_score`, `accepted`, dan `retained` (termasuk status *rejected/pruned* saat `LearnedOp` gagal melewati uji CV atau operator topologi dipangkas).
   - Menolak makro bersarang redundan (`tanh(sin/cos/tanh)`, `sin/cos(sin/cos)`, ukuran dibatasi `3..7`, penalti instabilitas `<= 1.8`) dan menambahkan deteksi ketidakcukupan `under_decomposed` (`terms.size() <= 1 && mse > 0.025 * var_y`).
   - Menjadikan `meta_max_operators` dan `meta_max_auto_raw_expansions` parameter konfigurasi di `RedQueenConfig`.
4. **Suite Evaluasi Baru (`redqueen/experiments/open_ended_eval.cpp`, `Makefile`)**
   - 4 eksperimen independen dengan pemisahan *train/unseen*, baseline, ablasi, dan log JSON (`redqueen/logs/open_ended_eval.json`): `exp_u1_unseen_diagonal_corridor`, `exp_u2_novel_operator_lifecycle`, `exp_u3_objective_and_channel_evolution`, dan `exp_u4_composite_unseen_problem`.

---

## 3. Hasil Pengujian Lengkap (Sesudah Perubahan)

| Suite / Perintah | Exit Code | Status | Catatan Terukur |
|---|---:|---|---|
| Clean build + `stage1..6`, `stage8` | `0` | **PASS** | `-Wall -Wextra -Wpedantic -Werror`, `live_bytes=0` |
| `v2_tests` (`test_v2_adaptive`, 9 uji) | `0` | **PASS** | `causal_g0=0.993832` vs `iid_g0=0.00176898`, `raw_dim=19->22`, `live_bytes=0` |
| `stage7` (`red_queen_lab` + `verify_lab_logs.py`) | `0` | **10/10 PASS** | `8315.64 ms`, `peak_tracked=588.3 KB`, `VmRSS=7696 KB`, `exact_repro=True`, `live_bytes=0` |
| `make -C redqueen sanitize` (ASan + UBSan) | `0` | **PASS** | `0` error ASan/UBSan/leak, `live_bytes=0` |
| **`reengineering_lab --full` (5/10/20 seed)** | **`0`** | **7/7 PASS** | `TotalComputeMs=141593`, `ExactBitIdentical=true`, `PeakTrackedKB=4724.06`, `MaxVmRSS_KB=13936`, `live_bytes=0` |
| `stage11_cognitive_audit 202611` | `1` | **8/8 (202611), 6/8 (202612)** | `18716.3 ms`, `ExactBitIdentical=true`, `PeakTrackedKB=6523.88`, `VmRSS_KB=19076`, `live_bytes=0` |
| `open_ended_eval` (suite baru) | `1` | **2/4 PASS** | `27444.2 ms`, `PeakTrackedKB=4409.88`, `VmRSS_KB=11168`, `live_bytes=0` |

### Perbandingan Sebelum vs Sesudah (`reengineering_lab --full`)
| Eksperimen | Sebelum (Baseline) | Sesudah | Perubahan Terukur |
|---|---|---|---|
| `exp_a_strategy_emergence` (5 seed) | `5/5 PASS` (`0.6977`) | **`5/5 PASS`** (`0.6900 ± 0.0636`) | Stabil (`base=0.3060`) |
| `exp_b_rep_growth` (5 seed) | `5/5 PASS` (`2->12`, `adapt=0.4364 > 0.4297`) | **`5/5 PASS`** (`2->12`, `adapt=0.3982 < 0.4297`) | Jujur: utilitas adaptif sedikit turun kali ini |
| **`exp_c_hypothesis_discovery` (5 seed)** | **`3/5 FAIL`** (`mean=0.0383`) | **`4/5 PASS`** (**`mean=0.0185 ± 0.0331`**) | **OOD MSE >2x lebih baik!** (8.7x vs `no_macro`, 34.3x vs `poly1D`; hanya `4113` `0.0843`) |
| **`exp_d_autonomous_subgoals` (10 seed)** | `7/10` (`-29.28 ± 14.79`; quick `-35.14`) | **`7/10 PASS`** (**`-19.02 ± 8.10`**) | **+10.26 poin lebih tinggi, std hampir turun separuh!** 10/10 seed mengalahkan `greedy=-41.31`! |
| `exp_e_temporal_metacognition` (10 seed) | `10/10 PASS` (`2.03`) | **`10/10 PASS`** (`2.03 ± 0.0`) | Stabil (`bandit=-0.18`) |
| `exp_f_honest_transfer` (10 seed) | `10/10 PASS` (`0.0223`) | **`10/10 PASS`** (`0.0223 ± 0.0174`) | Stabil (`scratch=1.0951`) |
| `exp_g_20seeds_unseen` (20 seed) | `17/20 PASS` (`-19.94`, `latch=1.000`) | **`17/20 PASS`** (`-19.94 ± 4.40`, `latch=1.000`) | **20/20 `latch=1`** (`no_sub=-122.56`, `greedy=-325.06`) |

### Hasil Suite Unseen Baru (`open_ended_eval`)
| Eksperimen | Seed | Pass Rate | Mean ± Std | Baseline / Ablasi | Status |
|---|---|---|---|---|---|
| `exp_u1_unseen_diagonal_corridor` (45° baru) | 5 | `3/5` (`0.60`) | `-39.11 ± 11.09` | `no_sub=-52.56` / `greedy=-24.65` | **FAIL** *(mengalahkan `no_sub` +13.45 poin, `seed=8137` `h=0`)* |
| `exp_u2_novel_operator_lifecycle` (bump+wave) | 5 | `3/5` (`0.60`) | `0.2273 ± 0.2149` | `poly1D=0.6713` | **FAIL** *(`16/16` record tersimpan; `min=0.00036`, gagal di `8282`/`8364`)* |
| `exp_u3_objective_and_channel_evolution` | 5 | **`5/5` (`1.00`)** | `26.0 ± 4.52` dyn objs | `effective=18.0`, `mech=3.2` | **PASS** |
| `exp_u4_composite_unseen_problem` | 5 | **`5/5` (`1.00`)** | `0.0931 ± 0.0392` | `frozen_abl=0.3969` | **PASS** |

---

## 4. Bukti Terukur Open-Ended Mechanism Discovery

- **`exp_u3` & `test_v2_adaptive`**: agen mendeteksi saturasi dimensi laten + residual kuadran-XOR tinggi, menghitung korelasi pasangan observasi, memanggil `expand_representation_channels(1)` (`raw_dim: 19 -> 22`), mencatat `AgentMechanismRecord` (`tanh(obs[i] * obs[j])`, `|corr|>0.25`, `accepted=true`), lalu membentuk `DynamicObjective` `ExplainInteraction(xi,xj)` — rata-rata **`26` objektif dinamis per seed**, **`18` di antaranya terbukti menurunkan ketidakpastian nyata (`effective=true`)**.
- **`exp_c` & `exp_u2`**: `MathProcessor` memvalidasi/menolak makro dan `LearnedOp` terhadap CV/stabilitas struktur dan merekam alasan pemicu serta skor sebelum/sesudah di `discovery_records()` (mis. `16/16` record terstruktur pada `exp_u2`, penurunan OOD MSE `exp_c` dari `0.0383 -> 0.0185`).

---

## 5. Keterbatasan Jujur & Rekomendasi Tahap Berikutnya

1. **`exp_11_5` seed `202612`**: masih `0.5129` vs `fast 0.5473` (`fast_on_nov=0.861`). *Rekomendasi*: tingkatkan diskriminasi novelty/familiarity di ruang fitur kebijakan kontinu tanpa *gate* keras.
2. **`exp_11_8` seed `202612`**: agen sudah menemukan `(-0.8141, 0.8051)` tepat `0.095` dari pusat `(-0.8136, 0.9004)`, tetapi `stage11` memotong navigasi lebih awal (`ds < 0.55`). Tidak diubah demi integritas benchmark.
3. **`exp_u1` (45° barrier) & `exp_u2` (Gaussian bump OOD)**: pada `exp_u1`, *greedy* melewati band lunak lebih cepat karena rasio biaya-detour; pada `exp_u2`, 2/5 seed gagal mengekstrapolasi puncak lokal `exp(-2.5*(x2-0.4)^2)` secara presisi.
4. **Primitif simbolik & `kNumCognitiveGains = 6`**: `SymNode::Op` masih enum tetap dan kanal gain kognitif masih `6D`; penelitian selanjutnya perlu memperluas komposisi operator berbasis graph/differentiable basis serta *open-ended channel allocation* pada controller.
5. **Bukan AGI**: seluruh kemajuan di atas adalah peningkatan reliabilitas, kalibrasi, dan *compositional discovery* yang terukur, bukan kesadaran atau pemahaman bahasa alami bebas.
