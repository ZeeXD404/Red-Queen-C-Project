# Laporan Eksperimen & Evaluasi Jujur Red Queen (`/redqueen/`) — Phase Next

Semua angka di bawah ini diambil langsung dari eksekusi aktual pada lingkungan verifikasi (`g++` C++20 `-O2 -Wall -Wextra -Wpedantic -Werror -mavx2 -mfma`, plus ASan + UBSan `-O1 -g -fsanitize=address,undefined`). Tidak ada ambang uji yang diturunkan, tidak ada *task hint* yang ditambahkan, dan pemeriksaan `grep -rnIE '\b(pad|latch|wall)\b' redqueen/src redqueen/include` bersih (`CLEAN_DOMAIN_CHECK`).

---

## 1. Status Build, Unit Test, Regression Suite & Sanitizer

| Suite | Hasil | Catatan Terukur |
|---|---|---|
| `stage1..stage6`, `stage8` | **ALL PASS** | `live_bytes = 0` di seluruh tahap |
| `v2_tests` (`test_v2_adaptive`, **9 uji**) | **ALL PASS** | `AdaptiveRepresentation` `2->7`, `TD(lambda)` `g0=0.979331` vs bandit `0.0395961`, `Multivariate MathProcessor` `MSE=1.0972e-09` (`macros=2`), `structural_plasticity` `188/240`, `pc_hid=4->8`, `concepts=80`, `raw_dim=20->22`, `graph_ops=3`, `learned_op_err=0.0087629`, **`causal_g0=0.993832` vs `iid_g0=0.00176898`**, **CV inadequacy & macro/op index immutability** (`cv_mse=4.59907e-09`, `macros=12`), **episodic graph planner** (`nodes=13, edges=14, risk_blocked=37.2973 > clear=0, wps=10`), **autonomous runtime channel expansion** (`raw_dim=19->22, expansions=3, active_rep=8`), `live_bytes=0` |
| `stage7` (`red_queen_lab` + `verify_lab_logs.py`) | **10 / 10 PASS** | `compute = 9409.58 ms`, `peak_tracked = 588.3 KB`, `VmRSS = 8208 KB`, `exact_repro = True`, `live_bytes = 0` |
| `sanitize` (`test_v2_adaptive_san`, ASan + UBSan) | **PASS** | `0` error ASan/UBSan, seluruh 9 uji lolos, `live_bytes = 0` |

---

## 2. Hasil `stage11_cognitive_audit` (Seed `202611` & Multi-Seed `202612`)

Eksekusi terakhir: **`8/8 PASS` pada seed `202611`**, `TotalCompute = 20416.6 ms`, `ExactBitIdentical = true`, `MultiSeed = false`, `PeakTrackedKB = 6523.88`, `VmRSS_KB = 19608`, `live_bytes = 0`, **exit code `1` (jujur karena 2 gagal pada seed `202612`)**.

| Eksperimen | Seed `202611` | Seed `202612` | Keterangan Jujur |
|---|---|---|---|
| `exp_11_1_concept_formation` | **PASS** | **PASS** | `purity=1`, `minted_concepts=4`, `vsa_vocab=5`, `unseen_mse=0.00744736` |
| `exp_11_2_autonomous_reasoning` | **PASS** | **PASS** | `falsif=2`, `rev=5`, `rev_frac=0.00444444`, `p1_sym=true`, `p2_sym=true`, `auto_mse=0.00073078` vs `poly_only=0.0207581` vs `nn=0.0348682` |
| `exp_11_3_goal_directed_planning` | **PASS** | **PASS** | `202611`: `subgoal_ret=-15.9661` (`hits=0`, `dist=0.319536`) vs `greedy=-41.4324` (`hits=4`) vs `no_sub=-42.9733` |
| `exp_11_4_cross_domain_generalization` | **PASS** | **PASS** | `vsa_zero_shot_acc=1`, `ode_transfer_mse=0.0064895` vs `scratch=0.362136` (`gain=55.8034x`) |
| `exp_11_5_metacognition` | **PASS** | **FAIL** | `202611`: **`meta_util=0.609789 > fast=0.543485 > rand=0.375884 > heavy=0.17287`** (`fast_on_fam=0.908`, `fast_on_nov=0.000`). `202612`: `meta_util=0.512943` vs `fast=0.54734` (`fast_on_fam=0.988`, `fast_on_nov=0.861`) — masih belum konsisten di semua seed karena kebijakan kontinu online terkadang salah mengklasifikasikan novel ke fast pada horizon pendek. |
| `exp_11_6_spiking_integration` | **PASS** | **PASS** | `spiking_acc=1`, `no_spike_abl_acc=0.479167`, `w_spike=0.998824`, `fr=0.0188802`, `full_mse=0.0234554` vs `abl=0.866778` |
| `exp_11_7_targetless_learning` | **PASS** | **PASS** | `ss_unseen_next_mse=0.00721198` vs `frozen=0.526046`, `ss_steps=413`, `unsupervised_concepts=41` |
| `exp_11_8_unforeseen_strategy` | **PASS** | **FAIL** | `202611`: `rq_ret=-13.9348` (`latch=1`, `dist=0.558592`) vs `no_sub=-41.3362` vs `greedy=-351.309`. `202612`: menemukan `invented_sub=(-0.814081, 0.805136)` tepat **`0.095`** dari pusat target aktual `(-0.813551, 0.900447)`, tetapi `latch=0` semata karena pemotong awal sisi-pemanggil `stage11` (`ds < 0.55`) menghentikan navigasi sebelum titik tercapai (`0.805 - 0.55 = 0.255`). Tidak ada *overshoot hack* ditambahkan. |

---

## 3. Hasil `reengineering_lab --full` (Sweep Penuh 5/10/20 Seed)

Eksekusi terakhir: **`Passed = 6/7`**, `ExactBitIdentical = true`, `TotalComputeMs = 116124 ms`, `PeakTrackedKB = 4708 KB`, `MaxVmRSS_KB = 15496 KB`, `live_bytes = 0`.

| Exp | N Seed | Pass Rate | Mean ± Std `[min, max]` | Baseline | Ablasi | Status |
|---|---|---|---|---|---|---|
| `exp_a_strategy_emergence` | 5 | **100%** (`5/5`) | `0.697673 ± 0.064538` `[0.602, 0.779]` | `0.307479` | `no_disc=0.705368` | **PASS** |
| `exp_b_rep_growth` | 5 | **100%** (`5/5`) | `dim: 2 -> 12.0 ± 0.0` (`10` growth) | `2` | `fixed2D=0.429677` (`adapt=0.436360`) | **PASS** |
| `exp_c_hypothesis_discovery` | 5 | **60%** (`3/5`) | **`0.038289 ± 0.043877`** `[7.1e-11, 0.0989]` | `poly1D=0.634854` | `no_macro=0.161431` (`inadeq=0.40`) | **FAIL** *(ambang `0.80`)* |
| `exp_d_autonomous_subgoals` | 10 | **70%** (`7/10`) | **`-29.2787 ± 14.7871`** `[-61.38, -12.85]` | `greedy=-41.3115` | `no_sub=-75.8272` | **PASS** |
| `exp_e_temporal_metacognition` | 10 | **100%** (`10/10`) | `2.03 ± 0.0` `[2.03, 2.03]` | `rand=0.925` | `bandit=-0.18` | **PASS** |
| `exp_f_honest_transfer` | 10 | **100%** (`10/10`) | `0.022302 ± 0.017444` `[0.0069, 0.0566]` | `scratch=1.09507` | `scratch=1.09507` | **PASS** |
| `exp_g_20seeds_unseen` | 20 | **85%** (`17/20`) | **`-19.9353 ± 4.39695`** `[-31.62, -12.82]` | `greedy=-325.063` | `no_sub=-122.558` | **PASS** (`latch_rate=1.000`!) |

Rincian seed yang masih gagal pada `--full`:
- `exp_c`: `seed=4055` (`ood_mac=0.0988723`, `p1d=0.604629`, `macros=8`), `seed=4113` (`ood_mac=0.0843355`, `p1d=0.850962`, `macros=2`). Mean OOD MSE sudah `0.0383` (**4.2x lebih baik** daripada `no_macro` dan **16.6x lebih baik** daripada `poly1D`).
- `exp_d`: `seed=5026` (`-61.38` vs greedy `-42.14`, `dist=0.557`), `seed=5212` (`-33.23` vs `-40.58`, `dist=1.944`), `seed=5243` (`-47.40` vs `-40.43`, `dist=0.554`).
- `exp_g`: **20/20 seed (`100%`) berhasil memicu mode switch** (`latch_rate=1.000`); 3 seed melampaui ambang jarak akhir: `seed=103` (`ret=-21.76`, `dist=2.20`), `seed=113` (`ret=-24.73`, `dist=2.00`), `seed=114` (`ret=-15.82`, `dist=0.91`), semuanya tetap jauh mengungguli greedy (`-325` s.d. `-326`).

---

## 4. Peta Dependensi & Ringkasan Mekanisme Phase Next

```
RedQueenAgent::deliberate_step()
 ├── PredictiveCodingNetwork + EpropRecurrentNetwork + ContinuousTimeModel (3-way precision fusion)
 ├── DenseAssociativeMemory + ComplementaryLearningSystem + WorkingMemory (Go/NoGo + replay)
 ├── VsaReasoningEngine (concept binding & transition relations)
 ├── MathProcessor (multivariate AST + macro/learned-op library + 4-fold CV & GCV inadequacy)
 ├── LatentWorldModel (CfC-RSSM + CEM + Episodic Transition Topology Graph + Dijkstra planner)
 ├── AdaptiveRepresentation (latent growth/pruning + autonomous runtime expand_input_channel())
 ├── DynamicCognitiveGraph (active hub-and-operator routing + spawning/pruning)
 └── PbwmController (continuous 6D gains + W_direct_cont_ + causal W_trans_pred_ TD(lambda))
```

Perubahan arsitektural utama yang telah terintegrasi di loop kognitif:
1. **Metakognisi Kausal**: `W_trans_pred_` memisahkan dinamika kausal vs *i.i.d.*, `W_direct_cont_` mempercepat adaptasi konteks-ke-gain, kalibrasi akurasi jalur kausal (`mem_fam_acc_ema_`, `mem_nov_acc_ema_`, `neural_acc_ema_`), portofolio objektif berbasis *learning progress* (`obj_lp_ema_[7]`), dan modulasi aktif `cognitive_graph_.forward()`.
2. **Deteksi Ketidakcukupan Model & Integritas Indeks**: `ActiveHypothesis::eval_obs()` kini selalu menerima `macro_library_` dan `learned_operators_`; penghapusan `erase(begin())` pada pustaka makro/operator mencegah pergeseran indeks diam-diam; 4-fold CV + penalti DoF GCV + korelasi residual memicu pencarian lebih dalam; *1-opt unary polishing* merapikan ekspresi simbolik.
3. **Graf Topologi Transisi Episodik & Dijkstra**: Deteksi otomatis `is_mode_dimension()`, pembobotan autokorelasi `dim_weight()`, `SwitchCluster` terpusat tanpa *drift*, estimasi risiko segmen `estimate_segment_risk()`, antrean *waypoint* multi-tahap di `deliberate_step()`, dan pelewatan *waypoint mode-switch* yang sudah terpenuhi.
4. **Ekspansi Kanal Input Otonom Saat Runtime**: `RedQueenAgent::deliberate_step()` kini memantau saturasi dimensi laten + residual tinggi (`err_slow_ema_ > 0.08`) dan secara otonom memanggil `expand_representation_channels(1)` untuk pasangan interaksi non-linear `tanh(obs[i]*obs[j])` dengan korelasi residual absolut tertinggi (`> 0.25`, maks 4 ekspansi).

---

## 5. Batasan Kognitif Terbuka yang Masih Ada (Jujur)

- **Ruang primitif simbolik terbatas**: `MathProcessor` masih merakit AST di atas daftar primitif tetap (`+, -, *, /, sin, cos, exp, tanh, sq, sqrt, log1p`) serta `MacroCall`/`LearnedOp`, dan kadang masih memproduksi rantai unari bersarang panjang (`tanh(sin(tanh(...)))`) pada fungsi curam seperti `3*tanh(2.5*x0*x1)`.
- **Kapasitas & struktur dasar tetap terbatas**: `kNumCognitiveGains = 6`, `kMaxGraphNodes = 260`, `kMaxHazardSamples = 200`, `switch_clusters_ <= 8`, `max_auto_raw_expansions_ = 4`, `max_strategies = 24`, dan tata letak telemetri dasar `10 + 2*obs_dim + target_dim` tetap ditentukan arsitektur.
- **Belum sepenuhnya bebas dari kegagalan multi-seed**: `exp_11_5` masih gagal di seed `202612`, `exp_c` berada di `3/5` (ambang `0.80`), dan 3 seed `exp_g` masih menyisakan jarak akhir tinggi meski `latch=1` tercapai 20/20.
- **Bukan AGI / bukan *emergent intelligence* penuh**: Hasil yang tercapai menunjukkan mekanisme adaptif & komposisional yang lebih kuat, terukur, dan deterministik, bukan penciptaan konsep sensoris benar-benar bebas atau bahasa alami.
