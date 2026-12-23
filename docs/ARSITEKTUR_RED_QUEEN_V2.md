# Arsitektur Kognitif Terbuka Red Queen (`/redqueen/`)

Dokumen ini mendeskripsikan arsitektur terbaru yang terpasang langsung di **`/redqueen/`** (C++20 native, non-Transformer, tanpa LLM wrapper, deterministik IEEE-754 `-ffp-contract=off`). Arsitektur ini memperluas Red Queen dengan **sintesis mekanisme komputasi komposisional (`MechanismSynthesizer` / `ComputationGraph`)**, **atribusi objektif otonom berbasis kovariansi data**, **ekspansi kanal kontrol & hub dinamis (`>6`)**, serta **adaptasi dinamika world-model online (RLS)**.

---

## 1. Diagram Alir Arsitektur & Siklus Deliberasi

```mermaid
flowchart TB
    OBS["Observasi x_t, delta x_t, error e_t\n(raw_dim = 2*obs_dim + target_dim + 10 + interaksi)"] --> MANIFOLD["Pelacak Manifold Online\n(obs_min, obs_max, Welford mean/M2)"]
    OBS --> NC["Fusi 3-Inti Neural (Inverse-Variance)\nPC (+neurogenesis) + e-prop ALIF (+rewiring) + CfC"]
    OBS --> WM["Latent World Model (RSSM + CfC + RLS)\n+ Episodic Transition Topology Graph"]
    OBS --> DAM["Hippocampus DAM (energy & unit-normalized drift)"]

    NC --> HUB["Hub Internal (>=6, ekspansi/prune dinamis)\n+ DynamicCognitiveGraph"]
    WM --> HUB
    DAM --> HUB

    OBS --> AREP["AdaptiveRepresentation\n(expand_input_channel + Sanger/Oja + growth/prune)"]
    HUB --> META["Vektor Fitur Kontroler\n[latent_rep | 6 slot hub non-overlapping]"]
    AREP --> META

    META --> TD["True Temporal TD(lambda)\n(s_{t-1}, g_{t-1}, r_{t-1} -> s_t)"]
    META --> CTRL["PbwmController Kontinu (>=6 kanal)\n(ekspansi/prune dinamis + StrategyLibrary)"]

    CTRL --> DOBJ["DynamicObjective Otonom\n(kovariansi sinyal-MSE + evaluasi kontrafaktual\n+ ObjectiveExperienceMemory)"]
    DOBJ --> TOPO["Evolusi Struktural\ne-prop + PC + DynamicCognitiveGraph"]

    CTRL -->|"g_hyp"| HYP["MathProcessor Multivariat\nPass 1: AST VarX/Macro/LearnedOp\nPass 2/2.5: MechanismSynthesizer DAG\n(Fan-out, Gate, SubMechanism, Dual CV)"]
    CTRL -->|"g_mem"| MEM["Recall Memori Asosiatif (tanpa free-lunch fallback)"]
    CTRL -->|"g_sim, goal_obs"| SUB["Graph Waypoint Dijkstra + CEM\n+ Subgoal Planner Adaptif Ketidakpastian"]
```

---

## 2. Subsistem Utama & Mekanisme Baru

1. **Sintesis Mekanisme Komposisional (`MechanismSynthesizer` / `ComputationGraph`)**
   - File: `include/redqueen/reasoning/mechanism_synthesizer.hpp`, `src/reasoning/mechanism_synthesizer.cpp`.
   - Merepresentasikan mekanisme komputasi sebagai DAG multi-input dengan:
     - **Fan-out reuse**: node perantara dapat dipakai bersama oleh banyak node hilir dan kepala output.
     - **Conditional regime switching (`CompOp::Gate`)**: $\sigma(a(c - b)) \cdot y_1 + (1 - \sigma(a(c - b))) \cdot y_2$.
     - **Ekstraksi & pemakaian ulang `SubMechanism` multi-aritas (`CompOp::SubMechCall`)**: subgraf tervalidasi disimpan pada `sub_mechanisms_` dan disalin sebagai `sub_mech_snapshot` imutabel pada `SymbolicHypothesis` agar referensi historis tidak pernah berubah saat pustaka berkembang.
     - **Optimisasi parameter**: *reverse-mode autodiff* + Adam pada parameter DAG + pembacaan *ridge regression* bentuk tertutup.
     - **Dual Generalization Gate**: 4-fold interior CV + *Leave-Extreme-Out boundary-shell extrapolation*.
     - **Verifikasi Kausal 3-arah**: membandingkan DAG hasil sintesis terhadap *baseline*, *random DAG wiring* ber-kompleksitas setara, dan ablasi struktural (tanpa `Gate`/`SubMechanism`).

2. **Integrasi `MathProcessor` Multivariat**
   - File: `include/redqueen/reasoning/math_processor.hpp`, `src/reasoning/math_processor.cpp`.
   - Penalti stabilitas struktural dinaikkan untuk `SymOp::Div` (`2.8`) dan `SqrtAbs` bersarang (`+3.5`) guna mencegah *CV cheating* kutub `1/x`.
   - Pemicu `imperfect_complex` (`N >= 24 && cv_mse > 0.0022 * var_y && total_complexity >= 7`) meneruskan hipotesis yang belum sempurna ke Pass 2 / Pass 2.5 (`MechanismSynthesizer`).
   - Ekstraksi makro kini dilakukan **hanya** pada hipotesis akhir yang tervalidasi (`cv_mse < min(inadequacy_var_ratio * var_y, 0.025 * var_y)`), mencegah makro Pass 1 yang buruk mencemari `macro_library_`.

3. **Objektif Pembelajaran Otonom Berbasis Atribusi Data (`DynamicObjective`)**
   - File: `include/redqueen/engine/red_queen_agent.hpp`, `src/engine/red_queen_agent.cpp`.
   - Menghitung bobot prioritas atas 6 sinyal epistemik/struktural (`Residual`, `InfoGain`, `CausalUnc`, `Stagnation`, `RepFail`, `Contradiction`) dari intensitas saat ini dan **kovariansi positif empiris dengan MSE** (`0.68 * cur_sig + 0.32 * pos_corr`) — tanpa templat objektif hardcoded.
   - Dievaluasi secara kontrafaktual menggunakan `mse_before_window` vs `mse_after_window` dan `uncertainty_before` vs `uncertainty_after`.
   - Disimpan pada `objective_experience_memory_` untuk transfer kebijakan (`lr_scale`, `replay_boost`, `hyp_urgency`, `explore_scale`) berdasarkan kemiripan kosinus vektor bobot.

4. **Restrukturisasi Kognitif Dinamis (`>6` Kanal Kontrol & Hub)**
   - File: `include/redqueen/control/cognitive_controller.hpp`, `src/control/cognitive_controller.cpp`, `src/engine/red_queen_agent.cpp`.
   - Saat stagnasi persisten terjadi, `PbwmController::expand_control_channel()` menambah kanal kontrol baru (`>6`, hingga 12) sekaligus `DynamicCognitiveGraph::expand_hub()` menambah hub kopling.
   - Kanal kontrol yang tidak memberi utilitas marjinal positif dipangkas (`prune_control_channel()` & `prune_last_expanded_hub()`).
   - Modulasi `dyn_ch_lr_mod` dibatasi aman pada `[1.0, 1.25]` untuk menjaga stabilitas pelatihan online.

5. **World Model Non-Stasioner (RLS) & Episodic Transition Topology Graph**
   - File: `include/redqueen/simulation/world_model.hpp`, `src/simulation/world_model.cpp`.
   - Korektor residu dinamika online berbasis *Recursive Least Squares* (`kLam = 0.94`, *L2 shrinkage*) aktif di dalam `observe()` saat `enable_plasticity = false`.
   - Graf transisi episodik (`plan_graph_waypoints()`) memakai bobot reward berbasis jumlah kunjungan (`(visits >= 4) ? 0.75 * mean_rew + 0.25 * min_rew : min_rew`), mengecualikan `start_id` dari persaingan node tujuan, jembatan kontinuitas metrik konservatif (`d_uv <= 0.72`, `seg_r <= 0.45`), serta pemisahan dimensi mode diskrit otomatis (`is_mode_dimension()`).

---

## 3. Batasan yang Masih Tersisa (Jujur)

- Ruang operasi dasar `CompOp` (17 primitif) dan 6 sinyal telemetri dasar objektif tetap merupakan alfabet komputasional yang ditentukan di C++; yang ditemukan secara otonom adalah komposisi topologi DAG, `Gate`, `SubMechanism` multi-aritas, bobot objektif, kanal kontrol (`>6`), hub (`>6`), dan kanal interaksi sensorik (`tanh(obs[i]*obs[j])`).
- Batas infrastruktur memori deterministik (`max_strategies = 24`, `max_operators = 16`, `max_meta_rep_dim = 24`, `max_ram_bytes = 128 MB`, `kMaxGraphNodes = 260`, `kMaxHazardSamples = 200`) tetap diberlakukan sebagai batas sumber daya, bukan batas logika kognitif.
- Pada `open_ended_eval` (`exp_u1_unseen_diagonal_corridor`), arsitektur mencapai `pass_rate = 0.60` tetapi mean return (`-40.0755`) masih di bawah baseline greedy (`-24.6466`) karena overhead rute memutar melalui celah sempit plus beberapa insiden overshoot/benturan pada seed `8211` dan `8248`.
- Pada `exp4_three_level_emergence_suite` (L3), retensi neural Task A setelah belajar Task B **tanpa** konsolidasi replay mengalami *catastrophic forgetting* (`mse = 1.6485`), berbeda tajam dari retensi pustaka `SubMechanism` pada `exp2` yang memiliki drift `0.0`.
- Pada unit test `test_world_model_rls_nonstationary_drift`, mode `observe`+RLS berhasil mendekati target di bawah drift lateral kuat (`0.3951`), tetapi reset `observe_initial` masih sedikit lebih rendah (`0.2322`) pada seed tersebut karena akumulasi bias state rekuren CfC.
