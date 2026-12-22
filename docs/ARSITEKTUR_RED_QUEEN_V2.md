# Arsitektur Kognitif Terbuka Red Queen (`/redqueen/`)

Dokumen ini mendeskripsikan arsitektur terbaru yang terpasang langsung di **`/redqueen/`** (tanpa folder `/redqueen_v2/` terpisah). Arsitektur ini memperluas Red Queen dengan lima mekanisme adaptif/terbuka tambahan sekaligus menjaga pemisahan tegas antara **infrastruktur komputasional** dan **mekanisme kognitif adaptif**.

---

## 1. Diagram Alir Arsitektur & Siklus Deliberasi

```mermaid
flowchart TB
    OBS["Observasi x_t, delta x_t, error e_t\n(raw_dim = 2*obs_dim + target_dim + 10)"] --> MANIFOLD["Pelacak Manifold Online\n(obs_min, obs_max, Welford mean/M2)"]
    OBS --> NC["Fusi 3-Inti Neural (Inverse-Variance)\nPC (+neurogenesis) + e-prop ALIF (+rewiring) + CfC"]
    OBS --> WM["Latent World Model (RSSM + CfC)"]
    OBS --> DAM["Hippocampus DAM (energy & unit-normalized drift)"]

    NC --> HUB["6 Sinyal Hub Internal + DynamicCognitiveGraph\n(operator node spawn/prune & edge adaptif)"]
    WM --> HUB
    DAM --> HUB

    OBS --> AREP["AdaptiveRepresentation\n(expand_input_channel + Sanger/Oja + growth/prune)"]
    HUB --> META["Vektor Fitur Kontroler\n[latent_rep | 6 slot hub non-overlapping]"]
    AREP --> META

    META --> TD["True Temporal TD(lambda)\n(s_{t-1}, g_{t-1}, r_{t-1} -> s_t)"]
    META --> CTRL["PbwmController Kontinu 6D\n(resting bias metabolik + StrategyLibrary)"]

    CTRL --> OBJ["Self-Generated LearningObjective\n(learning-progress derivative & plateau)"]
    OBJ -->|"Expand / Resolve / Compress"| TOPO["Evolusi Struktural\ne-prop + PC + DynamicCognitiveGraph"]

    CTRL -->|"g_hyp"| HYP["MathProcessor Multivariat\nAST VarX + MacroCall + LearnedOperatorPrimitive (Pass 3)"]
    CTRL -->|"g_mem"| MEM["Recall Memori Asosiatif (tanpa free-lunch fallback)"]
    CTRL -->|"g_sim, goal_obs"| SUB["Subgoal Planner Adaptif Ketidakpastian\n+ ProceduralSkillLibrary"]
```

---

## 2. Mekanisme Baru yang Benar-Benar Adaptif

1. **Operator Fungsional Kontinu Adaptif (`LearnedOperatorPrimitive` / `SymNode::Op::LearnedOp`)**
   - File: `include/redqueen/reasoning/math_processor.hpp`, `src/reasoning/math_processor.cpp`.
   - Ketika grammar simbolik diskrit masih menyisakan galat residual tinggi pada `discover_multivariate_law()`, **Pass 3** menyintesis basis nonlinear kontinu multi-unit `tanh` yang dilatih dengan Adam (`synthesize_learned_operator()`), lalu memasukkannya ke `learned_ops_` untuk dipakai ulang oleh AST lewat `MacroCall`/`LearnedOp`.
2. **Topologi Kognitif Dinamis (`DynamicCognitiveGraph`)**
   - File: `include/redqueen/control/cognitive_controller.hpp`, `src/control/cognitive_controller.cpp`.
   - Graf berarah antara 6 hub internal dan operator nonlinear yang dapat **bertumbuh** (`spawn_operator()`), **beradaptasi tiga-faktor** (`adapt()`), dan **dipangkas** (`prune_weak_operators()`). Keluarannya dialirkan ke **6 slot aferen khusus yang tidak saling menimpa** di bagian atas `meta_feat` (`state_feature_dim = max(meta_max_rep_dim, 8) + 6`).
3. **Representasi Sensorik & Internal Lebih Terbuka**
   - `raw_dim` tidak lagi dikunci 12 variabel tetap: sekarang dihitung dinamis `2 * obs_dim + target_dim + 10` (`obs`, `obs_delta`, `err`, + 10 hub internal), dilengkapi `AdaptiveRepresentation::expand_input_channel()` untuk menambah kanal input baru saat runtime.
4. **Objektif Pembelajaran Mandiri (`LearningObjective`)**
   - Pemicu periodik kaku `step_count_ % 25` di `RedQueenAgent` diganti oleh `formulate_learning_objective()` yang memantau turunan laju kemajuan belajar (*learning progress*) dan plateau residu prediksi/aliasing untuk mengarahkan plastisitas struktural (`eprop_core_`, `pc_net_`) serta pertumbuhan/pemangkasan `DynamicCognitiveGraph`.
5. **Perpustakaan Keterampilan Prosedural (`ProceduralSkillLibrary`) & Perencanaan Adaptif Ketidakpastian**
   - `plan_autonomous_subgoals()` menyesuaikan anggaran kandidat CEM terhadap ketidakpastian epistemik world model (`kSubPop = 24/28`, `kElites = 6`, `kIters = 3`, `eval = 48/56`) serta menginisialisasi kandidat awal dari `procedural_skills_` yang direkam dari pengalaman berhasil.
6. **Perbaikan Mekanisme Memori & Metakognisi (Tanpa Task Hints)**
   - **Fix bug normalisasi unit `dam_familiarity`** (`red_queen_agent.cpp`): `DenseAssociativeMemory::recall_full()` mengembalikan `dam_key` ber-norma unit (`||dam_key|| = 1`). Sebelumnya `sq_dist(obs, dam_key)` membandingkan observasi mentah (`||obs|| ≈ 2`) terhadap vektor unit sehingga meruntuhkan familiaritas ke `~0.248`. Kini perbandingan dilakukan pada arah query ternormalisasi terhadap `dam_key` ditambah ketajaman sudut (`pow(dam_cos, 8)`), menghasilkan pemisahan alami `FAM ≈ 0.98` vs `NOV ≈ 0.02`.
   - **Penghapusan celah *free-lunch* `g_mem`** (`red_queen_agent.cpp`): sebelumnya `mem_blend = g_mem * dam_familiarity` memungkinkan agen bebas menaikkan `g_mem` pada stimulus baru dengan biaya rendah sambil diam-diam jatuh kembali ke `neural_pred`. Kini alokasi `g_mem` benar-benar berkomitmen pada `mem_target`.
   - **Penyeimbangan laju belajar kontekstual vs bias** (`cognitive_controller.cpp`): menurunkan laju belajar bias output buta-konteks `b_cont_actor_` (`0.25 * lr_actor`), menggunakan penskalaan fan-in moderat (`1/sqrt(max(1, dim/6))`), normalisasi dimensi pada afinitas konteks `StrategyLibrary`, `trace_lambda = 0.30` khusus meta-controller `RedQueenAgent`, dan *energy-conserving metabolic resting bias*.
   - **Perbaikan EMA hipotesis teracuni & masa refrakter** (`red_queen_agent.cpp`): batas `ref_err = clamp(hyp_err_ema_, 1e-4, 0.08)`, pemangkasan prefiks anomali `cur_sq > max(0.18, 8 * ref_err)`, dan masa refrakter `steps_since_hyp_rev_ >= 6`.

---

## 3. Batasan yang Masih Tersisa (Jujur)

- Ruang aksi metakognitif inti `kNumCognitiveGains = 6` masih tetap sebagai 6 kanal pengatur utama, walaupun di atasnya kini terdapat `DynamicCognitiveGraph` yang dapat menumbuhkan/memangkas node operator antar-hub secara dinamis.
- `CognitiveBudget` (`max_strategies = 24`, `max_operators = 16`, `max_meta_rep_dim = 24`, `max_ram_bytes = 128 MB`) tetap ada sebagai batas infrastruktur memori deterministik.
- Pada `MathProcessor`, operator baru (`LearnedOperatorPrimitive`) memperluas kelas fungsi kontinu di luar AST diskrit, tetapi optimisasinya masih menggunakan Adam di dalam templat basis `tanh` yang ditentukan di infrastruktur C++.
- Perencanaan subgoal masih berbasis sampling/CEM 2-tahap adaptif ketidakpastian, bukan penciptaan algoritma perencana baru dari nol.
- `stage11` belum 100% lulus di seluruh metrik dan seed alternatif (lihat `/docs/HASIL_EKSPERIMEN_DAN_EVALUASI.md`).
