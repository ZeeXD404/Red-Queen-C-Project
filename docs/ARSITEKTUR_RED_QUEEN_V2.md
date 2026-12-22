# Arsitektur Kognitif Terbuka Red Queen v2 (`/redqueen/`)

**Red Queen v2** adalah sistem kognitif buatan non-Transformer berbasis native C++20 yang merekayasa ulang v1 dari sekumpulan modul tertutup menjadi arsitektur **open-ended, self-organizing, dan temporally grounded**. Seluruh perilaku tingkat tinggi muncul dari interaksi mekanisme plastisitas adaptif, alokasi sumber daya kognitif kontinu, pembentukan abstraksi simbolik, dan simulasi world model internal.

---

## 1. Diagram Alir Arsitektur & Siklus Deliberasi Kognitif

```mermaid
flowchart TB
    OBS["Observasi x_t & prev_action u_{t-1}"] --> MANIFOLD["Pelacak Manifold Online\n(obs_min, obs_max, Welford mean/M2)"]
    OBS --> ESS{"Tanpa Target?"}
    ESS -- Ya --> SSL["Self-Supervisi Kausal (x_{t-1} -> x_t)"]
    ESS -- Tidak --> NC
    SSL --> NC

    subgraph NC["1. Fusi 3-Inti Neural (Precision-Weighted Inverse Variance)"]
        PC["Predictive Coding Network\n(+ Neurogenesis structural_reorganize)"]
        EP["e-prop ALIF Spiking RNN\n(+ Pruning/Rewiring structural_plasticity)"]
        CFC["Closed-Form CfC Cell\n(Dinamika waktu kontinu irregular dt)"]
        PC --> FUSE["y_neural = w_pc*y_pc + w_sp*y_sp + w_cf*y_cf"]
        EP --> FUSE
        CFC --> FUSE
    end

    OBS --> WM["Latent World Model (RSSM + CfC)\nobserve_initial / observe_and_learn"]
    WM --> CON["Konsep & VSA Binding\nConceptPrototype (transition_novelty) + DAM Probe"]
    FUSE --> ERR["SelfEvaluator (Free Energy, Z-Surprise, Anomaly)"]
    ERR --> TELE["Telemetri Mentah 12D (Tanpa Normalisasi Manual)"]

    TELE --> AREP["2. AdaptiveRepresentation (P2)\nWelford Z-norm + Sanger Decorrelated Hebbian\n+ Residual Growth (d_min..24) + Dormant Prune"]
    AREP --> META_TD["3. True Temporal TD(lambda) Update (P4)\n(s_{t-1}, g_{t-1}, r_{t-1} -> s_t, !done)"]
    AREP --> STRAT["4. PbwmController Kontinu (P1)\nContinuous Policy g in [0,1]^6 +\nStrategyLibrary Crystallization & Recombination"]

    STRAT -->|"g_pred, g_replay"| PLAST["Plastisitas 3-Inti + CLS Replay"]
    STRAT -->|"g_hyp"| HYP["5. MathProcessor Multivariat (P3)\nAST VarX + MacroCall + Inadequacy 2-Pass"]
    HYP --> MERGE1["Integrasi Model Prediksi"]
    PLAST --> MERGE1
    STRAT -->|"g_mem"| DAM["Recall DAM Hippocampus (Final Blend)"]
    MERGE1 --> DAM

    STRAT -->|"g_sim, goal_obs"| SUB["6. Perencana Subgoal Otonom (P5)\nCEM + Novel Concept Seeding\n(Pelacakan progres subgoal terpisah)"]
```

```
Siklus Waktu Sebenarnya (TD(lambda) Anti-Bandit Bug):
t-1 : observasi(s_{t-1}) -> pilih g_{t-1} -> eksekusi mekanisme -> hitung utility r_{t-1} -> simpan (s_{t-1}, g_{t-1}, r_{t-1})
  |
  v
  t : observasi(s_t) -> learn_temporal_continuous(s_{t-1}, g_{t-1}, prev_utility_, s_t, terminal=false)
                      -> TD error = r_{t-1} + gamma * V(s_t) - V(s_{t-1})
```

---

## 2. Sintesis Multidisipliner 6 Prioritas Inti

### Prioritas 1: Strategi Kognitif Terbuka (`PbwmController` Kontinu)
- **Mekanisme**: Alih-alih memilih dari 4 kategori tetap (`switch(strategy)`), kontroler basal-ganglia memetakan fitur representasi adaptif ke vektor alokasi kognitif kontinu **6 dimensi** $g \in [0, 1]^6$:
  - $g_0$ (`g_mem`): intensitas modulasi recall episodik DAM/konsep.
  - $g_1$ (`g_pred`): laju pembelajaran plastisitas 3 inti neural & integrasi prediksi.
  - $g_2$ (`g_sim`): kedalaman cakrawala imajinasi RSSM (`horizon`) & aktivasi perencanaan aksi.
  - $g_3$ (`g_hyp`): pemicu sintesis dan falsifikasi hukum simbolik multivariat.
  - $g_4$ (`g_replay`): jumlah siklus konsolidasi hipokampus–neokorteks CLS.
  - $g_5$ (`g_explore`): intensitas rewiring eksploratif e-prop & varians eksplorasi kebijakan.
- **Kristalisasi & Rekombinasi**: Ketika suatu vektor kontinu $g$ menghasilkan keunggulan temporal positif berulang terhadap nilai baseline, `PbwmController` mengkristalkannya menjadi prototipe `LearnedStrategy` dengan sentroid konteks $c_k$, skor afinitas RBF terlokalisasi $\exp(-0.65 \|s - c_k\|_2^2)$, dan rekombinasi campuran hibrida antar-strategi teratas.

### Prioritas 2: Representasi Internal Adaptif (`AdaptiveRepresentation`)
- **Mekanisme**: Menerima telemetri observasi mentah 12D (`||obs||`, familiaritas DAM, energi DAM, kesamaan konsep, firing rate e-prop, prior std RSSM, novelty KL, free energy, Z-surprise, okupansi WM, selisih EMA error PC–eprop, jarak goal) dan melakukan **pemutihan statistik Welford online** tanpa konstanta skala manual.
- **Plastisitas & Organisasi Dimensi**: Bobot proyeksi mempelajari representasi kompak melalui aturan Sanger/Oja terdekorrelasi ditambah pembaruan rekonstruksi termodulasi kesalahan TD. Apabila residu rekonstruksi atau sinyal *temporal aliasing* melewati ambang adaptif, unit baru ditumbuhkan (inisialisasi Net2Wider kecil `0.06` agar tidak mengganggu kebijakan berjalan, diikuti pemberitahuan `on_representation_dim_grown()` ke Actor-Critic). Unit dorman bervarians rendah dipangkas kembali.

### Prioritas 3: Pembentukan Hipotesis Terbuka Multivariat (`MathProcessor`)
- **Ekspresi AST Multivariat & Makro**: Node `VarX` mendukung indeks vektor masukan arbitrer $x_0 \dots x_{D-1}$. Struktur yang teruji diekstrak ke `macro_library_` (`extract_macros_from_hypothesis` baik untuk ekspresi 1-variabel maupun multivariat) dan dipanggil ulang melalui operator `MacroCall`.
- **Deteksi Ketidakcukupan & Stabilitas OOD**: `discover_multivariate_law()` memantau rasio MSE terhadap varians target. Bila rasio masih di atas ambang ketidakcukupan pada Pass 1, Pass 2 memperluas kedalaman pohon, jumlah node, jumlah term boosted, dan menginjeksikan makro dari Pass 1. Fungsi evaluasi BIC (`fit_affine_mv` & `fit_joint_hypothesis_mv`) menerapkan penalti kompleksitas ketidakstabilan struktural (`Div`, `Exp`, dan komposisi `Square`/`Mul` tersarang) serta conditioning ridge untuk menekan ledakan ekstrapolasi di luar distribusi latih (OOD).

### Prioritas 4: Metakognisi Temporal Sejati ($\text{TD}(\lambda)$)
- **Perbaikan Bug Bandit v1**: Pada v1, `learn_q_td(meta_feat, s, u, meta_feat, true)` selalu memutus rantai temporal karena `next == curr` dan `terminal = true`. Di v2, `deliberate_step()` menyimpan `(prev_meta_feat_, prev_meta_gains_, prev_strat_id_, prev_utility_)` — menggunakan **utilitas yang benar-benar terealisasi setelah eksekusi aksi pada $t-1$** — lalu melakukan pembaruan aktor-kritik kontinu dengan eligibility trace $\text{TD}(\lambda)$ saat observasi $s_t$ tiba, serta bootstrapping penuh pada akhir episode (`episode_done`).

### Prioritas 5: Pembentukan Goal & Subgoal Otonom Closed-Loop
- **Tanpa Oracle & Tanpa Loop Eksternal**: `RedQueenAgent` melacak batas manifold observasi secara online (`obs_min_`, `obs_max_`, rata-rata/M2 Welford). Saat `goal_obs` diberikan dalam `deliberate_step()`, perencanaan dua-tahap `plan_autonomous_subgoals()` diaktifkan otomatis di awal episode atau saat progres stagnan.
- **Konsep Novelty & Progres Terpisah**: Prototipe konsep menyimpan `transition_novelty` berbasis KL epistemik + lonjakan observasi, dipertahankan selama konsolidasi/eviksi memori, dan diprioritaskan sebagai kandidat waypoint pertama. Yang terpenting, progres subgoal dilacak **terpisah** terhadap `active_subgoal_` (bukan terhadap `final_goal`), sehingga subgoal memutar melewati rintangan tidak dibatalkan secara prematur di tengah perjalanan.

### Prioritas 6: Organisasi Neural & Plastisitas Struktural Terpadu
- **Fusi 3-Jalur Berpresisi Inversi-Varians**: $w_m \propto (\text{EMA}_m + 10^{-3})^{-2}$ atas `PredictiveCodingNetwork`, `EpropRecurrentNetwork` (ALIF spiking + trace kausal), dan `ContinuousTimeModel` (CfC closed-form), semuanya dilatih paralel secara online maupun melalui self-supervisi kausal tanpa target.
- **Plastisitas Struktural**: `eprop_core_.structural_plasticity_step()` memangkas sinapsis rekuren lemah dan melakukan rewiring Hebbian; `pc_net_.structural_reorganize()` menumbuhkan kapasitas neuron tersembunyi ketika kesalahan residu bertahan; `concepts_` tidak lagi terhenti pada batas `< 64`.

---

## 3. Batasan Infrastruktur vs Kendala Kognitif yang Disisakan secara Sadar

1. **`CognitiveBudget`** (`max_ram_bytes = 128 MB`, `max_concept_prototypes = 256`, `max_strategies = 24`, `max_meta_rep_dim = 24`): tetap dipertahankan sebagai pagar pengaman memori deterministik C++ dan pelacakan bebas kebocoran (`live_bytes = 0`).
2. **Stabilitas Numerik & Keselamatan Komputasi**: Penjagaan batas argumen `exp` (`[-12, 12]`), pembagi minimum `Div` (`0.05`), serta batas langkah replanning (`subgoal_replans_ < 2` per episode) ditetapkan sebagai guardrail waktu nyata dan stabilitas numerik, bukan resep kognitif khusus domain.
