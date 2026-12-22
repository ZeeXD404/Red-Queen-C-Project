# Daftar Perubahan File (`/redqueen/` & `/docs/`)

Seluruh perubahan tetap berada langsung di dalam **`/redqueen/`** dan **`/docs/`** (tanpa folder `/redqueen_v2/`).

## 1. Header (`/redqueen/include/`)
- **`/redqueen/include/redqueen/reasoning/math_processor.hpp`** — Menambahkan `LearnedOperatorPrimitive`, `SymNode::Op::LearnedOp`, `learned_op_count()`, `learned_operators()`, `synthesize_learned_operator()`, dan parameter opsional `learned_ops` pada `eval_mv()`.
- **`/redqueen/include/redqueen/control/cognitive_controller.hpp`** — Menambahkan `AdaptiveRepresentation::expand_input_channel()`, `input_expansion_events()`, `AdaptiveOperatorNode`, `DynamicTopologyConfig`, `DynamicCognitiveGraph`, serta opsi `use_metabolic_resting_bias`.
- **`/redqueen/include/redqueen/engine/red_queen_agent.hpp`** — Menambahkan `LearningObjectiveKind`, `LearningObjective`, `ProceduralSkill`, `DynamicCognitiveGraph cognitive_graph_`, `expand_representation_channels()`, `steps_since_hyp_rev_`, dan metrik telemetri baru pada `DeliberationResult`.

## 2. Implementasi (`/redqueen/src/`)
- **`/redqueen/src/reasoning/math_processor.cpp`** — Implementasi `LearnedOperatorPrimitive::eval`, Adam fitting pada Pass 3 `discover_multivariate_law()`, dan dukungan `LearnedOp` di evaluator multivariat.
- **`/redqueen/src/control/cognitive_controller.cpp`** — Implementasi `expand_input_channel()`, `DynamicCognitiveGraph` (`forward`, `adapt`, `spawn_operator`, `prune_weak_operators`), *metabolic resting bias*, penskalaan `fan_in_scale` moderat, `lr` bias `0.25 * lr_actor`, dan normalisasi dimensi pada afinitas konteks `StrategyLibrary`.
- **`/redqueen/src/engine/red_queen_agent.cpp`** —
  - `raw_rep_dim_` dinamis `2*obs_dim + target_dim + 10` (`obs`, `obs_delta`, `err`, + 10 sinyal hub).
  - `formulate_learning_objective()` berbasis *learning progress* menggantikan pemicu kaku `step_count_ % 25`.
  - 6 slot hub non-overlapping di atas `meta_feat` (`state_feature_dim = max(meta_max_rep_dim, 8) + 6`) dengan `trace_lambda = 0.30`.
  - Perbaikan bug normalisasi unit `dam_familiarity` (`drift_cos` terhadap `dam_key` unit + `pow(dam_cos, 8)`).
  - Penghapusan celah *free-lunch* `mem_blend = clamp(g_mem, 0, 1)`.
  - Perbaikan EMA teracuni & masa refrakter `exp_11_2` (`ref_err` dibatasi, pemangkasan prefiks anomali, `steps_since_hyp_rev_ >= 6`).
  - `ProceduralSkillLibrary` & anggaran perencanaan subgoal adaptif ketidakpastian (`kSubPop = 24/28`).

## 3. Build, Tes & Eksperimen
- **`/redqueen/Makefile`** — Memasukkan `stage11` ke target `test` dan menambahkan target `reengineering_lab_full` (`--full`).
- **`/redqueen/experiments/reengineering_lab.cpp`** — Mode default cepat `--quick` (`exp_d = 4` seed, `exp_g = 6` seed) dan opsi `--full` (`exp_d = 10`, `exp_g = 20`).
- **`/redqueen/tests/test_v2_adaptive.cpp`** — Menambahkan `test_open_ended_operators_and_topology()` (`expand_input_channel`, `DynamicCognitiveGraph`, `synthesize_learned_operator`, kanal dinamis `RedQueenAgent`).

## 4. Dokumentasi yang Diperbarui (`/docs/`)
- `/docs/ARSITEKTUR_RED_QUEEN_V2.md`
- `/docs/AUDIT_HEURISTIK_BEFORE_AFTER.md`
- `/docs/DAFTAR_PERUBAHAN_FILE.md`
- `/docs/HASIL_EKSPERIMEN_DAN_EVALUASI.md`
