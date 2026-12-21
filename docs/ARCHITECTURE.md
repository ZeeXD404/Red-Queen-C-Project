# ARSITEKTUR KOGNITIF — PROYEK RED QUEEN

## 1. Prinsip Desain Non-Transformer
Seluruh sistem dirancang mengikuti kontrak antarmuka C++20 pada `/redqueen/include/redqueen/arch/cognitive_contracts.hpp`:
- Tidak terdapat *token embedding*, *positional encoding*, ataupun mekanisme *scaled dot-product self-attention* ($\text{softmax}(QK^T/\sqrt{d})V$).
- Pemrosesan memori dan penalaran mengandalkan sistem dinamik kontinu (*CfC/LTC*), relaksasi energi bebas variasional (*Predictive Coding*), jejak kelayakan lokal (*e-prop*), energi polinomial terbatas (*Polynomial DAM*), serta aljabar hiperdimensional (*VSA/HDC*).

## 2. Pemetaan 10 Subsistem & Kontrak
| No | Kontrak Abstrak | Implementasi Konkret | Lokasi Berkas |
|---|---|---|---|
| 1 | `INeuralCore` | `ContinuousTimeModel` (`CfC` & `RK4-LTC`) + `EpropRecurrentNetwork` | `neural/cfc_cell.hpp`, `neural/eprop_rnn.hpp` |
| 2 | `IPredictiveSystem` | `PredictiveCodingNetwork` | `neural/predictive_coding.hpp` |
| 3 | `IWorkingMemory` | `WorkingMemory` (Go/NoGo slot gating) | `memory/working_memory.hpp` |
| 4 | `ILongTermMemory` + `IPlasticityRule` | `DenseAssociativeMemory` (`p=6/8`) + `ComplementaryLearningSystem` | `memory/associative_memory.hpp` |
| 5 | `IReasoningEngine` | `VsaReasoningEngine` (HRR/Bipolar `D=2048`) | `reasoning/vsa_reasoning.hpp` |
| 6 | `IMathProcessor` | `MathProcessor` (AST, kalkulus numerik, BIC) | `reasoning/math_processor.hpp` |
| 7 | `ISimulationEngine` | `LatentWorldModel` (CfC-RSSM + CEM) | `simulation/world_model.hpp` |
| 8 | `ICognitiveController` | `PbwmController` (2-layer Basal Ganglia TD) | `control/cognitive_controller.hpp` |
| 9 | `ISelfEvaluator` | `SelfEvaluator` ($z$-score anomali & modulasi plastisitas) | `control/cognitive_controller.hpp` |
| 10 | Orkestrator & Infrastruktur | `RedQueenAgent`, `linalg` AVX2/FMA, `MemoryTracker` | `engine/red_queen_agent.hpp`, `core/memory_arena.hpp`, `math/linalg.hpp` |

## 3. Alur Siklus Kognitif Terpadu (`RedQueenAgent::cognitive_step`)
1. **Persepsi Waktu-Kontinu & Impuls**: `cfc_core_.step(obs, dt)` & `eprop_core_.step(obs)` memperbarui representasi laten kontinu & jejak spiking lokal.
2. **Prediksi Top-Down & Galat**: `pc_net_.predict(obs, pred)` menghitung galat $e = y - \hat{y}$ dan energi bebas $F = \frac{1}{2}\|e\|_2^2$.
3. **Evaluasi Mandiri & Kontrol**: `self_eval_.evaluate(state)` mendeteksi lonjakan *surprise* ($z > 2.2$); `controller_.select_action(state, eval)` memilih tindakan kognitif (*Perceive*, *EncodeWorkingMemory*, *ConsolidateMemory*, dll.).
4. **Plastisitas Termodulasi & Konsolidasi**: Jika *surprise* melonjak (*anomaly_detected*), laju belajar lokal dinaikkan melalui `PlasticitySignal`, pengalaman disimpan ke `DenseAssociativeMemory`, dan *interleaved replay* menyelaraskan memori kerja serta neokorteks tanpa melupakan pengetahuan lama.
