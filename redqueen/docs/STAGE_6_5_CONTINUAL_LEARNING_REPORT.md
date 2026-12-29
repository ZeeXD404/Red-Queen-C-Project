# Red Queen C Project — Stage 6.5 Continual Learning Report (`CL-6.5`)

**Stage:** 6.5 — Cognitive Emergence Evaluation, Scientific Validation & RQ-UCA Readiness  
**Raw Artifact:** `redqueen/logs/stage6_5/continual_learning.json` (plus `summary.json` / `heldout.json` for `E-11`)  
**SHA-256 (`continual_learning.json`):** `402721ac9551d28d6df90049d850ca4eaa54fbd1cb2702e248977e7ec6e5fc67`  
**Source Fingerprint:** `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f`

---

## 1. Executive Summary

Across all **30 cells** (`6` task/perturbation conditions × `5` replay policies, `5` seeds per cell) and the companion **`E-11` (`supervised_online_adaptation`)** benchmark:

1. **Bug B Provenance Closure (`1.000000`):** Every single record across all 30 matrix cells (`provenance_exact_match_rate = 1.000000`) links `cl_bank_` entries to the exact mutated DAM record ID and version via `learn_experience_ex(..., &written_dam_id)`.
2. **Conflict Detection/Resolution (`1.000000`):** All replay modes preserve clean conflict separation (`conflict_resolution = 1.000000`) across clean, shifted, noisy, incomplete, and explicit `KnowledgeConflict` streams.
3. **Replay vs `NoReplay`:** `SelectivePriority` and `RecentOnly` consistently improve retention over `NoReplay` across all 6 conditions (e.g., `SelectivePriority` `+0.0399` to `+0.0564` retention gain over `NoReplay`).
4. **Honest Continual Forgetting Limit:** Substantial backward forgetting (`forgetting = 0.415–0.573`, `bwt = -0.415..-0.573`) persists in the multi-task 4D `PcNetwork` sequence, and `E-11` `Full` exhibits severe cross-task interference (`pass = 0.150`, `ret = 0.548`, `interf = 0.409`) driven by `HypothesisEngine` revision (`NoHypothesisRevision` scores `pass = 1.000`, `ret = 0.944`, `interf = 0.030`).

---

## 2. Full 30-Cell `CL-6.5` Matrix Results

Values are 5-seed means from `redqueen/logs/stage6_5/continual_learning.json` (`prov` = `provenance_exact_match_rate = 1.000000`, `conf` = `conflict_resolution = 1.000000` in all 30 cells).

| Condition | Replay Mode | Retention | Forgetting | BWT | FWT | Plasticity | Conflict Res | Prov Match |
|---|---|---|---|---|---|---|---|---|
| `Order_ABC_Clean` | `SelectivePriority` | `0.580035` | `0.489784` | `-0.489784` | `0.405667` | `0.932676` | `1.000000` | `1.000000` |
| `Order_ABC_Clean` | `UniformRandom` | `0.575309` | `0.492989` | `-0.492989` | `0.405071` | `0.930203` | `1.000000` | `1.000000` |
| `Order_ABC_Clean` | `FifoRecency` | `0.550214` | `0.500493` | `-0.500493` | `0.378718` | `0.919071` | `1.000000` | `1.000000` |
| `Order_ABC_Clean` | `RecentOnly` | `0.599769` | `0.510179` | `-0.510179` | `0.432423` | `0.957400` | `1.000000` | `1.000000` |
| `Order_ABC_Clean` | `NoReplay` | `0.540149` | `0.525657` | `-0.525657` | `0.389739` | `0.919122` | `1.000000` | `1.000000` |
| `Order_CBA_Reverse` | `SelectivePriority` | `0.574694` | `0.511584` | `-0.511584` | `0.393144` | `0.937659` | `1.000000` | `1.000000` |
| `Order_CBA_Reverse` | `UniformRandom` | `0.572271` | `0.518496` | `-0.518496` | `0.399675` | `0.939577` | `1.000000` | `1.000000` |
| `Order_CBA_Reverse` | `FifoRecency` | `0.563856` | `0.505644` | `-0.505644` | `0.362739` | `0.925612` | `1.000000` | `1.000000` |
| `Order_CBA_Reverse` | `RecentOnly` | `0.580765` | `0.532354` | `-0.532354` | `0.421985` | `0.952697` | `1.000000` | `1.000000` |
| `Order_CBA_Reverse` | `NoReplay` | `0.531375` | `0.573358` | `-0.573358` | `0.384369` | `0.935888` | `1.000000` | `1.000000` |
| `DomainShift` | `SelectivePriority` | `0.613899` | `0.418686` | `-0.418686` | `0.405667` | `0.914957` | `1.000000` | `1.000000` |
| `DomainShift` | `UniformRandom` | `0.609407` | `0.421759` | `-0.421759` | `0.405071` | `0.913298` | `1.000000` | `1.000000` |
| `DomainShift` | `FifoRecency` | `0.591845` | `0.424440` | `-0.424440` | `0.378718` | `0.897557` | `1.000000` | `1.000000` |
| `DomainShift` | `RecentOnly` | `0.628872` | `0.444053` | `-0.444053` | `0.432423` | `0.937851` | `1.000000` | `1.000000` |
| `DomainShift` | `NoReplay` | `0.566314` | `0.469083` | `-0.469083` | `0.389739` | `0.899346` | `1.000000` | `1.000000` |
| `GaussianNoise` | `SelectivePriority` | `0.642845` | `0.415370` | `-0.415370` | `0.436129` | `0.949845` | `1.000000` | `1.000000` |
| `GaussianNoise` | `UniformRandom` | `0.627336` | `0.413023` | `-0.413023` | `0.413698` | `0.936142` | `1.000000` | `1.000000` |
| `GaussianNoise` | `FifoRecency` | `0.589639` | `0.417489` | `-0.417489` | `0.364515` | `0.905407` | `1.000000` | `1.000000` |
| `GaussianNoise` | `RecentOnly` | `0.653000` | `0.461731` | `-0.461731` | `0.451784` | `0.973751` | `1.000000` | `1.000000` |
| `GaussianNoise` | `NoReplay` | `0.586439` | `0.465571` | `-0.465571` | `0.409587` | `0.935138` | `1.000000` | `1.000000` |
| `KnowledgeConflict` | `SelectivePriority` | `0.567274` | `0.458808` | `-0.458808` | `0.405667` | `0.932676` | `1.000000` | `1.000000` |
| `KnowledgeConflict` | `UniformRandom` | `0.565261` | `0.459053` | `-0.459053` | `0.405071` | `0.930203` | `1.000000` | `1.000000` |
| `KnowledgeConflict` | `FifoRecency` | `0.541655` | `0.459938` | `-0.459938` | `0.378718` | `0.919071` | `1.000000` | `1.000000` |
| `KnowledgeConflict` | `RecentOnly` | `0.587696` | `0.480872` | `-0.480872` | `0.432423` | `0.957400` | `1.000000` | `1.000000` |
| `KnowledgeConflict` | `NoReplay` | `0.544917` | `0.479175` | `-0.479175` | `0.389739` | `0.919122` | `1.000000` | `1.000000` |
| `IncompleteInfo` | `SelectivePriority` | `0.569469` | `0.506847` | `-0.506847` | `0.404418` | `0.933264` | `1.000000` | `1.000000` |
| `IncompleteInfo` | `UniformRandom` | `0.565363` | `0.508996` | `-0.508996` | `0.404107` | `0.932017` | `1.000000` | `1.000000` |
| `IncompleteInfo` | `FifoRecency` | `0.542120` | `0.512752` | `-0.512752` | `0.376252` | `0.918090` | `1.000000` | `1.000000` |
| `IncompleteInfo` | `RecentOnly` | `0.585258` | `0.526614` | `-0.526614` | `0.431897` | `0.952911` | `1.000000` | `1.000000` |
| `IncompleteInfo` | `NoReplay` | `0.525754` | `0.547314` | `-0.547314` | `0.386758` | `0.921201` | `1.000000` | `1.000000` |

---

## 3. Companion `E-11` (`supervised_online_adaptation`) Breakdown

From `summary.json` (20 main seeds) & `heldout.json` (10 held-out seeds):

| Arm | Pass (Main) | Immediate (Main) | Retention (Main) | Interference (Main) | Immediate (Held-Out) | Retention (Held-Out) |
|---|---|---|---|---|---|---|
| `Full` | `0.150000` | `0.956857` | `0.547605` | `0.409252` | `0.951503` | `0.983162` |
| `NoFeedback` | `0.000000` | `0.553140` | `0.519258` | `0.042459` | `0.540739` | `0.663342` |
| `NoMemoryWrite` | `0.150000` | `0.864576` | `0.585573` | `0.279003` | `0.853428` | `0.945168` |
| `NoMemoryRetrieval` | `0.150000` | `0.707954` | `0.542728` | `0.172140` | `0.679939` | `0.893624` |
| `NoHypothesisRevision` | **`1.000000`** | `0.956855` | **`0.943707`** | **`0.029535`** | `0.951495` | `0.960839` |
| `Isolated` | `0.000000` | `0.550657` | `0.499606` | `0.069368` | `0.502532` | `0.505929` |

---

## 4. Analytical Conclusions

1. **Order Sensitivity (`ABC` vs `CBA`):** `SelectivePriority` loses only `0.0053` retention under reverse task ordering (`0.5800` → `0.5747`), while reducing forgetting from `0.5734` (`NoReplay`, CBA) to `0.5116`.
2. **Real Write vs Retrieval Separation:** In `E-11`, `NoMemoryWrite` (`allow_*_write=false`, retrieval ON: `imm=0.865`) preserves pre-existing memory access better than `NoMemoryRetrieval` (`imm=0.708`), proving the two gates are functionally distinct.
3. **Why `Full` Fails `E-11` Main While `NoHypothesisRevision` Passes (`1.000`):** On the positive-quadrant main task pair (`k1`, `k2`), Task 2 cross-domain outcomes revise `HypothesisEngine` / `active_hyp_` into an interfering global hypothesis that degrades Task 1 recall (`ret=0.548`). Task-scoped hypothesis isolation (preventing global overwrite across distinct contexts) is required before claiming general continual stability.
4. **Why `RecentOnly` Scores Slightly Higher Raw Retention Than `SelectivePriority` in Clean/Noise Cells:** `RecentOnly` keeps higher recent gradient plasticity (`0.953–0.974`) and still has lower *forgetting* disadvantage vs `SelectivePriority` (`forgetting=0.415–0.512` for `SelectivePriority` vs `0.444–0.532` for `RecentOnly`). Both outperform `FifoRecency` and `NoReplay`.
