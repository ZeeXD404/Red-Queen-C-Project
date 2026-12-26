# Stage 6.2 — Continual Learning Experiments

**Result Artifact:** `redqueen/logs/stage6_2_continual_results.json`  
**Source Fingerprint:** `e826b4d0a6a56e4e` (`66` files)  
**Test Suite:** `16 PASSED, 0 FAILED` (AVX2 Release, Scalar `-mno-avx2`, and `ASan+UBSan+LSan`)  
**Seeds:** `202610, 202620, 202630`

## Summary of Experimental Evidence (`CL-1..CL-10`)

| Check | Description | Key Measured Result | Status |
|---|---|---|---|
| **CL-1** | Overlapping sequential tasks (`Exp A1b`, 3 seeds) | Stabilized: `A=0.0201 -> 0.7329`, `B=0.1614`, `forg=0.7128` vs NoReplay+NoEWC: `A=0.0239 -> 0.9810`, `B=0.0595`, `forg=0.9571` | PASS |
| **CL-2a** | DAM radial shell disambiguation (`0, +8, +16`) | `mse = 0.000000, 0.000000, 0.000636` | PASS |
| **CL-2b** | Agent collinear shifted sequence (`Exp A3`) | `e0=0.0583`, `e8=0.2086`, `e16=0.0457`, **`mean=0.1042`** (vs historical baseline explosion `127.4`) | PASS |
| **CL-3** | Disjoint 4-task sequence `A->B->C->D` (3 seeds) | Stabilized: `forg=0.0847`, `final_mse=0.1227` vs NoReplay+NoEWC: `forg=0.1137`, `final_mse=0.1431` | PASS |
| **CL-4a** | Contradictory target (`Exp A2: A -> -A`) deferral | `deferred=1`, `unresolved=2`, `selected_conflicted_in_replay=false` | PASS |
| **CL-4b** | Explicit DAM conflict resolution | `dam_versions=2`, `resolved_ok=true`, `unresolved_after=0` | PASS |
| **CL-5a** | `SelectivePriority` vs `NoReplay` (EWC ON) | `mean=0.447136` vs `0.519328` | PASS |
| **CL-5b** | EWC ON/OFF ablation | `ewc_on_forg=0.712804` vs `ewc_off_forg=0.729356` | PASS |
| **CL-6a** | `PredictiveCodingNetwork` EWC + `structural_reorganize()` | `imp=0.150200`, `hidden=16`, finite & aligned | PASS |
| **CL-6b** | `ContinuousTimeModel` (CfC) irregular `dt` replay | `drift=0.000000` (exact live hidden state preserved) | PASS |
| **CL-6c** | `EpropRecurrentNetwork` (ALIF) replay + pruning protection | `imp=4.996664`, `active_syn=232` | PASS |
| **CL-6d** | `LatentWorldModel` transition replay isolation | `drift=0.000000`, `nodes=1` unchanged, `wm_replay_loss=0.338159` | PASS |
| **CL-7** | Cross-subsystem routing & VSA semantic promotion | `pc=2,cfc=2,eprop=2,wm=1,vsa=2,deferred=0` (`symbolic_promotions=2`, `total_replayed=17`) | PASS |
| **CL-8** | Schema validation & near-duplicate compression | `rejected_invalid=5`, `deduplicated=1`, `bank_size=1` (`support_count=2`) | PASS |
| **CL-9** | 5,000-step long-horizon boundedness | `max_bank=128/128`, `max_bytes=108768/524288`, `evicted=4872`, `replayed=160` | PASS |
| **CL-10** | Bit-level `OFF == TRACE` determinism & `cl.*` events | `exact_predictions=true`, `exact_stats=true`, `unique_cl_events=5`, `total_cl_events=52` | PASS |

## Honest Interpretation of Overlapping-Task Retention (`CL-1`)

For overlapping nonlinear functions sharing the exact same input domain `[-1, 1]^4` with opposing outputs (`Task A` vs `Task B`), a single shared parameter space **cannot** simultaneously minimize both tasks to zero without task-conditioning or separate output heads. Stage 6.2 produces a real, honest **stability-plasticity Pareto trade-off**:
- Without replay/EWC: Task A collapses (`0.0239 -> 0.9810`), while Task B reaches `0.0595`.
- With `SelectivePriority + EWC`: Task A forgetting drops by **`0.2443`** (`0.9571 -> 0.7128`, `A_after = 0.7329`), while Task B reaches `0.1614`, improving combined mean error from `0.5203` to `0.4471`.

## Cross-Suite Continual Results
- `iter2_reliability_audit`: `Interleaved A_after_B` improved from prior baseline `0.462939 (9/10)` to **`0.450766 (10/10)`**; raw `pc_net` `Seq A_after_B` moved slightly `0.91157 -> 0.907129 (1/10)` (expected because `iter2_audit` feeds raw `pc_net` directly without `cl_bank_`).
- `generalization_suite_12cat` (`cat12_cross_task_continual_transfer`): **`10/10` pass**, `A_after_B_mse = 0.011033` vs `no_consol = 0.060597` (`taskB_mse = 0.009675`).
- `red_queen_lab` (`cat_09_continual_learning`): `ReplayMSE = 0.000378` vs `NoReplay = 0.152901`.
