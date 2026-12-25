# Red Queen — Iteration 3 Validation Matrix

**Source Fingerprint:** `aecf5cfabb09a656 (58 files)` (Frozen, unmodified)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`, `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`  
**Platform:** Linux `x86_64` (gVisor 4.19, 4 CPUs)

## 1. Build, Unit Tests & Sanitizers

| Suite / Check | Exit | Status | Key Measured Evidence | Verification Level |
|---|---:|---|---|---|
| Strict build (all 17 binaries) | 0 | **PASS** | `0` warnings under `-Wall -Wextra -Wpedantic -Werror` | CONFIRMED |
| Domain-hint & placeholder grep | 0 | **PASS** | `CLEAN` (`0` hits in `redqueen/include`, `redqueen/src`) | CONFIRMED |
| `test_stage1_math` | 0 | **PASS** | SIMD/scalar diff `2.13e-14`; `200x GEMV(512)` `14.60 ms` vs `50.09 ms` | CONFIRMED |
| `test_stage1_math` (ASan+UBSan+**LSan**) | 0 | **PASS** | `detect_leaks=1`, zero leaks/UB | CONFIRMED |
| `test_stage2_contracts` | 0 | **PASS** | Contract invariants verified | CONFIRMED |
| `test_stage3_neural` | 0 | **PASS** | PC FE `0.354 -> 0.153`, CfC loss `0.157 -> 1.38e-5`, e-prop repro | CONFIRMED |
| `test_stage4_memory` | 0 | **PASS** | `cat` DAM p=8 `100%` (orthogonal keys); isolated CLS replay `4.34e-6` vs `0.0292` | CONFIRMED |
| `test_stage4_memory` (ASan+UBSan+**LSan**) | 0 | **PASS** | `detect_leaks=1`, zero leaks/UB | CONFIRMED |
| `test_stage5_reasoning` | 0 | **PASS** | VSA `Peso` (`sim=0.701`), BIC deg=2 (`3.14e-5`), PBWM `100%` | CONFIRMED |
| `test_stage6_simulation` | 0 | **PASS** | ObsMSE `0.305 -> 0.0178`, CEM ret `-6.36` vs random `-21.05` | CONFIRMED |
| `test_stage8_integration` | 0 | **PASS** | Regime1 Adaptive `0.0030` vs Frozen `0.2818`, `avg_step=0.332 ms` | CONFIRMED |
| `test_stage8_integration` (ASan+UBSan) | — | **BLOCKED** | Single-threaded compile hit 360s RPC timeout in Iter 3 (passed in Iter 2 w/ `detect_leaks=0`) | OBSERVED |
| `test_v2_adaptive` | 0 | **PASS** | All v2 unit checks pass (`live_bytes=0`) | CONFIRMED |
| `test_diagnostics` | 0 | **PASS** | `26/26 PASS`, bit-exact `state_hash=2a213a44459d608d` across all 6 levels | CONFIRMED |

## 2. Benchmark & Experiment Suites (With Honest Ablation Check)

| Suite / Experiment | Printed Status | Audit Verdict | Measured Evidence | Time (ms) |
|---|---|---|---|---:|
| `red_queen_lab` (10 categories) | `10/10 PASS` | **PASS** *(missing FP in JSON, `F-09`)* | `ExactBitIdentical=true`, `verify_lab_logs.py` PASS | 9,055 |
| `stage11_cognitive_audit` (8 pillars) | `8/8 PASS` | **PASS** | `ExactBitIdentical=true`, `verify_lab_logs.py --stage11` PASS | 26,793 |
| `open_ended_eval` (4 tests) | `4/4 PASS` | **PASS** | `U1=-15.17`, `U2=0.0336`, `U3=20.4`, `U4=0.0688` | 28,138 |
| `reengineering_lab --full` (`exp_a`) | `PASS` | **PARTIAL (`F-03`)** | `v2_util=0.7673` **< `no_disc_abl=0.7846`** | 6,149 |
| `reengineering_lab --full` (`exp_b`) | `PASS` | **PARTIAL (`F-03`)** | `adapt_util=0.3328` **< `fixed2D_abl=0.3630`** | 5,117 |
| `reengineering_lab --full` (`exp_c..f`) | `PASS` | **PASS** | `exp_c=2.88e-8`, `exp_d=-13.41`, `exp_e=2.03`, `exp_f=0.0223` | 51,000 |
| `reengineering_lab --full` (`exp_g`, 20 seeds) | `PASS` (19/20) | **PARTIAL** | `latch=1.000` (20/20), **`seed=114` dist `1.26685`** | 82,518 |
| `invention_lab` (`exp1`, 15 cases) | `PASS` (12/15) | **PARTIAL (`F-03`)** | `full_ood=0.3493` **> `no_gate_ood=0.2997`** | 1,437 |
| `invention_lab` (`exp2`, `exp3`) | `PASS` (5/5) | **PASS** | `exp2`: `0.0616 vs 0.0980` (`reuses=7`); `exp3`: `0.1412 vs 0.1682` | 4,238 |
| `invention_lab` (`exp4` L3, 5 seeds) | **`FAIL` (0/5)** | **FAIL (`F-01`, `F-02`)** | `L3_taskA_ret=1.55564` (Bayes conflict `0.6587 > 0.65` + global hyp + orphaned CLS) | 3,838 |
| `discovery_suite` (`test_a`, `test_b`) | `PASS` (5/5) | **PASS** | `test_a`: `0.0634 vs 0.6332`; `test_b`: `0.2180 vs 0.6296` | 1,051 |
| `discovery_suite` (`test_c`) | `PASS` (5/5) | **PARTIAL (`F-03`)** | `tail_mse_dyn=0.2376` **> `static6=0.2339`** | 4,276 |
| `discovery_suite` (`test_d`) | `PASS` (5/5) | **PARTIAL (`F-03`)** | `post_shift_mse_on=0.4191` **> `off_abl=0.4184`** | 2,925 |
| `discovery_suite` (`test_e`, 5 seeds) | **`FAIL` (2/5)** | **FAIL (`F-04`, `F-05`)** | `rq_ret=-168.408` **< `no_sub_abl=-148.326`** (`9554`, `9660`, `9713` fail) | 31,960 |

## 3. Iteration 3 Forensic Isolation Probes (`/tmp/rq_iter3_probes.cpp`, deleted after run)

| Probe | Status | Confirmed Finding |
|---|---|---|
| Probe 1: `exp4` L3 Isolation + Oracle Conflict | **CONFIRMED** | `E[(fA-fB)^2]=2.6349`, Bayes floor `0.6587`; `replay40` delta = **`0.0000`** (`F-01`); `reset_hyp` `-0.3944` on same-dist / `-0.1551` on disjoint (`F-02`) |
| Probe 2: Causal Subsystem Ablations (10 seeds) | **CONFIRMED** | `NO_HYP_RESET` delta `0.1677`; `NO_SPIKING` `0.0172`; `NO_CFC` `0.0078`; `NO_CONCEPT_MEM` `0.0057` |
| Probe 3: DAM Clustered-Distractor Sweep (10 seeds) | **CONFIRMED** | **`0/10` hits** at `dim=8,16,32,64` (`p=6,8,16`); `exp(16*cos)` only `0–2/10` hits (`F-06`) |
| Probe 4: Risk Kernel & `enable_plasticity=false` | **CONFIRMED** | Parallel `2.8163 > Perp 1.9968` (17 samples); `1.5378 > 1.0018` (9 samples) (`F-04`); `plasticity=false` skips hazard recording (`F-05`) |
| Probe 5: Numerical Edges & `MemoryTracker` | **CONFIRMED** | CfC `dt=1e-12 -> -0.1139`; PC/CfC propagate NaN; e-prop swallows NaN -> `fr=0`; `SelfEvaluator` NaN -> `lr=0.10 (2x!)`; `linalg` `clip_norm`/`1e200`/`1e-200` defects; `MemoryTracker` `std::vector` delta = `0 bytes` (`F-08`) |
| Probe 6: `MechanismSynthesizer` Far-OOD (5 seeds) | **EXPERIMENTALLY SUPPORTED** | `5/5` accepted, `interior_cv=0.0010+-0.0015`, **`far_ood=0.5399+-1.0038`** (`const=2.3215`) (`F-16`) |

## 4. Complete Findings Registry

| ID | Priority | Verification | Module | Summary |
|---|---|---|---|---|
| `F-01` | **P0** | CONFIRMED | `red_queen_agent.cpp`, `associative_memory.cpp` | `cls_.pc_` replay is orphaned (never read by `RedQueenAgent`) |
| `F-02` | **P0** | CONFIRMED | `red_queen_agent.cpp:1836`, `invention_and_emergence_lab.cpp:552` | `exp4` L3 has irreducible Bayes conflict (`0.6587 > 0.65`) + global `active_hyp_` override |
| `F-03` | **P0** | OBSERVED | `exp1`, `test_c`, `test_d`, `exp_a`, `exp_b` | Structural PASS gates mask negative ablations |
| `F-04` | **P1** | CONFIRMED | `world_model.cpp:1730-1763` | Unnormalized isotropic `estimate_segment_risk()` penalizes parallel slide +41–53% over crossing |
| `F-05` | **P1** | CONFIRMED | `red_queen_agent.cpp` | `enable_plasticity=false` suppresses test-time hazard recording |
| `F-06` | **P1** | CONFIRMED | `associative_memory.cpp:109-152` | DAM `0/10` hits under clustered distractors across `8D..64D` |
| `F-07` | **P1** | CONFIRMED | `cognitive_controller.cpp:49`, `neural/*.cpp`, `associative_memory.cpp` | `SelfEvaluator` gives 2x LR on NaN state; missing neural/DAM `std::isfinite` guards |
| `F-08` | **P1** | CONFIRMED | `core/memory_arena.hpp:23-73` | `MemoryTracker` tracks only `AlignedBuffer` (misses STL heap allocations) |
| `F-09` | **P1** | CONFIRMED | `audit_manifest.json`, `/logs/`, `red_queen_lab.cpp` | Stale manifests, orphaned root `/logs/`, missing fingerprint in `red_queen_lab` |
| `F-10` | **P1** | CONFIRMED | `neural/cfc_cell.cpp:59-63, 156, 216` | CfC `time_gate(dt->0)=0.5` discontinuity; `ExactRK4LTC` skips backbone learning |
| `F-11` | **P2** | OBSERVED | `arch/cognitive_contracts.hpp`, `red_queen_agent.hpp` | `IPlasticityRule` unimplemented; concrete ownership blocks swappable modules |
| `F-12` | **P2** | OBSERVED | `diag/` <-> `engine/` | Circular include coupling & zero direct diagnostic events in subsystems |
| `F-13` | **P2** | OBSERVED | `math/calculus.hpp:36`, `cfc_cell.cpp`, `eprop_rnn.cpp` | Per-step heap allocations (up to `20,480` per stiff LTC-RK4 call) |
| `F-14` | **P2** | CONFIRMED | `math/linalg.cpp`, `activations.hpp`, `associative_memory.cpp:74` | `clip_norm` NaN skip, `1e200` overflow, `1e-200` underflow, unsigned `step` underflow |
| `F-15` | **P2** | OBSERVED | `src/` | 5 monolithic files hold 10,459 lines (~73% of `src/`) |
| `F-16` | **P2** | EXPERIMENTALLY SUPPORTED | `mechanism_synthesizer.cpp` | High far-OOD extrapolation variance (`0.54 +- 1.00`) & fixed 17-`CompOp` ceiling |
| `F-17` | **P3** | OBSERVED | `core/memory_arena.hpp:172` | `BumpArena` unused in production `src/` (tested only in `test_stage1_math`) |
| `F-18` | **P3** | OBSERVED | `core/fingerprint.hpp:62-96` | `hash_source_tree()` lacks extension filter and path/content delimiter |
