# Red Queen — Iteration 3 Software Reliability, Memory Safety & Performance Audit

## 1. Compiler Hygiene & Static Audit
- **Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0`
- **Strict Flags:** `-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`
- **Result:** All **`17` binaries** compile cleanly with **`0` warnings**.
- **Domain-hint / placeholder hygiene:** `CLEAN` (`0` hits in `redqueen/include` and `redqueen/src`).
- **Missing static analyzer note (`OBSERVED`):** `clang-tidy` / `cppcheck` were not invoked in this audit; this relies on GCC 12 `-Wall -Wextra -Wpedantic -Werror` plus runtime sanitizers.

## 2. Memory Safety & LeakSanitizer Verification

### 2.1 Sanitizer Results (Actual Executed Runs)
| Target | Sanitizers Active | `detect_leaks` | Exit Code | Findings |
|---|---|---|---|---|
| `test_stage1_math` | ASan + UBSan + **LSan** | **1 (Enabled!)** | **`0`** | Zero leaks, zero UB, zero ASan errors |
| `test_stage4_memory` | ASan + UBSan + **LSan** | **1 (Enabled!)** | **`0`** | Zero leaks, zero UB, zero ASan errors |
| *(Environment probe)* | LSan synthetic `new int[4]` | 1 | `1` (caught!) | Confirms **LSan IS fully supported** inside this gVisor container |
| `test_stage8_integration` (ASan+UBSan) | Timed out in single-threaded compile inside Iteration 3 tool call (`360s` RPC limit); **previously PASS** in Iter 2 with `detect_leaks=0`. | — | **BLOCKED (Iter 3 re-run timeout)** | Re-run with parallel object compilation (`-j4`) + `detect_leaks=1` recommended |

*Important discrepancy noted:* `redqueen/Makefile:167` disables LeakSanitizer (`ASAN_OPTIONS=detect_leaks=0`), even though **LSan works inside this Linux/gVisor environment**! Enabling `detect_leaks=1` catches true STL leaks that `MemoryTracker` cannot see.

### 2.2 `MemoryTracker` Blind Spot (`F-08`, P1, CONFIRMED)
- **Location:** `redqueen/include/redqueen/core/memory_arena.hpp:23-73, 151, 160`
- **Empirical Proof (Probe 5):**
  - Allocating `std::vector<double>(262144)` (`2,097,152` bytes): **`MEMTRACKER_STD_VEC_DELTA = 0 bytes`**!
  - Allocating `math::Vector(262144)` (`2,097,152` bytes via `AlignedBuffer`): **`ALIGNED_BUF_DELTA = 2,097,152 bytes`**.
- **Impact:** `tracked_live_bytes=0` **only proves `AlignedBuffer` (`math::Vector`/`Matrix`) balance**, NOT zero leaks across `std::vector`, `std::string`, `std::unordered_map`, `std::deque`, or `std::shared_ptr` (heavily used in `VsaReasoningEngine`, `DenseAssociativeMemory`, `MathProcessor`, `MechanismSynthesizer`, `DiagnosticSession`).

### 2.3 Additional C++20 Reliability Findings
- **Unbounded Containers (`OBSERVED`):**
  - `VsaReasoningEngine::symbols_` / `symbol_order_` (`vsa_reasoning.cpp:75-88`): grows without bound.
  - `MathProcessor::discovery_records_` / `MechanismSynthesizer::records_` / `accepted_graphs_`: no ring/eviction cap.
  - `RedQueenAgent::dynamic_objectives_` / `mechanism_records_` / `obj_signal_hist_`: verify growth caps for multi-day Android daemon operation.
- **Unsigned Integer Underflow (`F-14`, P2, OBSERVED):** `associative_memory.cpp:74` computes `step - records_[i].timestamp_step` without checking `step >= timestamp_step`.
- **`std::clamp` Precondition Violation on NaN (`OBSERVED`):** `cfc_cell.cpp:338`, `working_memory.cpp:30`, `cognitive_controller.cpp:81`, `world_model.cpp:798, 1516, 1518` invoke `std::clamp(x, lo, hi)` on potentially non-finite `x`.
- **Exception Safety & `std::aligned_alloc` (`OBSERVED`):** `AlignedBuffer` (`memory_arena.hpp:144`) passes `padded_bytes` aligned to 64 (valid C++20 requirement: multiple of alignment), handles `nullptr` with `std::bad_alloc`, and uses RAII cleanly. Note `operator=` (`lines 101-106`) releases before reallocating (basic exception safety, not strong commit-or-rollback if `allocate()` throws).
- **Concurrency & Thread Safety (`OBSERVED`):** `DiagnosticSession` passed 6-thread stress in `test_diagnostics` (`26/26 PASS`). `RedQueenAgent` itself is **single-threaded / non-thread-safe** (acceptable for single cognitive loop, requires explicit synchronization/actor queue when integrated with Android UI/audio/vision threads).

## 3. Performance & Scaling Benchmarks (Measured, `-O2 -mavx2`)

| Benchmark | Measured Runtime | Peak Tracked / RSS | Note |
|---|---|---|---|
| `200x GEMV(512x512)` | SIMD `14.60 ms` vs Scalar `50.09 ms` (`3.43x`) | `2.06 MB` / `8.2 MB` | Solid SIMD speedup |
| `LTC-RK4 100 steps (in=4, h=24, sub=10)` | `6.37 ms` (`63.7 us/step`) | — | Allocates `5` `Vector`s/substep (`F-13`) |
| `RedQueenAgent::deliberate_step` x100 (`obs_dim=4`) | `25.68 ms` (`0.257 ms/step`) | `2.05 MB` | No goal/planning active |
| `RedQueenAgent::deliberate_step` x100 (`obs_dim=16`) | `31.84 ms` (`0.318 ms/step`) | `2.05 MB` | Sub-linear scaling at low D |
| `RedQueenAgent::deliberate_step` x100 (`obs_dim=32`) | `36.53 ms` (`0.365 ms/step`) | `2.05 MB` | Smooth scaling up to 32D |
| `open_ended_discovery_suite` `test_e` (5 seeds) | `31,960 ms` (`~6.39 s/seed`) | `2.03 MB` / `9.5 MB` | Planning loop bottleneck |
| `reengineering_lab --full` (7 experiments) | `139,783 ms` (`exp_g`: `82.5 s` / 20 seeds) | `4.79 MB` / `13.5 MB` | ~`4.13 s/seed` in hierarchical planning |
| `test_diagnostics` overhead | `OFF=6.51%`, `INFO=10.83%`, `DEBUG=16.93%`, `TRACE=14.29%` | `0.43 MB` peak | `exact_parity=true` across all 6 levels |
| `long_run_400_memory_rls_stress` (Iter 2 log) | — | Flat RSS `13,100 KB` | Zero RSS growth over 400 steps |

### Per-Step Allocation Hotspots (`F-13`, P2, OBSERVED)
- `include/redqueen/math/calculus.hpp:36`: `rk4_step()` allocates `k1, k2, k3, k4, y_tmp` on every substep (up to `20,480` heap allocations per stiff LTC call).
- `src/neural/cfc_cell.cpp:42, 46, 204-208, 252-257`: allocates temporary `Vector`s on every step instead of reusing member scratch buffers.
- `src/neural/eprop_rnn.cpp:91`: allocates `syn_in`, `syn_rec` on every `step()`.
- **Android Implication:** High allocator churn causes cache misses and contention on mobile `scudo`/bionic allocators; reusable scratch buffers (or `BumpArena`!) would eliminate this overhead cleanly.

## 4. Determinism & Reproducibility
- `ExactBitIdentical=true` verified on `red_queen_lab` (10/10), `stage11_cognitive_audit` (8/8), `reengineering_lab --full` (7/7), and `test_diagnostics` (all 6 levels produce `state_hash=2a213a44459d608d`).
- `-ffp-contract=off` prevents FMA rounding drift across builds.
- Single remaining caveat: `red_queen_lab.cpp` omits `ExperimentFingerprint` output in its JSON report (`F-09`).
