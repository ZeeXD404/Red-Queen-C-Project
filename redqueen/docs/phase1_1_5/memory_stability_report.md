# Phase 1.1.5 — Memory Stability Across Workloads

Measured via `mallinfo2().uordblks` in `phase1_1_5_backend_parity_lab` and `test_stage6_1_hardening`:

| Workload | `uord_mid` (B) | `uord_end` (B) | `delta_mid_to_end` (B) | Cross-Backend Identical? |
|---|---:|---:|---:|---|
| `mkb_repeated_update_200` | `258,608` | `258,608` | **`0`** | Yes (`AVX2 == Scalar == Debug`) |
| `mkb_conflict_update_1200` | `259,904` | `259,904` | **`0`** | Yes (`AVX2 == Scalar == Debug`) |
| `agent_mkb_on_600` (warm-up) | `2,012,640` | `2,511,072` | `+498,432` | Yes (`AVX2 == Scalar == Debug`) |
| `agent_high_hyp_conflict_1200` (warm-up) | `2,658,928` | `2,967,840` | `+308,912` | Yes (`AVX2 == Scalar == Debug`) |
| `LRS-3` 10k-step horizon (`5k -> 10k`) | — | — | **`+251,120`** (`<= 262,144`) | Yes (`AVX2 == Scalar`) |

Zero leaks detected under `LSan` across `test_phase1_1_2_safety` and `test_phase1_mkb`.
