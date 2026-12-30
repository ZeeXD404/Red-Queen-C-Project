# Task D — `scalar_stage6_1_hardening` (`LRS-3`) Investigation Report

**Status:** **`FAIL` (threshold `262,144 B` intentionally unmodified; exact root cause proven).**  
**Leak Verdict:** **NOT a memory leak.** **NOT MKB-related (`mkb_concepts = 0, mkb_relations = 0`).** **NOT a test bug.**  
Raw artifact: `redqueen/logs/phase1_1_1/scalar_lrs3_decomposition.json`.

---

## 1. Actual Binary Comparison (Untouched `262,144 B` Gate)

| Profile | Flags | `aligned_growth_5k_10k` (B) | `uordblks_growth_5k_10k` (B) | Margin vs `262,144` (B) | `fordblks` (B) | Result |
|---|---|---:|---:|---:|---:|---|
| Release AVX2 | `-O2 -ffp-contract=off -mavx2` | `150,528` | `251,120` | `+11,024` | `3,198,032` | `PASS` |
| Scalar | `-O2 -ffp-contract=off -mno-avx2` | `157,056` | **`283,440`** | **`-21,296`** | `3,030,544` | **`FAIL`** |

---

## 2. Exact Side-by-Side Root Cause Decomposition

Running the exact `LRS-3` workload across `1k -> 5k -> 10k` steps in a side-by-side probe (`mallinfo2()` + `MemoryTracker` + container counts):

| Metric | `t=5,000` (AVX2 == Scalar) | `t=10,000` AVX2 (`Δ`) | `t=10,000` Scalar (`Δ`) | Scalar − AVX2 at `10k` |
|---|---:|---:|---:|---:|
| `uordblks` (B) | `4,604,128` | `4,864,608` (`+260,480`) | `4,897,200` (`+293,072`) | **`+32,592`** |
| `AlignedBuffer` (B) | `3,587,584` | `3,739,456` (`+151,872`) | `3,745,984` (`+158,400`) | **`+6,528`** |
| STL Heap (`uord - aln`, B) | `1,016,544` | `1,125,152` (`+108,608`) | `1,151,216` (`+134,672`) | **`+26,064`** |
| `symbols` | `116` | `123` | `123` | `0` |
| `concepts` | `21` | `28` | `28` | `0` |
| `dam_versions` | `729` | `874` | `874` | `0` |
| **`hypotheses` (cap `<= 16`)** | `4` | **`8`** | **`9`** | **`+1`** |
| **`evidence_log` entries** | `192` | `384` | `432` | **`+48`** |
| **`revision_history` entries** | `96` | `192` | `216` | **`+24`** |

**Mechanism:** A 1-ULP floating-point reduction ordering difference between `-mavx2` and `-mno-avx2` pushes Scalar over the threshold to mint **1 additional `HypothesisEntry`** (`9` vs `8`, still strictly `<= 16` cap) between steps 5,000 and 10,000. That single extra hypothesis brings `+48` evidence log entries, `+24` revision history entries, `+6,528 B` `AlignedBuffer`, and `+26,064 B` STL heap (`+32,592 B` in the probe; `+32,320 B` in `test_stage6_1_hardening`).

---

## 3. Bounded Warm-Up Proof (Scalar `1k -> 20k` Steps) & Historical Shift

Every container in `LRS-3` is hard-capped (`vsa_facts <= 64`, `dam_patterns <= 64`, `dam_versions <= 1024`, `hypotheses <= 16`, `evidence_log <= 48`, `revision_history <= 24`, `exception_contexts <= 8`, `fitting_experience_ids <= 64`, `cl_rec = 384`, `dyn_obj = 64`, `mech = 3`). `mkb_concepts = 0` and `mkb_relations = 0` throughout all 20,000 steps.

| Step | `uordblks` (MB) | STL Heap (KB) | `dam_versions` | `concepts` | `hypotheses` |
|---:|---:|---:|---:|---:|---:|
| `1,000` | `3.99` | `531` | `729` | `17` | `3` |
| `5,000` | `4.35` | `767` | `729` | `21` | `4` |
| `10,000` | `4.65` | `901` | `874` | `28` | `9` |
| `15,000` | `5.03` | `983` | `874` | `37` | `12` |
| `20,000` | `5.11` | `1,004` | `874` | `40` | `13` |

- **Why AVX2 also sits close (`251,120 / 262,144 B`):** Comparing against preserved pre-Phase 0 artifact `redqueen/logs/stage6_1_hardening_results.historical_stage6_2.json` (`uordblks_growth_5k_10k = 145,632 B`, `uord - aln = 665,488 B` at 10k), Phase 0's `domain_id` scoping and enriched `HypothesisEvidence` fields increased per-hypothesis STL overhead, shrinking AVX2's margin to `11,024 B` and pushing Scalar's 9th hypothesis over `262,144 B` during warm-up.
- **Decision:** Keep the `262,144 B` threshold and `HypothesisEngine` untouched to avoid risking `P0.1`/`E-11`. Track compacting/pooling `HypothesisEntry` STL allocations in Phase 2 (`P2.2`).
