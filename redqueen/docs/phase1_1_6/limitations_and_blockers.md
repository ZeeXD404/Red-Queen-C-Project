# Phase 1.1.6 Limitations and Blockers

This report documents every remaining hard blocker, methodological limit, and test-comparator nuance honestly without minimization or inflation.

## 1. Hard Blocker — Phase 0 Archived Binary/Source Parity (`BLOCKED`)
- **Status:** **`BLOCKED`** (unchanged from Phases 1.1.1–1.1.5).
- **Reason:** The original independent Phase 0 archived source tree / reference binary fixture is not present in the repository.
- **What IS verified:** `test_phase0_p0_closure` passes `30/30` (AVX2 and Scalar), and `enable_mkb_cognitive_coupling` defaults to `false` with bit-exact internal MKB-OFF determinism.
- **What is NOT claimed:** Internal determinism does not substitute for parity against an independent archived Phase 0 binary. No Phase 0 artifacts or hashes were fabricated.

## 2. Observational vs Full Interventional Causal Discovery
- `src/mkb/mkb_rule_discovery.cpp` performs **observational composition discovery** using co-occurrence, temporal precedence, support/contradiction ratios, and statistical lift.
- It is explicitly labeled `observational_composition_discovery_not_full_causality`. It does not implement interventional `do()`-calculus, unobserved-confounder adjustment, or arbitrary non-binary program synthesis.

## 3. `insufficient_sample_diversity` Comparator Nuance
- In `phase1_1_4_repaired_discovery.json`, `SimpleAssociation` scored `0 / 5` on `insufficient_sample_diversity` alongside MKB Discovery (`0 / 5`).
- Cause: `eval_simple_association` iterates over unique `(src, r1, mid, r2, tgt)` edges in `store.relations()`, which deduplicates repeated identical triples, keeping unique support below threshold. MKB Discovery explicitly rejects all `5 / 5` via its sample-diversity gate (`mkb_rejected = 5`).

## 4. Qualified Negative-Control Scope
- MKB Discovery promoted `0 / 383` negative-control candidates across 5 synthetic distributions and 5 seeds (compared to `173 / 383` for `SimpleAssociation`).
- This is strictly an empirical result on the tested suite — **not** a universal proof of `FDR = 0` across arbitrary real-world graphs.

## 5. `A_MKB_OFF` Partial Neural Adaptation in B1 Probe 3
- On `2hop_after_online_update`, `A_MKB_OFF` still adapts partially through the underlying neural/local path (`mse_ep2_online=0.210448`, `acc_ep2_online=0.800000`).
- Full Native MKB (`D`) still achieves the lowest MSE (`0.164586`, `acc=1.000000`), and the stark gap against static multi-hop `C` (`mse=1.545262`, `acc=0.000000`) isolates the necessity of online MKB updates.

## 6. Cross-Backend Parity Architecture Scope
- Bit-exact AVX2 vs Scalar parity (`mismatches=0`, `max_abs_diff=0.0`) was measured on Linux `x86_64` with `avx avx2 fma sse4_2` hardware flags, `g++`, `-O2`, and `-ffp-contract=off`.
- ARM64/NEON, MSVC/Clang differences, or `-ffast-math` / FMA-contracted builds are out of scope for this measurement.

## 7. Allocator Accounting Scope Under Sanitizers
- Under ASan, `glibc mallinfo2()` reports `uordblks=0` because ASan intercepts heap allocations with its own allocator, and `VmRSS` increases significantly (`~854 MB` for `test_stage6_2_integrity_repair`) due to shadow memory. Leak-freedom is verified by LSan (`detect_leaks=1`), while heap plateau numbers come from non-sanitized Release AVX2 runs.

## 8. Phase Boundary & Roadmapping
- Phase 1.2 and Phase 2 have **not** been started. All results here are within Phase 1.1.6 closure scope on synthetic research benchmarks.
