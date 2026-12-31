# Phase 1.1.6 Multi-Seed Validation Report (B2)

**Raw Artifact:** `redqueen/logs/phase1_1_6/phase1_1_4_repaired_discovery.json`  
**Stdout Log:** `redqueen/logs/phase1_1_6/phase1_1_4_discovery_stdout.txt`  
**Rule Type Label:** `observational_composition_discovery_not_full_causality`

## Audit Defect Closed
In prior Phase 1.1.4 runs, `run_full_seed` initialized `std::mt19937 rng(seed); (void)rng;`, causing every seed to process an identical deterministic graph topology.

In Phase 1.1.6, each seed drives independent graph structure, background/decoy edge counts, temporal ordering/gaps, confidences, and split sizes under the same task specification.

## Per-Seed Dataset Fingerprints & Topology Variation

| Seed | Dataset Fingerprint (FNV-1a 64-bit) | `train_triples` | `bg_edges` | `recomb_tests` | `rel_disc_tests` | `tp` / `fp` / `fn` / `tn` | `depth_1..4_acc` | `shift_adapted` |
|------|-------------------------------------|-----------------|------------|----------------|------------------|---------------------------|------------------|-----------------|
| `101` | `e3c32b02128235f6` | `78` | `12` | `7` | `8` | `15 / 0 / 0 / 15` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |
| `202` | `3b74c162a12f4d3c` | `70` | `20` | `6` | `8` | `14 / 0 / 0 / 14` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |
| `303` | `e805522ba1323335` | `78` | `16` | `6` | `8` | `14 / 0 / 0 / 14` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |
| `404` | `33638bdd1c6b9d4c` | `83` | `20` | `7` | `8` | `15 / 0 / 0 / 15` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |
| `505` | `40989ecfa7e8e0fe` | `86` | `14` | `6` | `6` | `12 / 0 / 0 / 12` | `1.0 / 1.0 / 1.0 / 1.0` | `true` |

## Verification Observations
- All 5 dataset fingerprints are pairwise distinct.
- Training triple counts span `[70, 86]`; background/decoy edges span `[12, 20]`; held-out recombination tests span `[6, 7]`; held-out unseen relation-rule tests span `[6, 8]`.
- `DirectMemorization` was evaluated on every seed (`mem_seen_acc = 1.0`, `mem_ho_pair_acc = 0.0`, `mem_tp = 0`, `mem_fp = 0`, `mem_fn = {15, 14, 14, 15, 12}`).
- Across all 5 distinct topologies, `MkbObservationalDiscovery` achieved `1.0` on held-out pair recombination, unseen relation-rule discovery, cross-domain transfer, abstention, and depths 1–4, with `shift_adapted = true` (5/5).

## Scope Note
This closes audit item **B2** for synthetic multi-seed graph suites across 5 seeds. It demonstrates robustness to topology, decoy density, and timing variation within the tested generator family, not universal open-world generalization.
