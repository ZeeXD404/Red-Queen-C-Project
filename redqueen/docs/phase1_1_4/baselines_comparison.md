# Phase 1.1.4 — 5-Baseline Comparison Report

Source artifact: `redqueen/logs/phase1_1_4/discovery_lab_results.json` (seeds `11, 22, 33, 44, 55`).

| Method | C1 | C2 Pair | C2 Rel | C2 Cross-Domain | Rule Recall | Shift Adapted | Neg. Control FDR |
|---|---:|---:|---:|---:|---:|---|---:|
| `Memorization` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `false` | N/A |
| `SimpleAssociation` | N/A | N/A | N/A | N/A | N/A | `false` | `1.0000` (temporal) |
| `FixedRule` | `1.0000` | `1.0000` | `0.0000` | `1.0000` | `0.0000` | `false` | N/A |
| `MKB_NoDiscovery` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `false` | N/A |
| `MKB_FullDiscovery` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`true`** | **`0.0000`** (`0/56`) |
