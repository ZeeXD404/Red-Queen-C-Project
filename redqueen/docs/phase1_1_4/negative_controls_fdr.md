# Phase 1.1.4 — Negative Controls & False Discovery Rate (FDR)

**Measured Artifact:** `redqueen/logs/phase1_1_4/discovery_lab_results.json`.

| Negative Control | Candidates | Promoted | Rejected | FDR |
|---|---:|---:|---:|---:|
| `random_noise` (70 random edges, 14 nodes, 5 rels) | `51` | `0` | `16` | **`0.0000`** |
| `spurious_correlation` (high background base rate) | `2` | `0` | `2` | **`0.0000`** |
| `misleading_temporal` (effect precedes premises) | `1` | `0` | `1` | **`0.0000`** |
| `contradictory_evidence` (50% affirmed / 50% negated) | `1` | `0` | `1` | **`0.0000`** |
| `insufficient_sample_diversity` (same triple repeated 10x) | `1` | `0` | `1` | **`0.0000`** |
| **Overall (`MkbRuleDiscoveryEngine`)** | **`56`** | **`0`** | **`21`** | **`0.0000`** |

## Simple Association Baseline Contrast
- Naive `SimpleAssociation` (temporal order check disabled, low diversity/lift thresholds) on `misleading_temporal`: **`FDR = 1.0000`**.
- `MkbRuleDiscoveryEngine` on the exact same input: **`FDR = 0.0000`** (`1` candidate rejected with temporal violation reason code `6`).
