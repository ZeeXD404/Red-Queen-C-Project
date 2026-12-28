# Stage 6.4 Benchmark Report

## Benchmark Suite Setup
- Binary: `build/bin/stage6_4_benchmark_suite` (`experiments/stage6_4_benchmark_suite.cpp`).
- Output artifacts: `logs/stage6_4/stage6_4_benchmark_raw.json`, `logs/stage6_4/stage6_4_ablation_summary.json`, `logs/stage6_4/stage6_4_resource_audit.json`.
- Held-out deterministic seeds: `{6401, 6402, 6403, 6404, 6405}` (`n = 5` per arm).
- Scenarios evaluated per arm: **15 scenarios (`S01..S15`)** covering 2-hop, 3/4-hop, multi-branch distractors, non-transitive rejection, cycle & duplicate rejection, contradictory evidence, ambiguous competing paths, missing bridge/precondition gating, OOD renamed structural transfer, constraint mismatch rejection, misleading high-surface negative transfer trap, procedural skill gating, held-out unseen OOD schema family generalization, closed-loop agent learning, and zero future-target leakage.

## Full-System (`A_Full_Stage6_4`) Scenario Results
| Scenario | Description | Pass Count (5 seeds) | Mean Score |
|---|---|---|---|
| `S01` | 2-hop relational inference (4 trials/seed) | 5/5 | 1.000000 |
| `S02` | 3-hop & 4-hop inference (4 trials/seed) | 5/5 | 1.000000 |
| `S03` | Multi-branch distractors (beam vs greedy trap) | 5/5 | 1.000000 |
| `S04` | Non-transitive relation rejection | 5/5 | 1.000000 |
| `S05` | Cycle & duplicate path traps | 5/5 | 1.000000 |
| `S06` | Contradictory evidence abstention | 5/5 | 1.000000 |
| `S07` | Ambiguous competing paths abstention | 5/5 | 1.000000 |
| `S08` | Missing bridge & precondition gating | 5/5 | 1.000000 |
| `S09` | Structural transfer renamed OOD target | 5/5 | 0.898065 |
| `S10` | Structural transfer constraint check | 5/5 | 1.000000 |
| `S11` | Negative transfer misleading surface trap | 5/5 | 1.000000 |
| `S12` | Procedural skill gating | 5/5 | 1.000000 |
| `S13` | OOD held-out structure family generalization | 5/5 | 0.911417 |
| `S14` | Closed-loop agent learning | 5/5 | 1.000000 |
| `S15` | Zero future-target leakage & budget | 5/5 | 1.000000 |

- **Overall Arm A Pass Rate**: `1.000000` (`100.00%`, `std = 0.000000`, `95% CI = [1.000000, 1.000000]`).
- **Mean Continuous Score**: `0.987299`.
- **Unit/Contract Suite (`test_stage6_4_multihop_transfer`)**: `18/18 PASS`.
