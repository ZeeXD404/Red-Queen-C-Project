# Phase 1.1.3 — 4-Arm Ablation Results

Multi-seed (`{101, 202, 303}`), raw log: `logs/phase1_1_3/integration_lab_results.json`:

| Arm | Runs | Mean MSE | Multi-Hop OK | Conflict Blocked | Flow Complete |
| --- | ---: | ---: | ---: | ---: | ---: |
| `A_MKB_OFF` | 3 | `0.179015` | `0/3` | `0/3` | `0/3` |
| `B_Retrieval_Only` | 3 | `0.178773` | `0/3` | `3/3` | `0/3` |
| `C_Retrieval_Multihop` | 3 | `0.178773` | `3/3` | `3/3` | `0/3` |
| `D_Full_Native_MKB` | 3 | `0.178773` | `3/3` | `3/3` | `3/3` |
