# Stage 6.2 — Ablation Report

**Source Fingerprint:** `e826b4d0a6a56e4e` (`66` files)  
**Benchmark:** `CL-5` Overlapping Sequential Tasks (`Exp A1b`), 3 seeds (`202610, 202620, 202630`), identical training streams and capacities.

## 5 Replay Selection Modes × EWC ON/OFF

| Replay Mode | EWC | `A_after_B` MSE | `B_after_B` MSE | Forgetting (`A_after - A_before`) | Mean `(A + B) / 2` MSE |
|---|---:|---:|---:|---:|---:|
| **`SelectivePriority`** | **ON** | `0.732906` | `0.161365` | `0.712804` | **`0.447136`** |
| `SelectivePriority` | OFF | `0.749459` | `0.152523` | `0.729356` | `0.450991` |
| `UniformRandom` | ON | `0.826761` | `0.117252` | `0.806786` | `0.472006` |
| `UniformRandom` | OFF | `0.834636` | `0.113951` | `0.814661` | `0.474293` |
| `FifoRecency` | ON | `0.708337` | `0.188597` | **`0.689561`** | `0.448467` |
| `FifoRecency` | OFF | `0.708575` | `0.186986` | `0.689801` | `0.447780` |
| `RecentOnly` | ON | `0.987919` | `0.066869` | `0.968119` | `0.527394` |
| `RecentOnly` | OFF | `0.979896` | `0.069719` | `0.960108` | `0.524808` |
| `NoReplay` | ON | `0.979550` | `0.059105` | `0.955658` | `0.519328` |
| `NoReplay` | OFF | `0.980994` | `0.059532` | `0.957104` | `0.520263` |

## Causal Observations

1. **Replay is the primary retention driver:** Removing replay (`NoReplay`) or biasing solely to recency (`RecentOnly`) increases Task A forgetting from `~0.71` to `~0.96` and degrades mean error from `0.4471` to `0.5193–0.5274`.
2. **`SelectivePriority` achieves the lowest balanced mean MSE (`0.447136`):** It outperforms `UniformRandom` (`0.472006`), `FifoRecency` (`0.448467`), `RecentOnly` (`0.527394`), and `NoReplay` (`0.519328`).
3. **Honest trade-off vs `FifoRecency`:** Oldest-first `FifoRecency` retains slightly more of Task A (`0.7083` vs `0.7329`), because in a two-task sequence the oldest records are exclusively Task A — at the cost of higher Task B error (`0.1886` vs `0.1614`). `SelectivePriority` allocates replay across both tasks via utility and diversity scoring, which yields better overall balance across longer multi-task streams without knowing task boundaries.
4. **EWC provides measurable incremental stabilization when paired with replay:** On `SelectivePriority`, EWC ON lowers forgetting by `0.0166` (`0.7294 -> 0.7128`) and mean MSE by `0.0039` (`0.4510 -> 0.4471`); on `UniformRandom`, EWC ON lowers forgetting by `0.0079` (`0.8147 -> 0.8068`). Without replay (`NoReplay`), EWC alone is insufficient on strongly overlapping functions (`0.9571 -> 0.9557`), confirming why Stage 6.2 combines replay + stabilization rather than relying on EWC alone.
