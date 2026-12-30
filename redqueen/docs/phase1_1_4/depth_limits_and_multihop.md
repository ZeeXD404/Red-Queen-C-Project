# Phase 1.1.4 — Multi-Level Depth Limits & Chain Inference

Evaluated via `MkbCognitiveEngine::reason_multihop()` over discovered binary composition rule `(r_c, r_d) -> r_c2_tgt` (with transitivity enabled on `r_c2_tgt`) across 5 seeds (`11, 22, 33, 44, 55`):

| Max Depth Limit | Test Chain | Accuracy |
|---:|---|---:|
| `1` hop | `n0 -r_c2_tgt-> n1` | **`1.0000`** |
| `2` hop | `m0 -r_c-> m1 -r_d-> m2` (composed) | **`1.0000`** |
| `3` hop | `m0 -r_c-> m1 -r_d-> m2 -r_c2_tgt-> m3` | **`1.0000`** |
| `4` hop | `m0 -r_c-> m1 -r_d-> m2 -r_c2_tgt-> m3 -r_c2_tgt-> m4` | **`1.0000`** |

`MkbRuleDiscoveryEngine::infer_multihop_with_discovered_rules()` enforces `std::clamp<std::size_t>(max_depth, 1, 4)` so traversal stays strictly bounded.
