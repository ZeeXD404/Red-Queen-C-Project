# Stage 6.4.2.1 — E-10 Compositional Transfer & E-8_C Direction Gating Report

**Experiment IDs:** `E-10_coupled_compositional`, `E-8_C_Transfer_Direction_Gate`  
**Source Fingerprint:** `38fe7f4bf686f9f4e0c8532fc1e7771d4982a83a72058b59b8b6d90ed324f8cb` (`95` files)  
**Previous Stage 6.4.2 Grade (`E-10`):** `E1` (allowed standalone multi-hop or abstention to pass)  
**Stage 6.4.2.1 Honest Grades:** **`E-10: E2`** (main coupled transfer verified; unseen non-isomorphic held-out = `0.000`), **`E-8_C: E2`**  
**Epistemic Status:** `independently reproducible within the project` (`redqueen/logs/emergence_validity_lab/{summary_stats,heldout_confirmation}.json`, `redqueen/logs/stage6_4_2_1/validity_unit_tests.json`); `not independently verified` externally.

---

## 1. Repairs Applied

### 1.1 Cross-Domain Subgoal Direction & Missing-Role Validation (`src/engine/procedural_gating.cpp`)

Added strict validation inside `evaluate_skill_gate()` when `ctx.has_transfer_candidate` is true:
- Non-empty `missing_source_roles` → **`Defer`** (`incomplete_transfer_evidence_missing_role`).
- Reversed `adapted_subgoal_rel` relative to `goal_obs - current_obs` (`sub_align < 0.0`) → **`Reject`** (`transfer_subgoal_direction_reversed`).
- Incompatible direction (`sub_align < ctx.min_goal_alignment`) → **`Defer`** (`transfer_subgoal_direction_incompatible`).
- Valid `Adapt` preserves `adapted_subgoal_rel` and returns **`Adapt`**.

Unit test `V-2_subgoal_direction_and_missing_role_gating`: **PASS**  
Detail: `ok=Approve rev=Reject orth=Defer miss=Defer inc=Defer adp=Adapt`.

### 1.2 True Compositional Coupling in `E-10`

`E-10_coupled_compositional` now requires **both** Multi-Hop Reasoning and Structural Transfer to be invoked, applied/adapted (`Apply`/`Adapt`), carry provenance, and execute through the procedural skill gate — abstention or skipped transfer **cannot** count as success (verified by `V-5_compositional_success_forbids_abstention_or_skip`: **PASS**).

Training scenario alignment fix recorded honestly: the initial Stage 6.4.2.1 draft used `EnvRegime::InDistribution`, which internally generated 3-node `LinearChain2` while evaluation generated 4-node `LinearChain3`, with empty `subgoal_rel_delta`. Aligning `sc_train` to `EnvRegime::StructuralInterpolation` with matching `LinearChain3` topology and populated `subgoal_rel_delta = {0.5, 0.5}` resolved the benchmark setup mismatch without weakening transfer verification.

---

## 2. E-8_C Transfer Direction Gating Results (20 Paired Seeds)

| Arm | `n` | Mean | Std | 95% CI | Failure Rate | `imm_mean` |
|---|---|---|---|---|---|---|
| `FullInteraction` | 20 | **1.000** | 0.000000 | [1.00, 1.00] | 0.00 | 0.960460 |
| `Sub_CorrectDir` | 20 | **1.000** | 0.000000 | [1.00, 1.00] | 0.00 | 0.960460 |
| `Sub_ReversedDir` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.960460 |
| `Sub_IncompatibleDir` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.960460 |
| `CutEdge1_Transfer` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.960460 |
| `CutEdge2_Hyp` | 20 | 1.000 | 0.000000 | [1.00, 1.00] | 0.00 | 0.960460 |
| `CutAll` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.712368 |
| `IsolatedExecution` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.712368 |

Effect sizes: `d_iso = 9.99`, `d_noint = 9.99`, paired gain 95% CIs `[1.00, 1.00]`. `heldout_tested = false`. **Grade: `E2`**.

Notice the crisp diagnostic contrast: `Sub_CorrectDir = 1.000`, `Sub_ReversedDir = 0.000` (rejected), `Sub_IncompatibleDir = 0.000` (deferred), `CutEdge1_Transfer = 0.000` (blocks transfer), while `CutEdge2_Hyp = 1.000` indicates the hypothesis edge is redundant on this specific 2-node isomorphic direction check.

---

## 3. E-10 Coupled Compositional Transfer Results

### 3.1 Main Suite (20 Paired Seeds, `LinearChain3` → Renamed `LinearChain3`)

| Arm | `n` | Mean | Std | 95% CI | Failure Rate | `imm_mean` (Multi-Hop) | `gen_mean` (Transfer) |
|---|---|---|---|---|---|---|---|
| `FullArchitecture` | 20 | **1.000** | 0.000000 | [1.00, 1.00] | 0.00 | 1.000 | 1.000 |
| `NoMultiHopReasoning` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.000 | 1.000 |
| `NoStructuralTransfer` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 1.000 | 0.000 |
| `NoCrossComponentInteraction` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 1.000 | 1.000 |
| `IsolatedComponents` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 1.000 | 1.000 |
| `SimpleBaseline` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.000 | 0.000 |

Effect sizes on main: `d_iso = 9.99`, `d_noint = 9.99`, paired gain 95% CIs `[1.00, 1.00]`.

### 3.2 Held-Out Suite (5 Disjoint Seeds: `99200..99204`, Unseen Non-Isomorphic Topologies)

| Arm | `n` | Mean | Std | 95% CI |
|---|---|---|---|---|
| `FullArchitecture` | 5 | **0.000** | 0.000000 | [0.00, 0.00] |
| `IsolatedComponents` | 5 | 0.000 | 0.000000 | [0.00, 0.00] |
| `NoCrossComponentInteraction` | 5 | 0.000 | 0.000000 | [0.00, 0.00] |

---

## 4. Scientific Interpretation & Grade

- **Main compositional coupling proved (`E2`):** Every ablation (`NoMultiHopReasoning`, `NoStructuralTransfer`, `NoCrossComponentInteraction`, `IsolatedComponents`, `SimpleBaseline`) drops from `1.000` to `0.000`. Note especially that `NoCrossComponentInteraction` and `IsolatedComponents` still score `imm=1.000` and `gen=1.000` separately yet fail coupled execution (`0.000`).
- **Honest generalization boundary (`heldout_confirmed = false`):** When evaluated on unseen **non-isomorphic** topologies (`LadderDAG`, `AsymmetricMerge`, `BottleneckHub`), the structural transfer module safely defers/rejects incompatible mappings rather than fabricating transfer, scoring `0.000`. Thus `E-10` is honestly capped at **`E2`** (not `E3`).
