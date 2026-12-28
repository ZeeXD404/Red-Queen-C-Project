# Structural Transfer Validation Report (Stage 6.4.1)

**Snapshot source fingerprint:** `c680fce8ca9bdc5cb4f1bc7c0bde3c365cfd8d8a0e928180800c411991e50984` (`91` files)  
**Compiler:** `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`)  
**README.md SHA-256:** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd` (unchanged)  
**Raw test artifact:** `logs/stage6_4_1/structural_transfer_tests.json`

---

## 1. Root Cause Identified & Repaired

### Defect in Stage 6.4 Baseline
In `src/reasoning/structural_transfer.cpp`, `StructuralAdapter::adapt_vector_by_mapping()` previously discarded its `mapping` parameter (`(void)mapping;`) and returned a copy of the source vector rescaled by `clamp(nb / na, 0.25, 4.0)`. Additionally, `compute_functional_equivalence()` compared raw, unaligned `a.transform_delta` and `b.transform_delta` coordinates instead of role-aligned coordinates.

### Secondary Defect Found During Stage 6.4.1 Verification
After adding the optional unmapped-node branch (`cur_map[si] = -1`) to the backtracking DFS, two alignment failure modes appeared on the first Stage 6.4.1 test run:
1. **Causal-inversion dodge (`ST-02`):** Combining the causal sign-inversion penalty directly into the alignment objective allowed the DFS to drop a target node (`cur_map[2] = -1`) to hide an inverted edge (`leads_to (+1)` vs `blocks (-1)`).
2. **Role displacement (`ST-4`):** Matching an edge `s0->s1` onto `t0->t1` allowed `filter` to displace `output` when `filter` was absent in the target graph.

### Exact Repair Implemented
1. **Removed `(void)mapping;` and all scalar rescaling** in `src/reasoning/structural_transfer.cpp`.
2. **Added `StructuralAdapter::map_vector_with_provenance()`** returning `VectorMappingResult` with per-coordinate `VectorCoordinateProvenance` (`src_idx`, `tgt_idx`, `src_role`, `tgt_role`, `value_in`, `value_out`, `status`) across 5 explicit modes:
   - `ablation_identity` (only when `enable_role_mapping == false`)
   - `explicit_coordinate_roles` (when `coordinate_roles` are provided on source or target)
   - `unsupported_overflow` (when `src_vec.size() > source.nodes.size()`)
   - `exact_node_bijection` (when `src_vec.size() == source.nodes.size()`)
   - `partial_node_subspace` (when `src_vec.size() < source.nodes.size()` without explicit `coordinate_roles`)
3. **Separated alignment from causal-sign validation:**
   - The DFS alignment objective optimizes explicit role preservation (`exact_role_ratio`), sign-agnostic directed edge topology (`edge_dir_cov`), node compatibility (`node_cov`), and mapping cardinality (`mapped_ratio`).
   - Causal polarity checks (`se.causal_sign * te.causal_sign < 0.0`) and node/graph constraint checks (`requires:X` vs `forbid:X`, `violates:X`) execute **after** alignment inside the Negative Transfer Guard so inversions cannot be hidden by dropping nodes.
4. **Updated `compute_functional_equivalence()`** to map source deltas via `map_vector_with_provenance()` before computing magnitude and cosine equivalence.
5. **Closed-loop integration** (`src/engine/red_queen_agent.cpp`): wired `DeliberationInput::allow_transfer_role_mapping` and propagated provenance flags (`transfer_role_mapping_applied`, `transfer_dimension_mismatch`, `transfer_scalar_rescaled`, `transfer_requires_more_info`, missing/additional roles, unsupported dimensions, provenance count) into `DecisionTrace` and `DeliberationResult`.

---

## 2. Formal Mathematical Specification

Let source structure graph $G_S = (V_S, E_S, R_S, C_S)$ and target structure graph $G_T = (V_T, E_T, R_T, C_T)$ have node roles $r_S(i)$, $r_T(j)$, semantic types $\tau_S(i), \tau_T(j)$, and edge causal signs $\sigma_e \in \{-1, +1\}$.

- **Node compatibility:**
  $$\text{compat}(i, j) = \begin{cases} -1 & \text{if } \tau_S(i) \neq \tau_T(j) \text{ (non-wildcard) or goal/hazard/switch flags differ} \\ \gamma(i,j)\cdot\left(0.70 \cdot \frac{1}{1 + 0.5(|\text{in}_S(i)-\text{in}_T(j)| + |\text{out}_S(i)-\text{out}_T(j)|)} + 0.30 \cdot \mathbf{1}[r_S(i)=r_T(j)]\right) & \text{otherwise} \end{cases}$$
  where $\gamma(i,j) = 0.25$ on node constraint conflict (`requires:X` vs `forbid:X`, `violates:X`), else $1.0$.

- **Role correspondence $\pi$:** An injective partial map $\pi : V_S \rightharpoonup V_T$ ($\pi(i) = -1$ if unmapped) maximizing:
  - When explicit non-generic roles are shared between $G_S$ and $G_T$:
    $$J(\pi) = 0.50 \cdot \text{exact\_role}(\pi) + 0.25 \cdot \text{edge\_dir}(\pi) + 0.15 \cdot \text{node\_cov}(\pi) + 0.10 \cdot \text{mapped\_ratio}(\pi)$$
  - Otherwise (renamed/isomorphic graphs without shared role labels):
    $$J(\pi) = 0.45 \cdot \text{edge\_dir}(\pi) + 0.30 \cdot \text{node\_cov}(\pi) + 0.25 \cdot \text{mapped\_ratio}(\pi)$$

- **Role-aware coordinate operator $T_\pi$:** Given source vector $x \in \mathbb{R}^{d_S}$:
  $$(T_\pi x)_j = \begin{cases} x_i & \text{if } \exists\, i \text{ with mapped target coordinate } j \\ 0 & \text{if } j \text{ is an additional target role (status: \texttt{additional\_target\_zero\_filled})} \end{cases}$$
  No scalar rescaling factor is ever applied (`was_scalar_rescaled == false`).
  - **Missing source role:** any $i$ with no mapped target coordinate is appended to `missing_source_roles`. If $|x_i| > 10^{-12}$, `missing_nonzero_source_mass = true`, `safe_transfer = false`, `requires_more_info = true`, and decision is forced to `DeferInsufficientStructuralMatch`.
  - **Unsupported dimension:** any $i \ge |R_S|$ (or $i \ge |V_S|$ without explicit `coordinate_roles`) is recorded in `unsupported_dimensions`, forcing `safe_transfer = false`, `requires_more_info = true`, and `DeferInsufficientStructuralMatch`.

- **Constraint preservation & negative transfer:** Triggered if any aligned edge satisfies $\sigma_{e_S} \cdot \sigma_{e_T} < 0$, any node pair violates `requires`/`forbid`/`violates`, surface similarity $\ge 0.45$ with structural $< 0.45$ or causal $< 0.40$, or historical pair ledger shows repeated failure (`attempts >= 2`, `failures > successes`, `reliability_ema < 0.40`). Result: `RejectNegativeTransfer`, `validation_passed = false`.

- **Confidence:**
  $$c = \text{clip}_{[0,1]}\left(0.40 \cdot s_{\text{struct}} + 0.35 \cdot s_{\text{causal}} + 0.25 \cdot s_{\text{func}} \cdot \rho_{\text{pair}}\right)$$

---

## 3. Verification Results (ST-1 through ST-8 + Regression)

### `test_stage6_4_1_structural_transfer` — **10/10 PASS**

| Test ID | Status | Measured Detail |
|---|---|---|
| `ST-1_role_permutation` | PASS | `mapped=[0.800000,0.200000]` |
| `ST-2_role_reordering` | PASS | 4-role bijection preserved coordinates exactly |
| `ST-3_different_dimensions` | PASS | 2->3 `mapped=[0.8,0.0,0.2]` `aux` zero-filled; 4->3 overflow safely deferred |
| `ST-4_missing_source_role` | PASS | missing `'filter'` with mass `0.5` explicitly flagged and deferred |
| `ST-5_additional_target_role` | PASS | `safety_bias` zero-filled with explicit provenance |
| `ST-6_incompatible_constraints` | PASS | node constraint `requires:shielded` vs `forbid:shielded` rejected |
| `ST-7_non_identical_transform_no_scalar_rescale` | PASS | permuted `[0.2,0.8]->[0.8,0.2]` preserving exact norm despite target `[3.0,1.0]` |
| `ST-8_mapping_ablation_observable_diff` | PASS | `l2_diff=0.848528` (`enable_role_mapping=true` vs `false`) |
| `NEG-1_novel_env_distinct_topologies` | PASS | `distinct_heldout_topologies=6/7` |
| `CL-641_closed_loop_role_mapping_trace` | PASS | `prov_count=4`, `chain_len=7` |

### Stage 6.4 Regression Preservation
- `test_stage6_4_multihop_transfer`: **18/18 PASS** (including `ST-01` OOD renamed isomorphic transfer and `ST-02` high-surface-similarity causal inversion rejection).
- `stage6_4_benchmark_suite` (`logs/stage6_4/`): `A_Full_Stage6_4` = **100%** (std `0%`, n=5), 2-hop = **100%**, 3/4-hop = **100%**, `I_No_Structural_Transfer` = **73.3333%**, `G_No_Negative_Transfer_Guard` = **86.6667%**.

### Cross-Configuration Binary Verification
| Config | Shard | Status | Duration | Peak RSS | Binary SHA-256 (prefix) |
|---|---|---|---|---|---|
| Release AVX2 | `stage6_4_1_structural_transfer` | PASS | 1.257s | 30,852 KB | `18f1358207fd6b7a` |
| Scalar (`-mno-avx2`) | `scalar_stage6_4_1_structural_transfer` | PASS | 9.679s | 340,412 KB | `509a54b0b348714b` |
| Debug (`-O0 -g3`) | `debug_stage6_4_1_structural_transfer` | PASS | 13.285s | 356,040 KB | `7d804279a13f4b80` |
| ASan+UBSan+LSan | `san_stage6_4_1_structural_transfer` | PASS | 27.915s | 823,348 KB | `1381edaadcf1882a` |
