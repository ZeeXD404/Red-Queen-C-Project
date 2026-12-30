# Phase 1.1.3 — Causal Substitution Interventions

Executed inside `RedQueenAgent::deliberate_step()` with paired seed and DAM retrieval disabled:
- `mse_true`: **`0.163670`**
- `mse_missing` (semantic decoder disabled): `0.174245`
- `mse_neutral` (zero vector substituted): `0.241069`
- `mse_wrong` (sign-flipped target substituted): **`0.247661`**
- Contradiction substitution `Direct` -> blocked (`RequestMoreInformation`): **`true`**
- Contradiction substitution `None` -> approved (`Approve`): **`true`**

These paired interventions confirm prediction and skill-gating decisions shift causally with MKB content and contradiction state.
