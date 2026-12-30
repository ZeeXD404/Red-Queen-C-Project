# Phase 1.1.5 — Cross-Backend Bitwise, Numerical & Behavioral Parity

**Artifact:** `redqueen/experiments/phase1_1_5_backend_parity_lab.cpp` -> `logs/phase1_1_5/parity_{avx2,scalar,debug_avx2}.json`.

| Digest | Release AVX2 (`-O2 -mavx2`) | Release Scalar (`-O2 -mno-avx2`) | Debug AVX2 (`-O0 -g3 -mavx2`) | Parity Level |
|---|---|---|---|---|
| `linalg_digest` (`n=3,4,15,64,257`) | `0x787aebc6dd9f5b12` | `0x787aebc6dd9f5b12` | `0x787aebc6dd9f5b12` | **Bitwise Exact** |
| `agent_mkb_off_digest` (200 steps) | `0x36b6219fb8f1be67` | `0x36b6219fb8f1be67` | `0x36b6219fb8f1be67` | **Bitwise Exact** |
| `agent_mkb_on_digest` (200 steps) | `0x36b6219fb8f1be67` | `0x36b6219fb8f1be67` | `0x36b6219fb8f1be67` | **Bitwise Exact** |
| `discovery_digest` | `0x214c3e4b746547c4` | `0x214c3e4b746547c4` | `0x214c3e4b746547c4` | **Bitwise Exact** |

- **Honesty Note:** In `phase1_1_5_backend_parity_lab`, `agent_mkb_off_digest == agent_mkb_on_digest` because no MKB concepts/relations were primed into the agent during that pure backend-parity loop; causal behavioral divergence when MKB knowledge IS present is measured separately in `phase1_1_3_integration_lab`.
- **Phase 0 Anchor Check after `linalg.cpp` fix:** `phase0_validation_lab` -> `Selective ret=0.684499 fgt=0.163405 | NoReplay ret=0.574349 fgt=0.246461` (exact 6-digit match).
