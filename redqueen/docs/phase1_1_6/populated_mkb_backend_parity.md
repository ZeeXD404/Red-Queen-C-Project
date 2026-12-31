# Phase 1.1.6 Populated MKB Cross-Backend Parity Report (C1)

**Raw Artifacts:**
- `redqueen/logs/phase1_1_6/parity_populated_avx2.json`
- `redqueen/logs/phase1_1_6/parity_populated_scalar.json`
- `redqueen/logs/phase1_1_6/parity_comparison.txt`
- `redqueen/logs/phase1_1_6/phase1_1_6_lab_avx2_stdout.txt`
- `redqueen/logs/phase1_1_6/phase1_1_6_lab_scalar_stdout.txt`

## Host & Compiler Configuration
- **CPU SIMD Flags Present (`/proc/cpuinfo`):** `avx avx2 fma sse4_2`
- **AVX2 Build:** `g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mavx2`
- **Scalar Build:** `g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror -mno-avx2`
- Note: `-ffp-contract=off` disables implicit FMA contraction so both backends follow strict IEEE-754 rounding.

## Audit Defect Closed
Prior `phase1_1_5_backend_parity_lab` checked `RedQueenAgent` deliberation digests on an **unpopulated** MKB. Phase 1.1.6 executes both AVX2 and Scalar binaries on an identical **populated** MKB coupled to `RedQueenAgent` (`enable_mkb_cognitive_coupling = true`), including concepts, attributes, relations, experiences, discovered rules, multi-hop chaining, conflict gating, and 32-step deliberation.

## Exact Side-by-Side Comparison

| Field / Digest | AVX2 (`-mavx2`) | Scalar (`-mno-avx2`) | Result |
|----------------|-----------------|----------------------|--------|
| `populated_concepts` | `28` | `28` | EXACT |
| `populated_relations` | `26` | `26` | EXACT |
| `populated_experiences` | `34` | `34` | EXACT |
| `active_discovered_rules` | `1` | `1` | EXACT |
| `input_digest` | `0x107b36086cd3b350` | `0x107b36086cd3b350` | EXACT |
| `init_digest` | `0xb014eacc32fa8b3a` | `0xb014eacc32fa8b3a` | EXACT |
| `linalg_digest` | `0x71dbb2ce69acc86a` | `0x71dbb2ce69acc86a` | EXACT |
| `similarity_digest` | `0x45667ad34c137860` | `0x45667ad34c137860` | EXACT |
| `multihop_digest` | `0xf59eee035011f8e4` | `0xf59eee035011f8e4` | EXACT |
| `discovery_digest` | `0xbd3149003ddecdfa` | `0xbd3149003ddecdfa` | EXACT |
| `agent_prediction_digest` | `0xe6db0307ae934e6b` | `0xe6db0307ae934e6b` | EXACT |
| `agent_decision_digest` | `0x11b31ad2da2908a2` | `0x11b31ad2da2908a2` | EXACT |
| `sample_decisions` (`len=32`) | Identical sequence | Identical sequence | EXACT |
| `sample_predictions` (`len=16`) | `exact_equal=True` | `max_abs_diff=0.000000000000e+00` | EXACT |
| `sample_uncertainties` (`len=32`) | `exact_equal=True` | `max_abs_diff=0.000000000000e+00` | EXACT |

`OVERALL_PARITY: PASS mismatches=0` (only the expected `backend_tag` metadata string differs: `'avx2'` vs `'scalar'`).

## Scope Note
This proves bit-exact parity between `-mavx2` and `-mno-avx2` on this compiler, Linux x86_64 host, and `-ffp-contract=off` configuration. Non-x86 architectures (e.g., ARM64/NEON) or `-ffast-math` / FMA-contracted builds were not tested.

## Conclusion
Audit item **C1** is **CLOSED (VERIFIED)**.
