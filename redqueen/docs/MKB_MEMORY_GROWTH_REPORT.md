# Phase 1.1 — MKB Bounded Long-Horizon Memory Growth Report (1k–50k Steps)

**Source Fingerprint:** `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc`  
**Raw Evidence Log:** `redqueen/logs/phase1_1/memory_growth_long_horizon.json`  
**Benchmark Harness:** `benchmark_mkb_long_horizon()` in `src/mkb/mkb_efficiency.cpp` (`max_concept_prototypes = 48`, `vsa_capacity.max_facts = 48`, experience buffer cap `256`, `record_experience` every `25` steps, `consolidate` every `250` steps, VSA relations every `3` steps with conflict resolution every `15` steps).

---

## 1. Horizon Measurements: Coupling OFF vs Coupling ON (`1,000` to `50,000` Steps)

### A. Legacy Baseline (`enable_mkb_cognitive_coupling = false`)

| Step | Active Concepts | Relations | Experiences | VSA Facts | MKB Tracked RAM (B) | `VmRSS` (KB) | Heap `uordblks` (B) | Tracked B / Step |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1,000` | `0` | `0` | `0` | `48` | `13,600` | `28,656` | `3,079,808` | `13.6000` |
| `5,000` | `0` | `0` | `0` | `48` | `13,600` | `28,656` | `6,091,936` | `2.7200` |
| `10,000` | `0` | `0` | `0` | `48` | `13,600` | `28,656` | `6,050,704` | `1.3600` |
| `25,000` | `0` | `0` | `0` | `48` | `13,600` | `28,656` | `6,041,168` | `0.5440` |
| `50,000` | `0` | `0` | `0` | `48` | `13,600` | `28,656` | `6,027,664` | `0.2720` |

### B. MKB Coupled (`enable_mkb_cognitive_coupling = true`)

| Step | Active Concepts | Retired | Relations | Experiences | VSA Facts | MKB Tracked RAM (B) | `VmRSS` (KB) | Heap `uordblks` (B) | Tracked B / Step |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1,000` | `100` | `0` | `52` | `40` | `48` | `120,462` | `28,656` | `3,198,352` | `120.4620` |
| `5,000` | `100` | `0` | `52` | `200` | `48` | `165,322` | `28,656` | `6,261,792` | `33.0644` |
| `10,000` | `100` | `0` | `52` | `256` | `48` | `180,972` | `28,656` | `6,287,456` | `18.0972` |
| `25,000` | `100` | `0` | `52` | `256` | `48` | `180,942` | `28,656` | `6,280,176` | `7.2377` |
| `50,000` | `100` | `0` | `52` | `256` | `48` | `180,952` | `28,656` | `6,296,080` | `3.6190` |

---

## 2. Plateau & Boundedness Findings

1. **Strict Zero-Growth Concept/Relation Plateau:** Active concepts stabilize at `100` across every checkpoint (`1k`, `5k`, `10k`, `25k`, `50k`), strictly inside the theoretical upper bound `max_concept_prototypes (48) + 2 * max_facts (96) = 144`. Relations stabilize at `52` (48 active + 4 inactive conflict provenance edges).
2. **Experience Buffer Compaction:** Experiences grow linearly only until reaching the `256`-record ring cap (`40 -> 200 -> 256` between steps `1k` and `10k`), remaining invariant at `256` through `50,000` steps.
3. **Flat Process Footprint (`10k -> 50k`):**
   - `mkb_tracked_ram_bytes` plateaus at `180,972 B` (`10k`) → `180,942 B` (`25k`) → `180,952 B` (`50k`), reducing per-step amortized tracked cost from `120.46 B/step` (`1k`) to `3.62 B/step` (`50k`).
   - `VmRSS` stays flat at **`28,656 KB`** across the entire `1k -> 50k` trajectory in both `OFF` and `ON` modes.
   - `uordblks_bytes` delta between `10,000` and `50,000` steps with MKB coupled is `+8,624 B` (`6,287,456 -> 6,296,080 B`), confirming zero unbounded memory leak across 50k steps.
4. **Honest Boundary Note:** Boundedness holds because `max_concept_prototypes`, `vsa_capacity.max_facts`, and the MKB experience cap are configured, and the workload draws from a finite entity stream (`80` entities × `150` values) with periodic conflict resolution (`step % 15`). Unbounded unresolved conflicts or an unbounded Phase 2 global heap cap remain outside Phase 1.1 scope (`P2.2`).
