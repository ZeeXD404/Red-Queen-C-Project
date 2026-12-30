# Phase 1.1 — MKB Fair 5-Way Memory Efficiency Report

**Source Fingerprint:** `f81cfe23338946a55aec654ba245ccb26332823269ff022e530bea5428d516fc`  
**Raw Evidence Logs:** `redqueen/logs/phase1_1/char_encoding_comparison.json`, `redqueen/logs/phase1_1/memory_efficiency.json`

---

## 1. Character Encoding Efficiency (`char_encoding_comparison.json`)

All 4 binary character encoding schemes achieve `exact_roundtrip = true` across `ASCII_Concepts`, `Multilingual_Unicode`, and `Numeric_Symbols`:

| Corpus | Scheme | UTF-8 Bytes | Encoded Bytes | Bits / Char | Ratio vs UTF-8 | Exact Roundtrip |
|---|---|---:|---:|---:|---:|:---:|
| `ASCII_Concepts` (`139` chars) | `Fixed21` | `139` | `365` | `21.0000` | `0.3808x` | `true` |
| `ASCII_Concepts` (`139` chars) | `VariableVarint` | `139` | `139` | `8.0000` | `1.0000x` | `true` |
| `ASCII_Concepts` (`139` chars) | `PrefixFreeTiered` | `139` | `123` | `7.0288` | **`1.1301x`** | `true` |
| `ASCII_Concepts` (`139` chars) | `HierarchicalNamespace` | `139` | `144` | `8.2518` | `0.9653x` | `true` |
| `Multilingual_Unicode` (`133` chars) | `Fixed21` | `202` | `350` | `21.0000` | `0.5771x` | `true` |
| `Multilingual_Unicode` (`133` chars) | `VariableVarint` | `202` | `185` | `11.1278` | `1.0919x` | `true` |
| `Multilingual_Unicode` (`133` chars) | `PrefixFreeTiered` | `202` | `175` | `10.4737` | **`1.1543x`** | `true` |
| `Multilingual_Unicode` (`133` chars) | `HierarchicalNamespace` | `202` | `225` | `13.5338` | `0.8978x` | `true` |
| `Numeric_Symbols` (`89` chars) | `Fixed21` | `164` | `234` | `21.0000` | `0.7009x` | `true` |
| `Numeric_Symbols` (`89` chars) | `VariableVarint` | `164` | `142` | `12.7640` | **`1.1549x`** | `true` |
| `Numeric_Symbols` (`89` chars) | `PrefixFreeTiered` | `164` | `147` | `13.1461` | `1.1156x` | `true` |
| `Numeric_Symbols` (`89` chars) | `HierarchicalNamespace` | `164` | `179` | `16.0899` | `0.9162x` | `true` |

---

## 2. Five-Way Fair Storage & Runtime Accounting (`memory_efficiency.json`)

Phase 1.1 evaluates **five distinct byte/runtime baselines** rather than claiming generic "binary saves memory" against raw JSON alone:
1. `raw_text_bytes` (uncompressed JSON/text log with repeated attribute/relation/concept strings)
2. `interned_text_dict_bytes` & `interned_dict_runtime_ram_bytes` (minimal string-interned dictionary encoding the same concept/attribute/relation IDs without MKB versioning, timestamps, conflict flags, or numeric/provenance records)
3. `mkb_lexical_only_bytes` (`LexicalDecoder` serialized surface tables)
4. `mkb_semantic_only_bytes` (`MkbConceptStore` binary snapshot without lexical surface strings)
5. `mkb_lex_plus_sem_bytes` (`MkbConceptStore` + `LexicalDecoder` total serialized footprint)

| Dataset | Raw Text (B) | Interned Dict Serialized (B) | MKB Semantic Only (B) | MKB Lex + Sem (B) | Ratio vs Raw (No Lex / With Lex) | Ratio vs Interned Dict (No Lex / With Lex) | Runtime RAM MKB / Interned (B) | Delta Heap `uordblks` (B) | Peak RSS (KB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `small_sparse_4c` (`PrefixFreeTiered`) | `1,426` | `516` | `915` | `2,143` | `1.5585x` / `0.6654x` | `0.5639x` / `0.2408x` | `23,449` / `1,128` | `30,592` | `7,116` |
| `medium_structured_128c` (`PrefixFreeTiered`) | `117,970` | `23,942` | `61,309` | `76,811` | `1.9242x` / `1.5358x` | `0.3905x` / `0.3117x` | `551,559` / `46,530` | `840,944` | `7,980` |
| `large_reusable_1200c` (`PrefixFreeTiered`) | `1,924,023` | `344,072` | `974,410` | `1,107,892` | **`1.9746x` / `1.7367x`** | **`0.3531x` / `0.3106x`** | `7,903,939` / `630,556` | `6,527,744` | `21,548` |
| `large_reusable_1200c_fixed21` (`Fixed21`) | `1,924,023` | `344,072` | `974,410` | `1,183,718` | `1.9746x` / `1.6254x` | `0.3531x` / `0.2907x` | `8,035,951` / `630,556` | `14,065,760` | `23,248` |

### Operation Latencies & Fidelity
- `large_reusable_1200c` (`PrefixFreeTiered`): encode `3,110.8 ns`, semantic retrieval `1,761.0 ns`, lexical lookup `808.3 ns`, incremental attribute update `935.1 ns`, snapshot deserialize `23.14 ms`, `reconstruction_accuracy = 1.0000`.
- `large_reusable_1200c_fixed21` (`Fixed21`): encode `4,414.8 ns`, semantic retrieval `1,799.0 ns`, lexical lookup `730.7 ns`, incremental attribute update `830.8 ns`, snapshot deserialize `21.87 ms`, `reconstruction_accuracy = 1.0000`.

---

## 3. Honest Engineering Interpretation

1. **Where MKB Saves Memory (`saves_memory_no_lex = true`):** Against repeated raw text/JSON records (`1.92 MB` on `1200c`), `MkbConceptStore` achieves **`1.97x`** savings (`974 KB` semantic-only) and **`1.74x`** savings with lexical bitstreams (`1.11 MB` under `PrefixFreeTiered`).
2. **Where MKB Does NOT Beat Minimal Interned Dictionaries (`saves_vs_interned_no_lex = false`):** A minimal string-interned dictionary (`344 KB` serialized, `631 KB` RAM on `1200c`) is **`~2.83x` smaller serialized** and **`~12.5x` smaller in runtime RAM** than `MkbConceptStore` (`7.90 MB`), because `MkbConceptStore` intentionally stores full epistemic provenance, timestamps, version histories, conflict groups, dual-index hash maps, and typed schemas/experiences (`BinaryExperienceRecord`: `172.8 KB` alone on `1200c`).
3. **Implication for Phase 2:** MKB's Phase 1 strength is exact binary identity, text-free semantic composition, provenance-locked conflict handling, and raw-log reduction — NOT minimal in-memory index footprint. Compact flat CSR/arena tables remain a Phase 2 (`P2.2`) optimization.
