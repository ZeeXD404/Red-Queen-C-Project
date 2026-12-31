# Phase 1.1.6 Qualified Negative Controls Report (B5)

**Raw Artifact:** `redqueen/logs/phase1_1_6/phase1_1_4_repaired_discovery.json`  
**Seeds:** `[101, 202, 303, 404, 505]`  
**Comparator:** `SimpleAssociation` (`eval_simple_association`) vs `MkbObservationalDiscovery`

## Aggregate Results (Exact Denominators)
- **MKB Observational Discovery:** **`0 / 383`** false promotions (`fdr_on_tested_suite = 0.000000`).
- **SimpleAssociation Comparator:** **`173 / 383`** false promotions (`fdr_on_tested_suite = 0.451697`).

*Qualification:* We explicitly avoid claiming a universal `FDR = 0`. The observed `0 / 383` applies strictly to the 5 tested negative-control distributions and 5 seeds below.

## Breakdown by Negative Distribution

| Distribution | MKB Promoted / Candidates | MKB Rejected | MKB FDR (tested) | `SimpleAssociation` Promoted / Candidates | `SimpleAssociation` FDR |
|--------------|---------------------------|--------------|------------------|-------------------------------------------|-------------------------|
| `contradictory_evidence` | `0 / 5` | `5` | `0.000000` | `5 / 5` | `1.000000` |
| `insufficient_sample_diversity` | `0 / 5` | `5` | `0.000000` | `0 / 5` | `0.000000`\* |
| `misleading_temporal` | `0 / 5` | `5` | `0.000000` | `5 / 5` | `1.000000` |
| `random_noise` | `0 / 358` | `147` | `0.000000` | `153 / 358` | `0.427374` |
| `spurious_correlation` | `0 / 10` | `10` | `0.000000` | `10 / 10` | `1.000000` |
| **Total** | **`0 / 383`** | **`172`** | **`0.000000`** | **`173 / 383`** | **`0.451697`** |

## \*Honest Comparator Nuance (`insufficient_sample_diversity`)
On `insufficient_sample_diversity`, `SimpleAssociation` also scored `0 / 5` (`0.000000`). This occurs because `eval_simple_association` iterates over unique `(src, r1, mid, r2, tgt)` edges stored in `store.relations()`, which naturally deduplicates repeated identical triples so the unique-entity support count stays below the comparator's promotion threshold. In contrast, `MkbObservationalDiscovery` explicitly rejects all `5 / 5` candidates (`mkb_rejected = 5`) via its sample-diversity gate. This nuance is preserved verbatim rather than tuning the comparator to artificially inflate its false-positive count.

## Note on `random_noise` Rejected Count
Out of `358` candidate random-noise compositions across the 5 seeds, `147` reached rule evaluation and were explicitly rejected (`mkb_rejected = 147`), while the remaining `211` never crossed minimum candidate support for rule instantiation; `0 / 358` were promoted.

## Additional Automated Check
`tests/test_phase1_1_6_closure.cpp` verifies misleading temporal rejection on AVX2, Scalar, and Sanitizer builds (`23/23` passed).

## Conclusion
Audit item **B5** is **CLOSED (VERIFIED, QUALIFIED)**.
