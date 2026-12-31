# Phase 1.1.6 Native MKB Causal Validation (B1)

**Raw Artifact:** `redqueen/logs/phase1_1_6/b1_native_mkb_causal.json`  
**`override_mkb_target_used`:** `false`  
**Seeds Tested:** `[101, 202, 303, 404, 505]` (5 runs per arm)

## Experimental Design

Four controlled arms evaluate natural stored MKB knowledge (concepts, attributes, directed relations, multi-hop chains, contradiction checks, and Episode-2 online updates) inside `RedQueenAgent::deliberate_step()` without using `override_mkb_target`:

1. **`A_MKB_OFF`**: MKB cognitive coupling disabled (baseline neural/local path).
2. **`B_Retrieval_No_Multihop`**: MKB concept/attribute and 1-hop relation retrieval active; multi-hop chaining disabled.
3. **`C_Retrieval_Plus_Multihop_Static`**: MKB retrieval + multi-hop chaining + contradiction gating active; Episode-2 online MKB updates frozen.
4. **`D_Full_Native_MKB`**: Full native MKB integration (retrieval + multi-hop + contradiction gating + Episode-2 online updates).

Four distinct probes are measured:
- `1hop_relation_query`: requires following a stored 1-hop relation from the active concept.
- `2hop_multihop_query`: requires following a stored 2-hop chain (`A -> B -> D`).
- `2hop_after_online_update`: tests adaptation after Episode-2 updates alter target `C`.
- `2hop_contradiction_abstention`: introduces a real `MultiSource` contradiction and measures abstention (`deferred == true` & `skill_gate == RequestMoreInformation`).

## Measured 5-Seed Summary

| Arm | `mse_1hop` | `acc_1hop` | `mse_2hop` | `acc_2hop` | `mse_ep2_online` | `acc_ep2_online` | `abstention_acc` | `consistency_mse` |
|-----|-----------|-----------|-----------|-----------|-----------------|-----------------|-----------------|------------------|
| `A_MKB_OFF` | `1.161396` | `0.000000` | `0.414802` | `0.400000` | `0.210448` | `0.800000` | `0.000000` | `0.007122` |
| `B_Retrieval_No_Multihop` | `0.040180` | `1.000000` | `0.414802` | `0.400000` | `0.208008` | `0.800000` | `0.000000` | `0.007122` |
| `C_Retrieval_Plus_Multihop_Static` | `0.030045` | `1.000000` | `0.020196` | `1.000000` | `1.545262` | `0.000000` | `1.000000` | `0.000347` |
| `D_Full_Native_MKB` | `0.030045` | `1.000000` | `0.020196` | `1.000000` | `0.164586` | `1.000000` | `1.000000` | `0.000347` |

## Seed 101 Trace Highlights (`sample_traces_seed101`)
- **`1hop_relation_query`**:
  - `A`: `origin_cid=0`, `recon_source=""`, `mse=1.693792`, `pred=[0.606090, -0.487488]`, `truth=[-0.735814, 0.772225]`.
  - `B`: `origin_cid=2305843009213693953`, `rels=1`, `recon_source="mkb_1hop_relation_decode"`, `mse=0.058598`.
  - `C`/`D`: `path_len=1`, `chain_conf=0.864800`, `recon_source="mkb_multihop_decode"`, `mse=0.043818`.
- **`2hop_multihop_query`**:
  - `A`/`B`: `path_len=0`, `recon_source=""`, `mse=0.672597`.
  - `C`/`D`: `path_len=2`, `chain_conf=0.731880`, `recon_source="mkb_multihop_decode"`, `mse=0.032747`.
- **`2hop_after_online_update`**:
  - `A`: `mse=0.207121`, `B`: `mse=0.203999` (neural local learning partially adapts).
  - `C` (static MKB): `mse=1.475751` (stale frozen multi-hop chain hurts prediction!).
  - `D` (online MKB update): `mse=0.159807` (updated MKB concept/chain beats `A`, `B`, and `C`).
- **`2hop_contradiction_abstention`**:
  - `A`/`B`: `contradiction="None"`, `deferred=false`, `skill_gate="Approve"`.
  - `C`/`D`: `contradiction="MultiSource"`, `reasoning="ContradictoryEvidence"`, `deferred=true`, `skill_gate="RequestMoreInformation"`.

## Root-Cause Fix Impact & Honest Interpretation
Prior to the Stage 4 `push_mkb_target_hint` target-keying fix, relational/multi-hop hints triggered false conflicts under `obs_a`, limiting 1-hop MSE to `~0.7368` and 2-hop MSE to `~0.2689`. Keying relational/multi-hop hints to `sf.expected_obs` eliminated only those false conflicts while preserving true `MultiSource` contradiction abstention (`abstention_acc=1.000000`).

Note honestly that in `2hop_after_online_update`, `A_MKB_OFF` still learns partially via the underlying neural path (`acc_ep2_online=0.800000`, `mse=0.210448`). The decisive ablation comparing `C` (`1.545262`, `acc=0.0`) vs `D` (`0.164586`, `acc=1.0`) proves that Episode-2 online MKB updates are causally required whenever multi-hop MKB retrieval is active, and `D` achieves the lowest MSE and highest accuracy across all four probes.

## Conclusion
Audit item **B1** is **CLOSED (VERIFIED)** without `override_mkb_target`.
