# Stage 6.4 Bounded VSA Beam Search

## Search Architecture
`MultiHopReasoner::query()` supports four explicit search regimes controlled via `MultiHopSearchMode`:
1. `BeamSearch`: Retains top `beam_width` frontier hypotheses per depth step up to `max_depth` and `max_expansions`.
2. `GreedySearch`: Retains only the single highest-scoring candidate per depth (`beam_width = 1` without alternative branches).
3. `RelationRetrievalOnly`: Restricts lookup strictly to 1-hop direct edges.
4. `NoSearchBaseline`: Skips relational path search entirely.

### Cycle Prevention & Canonical State Deduplication
- Path nodes are tracked explicitly to reject cycles (`cycles_rejected > 0` in `MH-05` and `S05_cycle_and_duplicate_traps`).
- Duplicate edges reaching the same `(node, state_tag_signature)` at higher or equal cost are pruned cleanly without redundant frontier expansion.
- VSA binding/similarity from `VsaReasoningEngine` scores semantic transition alignment alongside calibrated cumulative edge confidence.

## Empirical Comparison vs Greedy & Retrieval Baselines (5 Held-Out Seeds)
From `logs/stage6_4/stage6_4_ablation_summary.json` and `logs/stage6_4/stage6_4_resource_audit.json`:
- `A_Full_Stage6_4` (`BeamSearch`): **100.00%** overall scenario pass rate (`15/15`), **100%** 2-hop, **100%** 3/4-hop, `max_nodes_expanded_single_query = 14` (within the 48-node budget).
- `B_Greedy_Search`: **86.67%** (`13/15`) — fails `S03_multi_branch_distractors_beam` (**0/5**) when a high-confidence hop-1 decoy leads to a dead end, and fails `S07_ambiguous_competing_paths` (**0/5**) because greedy search retains only one terminal candidate.
- `C_Relation_Retrieval_Only`: **53.33%** (`8/15`) — **0%** 2-hop and **0%** 3/4-hop accuracy.
- `D_No_Search_Baseline`: **40.00%** (`6/15`) — **0%** 2-hop and **0%** 3/4-hop accuracy.
