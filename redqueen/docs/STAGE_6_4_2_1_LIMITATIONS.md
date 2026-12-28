# Stage 6.4.2.1 — Honest Limitations & Unresolved Gaps

**Source Fingerprint:** `38fe7f4bf686f9f4e0c8532fc1e7771d4982a83a72058b59b8b6d90ed324f8cb` (`95` files)  
**Scope Rule:** Stage 6.5 has **not** been started. No historical failure has been erased or masked.

---

## 1. Scientific & Benchmark Limitations

1. **`E-9` Closed-Loop Strategy Formation Remains `E1` (`failed` / `inconclusive` for E2–E3):**
   - Once leaked pre-decision targets were removed and switching was measured from `chosen_strategy` / `matched_strategy_id` / `strategy_gains` / `planned_action`, `FullArchitecture` scored `0.400` (`[0.20, 0.60]`) on the 20 main seeds, **below** `NoFeedback`, `IsolatedComponents`, and `SimpleBaseline` (`0.600` each; `d_iso = -0.382`, `d_noint = 0.000`).
   - All single-edge ablations (`Cut_HypToPred`, `Cut_DamToPred`, `Cut_MultiHopToPlanner`) matched `FullArchitecture` (`0.400`), meaning the current closed-loop credit assignment lacks sufficient action-outcome sensitivity to exploit cross-component pathways without supervised target vectors.
   - The 5-seed held-out split on unseen topologies showed `Full=0.600` vs `Isolated=0.200`, but with wide overlapping CIs (`[0.20, 1.00]` vs `[0.00, 0.60]`) and cannot overturn the 20-seed main failure.

2. **`E-10` Non-Isomorphic Unseen Topology Transfer Scores `0.000`:**
   - Coupled Multi-Hop + Structural Transfer succeeds `1.000` on renamed isomorphic `LinearChain3` (`E2`), with all 5 ablations at `0.000`.
   - On unseen **non-isomorphic** topologies (`LadderDAG`, `AsymmetricMerge`, `BottleneckHub`), `FullArchitecture` scores **`0.000`** (`heldout_confirmed = false`): the architecture conservatively defers/rejects incompatible structural mappings rather than transferring partial subgraphs.

3. **`E-7` Lacks Disjoint Held-Out Confirmation & Binary Ceiling Masks Margins:**
   - `E-7` (`E2`) was evaluated on 20 main seeds (`64210..64229`) with `heldout_tested = false`.
   - While continuous metrics clearly favor `DAM_WM_Interacting` (`imm=0.975`, `ret=0.968`, `gen=0.977`) over `WorkingMemoryOnly` (`imm=0.925`, `ret=0.913`, `gen=0.929`), both score `1.000` on the binary pass criterion and `DAM_WM_RandomizedDAM` scores `0.950`.

4. **`E-8_C` Redundant Hypothesis Edge & No Held-Out Split:**
   - In `E-8_C_Transfer_Direction_Gate` (`E2`), `CutEdge2_Hyp` remained `1.000`, showing the hypothesis edge is not stressed by the direction-gating probe, and `heldout_tested = false`.

5. **`E-11` Non-Critical Edges Not Stressed:**
   - Although `E-11` (`E3`) cleanly proves online feedback necessity (`Full=1.000` vs `NoFeedback=0.000` main, `0.200` held-out; `Isolated=0.050` main, `0.000` held-out), `NoHypothesisRevision` and `NoPlanningUpdate` both scored `1.000`, and `NoMemoryUpdate` scored `0.950`. Thus E-11 demonstrates closed-loop plasticity rather than simultaneous necessity of hypothesis revision or planning updates.

6. **Zero `E4` (Open-Ended Novelty) Claim:**
   - Across all 5 Stage 6.4.2.1 experiments: `0× E4`.

---

## 2. Engineering & Performance Limitations

1. **Planner Latency Still ~275–286 ms per Subgoal Search:**
   - Profiling confirmed 99.5% of latency lived inside `plan_cem_toward_goal()`. Optimization cut single-call latency from `1171.874 ms` / `1180.530 ms` down to `285.629 ms` (`4.10×`) / `274.833 ms` (`4.30×`) with bit-identical determinism (`diff=0.000000`), at a worst-case RSS increase of `+1,972 KB` (`9,100 KB → 11,072 KB`). That is fast enough for CI and evaluation suites, though still heavy for high-frequency real-time closed-loop control.

2. **Verification Shard Coverage Scope:**
   - All 23 `regression` shards, 4 `scalar` Stage 6.4+ shards, 3 `debug` Stage 6.4.1+ shards, and 4 `sanitize` Stage 6.4+ shards (`34/34`) were built and passed on final fingerprint `38fe7f4bf686f9f4`.
   - `debug_stage6_4_multihop_transfer` remains from an earlier fingerprint (`c680fce8ca9bdc5c`, historically `PASS`) and is **`NOT_RUN`** on `38fe7f4bf686f9f4`.
   - Older Stage 1–6.3.2 `scalar`, `debug`, and `sanitize` shards (26 entries total in `verification_manifest.json`) remain at older fingerprints (`dcd0834aa7269a8a`, `c680fce8ca9bdc5c`, `acf8185e447c0d5d`).
   - Four historical experiment failures remain **unmodified** in `verification_manifest.json` (`FAIL`, fingerprint `acf8185e447c0d5d`, `exit=1`): `exp_stage11_audit`, `exp_reengineering_lab`, `exp_invention_lab`, `exp_gen12`.

3. **External Independence:**
   - All results reported here are `independently reproducible within the project` via the repo's deterministic seeds and `verify_runner.py`, and have `not independently verified` status outside this container.
