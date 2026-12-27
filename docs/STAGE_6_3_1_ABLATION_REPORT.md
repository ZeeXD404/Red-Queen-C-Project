# Stage 6.3.1 — Causal Ablation Report

**Source Fingerprint**: `2efde25ac4a5d323 (71 files)`  
**Seed**: `63199` (identical dataset, split, and query sequence across all 10 arms A–J)  
**Artifact**: `redqueen/logs/stage6_3_1_results.json` (`"asan": false`)

---

## 1. Stage 6.3.1 10-Way Causal Ablation Matrix (A–J)

| Arm | Clean Test MSE | Self-Support `n` | OOD Abstain | Noise Abstain | False Conf | Brier | Rejected | Mem Hints | Branch OK | WM Refs | Revised | Compute (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_full_integration` | `0.0520` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0517` | `3` | `1` | `1` | `12` | `1` | `1.0607` |
| `B_no_indep_validation` | `0.0520` | **`1.0685`** | `1.0000` | `1.0000` | `0.0000` | `0.0343` | `3` | `1` | `1` | `12` | `1` | `1.3613` |
| `C_no_hyp_competition` | **`0.1479`** | `0.0000` | `1.0000` | `1.0000` | `0.0000` | **`0.3837`** | `3` | `1` | `1` | `12` | `1` | `1.0467` |
| `D_no_contradiction` | `0.0520` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0517` | **`0`** | `1` | `1` | `12` | `1` | `1.6581` |
| `E_no_uncertainty_assess` | `0.0520` | `0.0000` | **`0.0000`** | **`0.0000`** | **`0.3333`** | **`0.3666`** | `3` | `1` | `1` | `12` | `1` | `0.9480` |
| `F_no_memory_retrieval` | `0.0520` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0517` | `3` | **`0`** | **`0`** | `12` | `1` | `1.0597` |
| `G_no_vsa_integration` | `0.0520` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0517` | `3` | `1` | **`0`** | `12` | `1` | `0.9745` |
| `H_no_world_model` | `0.0520` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0517` | `3` | `1` | `1` | **`0`** | `1` | `1.1065` |
| `I_no_revision` | `0.0520` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0517` | `3` | `1` | `1` | `12` | **`0`** | `1.1418` |
| `J_no_multi_branch_greedy` | `0.0520` | `0.0000` | `1.0000` | `1.0000` | `0.0000` | `0.0517` | `3` | `1` | **`0`** | `12` | `1` | `1.0075` |

### Key Causal Takeaways

- **Independent validation (`B`)**: Disabling it immediately restores fake self-supporting inflation (`0.0000 -> 1.0685`).
- **Hypothesis competition (`C`)**: Disabling it worsens clean held-out MSE by `2.84×` (`0.0520 -> 0.1479`) and Brier error by `7.42×` (`0.0517 -> 0.3837`).
- **Contradiction handling (`D`)**: Disabling it completely eliminates falsification/rejection (`3 -> 0`).
- **Uncertainty assessment (`E`)**: Disabling it collapses OOD and noise abstention (`1.0000 -> 0.0000`), spikes false confidence (`0.0000 -> 0.3333`), and degrades Brier by `7.09×` (`0.0517 -> 0.3666`).
- **Memory retrieval (`F`)**: Disabling it removes memory-hint hypothesis formation (`1 -> 0`) and breaks downstream relational branch resolution (`1 -> 0`).
- **VSA integration (`G`)**: Disabling it eliminates relational reasoning (`branch_goal_ok: 1 -> 0`).
- **World Model (`H`)**: Disabling it removes World Model prediction/uncertainty grounding (`wm_ref_ok: 12 -> 0`).
- **Hypothesis revision (`I`)**: Disabling it prevents spawning revised hypotheses (`revised_cnt: 1 -> 0`).
- **Multi-branch beam search (`J`)**: Falling back to greedy fails the dead-end trap (`branch_goal_ok: 1 -> 0`).

All 7 ablation assertions (`H31-ABL-B/D/E/F/G/H/J`): **PASS**.

*Honest note*: For `B_no_indep_validation`, Brier happened to appear lower (`0.0343` vs `0.0517`) solely because inflating `effective_support_n` on already-correct clean samples pushed confidence closer to `1.0`; that lower Brier is an artifact of unguarded self-confirmation on clean inputs, not genuine epistemic reliability.

---

## 2. Legacy Stage 6.3 10-Way Ablation Matrix (Re-verified)

From `redqueen/logs/stage6_3_reasoning_results.json` (`18/18 PASS`):

| Arm | Clean Acc | Noise Abs | OOD Abs | Ambig Abs | False Conf | Brier | Corr `eff_n` | Rejected | Generated | Mem Hint Hyps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_integration` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4103` | `1.2730` | `3` | `3` | `1` |
| `hyp_gen_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.3333` | `0.0000` | `0` | `0` | `0` |
| `evidence_eval_off` | `0.9000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.6157` | `0.0000` | `0` | `3` | `1` |
| `conflict_handling_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4228` | `1.2730` | `0` | `3` | `1` |
| `abstention_off` | `1.0000` | `0.0000` | `0.0000` | `0.0000` | `0.3333` | `0.4103` | `1.2730` | `3` | `3` | `1` |
| `memory_retrieval_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4103` | `1.2730` | `3` | `3` | `0` |
| `correlation_disc_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.3906` | **`9.0000`** | `3` | `3` | `1` |
| `null_model_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4013` | `1.2730` | `3` | `3` | `1` |
| `revision_off` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4103` | `1.2730` | `3` | `3` | `1` |
| `gen_on_no_mem_no_null` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` | `0.4013` | `1.2730` | `3` | `3` | `0` |

Notice `corr_eff_support` tightened from `2.16` (pre-Stage 6.3.1) to **`1.2730`** (vs undiscounted `9.0000`) after fixing the auto-correlation group-splitting bug!
