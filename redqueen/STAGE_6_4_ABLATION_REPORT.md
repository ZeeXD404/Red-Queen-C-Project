# Stage 6.4 Ablation Report

## Nine-Arm Experimental Comparison (`n = 5` Held-Out Seeds: `6401..6405`)
Data source: `logs/stage6_4/stage6_4_ablation_summary.json` and `logs/stage6_4/stage6_4_benchmark_raw.json`.

| Arm ID | Description | Pass Rate | Mean Score | Wall ms/seed (mean +/- std) | Failing Scenarios (0/5) |
|---|---|---|---|---|---|
| `A_Full_Stage6_4` | Full Beam + Constraints + Transfer + SkillGate | 100.00% | 0.987299 | 1086.11 +/- 14.50 | None |
| `B_Greedy_Search` | Greedy Search Baseline (`beam_width=1`) | 86.67% | 0.853965 | 1090.50 +/- 17.65 | `S03`, `S07` |
| `C_Relation_Retrieval_Only` | 1-Hop Relation Retrieval Only | 53.33% | 0.520632 | 1098.61 +/- 25.48 | `S01..S06`, `S14` |
| `D_No_Search_Baseline` | No-Search Baseline | 40.00% | 0.387299 | 1111.71 +/- 45.79 | `S01..S08`, `S14` |
| `E_No_Transitivity_No_Type` | Ablation: No Transitivity / Type Checks | 93.33% | 0.920632 | 1067.88 +/- 13.66 | `S04` |
| `F_No_Intermediate_State` | Ablation: No Intermediate State Tracking | 93.33% | 0.920632 | 1089.97 +/- 29.60 | `S08` |
| `G_No_Negative_Transfer_Guard` | Ablation: No Negative Transfer Guard | 86.67% | 0.853965 | 1095.30 +/- 20.01 | `S10`, `S11` |
| `H_No_Skill_Gating` | Ablation: No Procedural Skill Gating | 93.33% | 0.920632 | 1126.62 +/- 13.62 | `S12` |
| `I_No_Structural_Transfer` | Ablation: No Structural Transfer | 73.33% | 0.733333 | 1101.11 +/- 43.35 | `S09`, `S10`, `S11`, `S13` |

## Causal Interpretation
- Removing multi-hop search (`C`, `D`) collapses 2-hop and 3/4-hop accuracy from `100%` to `0%`.
- Replacing beam search with greedy search (`B`) fails multi-branch distractor traps (`S03 = 0/5`) and competing-path ambiguity detection (`S07 = 0/5`).
- Removing transitivity checks (`E`) causes false chaining across non-transitive `near` relations (`S04 = 0/5`).
- Removing intermediate state tracking (`F`) bypasses unsatisfied edge preconditions (`S08 = 0/5`).
- Removing the negative transfer guard (`G`) admits constraint-violating (`S10 = 0/5`) and causally inverted high-surface traps (`S11 = 0/5`).
- Removing skill gating (`H`) permits unsafe skill execution under active failure tags (`S12 = 0/5`).
- Removing structural transfer (`I`) drops unseen renamed/held-out OOD domain generalization (`S09 = 0/5`, `S13 = 0/5`).
