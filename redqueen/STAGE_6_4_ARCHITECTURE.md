# Stage 6.4 Architecture — Multi-Hop Reasoning, Structural Transfer, and Procedural Gating

## Overview
Stage 6.4 extends the non-Transformer C++20 Red Queen cognitive architecture from single-step relational hypothesis competition (Stage 6.3–6.3.2.5) into bounded multi-hop relational reasoning, constraint-validated structural transfer across unseen domains, and gated procedural skill reuse inside the closed cognitive loop.

## Core Modules Added
1. **Multi-Hop Relational Reasoner & Beam Search** (`include/redqueen/reasoning/multi_hop_reasoner.hpp`, `src/reasoning/multi_hop_reasoner.cpp`)
   - Typed knowledge graph (`TypedKnowledgeEdge`) tracking subject/object types, relation schema compatibility, preconditions, effects, conflict flags, and epistemic uncertainty.
   - Relation algebra (`RelationTypeSchema`) enforcing transitivity rules, domain/range type matching, and incompatible causal polarity pairs (e.g. `causes` vs `prevents`, `enables` vs `blocks`).
   - Bounded search modes (`BeamSearch`, `GreedySearch`, `RelationRetrievalOnly`, `NoSearchBaseline`) with canonical cycle rejection, state+node deduplication, intermediate precondition/effect tracking, VSA cosine scoring, and calibrated confidence attenuation & abstention.

2. **Structural Transfer Adapter** (`include/redqueen/reasoning/structural_transfer.hpp`, `src/reasoning/structural_transfer.cpp`)
   - Separates four distinct transfer metrics:
     - `surface_similarity`
     - `structural_similarity`
     - `functional_equivalence`
     - `causal_equivalence`
   - Bounded constraint-preserving role bijection (`align_and_evaluate`, `find_best_transfer`).
   - Negative transfer protection (`RejectNegativeTransfer`) on causal inversion, constraint violations, misleading high-surface mismatch, or historical post-outcome failure ledger entries.

3. **Procedural Skill Gating** (`include/redqueen/engine/procedural_gating.hpp`, `src/engine/procedural_gating.cpp`)
   - Extends `ProceduralSkill` backwards-compatibly with preconditions, required context, constraints, known failure conditions, resource budgets, and online validation EMA.
   - Six-check gate (`evaluate_skill_gate`): preconditions, context alignment, resource budget, failure conditions & constraints, structural transfer validation, and epistemic uncertainty.
   - Outputs explicit decisions: `Approve`, `Adapt`, `Defer`, `Reject`, `RequestMoreInformation`.

4. **Closed-Loop Integration** (`include/redqueen/engine/red_queen_agent.hpp`, `src/engine/red_queen_agent.cpp`)
   - Integrates Stage 6.4 reasoning, transfer, and skill gating directly into `RedQueenAgent::deliberate_step()` and `RedQueenAgent::plan_autonomous_subgoals()` while enforcing strict pre-outcome zero-target leakage and post-outcome ledger/EMA updates.

## Build & Verification Snapshot
- Snapshot fingerprint: `dcd0834aa7269a8ad729e482799a1e0f97a03741da3a21ad504727a9c79f7cf5` (`87` tracked files).
- `README.md` SHA-256 unchanged: `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`.
- Compiler: `g++ (Debian 12.2.0-14+deb12u1) 12.2.0` (`-std=c++20 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror`).
