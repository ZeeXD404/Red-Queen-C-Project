# Stage 6.2 — Continual Learning & Memory Consolidation Architecture

**Project:** Red Queen C Project (Non-Transformer C++20 Cognitive Core)  
**Scope:** Stage 6.2 only (Stage 6.3, 6.4, and 6.5 are NOT implemented)  
**Source Fingerprint:** `e826b4d0a6a56e4e` (`66` files)  
**README.md SHA-256 (unchanged):** `93e0b1a57bb18234221ce37b388311f8d992e3cb01f1008dee1de7a1086fccaf` (`16822` bytes)

## 1. Architectural Overview

Stage 6.2 introduces a unified, domain-agnostic continual learning and memory consolidation subsystem directly integrated with Red Queen's existing non-Transformer neural, memory, symbolic, and world-model modules. No Transformer layers, templates, lookup tables, or hardcoded task labels were introduced.

```
Experience Stream (deliberate_step / cognitive_step)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│  ConsolidationBank (learning/continual_learning.{hpp,cpp})│
│  • Schema validation (NaN/Inf/empty/dt/transition dims)  │
│  • Near-duplicate compression (support_count EMA)        │
│  • Autonomous manifold context signature (no task IDs)   │
│  • Contradiction / conflict deferral & resolution link   │
│  • Multi-factor priority scoring + capacity eviction     │
└──────────────┬───────────────────────────────────────────┘
               │ select_replay_batch() [uses isolated cl_rng_]
               ▼
┌──────────────────────────────────────────────────────────┐
│  Cross-Subsystem Consolidation Router (RedQueenAgent)    │
│  • CorticalPredictive  → PredictiveCodingNetwork + CLS   │
│  • ContinuousDynamics  → ContinuousTimeModel (CfC/LTC)   │
│  • SpikingEligibility  → EpropRecurrentNetwork (ALIF)    │
│  • WorldModelDynamics  → LatentWorldModel (RSSM+CfC)     │
│  • SymbolicSemantic    → VSA KB promotion (high-support) │
│  • ConflictDeferred    → Excluded until explicit resolve │
└──────────────────────────────────────────────────────────┘
```

## 2. Core Components

### 2.1 Unified `ExperienceRecord` Schema (`B2`)
Defined in `redqueen/include/redqueen/learning/continual_learning.hpp`, `ExperienceRecord` separates supervised mappings `(observation -> target)` from world-model transitions `(prev_observation, action -> next_observation, reward, dt)`. It tracks provenance, confidence, prediction error, surprise, novelty, relevance, domain diversity, stability, support count, replay count, autonomous context signature, conflict state, and cross-subsystem identifiers (`wm_slot`, `dam_record_id`, `vsa_fact_id`, `concept_id`).

Validation (`ConsolidationBank::validate_record`) rejects non-finite (`NaN`/`Inf`) scalars or vectors, empty mandatory vectors, negative `dt`, mismatched `prev_observation`/`next_observation`/`observation` dimensions when `has_transition` is true, and schema drift against established record dimensions.

### 2.2 Selective Priority Consolidation Bank (`B3`, `B7`)
`ConsolidationBank` maintains bounded capacity via both `max_experiences` and `max_memory_bytes`. Non-conflicting experiences are scored with normalized continuous factors:
- surprise (`w_surprise = 0.20`)
- prediction error (`w_prediction_error = 0.18`)
- confidence (`w_confidence = 0.15`)
- novelty (`w_novelty = 0.14`)
- domain diversity (`w_diversity = 0.13`)
- relevance (`w_relevance = 0.12`)
- repetition/support (`w_repetition = 0.08`)
- stability bonus and provenance weighting (`verified`/`ground_truth` vs `noisy`/`low_trust`)

Unresolved conflicts are flagged (`conflict_flag = true, conflict_resolved = false`), excluded from replay selection, and retained safely until explicit resolution via `RedQueenAgent::resolve_dam_conflict(...)` / `ConsolidationBank::mark_conflict_resolved(...)`.

### 2.3 Online Synaptic Stabilization — Diagonal Fisher / EWC (`B4`)
Each core neural subsystem maintains lazily allocated diagonal importance (`omega_*`) and EMA consolidation anchors (`star_*`), applying regularized updates $\Omega_i (\theta_i - \theta_i^*)$ with subsystem-specific defaults:
- `PredictiveCodingNetwork`: `ewc_lambda_pc = 0.35`, plus top-edge NLMS step damping when `x^2 > 1.0`, importance-protected dead-unit recycling, and aligned EWC buffer resizing inside `structural_reorganize()`.
- `ContinuousTimeModel` (`cfc_cell`): `ewc_lambda_cfc = 0.25`, applied across CfC/RK4-LTC/Adam update paths; `consolidate_replay_step(..., preserve_live_state=true)` restores the live hidden state identically.
- `EpropRecurrentNetwork` (`eprop_rnn`): `ewc_lambda_eprop = 0.20`, applied in `learn_after_step()`; `structural_plasticity_step()` protects synapses with `omega_W_rec > 0.02` from pruning; `consolidate_replay_step(..., preserve_live_state=true)` preserves live spiking/trace state.
- `LatentWorldModel` (`world_model`): `ewc_lambda_wm = 0.15`, delegating deterministic core EWC to `det_core_`; `consolidate_transition_replay(...)` replays from neutral baseline state without mutating live `h_`, `z_`, `prev_obs_graph_`, `last_sensed_obs_`, `online_prior_innov_`, or transition graph nodes/edges.

### 2.4 DAM Radial Shell Disambiguation (`B4`)
To address collinear scaled keys (`Exp A3`: shifts `0, +8, +16` along `+[1,1,1,1]`), `DamRetrievalResult` exposes `raw_key` and `DenseAssociativeMemory::recall_detailed()` performs Euclidean radial tie-breaking when cosine overlaps lie within `5e-3`, refining ambiguity (`radial_disambiguated`), radial penalty weighting, and effective confidence margins. `RedQueenAgent::deliberate_step()` incorporates radial shell proximity into `dam_familiarity`.

### 2.5 Determinism & Diagnostics (`B9`)
- `RedQueenAgent` maintains a dedicated `cl_rng_` seeded with `cfg.seed + 131ULL`, decoupled from diagnostics.
- Eight structured diagnostic events are emitted strictly when enabled (`OFF == TRACE` bit-exact invariance):
  `cl.experience_admitted`, `cl.experience_rejected`, `cl.conflict_deferred`, `cl.conflict_resolved`, `cl.replay_selected`, `cl.consolidation_executed`, `cl.stabilization_updated`, and `cl.routing_decision`.

### 2.6 Reactive vs. Deliberative Gating
Online `cl_bank_` replay runs inside `deliberate_step()` and explicit `consolidate()` / `consolidate_budgeted()` calls, while `cognitive_step()` performs ingestion, conflict tracking, anchor stabilization (when `!shift_shock && pre_mse < 0.06`), and gated CLS consolidation. This preserves rapid self-correction during abrupt contradictory regime shifts (`test_stage8_integration`, `cat_08`) and avoids conflating online replay with explicit consolidation ablations (`F-01`).
