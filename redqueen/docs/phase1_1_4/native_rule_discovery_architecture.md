# Phase 1.1.4 — Native Rule Discovery Architecture

## Core Module
- Header: `redqueen/include/redqueen/mkb/mkb_rule_discovery.hpp`
- Implementation: `redqueen/src/mkb/mkb_rule_discovery.cpp` (registered in `Makefile` `CORE_SRCS`)
- Agent Integration: `RedQueenAgent::mkb_rule_discovery()` (non-invasive when `enable_mkb_cognitive_coupling == false`)

## Rule Evidence & Lifecycle Model
Each `DiscoveredCompositionRule` stores:
- Binary pattern key `(r1, r2, composed_rel)`
- Evidence classification: `Correlation`, `Association`, `Temporal`, `CausalEvidence`, `Compositional`
- Lifecycle state: `Proposed`, `Active`, `Revised`, `Rejected`
- Support count, counter-evidence count, misleading temporal count, premise pair count
- Distinct triple, source, target, and domain counts
- Conditional precision, unconditional base rate, lift over base rate, temporal consistency
- Beta-posterior-inspired confidence, uncertainty, and confidence decay
- Online prediction hits, misses, and `prediction_error_ema`
- Provenance experience IDs and full `revision_history` audit trail
- Deterministic ordering via `std::map` / `std::set` (independent of hash bucket order)

## Distribution Shift Epoch Segmentation
When a previously `Active` rule accumulates online misses causing `prediction_error_ema >= shift_reject_error_ema`, `run_discovery_cycle()` advances `shift_epoch_step_[{r1, r2}]` to that rule's last valid update step, uninstalls the obsolete rule from `MkbConceptStore`, and evaluates post-shift replacement candidates strictly against post-epoch premise triples.
