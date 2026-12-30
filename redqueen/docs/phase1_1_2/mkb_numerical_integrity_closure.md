# Phase 1.1.2 — MKB Numerical Integrity Closure

## Root Cause Found
`MkbConceptStore::update_prototype_state()` and related mutators wrote `obs_centroid`, `latent_centroid`, `expected_target`, `radius_ema`, `confidence`, and `NumericVector` attributes without finiteness, bounds, or dimension validation. Naive cosine/L2 sums also risked overflow on extreme magnitudes (`1e200`) or underflow on tiny scales (`1e-200`).

## Hardening Implemented
- `src/mkb/mkb_concept_store.cpp`:
  - Added `is_finite_vec()`, `is_valid_unit_scalar()`, `is_valid_positive_finite()`, and `is_valid_attribute_value()` (checks `NumericVector` finiteness and `Rational` denominator `> 0`).
  - Upgraded `vec_cosine()` and `vec_l2()` to max-abs scaled overflow/underflow-safe implementations handling zero-norm and non-finite elements explicitly.
  - Guarded `create_or_link_prototype()`, `update_prototype_state()`, `assert_attribute()`, `assert_relation()`, `ingest_experience()`, `compose_concepts()`, and `find_nearest_concept()`: invalid inputs return explicit errors (`MkbError::InvalidArgument` / `MkbError::InvalidState` / `LearningUpdateSummary::ok = false`) and **preserve previous valid concept state verbatim** without silently zeroing.
  - Hardened `AttributeValue::equals_semantic()` so non-finite floats never compare equal.
- `src/mkb/mkb_bridge.cpp`:
  - Added `is_finite_obs()` and overflow-safe `safe_l2_norm()` for radial OOD scaling.
  - Empty query returns `InsufficientInfo` / `InsufficientEvidence`; non-finite query returns `Unknown` / `InvalidEvidence` with `invalid_input = true`.

## Verification (`test_phase1_1_2_safety`)
All numerical cases passed (`55/55` total checks in suite, `0` failed):
- Rejected `NaN`, `+Inf`, `-Inf` in `obs_centroid`, `expected_target`, `NumericVector` attribute, `confidence`, `obs_query`, and `ingest_experience`.
- Rejected zero/negative `radius_ema`, out-of-range `confidence` (`-0.1`, `1.5`), negative `evidence_weight`, and centroid dimension mismatch.
- Verified previous valid `obs_centroid`, `expected_target`, `radius_ema`, and `version` preserved verbatim after rejected updates.
- Verified `1e200` and `1e-200` nearest-concept search and zero-norm query safety without overflow/underflow.
- Verified `compose_concepts()` rejects or remains finite on extreme-scale operands.
