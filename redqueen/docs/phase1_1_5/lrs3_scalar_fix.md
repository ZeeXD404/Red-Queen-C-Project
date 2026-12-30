# Phase 1.1.5 — Root Cause & Fix of `scalar_stage6_1_hardening` (`LRS-3`)

**Status:** **`PASS` (threshold `262,144 B` UNTOUCHED; exact byte-for-byte parity achieved).**

## Root Cause
- Repository-wide scan for `#if defined(__AVX2__)` identified `src/math/linalg.cpp` (`dot`, `l2_norm`, `cosine_similarity`) as the sole mathematical divergence between `-mavx2` and `-mno-avx2` (with `-ffp-contract=off` already enforced on both).
- AVX2 used a **4-lane pairwise lane-interleaved reduction tree**: `(acc[0] + acc[1]) + (acc[2] + acc[3]) + tail`.
- Scalar used a **1-lane sequential chain**: `(((x0 + x1) + x2) + x3) + ...`.
- Because IEEE-754 floating-point addition is non-associative, the 1–2 ULP difference pushed Scalar over a hypothesis-minting boundary between steps 5,000 and 10,000 (`hyp=9` vs `hyp=8`, `+6,528 B` `AlignedBuffer` + `+26,064 B` STL heap = `283,440 B > 262,144 B`).

## Principled Fix
Aligned the `#else` Scalar branches of `dot()`, `l2_norm()`, and `cosine_similarity()` in `src/math/linalg.cpp` to use the exact same 4-lane accumulator reduction tree `(acc[0] + acc[1]) + (acc[2] + acc[3]) + tail`.
- Did NOT raise the `262,144 B` threshold.
- Did NOT alter `HypothesisEngine` or weaken `P0.1` / `E-11`.
- Preserved `dot_scalar()` unchanged.

## Verified Results (run from `/tmp` cwd to protect historical logs)
| Backend | Exit | `aligned_delta_5k_10k` | `heap_uordblks_delta` | `fordblks` | `LRS-4` Digest | Result |
|---|---:|---:|---:|---:|---|---|
| Release AVX2 (`-O2 -mavx2`) | `0` | `150,528 B` | **`251,120 B`** | `3,198,032 B` | `64:64:874:3214:605:6.30678` | **`PASS`** (`24/24`) |
| Release Scalar (`-O2 -mno-avx2`) | `0` | `150,528 B` | **`251,120 B`** | `3,198,032 B` | `64:64:874:3214:605:6.30678` | **`PASS`** (`24/24`) |
| ASan AVX2 (`-O1 -fsanitize=address`) | `0` | `150,528 B` | `0 B` (ASan alloc) | `0 B` | `64:64:874:3214:605:6.30678` | **`PASS`** (`24/24`) |

`diff -u avx2_stage6_1_hardening.txt scalar_stage6_1_hardening.txt` produced **0 bytes** (byte-for-byte identical output across all 24 tests).
