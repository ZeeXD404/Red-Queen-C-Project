# Phase 1.1.5 — Build & Sanitizer Verification Matrix

| Configuration | Target | Exit | Summary | Log |
|---|---|---:|---|---|
| Release AVX2 (`-O2 -mavx2`) | `test_stage6_1_hardening` | `0` | `24/24 PASS` (`251,120 B`) | `logs/phase1_1_5/avx2_stage6_1_hardening.txt` |
| Release Scalar (`-O2 -mno-avx2`) | `test_stage6_1_hardening` | `0` | `24/24 PASS` (`251,120 B`) | `logs/phase1_1_5/scalar_stage6_1_hardening.txt` |
| Debug AVX2 (`-O0 -g3 -mavx2`) | `phase1_1_5_backend_parity_lab` | `0` | Bitwise exact match | `logs/phase1_1_5/parity_debug_avx2.json` |
| ASan (`-O1 -fsanitize=address`) | `test_phase1_1_2_safety` | `0` | `55/55 PASS` | `logs/phase1_1_5/asan_safety.txt` |
| UBSan (`-O1 -fsanitize=undefined`) | `test_phase1_1_2_safety` | `0` | `55/55 PASS` | `logs/phase1_1_5/ubsan_safety.txt` |
| LSan (`-O1 -fsanitize=leak`) | `test_phase1_1_2_safety` | `0` | `55/55 PASS` | `logs/phase1_1_5/lsan_safety.txt` |
| ASan (`-O1 -fsanitize=address`) | `test_phase1_mkb` | `0` | `ALL PASSED` | `logs/phase1_1_5/asan_phase1_mkb.txt` |
| UBSan (`-O1 -fsanitize=undefined`) | `test_phase1_mkb` | `0` | `ALL PASSED` | `logs/phase1_1_5/ubsan_phase1_mkb.txt` |
| LSan (`-O1 -fsanitize=leak`) | `test_phase1_mkb` | `0` | `ALL PASSED` | `logs/phase1_1_5/lsan_phase1_mkb.txt` |
| ASan (`-O1 -fsanitize=address`) | `test_phase0_p0_closure` | `0` | `30/30 PASS` | `logs/phase1_1_5/asan_p0.txt` |
| ASan (`-O1 -fsanitize=address`) | `test_stage6_1_hardening` | `0` | `24/24 PASS` | `logs/phase1_1_5/asan_stage6_1_hardening.txt` |
