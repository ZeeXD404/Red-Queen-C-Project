# RQ-UCA Phase 0 — Cognitive Core Gate Closure Report

**Phase 0 Final Status:** **`COMPLETE`** *(all four mandatory P0 gates `P0.1`–`P0.4`, the `skill_gate`/CEM arbitration conflict, all 6 cross-interaction checks, all 23 regression shards, and `scalar`/`debug`/`san_avx2` checks pass; known secondary limitations documented honestly in Section 5).*  
**Stage 6.5 Baseline Fingerprint (preserved history):** `9ea698c3c45ec35ecd5688765adda0ba9753c3b8f1cc4d6ad975e30f01d1121f` (`97` files)  
**Phase 0 Verified Source Fingerprint:** `7eb49d393975723b7de00c01cb472bb4170e8eeacc08ce2ce8659349b276d9c9` (`99` files; `redqueen/logs/verification_manifest.json`)  
**`/README.md` SHA-256 (unmodified):** `e75a06c277211e7d5f512f55b8a85f4d53e183d9d23fd877369f42be26f77edd`

---

## 1. Mandatory P0 Gate Summary

| Blocker | Detailed Report | Key Metric(s) | Gate | Status |
|---|---|---|---|---|
| **`P0.1` (`E-11`)** | `P0_1_E11_HYPOTHESIS_ISOLATION.md` | `Full pass=1.000000`, `ret=0.943378`, `interf=0.029859`; Held-out `ret=0.960854`; `domain_id` held-out `acc=0.998916, interf=0.000000` | `pass>=0.85, ret>=0.85, interf<=0.10` | **PASS** |
| **`P0.2` (`N-8`)** | `P0_2_N8_UNCERTAINTY_CALIBRATION.md` | `E2`; `known_ok=1.000000`, `ood_abs=1.000000`, `conf_abs=1.000000`, `1-Brier=0.904578`; held-out `50/50`; `SELF-07` intact | `known>=0.85, ood>=0.90, conf>=0.90` | **PASS** |
| **`P0.3` (`E-9` + `skill_gate`)** | `P0_3_E9_CLOSED_LOOP_LEARNING.md` | Stage 6.5 `E-9`: `Full succ=0.950` (`0.900` held-out) vs `NoCross/NoFB 0.600` (`0.200` held-out); paired `d_dg=+0.988059` main, `+1.243818` held-out; zero target leakage; traceable `ActionSource` | `d>=0.8` main & held-out, zero leak | **PASS** |
| **`P0.4` (`N-5` + `CL-6.5`)** | `P0_4_CONTINUAL_LEARNING_STABILITY.md` | `N-5`: `E2`, `main=1.000`, `abl=0.100`, `heldout=0.833677`; `CL-6.5` mean fgt `0.018576` (`6/6` `SelectivePriority > NoReplay`), `conf=1.000`, `prov=1.000`; parametric-only `SelectivePriority` `0.684 vs 0.574` | `N-5 ho>=0.80, abl<0.20, fgt<=0.25, prov=1.000` | **PASS** |

All 10 Stage 6.5 new emergence experiments (`N-1`–`N-10`) grade **`E2`** in `redqueen/logs/phase0/stage6_5_rerun/emergence_new.json`. `E-7` (`Full imm=0.957506`, `WMOnly=0.845923`, `d=3.236593`, held-out `d=3.273398`), `E-8` (`6/6` `correct_gate=1.000000`), and `E-10` (isomorphic `Adapt`, `UnmappableHub7` `DeferInsufficientStructuralMatch`) show zero regression.

---

## 2. Six Cross-Interaction Checks (`phase0_cross_interactions.json` & `test_phase0_p0_closure`)

| ID | Interaction | Result | Key Evidence |
|---|---|---|---|
| `X1` | `E-11 + N-8` | **PASS** | `a_acc=0.870818`, OOD abstains (`OutOfDistribution`) |
| `X2` | `E-9 + N-5` | **PASS** | `dist=1.064815` (`1.191495` final), `eb=0.699349 -> ea=0.145036` |
| `X3` | `E-9 + skill_gate` | **PASS** | `gain=0.808859`, `arb=12/12` action-emitting steps traceable |
| `X4` | `E-11 + CL-6.5` | **PASS** | `dA=0.864136, dB=0.943885` (`0.982032, 0.914470` in lab), `bank=2` |
| `X5` | Hypothesis revision + episodic evidence | **PASS** | `versions=2`, `rev=1`, conflict preserved |
| `X6` | Continual learning + structural transfer | **PASS** | `ra=0.930874`, iso accepted, unmappable deferred |

---

## 3. Verification Matrix & Binary Checksums

| Suite / Profile | Result | Notes |
|---|---|---|
| `verify_runner.py --suite regression --rel-jobs 3` | **`23/23 PASS`** (`skipped=0, failures=0`) | `fp=7eb49d393975723b`, `99` files |
| `build/bin/test_phase0_p0_closure` (`rel_avx2`) | **`30/30 PASS`** | SHA-256: `2dfb85b337f1129d5bf1e12e37db079106a61393226e84fed6964a3a93c76f3d` |
| `build/bin/phase0_validation_lab` (`rel_avx2`) | **`exit 0`** | SHA-256: `056bed0bc551f568022f2f1fa2c5b5ab8a72a4c7c7ac20fc65418d8fcb4cd998` |
| `build/bin/stage6_5_cognitive_validation_lab` (`rel_avx2`) | **`exit 0`** | SHA-256: `165a9145c6ff70bad0bf61995355d17f39d90bd009750c8d5d142353990f7419` |
| `build/bin/test_stage6_5_validation` (`rel_avx2`) | **`10/10 PASS`** | SHA-256: `9c89fc8732a3420e305c5eeab2c8a27bf5887a6643a9e2f0dfb7f0200a3e121b` |
| `build/scalar/bin/test_phase0_p0_closure` (`-mno-avx2`) | **`30/30 PASS`** | SHA-256: `cdbbdf9a217a43d4156f3459e0cf11cf37b0750a1e6cadb4ce8215d1ec803a03` |
| `build/scalar/bin/test_stage6_5_validation` (`-mno-avx2`) | **`10/10 PASS`** | bit-exact parity |
| `build/debug_avx2/bin/test_phase0_p0_closure` (`-O0 -g3`) | **`30/30 PASS`** | SHA-256: `8f74aaaafdc9d9d19334ade66a3c06bd3736bce1d872cfeceda9a801a372dbc1` |
| `build/debug_avx2/bin/test_stage6_5_validation` (`-O0 -g3`) | **`10/10 PASS`** | bit-exact parity |
| `build/san_avx2/bin/test_phase0_p0_closure` (ASan+UBSan+LSan) | **`30/30 PASS`** | SHA-256: `6b4bf7449941a7ca014d713b331c02f862c8d6144a41cf51ce91c42f5d8b1a94` |
| `build/san_avx2/bin/test_stage6_5_validation` (ASan+UBSan+LSan) | **`10/10 PASS`** | `detect_leaks=1:halt_on_error=1` |
| `build/san_avx2/bin/test_stage6_3_2_closed_loop` (ASan+UBSan+LSan) | **`28/28 PASS`** | `detect_leaks=1:halt_on_error=1` |

---

## 4. Historical Preservations & Artifact Note
- Historical `redqueen/logs/stage6_5/` main lab JSONs (`summary.json`, `heldout.json`, `emergence_new.json`, `continual_learning.json`), Stage 6.4.x logs, and the 4 historical `FAIL` baselines (`exp_stage11_audit`, `exp_reengineering_lab`, `exp_invention_lab`, `exp_gen12`) were **not overwritten or deleted**.
- **Transparency note:** An earlier invocation of `test_stage6_5_validation` without an output-directory argument regenerated `redqueen/logs/stage6_5/unit_validation.json`; all subsequent multi-profile/sanitizer runs wrote to temporary `/tmp/s65_*` paths and were cleaned up.
- All new Phase 0 raw outputs reside in `redqueen/logs/phase0/` (`phase0_summary.json`, `phase0_e9_cohen_d.json`, `phase0_heldout.json`, `phase0_cross_interactions.json`, and `stage6_5_rerun/`).

---

## 5. Honest Remaining Limitations (Outside Mandatory P0 Gates)
1. **Secondary 44-step `E-9` stress test (`phase0_e9_cohen_d.json`):** When `state[2..3]` are overwritten with actions `(a0, a1)` and the goal stays fixed through a midpoint polarity flip (`t=14`), `outcome_improvement` strongly passes (`d=+1.079` vs `NoCross`), but `dist_gain` vs `NoCross` is `d=+0.106` (rotated held-out `+0.094`) due to high `NoCross` drift variance (`sd=2.535`).
2. **1-step actuator delay (`P0.3_delayed_plant_finite`):** Output stays finite (no NaN/Inf), but delayed-plant adaptation still achieves negative net gain (`-2.611647`), because `act_dyn_W_` models a 1-step Markov delta (`a_{t-1} -> Δs_t`).
3. **`CL-6.5` episodic vs parametric attribution:** Full-system retention (`0.985` mean) is heavily aided by episodic DAM + scoped hypothesis isolation (`NoReplay = 0.982`). Parametric-only testing (`SelectivePriority = 0.684` vs `NoReplay = 0.574`) isolates the true neural replay/stabilization gain (`+0.110` retention, `-0.083` forgetting).
4. **Sanitizer coverage scope:** ASan+UBSan+LSan passed cleanly on `test_phase0_p0_closure`, `test_stage6_5_validation`, and `test_stage6_3_2_closed_loop` only; long-running soak tests, full `experiment` binaries, and Android/ARM64 targets have **not** been sanitizer-run (do not claim universal leak freedom beyond those tested paths).
5. **Architectural scope:** Phase 1 (unified MKB `ConceptRecord`, decoder, composer, unknown gate), Phase 2 (binary serialization, heap cap, ARMv8/NEON), Phase 3 (perception & grounded non-LLM language), and Phase 4 (event-driven autonomy daemon) have **not** been implemented yet — Phase 0 unlocks entry to Phase 1.
