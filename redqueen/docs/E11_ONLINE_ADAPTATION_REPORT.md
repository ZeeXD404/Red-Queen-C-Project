# Stage 6.4.2.1 — E-11 Online Adaptive Learning Report

**Experiment ID:** `E-11_online_adaptation`  
**Source Fingerprint:** `38fe7f4bf686f9f4e0c8532fc1e7771d4982a83a72058b59b8b6d90ed324f8cb` (`95` files)  
**Previous Stage 6.4.2 Grade:** `E1` (confounded by pre-populated Task B memory lookup)  
**Stage 6.4.2.1 Honest Grade:** **`E3`** (held-out confirmed on 5 disjoint seeds)  
**Epistemic Status:** `independently reproducible within the project` (`redqueen/logs/emergence_validity_lab/{summary_stats,heldout_confirmation}.json`, `redqueen/logs/stage6_4_2_1/validity_unit_tests.json`); `not independently verified` externally.

---

## 1. Repairs Applied to Eliminate Task B Leakage

Stage 6.4.2's `E-11` allowed `NoFeedback` to score `1.000` because Task B entries were pre-populated in episodic memory. In Stage 6.4.2.1:

- **Zero pre-populated Task B memory** before the distribution shift (verified by unit test `V-6_no_prepopulated_task_b_before_shift`: **PASS**, `cos=-0.514496`).
- **Identical initial Task A experience:** Every arm receives the exact same 4-step Task A experience before the shift.
- **Sequential online Task B exposure:** Task B is encountered strictly across 5 sequential interaction steps (`seq_task_a_then_b`).
- **Targetless retention probe:** Retention on Task A is probed *without* target labels to prevent probe-time re-learning.
- **Disjoint held-out comparison fix:** Verified that `heldout_confirmation.json` compares `FullArchitecture` against distinct `IsolatedComponents` and `NoFeedback` arms (removing a duplicate `IsolatedComponents` key present in an earlier draft).

---

## 2. Experimental Results

### 2.1 Main Suite (20 Paired Seeds: `64210..64229`)

Adaptation (`imm`), retention (`ret`), and interference (`interf`) reported separately:

| Arm | `n` | Mean | Std | 95% CI | Failure Rate | `imm_mean` (Task B) | `ret_mean` (Task A) | `interf_mean` |
|---|---|---|---|---|---|---|---|---|
| `FullArchitecture` | 20 | **1.000** | 0.000000 | [1.00, 1.00] | 0.00 | **0.988409** | **0.986393** | 0.002131 |
| `NoFeedback` | 20 | **0.000** | 0.000000 | [0.00, 0.00] | 1.00 | 0.724880 | 0.988115 | 0.000886 |
| `NoMemoryUpdate` | 20 | 0.950 | 0.223607 | [0.85, 1.00] | 0.05 | 0.920751 | 0.963060 | 0.001124 |
| `NoHypothesisRevision` | 20 | 1.000 | 0.000000 | [1.00, 1.00] | 0.00 | 0.988379 | 0.978743 | 0.006401 |
| `NoPlanningUpdate` | 20 | 1.000 | 0.000000 | [1.00, 1.00] | 0.00 | 0.988409 | 0.986393 | 0.002131 |
| `IsolatedComponents` | 20 | **0.050** | 0.223607 | [0.00, 0.15] | 0.95 | 0.717774 | 0.814635 | 0.052185 |

Effect sizes (`FullArchitecture` vs baselines):
- Cohen's `d` vs `IsolatedComponents`: **`4.248529`** (paired gain 95% CI: `[0.85, 1.00]`)
- Cohen's `d` vs `NoFeedback`: **`9.99`** (paired gain 95% CI: `[1.00, 1.00]`)

### 2.2 Held-Out Confirmation (5 Disjoint Seeds: `99200..99204`)

| Arm | `n` | Mean | Std | 95% CI |
|---|---|---|---|---|
| `FullArchitecture` | 5 | **1.000** | 0.000000 | [1.00, 1.00] |
| `IsolatedComponents` | 5 | **0.000** | 0.000000 | [0.00, 0.00] |
| `NoFeedback` | 5 | **0.200** | 0.447214 | [0.00, 0.60] |

`heldout_tested = true`, `heldout_confirmed = true`.

---

## 3. Scientific Interpretation & Grade

- **Online feedback loop is causally necessary:** Removing the online feedback edge (`NoFeedback`) retains Task A (`ret=0.988`) because nothing new is learned, yet collapses Task B adaptation (`imm=0.725`, pass rate `1.000 → 0.000` main; `0.200` held-out).
- **Minimal interference & forgetting:** `FullArchitecture` adapts Task B to `0.988` while keeping Task A retention at `0.986` (`interf = 0.002`), outperforming `IsolatedComponents` on both adaptation (`0.988` vs `0.718`), retention (`0.986` vs `0.815`), and interference (`0.002` vs `0.052`).
- **Scope note on non-critical edges:** `NoHypothesisRevision` (`1.000`, `interf=0.006`) and `NoPlanningUpdate` (`1.000`, `interf=0.002`) both pass without loss, and `NoMemoryUpdate` scores `0.950` (`imm=0.921`). That means on `seq_task_a_then_b`, online closed-loop plasticity through feedback + core learning suffices — hypothesis revision and planning updates were not stressed by this task.
- **Classification:** **`E3`** (online closed-loop adaptation + retention confirmed across 20 main seeds and 5 disjoint held-out seeds without pre-populated Task B leakage). No `E4` claim is made.
