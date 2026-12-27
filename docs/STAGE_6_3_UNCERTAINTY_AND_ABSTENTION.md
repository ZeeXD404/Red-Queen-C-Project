# Stage 6.3 — Estimasi Ketidakpastian, OOD & Epistemic Abstention

- **Maturity Label**: `Implemented`, `Unit tested`, `Integration tested`, `Partially validated` (catatan kalibrasi Brier pada OOD di bawah)
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **Pengujian Terkait**: `HYP-2`, `HYP-3`, `HYP-4`, `HYP-5`, `HYP-9`, `ABL-3`

---

## Mekanisme Keputusan & Abstention (`AbstentionDecision`)

`HypothesisEngine` mengevaluasi 4 pemicu abstention sebelum berkomitmen pada `Prediction` / `TentativePrediction`:
1. **Bukti tidak cukup (`InsufficientEvidence`)**: total bukti efektif `< min_effective_evidence` (`2.0`) atau konflik berat tanpa resolusi (`HYP-2`, `HYP-5`).
2. **Deteksi Out-of-Distribution (`OutOfDistribution`)**: jarak terstandar Welford terhadap statistik observasi global melebihi `ood_distance_threshold = 3.2` (`HYP-9`: **`hits = 5/5` seeds**).
3. **Model Null / Noise (`NoiseSuspected`)**: posterior model null melampaui `noise_dominance_threshold = 0.42` (`HYP-4`: **`abstained = 8/8`**).
4. **Ambiguitas margin non-null (`Ambiguous`)**: selisih dua hipotesis non-null teratas di bawah `ambiguity_margin = 0.14` (diverifikasi memicu event `hypothesis.ambiguous` di `DIAG-1`).

---

## Hasil Pengujian & Ablasi Abstention

| Tes | Kondisi | Hasil Aktual (AVX2 / ASan / Scalar) | Status |
|---|---|---|---|
| `HYP-2` | Bukti kontradiktif | `dec=InsufficientEvidence` | PASS |
| `HYP-3` | Hipotesis bersaing nyaris seri | `margin=0.480900, dec=NoiseSuspected` | PASS |
| `HYP-4` | Aliran noise murni | `abstained=8/8` | PASS |
| `HYP-5` | 0 atau 1 sampel | `InsufficientEvidence` | PASS |
| `HYP-9` | Observasi OOD (5 seed) | `hits=5/5` | PASS |
| `ABL-3` | `abstention_off` vs `full_integration` | `noise_abs: 1.00->0.00`, `ood_abs: 1.00->0.00`, `ambig_abs: 1.00->0.00`, `false_conf: 0.00->0.3333` | PASS |

---

## Metrik Kalibrasi (`CalibrationStats`) & Keterbatasan Jujur

`CalibrationStats` melacak `brier_score`, `ece`, `coverage`, `selective_risk`, `false_confidence_rate`, `correct_abstention_rate`, dan `false_abstention_rate`.

**Temuan jujur (alasan label `Partially validated`):**
1. Pada suite ablasi Stage 6.3 (`redqueen/logs/stage6_3_reasoning_results.json`), **`full_integration` memiliki `brier = 0.4286`**, sedikit lebih tinggi daripada `hyp_gen_off` (`0.3333`) dan `correlation_disc_off` (`0.3908`). Penyebab teridentifikasi: trial OOD tetap dihitung pada Brier score menggunakan probabilitas posterior hipotesis yang masih non-nol **meskipun** flag `ood_detected = true` sudah memicu keputusan abstention (`OutOfDistribution`, `correct_abstain_ood = 1.0000`, `false_confidence_rate = 0.0000`).
2. Pada `HYP-3`, ketika dua hipotesis berlawanan yang simetris berimbang mendorong massa probabilitas ke model null/noise, keputusan yang muncul adalah **`NoiseSuspected`** (bukan `Ambiguous`). Event `hypothesis.ambiguous` tetap terbukti aktif dan diuji terpisah melalui ambiguitas margin non-null / multi-objek VSA di `DIAG-1`.
3. Perbaikan kalibrasi posterior eksplisit saat `ood_detected == true` dicatat sebagai kandidat pekerjaan tahap berikutnya dan **tidak** disembunyikan maupun direkayasa agar Brier tampak lebih rendah.
