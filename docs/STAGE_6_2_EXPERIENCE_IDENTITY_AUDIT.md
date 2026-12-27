# Stage 6.2.2 — Audit Integritas Identitas Pengalaman

- **Status Sub-fase**: PASS (`EI-1..EI-10`: **10/10**)
- **Maturity Label**: `Implemented`, `Unit tested`, `Integration tested`
- **Source Fingerprint**: `b6c93cef4924d2e7 (70 files)`
- **Diverifikasi dengan**: AVX2, ASan+UBSan+LSan, Scalar (`-mno-avx2`)

---

## Akar Masalah Sebelumnya

Deduplikasi yang hanya mengandalkan kemiripan parsial (`observation`, `target`) atau hash 64-bit berisiko menggabungkan:
- Dua transisi berbeda (`prev_observation`, `action`, `next_observation`, `reward`, atau `dt` berbeda),
- Dua pengalaman lintas domain (`task_domain_id` berbeda),
- Tipe catatan berbeda (`Supervised`, `Transition`, `Episodic`, `Conflicting`),
- Dua catatan berbeda yang kebetulan mengalami tabrakan hash,
- Catatan `ResolvedRejected` ke dalam catatan aktif.

---

## Perubahan Arsitektural (`continual_learning.{hpp,cpp}`)

1. Menambahkan `enum class ExperienceType : std::uint8_t` (`Supervised`, `Transition`, `Episodic`, `Conflicting`).
2. Menambahkan `ExperienceIdentityTolerance` dengan toleransi eksplisit untuk:
   - `obs_rel_tol = 0.03`
   - `tgt_rel_tol = 0.05`
   - `act_rel_tol = 0.03`
   - `prev_obs_rel_tol = 0.03`
   - `next_obs_rel_tol = 0.03`
   - `ctx_rel_tol = 0.05`
   - `reward_abs_tol = 1e-4`
   - `dt_abs_tol = 1e-4`
3. Menambahkan `compute_experience_content_hash()` **khusus untuk indexing/diagnostik** — tidak pernah dipakai sendirian untuk memutuskan duplikasi.
4. Menambahkan `are_experiences_compatible(a, b, tol, out_diff)` yang memeriksa konten penuh, `experience_type`, `task_domain_id`, `has_transition`, serta field transisi lengkap.
5. Duplikat sah mempertahankan `step_created` awal dan menambahkan entri ke `provenance_history`; catatan `ResolvedRejected` tidak pernah digabungkan ke catatan aktif.
6. Input tidak valid (`NaN`, `Inf`, `dt` negatif, dimensi tidak cocok) ditolak bersih sebelum masuk ke bank.

---

## Hasil Pengujian (`EI-1..EI-10`)

| ID | Skenario | Status |
|---|---|---|
| `EI-1` | Transisi dengan `prev_observation` berbeda tetap terpisah | PASS |
| `EI-2` | Transisi dengan `action` berbeda tetap terpisah | PASS |
| `EI-3` | Transisi dengan `next_observation` berbeda tetap terpisah | PASS |
| `EI-4` | Transisi dengan `reward` atau `dt` berbeda tetap terpisah | PASS |
| `EI-5` | `task_domain_id` berbeda mencegah penggabungan lintas domain | PASS |
| `EI-6` | Tipe `Supervised`, `Episodic`, dan `Transition` tetap terpisah | PASS |
| `EI-7` | Tabrakan hash paksa (*forced hash collision*) tidak pernah menggabungkan isi berbeda | PASS |
| `EI-8` | Duplikat sejati mempertahankan `step_created` temporal & `provenance_history` | PASS |
| `EI-9` | Catatan `ResolvedRejected` tidak pernah digabung ke catatan aktif | PASS |
| `EI-10` | Catatan tidak valid (`NaN` / `dt < 0` / dimension mismatch) ditolak bersih | PASS |

---

## Batasan Jujur

- Nilai toleransi `ExperienceIdentityTolerance` bersifat parametrik yang masuk akal untuk domain uji saat ini; domain berskala sangat kecil (`< 1e-4` pada reward/dt) mungkin memerlukan konfigurasi toleransi khusus.
- Perbandingan konten penuh berbiaya linear terhadap jumlah kandidat aktif di bank (`max_experiences = 384`), sehingga aman pada kapasitas default namun perlu indeks spasial jika kapasitas diperbesar ke orde `10^5+`.
