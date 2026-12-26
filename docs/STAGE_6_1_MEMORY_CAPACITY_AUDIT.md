# Stage 6.1 Memory & Capacity Audit

## Lingkup Audit
Pengukuran pertumbuhan memori jangka panjang pada horizon **1.000**, **5.000**, dan **10.000 langkah** (`RedQueenAgent::deliberate_step()` + penulisan DAM/VSA/WM/consolidation berkelanjutan) dengan dimensi HDV `vsa_dim = 2048` (`~16.4 KB/vektor`), `max_facts = 64`, `max_memory_bytes = 4 MB`, `max_episodic_patterns = 64`, `max_versions_per_key = 16`.

Sumber log eksperimen: `redqueen/logs/stage6_1_hardening_results.json`.

---

## Ringkasan Pengukuran Lintas Horizon (Seed `1001`)

| Horizon | `vsa_facts` | `vsa_bytes` | `dam_patterns` | `dam_versions` | `uordblks_end` (STL heap) | `vmrss_kb_end` | Anchor Retrieval Acc |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.000 langkah | 64 | 2,985,014 | 64 | <= 1024 | 3,541,744 | 11,360 KB | 100% (`1.0`) |
| 5.000 langkah | 64 | 3,067,538 | 64 | <= 1024 | 3,738,208 | 12,064 KB | 100% (`1.0`) |
| 10.000 langkah | 64 | 3,182,991 | 64 | 874 | 3,905,120 | 13,192 KB | 100% (`1.0`) |

---

## Kurva Plateau 10.000 Langkah (`AlignedBuffer` & `mallinfo2().uordblks`)

| Checkpoint | `AlignedBuffer` Live (bytes) | `mallinfo2().uordblks` (bytes) | Status |
|---|---:|---:|---|
| 2.500 langkah | 3,340,352 | 3,680,448 | Kapasitas fakta jenuh di 64 |
| 5.000 langkah | 3,348,032 | 3,742,704 | Mendekati plateau steady-state |
| 7.500 langkah | 3,689,920 | 4,116,544 | Fluktuasi sementara pembagian simbol |
| 10.000 langkah | 3,479,232 | 3,905,120 | Turun kembali (bebas pertumbuhan sekular) |

- **Pertumbuhan `5k -> 10k` (`AlignedBuffer`)**: `+131,200` bytes (fluktuasi terikat $\pm 20$ simbol aktif pada `16.4 KB/vektor`, jauh di bawah batas `262,144` bytes dan dibanding estimasi kebocoran tanpa GC sebesar `>82 MB`).
- **Pertumbuhan `5k -> 10k` (`uordblks`)**: `+162,416` bytes (`fordblks_end = 4,745,632`).
- **Norma `vsa_kb_` akhir**: `6.36748` (`<= 16.0` ceiling).
- **Energi DAM**: seluruh query menghasilkan nilai hingga (`std::isfinite` / `-inf` kosong), nol `NaN` dan nol `+Inf`.

---

## Verifikasi Multi-Seed & Reproduksibilitas (`10.000` Langkah)

| Seed | `vsa_facts` | `uordblks_end` | Anchor Acc | Determinism Checksum (`1001` Replay A vs B) |
|---|---:|---:|---:|---|
| `1001` (A & B) | 64 | 3,905,120 | `1.0` | `64:64:874:3214:530:6.36748` (Identik Bit-per-Bit) |
| `2002` | 64 | 3,841,216 | `1.0` | Terverifikasi |
| `3003` | 64 | 3,962,768 | `1.0` | Terverifikasi |

- **VSA Memory Ceiling Enforcement (`VSA-C2`)**: Pada batas `1 MB` dengan `vsa_dim = 2048`, sistem menjaga `estimated_memory_bytes = 1,013,568 <= 1,048,576` (`19` fakta aktif, `39` simbol vocabulary terbersihkan).
- **Sanitizer Audit (`ASan + UBSan + LSan`)**: `test_stage6_1_hardening_san` lulus `24/24` tanpa memory leak (`detect_leaks=1`), out-of-bounds, maupun undefined behavior.
