# Stage 6.1 Hardening Test Matrix

Suite uji khusus: `redqueen/tests/test_stage6_1_hardening.cpp` (target Makefile: `stage6_1_hardening` dan `sanitize-hardening`).

---

## A1. DAM Version Retention (`DAM-R1..DAM-R10`) — 10/10 PASS

| ID | Pengujian | Hasil Terukur |
|---|---|---|
| `DAM-R1` | Pengulangan observasi identik memperkuat entri tanpa pembengkakan versi | PASS |
| `DAM-R2` | Peran versi berbeda (`Current`, `ConflictCandidate`, `Historical`) terlacak tepat sebelum/sesudah resolusi | PASS |
| `DAM-R3` | Konflik aktif melampaui batas `16` ditolak eksplisit tanpa penghapusan diam-diam | PASS (`retained=16, rejected=8`) |
| `DAM-R4` | Versi `Historical` tak terlindungi terlama dievikt terlebih dahulu sebelum menolak konflik baru | PASS |
| `DAM-R5` | Kebijakan `UpdateIfHigherSurprise` memperbarui `Current` sekaligus menjaga histori terlindungi | PASS |
| `DAM-R6` | Kebijakan `CompactLowestPriorityCandidate` membersihkan kandidat prioritas terendah dengan tepat | PASS |
| `DAM-R7` | Eviction pattern melindungi pola berkonflik aktif dan menolak penulisan saat kapasitas penuh | PASS |
| `DAM-R8` | Hukum konservasi (`retained + evicted + rejected == seen`) berlaku pada 2.000 update | PASS (`16+0+1984==2000`, `16+1984+0==2000`) |
| `DAM-R9` | Aliran 1.500 update teresolusi membatasi histori via pemangkasan `Historical` | PASS (`retained<=8, evicted=1492, rejected=0`) |
| `DAM-R10` | Determinisme penuh statistik retensi dan histori versi | PASS (`3:18:50:2:30:3\|...`) |

## A2. VSA Capacity & Incremental KB (`VSA-C1..VSA-C10`) — 10/10 PASS

| ID | Pengujian | Hasil Terukur |
|---|---|---|
| `VSA-C1` | Penegakan batas ketat `max_facts = 16` pada 100 penulisan berturut-turut | PASS (`16 fakta, 84 evicted`) |
| `VSA-C2` | Penegakan batas `max_memory_bytes = 1 MB` beserta pembersihan simbol yatim | PASS (`1,013,568 B, 19 fakta, 39 vocab`) |
| `VSA-C3` | Beban 2.500 penulisan tetap terbatas di `256` fakta via update inkremental $O(D)$ | PASS (`256 fakta, 4,744 inc_ops`) |
| `VSA-C4` | Fakta lama terverifikasi yang sering diambil mengalahkan distraktor baru berkepercayaan rendah | PASS (`Clear`, `retrieval_count >= 6`) |
| `VSA-C5` | Konflik aktif & fakta `reasoning_critical` tidak pernah dievikt; overflow ditolak eksplisit | PASS (`4/4 protected, 1 rejected`) |
| `VSA-C6` | Paritas akumulator inkremental $O(D)$ murni terhadap rebuild penuh (`auto_reconcile=0`) | PASS (`l2_err = 0.000000`) |
| `VSA-C7` | Reinforcement fakta yang sudah ada berhasil pada kapasitas penuh sementara fakta baru ditolak | PASS |
| `VSA-C8` | Event diagnostik `vsa.fact_evicted` dan `vsa.capacity_rejected` terpicu tepat | PASS |
| `VSA-C9` | Akurasi retrieval pasca-eviction: `6/6` fakta terlindungi `Clear`, fakta terbuang `NoMatch` | PASS |
| `VSA-C10` | Paritas deterministik bit-identik antara mode diagnostik `OFF` vs `TRACE` | PASS (`10:19:6:15:121408\|...`) |

## A3. Long-Running Memory Stability (`LRS-1..LRS-4`) — 4/4 PASS

| ID | Pengujian | Hasil Terukur |
|---|---|---|
| `LRS-1` | Horizon 1.000 langkah stabil, terbatas, hingga, `100%` anchor retrieval | PASS |
| `LRS-2` | Horizon 5.000 langkah stabil, terbatas, hingga, `100%` anchor retrieval | PASS |
| `LRS-3` | Horizon 10.000 langkah multi-seed (`1001, 2002, 3003`) bebas kebocoran & ledakan norma | PASS (`aligned_delta=131200, uordblks_delta=162416`) |
| `LRS-4` | Reproduksibilitas bit-identik antar replay 10.000 langkah seed identik | PASS (`64:64:874:3214:530:6.36748`) |
