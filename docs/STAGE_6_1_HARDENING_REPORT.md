# Stage 6.1 Hardening Report

## Ringkasan Eksekutif
Stage 6.1 Hardening memperkeras ketahanan sistem memori jangka panjang Red Queen sebelum implementasi Stage 6.2. Seluruh kelemahan kapasitas VSA, kebijakan retensi versi DAM, kebocoran simbol konsep pada VSA vocabulary, serta pengisian non-fact VSA KB jangka panjang telah diperbaiki dan diverifikasi lintas 1.000, 5.000, dan 10.000 langkah multi-seed.

- **Pre-hardening fingerprint**: `9fd9606a4b345611` (62 files)
- **Hardened Stage 6.1 fingerprint**: `184ac2db22d7248d` (63 files)
- **README.md integrity**: Untouched (`16822` bytes, SHA-256 `93e0b1a57bb18234221ce37b388311f8d992e3cb01f1008dee1de7a1086fccaf`)

---

## Temuan & Perbaikan Utama

### A1. Kebijakan Retensi Versi DAM & Riwayat Konflik
**File**:
- `redqueen/include/redqueen/memory/associative_memory.hpp`
- `redqueen/src/memory/associative_memory.cpp`

**Temuan Sebelum Hardening**:
- Batas versi per kunci di DAM rentan membuat histori bertambah tanpa klasifikasi peran versi (`Current`, `Historical`, `ConflictCandidate`) serta berisiko kehilangan jejak konflik aktif atau membuang catatan tanpa pencatatan deterministik.

**Perbaikan**:
- Penambahan `DamVersionRole` (`Current`, `ConflictCandidate`, `Historical`) dan `DamOverflowPolicy` (`RejectWhenProtectedFull`, `CompactLowestPriorityCandidate`).
- Perlindungan mutlak terhadap versi konflik aktif (`has_conflict`) saat pruning versi maupun eviction pattern.
- Hukum konservasi retensi eksak: `total_versions_retained + versions_evicted + versions_rejected == total_versions_seen`.
- Penambahan metrik `get_version()`, `retention_stats()`, `is_history_truncated()`, dan `truncation_reason()`.

### A2. Manajemen Kapasitas & Penyimpanan Inkremental VSA KB
**File**:
- `redqueen/include/redqueen/reasoning/vsa_reasoning.hpp`
- `redqueen/src/reasoning/vsa_reasoning.cpp`
- `redqueen/include/redqueen/engine/red_queen_agent.hpp`
- `redqueen/src/engine/red_queen_agent.cpp`

**Perbaikan**:
- Penegakan ganda atas `max_facts` dan `max_memory_bytes` (`VsaCapacityConfig`) melalui `register_relation_checked()`.
- Pembaruan akumulator KB inkremental kompleksitas $O(D)$ (`vsa_facts_raw_` + `sync_vsa_kb_view()`) serta paritas penuh terhadap rebuild berkala/eksplisit (`reconcile_vsa_kb()`), terukur `l2_err = 0.000000`.
- Penilaian retensi multi-faktor (`confidence`, `retrieval_count`, `support_count`, `provenance`, `recency`, `active`) yang melindungi fakta `reasoning_critical` dan konflik aktif yang belum terselesaikan.
- Pembersihan referensi simbol yatim (`release_fact_symbol_refs()` + `VsaReasoningEngine::erase_symbol()`).
- Emisi event diagnostik `vsa.fact_evicted` dan `vsa.capacity_rejected` tanpa memengaruhi state atau RNG saat level diagnostik `OFF` vs `TRACE`.

### A3. Perbaikan Kebocoran & Sinyal Jangka Panjang (Ditemukan Selama Pengujian 10.000 Langkah)
1. **Kebocoran Vektor Konsep VSA (`CONCEPT_*` & `HYP_SYM_*`)**:
   - `merge_or_prune_concepts()` sebelumnya menghapus `ConceptPrototype` tanpa membersihkan vektor simbol `CONCEPT_*` dari `vsa_.vocab_` dan tanpa memperbarui `prev_concept_id_`, serta simbol revisi `HYP_SYM_<rev>` terus bertambah tanpa batas selama ribuan langkah.
   - **Solusi**: Pembersihan otomatis vektor simbol tak terpakai di `merge_or_prune_concepts()`, penyesuaian indeks `prev_concept_id_`, serta pembatasan indeks simbol `HYP_SYM_` modulo 16.
2. **Dilusi Sinyal Fakta Terstruktur oleh `vsa_nonfact_kb_`**:
   - Selama 1.000–10.000 langkah `deliberate_step()`, penumpukan binding konsep/transisi pada `vsa_nonfact_kb_` mencapai norma `12.0` sehingga menurunkan proyeksi fakta jangkar (`anchor_0..anchor_3`) di bawah lantai deteksi $3.5\sigma$.
   - **Solusi**: Pembatasan norma `vsa_nonfact_kb_` pada `<= 2.5` di `add_vsa_nonfact_binding()` agar informasi relasional terstruktur tetap dapat diambil secara akurat (`anchor_acc = 1.0` pada seluruh horizon 1k/5k/10k dan 3 seed).
