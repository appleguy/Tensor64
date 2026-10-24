# Turn 4: Engram export and wire-layout audit

**Review:** Turn 3 correctly separated router task gradients from auxiliary gradients and drafted a tiny E0 fixture, but **AST parsing did not prove that fixture runs**, nor could its Python hash check establish ROM or trained-table export parity. It also used two toy hash heads per n-gram order while the source's production Engram format has **four**. Before spending GPU-hours on teacher-conditioned Engram, the higher-value missing gate is a **trained weight → INT4 byte format → SD address → decoder** contract.

## Newly verified source discrepancies

- **Different row formats:** `experiments/t64_quality/export_engram_v2.py` and `benchmarks/n64/engram_reference.h` use **INT8, 66 B/row**. The standalone INT4 decoder in `engram_reference.c` uses **low-nibble-first two's complement**, while the SOL11/X5v6 runtime's `x5v6_engram_real.h::x5r_decode_row` uses **high-nibble-first offset-binary**. These INT4 codecs both occupy **34 B/row but are incompatible**. For q pairs `[-8,-7],[-1,0],[1,7]` their first three bytes are **`98 0F 71` vs `01 78 9F`**.
- **Logical versus placed bytes:** four heads each for bigrams/trigrams, with 98,317/163,841 rows/head, give **1,048,632 rows**. Tight INT4 payload: **35,653,488 B**; INT8 payload: **69,209,712 B**, exceeding 64 MiB SC64 SDRAM even before other weights. X5v6's base SD layout instead stores four 34-B rows in **four 128-B slots per sector**, allocating **262,164 sectors = 134,227,968 B**. Its ROWS12 alternative uses 15×34-B slots/sector and allocates **838,864 sectors = 429,498,368 B**. These are **ANALYTIC from source constants**, not new physical timing or trained-export measurements.
- **Tokenizer/hash break:** the current C/X5v6 sentinel is hard-coded to **8192**; `EngramV2` uses `sentinel=vocab_size`. Qwen-derived Q16 needs new tokenizer-ID, sentinel, hash, left-context and layout fixtures. Existing 8K rows cannot be reused just by retaining the same number of table buckets.
- **Probe limitation:** the real X5v6 row path sanitizes FP16 scales read from opaque/synthetic card bytes. That is appropriate to its physical probe, **not proof a trained INT4 export is valid**. A trained-export parity gate must reject invalid scales rather than silently normalize them.

## Next increment delivered

- **Full source-audited preregistration:** `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-153031-ab1f/turn-4.engram_wire_contract_draft.md`: format profiles, exact allocation math, golden-vector and negative controls, Q16 sentinel/hash freeze, address-boundary fixtures, and W0 export/readiness gate.
- **211-line independent stdlib oracle draft:** `/Volumes/NVM/AI_Agent_Runtime/state/zd/20261024-153031-ab1f/turn-4.engram_wire_contract_DRAFT.py`: alternate INT4 pack/decode contracts, known byte vectors, SD sector/LBA math, and source-profile assertions; writes nothing when invoked. **AST parse PASS; oracle was not executed.**

**Next still valuable:** identify/implement the intended *trained* INT4 exporter; run golden vectors against the compiled console decoder, verify Q16 hash/sentinel parity, and run the bounded E0 gradients and projection fixtures under their separate resource gates. The prior E1–E8 KD plans remain conditional. No repository file modified, staged or committed; no GPU, teacher inference, hardware probe, downloads, or private data accessed.

STATUS: CONTINUE
